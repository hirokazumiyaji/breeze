struct Params {
    head_dim: u32,
    num_heads: u32,
    num_kv_heads: u32,
    window: u32,
    slots: u32,
    kv_dim: u32,
    q_dim: u32,
    scale: f32,
}

struct Position {
    position: u32,
    batch: u32,
    splits: u32,
}

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> keys: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gate: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<uniform> position_uniform: Position;

// Each warp scores four heads against its own share of the keys. Its 32 lanes
// hold a whole head, so a key needs one subgroup sum and no barrier.
const HEADS: u32 = 4u;
const WARPS: u32 = 4u;
const LANES: u32 = 32u;

var<workgroup> sums: array<mat4x4<f32>, WARPS * LANES>;
var<workgroup> totals: array<vec4<f32>, WARPS>;

// Merging needs each partial's total weight, stored ahead of its head vector.
fn partial_base(head: u32, split: u32) -> u32 {
    return params.q_dim / 4u + (split * params.num_heads + head) * (params.head_dim / 4u + 1u);
}

fn write_output(head: u32, token: u32, lane: u32, value: vec4<f32>) {
    let i = head * params.head_dim / 4u + lane;
    let gate_base = (token * 2u * (params.q_dim + params.kv_dim) + params.q_dim + 2u * params.kv_dim) / 4u;
    out[token * params.q_dim / 4u + i] = value / (1.0 + exp(-gate[gate_base + i]));
}

fn query(base: u32, head: u32, heads: u32, used: bool) -> vec4<f32> {
    return select(vec4<f32>(0.0), q[base + head * params.head_dim / 4u] * params.scale, used && head < heads);
}

// Queries and keys are normalized, so scores are small enough to exponentiate
// without subtracting their maximum. Loading a model checks the bound.
fn weights(q4: mat4x4<f32>, key: vec4<f32>) -> vec4<f32> {
    return exp(subgroupAdd(key * q4));
}

fn weighted(value: vec4<f32>, weight: vec4<f32>) -> mat4x4<f32> {
    return mat4x4<f32>(value * weight.x, value * weight.y, value * weight.z, value * weight.w);
}

@compute @workgroup_size(WARPS * LANES)
fn attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_id) warp: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    // Keep all four queries within the same KV head to share loads.
    let heads_per_kv = params.num_heads / params.num_kv_heads;
    let groups_per_kv = (heads_per_kv + HEADS - 1u) / HEADS;
    let kv_head = wg.x / groups_per_kv;
    let head_offset = (wg.x % groups_per_kv) * HEADS;
    let head = kv_head * heads_per_kv + head_offset;
    let heads = min(HEADS, heads_per_kv - head_offset);
    let position = position_uniform.position + wg.y;
    let count_keys = min(position + 1u, params.window);
    let start = position + 1u - count_keys;
    let shares = position_uniform.splits * WARPS;
    let share = wg.z * WARPS + warp;
    let end = start + count_keys * (share + 1u) / shares;

    let width = params.head_dim / 4u;
    let used = lane < width;
    let channel = min(lane, width - 1u);
    let q_base = (wg.y * params.q_dim + head * params.head_dim) / 4u + channel;
    let q4 = mat4x4<f32>(query(q_base, 0u, heads, used), query(q_base, 1u, heads, used),
                         query(q_base, 2u, heads, used), query(q_base, 3u, heads, used));
    let step = params.kv_dim / 4u;
    let kv_base = kv_head * width + channel;
    var acc: mat4x4<f32>;
    var total = vec4<f32>(0.0);
    var key = start + count_keys * share / shares;
    // Independent loads let Metal overlap memory access with the reductions.
    for (; key + 4u <= end; key += 4u) {
        let i0 = (key % params.slots) * step + kv_base;
        let i1 = ((key + 1u) % params.slots) * step + kv_base;
        let i2 = ((key + 2u) % params.slots) * step + kv_base;
        let i3 = ((key + 3u) % params.slots) * step + kv_base;
        let k0 = keys[i0];
        let k1 = keys[i1];
        let k2 = keys[i2];
        let k3 = keys[i3];
        let v0 = values[i0];
        let v1 = values[i1];
        let v2 = values[i2];
        let v3 = values[i3];
        let w0 = weights(q4, k0);
        let w1 = weights(q4, k1);
        let w2 = weights(q4, k2);
        let w3 = weights(q4, k3);
        acc += weighted(v0, w0);
        acc += weighted(v1, w1);
        acc += weighted(v2, w2);
        acc += weighted(v3, w3);
        total += w0 + w1 + w2 + w3;
    }
    for (; key < end; key++) {
        let i = (key % params.slots) * step + kv_base;
        let weight = weights(q4, keys[i]);
        acc += weighted(values[i], weight);
        total += weight;
    }
    sums[warp * LANES + lane] = acc;
    if (lane == 0u) {
        totals[warp] = total;
    }
    workgroupBarrier();
    // Each warp finishes one of the four heads.
    if (!used || warp >= heads) {
        return;
    }
    var sum = vec4<f32>(0.0);
    var weight = 0.0;
    for (var i = 0u; i < WARPS; i++) {
        sum += sums[i * LANES + lane][warp];
        weight += totals[i][warp];
    }
    if (position_uniform.splits == 1u) {
        write_output(head + warp, wg.y, lane, sum / weight);
    } else {
        let dst = partial_base(head + warp, wg.z);
        out[dst + 1u + lane] = sum;
        if (lane == 0u) {
            out[dst] = vec4<f32>(weight);
        }
    }
}

@compute @workgroup_size(LANES)
fn merge_attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if (lane >= params.head_dim / 4u) {
        return;
    }
    var sum = vec4<f32>(0.0);
    var weight = 0.0;
    for (var i = 0u; i < position_uniform.splits; i++) {
        let src = partial_base(wg.x, i);
        sum += out[src + 1u + lane];
        weight += out[src].x;
    }
    write_output(wg.x, 0u, lane, sum / weight);
}
