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

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<uniform> position_uniform: Position;

// Prompt attention as matrix products: eight tokens and four query heads score
// 64 keys at a time, so staged keys and values serve all 32 queries. The
// smaller number of workgroups only fills the GPU for large batches.
const TOKENS: u32 = 8u;
const KEYS: u32 = 64u;
const LOWEST: f32 = -3.4e38;

// 64 keys x 32 channels while scoring, 16 keys x 128 channels while summing values.
var<workgroup> stage: array<vec4<f32>, 512>;
// Four query heads per vector.
var<workgroup> query_stage: array<vec4<f32>, 256>;
var<workgroup> weights: array<vec4<f32>, 512>;

fn load_query(base: u32, channel: u32, heads: u32) -> vec4<f32> {
    if (channel >= params.head_dim) {
        return vec4<f32>(0.0);
    }
    let i = base + channel;
    return vec4<f32>(q[i], q[i + params.head_dim * min(1u, heads - 1u)],
                     q[i + params.head_dim * min(2u, heads - 1u)], q[i + params.head_dim * (heads - 1u)]);
}

fn score_step(step: u32, token: u32, block: u32) -> mat4x4<f32> {
    let b = token * 32u + step * 4u;
    let k = step * KEYS + block * 4u;
    return mat4x4<f32>(query_stage[b], query_stage[b + 1u], query_stage[b + 2u], query_stage[b + 3u])
        * mat4x4<f32>(stage[k], stage[k + 1u], stage[k + 2u], stage[k + 3u]);
}

fn value_block(channel4: u32, key: u32) -> mat4x4<f32> {
    let i = channel4 * 16u + key;
    return transpose(mat4x4<f32>(stage[i], stage[i + 1u], stage[i + 2u], stage[i + 3u]));
}

fn weight_block(token: u32, key: u32) -> mat4x4<f32> {
    let i = token * KEYS + key;
    return mat4x4<f32>(weights[i], weights[i + 1u], weights[i + 2u], weights[i + 3u]);
}

fn gated(token: u32, channel: u32, value: f32) {
    let gate_base = token * 2u * (params.q_dim + params.kv_dim) + params.q_dim + 2u * params.kv_dim;
    out[token * params.q_dim + channel] = value * (1.0 / (1.0 + exp(-gate[gate_base + channel])));
}

@compute @workgroup_size(128)
fn attention_tile(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_id) subgroup: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let tid = subgroup * 32u + lane;
    let heads_per_kv = params.num_heads / params.num_kv_heads;
    let groups_per_kv = (heads_per_kv + 3u) / 4u;
    let kv_head = wg.x / groups_per_kv;
    let head_offset = (wg.x % groups_per_kv) * 4u;
    let head = kv_head * heads_per_kv + head_offset;
    let heads = min(4u, heads_per_kv - head_offset);
    let token = tid / 16u;
    let block = tid % 16u;
    let token0 = wg.y * TOKENS;
    let position = position_uniform.position + token0;
    let last = position + token;
    let start = last + 1u - min(last + 1u, params.window);
    let end = min(position + TOKENS, position_uniform.position + position_uniform.batch);
    let kv4 = params.kv_dim / 4u;
    let kv_base = kv_head * params.head_dim / 4u;

    var maximum = vec4<f32>(LOWEST);
    var total = vec4<f32>(0.0);
    var acc0 = mat4x4<f32>();
    var acc1 = mat4x4<f32>();
    // Fixed key blocks keep the summation order independent of batch boundaries.
    var absolute = (position + 1u - min(position + 1u, params.window)) / KEYS * KEYS;
    while (absolute < end) {
        let slot = absolute % params.slots;
        let count = min(KEYS - absolute % KEYS, min(end - absolute, params.slots - slot));
        // naga does not reset a variable declared in a loop without an initializer.
        var s = mat4x4<f32>();
        for (var c = 0u; c < 4u; c++) {
            for (var i = tid; i < 512u; i += 128u) {
                let channel4 = c * 8u + i / KEYS;
                stage[i] = keys[(slot + i % KEYS) * kv4 + kv_base + channel4];
            }
            for (var i = tid; i < 256u; i += 128u) {
                let base = (token0 + i / 32u) * params.q_dim + head * params.head_dim;
                query_stage[i] = load_query(base, c * 32u + i % 32u, heads);
            }
            workgroupBarrier();
            s += score_step(0u, token, block);
            s += score_step(1u, token, block);
            s += score_step(2u, token, block);
            s += score_step(3u, token, block);
            s += score_step(4u, token, block);
            s += score_step(5u, token, block);
            s += score_step(6u, token, block);
            s += score_step(7u, token, block);
            workgroupBarrier();
        }
        let key = vec4<u32>(block * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
        let positions = vec4<u32>(absolute) + key;
        let live = (key < vec4<u32>(count)) & (positions >= vec4<u32>(start)) & (positions <= vec4<u32>(last));
        let s0 = select(vec4<f32>(LOWEST), s[0] * params.scale, live.x);
        let s1 = select(vec4<f32>(LOWEST), s[1] * params.scale, live.y);
        let s2 = select(vec4<f32>(LOWEST), s[2] * params.scale, live.z);
        let s3 = select(vec4<f32>(LOWEST), s[3] * params.scale, live.w);
        var next = max(maximum, max(max(s0, s1), max(s2, s3)));
        next = max(next, subgroupShuffleXor(next, 8u));
        next = max(next, subgroupShuffleXor(next, 4u));
        next = max(next, subgroupShuffleXor(next, 2u));
        next = max(next, subgroupShuffleXor(next, 1u));
        let factor = exp(maximum - next);
        maximum = next;
        let w0 = select(vec4<f32>(0.0), exp(s0 - next), live.x);
        let w1 = select(vec4<f32>(0.0), exp(s1 - next), live.y);
        let w2 = select(vec4<f32>(0.0), exp(s2 - next), live.z);
        let w3 = select(vec4<f32>(0.0), exp(s3 - next), live.w);
        total = total * factor + (w0 + w1 + w2 + w3);
        let w = token * KEYS + block * 4u;
        weights[w] = w0;
        weights[w + 1u] = w1;
        weights[w + 2u] = w2;
        weights[w + 3u] = w3;
        acc0 = mat4x4<f32>(acc0[0] * factor, acc0[1] * factor, acc0[2] * factor, acc0[3] * factor);
        acc1 = mat4x4<f32>(acc1[0] * factor, acc1[1] * factor, acc1[2] * factor, acc1[3] * factor);
        for (var k = 0u; k < count; k += 16u) {
            for (var i = tid; i < 512u; i += 128u) {
                stage[i] = values[(slot + k + i % 16u) * kv4 + kv_base + i / 16u];
            }
            workgroupBarrier();
            let wa = weight_block(token, k);
            let wb = weight_block(token, k + 4u);
            let wc = weight_block(token, k + 8u);
            let wd = weight_block(token, k + 12u);
            acc0 += wa * value_block(block * 2u, 0u);
            acc1 += wa * value_block(block * 2u + 1u, 0u);
            acc0 += wb * value_block(block * 2u, 4u);
            acc1 += wb * value_block(block * 2u + 1u, 4u);
            acc0 += wc * value_block(block * 2u, 8u);
            acc1 += wc * value_block(block * 2u + 1u, 8u);
            acc0 += wd * value_block(block * 2u, 12u);
            acc1 += wd * value_block(block * 2u + 1u, 12u);
            workgroupBarrier();
        }
        absolute += count;
    }
    total += subgroupShuffleXor(total, 8u);
    total += subgroupShuffleXor(total, 4u);
    total += subgroupShuffleXor(total, 2u);
    total += subgroupShuffleXor(total, 1u);
    if (token0 + token >= position_uniform.batch) {
        return;
    }
    let inverse = 1.0 / total;
    for (var h = 0u; h < heads; h++) {
        for (var c = 0u; c < 4u; c++) {
            let channel = block * 8u + c;
            if (channel < params.head_dim) {
                gated(token0 + token, (head + h) * params.head_dim + channel, acc0[c][h] * inverse[h]);
            }
            if (channel + 4u < params.head_dim) {
                gated(token0 + token, (head + h) * params.head_dim + channel + 4u, acc1[c][h] * inverse[h]);
            }
        }
    }
}
