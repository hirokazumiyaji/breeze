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
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<uniform> position_uniform: Position;

var<workgroup> scores: array<vec4<f32>, 128>;
var<workgroup> partials: array<vec4<f32>, 128>;

fn partial_base(head: u32, split: u32) -> u32 {
    return params.q_dim + (head * position_uniform.splits + split) * (params.head_dim + 2u);
}

fn write_output(head: u32, token: u32, tid: u32, value: f32) {
    let gate_base = token * 2u * (params.q_dim + params.kv_dim) + params.q_dim + 2u * params.kv_dim;
    let i = head * params.head_dim + tid;
    out[token * params.q_dim + i] = value * (1.0 / (1.0 + exp(-gate[gate_base + i])));
}

fn queries(base: u32, d: u32, heads: u32) -> vec4<f32> {
    if (d >= params.head_dim) {
        return vec4<f32>(0.0);
    }
    let i = base + d;
    return vec4<f32>(q[i], q[i + params.head_dim * min(1u, heads - 1u)],
                     q[i + params.head_dim * min(2u, heads - 1u)], q[i + params.head_dim * (heads - 1u)]);
}

fn key_product(q4: mat4x4<f32>, channels: vec4<u32>, index: u32) -> vec4<f32> {
    let base = index * params.kv_dim;
    let k = vec4<f32>(keys[base + channels.x], keys[base + channels.y],
                      keys[base + channels.z], keys[base + channels.w]);
    return q4 * k;
}

fn key_score(q4: mat4x4<f32>, channels: vec4<u32>, index: u32) -> vec4<f32> {
    return subgroupAdd(key_product(q4, channels, index)) * params.scale;
}

fn weighted_pair(base: u32, step: u32, index: u32) -> mat2x4<f32> {
    let pair = values[base + step * index];
    let weight = scores[index];
    return mat2x4<f32>(weight * pair.x, weight * pair.y);
}

@compute @workgroup_size(64)
fn attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_id) group: u32,
    @builtin(num_subgroups) groups: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) width: u32,
) {
    // Keep all four queries within the same KV head to share loads.
    let heads_per_kv = params.num_heads / params.num_kv_heads;
    let groups_per_kv = (heads_per_kv + 3u) / 4u;
    let kv_head = wg.x / groups_per_kv;
    let head_offset = (wg.x % groups_per_kv) * 4u;
    let head = kv_head * heads_per_kv + head_offset;
    let heads = min(4u, heads_per_kv - head_offset);
    let position = position_uniform.position + wg.y;
    let count_keys = min(position + 1u, params.window);
    let start = position + 1u - count_keys;
    let first = start + count_keys * wg.z / position_uniform.splits;
    let end = start + count_keys * (wg.z + 1u) / position_uniform.splits;
    let q_base = wg.y * params.q_dim + head * params.head_dim;
    let kv_base = kv_head * params.head_dim;
    // Keep all 128 channels in registers on 32-lane Apple GPUs.
    let q4 = mat4x4<f32>(
        queries(q_base, lane, heads),
        queries(q_base, lane + width, heads),
        queries(q_base, lane + 2u * width, heads),
        queries(q_base, lane + 3u * width, heads),
    );
    let dims = vec4<u32>(lane) + vec4<u32>(0u, 1u, 2u, 3u) * width;
    let channels = vec4<u32>(kv_base) + min(dims, vec4<u32>(params.head_dim - 1u));

    // Online softmax keeps scratch space independent of the context and batch lengths.
    var maximum = vec4<f32>(-3.4e38);
    var total0 = vec4<f32>(0.0);
    var total1 = vec4<f32>(0.0);
    var acc: mat2x4<f32>;
    let channel = 2u * tid;
    var slot = first % params.slots;
    var remaining = end - first;
    while (remaining > 0u) {
        let count = min(128u, min(remaining, params.slots - slot));
        // Independent key reads let Metal overlap memory access with the reductions.
        var i = 0u;
        for (; i + 8u * groups <= count && params.head_dim <= width * 4u; i += 8u * groups) {
            let off = i + group;
            let key = slot + off;
            let p0 = key_score(q4, channels, key);
            let p1 = key_score(q4, channels, key + groups);
            let p2 = key_score(q4, channels, key + 2u * groups);
            let p3 = key_score(q4, channels, key + 3u * groups);
            let p4 = key_score(q4, channels, key + 4u * groups);
            let p5 = key_score(q4, channels, key + 5u * groups);
            let p6 = key_score(q4, channels, key + 6u * groups);
            let p7 = key_score(q4, channels, key + 7u * groups);
            if (lane == 0u) {
                scores[off] = p0;
                scores[off + groups] = p1;
                scores[off + 2u * groups] = p2;
                scores[off + 3u * groups] = p3;
                scores[off + 4u * groups] = p4;
                scores[off + 5u * groups] = p5;
                scores[off + 6u * groups] = p6;
                scores[off + 7u * groups] = p7;
            }
        }
        for (; i < count; i += groups) {
            let offset = i + group;
            var product = vec4<f32>(0.0);
            if (offset < count) {
                let base = (slot + offset) * params.kv_dim + kv_base;
                product = key_product(q4, channels, slot + offset);
                for (var d = lane + 4u * width; d < params.head_dim; d += width) {
                    product += queries(q_base, d, heads) * keys[base + d];
                }
            }
            let sum = subgroupAdd(product);
            if (lane == 0u && offset < count) {
                scores[offset] = sum * params.scale;
            }
        }
        workgroupBarrier();
        let score0 = select(vec4<f32>(-3.4e38), scores[tid], tid < count);
        let score1 = select(vec4<f32>(-3.4e38), scores[tid + 64u], tid + 64u < count);
        let peak = subgroupMax(max(score0, score1));
        if (lane == 0u) {
            partials[group] = peak;
        }
        workgroupBarrier();
        var next = maximum;
        for (var i = 0u; i < groups; i++) {
            next = max(next, partials[i]);
        }
        let factor = exp(maximum - next);
        maximum = next;
        let weight0 = select(vec4<f32>(0.0), exp(score0 - maximum), tid < count);
        let weight1 = select(vec4<f32>(0.0), exp(score1 - maximum), tid + 64u < count);
        scores[tid] = weight0;
        scores[tid + 64u] = weight1;
        total0 = total0 * factor + weight0;
        total1 = total1 * factor + weight1;
        workgroupBarrier();
        if (channel < params.head_dim) {
            acc[0] *= factor;
            acc[1] *= factor;
            let step = params.kv_dim / 2u;
            let base = slot * step + kv_base / 2u + tid;
            // Explicit unrolling lets Metal overlap independent value loads.
            var j = 0u;
            for (; j + 8u <= count; j += 8u) {
                acc += weighted_pair(base, step, j);
                acc += weighted_pair(base, step, j + 1u);
                acc += weighted_pair(base, step, j + 2u);
                acc += weighted_pair(base, step, j + 3u);
                acc += weighted_pair(base, step, j + 4u);
                acc += weighted_pair(base, step, j + 5u);
                acc += weighted_pair(base, step, j + 6u);
                acc += weighted_pair(base, step, j + 7u);
            }
            for (; j < count; j++) {
                acc += weighted_pair(base, step, j);
            }
        }
        workgroupBarrier();
        remaining -= count;
        slot = select(slot + count, 0u, slot + count == params.slots);
    }
    // Keep the 128 scores in their original reduction order.
    let subtotal0 = subgroupAdd(total0);
    let subtotal1 = subgroupAdd(total1);
    if (lane == 0u) {
        partials[group] = subtotal0;
        partials[groups + group] = subtotal1;
    }
    workgroupBarrier();
    if (channel < params.head_dim) {
        var denominator = vec4<f32>(0.0);
        for (var i = 0u; i < 2u * groups; i++) {
            denominator += partials[i];
        }
        for (var i = 0u; i < heads; i++) {
            if (position_uniform.splits == 1u) {
                write_output(head + i, wg.y, channel, acc[0][i] / denominator[i]);
                write_output(head + i, wg.y, channel + 1u, acc[1][i] / denominator[i]);
            } else {
                let dest = partial_base(head + i, wg.z);
                if (tid == 0u) {
                    out[dest] = maximum[i];
                    out[dest + 1u] = denominator[i];
                }
                out[dest + 2u + channel] = acc[0][i];
                out[dest + 3u + channel] = acc[1][i];
            }
        }
    }
}

@compute @workgroup_size(128)
fn merge_attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    if (tid >= params.head_dim) {
        return;
    }
    var maximum = -3.4e38;
    for (var i = 0u; i < position_uniform.splits; i++) {
        maximum = max(maximum, out[partial_base(wg.x, i)]);
    }
    var total = 0.0;
    var acc = 0.0;
    for (var i = 0u; i < position_uniform.splits; i++) {
        let src = partial_base(wg.x, i);
        let factor = exp(out[src] - maximum);
        total += out[src + 1u] * factor;
        acc += out[src + 2u + tid] * factor;
    }
    write_output(wg.x, 0u, tid, acc / total);
}
