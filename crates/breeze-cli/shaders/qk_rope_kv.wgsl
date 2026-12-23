struct Params {
    head_dim: u32,
    num_heads: u32,
    slots: u32,
    q_dim: u32,
    kv_dim: u32,
    qk_scale: f32,
    theta: f32,
    rms_eps: f32,
}

struct Position {
    position: u32,
}

@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(2) var<storage, read_write> keys: array<Cached>;
@group(0) @binding(3) var<storage, read_write> values: array<Cached>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<uniform> position_uniform: Position;

fn rope_pair(
    index: u32,
    head_dim: u32,
    position: u32,
    theta: f32,
) -> vec2<f32> {
    if (theta <= 0.0) {
        return vec2<f32>(1.0, 0.0);
    }
    let frequency = 2.0 * f32(index) / f32(head_dim);
    let inverse = 1.0 / pow(theta, frequency);
    let angle = f32(position) * inverse;
    return vec2<f32>(cos(angle), sin(angle));
}

// attention.metal scores 8 by 8 matrices. A lane holds two neighboring channels
// of 16 query and key matrices, but one channel of 16 value matrices.
fn key_slot(channel: u32) -> u32 {
    return select(channel, channel % 8u / 2u * 32u + channel / 8u * 2u + channel % 2u, TILED);
}

fn value_slot(channel: u32) -> u32 {
    return select(channel, channel % 8u * 16u + channel / 8u, TILED);
}

@compute @workgroup_size(32)
fn qk_rope_kv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) width: u32,
) {
    let dim = params.head_dim;
    let half = dim / 2u;
    let position = position_uniform.position + wg.y;
    let base = wg.y * (params.q_dim + params.kv_dim) * 2u + wg.x * dim;
    let is_q = wg.x < params.num_heads;
    let step = min(width, 32u);
    var sum = 0.0;
    for (var i = lane; i < half; i += step) {
        let a = qkv[base + i];
        let b = qkv[base + i + half];
        sum += a * a + b * b;
    }
    let inv = 1.0 / sqrt(subgroupAdd(sum) / f32(dim) + params.rms_eps);
    let scale = select(1.0, params.qk_scale, is_q);
    for (var i = tid; i < half; i += 32u) {
        let rotation = rope_pair(i, dim, position, params.theta);
        let first = qkv[base + i] * inv * scale;
        let second = qkv[base + i + half] * inv * scale;
        let a = first * rotation.x - second * rotation.y;
        let b = second * rotation.x + first * rotation.y;
        if (is_q) {
            let dst = wg.y * params.q_dim + wg.x * dim;
            q_out[dst + key_slot(i)] = a;
            q_out[dst + key_slot(i + half)] = b;
        } else {
            let cache = (position % params.slots) * params.kv_dim + (wg.x - params.num_heads) * dim;
            let v = base + params.kv_dim;
            values[cache + value_slot(i)] = Cached(qkv[v + i]);
            values[cache + value_slot(i + half)] = Cached(qkv[v + i + half]);
            keys[cache + key_slot(i)] = Cached(a);
            keys[cache + key_slot(i + half)] = Cached(b);
        }
    }
}
