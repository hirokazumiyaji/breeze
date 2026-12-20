struct Params {
    head_dim: u32,
    num_heads: u32,
    num_kv_heads: u32,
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
@group(0) @binding(2) var<storage, read_write> keys: array<f32>;
@group(0) @binding(3) var<storage, read_write> values: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<uniform> position_uniform: Position;

var<workgroup> partials: array<f32, 128>;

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

@compute @workgroup_size(128)
fn qk_rope_kv(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let tid = local.x;
    let head_dim = params.head_dim;
    let half = head_dim / 2u;
    let position = position_uniform.position;
    let id = workgroup.x;
    let total = params.num_heads + params.num_kv_heads;
    if (id >= total) {
        return;
    }
    if (id < params.num_heads) {
        let base = id * head_dim;
        var sum = 0.0;
        if (tid < head_dim) {
            let value = qkv[base + tid];
            sum = value * value;
        }
        partials[tid] = sum;
        workgroupBarrier();
        var stride = 64u;
        loop {
            if (tid < stride) {
                partials[tid] = partials[tid] + partials[tid + stride];
            }
            workgroupBarrier();
            if (stride == 1u) {
                break;
            }
            stride = stride / 2u;
        }
        let inv = 1.0 / sqrt(partials[0] / f32(head_dim) + params.rms_eps);
        if (tid < half) {
            let index = tid;
            let rotation = rope_pair(index, head_dim, position, params.theta);
            let first = qkv[base + index] * inv * params.qk_scale;
            let second = qkv[base + index + half] * inv * params.qk_scale;
            q_out[base + index] = first * rotation.x - second * rotation.y;
            q_out[base + index + half] = second * rotation.x + first * rotation.y;
        }
    } else {
        let kv = id - params.num_heads;
        let k_base = params.q_dim + kv * head_dim;
        let v_base = params.q_dim + params.kv_dim + kv * head_dim;
        var sum = 0.0;
        if (tid < head_dim) {
            let value = qkv[k_base + tid];
            sum = value * value;
        }
        partials[tid] = sum;
        workgroupBarrier();
        var stride = 64u;
        loop {
            if (tid < stride) {
                partials[tid] = partials[tid] + partials[tid + stride];
            }
            workgroupBarrier();
            if (stride == 1u) {
                break;
            }
            stride = stride / 2u;
        }
        let inv = 1.0 / sqrt(partials[0] / f32(head_dim) + params.rms_eps);
        let cache_base = position * params.kv_dim + kv * head_dim;
        if (tid < head_dim) {
            values[cache_base + tid] = qkv[v_base + tid];
        }
        if (tid < half) {
            let index = tid;
            let rotation = rope_pair(index, head_dim, position, params.theta);
            let first = qkv[k_base + index] * inv;
            let second = qkv[k_base + index + half] * inv;
            keys[cache_base + index] = first * rotation.x - second * rotation.y;
            keys[cache_base + index + half] = second * rotation.x + first * rotation.y;
        }
    }
}
