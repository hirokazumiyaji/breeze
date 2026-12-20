struct Params {
    head_dim: u32,
    num_heads: u32,
    num_kv_heads: u32,
    window: u32,
    is_sliding: u32,
    capacity: u32,
    kv_dim: u32,
    q_dim: u32,
    gate_offset: u32,
    scale: f32,
    _pad: f32,
    _pad2: u32,
}

struct Position {
    position: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read> gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;
@group(0) @binding(7) var<uniform> position_uniform: Position;

var<workgroup> partials: array<f32, 128>;

@compute @workgroup_size(128)
fn attention(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let head = workgroup.x;
    let tid = local.x;
    let head_dim = params.head_dim;
    let group = params.num_heads / params.num_kv_heads;
    let kv_head = head / group;
    let position = position_uniform.position;
    var first = 0u;
    if (params.is_sliding != 0u) {
        if (params.window > 1u) {
            first = position - min(position, params.window - 1u);
        } else {
            first = position;
        }
    }
    let count = position + 1u - first;
    let q_base = head * head_dim;
    var i = 0u;
    loop {
        if (i >= count) {
            break;
        }
        var dot = 0.0;
        if (tid < head_dim) {
            let key_base = (first + i) * params.kv_dim + kv_head * head_dim + tid;
            dot = q[q_base + tid] * keys[key_base];
        }
        partials[tid] = dot;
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
        if (tid == 0u) {
            scores[head * params.capacity + first + i] = partials[0] * params.scale;
        }
        workgroupBarrier();
        i = i + 1u;
    }
    if (tid == 0u) {
        let base = head * params.capacity + first;
        var maximum = -3.4e38;
        var j = 0u;
        loop {
            if (j >= count) {
                break;
            }
            maximum = max(maximum, scores[base + j]);
            j = j + 1u;
        }
        var total = 0.0;
        j = 0u;
        loop {
            if (j >= count) {
                break;
            }
            let value = exp(scores[base + j] - maximum);
            scores[base + j] = value;
            total = total + value;
            j = j + 1u;
        }
        let inv = 1.0 / total;
        j = 0u;
        loop {
            if (j >= count) {
                break;
            }
            scores[base + j] = scores[base + j] * inv;
            j = j + 1u;
        }
    }
    workgroupBarrier();
    if (tid < head_dim) {
        var acc = 0.0;
        var j = 0u;
        loop {
            if (j >= count) {
                break;
            }
            let weight = scores[head * params.capacity + first + j];
            let value = values[(first + j) * params.kv_dim + kv_head * head_dim + tid];
            acc = acc + weight * value;
            j = j + 1u;
        }
        let gate_value = gate[params.gate_offset + q_base + tid];
        let gate_scale = 1.0 / (1.0 + exp(-gate_value));
        out[q_base + tid] = acc * gate_scale;
    }
}
