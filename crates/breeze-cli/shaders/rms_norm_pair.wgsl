struct Params {
    n: u32,
    post_eps: f32,
    pre_eps: f32,
}

@group(0) @binding(0) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> post_weight: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> residual_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> pre_weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> hidden: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> output: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> params: Params;

var<workgroup> partials: array<f32, 256>;

fn inverse_rms(sum: f32, eps: f32, group: u32, groups: u32, lane: u32) -> f32 {
    let partial = subgroupAdd(sum);
    if (lane == 0u) {
        partials[group] = partial;
    }
    workgroupBarrier();
    var total = 0.0;
    for (var i = 0u; i < groups; i++) {
        total += partials[i];
    }
    workgroupBarrier();
    return 1.0 / sqrt(total / f32(params.n) + eps);
}

// Adds a normalized block output to its residual, then normalizes the sum for
// the next block, so each block boundary costs one dispatch instead of two.
@compute @workgroup_size(256)
fn rms_norm_pair(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_id) group: u32,
    @builtin(num_subgroups) groups: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let width = params.n / 4u;
    let base = wg.y * width;
    var sum = 0.0;
    for (var i = tid; i < width; i += 256u) {
        let value = input[base + i];
        sum += dot(value, value);
    }
    let post = inverse_rms(sum, params.post_eps, group, groups, lane);
    sum = 0.0;
    for (var i = tid; i < width; i += 256u) {
        let value = input[base + i] * post * (post_weight[i] + 1.0) + residual_in[base + i];
        hidden[base + i] = value;
        sum += dot(value, value);
    }
    let pre = inverse_rms(sum, params.pre_eps, group, groups, lane);
    for (var i = tid; i < width; i += 256u) {
        output[base + i] = hidden[base + i] * pre * (pre_weight[i] + 1.0);
    }
}
