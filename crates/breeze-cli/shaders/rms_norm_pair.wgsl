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
@group(0) @binding(5) var<storage, read_write> output: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;

// Apple GPUs run 32 lanes per warp.
var<workgroup> partials: array<vec4<f32>, 16>;

// Adds a normalized block output to its residual, then normalizes the sum for
// the next block, so each block boundary costs one dispatch instead of two.
// With y the weighted block output, r the residual and p the first inverse RMS,
// sum((p * y + r)^2) = p^2 * sum(y^2) + 2 * p * sum(y * r) + sum(r^2).
// Both norms therefore need only one reduction.
@compute @workgroup_size(512)
fn rms_norm_pair(
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_id) group: u32,
    @builtin(num_subgroups) groups: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let width = params.n / 4u;
    let base = wg.y * width;
    var sums = vec4<f32>(0.0);
    for (var i = tid; i < width; i += 512u) {
        let x = input[base + i];
        let y = x * (post_weight[i] + 1.0);
        let r = residual_in[base + i];
        sums += vec4<f32>(dot(x, x), dot(y, y), dot(y, r), dot(r, r));
    }
    let partial = subgroupAdd(sums);
    if (lane == 0u) {
        partials[group] = partial;
    }
    workgroupBarrier();
    var total = vec4<f32>(0.0);
    for (var i = 0u; i < groups; i++) {
        total += partials[i];
    }
    let n = f32(params.n);
    let post = 1.0 / sqrt(total.x / n + params.post_eps);
    let square = post * (post * total.y + 2.0 * total.z) + total.w;
    let pre = 1.0 / sqrt(square / n + params.pre_eps);
    for (var i = tid; i < width; i += 512u) {
        let value = input[base + i] * (post_weight[i] + 1.0) * post + residual_in[base + i];
        hidden[base + i] = value;
        let normed = value * pre * (pre_weight[i] + 1.0);
        let slots = input_slots(grid.y, wg.y, i * 4u, params.n);
        output[slots.x] = normed.x;
        output[slots.y] = normed.y;
        output[slots.z] = normed.z;
        output[slots.w] = normed.w;
    }
}
