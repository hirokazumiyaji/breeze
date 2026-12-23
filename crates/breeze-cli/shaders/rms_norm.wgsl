struct Params {
    n: u32,
    centered: u32,
    residual: u32,
    eps: f32,
}

@group(0) @binding(0) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> residual_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

struct Batch {
    position: u32,
    count: u32,
}
@group(0) @binding(5) var<uniform> batch: Batch;

var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn rms_norm(
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_id) group: u32,
    @builtin(num_subgroups) groups: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let width = params.n / 4u;
    let base = (batch.count - grid.y + wg.y) * width;
    var sum = 0.0;
    for (var i = tid; i < width; i += 256u) {
        let value = input[base + i];
        sum += dot(value, value);
    }
    let partial = subgroupAdd(sum);
    if (lane == 0u) {
        partials[group] = partial;
    }
    workgroupBarrier();
    var total = 0.0;
    for (var i = 0u; i < groups; i++) {
        total += partials[i];
    }
    let inv = 1.0 / sqrt(total / f32(params.n) + params.eps);
    for (var i = tid; i < width; i += 256u) {
        let scale = weight[i] + vec4<f32>(f32(params.centered));
        var value = input[base + i] * inv * scale;
        var slots = input_slots(grid.y, wg.y, i * 4u, params.n);
        if (params.residual != 0u) {
            // The sum is a hidden state, which no projection reads.
            slots = (wg.y * width + i) * 4u + vec4<u32>(0u, 1u, 2u, 3u);
            value += residual_in[base + i];
        }
        output[slots.x] = value.x;
        output[slots.y] = value.y;
        output[slots.z] = value.z;
        output[slots.w] = value.w;
    }
}
