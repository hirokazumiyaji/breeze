struct Params {
    n: u32,
    centered: u32,
    residual: u32,
    eps: f32,
}

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> residual_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn rms_norm(@builtin(local_invocation_id) local: vec3<u32>) {
    let tid = local.x;
    var sum = 0.0;
    var index = tid;
    loop {
        if (index >= params.n) {
            break;
        }
        let value = input[index];
        sum = sum + value * value;
        index = index + 256u;
    }
    partials[tid] = sum;
    workgroupBarrier();
    var stride = 128u;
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
    let inv = 1.0 / sqrt(partials[0] / f32(params.n) + params.eps);
    index = tid;
    loop {
        if (index >= params.n) {
            break;
        }
        var scale = weight[index];
        if (params.centered != 0u) {
            scale = 1.0 + scale;
        }
        var value = input[index] * inv * scale;
        if (params.residual != 0u) {
            value = value + residual_in[index];
        }
        output[index] = value;
        index = index + 256u;
    }
}
