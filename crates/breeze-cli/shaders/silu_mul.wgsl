struct Params {
    n: u32,
}

@group(0) @binding(0) var<storage, read> gate_up: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn silu_mul(@builtin(global_invocation_id) global: vec3<u32>) {
    let index = global.x;
    if (index >= params.n) {
        return;
    }
    let base = global.y * params.n;
    let gate = gate_up[2u * base + index];
    let up = gate_up[2u * base + params.n + index];
    let silu = gate / (1.0 + exp(-gate));
    output[base + index] = silu * up;
}
