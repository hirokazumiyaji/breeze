struct Params {
    n: u32,
}

@group(0) @binding(0) var<storage, read> gate_up: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn silu_mul(
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(global_invocation_id) global: vec3<u32>,
) {
    let width = params.n / 4u;
    if (global.x >= width) {
        return;
    }
    let base = 2u * global.y * width + global.x;
    let gate = gate_up[base];
    let value = gate / (1.0 + exp(-gate)) * gate_up[base + width];
    let slots = input_slots(grid.y, global.y, global.x * 4u, params.n);
    output[slots.x] = value.x;
    output[slots.y] = value.y;
    output[slots.z] = value.z;
    output[slots.w] = value.w;
}
