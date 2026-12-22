struct Params {
    n: u32,
    index: u32,
    count: u32,
}

@group(0) @binding(0) var<storage, read> hidden: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> features: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

// Keeps the input of one target layer. The draft model reads all of a token's
// captured inputs as one row.
@compute @workgroup_size(256)
fn capture(
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(global_invocation_id) id: vec3<u32>,
) {
    let width = params.n / 4u;
    if (id.x >= width) {
        return;
    }
    let value = hidden[id.y * width + id.x];
    let column = params.index * params.n + id.x * 4u;
    let slots = input_slots(grid.y, id.y, column, params.count * params.n);
    features[slots.x] = value.x;
    features[slots.y] = value.y;
    features[slots.z] = value.z;
    features[slots.w] = value.w;
}
