struct Params {
    columns: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> packed: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> params: Params;

fn columns_of(a: vec4<f32>, b: vec4<f32>, odd: bool) -> vec4<f32> {
    return select(vec4<f32>(a.xz, b.xz), vec4<f32>(a.yw, b.yw), odd).xzyw;
}

// Converts activations from the order of lanes.wgsl to FP16 in the order the
// prompt tile reads them. Tokens are grouped by eight. Each group stores its
// columns in the order the Q4_K codes list them, once for each of the eight
// tokens. An element holds the columns that one 32-bit word of codes covers.
@compute @workgroup_size(256)
fn pack(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let token = tid % 8u;
    let element = wg.x * 32u + tid / 8u;
    let lane = wg.y * params.columns + element / 8u * 64u + element % 8u / 2u * 8u + token / 2u;
    // The next column is 4 lanes away.
    let source = lane * 2u + element % 2u;
    let odd = token % 2u == 1u;
    let low = columns_of(x[source], x[source + 8u], odd);
    let high = columns_of(x[source + 64u], x[source + 72u], odd);
    packed[wg.y * params.columns + element * 8u + token] = vec4<u32>(
        pack2x16float(low.xy), pack2x16float(low.zw),
        pack2x16float(high.xy), pack2x16float(high.zw));
}
