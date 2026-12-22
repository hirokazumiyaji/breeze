struct Params {
    columns: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> packed: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> params: Params;

// Converts activations to FP16 in the order the wide prompt tile reads them.
// Tokens are grouped by eight. Each group stores its columns in the order the
// Q4_K codes list them: element i of a 64-column block holds columns 4i to
// 4i + 3 and 4i + 32 to 4i + 35, once for each of the eight tokens.
@compute @workgroup_size(256)
fn pack(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let token = tid % 8u;
    let element = wg.x * 32u + tid / 8u;
    let source = (wg.y * 8u + token) * (params.columns / 4u) + element / 8u * 16u + element % 8u;
    let low = x[source];
    let high = x[source + 8u];
    packed[wg.y * params.columns + element * 8u + token] = vec4<u32>(
        pack2x16float(low.xy), pack2x16float(low.zw),
        pack2x16float(high.xy), pack2x16float(high.zw));
}
