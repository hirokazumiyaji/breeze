struct Params {
    n: u32,
    side: u32,
    residual: u32,
}

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> learned: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> residual_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> predicted: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

const TAPS: u32 = 2u;
const GROUP: u32 = 16u;

// Side 0 runs between a norm and a projection. Side 1 reads projection outputs
// and writes hidden states, which keep one row per token.
fn slots(tokens: u32, token: u32, column: u32) -> vec4<u32> {
    if (params.side == 0u) {
        return input_slots(tokens, token, column, params.n);
    }
    return token * params.n + column + vec4<u32>(0u, 1u, 2u, 3u);
}

// Mixes each token of a draft block with the one before it. A channel's weight
// is learned, plus an offset that the token predicts for each 16 channels.
@compute @workgroup_size(256)
fn block_conv(
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(global_invocation_id) id: vec3<u32>,
) {
    let width = params.n / 4u;
    if (id.x >= width) {
        return;
    }
    let groups = params.n / GROUP;
    let at = slots(grid.y, id.y, id.x * 4u);
    let weight = params.side * TAPS * width + id.x;
    let offset = (id.y * 2u + params.side) * TAPS * groups + id.x * 4u / GROUP;
    var value = vec4<f32>(input[at.x], input[at.y], input[at.z], input[at.w])
        * (learned[weight] + predicted[offset]);
    if (id.y > 0u) {
        let last = slots(grid.y, id.y - 1u, id.x * 4u);
        value += vec4<f32>(input[last.x], input[last.y], input[last.z], input[last.w])
            * (learned[weight + width] + predicted[offset + groups]);
    }
    if (params.residual != 0u) {
        value += residual_in[id.y * width + id.x];
    }
    output[at.x] = value.x;
    output[at.y] = value.y;
    output[at.z] = value.z;
    output[at.w] = value.w;
}
