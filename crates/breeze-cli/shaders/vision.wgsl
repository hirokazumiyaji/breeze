enable f16;

// The steps of Muse's picture encoder around its products and its attention. A
// workgroup serves one patch, or one token of the adapter, with one subgroup.
const HIDDEN = 1536u;
const WIDTH = HIDDEN / 4u;
// Pairs of channels turn together. A head has 24 vectors of two pairs.
const HEAD = 24u;

@group(0) @binding(0) var<storage, read> input: array<vec4<f32>>;
// A bias for each channel. Those of a norm follow its scales.
@group(0) @binding(1) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> packed: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> hidden: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> places: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> turns: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> heads: array<vec4<f16>>;
@group(0) @binding(7) var<uniform> params: vec4<u32>;

// The channels of a patch that a lane holds.
var<private> x: array<vec4<f32>, 12>;

fn normalize_channels(lane: u32) {
    var sum = vec4<f32>();
    for (var i = 0u; i < 12u; i++) {
        sum += x[i];
    }
    let mean = subgroupAdd(dot(sum, vec4<f32>(1.0))) / f32(HIDDEN);
    var squares = 0.0;
    for (var i = 0u; i < 12u; i++) {
        x[i] -= mean;
        squares += dot(x[i], x[i]);
    }
    let scale = inverseSqrt(subgroupAdd(squares) / f32(HIDDEN) + 1e-5);
    for (var i = 0u; i < 12u; i++) {
        let c = i * 32u + lane;
        x[i] = x[i] * scale * weights[c] + weights[WIDTH + c];
    }
}

// Where a product finds four neighboring columns of a token.
fn packed_slot(token: u32, columns: u32, c: u32) -> u32 {
    return (token / 8u * columns + c / 2u * 8u + token % 8u) * 2u + c % 2u;
}

@compute @workgroup_size(32)
fn norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    for (var i = 0u; i < 12u; i++) {
        x[i] = input[group.x * WIDTH + i * 32u + lane];
    }
    normalize_channels(lane);
    for (var i = 0u; i < 12u; i++) {
        packed[packed_slot(group.x, HIDDEN, i * 32u + lane)] = vec4<f16>(x[i]);
    }
}

// Orders queries, keys or values by head. Half of the pairs of queries and keys
// turn by the column of the patch, the others by its row.
@compute @workgroup_size(32)
fn split(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let tokens = params.x;
    let rotate = params.y != 0u;
    for (var c = lane; c < WIDTH; c += 32u) {
        var value = input[group.x * WIDTH + c] + weights[c];
        let i = c % HEAD;
        if (rotate) {
            let turn = turns[places[group.x][i / 12u] * 12u + i % 12u];
            value = value * turn.xxzz + vec4<f32>(-value.y, value.x, -value.w, value.z) * turn.yyww;
        }
        heads[(c / HEAD * tokens + group.x) * HEAD + i] = vec4<f16>(value);
    }
}

@compute @workgroup_size(32)
fn add(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    for (var c = lane; c < WIDTH; c += 32u) {
        hidden[group.x * WIDTH + c] += input[group.x * WIDTH + c] + weights[c];
    }
}

// x * (1 + erf(x / sqrt(2))) / 2 with formula 7.1.26 of Abramowitz and Stegun.
@compute @workgroup_size(32)
fn gelu(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let columns = params.x;
    for (var c = lane; c < columns / 4u; c += 32u) {
        let value = input[group.x * columns / 4u + c] + weights[c];
        let z = abs(value) * 0.70710678;
        let t = 1.0 / (1.0 + 0.3275911 * z);
        let series = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        let erf = sign(value) * (1.0 - series * exp(-z * z));
        packed[packed_slot(group.x, columns, c)] = vec4<f16>(0.5 * value * (1.0 + erf));
    }
}
