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
@group(0) @binding(3) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> joined: array<f16>;
@group(0) @binding(4) var<storage, read_write> heads: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> first: array<vec4<f32>>;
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

fn position(column: u32, row: u32, c: u32) -> vec4<f32> {
    return positions[(row * 32u + column) * WIDTH + c];
}

// Adds the position of a patch. The encoder knows 32 by 32 positions, which stretch
// over the whole picture.
@compute @workgroup_size(32)
fn begin(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let place = (vec2<f32>(places[group.x]) + 0.5) * 32.0 / vec2<f32>(params.xy) - 0.5;
    let at = clamp(place, vec2<f32>(), vec2<f32>(31.0));
    let low = vec2<u32>(at);
    let high = min(low + 1u, vec2<u32>(31u));
    let share = fract(at);
    for (var i = 0u; i < 12u; i++) {
        let c = i * 32u + lane;
        let above = mix(position(low.x, low.y, c), position(high.x, low.y, c), share.x);
        let below = mix(position(low.x, high.y, c), position(high.x, high.y, c), share.x);
        x[i] = input[group.x * WIDTH + c] + mix(above, below, share.y);
    }
    normalize_channels(lane);
    for (var i = 0u; i < 12u; i++) {
        first[group.x * WIDTH + i * 32u + lane] = x[i];
    }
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

// Joins the channels of 2 by 2 patches for the adapter.
@compute @workgroup_size(32)
fn merge(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let place = places[group.x];
    let is_empty = place.y == params.y;
    if (is_empty) {
        return;
    }
    for (var i = 0u; i < 12u; i++) {
        x[i] = input[group.x * WIDTH + i * 32u + lane];
    }
    normalize_channels(lane);
    let token = place.y / 2u * params.x / 2u + place.x / 2u;
    let corner = place.y % 2u * 2u + place.x % 2u;
    for (var i = 0u; i < 48u; i++) {
        let channel = (i / 4u * 32u + lane) * 4u + i % 4u;
        let column = channel * 4u + corner;
        let element = token / 8u * HIDDEN * 4u + column / 8u * 8u + token % 8u;
        joined[element * 8u + column % 8u] = f16(x[i / 4u][i % 4u]);
    }
}
