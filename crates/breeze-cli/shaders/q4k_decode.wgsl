struct Params {
    columns: u32,
    rows: u32,
    first_row: u32,
    chunk_rows: u32,
}

// Weights are stored in 64-row tiles. Each tile is split into eight groups of
// eight rows. Headers are ordered even rows then odd rows within each group.
// Codes are ordered by group, row parity, code index and row pair, so the 32
// lanes of a decode warp read one contiguous 512-byte region for each row of
// its row pair.
//
// Two code words hold 64 columns of a row, the first 32 in the low nibbles.
// Each eight bytes hold two neighboring columns of all four 8-column groups,
// which are the codes that a lane needs to fill its share of 8 by 8 matrices.
const TILE_ROWS: u32 = 64u;
const VEC4S_PER_BLOCK: u32 = 576u;
const CODE_PLANE: u32 = 64u;
@group(0) @binding(0) var<storage, read> weights: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

struct Factors {
    scale: vec2<f32>,
    bias: vec2<f32>,
}

fn factors(header: vec4<u32>, group: u32) -> Factors {
    let d = unpack2x16float(header.x);
    let shift = (group & 1u) * 16u;
    let s = header.y >> shift;
    let m = header.z >> shift;
    let sm = header.w >> shift;
    let scales = select(s & 0x3f3fu, (sm & 0x0f0fu) | ((s >> 2u) & 0x3030u), group >= 2u);
    let mins = select(m & 0x3f3fu, ((sm >> 4u) & 0x0f0fu) | ((m >> 2u) & 0x3030u), group >= 2u);
    return Factors(d.x * vec2<f32>(f32(scales & 63u), f32(scales >> 8u)),
                   d.y * vec2<f32>(f32(mins & 63u), f32(mins >> 8u)));
}

fn header_slot(within: u32) -> u32 {
    return (within / 8u) * 8u + (within & 1u) * 4u + (within % 8u) / 2u;
}

fn code_slot(within: u32, plane: u32) -> u32 {
    return CODE_PLANE + (within / 8u) * 64u + (within & 1u) * 32u + plane * 4u
        + (within % 8u) / 2u;
}

// Unorm conversion scales each byte by 1/255 in the same operation as the
// unpack. The caller folds the inverse into the group scale.
fn code_dot(a: vec4<u32>, b: vec4<u32>, mask: u32, x0: mat4x4<f32>, x1: mat4x4<f32>) -> f32 {
    var sum = unpack4x8unorm(a.x & mask) * x0[0];
    sum = fma(unpack4x8unorm(a.y & mask), x0[1], sum);
    sum = fma(unpack4x8unorm(a.z & mask), x0[2], sum);
    sum = fma(unpack4x8unorm(a.w & mask), x0[3], sum);
    sum = fma(unpack4x8unorm(b.x & mask), x1[0], sum);
    sum = fma(unpack4x8unorm(b.y & mask), x1[1], sum);
    sum = fma(unpack4x8unorm(b.z & mask), x1[2], sum);
    sum = fma(unpack4x8unorm(b.w & mask), x1[3], sum);
    return dot(sum, vec4<f32>(1.0));
}

// The inputs are stored in the order of the codes, see lanes.wgsl.
fn inputs(i: u32) -> mat4x4<f32> {
    return mat4x4<f32>(x[i], x[i + 1u], x[i + 2u], x[i + 3u]);
}

fn input_sum(a: mat4x4<f32>, b: mat4x4<f32>) -> f32 {
    return dot(a[0] + a[1] + a[2] + a[3] + b[0] + b[1] + b[2] + b[3], vec4<f32>(1.0));
}

fn row_dot(
    base: u32,
    within: u32,
    group: u32,
    low0: mat4x4<f32>,
    low1: mat4x4<f32>,
    high0: mat4x4<f32>,
    high1: mat4x4<f32>,
    sums: vec2<f32>,
) -> f32 {
    let f = factors(weights[base + header_slot(within)], group);
    let a = weights[base + code_slot(within, 2u * group)];
    let b = weights[base + code_slot(within, 2u * group + 1u)];
    let codes = vec2<f32>(code_dot(a, b, 0x0f0f0f0fu, low0, low1),
                          code_dot(a, b, 0xf0f0f0f0u, high0, high1));
    return dot(f.scale * vec2<f32>(255.0, 255.0 / 16.0), codes) - dot(f.bias, sums);
}

// Each lane covers four rows so they share one read of the inputs. A warp spans
// DECODE_ROWS rows and splits the columns with the other warps. A 40-core GPU
// is fastest with about 600 warps per dispatch: fewer leave cores idle and more
// evict each other's inputs. The caller picks DECODE_ROWS and DECODE_WARPS to
// land near that count. Apple GPUs run 32 lanes per warp.
const ROW_GROUPS: u32 = DECODE_ROWS / 4u;
const PARTS: u32 = DECODE_WARPS * 32u / ROW_GROUPS;
var<workgroup> partials: array<vec4<f32>, ROW_GROUPS * DECODE_WARPS>;

@compute @workgroup_size(DECODE_WARPS * 32u)
fn decode(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_id) subgroup: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let blocks = params.columns / 256u;
    let row = wg.x * DECODE_ROWS + (lane % ROW_GROUPS) * 4u;
    let part = (subgroup * 32u + lane) / ROW_GROUPS;
    let tile_base = (row / TILE_ROWS) * blocks * VEC4S_PER_BLOCK;
    let within = row % TILE_ROWS;
    var acc = vec4<f32>(0.0);
    for (var pair = part; pair < params.columns / 64u; pair += PARTS) {
        let base = tile_base + (pair / 4u) * VEC4S_PER_BLOCK;
        let group = pair & 3u;
        let input_base = pair * 16u;
        let low0 = inputs(input_base);
        let low1 = inputs(input_base + 4u);
        let high0 = inputs(input_base + 8u);
        let high1 = inputs(input_base + 12u);
        let sums = vec2<f32>(input_sum(low0, low1), input_sum(high0, high1));
        // A counted loop here costs about 15% because naga bounds every loop.
        acc[0] += row_dot(base, within, group, low0, low1, high0, high1, sums);
        acc[1] += row_dot(base, within + 1u, group, low0, low1, high0, high1, sums);
        acc[2] += row_dot(base, within + 2u, group, low0, low1, high0, high1, sums);
        acc[3] += row_dot(base, within + 3u, group, low0, low1, high0, high1, sums);
    }
    acc += subgroupShuffleXor(acc, 16u);
    if (ROW_GROUPS == 8u) {
        acc += subgroupShuffleXor(acc, 8u);
    }
    if (lane < ROW_GROUPS) {
        partials[subgroup * ROW_GROUPS + lane] = acc;
    }
    workgroupBarrier();
    if (part == 0u) {
        for (var i = 1u; i < DECODE_WARPS; i++) {
            acc += partials[i * ROW_GROUPS + lane];
        }
        let dst = params.first_row + row;
        for (var r = 0u; r < 4u && row + r < params.chunk_rows; r++) {
            output[dst + r] = acc[r];
        }
    }
}
