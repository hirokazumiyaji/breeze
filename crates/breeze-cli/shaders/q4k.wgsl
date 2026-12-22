struct Params {
    columns: u32,
    rows: u32,
    first_row: u32,
    chunk_rows: u32,
}

struct Batch {
    position: u32,
    count: u32,
}

// Weights are stored in 64-row tiles. Each tile is split into eight groups of
// eight rows. Headers are ordered even rows then odd rows within each group.
// Codes are ordered by group, row parity, code index and row pair, so the 32
// lanes of a decode warp read one contiguous 512-byte region for each row of
// its row pair.
const TILE_ROWS: u32 = 64u;
const VEC4S_PER_BLOCK: u32 = 576u;
const CODE_PLANE: u32 = 64u;
@group(0) @binding(0) var<storage, read> weights: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<uniform> batch: Batch;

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

fn low(bits: u32, f: Factors) -> vec4<f32> {
    return vec4<f32>(unpack4xU8(bits & 0x0f0f0f0fu)) * f.scale.x - vec4<f32>(f.bias.x);
}

fn high(bits: u32, f: Factors) -> vec4<f32> {
    return vec4<f32>(unpack4xU8(bits & 0xf0f0f0f0u)) * (f.scale.y / 16.0) - vec4<f32>(f.bias.y);
}

fn column(k: u32) -> u32 {
    return (k / 2u) * 16u + (k & 1u) * 4u;
}

fn header_slot(within: u32) -> u32 {
    return (within / 8u) * 8u + (within & 1u) * 4u + (within % 8u) / 2u;
}

fn code_slot(within: u32, plane: u32) -> u32 {
    return CODE_PLANE + (within / 8u) * 64u + (within & 1u) * 32u + plane * 4u
        + (within % 8u) / 2u;
}

const ROWS = 64u;
const THREADS = min(4u * TILE, ROWS);
const LANES_PER_TOKEN = THREADS / TILE;
alias TileVector = vec4<TileScalar>;
alias TileMatrix = mat4x4<TileScalar>;
var<workgroup> rows: array<TileVector, 8u * ROWS>;
var<workgroup> acts: array<TileVector, 8u * TILE>;

fn tile_weights(i: u32) -> mat4x4<f32> {
    let weights = TileMatrix(rows[i], rows[i + 1u], rows[i + 2u], rows[i + 3u]);
    return transpose(mat4x4<f32>(weights));
}

fn tile_inputs(i: u32) -> mat4x4<f32> {
    let inputs = TileMatrix(acts[i], acts[i + 1u], acts[i + 2u], acts[i + 3u]);
    return mat4x4<f32>(inputs);
}

fn store_tile(row: u32, token: u32, acc: mat4x4<f32>) {
    for (var t = 0u; t < 4u; t++) {
        let dst = (token + t) * params.rows + params.first_row + row;
        for (var r = 0u; r < 4u; r++) {
            if (row + r < params.chunk_rows) {
                output[dst + r] = acc[t][r];
            }
        }
    }
}

fn project_tile(first: u32, start: u32, tid: u32) {
    let token = start + tid / LANES_PER_TOKEN;
    let r = (tid % (ROWS / 4u)) * 4u;
    let t = (tid / (ROWS / 4u)) * 4u;
    var a: mat4x4<f32>;
    var b: mat4x4<f32>;
    let blocks = params.columns / 256u;
    let tile_base = (first / TILE_ROWS) * blocks * VEC4S_PER_BLOCK;
    let last = params.chunk_rows - 1u - first;
    for (var k = 0u; k < params.columns / 32u; k++) {
        let block_base = tile_base + (k / 8u) * VEC4S_PER_BLOCK;
        for (var y = tid; y < ROWS; y += THREADS) {
            let within = min(y, last);
            let f = factors(weights[block_base + header_slot(within)], (k / 2u) & 3u);
            let bits = weights[block_base + code_slot(within, k & 7u)];
            for (var i = 0u; i < 4u; i++) {
                let dest = y + i * ROWS;
                rows[dest] = TileVector(low(bits[i], f));
                rows[dest + 4u * ROWS] = TileVector(high(bits[i], f));
            }
        }
        let base = token * (params.columns / 4u) + column(k);
        for (var i = 0u; i < 4u / LANES_PER_TOKEN; i++) {
            let part = (tid % LANES_PER_TOKEN) * (4u / LANES_PER_TOKEN) + i;
            let index = tid / LANES_PER_TOKEN + part * TILE;
            acts[index] = TileVector(x[base + part]);
            acts[index + 4u * TILE] = TileVector(x[base + part + 8u]);
        }
        workgroupBarrier();
        for (var j = 0u; j < 8u; j++) {
            let w = tile_weights(j * ROWS + r);
            a += w * tile_inputs(j * TILE + t);
            if (TILE == 32u) {
                b += w * tile_inputs(j * TILE + t + 16u);
            }
        }
        workgroupBarrier();
    }
    store_tile(first + r, start + t, a);
    if (TILE == 32u) {
        store_tile(first + r, start + t + 16u, b);
    }
}

@compute @workgroup_size(THREADS)
fn prefill(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    project_tile(wg.x * ROWS, wg.y * TILE, tid);
}

@compute @workgroup_size(THREADS)
fn prefill_tail(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    project_tile(wg.x * ROWS, batch.count / 32u * 32u, tid);
}

// Full 64-token tile with 128 threads. Each thread keeps the proven 4-row by
// 8-token accumulator block, while a workgroup stages each weight row once
// for 64 tokens instead of once per 32 tokens.
@compute @workgroup_size(128)
fn prefill64(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let first = wg.x * ROWS;
    let start = wg.y * TILE;
    let r = (tid % (ROWS / 4u)) * 4u;
    let t = (tid / (ROWS / 4u)) * 8u;
    let blocks = params.columns / 256u;
    let tile_base = (first / TILE_ROWS) * blocks * VEC4S_PER_BLOCK;
    let last = params.chunk_rows - 1u - first;
    var a: mat4x4<f32>;
    var b: mat4x4<f32>;
    for (var k = 0u; k < params.columns / 32u; k++) {
        let block_base = tile_base + (k / 8u) * VEC4S_PER_BLOCK;
        // Both halves of the workgroup unpack the same row: one writes the
        // four low-nibble tiles and the other writes the four high-nibble tiles.
        let y = tid % ROWS;
        let upper = tid / ROWS;
        let within = min(y, last);
        let f = factors(weights[block_base + header_slot(within)], (k / 2u) & 3u);
        let bits = weights[block_base + code_slot(within, k & 7u)];
        if (upper == 0u) {
            for (var i = 0u; i < 4u; i++) {
                rows[y + i * ROWS] = TileVector(low(bits[i], f));
            }
        } else {
            for (var i = 0u; i < 4u; i++) {
                rows[y + (i + 4u) * ROWS] = TileVector(high(bits[i], f));
            }
        }
        let token = tid % TILE;
        let half = tid / TILE;
        let base = (start + token) * (params.columns / 4u) + column(k);
        if (half == 0u) {
            for (var part = 0u; part < 4u; part++) {
                acts[token + part * TILE] = TileVector(x[base + part]);
            }
        } else {
            for (var part = 0u; part < 4u; part++) {
                acts[token + (part + 4u) * TILE] = TileVector(x[base + part + 8u]);
            }
        }
        workgroupBarrier();
        for (var j = 0u; j < 8u; j++) {
            let w = tile_weights(j * ROWS + r);
            a += w * tile_inputs(j * TILE + t);
            b += w * tile_inputs(j * TILE + t + 4u);
        }
        workgroupBarrier();
    }
    store_tile(first + r, start + t, a);
    store_tile(first + r, start + t + 4u, b);
}

fn stage_low(row: u32, bits: vec4<u32>, f: Factors) {
    rows[row] = TileVector(low(bits.x, f));
    rows[row + ROWS] = TileVector(low(bits.y, f));
    rows[row + 2u * ROWS] = TileVector(low(bits.z, f));
    rows[row + 3u * ROWS] = TileVector(low(bits.w, f));
}

fn stage_high(row: u32, bits: vec4<u32>, f: Factors) {
    rows[row + 4u * ROWS] = TileVector(high(bits.x, f));
    rows[row + 5u * ROWS] = TileVector(high(bits.y, f));
    rows[row + 6u * ROWS] = TileVector(high(bits.z, f));
    rows[row + 7u * ROWS] = TileVector(high(bits.w, f));
}

fn stage_inputs(slot: u32, base: u32) {
    acts[slot] = TileVector(x[base]);
    acts[slot + TILE] = TileVector(x[base + 1u]);
    acts[slot + 2u * TILE] = TileVector(x[base + 2u]);
    acts[slot + 3u * TILE] = TileVector(x[base + 3u]);
}

fn accumulate(
    j: u32,
    r: u32,
    t: u32,
    a: ptr<function, mat4x4<f32>>,
    b: ptr<function, mat4x4<f32>>,
) {
    let w = tile_weights(j * ROWS + r);
    *a += w * tile_inputs(j * TILE + t);
    *b += w * tile_inputs(j * TILE + t + 4u);
}

// The same tile as prefill64 without counted inner loops, which naga bounds.
// Unrolling speeds up FP16 staging by about 16% but slows FP32 staging down.
@compute @workgroup_size(128)
fn prefill64_unrolled(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let first = wg.x * ROWS;
    let start = wg.y * TILE;
    let r = (tid % (ROWS / 4u)) * 4u;
    let t = (tid / (ROWS / 4u)) * 8u;
    let tile_base = (first / TILE_ROWS) * (params.columns / 256u) * VEC4S_PER_BLOCK;
    let y = tid % ROWS;
    let within = min(y, params.chunk_rows - 1u - first);
    let token = tid % TILE;
    let upper = tid >= ROWS;
    var a: mat4x4<f32>;
    var b: mat4x4<f32>;
    for (var k = 0u; k < params.columns / 32u; k++) {
        let block_base = tile_base + (k / 8u) * VEC4S_PER_BLOCK;
        let f = factors(weights[block_base + header_slot(within)], (k / 2u) & 3u);
        let bits = weights[block_base + code_slot(within, k & 7u)];
        let base = (start + token) * (params.columns / 4u) + column(k);
        if (upper) {
            stage_high(y, bits, f);
            stage_inputs(token + 4u * TILE, base + 8u);
        } else {
            stage_low(y, bits, f);
            stage_inputs(token, base);
        }
        workgroupBarrier();
        accumulate(0u, r, t, &a, &b);
        accumulate(1u, r, t, &a, &b);
        accumulate(2u, r, t, &a, &b);
        accumulate(3u, r, t, &a, &b);
        accumulate(4u, r, t, &a, &b);
        accumulate(5u, r, t, &a, &b);
        accumulate(6u, r, t, &a, &b);
        accumulate(7u, r, t, &a, &b);
        workgroupBarrier();
    }
    store_tile(first + r, start + t, a);
    store_tile(first + r, start + t + 4u, b);
}

@compute @workgroup_size(THREADS)
fn prefill_after64(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let offset = batch.count / 64u * 64u;
    project_tile(wg.x * ROWS, offset + wg.y * TILE, tid);
}
