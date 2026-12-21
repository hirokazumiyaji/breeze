struct Params {
    columns: u32,
    rows: u32,
    first_row: u32,
    chunk_rows: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

struct Pair {
    low: vec4<f32>,
    high: vec4<f32>,
    column: u32,
}

fn affine(row: u32, word: u32) -> Pair {
    let base = (row * ((params.columns + 63u) / 64u) + word / 8u) * 9u;
    let scale_min = unpack2x16float(weights[base]);
    let bits = weights[base + 1u + word % 8u];
    let shifts = vec4<u32>(0u, 4u, 8u, 12u);
    let lo = (vec4<u32>(bits) >> shifts) & vec4<u32>(15u);
    let hi = (vec4<u32>(bits >> 16u) >> shifts) & vec4<u32>(15u);
    return Pair(vec4<f32>(lo) * scale_min.x + vec4<f32>(scale_min.y),
                vec4<f32>(hi) * scale_min.x + vec4<f32>(scale_min.y), word * 8u);
}

fn load4(base: u32) -> vec4<f32> {
    return vec4<f32>(x[base], x[base + 1u], x[base + 2u], x[base + 3u]);
}

@compute @workgroup_size(32)
fn project(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) width: u32,
) {
    var acc: array<f32, TILE>;
    let row = wg.x;
    for (var word = lane; word * 8u < params.columns; word += min(width, 32u)) {
        let w = affine(row, word);
        for (var t = 0u; t < TILE; t++) {
            let base = (wg.y * TILE + t) * params.columns + w.column;
            if (w.column + 8u > params.columns) {
                for (var j = 0u; j < params.columns - w.column; j++) {
                    acc[t] += x[base + j] * select(w.low, w.high, j >= 4u)[j % 4u];
                }
            } else {
                acc[t] += dot(w.low, load4(base)) + dot(w.high, load4(base + 4u));
            }
        }
    }
    for (var t = 0u; t < TILE; t++) {
        let sum = subgroupAdd(acc[t]);
        if (tid == 0u) {
            output[(wg.y * TILE + t) * params.rows + params.first_row + row] = sum;
        }
    }
}
