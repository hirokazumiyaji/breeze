struct Params {
    head_dim: u32,
    num_heads: u32,
    num_kv_heads: u32,
    window: u32,
    slots: u32,
    kv_dim: u32,
    q_dim: u32,
    scale: f32,
}

struct Batch {
    position: u32,
    tokens: u32,
    splits: u32,
}

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> keys: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gate: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> output: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<uniform> batch: Batch;
// Where the KV cache has each tile of the text.
@group(0) @binding(7) var<storage, read> tiles: array<u32>;

const TILE: u32 = 64u;

// Covers heads of up to 128 channels, one query per workgroup. Muse Glimmer
// 1.5 has the head shape that the much faster attention.metal needs.
@compute @workgroup_size(32)
fn attention(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let width = params.head_dim / 4u;
    let used = lane < width;
    let channel = min(lane, width - 1u);
    let row = wg.x * width + channel;
    let source = wg.y * params.q_dim / 4u + row;
    let query = select(vec4<f32>(0.0), q[source] * params.scale, used);
    let cached = wg.x / (params.num_heads / params.num_kv_heads) * width + channel;

    let position = batch.position + wg.y;
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var key = position + 1u - min(position + 1u, params.window); key <= position; key++) {
        let place = (tiles[key / TILE] * TILE + key % TILE) % params.slots;
        let slot = place * params.kv_dim / 4u + cached;
        // Loading a model checks that scores are small enough to exponentiate.
        let weight = exp(subgroupAdd(dot(query, keys[slot])));
        sum += values[slot] * weight;
        total += weight;
    }
    if (used) {
        let gate_row = (wg.y * 2u * (params.q_dim + params.kv_dim) + params.q_dim + 2u * params.kv_dim) / 4u;
        output[source] = sum / total / (1.0 + exp(-gate[gate_row + row]));
    }
}
