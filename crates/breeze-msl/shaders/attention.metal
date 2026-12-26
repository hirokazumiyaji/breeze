#include <metal_stdlib>
using namespace metal;

// attention() in lib.rs defines Cached, DRAFT and LANES ahead of this source.
typedef vec<Cached, 2> Cached2;
typedef vec<Cached, 4> Cached4;

struct Params {
    uint head_dim;
    uint num_heads;
    uint num_kv_heads;
    uint window;
    uint slots;
    uint kv_dim;
    uint q_dim;
    float scale;
};

// See batch.wgsl.
struct Run {
    uint position;
    uint row;
    uint count;
    uint tiles;
};

struct Batch {
    uint tokens;
    uint splits;
    uint length;
    uint padding;
    Run runs[64];
};

// Each simdgroup scores eight queries that share their keys: eight tokens of
// one head, or eight heads of a token that makes up a run. The keys are split to
// fill the GPU, and merge_attention adds up the partial sums.
constant uint QUERIES = 8;
constant uint TILE = 64;
constant uint HEAD_DIM = 128;
constant uint BLOCKS = HEAD_DIM / 8;
// A partial holds the total weight of each query, padding, and the sums.
constant uint TOTALS = 16;
constant uint PARTIAL = TOTALS + QUERIES * HEAD_DIM;
constant uint MERGED = 4;

struct Queries {
    uint token;
    uint head;
    uint token_step;
    uint head_step;
    uint partials;
    uint partial_step;
};

static Queries queries(uint unit, uint tile, constant Params &params, constant Batch &batch) {
    const bool single = batch.length == 1;
    const uint units = single ? params.num_heads / QUERIES : params.num_heads;
    const uint outputs = (batch.tokens + QUERIES - 1) / QUERIES * QUERIES * params.q_dim;
    return {
        batch.runs[tile].row,
        single ? unit * QUERIES : unit,
        single ? 0u : 1u,
        single ? 1u : 0u,
        outputs + (tile * batch.splits * units + unit) * PARTIAL,
        units * PARTIAL,
    };
}

// The two elements that a lane holds of an 8 by 8 matrix.
template <typename T>
static thread vec<T, 2> &held(thread simdgroup_matrix<T, 8, 8> &matrix) {
    return reinterpret_cast<thread vec<T, 2> &>(matrix.thread_elements());
}

template <typename T>
static simdgroup_matrix<T, 8, 8> matrix_of(vec<T, 2> values) {
    simdgroup_matrix<T, 8, 8> matrix;
    held(matrix) = values;
    return matrix;
}

// qk_rope_kv.wgsl orders the channels so that every lane reads neighbors.
kernel void attention(
    device const float *q [[buffer(0)]],
    device const Cached4 *keys [[buffer(1)]],
    device const Cached4 *values [[buffer(2)]],
    device float *output [[buffer(4)]],
    constant Params &params [[buffer(5)]],
    constant Batch &batch [[buffer(6)]],
    constant uint *tiles [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // A lane holds one row and two neighboring columns of each matrix.
    const uint r = lane / 16 * 4 + lane / 2 % 4;
    const uint pair = lane / 8 % 2 * 2 + lane % 2;
    const Queries own = queries(group.x, group.y, params, batch);
    const uint channels = own.head / (params.num_heads / params.num_kv_heads) * HEAD_DIM;
    const uint step = own.token_step * params.q_dim + own.head_step * HEAD_DIM;
    device const float *from = q + own.token * params.q_dim + own.head * HEAD_DIM + pair * 2 * step + r / 2 * 32 + r % 2;

    simdgroup_float8x8 query[BLOCKS];
    simdgroup_float8x8 sums[BLOCKS];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < BLOCKS; c++) {
        query[c] = matrix_of(float2(from[c * 2], from[c * 2 + step]) * params.scale);
        sums[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const Run run = batch.runs[group.y];
    const uint position = run.position;
    const uint2 at = position + (pair * 2 + uint2(0, 1)) * own.token_step;
    // Draft tokens also see the tokens after them in their block.
    const uint2 last = DRAFT ? position + run.count - 1 : at;
    const uint first_block = (position + 1 - min(position + 1, params.window)) / 8;
    const uint blocks = (position + (QUERIES - 1) * own.token_step) / 8 + 1 - first_block;
    float2 total = 0.0f;
    for (uint i = blocks * group.z / batch.splits; i < blocks * (group.z + 1) / batch.splits; i++) {
        const uint first_key = (first_block + i) * 8;
        const uint slot = (tiles[run.tiles + first_key / TILE] * TILE + first_key % TILE) % params.slots;
        device const Cached4 *from_keys = keys + ((slot + r) * params.kv_dim + channels) / 4 + pair * 8;
        device const Cached4 *from_values = values + ((slot + pair * 2) * params.kv_dim + channels) / 4 + r * 4;
        // Loading everything first overlaps the loads with the products.
        Cached4 key[BLOCKS / 2], value[2][BLOCKS / 4];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < BLOCKS / 2; c++) {
            key[c] = from_keys[c];
        }
        #pragma clang loop unroll(full)
        for (uint c = 0; c < BLOCKS / 4; c++) {
            value[0][c] = from_values[c];
            value[1][c] = from_values[c + params.kv_dim / 4];
        }

        // Queries and keys are normalized, so scores are small enough to
        // exponentiate without subtracting their maximum. Loading a model
        // checks the bound.
        simdgroup_float8x8 scores = make_filled_simdgroup_matrix<float, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < BLOCKS / 2; c++) {
            simdgroup_multiply_accumulate(scores, matrix_of(Cached2(key[c].xy)), query[c * 2], scores);
            simdgroup_multiply_accumulate(scores, matrix_of(Cached2(key[c].zw)), query[c * 2 + 1], scores);
        }
        const uint row = first_key + r;
        const float2 weight = select(0.0f, exp(held(scores)), row <= last && row + params.window > at);
        total += weight;
        const simdgroup_float8x8 weights = matrix_of(weight);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < BLOCKS; c++) {
            const Cached2 columns = Cached2(value[0][c / 4][c % 4], value[1][c / 4][c % 4]);
            simdgroup_multiply_accumulate(sums[c], matrix_of(columns), weights, sums[c]);
        }
    }

    total += simd_shuffle_xor(total, 2);
    total += simd_shuffle_xor(total, 4);
    total += simd_shuffle_xor(total, 16);
    device float2 *partial = (device float2 *)(output + own.partials + group.z * own.partial_step);
    if (r == 0) {
        partial[pair] = total;
    }
    #pragma clang loop unroll(full)
    for (uint c = 0; c < BLOCKS; c++) {
        partial[TOTALS / 2 + (r * 4 + pair) * BLOCKS + c] = held(sums[c]);
    }
}

// Each simdgroup finishes 32 channels of eight queries.
kernel void merge_attention(
    device const float *gate [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant Params &params [[buffer(5)]],
    constant Batch &batch [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]
) {
    const uint r = lane / 4;
    const uint pair = lane % 4;
    const Queries own = queries(group.x, group.y, params, batch);
    float2 total = 0.0f;
    float4 low = 0.0f, high = 0.0f;
    // Loading several partials at once overlaps their latency.
    for (uint split = 0; split < batch.splits; split += MERGED) {
        float2 totals[MERGED];
        float4 lows[MERGED], highs[MERGED];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < MERGED; i++) {
            device const float *partial = output + own.partials + min(split + i, batch.splits - 1) * own.partial_step;
            device const float4 *sums = (device const float4 *)(partial + TOTALS) + lane * 8 + simdgroup * 2;
            totals[i] = ((device const float2 *)partial)[pair];
            lows[i] = sums[0];
            highs[i] = sums[1];
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < MERGED; i++) {
            const float used = split + i < batch.splits;
            total += totals[i] * used;
            low += lows[i] * used;
            high += highs[i] * used;
        }
    }

    const uint gate_row = 2 * (params.q_dim + params.kv_dim);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; i++) {
        const uint odd = i % 2;
        const uint c = i / 2;
        const uint index = (pair * 2 + odd) * own.token_step;
        if (index >= batch.runs[group.y].count) {
            // This row may belong to another text.
            continue;
        }
        const uint token = own.token + index;
        const uint head = own.head + (pair * 2 + odd) * own.head_step;
        const uint channel = head * HEAD_DIM + simdgroup * 32 + c * 8 + r;
        float value = (i < 4 ? low[i] : high[i - 4]) / total[odd];
        if (!DRAFT) {
            value /= 1.0f + exp(-gate[token * gate_row + params.q_dim + 2 * params.kv_dim + channel]);
        }
        uint slot = token * params.q_dim + channel;
        if (LANES) {
            // The order that lanes.wgsl describes.
            const uint block = head * HEAD_DIM + simdgroup * 32;
            slot = batch.tokens == 1
                ? block + r / 2 * 8 + c * 2 + r % 2
                : (token / 8 * params.q_dim + block + r * 4 + token % 8 / 2) * 8 + c * 2 + token % 2;
        }
        output[slot] = value;
    }
}
