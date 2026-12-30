// lib.rs describes the buffers. An element of theirs holds eight FP16 channels.
constant uint HIDDEN = 1536;
constant uint HEAD_DIM = 96;
constant uint BLOCKS = HEAD_DIM / 8;
constant uint TILE = 64;
// A step of the attention covers half a tile of keys.
constant uint KEYS = 32;

// Each simdgroup answers eight queries of one head.
kernel void window_attention(
    device const uint4 *q [[buffer(0)]],
    device const uint4 *k [[buffer(1)]],
    device const uint4 *v [[buffer(2)]],
    device const uint4 *tiles [[buffer(3)]],
    device half2 *output [[buffer(4)]],
    constant uint4 &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 keys[KEYS * BLOCKS];
    threadgroup uint4 values[KEYS * BLOCKS];
    // A lane holds one row and two neighboring columns of each matrix.
    const uint r = lane / 16 * 4 + lane / 2 % 4;
    const uint pair = lane / 8 % 2 * 2 + lane % 2;
    const uint first_query = group.x * 32 + simdgroup * 8;
    const uint head = group.y * params.x;
    const uint4 window = tiles[first_query / TILE];

    simdgroup_half8x8 query[BLOCKS];
    simdgroup_float8x8 sums[BLOCKS];
    device const half *from = (device const half *)(q + (head + first_query) * BLOCKS);
    #pragma clang loop unroll(full)
    for (uint c = 0; c < BLOCKS; c++) {
        simdgroup_load(query[c], from + c * 8, HEAD_DIM);
        sums[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const float scale = rsqrt(float(HEAD_DIM));
    float best = -INFINITY, total = 0.0f;
    for (uint step = window.x * 2; step < window.y * 2; step++) {
        const uint base = step % 2 * KEYS;
        const uint real = tiles[step / 2].z;
        if (real <= base) {
            continue;
        }
        const uint row = (head + step * KEYS) * BLOCKS + tid;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 3; i++) {
            keys[tid + i * 128] = k[row + i * 128];
            values[tid + i * 128] = v[row + i * 128];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 matrix;
        simdgroup_float8x8 scores[KEYS / 8];
        #pragma clang loop unroll(full)
        for (uint b = 0; b < KEYS / 8; b++) {
            scores[b] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint c = 0; c < BLOCKS; c++) {
                threadgroup const half *at = (threadgroup const half *)keys + b * 8 * HEAD_DIM + c * 8;
                simdgroup_load(matrix, at, HEAD_DIM, ulong2(0), true);
                simdgroup_multiply_accumulate(scores[b], query[c], matrix, scores[b]);
            }
        }
        // The largest score so far keeps the exponentials in range.
        float top = best;
        float2 score[KEYS / 8];
        #pragma clang loop unroll(full)
        for (uint b = 0; b < KEYS / 8; b++) {
            const uint2 key = base + b * 8 + pair * 2 + uint2(0, 1);
            score[b] = select(float2(-INFINITY), held(scores[b]) * scale, key < real);
            top = max(top, max(score[b].x, score[b].y));
        }
        top = max(top, simd_shuffle_xor(top, 1));
        top = max(top, simd_shuffle_xor(top, 8));
        const float decay = exp(best - top);
        best = top;
        float sum = 0.0f;
        half2 weight[KEYS / 8];
        #pragma clang loop unroll(full)
        for (uint b = 0; b < KEYS / 8; b++) {
            const float2 share = exp(score[b] - top);
            sum += share.x + share.y;
            weight[b] = half2(share);
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        total = total * decay + sum;
        if (simd_any(decay < 1.0f)) {
            #pragma clang loop unroll(full)
            for (uint c = 0; c < BLOCKS; c++) {
                held(sums[c]) *= decay;
            }
        }
        #pragma clang loop unroll(full)
        for (uint b = 0; b < KEYS / 8; b++) {
            const simdgroup_half8x8 weights = matrix_of(weight[b]);
            #pragma clang loop unroll(full)
            for (uint c = 0; c < BLOCKS; c++) {
                threadgroup const half *at = (threadgroup const half *)values + b * 8 * HEAD_DIM + c * 8;
                simdgroup_load(matrix, at, HEAD_DIM);
                simdgroup_multiply_accumulate(sums[c], weights, matrix, sums[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device half2 *to = output + (first_query / 8 * HIDDEN + group.y * HEAD_DIM) * 4;
    #pragma clang loop unroll(full)
    for (uint c = 0; c < BLOCKS; c++) {
        to[(c * 8 + r) * 4 + pair] = half2(held(sums[c]) / total);
    }
}
