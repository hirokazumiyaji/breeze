#include <metal_stdlib>
using namespace metal;

struct Params {
    uint columns;
    uint rows;
    uint first_row;
    uint chunk_rows;
};

constant uint Q4_K = 0;
constant uint HALF = 1;
constant uint Q4_1 = 2;
constant uint Q8_0 = 3;

// q4k_decode.wgsl describes the layout of Q4_K weights, pack.wgsl that of their
// activations and lib.rs those of the others. Every dispatch covers whole tiles.
constant uint ROWS = 64;
constant uint TOKENS = 64;
// Matrix products and FP16 arithmetic use separate pipes that run at the same
// time, so the last tokens of a tile use FP16 instead of a matrix product.
constant uint MATRIX_TOKENS = 48;
// How many words the weights of 32 columns take.
constant uint WORDS = WEIGHTS == Q4_K ? 72 : WEIGHTS == HALF ? 256 : WEIGHTS == Q4_1 ? 80 : 136;

kernel void prefill(
    device const uint4 *weights [[buffer(0)]],
    device const uint4 *x [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Params &params [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]
) {
    // Each element holds eight FP16 columns.
    threadgroup uint4 rows[4 * ROWS];
    threadgroup uint4 acts[4 * TOKENS];

    const uint start = group.y * TOKENS;
    device float *result = output + start * params.rows + params.first_row + group.x * ROWS;
    simdgroup_float8x8 products[MATRIX_TOKENS / 8][2];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < MATRIX_TOKENS / 8; t++) {
        products[t][0] = products[t][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const uint token = MATRIX_TOKENS + simdgroup * 4;
    float2 sums[4];
    half2 partial[4];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4; t++) {
        sums[t] = 0.0f;
        partial[t] = 0.0h;
    }

    const uint row = tid % ROWS;
    const bool high = tid >= ROWS;
    device const uint4 *tile = weights + group.x * (params.columns / 32) * WORDS;
    device const uint4 *headers = tile + (row / 8) * 8 + (row & 1) * 4 + (row % 8) / 2;
    device const uint4 *codes = tile + 64 + (row / 8) * 64 + (row & 1) * 32 + (row % 8) / 2;
    device const uint4 *inputs = x + (start / 8 + tid / 32) * params.columns + tid % 32;
    threadgroup half4 *staged = (threadgroup half4 *)rows + row * 2 + high;
    // Codes centered on zero convert to exact FP16 multiples of 129 / 16384. Read
    // as q / 255, the odd codes from 9 up would all round up and bias the sums.
    const uint nibbles = high ? 0xf0f0f0f0u : 0x0f0f0f0fu;
    const uint offset = high ? 0x08080808u : 0x78787878u;
    const float center = high ? 7.5f : 8.0f;
    const float unit = high ? 1024.0f / 129.0f : 16384.0f / 129.0f;
    half2 scales, biases;
    for (uint k = 0; k < params.columns / 32; k++) {
        if (WEIGHTS == Q4_K) {
            const uint block = (k / 8) * 8 * WORDS;
            if (k % 4 == 0) {
                const uint4 h = headers[block];
                const uint s = k & 4 ? (h.w & 0x0f0f0f0fu) | ((h.y & 0xc0c0c0c0u) >> 2) : h.y & 0x3f3f3f3fu;
                const uint m = k & 4 ? ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z & 0xc0c0c0c0u) >> 2) : h.z & 0x3f3f3f3fu;
                const float2 d = float2(as_type<half2>(h.x)) * 255.0f;
                const float4 scale = unpack_unorm4x8_to_float(s) * d.x;
                const float4 bias = scale * center - unpack_unorm4x8_to_float(m) * d.y;
                scales = half2((high ? scale.yw : scale.xz) * unit);
                biases = half2(high ? bias.yw : bias.xz);
            }
            const half4 scale = half4(k & 2 ? scales.y : scales.x);
            const half4 bias = half4(k & 2 ? biases.y : biases.x);
            const uint4 bits = ((codes[block + (k & 7) * 4] & nibbles) + offset) ^ 0x80808080u;
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4; c++) {
                staged[c * 2 * ROWS] = fma(unpack_snorm4x8_to_half(bits[c]), scale, bias);
            }
        } else if (WEIGHTS == HALF) {
            rows[tid] = tile[k * WORDS + tid];
            rows[tid + 128] = tile[k * WORDS + tid + 128];
        } else {
            device const uint4 *block = tile + k * WORDS;
            half4 scale, bias = 0.0h;
            uint4 bits;
            if (WEIGHTS == Q4_1) {
                const float2 header = float2(((device const half2 *)block)[row]);
                scale = half(header.x * unit);
                bias = half(header.y + header.x * center);
                bits = ((block[16 + row] & nibbles) + offset) ^ 0x80808080u;
            } else {
                scale = half(((device const half *)block)[row] * 127.0f);
                bits = block[8 + row * 2 + high];
            }
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4; c++) {
                const uint element = (high * 2 + c / 2) * ROWS + row;
                ((threadgroup half4 *)rows)[element * 2 + c % 2] = fma(unpack_snorm4x8_to_half(bits[c]), scale, bias);
            }
        }
        acts[tid] = inputs[k * 32];
        acts[tid + 128] = inputs[k * 32 + 4 * params.columns];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++) {
            const uint4 even = rows[c * ROWS + lane * 2];
            const uint4 odd = rows[c * ROWS + lane * 2 + 1];
            uint4 values[4];
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 4; t++) {
                values[t] = acts[token / 8 * 32 + c * 8 + token % 8 + t];
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; i++) {
                const half2 first = as_type<half2>(even[i]), second = as_type<half2>(odd[i]);
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; t++) {
                    partial[t] = fma(half2(first.x, second.x), half2(as_type<half2>(values[t][i]).x), partial[t]);
                }
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; t++) {
                    partial[t] = fma(half2(first.y, second.y), half2(as_type<half2>(values[t][i]).y), partial[t]);
                }
            }
            if (c % 2 == 1) {
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; t++) {
                    sums[t] += float2(partial[t]);
                    partial[t] = 0.0h;
                }
            }
        }
        threadgroup const half *w = (threadgroup const half *)rows + simdgroup * 128;
        threadgroup const half *a = (threadgroup const half *)acts;
        simdgroup_half8x8 w0, w1, in;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++) {
            simdgroup_load(w0, w + c * 8 * ROWS, 8, ulong2(0), true);
            simdgroup_load(w1, w + c * 8 * ROWS + 64, 8, ulong2(0), true);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < MATRIX_TOKENS / 8; t++) {
                simdgroup_load(in, a + t * 256 + c * 64, 8);
                simdgroup_multiply_accumulate(products[t][0], in, w0, products[t][0]);
                simdgroup_multiply_accumulate(products[t][1], in, w1, products[t][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint t = 0; t < MATRIX_TOKENS / 8; t++) {
        simdgroup_store(products[t][0], result + t * 8 * params.rows + simdgroup * 16, params.rows);
        simdgroup_store(products[t][1], result + t * 8 * params.rows + simdgroup * 16 + 8, params.rows);
    }
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4; t++) {
        *(device float2 *)(result + (token + t) * params.rows + lane * 2) = sums[t];
    }
}
