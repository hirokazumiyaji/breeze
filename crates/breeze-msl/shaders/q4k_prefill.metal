#include <metal_stdlib>
using namespace metal;

struct Params {
    uint columns;
    uint rows;
    uint first_row;
    uint chunk_rows;
};

// The weight layout is described in q4k.wgsl. Every dispatch covers whole tiles.
constant uint ROWS = 64;
constant uint TOKENS = 32;
constant uint SPAN = 32;
constant uint WORDS_PER_BLOCK = 576;

half4 dequantize(uint codes, float scale, float bias) {
    return half4(float4(as_type<uchar4>(codes)) * scale - bias);
}

// Each simdgroup accumulates 16 rows by 32 tokens in FP32 from FP16 operands.
kernel void prefill(
    device const uint4 *weights [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Params &params [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half4 rows[ROWS * SPAN / 4];
    threadgroup half4 acts[TOKENS * SPAN / 4];

    const uint first = group.x * ROWS;
    const uint start = group.y * TOKENS;
    const uint row = tid % ROWS;
    const uint tile = group.x * (params.columns / 256) * WORDS_PER_BLOCK;
    const uint header = tile + (row / 8) * 8 + (row & 1) * 4 + (row % 8) / 2;
    const uint code = tile + 64 + (row / 8) * 64 + (row & 1) * 32 + (row % 8) / 2;
    const bool high = tid >= ROWS;
    const uint nibble = high ? 4 : 0;
    const uint token = tid / 4;
    const uint part = tid % 4;

    simdgroup_float8x8 acc[4][2];
    for (uint t = 0; t < 4; t++) {
        acc[t][0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        acc[t][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (uint k = 0; k < params.columns / SPAN; k++) {
        const uint block = (k / 8) * WORDS_PER_BLOCK;
        const uint4 h = weights[header + block];
        const uint4 codes = (weights[code + block + (k & 7) * 4] >> nibble) & 0x0f0f0f0fu;
        const float2 d = float2(as_type<half2>(h.x));
        const uint pair = (k / 2) & 3;
        const uint3 packed = h.yzw >> ((pair & 1) * 16 + nibble * 2);
        const uint2 factor = pair >= 2
            ? (uint2(packed.z, packed.z >> 4) & 15) | ((packed.xy >> 2) & 48)
            : packed.xy & 63;
        const float scale = d.x * float(factor.x);
        const float bias = d.y * float(factor.y);
        threadgroup half4 *staged = rows + row * (SPAN / 4) + nibble;
        staged[0] = dequantize(codes.x, scale, bias);
        staged[1] = dequantize(codes.y, scale, bias);
        staged[2] = dequantize(codes.z, scale, bias);
        staged[3] = dequantize(codes.w, scale, bias);
        const uint source = (start + token) * (params.columns / 4) + (k / 2) * 16 + (k & 1) * 4 + part;
        acts[token * (SPAN / 4) + part] = half4(x[source]);
        acts[token * (SPAN / 4) + part + 4] = half4(x[source + 8]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *w = (threadgroup const half *)rows + simdgroup * 16 * SPAN;
        threadgroup const half *a = (threadgroup const half *)acts;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < SPAN; c += 8) {
            simdgroup_half8x8 w0, w1;
            simdgroup_load(w0, w + c, SPAN, ulong2(0), true);
            simdgroup_load(w1, w + 8 * SPAN + c, SPAN, ulong2(0), true);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 4; t++) {
                simdgroup_half8x8 inputs;
                simdgroup_load(inputs, a + t * 8 * SPAN + c, SPAN);
                simdgroup_multiply_accumulate(acc[t][0], inputs, w0, acc[t][0]);
                simdgroup_multiply_accumulate(acc[t][1], inputs, w1, acc[t][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *result = output + start * params.rows + params.first_row + first + simdgroup * 16;
    for (uint t = 0; t < 4; t++) {
        simdgroup_store(acc[t][0], result + t * 8 * params.rows, params.rows);
        simdgroup_store(acc[t][1], result + t * 8 * params.rows + 8, params.rows);
    }
}
