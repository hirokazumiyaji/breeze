#include <metal_stdlib>
using namespace metal;

struct Params {
    uint columns;
    uint rows;
    uint first_row;
    uint chunk_rows;
};

// q4k_decode.wgsl describes the weight layout and lanes.wgsl the activation
// layout. Each simdgroup takes every SIMDGROUPS-th block of 256 columns.
constant uint SIMDGROUPS = 13;
constant uint ROWS = 16;
constant uint TOKENS = 8;
constant uint WORDS_PER_BLOCK = 576;

// The two elements that this lane holds of an 8 by 8 matrix. Filling them in
// place avoids a round trip through threadgroup memory.
static thread float2 &held(thread simdgroup_float8x8 &matrix) {
    return reinterpret_cast<thread float2 &>(matrix.thread_elements());
}

static simdgroup_float8x8 matrix_of(float2 values) {
    simdgroup_float8x8 matrix;
    held(matrix) = values;
    return matrix;
}

kernel void project_batch(
    device const uint4 *weights [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Params &params [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float2 partials[SIMDGROUPS][ROWS / 8][32];

    // A lane holds one row and two neighboring columns of each matrix.
    const uint r = lane / 16 * 4 + lane / 2 % 4;
    const uint pair = lane / 8 % 2 * 2 + lane % 2;
    const uint base = group.x * ROWS;
    const uint blocks = params.columns / 256;
    device const uint4 *tile = weights + base / 64 * blocks * WORDS_PER_BLOCK + r % 2 * 4 + r / 2;
    device const uint4 *headers = tile + base % 64;
    device const uint2 *codes =
        (device const uint2 *)(tile + 64 + base % 64 * 8 + r % 2 * 28 + pair / 2 * 4) + pair % 2;
    device const float4 *inputs = x + group.y * TOKENS * params.columns / 4 + (r * 4 + pair) * 2;

    simdgroup_float8x8 sums[ROWS / 8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ROWS / 8; i++) {
        sums[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (uint block = simdgroup; block < blocks; block += SIMDGROUPS) {
        #pragma clang loop unroll(full)
        for (uint half_block = 0; half_block < 2; half_block++) {
            float4 scales[ROWS / 8], biases[ROWS / 8];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < ROWS / 8; i++) {
                const uint4 h = headers[block * WORDS_PER_BLOCK + i * 8];
                const uint s = half_block ? (h.w & 0x0f0f0f0fu) | ((h.y & 0xc0c0c0c0u) >> 2) : h.y & 0x3f3f3f3fu;
                const uint m = half_block ? ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z & 0xc0c0c0c0u) >> 2) : h.z & 0x3f3f3f3fu;
                const float2 d = float2(as_type<half2>(h.x)) * 255.0f;
                scales[i] = unpack_unorm4x8_to_float(s) * (d.x * 255.0f);
                biases[i] = -unpack_unorm4x8_to_float(m) * d.y;
            }
            #pragma clang loop unroll(full)
            for (uint part = 0; part < 4; part++) {
                device const float4 *in = inputs + (block * 8 + half_block * 4 + part) * 64;
                const float4 first = in[0], second = in[1];
                const simdgroup_float8x8 acts[4] = {
                    matrix_of(first.xy), matrix_of(first.zw), matrix_of(second.xy), matrix_of(second.zw)
                };
                #pragma clang loop unroll(full)
                for (uint i = 0; i < ROWS / 8; i++) {
                    const uint2 bits = codes[block * WORDS_PER_BLOCK * 2 + (half_block * 2 + part / 2) * 16 + i * 128];
                    const uint2 q = (part % 2 == 0 ? bits : bits >> 4) & 0x0f0f0f0fu;
                    const float4 a = fma(unpack_unorm4x8_to_float(q.x), scales[i][part], biases[i][part]);
                    const float4 b = fma(unpack_unorm4x8_to_float(q.y), scales[i][part], biases[i][part]);
                    simdgroup_multiply_accumulate(sums[i], matrix_of(a.xy), acts[0], sums[i]);
                    simdgroup_multiply_accumulate(sums[i], matrix_of(a.zw), acts[1], sums[i]);
                    simdgroup_multiply_accumulate(sums[i], matrix_of(b.xy), acts[2], sums[i]);
                    simdgroup_multiply_accumulate(sums[i], matrix_of(b.zw), acts[3], sums[i]);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0; i < ROWS / 8; i++) {
        partials[simdgroup][i][lane] = held(sums[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = base + simdgroup * 8 + r;
    if (simdgroup >= ROWS / 8 || row >= params.chunk_rows) {
        return;
    }
    float2 total = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < SIMDGROUPS; i++) {
        total += partials[i][simdgroup][lane];
    }
    device float *result = output + (group.y * TOKENS + pair * 2) * params.rows + params.first_row + row;
    result[0] = total.x;
    result[params.rows] = total.y;
}
