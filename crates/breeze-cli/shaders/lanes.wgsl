// The Q4_K kernels read projection inputs in the order that they compute them.
// A single token follows the codes of a row (q4k_decode.wgsl). Batches run on
// matrix instructions (q4k_batch.metal), where one lane holds two tokens and
// four of every 32 columns and reads them from consecutive addresses.
//
// Returns the positions of four neighboring columns.
fn input_slots(tokens: u32, token: u32, column: u32, columns: u32) -> vec4<u32> {
    if (!LANES) {
        return token * columns + column + vec4<u32>(0u, 1u, 2u, 3u);
    }
    let group = column / 32u * 32u;
    let part = column % 32u / 8u * 2u;
    if (tokens == 1u) {
        return group + column % 8u * 4u + part + vec4<u32>(0u, 1u, 8u, 9u);
    }
    let lane = column % 8u * 4u + token % 8u / 2u;
    return (token / 8u * columns + group + lane) * 8u + part + token % 2u + vec4<u32>(0u, 32u, 64u, 96u);
}
