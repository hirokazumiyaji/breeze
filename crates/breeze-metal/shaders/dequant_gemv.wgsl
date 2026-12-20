struct Params {
    rows: u32,
    columns: u32,
    row_stride: u32,
    group: u32,
    bits: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> activations: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputs: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> partials: array<f32, 256>;
var<workgroup> act_group: array<f32, 64>;

fn f32_from_bf16(bits: u32) -> f32 {
    return bitcast<f32>((bits & 0xffffu) << 16u);
}

fn f32_from_f16(bits: u32) -> f32 {
    let sign = (bits & 0x8000u) << 16u;
    let exponent = (bits >> 10u) & 0x1fu;
    let mantissa = bits & 0x3ffu;
    var result = 0u;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            result = sign;
        } else {
            var normalized = mantissa;
            var shifts = 0u;
            loop {
                if ((normalized & 0x400u) != 0u) {
                    break;
                }
                normalized = normalized << 1u;
                shifts = shifts + 1u;
            }
            result = sign
                | ((113u - shifts) << 23u)
                | ((normalized & 0x3ffu) << 13u);
        }
    } else if (exponent == 0x1fu) {
        result = sign | 0x7f800000u | (mantissa << 13u);
    } else {
        result = sign | ((exponent + 112u) << 23u) | (mantissa << 13u);
    }
    return bitcast<f32>(result);
}

fn load_weight(index: u32) -> u32 {
    var value = 0u;
    if (index < arrayLength(&weights)) {
        value = weights[index];
    }
    return value;
}

fn load_activation(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&activations)) {
        value = activations[index];
    }
    return value;
}

fn reduce_row(row: u32, value: f32, lane: u32) {
    partials[lane] = value;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (lane < stride) {
            partials[lane] = partials[lane] + partials[lane + stride];
        }
        workgroupBarrier();
        if (stride == 1u) {
            break;
        }
        stride = stride / 2u;
    }
    if (lane == 0u) {
        outputs[row] = partials[0];
    }
}

@compute @workgroup_size(64)
fn gemv_bf16(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let row = workgroup.x;
    let lane = local.x;
    var sum = 0.0;
    var column = lane;
    loop {
        if (column >= params.columns) {
            break;
        }
        let byte_offset = row * params.row_stride + column * 2u;
        let word = load_weight(byte_offset / 4u);
        let half = (byte_offset % 4u) * 8u;
        let value = f32_from_bf16((word >> half) & 0xffffu);
        sum = sum + value * load_activation(column);
        column = column + 64u;
    }
    reduce_row(row, sum, lane);
}

fn load_code(base_byte: u32, within: u32, bits: u32) -> u32 {
    let bit_offset = within * bits;
    let byte_offset = base_byte + bit_offset / 8u;
    let shift = bit_offset % 8u;
    let word0 = load_weight(byte_offset / 4u);
    var raw = (word0 >> ((byte_offset % 4u) * 8u)) & 0xffu;
    if (shift + bits > 8u) {
        let next_offset = byte_offset + 1u;
        let word1 = load_weight(next_offset / 4u);
        raw = raw | (((word1 >> ((next_offset % 4u) * 8u)) & 0xffu) << 8u);
    }
    return (raw >> shift) & ((1u << bits) - 1u);
}

@compute @workgroup_size(64)
fn gemv_affine(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let row = workgroup.x;
    let lane = local.x;
    let row_base = row * params.row_stride;
    let group = params.group;
    let bits = params.bits;
    let group_bytes = 4u + (group * bits) / 8u;
    var sum = 0.0;
    var column = lane;
    loop {
        if (column >= params.columns) {
            break;
        }
        let group_index = column / group;
        let within = column % group;
        let group_base = row_base + group_index * group_bytes;
        let header = load_weight(group_base / 4u);
        let scale = f32_from_f16(header & 0xffffu);
        let minimum = f32_from_f16((header >> 16u) & 0xffffu);
        let code = load_code(group_base + 4u, within, bits);
        let value = f32(code) * scale + minimum;
        sum = sum + value * load_activation(column);
        column = column + 64u;
    }
    reduce_row(row, sum, lane);
}

@compute @workgroup_size(256)
fn gemv_affine4_group64(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let row_in_block = local.x >> 3u;
    let lane = local.x & 7u;
    let row = workgroup.x * 32u + row_in_block;
    let row_base = row * params.row_stride;
    let groups = params.columns / 64u;
    var sum = 0.0;
    if (row < params.rows) {
        var group_index = 0u;
        loop {
            if (group_index >= groups) {
                break;
            }
            let group_base = row_base + group_index * 36u;
            let header = weights[group_base / 4u];
            let scale_min = unpack2x16float(header);
            let scale = vec4<f32>(scale_min.x);
            let minimum = vec4<f32>(scale_min.y);
            let word = weights[(group_base + 4u) / 4u + lane];
            let base = group_index * 64u + lane * 8u;
            let act0 = vec4<f32>(
                activations[base],
                activations[base + 1u],
                activations[base + 2u],
                activations[base + 3u],
            );
            let act1 = vec4<f32>(
                activations[base + 4u],
                activations[base + 5u],
                activations[base + 6u],
                activations[base + 7u],
            );
            let codes0 = vec4<f32>(
                f32(word & 15u),
                f32((word >> 4u) & 15u),
                f32((word >> 8u) & 15u),
                f32((word >> 12u) & 15u),
            );
            let codes1 = vec4<f32>(
                f32((word >> 16u) & 15u),
                f32((word >> 20u) & 15u),
                f32((word >> 24u) & 15u),
                f32((word >> 28u) & 15u),
            );
            sum = sum
                + dot(codes0 * scale + minimum, act0)
                + dot(codes1 * scale + minimum, act1);
            group_index = group_index + 1u;
        }
    }
    partials[local.x] = sum;
    workgroupBarrier();
    var stride = 4u;
    loop {
        if (lane < stride) {
            partials[local.x] = partials[local.x] + partials[local.x + stride];
        }
        workgroupBarrier();
        if (stride == 1u) {
            break;
        }
        stride = stride / 2u;
    }
    if (lane == 0u && row < params.rows) {
        outputs[row] = partials[local.x];
    }
}

struct NormParams {
    rows: u32,
    columns: u32,
    row_stride: u32,
    epsilon: f32,
}

@group(1) @binding(0) var<storage, read> norm_weights: array<u32>;
@group(1) @binding(1) var<storage, read> norm_activations: array<f32>;
@group(1) @binding(2) var<storage, read> norm_bias: array<f32>;
@group(1) @binding(3) var<storage, read_write> norm_outputs: array<f32>;
@group(1) @binding(4) var<uniform> norm_params: NormParams;

fn norm_round_bf16(input: f32) -> f32 {
    let bits = bitcast<u32>(input);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if ((bits & 0x007fffffu) != 0u) {
            return bitcast<f32>((bits & 0x80000000u) | 0x7fc00000u);
        }
        return input;
    }
    let lsb = (bits >> 16u) & 1u;
    let rounded = bits + 0x7fffu + lsb;
    return bitcast<f32>(rounded & 0xffff0000u);
}

fn norm_weight_word(index: u32) -> u32 {
    var value = 0u;
    if (index < arrayLength(&norm_weights)) {
        value = norm_weights[index];
    }
    return value;
}

fn norm_activation(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&norm_activations)) {
        value = norm_activations[index];
    }
    return value;
}

fn norm_bias_value(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&norm_bias)) {
        value = norm_bias[index];
    }
    return value;
}

@compute @workgroup_size(64)
fn gemv_bf16_norm(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let row = workgroup.x;
    let lane = local.x;
    if (norm_params.rows == 0u
        || norm_params.columns == 0u
        || norm_params.row_stride == 0u
        || !(norm_params.epsilon > 0.0))
    {
        if (row == 0u) {
            var index = lane;
            loop {
                if (index >= arrayLength(&norm_outputs)) {
                    break;
                }
                norm_outputs[index] = 0.0;
                index = index + 64u;
            }
        }
        return;
    }
    if (row >= norm_params.rows) {
        return;
    }
    var squares = 0.0;
    var column = lane;
    loop {
        if (column >= norm_params.columns) {
            break;
        }
        let activation = norm_activation(column);
        squares = squares + activation * activation;
        column = column + 64u;
    }
    partials[lane] = squares;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (lane < stride) {
            partials[lane] = partials[lane] + partials[lane + stride];
        }
        workgroupBarrier();
        if (stride == 1u) {
            break;
        }
        stride = stride / 2u;
    }
    let variance = partials[0] / f32(norm_params.columns);
    let inverse = inverseSqrt(variance + norm_params.epsilon);
    var sum = 0.0;
    column = lane;
    let row_base = row * norm_params.row_stride;
    loop {
        if (column >= norm_params.columns) {
            break;
        }
        let activation = norm_activation(column);
        let normalized = norm_round_bf16(
            (activation * inverse) * (1.0 + norm_bias_value(column)),
        );
        let byte_offset = row_base + column * 2u;
        let word = norm_weight_word(byte_offset / 4u);
        let half = (byte_offset % 4u) * 8u;
        let weight = norm_round_bf16(f32_from_bf16((word >> half) & 0xffffu));
        sum = sum + weight * normalized;
        column = column + 64u;
    }
    partials[lane] = sum;
    workgroupBarrier();
    stride = 32u;
    loop {
        if (lane < stride) {
            partials[lane] = partials[lane] + partials[lane + stride];
        }
        workgroupBarrier();
        if (stride == 1u) {
            break;
        }
        stride = stride / 2u;
    }
    if (lane == 0u) {
        norm_outputs[row] = partials[0];
    }
}
