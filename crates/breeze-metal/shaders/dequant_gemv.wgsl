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

var<workgroup> partials: array<f32, 64>;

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
