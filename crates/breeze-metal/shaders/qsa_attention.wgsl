struct QsaParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    num_positions: u32,
    num_tokens: u32,
    query_scale: f32,
}

const MAX_POSITIONS: u32 = 2052u;

var<workgroup> logits: array<f32, 2052>;
var<workgroup> reduction: array<f32, 64>;

@group(0) @binding(0) var<storage, read> queries: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<u32>;
@group(0) @binding(3) var<storage, read> positions: array<u32>;
@group(0) @binding(4) var<storage, read_write> outputs: array<f32>;
@group(0) @binding(5) var<uniform> params: QsaParams;

fn round_bf16(input: f32) -> f32 {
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

fn load_query(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&queries)) {
        value = queries[index];
    }
    return value;
}

fn load_position(index: u32) -> u32 {
    var value = 0xffffffffu;
    if (index < arrayLength(&positions)) {
        value = positions[index];
    }
    return value;
}

fn read_key_bf16(element: u32) -> f32 {
    let word_index = element / 2u;
    var word = 0u;
    if (word_index < arrayLength(&keys)) {
        word = keys[word_index];
    }
    let bits = (word >> ((element % 2u) * 16u)) & 0xffffu;
    return bitcast<f32>(bits << 16u);
}

fn read_value_bf16(element: u32) -> f32 {
    let word_index = element / 2u;
    var word = 0u;
    if (word_index < arrayLength(&values)) {
        word = values[word_index];
    }
    let bits = (word >> ((element % 2u) * 16u)) & 0xffffu;
    return bitcast<f32>(bits << 16u);
}

fn element_index(
    position: u32,
    kv_head: u32,
    dimension: u32,
    kv_heads: u32,
    head_dim: u32,
) -> u32 {
    return (position * kv_heads + kv_head) * head_dim + dimension;
}

@compute @workgroup_size(64)
fn qsa_attention(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let head = workgroup.x;
    let lane = local.x;
    if (params.num_heads == 0u
        || params.num_kv_heads == 0u
        || params.head_dim == 0u
        || params.num_positions == 0u
        || params.num_positions > MAX_POSITIONS
        || params.num_tokens == 0u
        || params.num_kv_heads > params.num_heads
        || (params.num_heads % params.num_kv_heads) != 0u)
    {
        if (head == 0u) {
            var index = lane;
            loop {
                if (index >= arrayLength(&outputs)) {
                    break;
                }
                outputs[index] = 0.0;
                index = index + 64u;
            }
        }
        return;
    }
    if (head >= params.num_heads) {
        return;
    }
    let kv_heads = params.num_kv_heads;
    let head_dim = params.head_dim;
    let group_ratio = params.num_heads / kv_heads;
    let kv_head = head / group_ratio;
    var position_index = 0u;
    loop {
        if (position_index >= params.num_positions) {
            break;
        }
        let position = load_position(position_index);
        var partial = 0.0;
        if (position < params.num_tokens) {
            var dimension = lane;
            loop {
                if (dimension >= head_dim) {
                    break;
                }
                let query = load_query(head * head_dim + dimension);
                let key = read_key_bf16(
                    element_index(position, kv_head, dimension, kv_heads, head_dim),
                );
                partial = partial + query * key;
                dimension = dimension + 64u;
            }
        }
        reduction[lane] = partial;
        workgroupBarrier();
        if (lane == 0u) {
            if (position >= params.num_tokens) {
                logits[position_index] = 0.0;
            } else {
                var total = 0.0;
                var index = 0u;
                loop {
                    if (index >= 64u) {
                        break;
                    }
                    total = total + reduction[index];
                    index = index + 1u;
                }
                logits[position_index] =
                    round_bf16(round_bf16(total) * params.query_scale);
            }
        }
        workgroupBarrier();
        position_index = position_index + 1u;
    }
    if (lane == 0u) {
        var maximum = -3.4028235e38;
        var index = 0u;
        loop {
            if (index >= params.num_positions) {
                break;
            }
            let position = load_position(index);
            if (position < params.num_tokens && logits[index] > maximum) {
                maximum = logits[index];
            }
            index = index + 1u;
        }
        var total = 0.0;
        index = 0u;
        loop {
            if (index >= params.num_positions) {
                break;
            }
            let position = load_position(index);
            if (position < params.num_tokens) {
                total = total + exp(logits[index] - maximum);
            }
            index = index + 1u;
        }
        index = 0u;
        loop {
            if (index >= params.num_positions) {
                break;
            }
            let position = load_position(index);
            if (position < params.num_tokens && total > 0.0) {
                logits[index] = round_bf16(exp(logits[index] - maximum) / total);
            } else {
                logits[index] = 0.0;
            }
            index = index + 1u;
        }
    }
    workgroupBarrier();
    var dimension = lane;
    loop {
        if (dimension >= head_dim) {
            break;
        }
        var accumulated = 0.0;
        var index = 0u;
        loop {
            if (index >= params.num_positions) {
                break;
            }
            let position = load_position(index);
            if (position < params.num_tokens) {
                let probability = logits[index];
                let value = read_value_bf16(
                    element_index(position, kv_head, dimension, kv_heads, head_dim),
                );
                accumulated = accumulated + probability * value;
            }
            index = index + 1u;
        }
        let output_index = head * head_dim + dimension;
        if (output_index < arrayLength(&outputs)) {
            outputs[output_index] = round_bf16(accumulated);
        }
        dimension = dimension + 64u;
    }
}

struct QsaPagedParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    num_positions: u32,
    num_tokens: u32,
    query_scale: f32,
    page_positions: u32,
    position_bytes: u32,
    page_bytes: u32,
    groups: u32,
    encoding: u32,
    padding: u32,
}

@group(1) @binding(0) var<storage, read> paged_queries: array<f32>;
@group(1) @binding(1) var<storage, read> page_data: array<u32>;
@group(1) @binding(2) var<storage, read> page_slots: array<u32>;
@group(1) @binding(3) var<storage, read> paged_positions: array<u32>;
@group(1) @binding(4) var<storage, read_write> paged_outputs: array<f32>;
@group(1) @binding(5) var<uniform> paged_params: QsaPagedParams;

fn nan_f32() -> f32 {
    return bitcast<f32>(0x7fc00000u);
}

fn f16_bits_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x8000u) << 16u;
    let exponent = (bits >> 10u) & 0x1fu;
    let mantissa = bits & 0x3ffu;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            return bitcast<f32>(sign);
        }
        let value = f32(mantissa) * 5.960464477539063e-8;
        return select(value, -value, sign != 0u);
    }
    if (exponent == 31u) {
        return bitcast<f32>(sign | 0x7f800000u | (mantissa << 13u));
    }
    return bitcast<f32>(sign | ((exponent + 112u) << 23u) | (mantissa << 13u));
}

fn load_page_byte(byte_index: u32) -> u32 {
    let word_index = byte_index / 4u;
    var word = 0u;
    if (word_index < arrayLength(&page_data)) {
        word = page_data[word_index];
    }
    return (word >> ((byte_index % 4u) * 8u)) & 0xffu;
}

fn load_page_u16(byte_index: u32) -> u32 {
    return load_page_byte(byte_index) | (load_page_byte(byte_index + 1u) << 8u);
}

fn load_page_slot(page_index: u32) -> u32 {
    if (page_index >= arrayLength(&page_slots)) {
        return 0xffffffffu;
    }
    return page_slots[page_index];
}

fn read_paged_channel(position: u32, channel: u32) -> f32 {
    let page_index = position / paged_params.page_positions;
    let within = position % paged_params.page_positions;
    let slot = load_page_slot(page_index);
    if (slot == 0xffffffffu) {
        return nan_f32();
    }
    let offset = slot * paged_params.page_bytes
        + within * paged_params.position_bytes;
    let backing_bytes = arrayLength(&page_data) * 4u;
    if (offset >= backing_bytes
        || paged_params.page_bytes > backing_bytes - offset
        || paged_params.position_bytes > paged_params.page_bytes)
    {
        return nan_f32();
    }
    if (paged_params.encoding == 0u) {
        if (channel * 2u + 2u > paged_params.position_bytes) {
            return nan_f32();
        }
        let bits = load_page_u16(offset + channel * 2u);
        if ((bits & 0x7f80u) == 0x7f80u) {
            return nan_f32();
        }
        return bitcast<f32>(bits << 16u);
    }
    let group = channel / 32u;
    let group_offset = offset + group * 34u;
    let scale_bits = load_page_u16(group_offset);
    if (scale_bits == 0u) {
        var index = 0u;
        loop {
            if (index >= 32u) {
                break;
            }
            if (load_page_byte(group_offset + 2u + index) != 0u) {
                return nan_f32();
            }
            index = index + 1u;
        }
        return 0.0;
    }
    let scale = f16_bits_to_f32(scale_bits);
    if (!(scale > 0.0 && scale < 3.4028235e38)) {
        return nan_f32();
    }
    let code_byte = load_page_byte(group_offset + 2u + (channel % 32u));
    if (code_byte == 0x80u) {
        return nan_f32();
    }
    let code = select(i32(code_byte), i32(code_byte) - 256, code_byte >= 128u);
    return f32(code) * scale;
}

fn read_key_paged(
    position: u32,
    kv_head: u32,
    dimension: u32,
    head_dim: u32,
) -> f32 {
    return read_paged_channel(position, kv_head * head_dim + dimension);
}

fn read_value_paged(
    position: u32,
    kv_head: u32,
    dimension: u32,
    kv_heads: u32,
    head_dim: u32,
) -> f32 {
    return read_paged_channel(position, kv_heads * head_dim + kv_head * head_dim + dimension);
}

fn load_paged_query(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&paged_queries)) {
        value = paged_queries[index];
    }
    return value;
}

fn load_paged_position(index: u32) -> u32 {
    var value = 0xffffffffu;
    if (index < arrayLength(&paged_positions)) {
        value = paged_positions[index];
    }
    return value;
}

@compute @workgroup_size(64)
fn qsa_attention_paged(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let head = workgroup.x;
    let lane = local.x;
    if (paged_params.num_heads == 0u
        || paged_params.num_kv_heads == 0u
        || paged_params.head_dim == 0u
        || paged_params.num_positions == 0u
        || paged_params.num_positions > MAX_POSITIONS
        || paged_params.num_tokens == 0u
        || paged_params.num_kv_heads > paged_params.num_heads
        || (paged_params.num_heads % paged_params.num_kv_heads) != 0u
        || paged_params.page_positions == 0u
        || paged_params.position_bytes == 0u
        || paged_params.page_bytes == 0u
        || paged_params.encoding > 1u
        || paged_params.groups != ((paged_params.num_kv_heads * paged_params.head_dim * 2u + 31u) / 32u))
    {
        if (head == 0u) {
            var index = lane;
            loop {
                if (index >= arrayLength(&paged_outputs)) {
                    break;
                }
                paged_outputs[index] = 0.0;
                index = index + 64u;
            }
        }
        return;
    }
    if (head >= paged_params.num_heads) {
        return;
    }
    let kv_heads = paged_params.num_kv_heads;
    let head_dim = paged_params.head_dim;
    let group_ratio = paged_params.num_heads / kv_heads;
    let kv_head = head / group_ratio;
    var position_index = 0u;
    loop {
        if (position_index >= paged_params.num_positions) {
            break;
        }
        let position = load_paged_position(position_index);
        var partial = 0.0;
        if (position < paged_params.num_tokens) {
            var dimension = lane;
            loop {
                if (dimension >= head_dim) {
                    break;
                }
                let query = load_paged_query(head * head_dim + dimension);
                let key = read_key_paged(position, kv_head, dimension, head_dim);
                partial = partial + query * key;
                dimension = dimension + 64u;
            }
        }
        reduction[lane] = partial;
        workgroupBarrier();
        if (lane == 0u) {
            if (position >= paged_params.num_tokens) {
                logits[position_index] = 0.0;
            } else {
                var total = 0.0;
                var index = 0u;
                loop {
                    if (index >= 64u) {
                        break;
                    }
                    total = total + reduction[index];
                    index = index + 1u;
                }
                logits[position_index] =
                    round_bf16(round_bf16(total) * paged_params.query_scale);
            }
        }
        workgroupBarrier();
        position_index = position_index + 1u;
    }
    if (lane == 0u) {
        var maximum = -3.4028235e38;
        var index = 0u;
        loop {
            if (index >= paged_params.num_positions) {
                break;
            }
            let position = load_paged_position(index);
            if (position < paged_params.num_tokens && logits[index] > maximum) {
                maximum = logits[index];
            }
            index = index + 1u;
        }
        var total = 0.0;
        index = 0u;
        loop {
            if (index >= paged_params.num_positions) {
                break;
            }
            let position = load_paged_position(index);
            if (position < paged_params.num_tokens) {
                total = total + exp(logits[index] - maximum);
            }
            index = index + 1u;
        }
        index = 0u;
        loop {
            if (index >= paged_params.num_positions) {
                break;
            }
            let position = load_paged_position(index);
            if (position < paged_params.num_tokens && total > 0.0) {
                logits[index] = round_bf16(exp(logits[index] - maximum) / total);
            } else {
                logits[index] = 0.0;
            }
            index = index + 1u;
        }
    }
    workgroupBarrier();
    var dimension = lane;
    loop {
        if (dimension >= head_dim) {
            break;
        }
        var accumulated = 0.0;
        var index = 0u;
        loop {
            if (index >= paged_params.num_positions) {
                break;
            }
            let position = load_paged_position(index);
            if (position < paged_params.num_tokens) {
                let probability = logits[index];
                let value = read_value_paged(
                    position,
                    kv_head,
                    dimension,
                    kv_heads,
                    head_dim,
                );
                accumulated = accumulated + probability * value;
            }
            index = index + 1u;
        }
        let output_index = head * head_dim + dimension;
        if (output_index < arrayLength(&paged_outputs)) {
            paged_outputs[output_index] = round_bf16(accumulated);
        }
        dimension = dimension + 64u;
    }
}
