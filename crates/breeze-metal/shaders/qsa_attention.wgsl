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
