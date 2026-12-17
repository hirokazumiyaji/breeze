struct PleParams {
    hc_count: u32,
    hidden: u32,
    kernel: u32,
    dilation: u32,
    epsilon: f32,
}

@group(0) @binding(0) var<storage, read> key_query: array<f32>;
@group(0) @binding(1) var<storage, read> value: array<f32>;
@group(0) @binding(2) var<storage, read> norm_weights: array<f32>;
@group(0) @binding(3) var<storage, read> conv_weight: array<f32>;
@group(0) @binding(4) var<storage, read> conv_state: array<f32>;
@group(0) @binding(5) var<storage, read_write> outputs: array<f32>;
@group(0) @binding(6) var<uniform> params: PleParams;

var<workgroup> reduction_scratch: array<f32, 64>;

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

fn reduce_sum(input: f32, lane: u32) -> f32 {
    reduction_scratch[lane] = input;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (lane < stride) {
            reduction_scratch[lane] =
                reduction_scratch[lane] + reduction_scratch[lane + stride];
        }
        workgroupBarrier();
        if (stride == 1u) {
            break;
        }
        stride = stride / 2u;
    }
    let result = reduction_scratch[0];
    workgroupBarrier();
    return result;
}

fn sigmoid(input: f32) -> f32 {
    if (input >= 0.0) {
        let z = exp(-input);
        return 1.0 / (1.0 + z);
    }
    let z = exp(input);
    return z / (1.0 + z);
}

@compute @workgroup_size(64)
fn ple_gate_conv(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if (params.hc_count == 0u
        || params.hidden == 0u
        || params.kernel == 0u
        || params.dilation == 0u)
    {
        return;
    }
    let stream = workgroup.x;
    let lane = local.x;
    if (stream >= params.hc_count) {
        return;
    }
    let hidden = params.hidden;
    let hc_hidden = params.hc_count * hidden;
    let base = stream * hidden;
    let key_length = arrayLength(&key_query);

    var key_sq = 0.0;
    var query_sq = 0.0;
    var index = lane;
    loop {
        if (index >= hidden) {
            break;
        }
        let position = base + index;
        var key_value = 0.0;
        if (position < key_length) {
            key_value = key_query[position];
        }
        key_sq = key_sq + key_value * key_value;
        var query_value = 0.0;
        if (hc_hidden + position < key_length) {
            query_value = key_query[hc_hidden + position];
        }
        query_sq = query_sq + query_value * query_value;
        index = index + 64u;
    }
    let key_sum = reduce_sum(key_sq, lane);
    let query_sum = reduce_sum(query_sq, lane);
    let key_inverse = inverseSqrt(key_sum / f32(hidden) + params.epsilon);
    let query_inverse = inverseSqrt(query_sum / f32(hidden) + params.epsilon);

    var dot = 0.0;
    index = lane;
    loop {
        if (index >= hidden) {
            break;
        }
        let position = base + index;
        var key_normed = 0.0;
        var query_normed = 0.0;
        var key_weight = 0.0;
        var query_weight = 0.0;
        if (position < arrayLength(&norm_weights)) {
            key_weight = norm_weights[position];
        }
        if (hc_hidden + position < arrayLength(&norm_weights)) {
            query_weight = norm_weights[hc_hidden + position];
        }
        var key_value = 0.0;
        if (position < key_length) {
            key_value = key_query[position];
        }
        var query_value = 0.0;
        if (hc_hidden + position < key_length) {
            query_value = key_query[hc_hidden + position];
        }
        key_normed = round_bf16(key_value * key_inverse * (1.0 + key_weight));
        query_normed = round_bf16(query_value * query_inverse * (1.0 + query_weight));
        dot = dot + round_bf16(key_normed * query_normed);
        index = index + 64u;
    }
    let dot_sum = reduce_sum(dot, lane);
    let dot_scaled = round_bf16(dot_sum / sqrt(f32(hidden)));
    var sign = 0.0;
    if (dot_scaled > 0.0) {
        sign = 1.0;
    } else if (dot_scaled < 0.0) {
        sign = -1.0;
    }
    let bounded = round_bf16(max(abs(dot_scaled), 1e-6));
    let gate = round_bf16(sqrt(bounded) * sign);
    let scale = round_bf16(sigmoid(gate));

    var gated_sq = 0.0;
    index = lane;
    loop {
        if (index >= hidden) {
            break;
        }
        let position = base + index;
        var value_value = 0.0;
        if (index < arrayLength(&value)) {
            value_value = value[index];
        }
        let gated_value = round_bf16(scale * value_value);
        if (position < arrayLength(&outputs)) {
            outputs[position] = gated_value;
        }
        gated_sq = gated_sq + gated_value * gated_value;
        index = index + 64u;
    }
    let gated_sum = reduce_sum(gated_sq, lane);
    let gated_inverse = inverseSqrt(gated_sum / f32(hidden) + params.epsilon);

    let state_rows = (params.kernel - 1u) * params.dilation;
    index = lane;
    loop {
        if (index >= hidden) {
            break;
        }
        let position = base + index;
        var gated_value = 0.0;
        if (position < arrayLength(&outputs)) {
            gated_value = outputs[position];
        }
        var conv_weight_value = 0.0;
        if (2u * hc_hidden + position < arrayLength(&norm_weights)) {
            conv_weight_value = norm_weights[2u * hc_hidden + position];
        }
        let normalized =
            round_bf16(gated_value * gated_inverse * (1.0 + conv_weight_value));
        if (hc_hidden + position < arrayLength(&outputs)) {
            outputs[hc_hidden + position] = normalized;
        }
        var total = 0.0;
        var lag = 0u;
        loop {
            if (lag >= params.kernel) {
                break;
            }
            let back = lag * params.dilation;
            var state_value = 0.0;
            if (back == 0u) {
                state_value = normalized;
            } else if (back <= state_rows) {
                let state_index = state_rows - back;
                let offset = state_index * hc_hidden + position;
                if (offset < arrayLength(&conv_state)) {
                    state_value = conv_state[offset];
                }
            }
            let coefficient_index =
                position * params.kernel + (params.kernel - 1u - lag);
            if (coefficient_index < arrayLength(&conv_weight)) {
                total = total
                    + conv_weight[coefficient_index] * state_value;
            }
            lag = lag + 1u;
        }
        let rounded_total = round_bf16(total);
        let activated = round_bf16(rounded_total * sigmoid(rounded_total));
        if (2u * hc_hidden + position < arrayLength(&outputs)) {
            outputs[2u * hc_hidden + position] = activated;
        }
        index = index + 64u;
    }
}
