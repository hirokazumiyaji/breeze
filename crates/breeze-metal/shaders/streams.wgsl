struct StreamParams {
    tokens: u32,
    streams: u32,
    hidden: u32,
    lowrank: u32,
    has_inject: u32,
    epsilon: f32,
}

@group(0) @binding(0) var<storage, read> input_streams: array<f32>;
@group(0) @binding(1) var<storage, read> norm_weight: array<f32>;
@group(0) @binding(2) var<storage, read> down_weight: array<f32>;
@group(0) @binding(3) var<storage, read> up_weight: array<f32>;
@group(0) @binding(4) var<storage, read> inject_weight: array<f32>;
@group(0) @binding(5) var<storage, read_write> mixed: array<f32>;
@group(0) @binding(6) var<storage, read_write> injections: array<f32>;
@group(0) @binding(7) var<uniform> params: StreamParams;

var<workgroup> inv_rms: array<f32, 8>;
var<workgroup> activated: array<f32, 256>;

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

fn load_stream(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&input_streams)) {
        value = input_streams[index];
    }
    return value;
}

fn load_norm(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&norm_weight)) {
        value = norm_weight[index];
    }
    return value;
}

fn load_down(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&down_weight)) {
        value = down_weight[index];
    }
    return value;
}

fn load_up(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&up_weight)) {
        value = up_weight[index];
    }
    return value;
}

fn load_inject(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&inject_weight)) {
        value = inject_weight[index];
    }
    return value;
}

fn sigmoid(input: f32) -> f32 {
    if (input >= 0.0) {
        let z = exp(-input);
        return 1.0 / (1.0 + z);
    }
    let z = exp(input);
    return z / (1.0 + z);
}

fn silu(input: f32) -> f32 {
    return input * sigmoid(input);
}

fn normalized_value(
    token: u32,
    hc_hidden: u32,
    stream: u32,
    hidden: u32,
    index: u32,
    inverse: f32,
) -> f32 {
    let position = stream * hidden + index;
    let value = load_stream(token * hc_hidden + position);
    return round_bf16((value * inverse) * (1.0 + load_norm(position)));
}

@compute @workgroup_size(64)
fn streams_mix(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let lane = local.x;
    if (params.tokens == 0u
        || params.streams == 0u
        || params.streams > 8u
        || params.hidden == 0u
        || params.lowrank == 0u
        || params.lowrank > 256u
        || !(params.epsilon > 0.0)
        || (bitcast<u32>(params.epsilon) & 0x7f800000u) == 0x7f800000u)
    {
        if (workgroup.x == 0u) {
            var index = lane;
            loop {
                if (index >= arrayLength(&mixed)) {
                    break;
                }
                mixed[index] = 0.0;
                index = index + 64u;
            }
            index = lane;
            loop {
                if (index >= arrayLength(&injections)) {
                    break;
                }
                injections[index] = 0.0;
                index = index + 64u;
            }
        }
        return;
    }
    let token = workgroup.x;
    if (token >= params.tokens) {
        return;
    }
    let hidden = params.hidden;
    let streams = params.streams;
    let lowrank = params.lowrank;
    let hc_hidden = streams * hidden;
    if (lane < streams) {
        var variance = 0.0;
        var index = 0u;
        loop {
            if (index >= hidden) {
                break;
            }
            let value = load_stream(token * hc_hidden + lane * hidden + index);
            variance = variance + value * value;
            index = index + 1u;
        }
        variance = variance / f32(hidden);
        inv_rms[lane] = inverseSqrt(variance + params.epsilon);
    }
    workgroupBarrier();
    if (params.has_inject != 0u && lane < streams) {
        var raw_sum = 0.0;
        var input_stream = 0u;
        loop {
            if (input_stream >= streams) {
                break;
            }
            let inverse = inv_rms[input_stream];
            var index = 0u;
            loop {
                if (index >= hidden) {
                    break;
                }
                let normalized = normalized_value(
                    token,
                    hc_hidden,
                    input_stream,
                    hidden,
                    index,
                    inverse,
                );
                raw_sum = raw_sum
                    + load_inject(lane * hc_hidden + input_stream * hidden + index)
                        * normalized;
                index = index + 1u;
            }
            input_stream = input_stream + 1u;
        }
        let raw = round_bf16(raw_sum);
        let scaled = round_bf16(raw / f32(streams));
        let gated = round_bf16(sigmoid(scaled));
        let output_index = token * streams + lane;
        if (output_index < arrayLength(&injections)) {
            injections[output_index] = round_bf16(2.0 * gated);
        }
    }
    var row = lane;
    loop {
        if (row >= lowrank) {
            break;
        }
        var down_sum = 0.0;
        var stream = 0u;
        loop {
            if (stream >= streams) {
                break;
            }
            let inverse = inv_rms[stream];
            var index = 0u;
            loop {
                if (index >= hidden) {
                    break;
                }
                let normalized = normalized_value(
                    token,
                    hc_hidden,
                    stream,
                    hidden,
                    index,
                    inverse,
                );
                down_sum = down_sum
                    + load_down(row * hc_hidden + stream * hidden + index)
                        * normalized;
                index = index + 1u;
            }
            stream = stream + 1u;
        }
        let down_value = round_bf16(down_sum);
        activated[row] = round_bf16(silu(round_bf16(down_value / f32(streams))));
        row = row + 64u;
    }
    workgroupBarrier();
    var hidden_index = lane;
    loop {
        if (hidden_index >= hidden) {
            break;
        }
        var mean = 0.0;
        var stream = 0u;
        loop {
            if (stream >= streams) {
                break;
            }
            let position = stream * hidden + hidden_index;
            let normalized = normalized_value(
                token,
                hc_hidden,
                stream,
                hidden,
                hidden_index,
                inv_rms[stream],
            );
            var up_sum = 0.0;
            var row_index = 0u;
            loop {
                if (row_index >= lowrank) {
                    break;
                }
                up_sum = up_sum + load_up(position * lowrank + row_index) * activated[row_index];
                row_index = row_index + 1u;
            }
            let up_value = round_bf16(up_sum);
            let weight = round_bf16(sigmoid(up_value));
            mean = mean + round_bf16(weight * normalized);
            stream = stream + 1u;
        }
        let output_index = token * hidden + hidden_index;
        if (output_index < arrayLength(&mixed)) {
            mixed[output_index] = round_bf16(mean / f32(streams));
        }
        hidden_index = hidden_index + 64u;
    }
}

@compute @workgroup_size(64)
fn streams_gated_injection(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let lane = local.x;
    if (params.tokens == 0u
        || params.streams == 0u
        || params.streams > 8u
        || params.hidden == 0u
        || params.lowrank == 0u
        || params.lowrank > 256u
        || params.has_inject == 0u
        || !(params.epsilon > 0.0)
        || (bitcast<u32>(params.epsilon) & 0x7f800000u) == 0x7f800000u)
    {
        if (workgroup.x == 0u) {
            var index = lane;
            loop {
                if (index >= arrayLength(&injections)) {
                    break;
                }
                injections[index] = 0.0;
                index = index + 64u;
            }
        }
        return;
    }
    let token = workgroup.x;
    if (token >= params.tokens) {
        return;
    }
    let hidden = params.hidden;
    let streams = params.streams;
    let hc_hidden = streams * hidden;
    if (lane < streams) {
        var variance = 0.0;
        var index = 0u;
        loop {
            if (index >= hidden) {
                break;
            }
            let value = load_stream(token * hc_hidden + lane * hidden + index);
            variance = variance + value * value;
            index = index + 1u;
        }
        variance = variance / f32(hidden);
        inv_rms[lane] = inverseSqrt(variance + params.epsilon);
    }
    workgroupBarrier();
    if (lane < streams) {
        var raw_sum = 0.0;
        var input_stream = 0u;
        loop {
            if (input_stream >= streams) {
                break;
            }
            let inverse = inv_rms[input_stream];
            var index = 0u;
            loop {
                if (index >= hidden) {
                    break;
                }
                let normalized = normalized_value(
                    token,
                    hc_hidden,
                    input_stream,
                    hidden,
                    index,
                    inverse,
                );
                raw_sum = raw_sum
                    + load_inject(lane * hc_hidden + input_stream * hidden + index)
                        * normalized;
                index = index + 1u;
            }
            input_stream = input_stream + 1u;
        }
        let raw = round_bf16(raw_sum);
        let scaled = round_bf16(raw / f32(streams));
        let gated = round_bf16(sigmoid(scaled));
        let output_index = token * streams + lane;
        if (output_index < arrayLength(&injections)) {
            injections[output_index] = round_bf16(2.0 * gated);
        }
    }
}
