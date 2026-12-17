struct GdnParams {
    key_heads: u32,
    key_head_dim: u32,
    value_heads: u32,
    value_head_dim: u32,
}

@group(0) @binding(0) var<storage, read> queries: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read> gates: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;
@group(0) @binding(6) var<uniform> params: GdnParams;

fn load_queries(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&queries)) {
        value = queries[index];
    }
    return value;
}

fn load_keys(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&keys)) {
        value = keys[index];
    }
    return value;
}

fn load_values(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&values)) {
        value = values[index];
    }
    return value;
}

fn load_gates(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&gates)) {
        value = gates[index];
    }
    return value;
}

fn load_state(index: u32) -> f32 {
    var value = 0.0;
    if (index < arrayLength(&state)) {
        value = state[index];
    }
    return value;
}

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

fn sigmoid(input: f32) -> f32 {
    if (input >= 0.0) {
        let z = exp(-input);
        return 1.0 / (1.0 + z);
    }
    let z = exp(input);
    return z / (1.0 + z);
}

fn log1p_small(z: f32) -> f32 {
    if (z <= 0.5) {
        let y = z / (2.0 + z);
        let y2 = y * y;
        return 2.0 * y * (1.0 + y2 * (1.0 / 3.0 + y2 * (1.0 / 5.0 + y2 / 7.0)));
    }
    return log(1.0 + z);
}

fn softplus(input: f32) -> f32 {
    if (input > 0.0) {
        return input + log1p_small(exp(-input));
    }
    return log1p_small(exp(input));
}

@compute @workgroup_size(64)
fn gdn_state_update(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if (params.key_heads == 0u
        || params.key_head_dim == 0u
        || params.value_heads == 0u
        || params.value_head_dim == 0u)
    {
        return;
    }
    if (params.value_heads < params.key_heads
        || (params.value_heads % params.key_heads) != 0u)
    {
        return;
    }
    let head = workgroup.x;
    if (head >= params.value_heads) {
        return;
    }
    let group_ratio = params.value_heads / params.key_heads;
    let group = head / group_ratio;
    let key_base = group * params.key_head_dim;
    let value_base = head * params.value_head_dim;
    let gate_base = head;
    let a_value = load_gates( gate_base)
        + load_gates( gate_base + params.value_heads * 2u);
    let b_value = load_gates( gate_base + params.value_heads);
    let decay = exp(
        -exp(load_gates( gate_base + params.value_heads * 3u))
            * softplus(a_value),
    );
    let beta = round_bf16(sigmoid(b_value));
    let state_base = head * params.key_head_dim * params.value_head_dim;
    let lane = local.x;
    var column = lane;
    loop {
        if (column >= params.value_head_dim) {
            break;
        }
        var memory = 0.0;
        var row = 0u;
        loop {
            if (row >= params.key_head_dim) {
                break;
            }
            let key = load_keys( key_base + row);
            let old_state = load_state(
                state_base + row * params.value_head_dim + column,
            );
            memory = memory + key * (old_state * decay);
            row = row + 1u;
        }
        let value = load_values( value_base + column);
        let delta = (value - memory) * beta;
        var head_output = 0.0;
        row = 0u;
        loop {
            if (row >= params.key_head_dim) {
                break;
            }
            let key = load_keys( key_base + row);
            let query = load_queries( key_base + row);
            let index = state_base + row * params.value_head_dim + column;
            let new_state = load_state(index) * decay + key * delta;
            if (index < arrayLength(&state)) {
                state[index] = new_state;
            }
            head_output = head_output + query * new_state;
            row = row + 1u;
        }
        let output_index = value_base + column;
        if (output_index < arrayLength(&output)) {
            output[output_index] = round_bf16(head_output);
        }
        column = column + 64u;
    }
}

struct GdnFusedParams {
    key_heads: u32,
    key_head_dim: u32,
    value_heads: u32,
    value_head_dim: u32,
}

@group(1) @binding(0) var<storage, read> fused_queries: array<f32>;
@group(1) @binding(1) var<storage, read> fused_keys: array<f32>;
@group(1) @binding(2) var<storage, read> fused_values: array<f32>;
@group(1) @binding(3) var<storage, read> fused_gates: array<f32>;
@group(1) @binding(4) var<storage, read_write> fused_state: array<f32>;
@group(1) @binding(5) var<storage, read_write> fused_output: array<f32>;
@group(1) @binding(6) var<uniform> fused_params: GdnFusedParams;

var<workgroup> shared_decay: f32;
var<workgroup> shared_beta: f32;

fn fused_gate(index: u32) -> f32 {
    if (index < arrayLength(&fused_gates)) {
        return fused_gates[index];
    }
    return 0.0;
}

fn fused_key(index: u32) -> f32 {
    if (index < arrayLength(&fused_keys)) {
        return fused_keys[index];
    }
    return 0.0;
}

fn fused_value(index: u32) -> f32 {
    if (index < arrayLength(&fused_values)) {
        return fused_values[index];
    }
    return 0.0;
}

fn fused_query(index: u32) -> f32 {
    if (index < arrayLength(&fused_queries)) {
        return fused_queries[index];
    }
    return 0.0;
}

fn fused_state_read(index: u32) -> f32 {
    if (index < arrayLength(&fused_state)) {
        return fused_state[index];
    }
    return 0.0;
}

@compute @workgroup_size(64)
fn gdn_state_update_fused(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if (fused_params.key_heads == 0u
        || fused_params.key_head_dim == 0u
        || fused_params.value_heads == 0u
        || fused_params.value_head_dim == 0u
        || fused_params.value_heads < fused_params.key_heads
        || (fused_params.value_heads % fused_params.key_heads) != 0u)
    {
        return;
    }
    let head = workgroup.x;
    if (head >= fused_params.value_heads) {
        return;
    }
    let lane = local.x;
    if (lane == 0u) {
        let gate_base = head;
        let a_value = fused_gate(gate_base)
            + fused_gate(gate_base + fused_params.value_heads * 2u);
        let b_value = fused_gate(gate_base + fused_params.value_heads);
        let c_value = fused_gate(gate_base + fused_params.value_heads * 3u);
        shared_decay = exp(-exp(c_value) * softplus(a_value));
        shared_beta = round_bf16(sigmoid(b_value));
    }
    workgroupBarrier();
    let decay = shared_decay;
    let beta = shared_beta;
    let group_ratio = fused_params.value_heads / fused_params.key_heads;
    let group = head / group_ratio;
    let key_base = group * fused_params.key_head_dim;
    let value_base = head * fused_params.value_head_dim;
    let state_base = head * fused_params.key_head_dim * fused_params.value_head_dim;
    var column = lane;
    loop {
        if (column >= fused_params.value_head_dim) {
            break;
        }
        var memory = 0.0;
        var row = 0u;
        loop {
            if (row >= fused_params.key_head_dim) {
                break;
            }
            let key = fused_key(key_base + row);
            let old_state = fused_state_read(
                state_base + row * fused_params.value_head_dim + column,
            );
            memory = memory + key * (old_state * decay);
            row = row + 1u;
        }
        let value = fused_value(value_base + column);
        let delta = (value - memory) * beta;
        var head_output = 0.0;
        row = 0u;
        loop {
            if (row >= fused_params.key_head_dim) {
                break;
            }
            let key = fused_key(key_base + row);
            let query = fused_query(key_base + row);
            let index = state_base + row * fused_params.value_head_dim + column;
            let old_state = fused_state_read(index);
            let new_state = old_state * decay + key * delta;
            if (index < arrayLength(&fused_state)) {
                fused_state[index] = new_state;
            }
            head_output = head_output + query * new_state;
            row = row + 1u;
        }
        let output_index = value_base + column;
        if (output_index < arrayLength(&fused_output)) {
            fused_output[output_index] = round_bf16(head_output);
        }
        column = column + 64u;
    }
}
