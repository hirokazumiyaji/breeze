mod support;

use breeze_core::quant::{bf16_to_f32, f32_to_bf16};
use breeze_models::qwen4::gdn::{
    Activations, GdnError, GdnGate, GdnShape, GdnState, GdnWeights, gdn,
};

const HIDDEN: usize = 8;
const KEY_HEADS: usize = 2;
const KEY_HEAD_DIM: usize = 4;
const VALUE_HEADS: usize = 4;
const VALUE_HEAD_DIM: usize = 2;
const CONV_KERNEL: usize = 4;
const KEY_DIM: usize = KEY_HEADS * KEY_HEAD_DIM;
const VALUE_DIM: usize = VALUE_HEADS * VALUE_HEAD_DIM;
const CONV_DIM: usize = KEY_DIM * 2 + VALUE_DIM;
const EPSILON: f32 = 1e-6;
const TOKENS: usize = 13;

fn round_bf16(value: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(value))
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

struct Rng {
    state: u64,
}

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.state)
    }

    fn values(&mut self, count: usize, scale: f32) -> Vec<f32> {
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            let unit = ((self.next_u64() >> 40) as f64) / ((1_u64 << 24) as f64);
            let value = ((unit * 2.0 - 1.0) * scale as f64) as f32;
            values.push(round_bf16(value));
        }
        values
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Normal,
    ZeroKeys,
    HighDecay,
    LowDecay,
}

struct RefWeights {
    in_proj_qkv: Vec<f32>,
    in_proj_z: Vec<f32>,
    in_proj_b: Vec<f32>,
    in_proj_a: Vec<f32>,
    conv1d: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    out_proj: Vec<f32>,
}

fn shape() -> GdnShape {
    GdnShape {
        hidden: HIDDEN,
        key_heads: KEY_HEADS,
        key_head_dim: KEY_HEAD_DIM,
        value_heads: VALUE_HEADS,
        value_head_dim: VALUE_HEAD_DIM,
        conv_kernel: CONV_KERNEL,
    }
}

fn ref_weights(seed: u64, mode: &Mode) -> RefWeights {
    let mut rng = Rng { state: seed };
    let mut in_proj_qkv = rng.values(CONV_DIM * HIDDEN, 0.35);
    let in_proj_z = rng.values(VALUE_DIM * HIDDEN, 0.35);
    let in_proj_b = rng.values(VALUE_HEADS * HIDDEN, 0.35);
    let in_proj_a = rng.values(VALUE_HEADS * HIDDEN, 0.35);
    let mut conv1d = rng.values(CONV_DIM * CONV_KERNEL, 0.35);
    let dt_bias = rng.values(VALUE_HEADS, 0.5);
    let norm = rng.values(VALUE_HEAD_DIM, 0.2);
    let out_proj = rng.values(HIDDEN * VALUE_DIM, 0.35);
    let a_log = match mode {
        Mode::HighDecay => vec![8.0, 9.0, 10.0, 8.5],
        Mode::LowDecay => vec![-8.0, -9.0, -10.0, -8.5],
        _ => {
            let mut values = Vec::with_capacity(VALUE_HEADS);
            for value in [-0.5_f32, -1.0, 0.25, 0.75] {
                values.push(value);
            }
            values
        }
    };
    if mode == &Mode::ZeroKeys {
        for row in KEY_DIM..KEY_DIM * 2 {
            for column in 0..HIDDEN {
                in_proj_qkv[row * HIDDEN + column] = 0.0;
            }
        }
        for channel in KEY_DIM..KEY_DIM * 2 {
            for lag in 0..CONV_KERNEL {
                conv1d[channel * CONV_KERNEL + lag] = 0.0;
            }
        }
    }
    RefWeights {
        in_proj_qkv,
        in_proj_z,
        in_proj_b,
        in_proj_a,
        conv1d,
        a_log,
        dt_bias,
        norm,
        out_proj,
    }
}

fn state_from(weights: RefWeights, gate: GdnGate) -> GdnState {
    GdnState::new(
        GdnWeights::new(
            weights.in_proj_qkv,
            weights.in_proj_z,
            weights.in_proj_b,
            weights.in_proj_a,
            weights.conv1d,
            weights.a_log,
            weights.dt_bias,
            weights.norm,
            weights.out_proj,
        ),
        shape(),
        gate,
        EPSILON,
    )
    .expect("GDN state")
}

fn make_input(tokens: usize, seed: u64) -> Activations {
    let mut rng = Rng { state: seed };
    let values = rng.values(tokens * HIDDEN, 0.9);
    Activations::new(tokens, HIDDEN, values).expect("GDN input")
}

fn ref_exp(value: f32) -> f32 {
    (value as f64).exp() as f32
}

fn ref_sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        let z = ref_exp(-value);
        1.0 / (1.0 + z)
    } else {
        let z = ref_exp(value);
        z / (1.0 + z)
    }
}

fn ref_silu(value: f32) -> f32 {
    value * ref_sigmoid(value)
}

fn ref_softplus(value: f32) -> f32 {
    if value > 0.0 {
        let z = ref_exp(-value);
        value + (f64::ln_1p(z as f64)) as f32
    } else {
        let z = ref_exp(value);
        (f64::ln_1p(z as f64)) as f32
    }
}

fn linear_bf16(weight: &[f32], out_features: usize, in_features: usize, input: &[f32]) -> Vec<f32> {
    let mut output = Vec::with_capacity(out_features);
    for row in 0..out_features {
        let mut total = 0.0_f32;
        let base = row * in_features;
        for index in 0..in_features {
            total += weight[base + index] * input[index];
        }
        output.push(round_bf16(total));
    }
    output
}

struct Oracle {
    outputs: Vec<f32>,
    states: Vec<Vec<f32>>,
    conv_state: Vec<f32>,
}

fn oracle(weights: &RefWeights, gate: &GdnGate, input: &[f32]) -> Oracle {
    let tokens = input.len() / HIDDEN;
    let state_rows = CONV_KERNEL - 1;
    let group_ratio = VALUE_HEADS / KEY_HEADS;
    let mut conv_state = vec![0.0_f32; state_rows * CONV_DIM];
    let mut recurrent = vec![0.0_f32; VALUE_HEADS * KEY_HEAD_DIM * VALUE_HEAD_DIM];
    let mut outputs = Vec::new();
    let mut states = Vec::new();
    for token in 0..tokens {
        let hidden = &input[token * HIDDEN..(token + 1) * HIDDEN];
        let qkv = linear_bf16(&weights.in_proj_qkv, CONV_DIM, HIDDEN, hidden);
        let z = linear_bf16(&weights.in_proj_z, VALUE_DIM, HIDDEN, hidden);
        let b = linear_bf16(&weights.in_proj_b, VALUE_HEADS, HIDDEN, hidden);
        let a = linear_bf16(&weights.in_proj_a, VALUE_HEADS, HIDDEN, hidden);
        let mut convolved = [0.0_f32; CONV_DIM];
        for channel in 0..CONV_DIM {
            let mut total = 0.0_f32;
            for lag in 0..CONV_KERNEL {
                let source = if lag == 0 {
                    qkv[channel]
                } else {
                    conv_state[(state_rows - lag) * CONV_DIM + channel]
                };
                let coefficient = weights.conv1d[channel * CONV_KERNEL + (CONV_KERNEL - 1 - lag)];
                total = (total + (coefficient * source)) as f32;
            }
            convolved[channel] = round_bf16(ref_silu(round_bf16(total)));
        }
        let q_scale = (1.0_f64 / (KEY_HEAD_DIM as f64).sqrt()) as f32;
        let mut q_normed = [0.0_f32; KEY_DIM];
        let mut k_normed = [0.0_f32; KEY_DIM];
        for head in 0..KEY_HEADS {
            let start = head * KEY_HEAD_DIM;
            let mut q_sum = 0.0_f32;
            let mut k_sum = 0.0_f32;
            for index in 0..KEY_HEAD_DIM {
                let q_value = convolved[start + index];
                let k_value = convolved[KEY_DIM + start + index];
                q_sum += q_value * q_value;
                k_sum += k_value * k_value;
            }
            let q_norm = sqrt64((q_sum + 1e-6) as f64);
            let k_norm = sqrt64((k_sum + 1e-6) as f64);
            for index in 0..KEY_HEAD_DIM {
                let q_value = convolved[start + index];
                let k_value = convolved[KEY_DIM + start + index];
                let normalized_q = (q_value as f64 / q_norm) as f32;
                q_normed[start + index] = (normalized_q as f64 * q_scale as f64) as f32;
                k_normed[start + index] = (k_value as f64 / k_norm) as f32;
            }
        }
        let mut core = [0.0_f32; VALUE_DIM];
        for head in 0..VALUE_HEADS {
            let group = head / group_ratio;
            let key_start = group * KEY_HEAD_DIM;
            let value_start = head * VALUE_HEAD_DIM;
            let state_start = head * KEY_HEAD_DIM * VALUE_HEAD_DIM;
            let a_value = a[head] + weights.dt_bias[head];
            let decay = ref_exp(-(ref_exp(weights.a_log[head]) * ref_softplus(a_value)));
            let beta = round_bf16(ref_sigmoid(b[head]));
            for value in &mut recurrent[state_start..state_start + KEY_HEAD_DIM * VALUE_HEAD_DIM] {
                *value *= decay;
            }
            let mut delta = [0.0_f32; VALUE_HEAD_DIM];
            for column in 0..VALUE_HEAD_DIM {
                let mut memory = 0.0_f32;
                for index in 0..KEY_HEAD_DIM {
                    memory = (memory
                        + k_normed[key_start + index]
                            * recurrent[state_start + index * VALUE_HEAD_DIM + column])
                        as f32;
                }
                let value = convolved[KEY_DIM * 2 + value_start + column];
                delta[column] = (value - memory) * beta;
            }
            for index in 0..KEY_HEAD_DIM {
                let key = k_normed[key_start + index];
                let row_start = state_start + index * VALUE_HEAD_DIM;
                for column in 0..VALUE_HEAD_DIM {
                    recurrent[row_start + column] =
                        (recurrent[row_start + column] + key * delta[column]) as f32;
                }
            }
            for column in 0..VALUE_HEAD_DIM {
                let mut output = 0.0_f32;
                for index in 0..KEY_HEAD_DIM {
                    output = (output
                        + q_normed[key_start + index]
                            * recurrent[state_start + index * VALUE_HEAD_DIM + column])
                        as f32;
                }
                core[value_start + column] = round_bf16(output);
            }
        }
        let mut normalized = vec![0.0_f32; VALUE_DIM];
        for head in 0..VALUE_HEADS {
            let start = head * VALUE_HEAD_DIM;
            let mut variance = 0.0_f32;
            for index in 0..VALUE_HEAD_DIM {
                let value = core[start + index];
                variance += value * value;
            }
            variance /= VALUE_HEAD_DIM as f32;
            let inverse = (1.0_f64 / sqrt64((variance + EPSILON) as f64)) as f32;
            for (index, norm_weight) in weights.norm.iter().enumerate().take(VALUE_HEAD_DIM) {
                let position = start + index;
                let gated = match gate {
                    GdnGate::Sigmoid => ref_sigmoid(z[position]),
                    GdnGate::Silu => ref_silu(z[position]),
                };
                let normalized_value = round_bf16(core[position] * inverse);
                let weighted = round_bf16(normalized_value * norm_weight);
                normalized[position] = round_bf16(weighted * gated);
            }
        }
        let output = linear_bf16(&weights.out_proj, HIDDEN, VALUE_DIM, &normalized);
        outputs.extend_from_slice(&output);
        conv_state.copy_within(CONV_DIM.., 0);
        let start = conv_state.len() - CONV_DIM;
        conv_state[start..].copy_from_slice(&qkv);
        let mut snapshot = Vec::with_capacity(recurrent.len());
        snapshot.extend_from_slice(&recurrent);
        states.push(snapshot);
    }
    Oracle {
        outputs,
        states,
        conv_state,
    }
}

fn sqrt64(value: f64) -> f64 {
    value.sqrt()
}

fn compare_close(actual: f32, expected: f32, tolerance: f32, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
        "{label}: actual={actual} expected={expected}"
    );
}

#[test]
fn sequential_oracle_matches_every_boundary() {
    let shape = shape();
    let input = make_input(TOKENS, 7);
    let oracle_weights = ref_weights(17, &Mode::Normal);
    let reference = oracle(&oracle_weights, &GdnGate::Sigmoid, input.values());
    let mut state = state_from(ref_weights(17, &Mode::Normal), GdnGate::Sigmoid);
    let mut outputs = Vec::new();
    for (token, expected_state) in reference.states.iter().enumerate() {
        let slice = &input.values()[token * HIDDEN..(token + 1) * HIDDEN];
        let row = Activations::new(1, HIDDEN, {
            let mut values = Vec::with_capacity(HIDDEN);
            values.extend_from_slice(slice);
            values
        })
        .expect("token input");
        let out = gdn(&mut state, &row).expect("GDN token");
        outputs.extend_from_slice(out.values());
        assert_eq!(state.cursor(), token + 1);
        assert_eq!(state.recurrent_state().len(), expected_state.len());
        for (index, (actual, expected)) in state
            .recurrent_state()
            .iter()
            .zip(expected_state.iter())
            .enumerate()
        {
            compare_close(
                *actual,
                *expected,
                2e-5,
                &format!("state token {token} index {index}"),
            );
        }
        assert_eq!(shape.hidden, HIDDEN);
    }
    assert_eq!(outputs, reference.outputs);
    assert_eq!(state.conv_state(), reference.conv_state.as_slice());
}

#[test]
fn chunk_partitions_produce_fixed_state_bytes_and_oracle_outputs() {
    let input = make_input(TOKENS, 21);
    let oracle_weights = ref_weights(23, &Mode::Normal);
    let reference = oracle(&oracle_weights, &GdnGate::Sigmoid, input.values());
    let mut whole_state = state_from(ref_weights(23, &Mode::Normal), GdnGate::Sigmoid);
    let whole = gdn(&mut whole_state, &input).expect("whole GDN");
    assert_eq!(whole_state.cursor(), TOKENS);
    assert_eq!(whole.values(), reference.outputs.as_slice());

    for partitions in [
        &[3_usize, 1, 9][..],
        &[1; 13][..],
        &[7, 6][..],
        &[5, 4, 4][..],
    ] {
        let mut state = state_from(ref_weights(23, &Mode::Normal), GdnGate::Sigmoid);
        let mut outputs = Vec::new();
        let mut start = 0_usize;
        for count in partitions {
            let mut values = Vec::with_capacity(count * HIDDEN);
            values.extend_from_slice(&input.values()[start * HIDDEN..(start + count) * HIDDEN]);
            let chunk = Activations::new(*count, HIDDEN, values).expect("chunk");
            let out = gdn(&mut state, &chunk).expect("chunk GDN");
            outputs.extend_from_slice(out.values());
            start += count;
        }
        assert_eq!(start, TOKENS);
        assert_eq!(state.cursor(), TOKENS);
        assert_eq!(outputs, whole.values());
        assert_eq!(state.state_bytes(), whole_state.state_bytes());
    }
    assert_eq!(whole_state.cursor(), 13);
    let expected_len = whole_state.state_bytes().len();
    for tokens in [0_usize, 1, 13, 64] {
        let variable = make_input(tokens, 59 + tokens as u64);
        let mut variable_state = state_from(ref_weights(23, &Mode::Normal), GdnGate::Sigmoid);
        let _ = gdn(&mut variable_state, &variable).expect("variable length GDN");
        assert_eq!(variable_state.cursor(), tokens);
        assert_eq!(variable_state.state_bytes().len(), expected_len);
    }
}

fn chunked(input: &[f32], partitions: &[usize], weights_seed: u64, mode: &Mode) -> GdnState {
    let mut state = state_from(ref_weights(weights_seed, mode), GdnGate::Sigmoid);
    let mut start = 0_usize;
    for count in partitions {
        let mut values = Vec::with_capacity(count * HIDDEN);
        values.extend_from_slice(&input[start * HIDDEN..(start + count) * HIDDEN]);
        let chunk = Activations::new(*count, HIDDEN, values).expect("chunk");
        let _ = gdn(&mut state, &chunk).expect("chunk GDN");
        start += count;
    }
    state
}

#[test]
fn zero_keys_large_decay_and_new_sequences_are_stable() {
    let input = make_input(TOKENS, 31);
    for mode in [Mode::ZeroKeys, Mode::HighDecay, Mode::LowDecay] {
        let oracle_weights = ref_weights(37, &mode);
        let mut state = state_from(ref_weights(37, &mode), GdnGate::Sigmoid);
        let out = gdn(&mut state, &input).expect("GDN mode");
        let reference = oracle(&oracle_weights, &GdnGate::Sigmoid, input.values());
        for (index, (actual, expected)) in out
            .values()
            .iter()
            .zip(reference.outputs.iter())
            .enumerate()
        {
            compare_close(
                *actual,
                *expected,
                2e-5,
                &format!("mode {mode:?} output {index}"),
            );
        }
        for (index, (actual, expected)) in state
            .recurrent_state()
            .iter()
            .zip(reference.states[TOKENS - 1].iter())
            .enumerate()
        {
            compare_close(
                *actual,
                *expected,
                2e-5,
                &format!("mode {mode:?} state {index}"),
            );
        }
    }

    let mut state = state_from(ref_weights(41, &Mode::Normal), GdnGate::Sigmoid);
    let _ = gdn(&mut state, &input).expect("first sequence");
    state.reset();
    assert_eq!(state.cursor(), 0);
    assert!(state.conv_state().iter().all(|value| *value == 0.0));
    assert!(state.recurrent_state().iter().all(|value| *value == 0.0));
    let second = make_input(TOKENS, 43);
    let reused = gdn(&mut state, &second).expect("second sequence");
    let mut fresh_state = state_from(ref_weights(41, &Mode::Normal), GdnGate::Sigmoid);
    let fresh = gdn(&mut fresh_state, &second).expect("fresh sequence");
    assert_eq!(reused.values(), fresh.values());
    assert_eq!(state.state_bytes(), fresh_state.state_bytes());
}

#[test]
fn chunked_acceptance_and_silu_gate_and_error_checks() {
    let input = make_input(TOKENS, 51);
    let state = chunked(input.values(), &[3, 1, 9], 53, &Mode::Normal);
    assert_eq!(state.cursor(), 13);

    let silu_oracle_weights = ref_weights(53, &Mode::Normal);
    let silu_reference = oracle(&silu_oracle_weights, &GdnGate::Silu, input.values());
    let mut silu_state = state_from(ref_weights(53, &Mode::Normal), GdnGate::Silu);
    let silu_output = gdn(&mut silu_state, &input).expect("silu GDN");
    for (index, (actual, expected)) in silu_output
        .values()
        .iter()
        .zip(silu_reference.outputs.iter())
        .enumerate()
    {
        compare_close(*actual, *expected, 2e-5, &format!("silu output {index}"));
    }
    for (index, (actual, expected)) in silu_state
        .recurrent_state()
        .iter()
        .zip(silu_reference.states[TOKENS - 1].iter())
        .enumerate()
    {
        compare_close(*actual, *expected, 2e-5, &format!("silu state {index}"));
    }
    assert_eq!(silu_state.cursor(), TOKENS);

    let mut state = state_from(ref_weights(53, &Mode::Normal), GdnGate::Sigmoid);
    let mut bad_values = Vec::with_capacity(input.values().len());
    bad_values.extend_from_slice(input.values());
    bad_values[0] = f32::NAN;
    let bad = Activations::new(TOKENS, HIDDEN, bad_values).expect("bad input");
    assert_eq!(gdn(&mut state, &bad).err(), Some(GdnError::NonFinite));
    assert_eq!(state.cursor(), 0);
    assert_eq!(
        Activations::new(1, HIDDEN, vec![0.0; HIDDEN - 1]).err(),
        Some(GdnError::InvalidDimensions)
    );
    let wrong_shape =
        Activations::new(1, HIDDEN + 1, vec![0.0; HIDDEN + 1]).expect("wrong width input");
    assert_eq!(
        gdn(&mut state, &wrong_shape).err(),
        Some(GdnError::InvalidActivations)
    );
}

fn ref_rms_groups(input: &[f32], weight: &[f32], epsilon: f32, groups: usize) -> Vec<f32> {
    let group_size = input.len() / groups;
    let mut output = Vec::with_capacity(input.len());
    for group in 0..groups {
        let start = group * group_size;
        let mut variance = 0.0_f32;
        for index in 0..group_size {
            let value = input[start + index];
            variance += value * value;
        }
        variance /= group_size as f32;
        let inverse = (1.0_f64 / sqrt64((variance + epsilon) as f64)) as f32;
        for index in 0..group_size {
            let position = start + index;
            output.push(round_bf16(
                (input[position] * inverse) * (1.0 + weight[position]),
            ));
        }
    }
    output
}

fn fixture_mixed(
    hidden: &[f32],
    hc_norm: &[f32],
    down_weight: &[f32],
    up_weight: &[f32],
) -> Vec<f32> {
    let tokens = hidden.len() / 128;
    let mut mixed = Vec::with_capacity(tokens * 32);
    for token in 0..tokens {
        let normed = ref_rms_groups(&hidden[token * 128..(token + 1) * 128], hc_norm, EPSILON, 4);
        let down = linear_bf16(down_weight, 8, 128, &normed);
        let mut down_activated = Vec::with_capacity(8);
        for value in down {
            down_activated.push(round_bf16(ref_silu(round_bf16(value / 4.0))));
        }
        let up = linear_bf16(up_weight, 128, 8, &down_activated);
        let mut weights = Vec::with_capacity(128);
        for value in up {
            weights.push(round_bf16(ref_sigmoid(value)));
        }
        let mut mean = [0.0_f32; 32];
        for stream in 0..4 {
            for (index, mean_value) in mean.iter_mut().enumerate() {
                let position = stream * 32 + index;
                *mean_value += round_bf16(weights[position] * normed[position]);
            }
        }
        for value in mean {
            mixed.push(round_bf16(value / 4.0));
        }
    }
    mixed
}

#[test]
fn fixture_gdn_layer0_boundaries_match_frozen_oracle() {
    let manifest = support::load_manifest();
    let seed = manifest
        .get("model")
        .get("weight_generator")
        .get("seed")
        .unsigned();
    let scale = manifest
        .get("model")
        .get("weight_generator")
        .get("scale")
        .number();
    let wanted = [
        "model.embed_tokens.weight",
        "model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.in_proj_z.weight",
        "model.layers.0.linear_attn.in_proj_b.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
        "model.layers.0.linear_attn.conv1d.weight",
        "model.layers.0.linear_attn.A_log",
        "model.layers.0.linear_attn.dt_bias",
        "model.layers.0.linear_attn.norm.weight",
        "model.layers.0.linear_attn.out_proj.weight",
    ];
    let mut generated = support::generate_weights(&manifest, &wanted, seed, scale);
    let embedding = support::take_weight(&mut generated, "model.embed_tokens.weight");
    let hc_norm = support::take_weight(
        &mut generated,
        "model.layers.0.attn_hyper_connection.hc_norm.weight",
    );
    let down_weight = support::take_weight(
        &mut generated,
        "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    );
    let up_weight = support::take_weight(
        &mut generated,
        "model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    );
    let in_proj_qkv = support::take_weight(
        &mut generated,
        "model.layers.0.linear_attn.in_proj_qkv.weight",
    );
    let in_proj_z = support::take_weight(
        &mut generated,
        "model.layers.0.linear_attn.in_proj_z.weight",
    );
    let in_proj_b = support::take_weight(
        &mut generated,
        "model.layers.0.linear_attn.in_proj_b.weight",
    );
    let in_proj_a = support::take_weight(
        &mut generated,
        "model.layers.0.linear_attn.in_proj_a.weight",
    );
    let conv1d = support::take_weight(&mut generated, "model.layers.0.linear_attn.conv1d.weight");
    let a_log = support::take_weight(&mut generated, "model.layers.0.linear_attn.A_log");
    let dt_bias = support::take_weight(&mut generated, "model.layers.0.linear_attn.dt_bias");
    let norm = support::take_weight(&mut generated, "model.layers.0.linear_attn.norm.weight");
    let out_proj =
        support::take_weight(&mut generated, "model.layers.0.linear_attn.out_proj.weight");
    assert_eq!(norm.len(), 8);
    assert_eq!(embedding.len(), 64 * 32);
    let ids: Vec<u32> = manifest
        .get("trace")
        .get("ids")
        .array()
        .iter()
        .map(|value| value.unsigned() as u32)
        .collect();
    let mut hidden = Vec::with_capacity(ids.len() * 128);
    for id in &ids {
        let start = *id as usize * 32;
        for _stream in 0..4 {
            hidden.extend_from_slice(&embedding[start..start + 32]);
        }
    }
    let mixed = fixture_mixed(&hidden, &hc_norm, &down_weight, &up_weight);
    let mut state = GdnState::new(
        GdnWeights::new(
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            conv1d,
            a_log,
            dt_bias,
            norm,
            out_proj,
        ),
        GdnShape {
            hidden: 32,
            key_heads: 2,
            key_head_dim: 8,
            value_heads: 4,
            value_head_dim: 8,
            conv_kernel: 4,
        },
        GdnGate::Sigmoid,
        1e-6,
    )
    .expect("fixture GDN state");
    let boundaries = manifest
        .get("trace")
        .get("state_boundaries")
        .get("gdn")
        .array()[0]
        .get("after_token")
        .array();
    for token in 0..ids.len() {
        let mut values = Vec::with_capacity(32);
        values.extend_from_slice(&mixed[token * 32..(token + 1) * 32]);
        let input = Activations::new(1, 32, values).expect("fixture token");
        let _ = gdn(&mut state, &input).expect("fixture GDN");
        let expected: Vec<f32> = boundaries[token]
            .get("state")
            .array()
            .iter()
            .map(|value| value.number() as f32)
            .collect();
        assert_eq!(expected.len(), state.recurrent_state().len());
        for (index, (actual, expected)) in state
            .recurrent_state()
            .iter()
            .zip(expected.iter())
            .enumerate()
        {
            compare_close(
                *actual,
                *expected,
                5e-5,
                &format!("fixture state token {token} index {index}"),
            );
        }
    }
    let conv_state = manifest
        .get("trace")
        .get("state_boundaries")
        .get("conv_state")
        .get("model.layers.0")
        .get("values");
    let mut expected_conv = Vec::new();
    for row in conv_state.array() {
        for value in row.array() {
            expected_conv.push(value.number() as f32);
        }
    }
    assert_eq!(expected_conv.len(), state.conv_state().len());
    for (index, (actual, expected)) in state
        .conv_state()
        .iter()
        .zip(expected_conv.iter())
        .enumerate()
    {
        assert_eq!(
            f32_to_bf16(*actual),
            f32_to_bf16(*expected),
            "fixture conv state {index}"
        );
    }
}
