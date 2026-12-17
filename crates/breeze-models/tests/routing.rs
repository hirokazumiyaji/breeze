mod support;

use breeze_core::quant::{bf16_to_f32, f32_to_bf16};
use breeze_models::qwen4::gdn::Activations;
use breeze_models::qwen4::gdn::{GdnGate, GdnShape, GdnState, GdnWeights, gdn};
use breeze_models::qwen4::moe::{Experts, MoeError, moe, moe_traced, route_token, top_k};
use breeze_models::qwen4::streams::Streams;
use breeze_models::qwen4::streams::{Mixer, StreamError, mix, try_mix};

const STREAMS: usize = 4;
const HIDDEN: usize = 4;
const LOWRANK: usize = 2;
const MIX_TOKENS: usize = 3;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const INTERMEDIATE: usize = 3;
const SHARED_INTERMEDIATE: usize = 3;
const MOE_TOKENS: usize = 5;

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
            values.push(round_bf16(((unit * 2.0 - 1.0) * scale as f64) as f32));
        }
        values
    }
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

fn linear(weight: &[f32], out_features: usize, in_features: usize, input: &[f32]) -> Vec<f32> {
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

fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32, groups: usize) -> Vec<f32> {
    let group_size = input.len() / groups;
    let mut output = vec![0.0_f32; input.len()];
    for group in 0..groups {
        let start = group * group_size;
        let mut variance = 0.0_f32;
        for index in 0..group_size {
            let value = input[start + index];
            variance += value * value;
        }
        variance /= group_size as f32;
        let inverse = (1.0_f64 / ((variance + epsilon) as f64).sqrt()) as f32;
        for index in 0..group_size {
            let position = start + index;
            output[position] = round_bf16((input[position] * inverse) * (1.0 + weight[position]));
        }
    }
    output
}

struct MixArrays {
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Vec<f32>,
}

fn mix_arrays(seed: u64) -> MixArrays {
    let mut rng = Rng { state: seed };
    MixArrays {
        norm: rng.values(STREAMS * HIDDEN, 0.2),
        down: rng.values(LOWRANK * STREAMS * HIDDEN, 0.3),
        up: rng.values(STREAMS * HIDDEN * LOWRANK, 0.3),
        inject: rng.values(STREAMS * STREAMS * HIDDEN, 0.35),
    }
}

fn ref_mix(input: &[f32], arrays: &MixArrays) -> (Vec<f32>, Vec<f32>) {
    let hc_hidden = STREAMS * HIDDEN;
    let mut mixed = Vec::new();
    let mut injections = Vec::new();
    for token in 0..MIX_TOKENS {
        let row = &input[token * hc_hidden..(token + 1) * hc_hidden];
        let normed = rms_norm(row, &arrays.norm, 1e-6, STREAMS);
        let down = linear(&arrays.down, LOWRANK, hc_hidden, &normed);
        let mut activated = Vec::with_capacity(LOWRANK);
        for value in down {
            activated.push(round_bf16(ref_silu(round_bf16(value / STREAMS as f32))));
        }
        let up = linear(&arrays.up, hc_hidden, LOWRANK, &activated);
        let mut mean = [0.0_f32; HIDDEN];
        for stream in 0..STREAMS {
            for (index, mean_value) in mean.iter_mut().enumerate() {
                let position = stream * HIDDEN + index;
                let weight = round_bf16(ref_sigmoid(up[position]));
                *mean_value += round_bf16(weight * normed[position]);
            }
        }
        for value in mean {
            mixed.push(round_bf16(value / STREAMS as f32));
        }
        let raw = linear(&arrays.inject, STREAMS, hc_hidden, &normed);
        for value in raw {
            let scaled = round_bf16(value / STREAMS as f32);
            let gated = round_bf16(ref_sigmoid(scaled));
            injections.push(round_bf16(2.0 * gated));
        }
    }
    (mixed, injections)
}

fn make_streams(seed: u64, tokens: usize) -> Streams {
    let mut rng = Rng { state: seed };
    let values = rng.values(tokens * STREAMS * HIDDEN, 0.8);
    let mut ids = Vec::with_capacity(tokens);
    for token in 0..tokens {
        ids.push(token as u32);
    }
    Streams::new(ids, STREAMS * HIDDEN, values).expect("streams")
}

#[test]
fn top_k_acceptance_ties_and_extreme_finite_logits() {
    assert_eq!(top_k(&[1.0, 1.0, 0.0], 2), vec![0, 1]);
    assert_eq!(top_k(&[2.0, 2.0, 2.0, 2.0], 3), vec![0, 1, 2]);
    assert_eq!(top_k(&[0.0, 2.0, 1.0], 2), vec![1, 2]);
    let extreme = [f32::MAX, -f32::MAX, 0.0, -1.0];
    assert_eq!(top_k(&extreme, TOP_K), vec![0, 1]);
    assert_eq!(top_k(&[f32::NEG_INFINITY, 0.0], 1), vec![1]);
}

#[test]
fn mixer_matches_reference_no_injection_and_combination() {
    let streams = make_streams(7, MIX_TOKENS);
    let reference_arrays = mix_arrays(11);
    let expected = ref_mix(streams.values(), &reference_arrays);
    let mixer = Mixer::new(
        STREAMS,
        HIDDEN,
        LOWRANK,
        reference_arrays.norm,
        reference_arrays.down,
        reference_arrays.up,
        Some(reference_arrays.inject),
        1e-6,
    )
    .expect("mixer");
    let mixed = mix(&streams, &mixer);
    assert_eq!(mixed.activations().values(), expected.0.as_slice());
    assert_eq!(mixed.injections(), expected.1.as_slice());
    assert_eq!(mixed.streams(), STREAMS);
    assert_eq!(mixed.hidden(), HIDDEN);

    let bad_streams = Streams::new(
        vec![0],
        STREAMS * HIDDEN + 1,
        vec![0.0; STREAMS * HIDDEN + 1],
    )
    .expect("bad width streams");
    assert_eq!(
        try_mix(&bad_streams, &mixer).err(),
        Some(StreamError::InvalidStreams)
    );
    let mut nonfinite_values = Vec::with_capacity(MIX_TOKENS * STREAMS * HIDDEN);
    nonfinite_values.extend_from_slice(streams.values());
    nonfinite_values[0] = f32::NAN;
    let mut stream_ids = Vec::with_capacity(MIX_TOKENS);
    for token in 0..MIX_TOKENS {
        stream_ids.push(token as u32);
    }
    let nonfinite_streams =
        Streams::new(stream_ids, STREAMS * HIDDEN, nonfinite_values).expect("nonfinite streams");
    assert_eq!(
        try_mix(&nonfinite_streams, &mixer).err(),
        Some(StreamError::NonFinite)
    );
    let empty_streams =
        Streams::new(Vec::new(), STREAMS * HIDDEN, Vec::new()).expect("empty streams");
    let empty_mixed = mix(&empty_streams, &mixer);
    assert!(empty_mixed.has_injections());
    assert!(empty_mixed.injections().is_empty());
    assert_eq!(
        empty_mixed
            .combine_residual(&[], &[])
            .map(|values| values.len()),
        Ok(0)
    );
    let no_injection = {
        let arrays = mix_arrays(11);
        Mixer::new(
            STREAMS,
            HIDDEN,
            LOWRANK,
            arrays.norm,
            arrays.down,
            arrays.up,
            None,
            1e-6,
        )
        .expect("no injection mixer")
    };
    let plain = mix(&streams, &no_injection);
    assert!(!plain.has_injections());
    assert_eq!(plain.activations().values(), expected.0.as_slice());
    assert_eq!(
        plain.combine_residual(streams.values(), &[0.0; MIX_TOKENS * HIDDEN]),
        Err(StreamError::MissingInjection)
    );

    let mut layer_output = Vec::with_capacity(MIX_TOKENS * HIDDEN);
    for token in 0..MIX_TOKENS {
        for index in 0..HIDDEN {
            layer_output.push(round_bf16((token as f32 + index as f32) * 0.125 - 0.25));
        }
    }
    let combined = mixed
        .combine_residual(streams.values(), &layer_output)
        .expect("combine");
    for token in 0..MIX_TOKENS {
        for stream in 0..STREAMS {
            for index in 0..HIDDEN {
                let position = (token * STREAMS + stream) * HIDDEN + index;
                let injection = expected.1[token * STREAMS + stream];
                let delta = round_bf16(injection * layer_output[token * HIDDEN + index]);
                assert_eq!(
                    combined[position],
                    round_bf16(streams.values()[position] + delta)
                );
            }
        }
    }
    assert_eq!(
        mixed.combine_residual(&streams.values()[..1], &[]),
        Err(StreamError::InvalidStreams)
    );
    let mut bad_residual = Vec::with_capacity(streams.values().len());
    bad_residual.extend_from_slice(streams.values());
    bad_residual[0] = f32::INFINITY;
    assert_eq!(
        mixed.combine_residual(&bad_residual, &layer_output),
        Err(StreamError::NonFinite)
    );
    let overflow_mixer = Mixer::new(
        1,
        2,
        1,
        vec![3.0e38_f32, 0.0],
        vec![-1.0_f32, 0.0],
        vec![0.0_f32, 0.0],
        None,
        1e-6,
    )
    .expect("overflow mixer");
    let overflow_streams = Streams::new(vec![0], 2, vec![1.0_f32, 0.0]).expect("overflow streams");
    assert_eq!(
        try_mix(&overflow_streams, &overflow_mixer).err(),
        Some(StreamError::NonFinite)
    );
}

#[test]
fn independent_attention_and_mlp_injections_are_separate() {
    let streams = make_streams(13, MIX_TOKENS);
    let arrays_a = mix_arrays(17);
    let inject_a = arrays_a.inject;
    let mut inject_b = Vec::with_capacity(inject_a.len());
    for value in &inject_a {
        inject_b.push(round_bf16(-*value));
    }
    let mixer_a = Mixer::new(
        STREAMS,
        HIDDEN,
        LOWRANK,
        mix_arrays(17).norm,
        mix_arrays(17).down,
        mix_arrays(17).up,
        Some(inject_a),
        1e-6,
    )
    .expect("mixer a");
    let mixer_b = Mixer::new(
        STREAMS,
        HIDDEN,
        LOWRANK,
        mix_arrays(17).norm,
        mix_arrays(17).down,
        mix_arrays(17).up,
        Some(inject_b),
        1e-6,
    )
    .expect("mixer b");
    let mixed_a = mix(&streams, &mixer_a);
    let mixed_b = mix(&streams, &mixer_b);
    assert_eq!(
        mixed_a.activations().values(),
        mixed_b.activations().values()
    );
    assert_ne!(mixed_a.injections(), mixed_b.injections());
    let mut attention = vec![0.0_f32; MIX_TOKENS * HIDDEN];
    let mut mlp = vec![0.0_f32; MIX_TOKENS * HIDDEN];
    for (index, value) in attention.iter_mut().enumerate() {
        *value = round_bf16(index as f32 * 0.0625 - 0.5);
    }
    for (index, value) in mlp.iter_mut().enumerate() {
        *value = round_bf16(0.75 - index as f32 * 0.09375);
    }
    let attention_a = mixed_a
        .combine_residual(streams.values(), &attention)
        .expect("attention a");
    let mlp_a = mixed_a
        .combine_residual(streams.values(), &mlp)
        .expect("mlp a");
    let attention_b = mixed_b
        .combine_residual(streams.values(), &attention)
        .expect("attention b");
    let mlp_b = mixed_b
        .combine_residual(streams.values(), &mlp)
        .expect("mlp b");
    assert_ne!(attention_a, attention_b);
    assert_ne!(mlp_a, mlp_b);
    assert_ne!(attention_a, mlp_a);
}

struct ExpertArrays {
    router: Vec<f32>,
    gate_up: Vec<f32>,
    down: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_up: Vec<f32>,
    shared_down: Vec<f32>,
    shared_router: Vec<f32>,
}

fn expert_arrays(seed: u64, force_first_two: bool, skipped_huge: bool) -> ExpertArrays {
    let mut rng = Rng { state: seed };
    let hidden = HIDDEN;
    let mut router = rng.values(EXPERTS * hidden, 0.3);
    let mut gate_up = rng.values(EXPERTS * 2 * INTERMEDIATE * hidden, 0.35);
    let mut down = rng.values(EXPERTS * hidden * INTERMEDIATE, 0.35);
    let shared_gate = rng.values(SHARED_INTERMEDIATE * hidden, 0.35);
    let shared_up = rng.values(SHARED_INTERMEDIATE * hidden, 0.35);
    let shared_down = rng.values(hidden * SHARED_INTERMEDIATE, 0.35);
    let shared_router = rng.values(hidden, 0.35);
    if force_first_two {
        for index in 0..hidden {
            router[index] = 1.0;
            router[hidden + index] = 0.5;
            router[2 * hidden + index] = -1.0;
            router[3 * hidden + index] = -2.0;
        }
    }
    if skipped_huge {
        for expert in 2..EXPERTS {
            let gate_start = expert * 2 * INTERMEDIATE * hidden;
            for index in 0..2 * INTERMEDIATE * hidden {
                gate_up[gate_start + index] = 1.0e30;
            }
            let down_start = expert * hidden * INTERMEDIATE;
            for index in 0..hidden * INTERMEDIATE {
                down[down_start + index] = -1.0e30;
            }
        }
    }
    ExpertArrays {
        router,
        gate_up,
        down,
        shared_gate,
        shared_up,
        shared_down,
        shared_router,
    }
}

fn experts_from(arrays: ExpertArrays, normalize_topk: bool) -> Experts {
    Experts::new(
        HIDDEN,
        EXPERTS,
        TOP_K,
        INTERMEDIATE,
        SHARED_INTERMEDIATE,
        normalize_topk,
        arrays.router,
        arrays.gate_up,
        arrays.down,
        arrays.shared_gate,
        arrays.shared_up,
        arrays.shared_down,
        arrays.shared_router,
    )
    .expect("experts")
}

fn make_activations(tokens: usize, seed: u64) -> Activations {
    let mut rng = Rng { state: seed };
    let values = rng.values(tokens * HIDDEN, 0.9);
    Activations::new(tokens, HIDDEN, values).expect("activations")
}

fn ref_route(
    hidden: &[f32],
    arrays: &ExpertArrays,
    normalize_topk: bool,
) -> (Vec<usize>, Vec<f32>) {
    let logits = linear(&arrays.router, EXPERTS, HIDDEN, hidden);
    let mut maximum = f32::NEG_INFINITY;
    for logit in &logits {
        if *logit > maximum {
            maximum = *logit;
        }
    }
    let mut exponential = Vec::with_capacity(EXPERTS);
    let mut total = 0.0_f32;
    for logit in &logits {
        let value = ref_exp(*logit - maximum);
        exponential.push(value);
        total += value;
    }
    let mut probabilities = Vec::with_capacity(EXPERTS);
    for value in &exponential {
        probabilities.push(value / total);
    }
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by(|left, right| {
        probabilities[*right]
            .total_cmp(&probabilities[*left])
            .then_with(|| left.cmp(right))
    });
    order.truncate(TOP_K);
    let mut weights = Vec::new();
    if normalize_topk {
        let mut sum = 0.0_f64;
        for expert in &order {
            sum += probabilities[*expert] as f64;
        }
        for expert in &order {
            weights.push(round_bf16((probabilities[*expert] as f64 / sum) as f32));
        }
    } else {
        for expert in &order {
            weights.push(round_bf16(probabilities[*expert]));
        }
    }
    (order, weights)
}

fn ref_moe(input: &Activations, arrays: &ExpertArrays, normalize_topk: bool) -> Vec<f32> {
    let gate_up_stride = 2 * INTERMEDIATE * HIDDEN;
    let down_stride = HIDDEN * INTERMEDIATE;
    let mut outputs = Vec::new();
    for token in 0..input.tokens() {
        let row = &input.values()[token * HIDDEN..(token + 1) * HIDDEN];
        let (order, weights) = ref_route(row, arrays, normalize_topk);
        let mut contributions: Vec<(usize, f32)> = Vec::new();
        for (expert, weight) in order.iter().zip(weights.iter()) {
            contributions.push((*expert, *weight));
        }
        contributions.sort_by_key(|left| left.0);
        let mut expert_output = [0.0_f32; HIDDEN];
        for (expert, weight) in contributions {
            let gate_up_start = expert * gate_up_stride;
            let gate_up_values = linear(
                &arrays.gate_up[gate_up_start..gate_up_start + gate_up_stride],
                2 * INTERMEDIATE,
                HIDDEN,
                row,
            );
            let mut activated = Vec::with_capacity(INTERMEDIATE);
            for index in 0..INTERMEDIATE {
                let gate = gate_up_values[index];
                let up = gate_up_values[INTERMEDIATE + index];
                activated.push(round_bf16(round_bf16(ref_silu(gate)) * up));
            }
            let down_start = expert * down_stride;
            let down_values = linear(
                &arrays.down[down_start..down_start + down_stride],
                HIDDEN,
                INTERMEDIATE,
                &activated,
            );
            for index in 0..HIDDEN {
                expert_output[index] =
                    round_bf16(expert_output[index] + round_bf16(weight * down_values[index]));
            }
        }
        let shared_gate = linear(&arrays.shared_gate, SHARED_INTERMEDIATE, HIDDEN, row);
        let shared_up = linear(&arrays.shared_up, SHARED_INTERMEDIATE, HIDDEN, row);
        let mut shared_activated = Vec::with_capacity(SHARED_INTERMEDIATE);
        for index in 0..SHARED_INTERMEDIATE {
            shared_activated.push(round_bf16(
                round_bf16(ref_silu(shared_gate[index])) * shared_up[index],
            ));
        }
        let shared_output = linear(
            &arrays.shared_down,
            HIDDEN,
            SHARED_INTERMEDIATE,
            &shared_activated,
        );
        let shared_logit = linear(&arrays.shared_router, 1, HIDDEN, row);
        let shared_scale = round_bf16(ref_sigmoid(shared_logit[0]));
        for index in 0..HIDDEN {
            outputs.push(round_bf16(
                expert_output[index] + round_bf16(shared_scale * shared_output[index]),
            ));
        }
    }
    outputs
}

#[test]
fn moe_matches_reference_routes_and_outputs() {
    let input = make_activations(MOE_TOKENS, 19);
    for normalize_topk in [true, false] {
        let arrays = expert_arrays(23, false, false);
        let expected_routes: Vec<(Vec<usize>, Vec<f32>)> = (0..MOE_TOKENS)
            .map(|token| {
                ref_route(
                    &input.values()[token * HIDDEN..(token + 1) * HIDDEN],
                    &arrays,
                    normalize_topk,
                )
            })
            .collect();
        let expected_outputs = ref_moe(&input, &arrays, normalize_topk);
        let experts = experts_from(expert_arrays(23, false, false), normalize_topk);
        for (token, expected_route) in expected_routes.iter().enumerate() {
            let route = route_token(
                &input.values()[token * HIDDEN..(token + 1) * HIDDEN],
                &experts,
            )
            .expect("route");
            assert_eq!(route.experts(), expected_route.0.as_slice());
            for (actual, expected) in route.weights().iter().zip(expected_route.1.iter()) {
                assert!(
                    (*actual - *expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                    "weight {actual} vs {expected}"
                );
            }
        }
        let output = moe(&input, &experts).expect("moe");
        assert_eq!(output.values().len(), expected_outputs.len());
        for (index, (actual, expected)) in output
            .values()
            .iter()
            .zip(expected_outputs.iter())
            .enumerate()
        {
            assert!(
                (*actual - *expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                "output {index}: {actual} vs {expected}"
            );
        }
        let mut token_outputs = Vec::new();
        for token in 0..MOE_TOKENS {
            let mut values = Vec::with_capacity(HIDDEN);
            values.extend_from_slice(&input.values()[token * HIDDEN..(token + 1) * HIDDEN]);
            let row = Activations::new(1, HIDDEN, values).expect("token");
            let token_output = moe(&row, &experts).expect("token moe");
            token_outputs.extend_from_slice(token_output.values());
        }
        assert_eq!(token_outputs, output.values());
    }
}

#[test]
fn all_rows_same_expert_and_skipped_experts_have_zero_effect() {
    let mut input_values = Vec::with_capacity(MOE_TOKENS * HIDDEN);
    for token in 0..MOE_TOKENS {
        for index in 0..HIDDEN {
            input_values.push(round_bf16(
                0.5 + token as f32 * 0.125 + index as f32 * 0.0625,
            ));
        }
    }
    let input = Activations::new(MOE_TOKENS, HIDDEN, input_values).expect("input");
    let experts = experts_from(expert_arrays(29, true, false), true);
    let experts_huge_skipped = experts_from(expert_arrays(29, true, true), true);
    for token in 0..MOE_TOKENS {
        let route = route_token(
            &input.values()[token * HIDDEN..(token + 1) * HIDDEN],
            &experts,
        )
        .expect("route");
        assert_eq!(route.experts(), &[0, 1]);
    }
    let (output, trace) = moe_traced(&input, &experts).expect("moe trace");
    assert_eq!(trace.active_experts(), &[0, 1]);
    assert_eq!(trace.gate_up_loads(), 2);
    assert_eq!(trace.down_loads(), 2);
    assert!(!trace.active_experts().contains(&2));
    assert!(!trace.active_experts().contains(&3));
    let output_skipped = moe(&input, &experts_huge_skipped).expect("moe skipped");
    assert_eq!(output.values(), output_skipped.values());

    let arrays_a = expert_arrays(31, false, false);
    let arrays_b = expert_arrays(37, false, false);
    let input_a = make_activations(MOE_TOKENS, 31);
    let experts_a = experts_from(arrays_a, true);
    let experts_b = experts_from(arrays_b, true);
    let out_a = moe(&input_a, &experts_a).expect("a");
    let out_b = moe(&input_a, &experts_b).expect("b");
    assert_ne!(out_a.values(), out_b.values());
}

#[test]
fn shared_gate_contribution_and_error_checks() {
    let input = make_activations(MOE_TOKENS, 43);
    let base_arrays = expert_arrays(47, false, false);
    let zero_shared_router = vec![0.0_f32; base_arrays.shared_router.len()];
    let arrays_zero = expert_arrays(47, false, false);
    let arrays_nonzero = expert_arrays(47, false, false);
    let experts_zero = Experts::new(
        HIDDEN,
        EXPERTS,
        TOP_K,
        INTERMEDIATE,
        SHARED_INTERMEDIATE,
        true,
        arrays_zero.router,
        arrays_zero.gate_up,
        arrays_zero.down,
        arrays_zero.shared_gate,
        arrays_zero.shared_up,
        arrays_zero.shared_down,
        zero_shared_router,
    )
    .expect("zero shared gate");
    let experts_nonzero = experts_from(arrays_nonzero, true);
    let out_zero = moe(&input, &experts_zero).expect("zero shared");
    let out_nonzero = moe(&input, &experts_nonzero).expect("nonzero shared");
    assert_ne!(out_zero.values(), out_nonzero.values());

    let mut bad_values = Vec::with_capacity(input.values().len());
    bad_values.extend_from_slice(input.values());
    bad_values[0] = f32::NAN;
    let bad = Activations::new(MOE_TOKENS, HIDDEN, bad_values).expect("bad");
    assert_eq!(moe(&bad, &experts_nonzero).err(), Some(MoeError::NonFinite));
    let mut huge_router_arrays = expert_arrays(47, false, false);
    huge_router_arrays.router.fill(f32::MAX);
    let huge_router = experts_from(huge_router_arrays, true);
    assert_eq!(
        route_token(&input.values()[..HIDDEN], &huge_router).err(),
        Some(MoeError::NonFinite)
    );
    let wrong = Activations::new(1, HIDDEN + 1, vec![0.0; HIDDEN + 1]).expect("wrong");
    assert_eq!(
        moe(&wrong, &experts_nonzero).err(),
        Some(MoeError::InvalidActivations)
    );
    assert_eq!(
        Experts::new(
            HIDDEN,
            EXPERTS,
            TOP_K,
            INTERMEDIATE,
            SHARED_INTERMEDIATE,
            true,
            base_arrays.router,
            base_arrays.gate_up,
            {
                let mut bad_down = Vec::with_capacity(1);
                bad_down.extend_from_slice(&base_arrays.down[..1]);
                bad_down
            },
            base_arrays.shared_gate,
            base_arrays.shared_up,
            base_arrays.shared_down,
            base_arrays.shared_router,
        )
        .err(),
        Some(MoeError::InvalidWeights)
    );
}

#[test]
fn fixture_layer0_gated_residual_gdn_and_moe_match_pinned_trace() {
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
        "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.in_proj_z.weight",
        "model.layers.0.linear_attn.in_proj_b.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
        "model.layers.0.linear_attn.conv1d.weight",
        "model.layers.0.linear_attn.A_log",
        "model.layers.0.linear_attn.dt_bias",
        "model.layers.0.linear_attn.norm.weight",
        "model.layers.0.linear_attn.out_proj.weight",
        "model.layers.0.mlp_hyper_connection.hc_norm.weight",
        "model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        "model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.layers.0.mlp.shared_expert.up_proj.weight",
        "model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.layers.0.mlp.shared_expert_gate.weight",
    ];
    let mut generated = support::generate_weights(&manifest, &wanted, seed, scale);
    let embedding = support::take_weight(&mut generated, "model.embed_tokens.weight");
    let attn_norm = support::take_weight(
        &mut generated,
        "model.layers.0.attn_hyper_connection.hc_norm.weight",
    );
    let attn_down = support::take_weight(
        &mut generated,
        "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    );
    let attn_up = support::take_weight(
        &mut generated,
        "model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    );
    let attn_inject = support::take_weight(
        &mut generated,
        "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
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
    let gdn_norm = support::take_weight(&mut generated, "model.layers.0.linear_attn.norm.weight");
    let out_proj =
        support::take_weight(&mut generated, "model.layers.0.linear_attn.out_proj.weight");
    let mlp_norm = support::take_weight(
        &mut generated,
        "model.layers.0.mlp_hyper_connection.hc_norm.weight",
    );
    let mlp_down = support::take_weight(
        &mut generated,
        "model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    );
    let mlp_up = support::take_weight(
        &mut generated,
        "model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    );
    let mlp_inject = support::take_weight(
        &mut generated,
        "model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
    );
    let router = support::take_weight(&mut generated, "model.layers.0.mlp.gate.weight");
    let gate_up = support::take_weight(&mut generated, "model.layers.0.mlp.experts.gate_up_proj");
    let down = support::take_weight(&mut generated, "model.layers.0.mlp.experts.down_proj");
    let shared_gate = support::take_weight(
        &mut generated,
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
    );
    let shared_up = support::take_weight(
        &mut generated,
        "model.layers.0.mlp.shared_expert.up_proj.weight",
    );
    let shared_down = support::take_weight(
        &mut generated,
        "model.layers.0.mlp.shared_expert.down_proj.weight",
    );
    let shared_router = support::take_weight(
        &mut generated,
        "model.layers.0.mlp.shared_expert_gate.weight",
    );
    let ids: Vec<u32> = manifest
        .get("trace")
        .get("ids")
        .array()
        .iter()
        .map(|value| value.unsigned() as u32)
        .collect();
    let tokens = ids.len();
    let mut hidden = Vec::with_capacity(tokens * 128);
    for id in &ids {
        let start = *id as usize * 32;
        for _stream in 0..4 {
            hidden.extend_from_slice(&embedding[start..start + 32]);
        }
    }
    let mut token_ids = Vec::with_capacity(tokens);
    token_ids.extend_from_slice(&ids);
    let streams = Streams::new(token_ids, 128, hidden).expect("fixture streams");
    let attn_mixer = Mixer::new(
        4,
        32,
        8,
        attn_norm,
        attn_down,
        attn_up,
        Some(attn_inject),
        1e-6,
    )
    .expect("attn mixer");
    let attn_mixed = mix(&streams, &attn_mixer);
    let mut gdn_state = GdnState::new(
        GdnWeights::new(
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            conv1d,
            a_log,
            dt_bias,
            gdn_norm,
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
    .expect("gdn state");
    let gdn_output = gdn(&mut gdn_state, attn_mixed.activations()).expect("gdn");
    let combined = attn_mixed
        .combine_residual(streams.values(), gdn_output.values())
        .expect("combine attn");
    let mlp_streams = Streams::new(ids, 128, combined).expect("mlp streams");
    let mlp_mixer = Mixer::new(4, 32, 8, mlp_norm, mlp_down, mlp_up, Some(mlp_inject), 1e-6)
        .expect("mlp mixer");
    let mlp_mixed = mix(&mlp_streams, &mlp_mixer);
    let experts = Experts::new(
        32,
        4,
        2,
        16,
        16,
        true,
        router,
        gate_up,
        down,
        shared_gate,
        shared_up,
        shared_down,
        shared_router,
    )
    .expect("fixture experts");
    let moe_output = moe(mlp_mixed.activations(), &experts).expect("fixture moe");
    let layer_hidden = mlp_mixed
        .combine_residual(mlp_streams.values(), moe_output.values())
        .expect("combine mlp");
    let expected_hidden = manifest.get("trace").get("layer_hidden").array()[0].array();
    assert_eq!(expected_hidden.len(), tokens);
    for token in 0..tokens {
        let expected = expected_hidden[token].array();
        assert_eq!(expected.len(), 128);
        for index in 0..128 {
            let actual = layer_hidden[token * 128 + index];
            let expected = expected[index].number() as f32;
            assert!(
                (actual - expected).abs() <= 5e-5 * (1.0 + expected.abs()),
                "layer hidden token {token} index {index}: {actual} vs {expected}"
            );
        }
    }
    let expected_selections = manifest.get("trace").get("selected_experts").array()[0]
        .get("positions")
        .array();
    assert_eq!(expected_selections.len(), tokens);
    for (token, expected_selection) in expected_selections.iter().enumerate() {
        let row = &mlp_mixed.activations().values()[token * 32..(token + 1) * 32];
        let route = route_token(row, &experts).expect("fixture route");
        let expected = expected_selection.get("experts").array();
        let expected_indices: Vec<usize> = expected
            .iter()
            .map(|value| value.unsigned() as usize)
            .collect();
        assert_eq!(route.experts(), expected_indices.as_slice());
        let expected_weights = expected_selection.get("weights").array();
        for (actual, expected) in route.weights().iter().zip(expected_weights.iter()) {
            let expected = expected.number() as f32;
            assert!(
                (*actual - expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                "route weight token {token}: {actual} vs {expected}"
            );
        }
    }
}
