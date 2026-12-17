mod support;

use breeze_core::pages::{KvEncoding, PageId};
use breeze_core::quant::{bf16_to_f32, f32_to_bf16};
use breeze_models::qwen4::gdn::Activations;
use breeze_models::qwen4::qsa::{
    QsaError, QsaShape, QsaState, QsaWeights, qsa, select_groups, selected_positions,
    visible_positions,
};

const HIDDEN: usize = 8;
const NUM_HEADS: usize = 2;
const NUM_KV_HEADS: usize = 1;
const HEAD_DIM: usize = 4;
const ROTARY_DIM: usize = 2;
const INDEXER_HEADS: usize = 2;
const INDEXER_DIM: usize = 4;
const INDEXER_BUDGET: usize = 8;
const COMPRESS_RATIO: usize = 4;
const MAX_POSITIONS: usize = 64;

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

fn shape() -> QsaShape {
    QsaShape {
        hidden: HIDDEN,
        num_heads: NUM_HEADS,
        num_kv_heads: NUM_KV_HEADS,
        head_dim: HEAD_DIM,
        rotary_dim: ROTARY_DIM,
        rope_theta: 10_000_000.0,
        indexer_heads: INDEXER_HEADS,
        indexer_dim: INDEXER_DIM,
        indexer_budget: INDEXER_BUDGET,
        compress_ratio: COMPRESS_RATIO,
        max_positions: MAX_POSITIONS,
    }
}

fn weights(seed: u64) -> QsaWeights {
    let mut rng = Rng { state: seed };
    let q_proj = rng.values(NUM_HEADS * HEAD_DIM * 2 * HIDDEN, 0.3);
    let k_proj = rng.values(NUM_KV_HEADS * HEAD_DIM * HIDDEN, 0.3);
    let v_proj = rng.values(NUM_KV_HEADS * HEAD_DIM * HIDDEN, 0.3);
    let o_proj = rng.values(HIDDEN * NUM_HEADS * HEAD_DIM, 0.3);
    let q_norm = rng.values(HEAD_DIM, 0.2);
    let k_norm = rng.values(HEAD_DIM, 0.2);
    let indexer_qk_proj = rng.values((INDEXER_HEADS + 1) * INDEXER_DIM * HIDDEN, 0.3);
    let indexer_q_norm = rng.values(INDEXER_DIM, 0.2);
    let indexer_k_norm = rng.values(INDEXER_DIM, 0.2);
    QsaWeights::new(
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        indexer_qk_proj,
        indexer_q_norm,
        indexer_k_norm,
    )
}

fn make_state(seed: u64) -> QsaState {
    QsaState::new(weights(seed), shape(), 1e-6).expect("QSA state")
}

fn make_input(tokens: usize, seed: u64) -> Activations {
    let mut rng = Rng { state: seed };
    let values = rng.values(tokens * HIDDEN, 0.8);
    Activations::new(tokens, HIDDEN, values).expect("QSA input")
}

fn chunked(input: &Activations, partitions: &[usize], seed: u64) -> (Vec<f32>, QsaState) {
    let mut state = make_state(seed);
    let mut outputs = Vec::new();
    let mut start = 0_usize;
    for count in partitions {
        let mut values = Vec::with_capacity(count * HIDDEN);
        values.extend_from_slice(&input.values()[start * HIDDEN..(start + count) * HIDDEN]);
        let chunk = Activations::new(*count, HIDDEN, values).expect("chunk");
        let out = qsa(&mut state, &chunk).expect("chunk QSA");
        outputs.extend_from_slice(out.values());
        start += count;
    }
    (outputs, state)
}

#[test]
fn visible_positions_cover_group_boundaries_and_budget() -> Result<(), QsaError> {
    assert_eq!(visible_positions(2051)?.len(), 2051);
    assert_eq!(visible_positions(usize::MAX)?.len(), 2051);
    assert_eq!(visible_positions(3)?, vec![0, 1, 2]);
    assert_eq!(visible_positions(4)?, vec![0, 1, 2, 3]);
    assert_eq!(visible_positions(5)?, vec![0, 1, 2, 3, 4]);
    for visible in 2047..=2051 {
        let positions = visible_positions(visible)?;
        assert_eq!(positions.len(), visible);
        assert_eq!(positions.last(), Some(&(visible - 1)));
    }
    let positions_2052 = visible_positions(2052)?;
    assert_eq!(positions_2052.len(), 2048);
    assert_eq!(positions_2052.last(), Some(&2047));
    let complete_2052 = 2052 / 4;
    let selected_2052 = select_groups(&vec![0.0_f32; complete_2052], 512);
    assert_eq!(selected_2052.len(), 512);
    assert_eq!(selected_2052.first(), Some(&0));
    assert_eq!(selected_2052.last(), Some(&511));
    let positions_2053 = visible_positions(2053)?;
    assert_eq!(positions_2053.len(), 2049);
    assert_eq!(positions_2053.last(), Some(&2052));
    let scores = [5.0_f32, 1.0, 5.0, 3.0, 1.0, 4.0];
    assert_eq!(select_groups(&scores, 3), vec![0, 2, 5]);
    assert_eq!(select_groups(&scores, 6), vec![0, 2, 5, 3, 1, 4]);
    assert_eq!(select_groups(&scores, 0), Vec::<usize>::new());
    for budget in 0..=scores.len() {
        let mut exhaustive: Vec<usize> = (0..scores.len()).collect();
        exhaustive.sort_by(|left, right| {
            scores[*right]
                .total_cmp(&scores[*left])
                .then_with(|| left.cmp(right))
        });
        exhaustive.truncate(budget);
        assert_eq!(select_groups(&scores, budget), exhaustive);
    }
    let expanded = selected_positions(&[2, 0], 3, 4, 13);
    assert_eq!(expanded, vec![0, 1, 2, 3, 8, 9, 10, 11, 12]);
    Ok(())
}

#[test]
fn chunked_qsa_matches_whole_and_retains_expected_state() {
    let input = make_input(13, 7);
    let mut whole_state = make_state(11);
    let whole = qsa(&mut whole_state, &input).expect("whole QSA");
    assert_eq!(whole_state.cursor(), 13);
    assert_eq!(whole_state.keys().len(), 13 * NUM_KV_HEADS * HEAD_DIM);
    assert_eq!(whole_state.values().len(), 13 * NUM_KV_HEADS * HEAD_DIM);
    assert_eq!(
        whole_state.compressed_keys().len(),
        (13 / COMPRESS_RATIO) * INDEXER_DIM
    );
    assert_eq!(
        whole_state.index_tail().len(),
        (13 % COMPRESS_RATIO) * INDEXER_DIM
    );
    for partitions in [
        &[3_usize, 1, 9][..],
        &[1; 13][..],
        &[7, 6][..],
        &[5, 4, 4][..],
    ] {
        let (outputs, state) = chunked(&input, partitions, 11);
        assert_eq!(outputs, whole.values());
        assert_eq!(state.state_bytes(), whole_state.state_bytes());
        assert_eq!(state.cursor(), 13);
    }
}

#[test]
fn ratio_four_tail_and_trace_cross_group_boundaries() {
    let input = make_input(13, 61);
    let mut state = make_state(67);
    for token in 0..7 {
        let mut values = Vec::with_capacity(HIDDEN);
        values.extend_from_slice(&input.values()[token * HIDDEN..(token + 1) * HIDDEN]);
        let row = Activations::new(1, HIDDEN, values).expect("row");
        let _ = qsa(&mut state, &row).expect("row QSA");
        let visible = token + 1;
        let complete = visible / COMPRESS_RATIO;
        assert_eq!(state.last_scores().len(), complete);
        assert_eq!(
            state.last_selected_groups().len(),
            (INDEXER_BUDGET / COMPRESS_RATIO).min(complete)
        );
        assert_eq!(
            state.last_logits().len(),
            NUM_HEADS * state.last_positions().len()
        );
        if visible == 3 {
            assert_eq!(state.last_positions(), &[0, 1, 2]);
        } else if visible == 4 {
            assert_eq!(state.last_positions(), &[0, 1, 2, 3]);
        } else if visible == 5 {
            assert_eq!(state.last_positions(), &[0, 1, 2, 3, 4]);
        } else if visible == 6 {
            assert_eq!(state.last_positions(), &[0, 1, 2, 3, 4, 5]);
        }
    }
}

#[test]
fn invalid_budget_multiple_and_position_limit_are_rejected() {
    let mut bad_shape = shape();
    bad_shape.indexer_budget = 6;
    assert_eq!(
        QsaState::new(weights(71), bad_shape, 1e-6).err(),
        Some(QsaError::InvalidDimensions)
    );
    let mut bad_rope = shape();
    bad_rope.rotary_dim = 4;
    bad_rope.rope_theta = 1e-100;
    assert_eq!(
        QsaState::new(weights(71), bad_rope, 1e-6).err(),
        Some(QsaError::InvalidDimensions)
    );
    let mut short_shape = shape();
    short_shape.max_positions = 5;
    let mut state = QsaState::new(weights(73), short_shape, 1e-6).expect("bounded state");
    let input = make_input(6, 79);
    assert_eq!(qsa(&mut state, &input).err(), Some(QsaError::InvalidCursor));
    assert_eq!(state.cursor(), 0);
    let chunk = make_input(5, 79);
    let _ = qsa(&mut state, &chunk).expect("within bound");
    assert_eq!(state.cursor(), 5);
}

#[test]
fn future_tokens_cannot_change_earlier_outputs() {
    let prefix = make_input(7, 19);
    let future_a = make_input(3, 29);
    let mut future_b = Vec::with_capacity(future_a.values().len());
    for _ in future_a.values() {
        future_b.push(-0.75);
    }
    let input_a = Activations::new(10, HIDDEN, {
        let mut values = Vec::with_capacity(10 * HIDDEN);
        values.extend_from_slice(prefix.values());
        values.extend_from_slice(future_a.values());
        values
    })
    .expect("input A");
    let input_b = Activations::new(10, HIDDEN, {
        let mut values = Vec::with_capacity(10 * HIDDEN);
        values.extend_from_slice(prefix.values());
        values.extend_from_slice(&future_b);
        values
    })
    .expect("input B");
    let mut state_a = make_state(23);
    let mut state_b = make_state(23);
    let output_a = qsa(&mut state_a, &input_a).expect("QSA A");
    let output_b = qsa(&mut state_b, &input_b).expect("QSA B");
    assert_eq!(
        &output_a.values()[..7 * HIDDEN],
        &output_b.values()[..7 * HIDDEN]
    );
    assert_eq!(state_a.cursor(), 10);
    assert_eq!(state_b.cursor(), 10);
}

#[test]
fn nonfinite_projection_is_reported_before_state_mutation() {
    let mut rng = Rng { state: 91 };
    let q_proj = rng.values(NUM_HEADS * HEAD_DIM * 2 * HIDDEN, 0.3);
    let mut huge = q_proj;
    huge.fill(f32::MAX);
    let weights = {
        let mut rng = Rng { state: 91 };
        let _ = rng.values(NUM_HEADS * HEAD_DIM * 2 * HIDDEN, 0.3);
        let k_proj = rng.values(NUM_KV_HEADS * HEAD_DIM * HIDDEN, 0.3);
        let v_proj = rng.values(NUM_KV_HEADS * HEAD_DIM * HIDDEN, 0.3);
        let o_proj = rng.values(HIDDEN * NUM_HEADS * HEAD_DIM, 0.3);
        let q_norm = rng.values(HEAD_DIM, 0.2);
        let k_norm = rng.values(HEAD_DIM, 0.2);
        let indexer_qk_proj = rng.values((INDEXER_HEADS + 1) * INDEXER_DIM * HIDDEN, 0.3);
        let indexer_q_norm = rng.values(INDEXER_DIM, 0.2);
        let indexer_k_norm = rng.values(INDEXER_DIM, 0.2);
        QsaWeights::new(
            huge,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer_qk_proj,
            indexer_q_norm,
            indexer_k_norm,
        )
    };
    let mut state = QsaState::new(weights, shape(), 1e-6).expect("huge finite weights");
    let input = make_input(1, 97);
    assert_eq!(qsa(&mut state, &input).err(), Some(QsaError::NonFinite));
    assert_eq!(state.cursor(), 0);
    assert!(state.keys().is_empty());
}

#[test]
fn post_kv_nonfinite_failure_rolls_back_state() {
    let mut rng = Rng { state: 101 };
    let q_proj = rng.values(NUM_HEADS * HEAD_DIM * 2 * HIDDEN, 0.3);
    let k_proj = rng.values(NUM_KV_HEADS * HEAD_DIM * HIDDEN, 0.3);
    let v_proj = rng.values(NUM_KV_HEADS * HEAD_DIM * HIDDEN, 0.3);
    let o_proj = vec![f32::MAX; HIDDEN * NUM_HEADS * HEAD_DIM];
    let q_norm = rng.values(HEAD_DIM, 0.2);
    let k_norm = rng.values(HEAD_DIM, 0.2);
    let indexer_qk_proj = rng.values((INDEXER_HEADS + 1) * INDEXER_DIM * HIDDEN, 0.3);
    let indexer_q_norm = rng.values(INDEXER_DIM, 0.2);
    let indexer_k_norm = rng.values(INDEXER_DIM, 0.2);
    let weights = QsaWeights::new(
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        indexer_qk_proj,
        indexer_q_norm,
        indexer_k_norm,
    );
    let mut state = QsaState::new(weights, shape(), 1e-6).expect("huge finite o_proj");
    let input = Activations::new(1, HIDDEN, vec![1000.0_f32; HIDDEN]).expect("large input");
    assert_eq!(qsa(&mut state, &input).err(), Some(QsaError::NonFinite));
    assert_eq!(state.cursor(), 0);
    assert!(state.keys().is_empty());
    assert!(state.values().is_empty());
    assert!(state.compressed_keys().is_empty());
    assert!(state.index_tail().is_empty());
    assert!(state.last_scores().is_empty());
    assert!(state.last_selected_groups().is_empty());
    assert!(state.last_positions().is_empty());
    assert!(state.last_logits().is_empty());
    let input2 = Activations::new(1, HIDDEN, vec![1000.0_f32; HIDDEN]).expect("large input");
    assert_eq!(qsa(&mut state, &input2).err(), Some(QsaError::NonFinite));
    assert_eq!(state.cursor(), 0);
    assert!(state.keys().is_empty());
    let mut chunk_values = Vec::with_capacity(5 * HIDDEN);
    for token in 0..5 {
        for _ in 0..HIDDEN {
            chunk_values.push(if token < 4 { 0.01_f32 } else { 1000.0_f32 });
        }
    }
    let chunk = Activations::new(5, HIDDEN, chunk_values).expect("mixed chunk");
    assert_eq!(qsa(&mut state, &chunk).err(), Some(QsaError::NonFinite));
    assert_eq!(state.cursor(), 0);
    assert!(state.keys().is_empty());
    assert!(state.values().is_empty());
    assert!(state.compressed_keys().is_empty());
    assert!(state.index_tail().is_empty());
    assert!(state.last_scores().is_empty());
    assert!(state.last_selected_groups().is_empty());
    assert!(state.last_positions().is_empty());
    assert!(state.last_logits().is_empty());
    let small = Activations::new(1, HIDDEN, vec![0.01_f32; HIDDEN]).expect("small input");
    let _ = qsa(&mut state, &small).expect("recovery token");
    assert_eq!(state.cursor(), 1);
    assert_eq!(state.keys().len(), NUM_KV_HEADS * HEAD_DIM);
}

#[test]
fn reset_new_sequence_and_error_checks() {
    let input = make_input(13, 31);
    let mut state = make_state(37);
    let _ = qsa(&mut state, &input).expect("first QSA");
    state.reset();
    assert_eq!(state.cursor(), 0);
    assert!(state.keys().is_empty());
    assert!(state.values().is_empty());
    assert!(state.compressed_keys().is_empty());
    assert!(state.index_tail().is_empty());
    assert!(state.last_scores().is_empty());
    assert!(state.last_selected_groups().is_empty());
    assert!(state.last_positions().is_empty());
    assert!(state.last_logits().is_empty());
    let second = make_input(9, 41);
    let reused = qsa(&mut state, &second).expect("reused QSA");
    let mut fresh_state = make_state(37);
    let fresh = qsa(&mut fresh_state, &second).expect("fresh QSA");
    assert_eq!(reused.values(), fresh.values());
    assert_eq!(state.state_bytes(), fresh_state.state_bytes());
    assert_eq!(state.cursor(), 9);

    let mut bad_values = Vec::with_capacity(input.values().len());
    bad_values.extend_from_slice(input.values());
    bad_values[0] = f32::NAN;
    let bad = Activations::new(13, HIDDEN, bad_values).expect("bad input");
    let mut clean = make_state(37);
    assert_eq!(qsa(&mut clean, &bad).err(), Some(QsaError::NonFinite));
    assert_eq!(clean.cursor(), 0);
    let wrong_shape = Activations::new(1, HIDDEN + 1, vec![0.0; HIDDEN + 1]).expect("wrong width");
    assert_eq!(
        qsa(&mut clean, &wrong_shape).err(),
        Some(QsaError::InvalidActivations)
    );
}

struct RefWeights {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    indexer_qk_proj: Vec<f32>,
    indexer_q_norm: Vec<f32>,
    indexer_k_norm: Vec<f32>,
}

fn ref_weights(seed: u64) -> RefWeights {
    let mut rng = Rng { state: seed };
    RefWeights {
        q_proj: rng.values(NUM_HEADS * HEAD_DIM * 2 * HIDDEN, 0.3),
        k_proj: rng.values(NUM_KV_HEADS * HEAD_DIM * HIDDEN, 0.3),
        v_proj: rng.values(NUM_KV_HEADS * HEAD_DIM * HIDDEN, 0.3),
        o_proj: rng.values(HIDDEN * NUM_HEADS * HEAD_DIM, 0.3),
        q_norm: rng.values(HEAD_DIM, 0.2),
        k_norm: rng.values(HEAD_DIM, 0.2),
        indexer_qk_proj: rng.values((INDEXER_HEADS + 1) * INDEXER_DIM * HIDDEN, 0.3),
        indexer_q_norm: rng.values(INDEXER_DIM, 0.2),
        indexer_k_norm: rng.values(INDEXER_DIM, 0.2),
    }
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

fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32) -> Vec<f32> {
    let mut variance = 0.0_f32;
    for value in input {
        variance += value * value;
    }
    variance /= input.len() as f32;
    let inverse = (1.0_f64 / ((variance + epsilon) as f64).sqrt()) as f32;
    let mut output = Vec::with_capacity(input.len());
    for (index, value) in input.iter().enumerate() {
        output.push(round_bf16((value * inverse) * (1.0 + weight[index])));
    }
    output
}

fn ref_sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        let z = ((-value) as f64).exp() as f32;
        1.0 / (1.0 + z)
    } else {
        let z = (value as f64).exp() as f32;
        z / (1.0 + z)
    }
}

fn ref_silu(value: f32) -> f32 {
    value * ref_sigmoid(value)
}

fn rms_norm_groups(input: &[f32], weight: &[f32], epsilon: f32, groups: usize) -> Vec<f32> {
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

fn fixture_mixed(
    hidden: &[f32],
    hc_norm: &[f32],
    down_weight: &[f32],
    up_weight: &[f32],
) -> Vec<f32> {
    let tokens = hidden.len() / 128;
    let mut mixed = Vec::with_capacity(tokens * 32);
    for token in 0..tokens {
        let normed = rms_norm_groups(&hidden[token * 128..(token + 1) * 128], hc_norm, 1e-6, 4);
        let down = linear(down_weight, 8, 128, &normed);
        let mut down_activated = Vec::with_capacity(8);
        for value in down {
            down_activated.push(round_bf16(ref_silu(round_bf16(value / 4.0))));
        }
        let up = linear(up_weight, 128, 8, &down_activated);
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

fn rope(vector: &mut [f32], position: usize) {
    let half = ROTARY_DIM / 2;
    let mut cosines = [0.0_f32; ROTARY_DIM];
    let mut sines = [0.0_f32; ROTARY_DIM];
    for index in 0..half {
        let exponent = (index * 2) as f64 / ROTARY_DIM as f64;
        let inverse = (1.0 / (10_000_000.0_f64).powf(exponent)) as f32;
        let frequency = (position as f64 * inverse as f64) as f32;
        let cosine = round_bf16((frequency as f64).cos() as f32);
        let sine = round_bf16((frequency as f64).sin() as f32);
        cosines[index] = cosine;
        cosines[index + half] = cosine;
        sines[index] = sine;
        sines[index + half] = sine;
    }
    for index in 0..half {
        let first = vector[index];
        let second = vector[index + half];
        vector[index] =
            round_bf16(round_bf16(first * cosines[index]) + round_bf16(-second * sines[index]));
        vector[index + half] = round_bf16(
            round_bf16(second * cosines[index + half]) + round_bf16(first * sines[index + half]),
        );
    }
}

struct OracleState {
    keys: Vec<f32>,
    values: Vec<f32>,
    compressed: Vec<f32>,
    tail: Vec<f32>,
    cursor: usize,
    last_scores: Vec<f32>,
    last_groups: Vec<usize>,
    last_positions: Vec<usize>,
    last_logits: Vec<f32>,
}

impl OracleState {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            compressed: Vec::new(),
            tail: Vec::new(),
            cursor: 0,
            last_scores: Vec::new(),
            last_groups: Vec::new(),
            last_positions: Vec::new(),
            last_logits: Vec::new(),
        }
    }

    fn process(&mut self, weights: &RefWeights, row: &[f32]) -> Vec<f32> {
        let position = self.cursor;
        let q_proj = linear(&weights.q_proj, NUM_HEADS * HEAD_DIM * 2, HIDDEN, row);
        let k_proj = linear(&weights.k_proj, NUM_KV_HEADS * HEAD_DIM, HIDDEN, row);
        let v_proj = linear(&weights.v_proj, NUM_KV_HEADS * HEAD_DIM, HIDDEN, row);
        let indexer_proj = linear(
            &weights.indexer_qk_proj,
            (INDEXER_HEADS + 1) * INDEXER_DIM,
            HIDDEN,
            row,
        );
        let mut queries = Vec::with_capacity(NUM_HEADS * HEAD_DIM);
        let mut gates = Vec::with_capacity(NUM_HEADS * HEAD_DIM);
        for head in 0..NUM_HEADS {
            let start = head * HEAD_DIM * 2;
            let mut query = rms_norm(&q_proj[start..start + HEAD_DIM], &weights.q_norm, 1e-6);
            rope(&mut query, position);
            queries.extend_from_slice(&query);
            gates.extend_from_slice(&q_proj[start + HEAD_DIM..start + HEAD_DIM * 2]);
        }
        for kv_head in 0..NUM_KV_HEADS {
            let start = kv_head * HEAD_DIM;
            let mut key = rms_norm(&k_proj[start..start + HEAD_DIM], &weights.k_norm, 1e-6);
            rope(&mut key, position);
            self.keys.extend_from_slice(&key);
            self.values
                .extend_from_slice(&v_proj[start..start + HEAD_DIM]);
        }
        let qk_end = INDEXER_HEADS * INDEXER_DIM;
        let mut indexer_queries = Vec::with_capacity(INDEXER_HEADS * INDEXER_DIM);
        for head in 0..INDEXER_HEADS {
            let start = head * INDEXER_DIM;
            let mut query = rms_norm(
                &indexer_proj[start..start + INDEXER_DIM],
                &weights.indexer_q_norm,
                1e-6,
            );
            rope(&mut query, position);
            indexer_queries.extend_from_slice(&query);
        }
        self.tail
            .extend_from_slice(&indexer_proj[qk_end..qk_end + INDEXER_DIM]);
        if self.tail.len() == COMPRESS_RATIO * INDEXER_DIM {
            let mut mean = Vec::with_capacity(INDEXER_DIM);
            for index in 0..INDEXER_DIM {
                let mut sum = 0.0_f64;
                for token in 0..COMPRESS_RATIO {
                    sum += self.tail[token * INDEXER_DIM + index] as f64;
                }
                mean.push(round_bf16((sum / COMPRESS_RATIO as f64) as f32));
            }
            let mut group_key = rms_norm(&mean, &weights.indexer_k_norm, 1e-6);
            rope(&mut group_key, position + 1 - COMPRESS_RATIO);
            self.compressed.extend_from_slice(&group_key);
            self.tail.clear();
        }
        let visible = position + 1;
        let complete_groups = visible / COMPRESS_RATIO;
        let indexer_scale = (1.0_f64 / (INDEXER_DIM as f64).sqrt()) as f32;
        self.last_scores.clear();
        for group in 0..complete_groups {
            let mut score = 0.0_f64;
            for head in 0..INDEXER_HEADS {
                let mut dot = 0.0_f32;
                for index in 0..INDEXER_DIM {
                    dot += indexer_queries[head * INDEXER_DIM + index]
                        * self.compressed[group * INDEXER_DIM + index];
                }
                if dot > 0.0 {
                    score += dot as f64;
                }
            }
            self.last_scores.push((score * indexer_scale as f64) as f32);
        }
        let mut order: Vec<usize> = (0..complete_groups).collect();
        order.sort_by(|left, right| {
            self.last_scores[*right]
                .total_cmp(&self.last_scores[*left])
                .then_with(|| left.cmp(right))
        });
        let group_budget = INDEXER_BUDGET / COMPRESS_RATIO;
        order.truncate(group_budget.min(order.len()));
        self.last_groups = order;
        self.last_positions.clear();
        for group in &self.last_groups {
            for offset in 0..COMPRESS_RATIO {
                self.last_positions.push(group * COMPRESS_RATIO + offset);
            }
        }
        let tail_start = complete_groups * COMPRESS_RATIO;
        for offset in 0..COMPRESS_RATIO - 1 {
            if tail_start + offset < visible {
                self.last_positions.push(tail_start + offset);
            }
        }
        self.last_positions.sort_unstable();
        self.last_positions.dedup();
        let query_scale = (1.0_f64 / (HEAD_DIM as f64).sqrt()) as f32;
        let mut token_output = Vec::with_capacity(NUM_HEADS * HEAD_DIM);
        self.last_logits.clear();
        for head in 0..NUM_HEADS {
            let kv_head = head / (NUM_HEADS / NUM_KV_HEADS);
            let mut logits = Vec::with_capacity(self.last_positions.len());
            for selected in &self.last_positions {
                let mut sum = 0.0_f64;
                for index in 0..HEAD_DIM {
                    let key = self.keys[(*selected * NUM_KV_HEADS + kv_head) * HEAD_DIM + index];
                    sum += (queries[head * HEAD_DIM + index] * key) as f64;
                }
                let logit = round_bf16(round_bf16(sum as f32) * query_scale);
                logits.push(logit);
            }
            self.last_logits.extend_from_slice(&logits);
            let mut maximum = f32::NEG_INFINITY;
            for logit in &logits {
                if *logit > maximum {
                    maximum = *logit;
                }
            }
            let mut total = 0.0_f32;
            let mut probabilities = Vec::with_capacity(logits.len());
            for logit in &logits {
                let exponential = ((*logit - maximum) as f64).exp() as f32;
                probabilities.push(exponential);
                total += exponential;
            }
            for probability in &mut probabilities {
                *probability = round_bf16(*probability / total);
            }
            for index in 0..HEAD_DIM {
                let mut output = 0.0_f32;
                for (probability, selected) in probabilities.iter().zip(self.last_positions.iter())
                {
                    let value =
                        self.values[(*selected * NUM_KV_HEADS + kv_head) * HEAD_DIM + index];
                    output += *probability * value;
                }
                token_output.push(round_bf16(output));
            }
        }
        let mut gated = Vec::with_capacity(NUM_HEADS * HEAD_DIM);
        for index in 0..NUM_HEADS * HEAD_DIM {
            let sigmoid = {
                let value = gates[index];
                if value >= 0.0 {
                    let z = ((-value) as f64).exp() as f32;
                    1.0 / (1.0 + z)
                } else {
                    let z = (value as f64).exp() as f32;
                    z / (1.0 + z)
                }
            };
            gated.push(round_bf16(token_output[index] * round_bf16(sigmoid)));
        }
        let output = linear(&weights.o_proj, HIDDEN, NUM_HEADS * HEAD_DIM, &gated);
        self.cursor += 1;
        output
    }
}

#[test]
fn qsa_matches_independent_oracle_and_traces_across_boundaries() {
    let input = make_input(13, 83);
    let oracle_weights = ref_weights(89);
    let mut oracle = OracleState::new();
    let mut state = make_state(89);
    let mut whole_outputs = Vec::new();
    for token in 0..13 {
        let mut values = Vec::with_capacity(HIDDEN);
        values.extend_from_slice(&input.values()[token * HIDDEN..(token + 1) * HIDDEN]);
        let row = Activations::new(1, HIDDEN, values).expect("row");
        let actual = qsa(&mut state, &row).expect("actual row");
        let expected = oracle.process(&oracle_weights, &row.values()[..HIDDEN]);
        assert_eq!(actual.values().len(), HIDDEN);
        for (index, (actual, expected)) in actual.values().iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                f32_to_bf16(*actual),
                f32_to_bf16(*expected),
                "token {token} output {index}"
            );
        }
        assert_eq!(state.last_scores().len(), oracle.last_scores.len());
        for (index, (actual, expected)) in state
            .last_scores()
            .iter()
            .zip(oracle.last_scores.iter())
            .enumerate()
        {
            assert!(
                (*actual - *expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                "token {token} score {index}: {actual} vs {expected}"
            );
        }
        assert_eq!(state.last_selected_groups(), oracle.last_groups.as_slice());
        assert_eq!(state.last_positions(), oracle.last_positions.as_slice());
        assert_eq!(state.last_logits().len(), oracle.last_logits.len());
        for (index, (actual, expected)) in state
            .last_logits()
            .iter()
            .zip(oracle.last_logits.iter())
            .enumerate()
        {
            assert_eq!(
                f32_to_bf16(*actual),
                f32_to_bf16(*expected),
                "token {token} logit {index}"
            );
        }
        whole_outputs.extend_from_slice(actual.values());
    }
    let (chunk_outputs, chunk_state) = chunked(&input, &[3, 1, 9], 89);
    assert_eq!(chunk_outputs, whole_outputs);
    assert_eq!(
        chunk_state.last_positions(),
        oracle.last_positions.as_slice()
    );
    assert_eq!(chunk_state.last_logits().len(), oracle.last_logits.len());
    for (index, (actual, expected)) in chunk_state
        .last_logits()
        .iter()
        .zip(oracle.last_logits.iter())
        .enumerate()
    {
        assert_eq!(
            f32_to_bf16(*actual),
            f32_to_bf16(*expected),
            "chunked logit {index}"
        );
    }
}

#[test]
fn fixture_layer3_qsa_trace_matches_frozen_oracle() {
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
        "model.layers.3.attn_hyper_connection.hc_norm.weight",
        "model.layers.3.attn_hyper_connection.input_mix_weight_down.weight",
        "model.layers.3.attn_hyper_connection.input_mix_weight_up.weight",
        "model.layers.3.self_attn.q_proj.weight",
        "model.layers.3.self_attn.k_proj.weight",
        "model.layers.3.self_attn.v_proj.weight",
        "model.layers.3.self_attn.o_proj.weight",
        "model.layers.3.self_attn.q_norm.weight",
        "model.layers.3.self_attn.k_norm.weight",
        "model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "model.layers.3.self_attn.indexer.q_layernorm.weight",
        "model.layers.3.self_attn.indexer.k_layernorm.weight",
    ];
    let mut generated = support::generate_weights(&manifest, &wanted, seed, scale);
    let hc_norm = support::take_weight(
        &mut generated,
        "model.layers.3.attn_hyper_connection.hc_norm.weight",
    );
    let down_weight = support::take_weight(
        &mut generated,
        "model.layers.3.attn_hyper_connection.input_mix_weight_down.weight",
    );
    let up_weight = support::take_weight(
        &mut generated,
        "model.layers.3.attn_hyper_connection.input_mix_weight_up.weight",
    );
    let q_proj = support::take_weight(&mut generated, "model.layers.3.self_attn.q_proj.weight");
    let k_proj = support::take_weight(&mut generated, "model.layers.3.self_attn.k_proj.weight");
    let v_proj = support::take_weight(&mut generated, "model.layers.3.self_attn.v_proj.weight");
    let o_proj = support::take_weight(&mut generated, "model.layers.3.self_attn.o_proj.weight");
    let q_norm = support::take_weight(&mut generated, "model.layers.3.self_attn.q_norm.weight");
    let k_norm = support::take_weight(&mut generated, "model.layers.3.self_attn.k_norm.weight");
    let indexer_qk_proj = support::take_weight(
        &mut generated,
        "model.layers.3.self_attn.indexer.index_qk_proj.weight",
    );
    let indexer_q_norm = support::take_weight(
        &mut generated,
        "model.layers.3.self_attn.indexer.q_layernorm.weight",
    );
    let indexer_k_norm = support::take_weight(
        &mut generated,
        "model.layers.3.self_attn.indexer.k_layernorm.weight",
    );
    let ids: Vec<u32> = manifest
        .get("trace")
        .get("ids")
        .array()
        .iter()
        .map(|value| value.unsigned() as u32)
        .collect();
    let layer_hidden = manifest.get("trace").get("layer_hidden").array()[2].array();
    assert_eq!(layer_hidden.len(), ids.len());
    let mut hidden_values = Vec::with_capacity(ids.len() * 128);
    for token in layer_hidden {
        for value in token.array() {
            hidden_values.push(value.number() as f32);
        }
    }
    let mixed_values = fixture_mixed(&hidden_values, &hc_norm, &down_weight, &up_weight);
    let shape = QsaShape {
        hidden: 32,
        num_heads: 4,
        num_kv_heads: 1,
        head_dim: 8,
        rotary_dim: 4,
        rope_theta: 10_000_000.0,
        indexer_heads: 2,
        indexer_dim: 8,
        indexer_budget: 8,
        compress_ratio: 4,
        max_positions: 32,
    };
    let weights = QsaWeights::new(
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        indexer_qk_proj,
        indexer_q_norm,
        indexer_k_norm,
    );
    let mut state = QsaState::new(weights, shape, 1e-6).expect("fixture qsa");
    let positions = manifest.get("trace").get("attention_groups").array()[0]
        .get("positions")
        .array();
    for (token, expected_position) in positions.iter().enumerate() {
        let mut values = Vec::with_capacity(32);
        values.extend_from_slice(&mixed_values[token * 32..(token + 1) * 32]);
        let row = Activations::new(1, 32, values).expect("fixture row");
        let _ = qsa(&mut state, &row).expect("fixture qsa token");
        let expected_scores = expected_position.get("group_scores").array();
        assert_eq!(state.last_scores().len(), expected_scores.len());
        for (actual, expected) in state.last_scores().iter().zip(expected_scores.iter()) {
            let expected = expected.number() as f32;
            assert!(
                (*actual - expected).abs() <= 5e-5 * (1.0 + expected.abs()),
                "fixture score token {token}: {actual} vs {expected}"
            );
        }
        let expected_groups: Vec<usize> = expected_position
            .get("selected_groups")
            .array()
            .iter()
            .map(|value| value.unsigned() as usize)
            .collect();
        assert_eq!(state.last_selected_groups(), expected_groups.as_slice());
        let expected_positions: Vec<usize> = expected_position
            .get("selected_positions")
            .array()
            .iter()
            .map(|value| value.unsigned() as usize)
            .collect();
        assert_eq!(state.last_positions(), expected_positions.as_slice());
    }
}

fn make_paged_state(seed: u64, encoding: KvEncoding) -> QsaState {
    QsaState::new_paged(weights(seed), shape(), 1e-6, encoding).expect("paged QSA state")
}

fn chunked_paged(
    input: &Activations,
    partitions: &[usize],
    seed: u64,
    encoding: KvEncoding,
) -> (Vec<f32>, QsaState) {
    let mut state = make_paged_state(seed, encoding);
    let mut outputs = Vec::new();
    let mut start = 0_usize;
    for count in partitions {
        let mut values = Vec::with_capacity(count * HIDDEN);
        values.extend_from_slice(&input.values()[start * HIDDEN..(start + count) * HIDDEN]);
        let chunk = Activations::new(*count, HIDDEN, values).expect("chunk");
        let out = qsa(&mut state, &chunk).expect("paged chunk QSA");
        outputs.extend_from_slice(out.values());
        start += count;
    }
    (outputs, state)
}

fn paged_reads(state: &QsaState, positions: usize) -> Vec<f32> {
    let mut reads = Vec::new();
    for position in 0..positions {
        for kv_head in 0..NUM_KV_HEADS {
            for dim in 0..HEAD_DIM {
                reads.push(state.paged_key(position, kv_head, dim).expect("key"));
                reads.push(state.paged_value(position, kv_head, dim).expect("value"));
            }
        }
    }
    reads
}

#[test]
fn paged_bf16_matches_contiguous_outputs_and_direct_reads_across_pages() {
    let input = make_input(37, 131);
    let (contiguous_values, contiguous) = {
        let mut state = make_state(73);
        let out = qsa(&mut state, &input).expect("contiguous QSA");
        (out.values().to_vec(), state)
    };
    let (paged_values, mut paged) = chunked_paged(&input, &[7, 10, 20], 73, KvEncoding::Bf16);
    assert_eq!(paged_values, contiguous_values);
    assert_eq!(paged.cursor(), 37);
    assert_eq!(paged.compressed_keys(), contiguous.compressed_keys());
    assert_eq!(paged.index_tail(), contiguous.index_tail());
    assert_eq!(paged.last_positions(), contiguous.last_positions());
    assert_eq!(paged.last_scores(), contiguous.last_scores());
    assert!(paged.is_paged());
    assert!(paged.keys().is_empty());
    for position in 0..37 {
        for kv_head in 0..NUM_KV_HEADS {
            for dim in 0..HEAD_DIM {
                let index = (position * NUM_KV_HEADS + kv_head) * HEAD_DIM + dim;
                let expected_key = bf16_to_f32(contiguous.keys()[index]);
                let expected_value = bf16_to_f32(contiguous.values()[index]);
                assert_eq!(
                    paged.paged_key(position, kv_head, dim).expect("paged key"),
                    expected_key
                );
                assert_eq!(
                    paged
                        .paged_value(position, kv_head, dim)
                        .expect("paged value"),
                    expected_value
                );
            }
        }
    }
    assert!(paged.paged_key(37, 0, 0).is_err());
    assert_eq!(paged.paged_pool_metadata_bytes(), Some(20_509));
    assert_eq!(
        paged.paged_page_table_bytes(),
        Some(4 * core::mem::size_of::<Option<PageId>>())
    );
    assert_eq!(paged.paged_staging_bytes(), Some(16 + 8 * 4));
    assert_eq!(paged.paged_page_data_bytes(), Some(4 * 256));
    assert_eq!(paged.index_state_bytes(), 192);

    let snapshot = paged.state_bytes();
    let mut restored = make_paged_state(73, KvEncoding::Bf16);
    restored.restore_state(&snapshot).expect("restore paged");
    assert_eq!(restored.state_bytes(), snapshot);
    assert_eq!(restored.cursor(), 37);
    let suffix = make_input(3, 149);
    let a = qsa(&mut paged, &suffix).expect("paged suffix");
    let b = qsa(&mut restored, &suffix).expect("restored suffix");
    assert_eq!(a.values(), b.values());
    assert_eq!(paged.state_bytes(), restored.state_bytes());

    let mut bad = restored.state_bytes();
    bad[0] ^= 0xff;
    assert!(restored.restore_state(&bad).is_err());
    let mut short = snapshot;
    short.pop();
    assert!(restored.restore_state(&short).is_err());

    paged.reset();
    assert_eq!(paged.cursor(), 0);
    let fresh = make_paged_state(73, KvEncoding::Bf16);
    assert_eq!(paged.state_bytes(), fresh.state_bytes());
    let first_chunk = qsa(&mut paged, &make_input(1, 149)).expect("after reset");
    let mut fresh = fresh;
    let fresh_chunk = qsa(&mut fresh, &make_input(1, 149)).expect("fresh after reset");
    assert_eq!(first_chunk.values(), fresh_chunk.values());
}

#[test]
fn paged_restore_copies_partial_tail_on_divergence() {
    let full = make_input(28, 211);
    let first =
        Activations::new(18, HIDDEN, full.values()[..18 * HIDDEN].to_vec()).expect("prefix");
    let suffix_a = Activations::new(5, HIDDEN, full.values()[18 * HIDDEN..23 * HIDDEN].to_vec())
        .expect("suffix a");
    let suffix_b = Activations::new(5, HIDDEN, full.values()[23 * HIDDEN..28 * HIDDEN].to_vec())
        .expect("suffix b");
    let mut base = make_paged_state(41, KvEncoding::Bf16);
    let prefix_out = qsa(&mut base, &first).expect("prefix");
    assert_eq!(base.cursor(), 18);
    let snapshot = base.state_bytes();
    let mut branch = make_paged_state(41, KvEncoding::Bf16);
    branch.restore_state(&snapshot).expect("restore snapshot");
    assert_eq!(branch.state_bytes(), snapshot);
    assert_eq!(branch.cursor(), 18);
    let prefix_reads = paged_reads(&base, 18);
    assert_eq!(paged_reads(&branch, 18), prefix_reads);

    // The snapshot has a partial second page (2 positions); restoring copies it
    // into fresh private pages. Diverging suffixes write independently.
    let base_out = qsa(&mut base, &suffix_a).expect("base suffix");
    assert_eq!(base.cursor(), 23);
    assert_eq!(paged_reads(&base, 18), prefix_reads);
    let branch_out = qsa(&mut branch, &suffix_b).expect("branch suffix");
    assert_eq!(branch.cursor(), 23);
    assert_eq!(paged_reads(&branch, 18), prefix_reads);
    assert_ne!(base_out.values(), branch_out.values());

    let mut replay_a = make_paged_state(41, KvEncoding::Bf16);
    let replay_prefix = qsa(&mut replay_a, &first).expect("replay prefix");
    assert_eq!(replay_prefix.values(), prefix_out.values());
    let replay_a_out = qsa(&mut replay_a, &suffix_a).expect("replay suffix a");
    assert_eq!(replay_a_out.values(), base_out.values());
    assert_eq!(paged_reads(&replay_a, 23), paged_reads(&base, 23));

    let mut replay_b = make_paged_state(41, KvEncoding::Bf16);
    qsa(&mut replay_b, &first).expect("replay b prefix");
    let replay_b_out = qsa(&mut replay_b, &suffix_b).expect("replay suffix b");
    assert_eq!(replay_b_out.values(), branch_out.values());
    assert_eq!(paged_reads(&replay_b, 23), paged_reads(&branch, 23));
}

#[test]
fn paged_q8_is_explicit_opt_in_and_round_trips() {
    let input = make_input(21, 307);
    let (bf16_values, bf16_state) = chunked_paged(&input, &[21], 53, KvEncoding::Bf16);
    let (q8_values, q8_state) = chunked_paged(&input, &[21], 53, KvEncoding::Q8);
    assert!(matches!(q8_state.paged_encoding(), Some(KvEncoding::Q8)));
    assert!(matches!(
        bf16_state.paged_encoding(),
        Some(KvEncoding::Bf16)
    ));
    assert!(q8_values.iter().all(|value| value.is_finite()));
    assert_ne!(q8_values, bf16_values);
    let mut max_difference = 0.0_f32;
    for position in 0..21 {
        for kv_head in 0..NUM_KV_HEADS {
            for dim in 0..HEAD_DIM {
                let bf16_key = bf16_state
                    .paged_key(position, kv_head, dim)
                    .expect("bf16 key");
                let bf16_value = bf16_state
                    .paged_value(position, kv_head, dim)
                    .expect("bf16 value");
                let q8_key = q8_state.paged_key(position, kv_head, dim).expect("q8 key");
                let q8_value = q8_state
                    .paged_value(position, kv_head, dim)
                    .expect("q8 value");
                max_difference = max_difference
                    .max((q8_key - bf16_key).abs())
                    .max((q8_value - bf16_value).abs());
            }
        }
    }
    assert!(max_difference < 0.05, "max difference {max_difference}");

    let snapshot = q8_state.state_bytes();
    let mut restored = make_paged_state(53, KvEncoding::Q8);
    restored.restore_state(&snapshot).expect("restore q8");
    assert_eq!(restored.state_bytes(), snapshot);
    let suffix = make_input(2, 311);
    let mut original = q8_state;
    let a = qsa(&mut original, &suffix).expect("q8 suffix");
    let b = qsa(&mut restored, &suffix).expect("q8 restored suffix");
    assert_eq!(a.values(), b.values());
}

#[test]
fn paged_q8_zero_groups_use_zero_scale_and_zero_codes() {
    let zero = || {
        QsaWeights::new(
            vec![0.0; NUM_HEADS * HEAD_DIM * 2 * HIDDEN],
            vec![0.0; NUM_KV_HEADS * HEAD_DIM * HIDDEN],
            vec![0.0; NUM_KV_HEADS * HEAD_DIM * HIDDEN],
            vec![0.0; HIDDEN * NUM_HEADS * HEAD_DIM],
            vec![0.0; HEAD_DIM],
            vec![0.0; HEAD_DIM],
            vec![0.0; (INDEXER_HEADS + 1) * INDEXER_DIM * HIDDEN],
            vec![0.0; INDEXER_DIM],
            vec![0.0; INDEXER_DIM],
        )
    };
    let mut state = QsaState::new_paged(zero(), shape(), 1e-6, KvEncoding::Q8).expect("zero state");
    let input = make_input(3, 401);
    let out = qsa(&mut state, &input).expect("zero q8");
    assert!(out.values().iter().all(|value| *value == 0.0));
    for position in 0..3 {
        for dim in 0..HEAD_DIM {
            assert_eq!(state.paged_key(position, 0, dim).expect("zero key"), 0.0);
            assert_eq!(
                state.paged_value(position, 0, dim).expect("zero value"),
                0.0
            );
        }
    }
    let snapshot = state.state_bytes();
    let mut restored =
        QsaState::new_paged(zero(), shape(), 1e-6, KvEncoding::Q8).expect("restore state");
    restored.restore_state(&snapshot).expect("restore zero q8");
    assert_eq!(restored.state_bytes(), snapshot);
}
