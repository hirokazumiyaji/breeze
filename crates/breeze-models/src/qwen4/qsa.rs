//! Causal indexed QSA attention with retained BF16 KV state.

use alloc::vec;
use alloc::vec::Vec;

use breeze_core::quant::{bf16_to_f32, f32_to_bf16};

use super::gdn::Activations;
use super::math::{
    bf16_round, cos_f32, exp_f32, linear_bf16, pow_f64, sigmoid_f32, sin_f32, sqrt_f64,
};

const PRODUCTION_INDEXER_BUDGET: usize = 2048;
const PRODUCTION_COMPRESS_RATIO: usize = 4;

/// QSA failures.
#[derive(Debug, PartialEq, Eq)]
pub enum QsaError {
    InvalidDimensions,
    InvalidWeights,
    InvalidActivations,
    InvalidCursor,
    NonFinite,
}

impl core::fmt::Display for QsaError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDimensions => formatter.write_str("QSA dimensions are invalid"),
            Self::InvalidWeights => formatter.write_str("QSA weights are invalid"),
            Self::InvalidActivations => formatter.write_str("QSA activations are invalid"),
            Self::InvalidCursor => formatter.write_str("QSA cursor is invalid"),
            Self::NonFinite => formatter.write_str("QSA values must be finite"),
        }
    }
}

impl core::error::Error for QsaError {}

/// QSA shape and rotary parameters for one indexed-attention layer.
#[derive(Debug)]
pub struct QsaShape {
    pub hidden: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_budget: usize,
    pub compress_ratio: usize,
    pub max_positions: usize,
}

/// Projection, normalization and indexer weights for one QSA layer.
pub struct QsaWeights {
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

impl QsaWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q_proj: Vec<f32>,
        k_proj: Vec<f32>,
        v_proj: Vec<f32>,
        o_proj: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        indexer_qk_proj: Vec<f32>,
        indexer_q_norm: Vec<f32>,
        indexer_k_norm: Vec<f32>,
    ) -> Self {
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer_qk_proj,
            indexer_q_norm,
            indexer_k_norm,
        }
    }
}

/// Retained KV and indexer state for one QSA layer.
pub struct QsaState {
    weights: QsaWeights,
    shape: QsaShape,
    epsilon: f32,
    cursor: usize,
    query_scale: f32,
    indexer_scale: f32,
    inv_freq: Vec<f32>,
    keys: Vec<u16>,
    values: Vec<u16>,
    compressed_keys: Vec<u16>,
    index_tail: Vec<u16>,
    tail_count: usize,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    indexer_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    indexer_q_norm: Vec<f32>,
    indexer_k_norm: Vec<f32>,
    query_heads: Vec<f32>,
    gate_values: Vec<f32>,
    indexer_queries: Vec<f32>,
    cosines: Vec<f32>,
    sines: Vec<f32>,
    group_key: Vec<f32>,
    scores: Vec<f32>,
    order: Vec<(f32, usize)>,
    selected_groups: Vec<usize>,
    positions: Vec<usize>,
    logits: Vec<f32>,
    probabilities: Vec<f32>,
    trace_logits: Vec<f32>,
    saved_tail: Vec<u16>,
    head_output: Vec<f32>,
    token_output: Vec<f32>,
    gated: Vec<f32>,
    projected_row: Vec<f32>,
}

fn reserved_vec<T>(capacity: usize) -> Result<Vec<T>, QsaError> {
    let mut values = Vec::new();
    values
        .try_reserve(capacity)
        .map_err(|_| QsaError::InvalidDimensions)?;
    Ok(values)
}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn rms_norm_one_plus(input: &[f32], weight: &[f32], epsilon: f32, output: &mut [f32]) {
    let mut variance = 0.0_f32;
    for value in input {
        variance += value * value;
    }
    variance /= input.len() as f32;
    let inverse = (1.0_f64 / sqrt_f64((variance + epsilon) as f64)) as f32;
    for (index, (value, out)) in input.iter().zip(output.iter_mut()).enumerate() {
        *out = bf16_round((value * inverse) * (1.0 + weight[index]));
    }
}

fn apply_rope(vector: &mut [f32], rotary_dim: usize, cosines: &[f32], sines: &[f32]) {
    let half = rotary_dim / 2;
    for index in 0..half {
        let first = vector[index];
        let second = vector[index + half];
        let cosine = cosines[index];
        let sine = sines[index];
        let new_first = bf16_round(bf16_round(first * cosine) + bf16_round(-second * sine));
        let new_second = bf16_round(bf16_round(second * cosine) + bf16_round(first * sine));
        vector[index] = new_first;
        vector[index + half] = new_second;
    }
}

fn fill_rope(
    inv_freq: &[f32],
    rotary_dim: usize,
    position: usize,
    cosines: &mut [f32],
    sines: &mut [f32],
) {
    let half = rotary_dim / 2;
    for index in 0..half {
        let frequency = (position as f64 * inv_freq[index] as f64) as f32;
        let cosine = bf16_round(cos_f32(frequency));
        let sine = bf16_round(sin_f32(frequency));
        cosines[index] = cosine;
        cosines[index + half] = cosine;
        sines[index] = sine;
        sines[index + half] = sine;
    }
}

/// Rank complete indexer groups by descending score with stable lower-index
/// tie breaking.
fn select_groups_into(
    scores: &[f32],
    group_budget: usize,
    order: &mut Vec<(f32, usize)>,
    selected: &mut Vec<usize>,
) {
    order.clear();
    for (group, score) in scores.iter().enumerate() {
        order.push((*score, group));
    }
    order.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.1.cmp(&right.1))
    });
    order.truncate(group_budget.min(order.len()));
    selected.clear();
    for (_, group) in order.iter() {
        selected.push(*group);
    }
}

/// Rank complete indexer groups by descending score with stable lower-index
/// tie breaking.
pub fn select_groups(scores: &[f32], group_budget: usize) -> Vec<usize> {
    let mut order = Vec::new();
    let mut selected = Vec::new();
    select_groups_into(scores, group_budget, &mut order, &mut selected);
    selected
}

fn fill_positions(
    selected_groups: &[usize],
    complete_groups: usize,
    compress_ratio: usize,
    visible: usize,
    positions: &mut Vec<usize>,
) {
    positions.clear();
    for group in selected_groups {
        let start = group * compress_ratio;
        for offset in 0..compress_ratio {
            positions.push(start + offset);
        }
    }
    let group_start = complete_groups.saturating_mul(compress_ratio);
    let tail_len = visible
        .saturating_sub(group_start)
        .min(compress_ratio.saturating_sub(1));
    for offset in 0..tail_len {
        positions.push(group_start + offset);
    }
    positions.sort_unstable();
    positions.dedup();
}

/// Expand selected complete groups and the incomplete causal tail into sorted
/// unique token positions.
pub fn selected_positions(
    selected_groups: &[usize],
    complete_groups: usize,
    compress_ratio: usize,
    visible: usize,
) -> Vec<usize> {
    let mut positions = Vec::new();
    fill_positions(
        selected_groups,
        complete_groups,
        compress_ratio,
        visible,
        &mut positions,
    );
    positions
}

/// Positions selected for a production token count when all complete-group
/// scores tie (the 512-group budget and ratio-4 compression are pinned).
pub fn visible_positions(visible: usize) -> Result<Vec<usize>, QsaError> {
    let complete_groups = visible / PRODUCTION_COMPRESS_RATIO;
    let group_budget = PRODUCTION_INDEXER_BUDGET / PRODUCTION_COMPRESS_RATIO;
    let selected_count = group_budget.min(complete_groups);
    let mut groups = Vec::with_capacity(selected_count);
    for group in 0..selected_count {
        groups.push(group);
    }
    Ok(selected_positions(
        &groups,
        complete_groups,
        PRODUCTION_COMPRESS_RATIO,
        visible,
    ))
}

impl QsaState {
    pub fn new(weights: QsaWeights, shape: QsaShape, epsilon: f32) -> Result<Self, QsaError> {
        if shape.hidden == 0
            || shape.num_heads == 0
            || shape.num_kv_heads == 0
            || shape.head_dim == 0
            || shape.rotary_dim == 0
            || shape.rotary_dim % 2 != 0
            || shape.rotary_dim > shape.head_dim
            || shape.rotary_dim > shape.indexer_dim
            || shape.indexer_heads == 0
            || shape.indexer_dim == 0
            || shape.indexer_budget < shape.compress_ratio
            || shape.max_positions == 0
            || shape.compress_ratio == 0
            || shape.indexer_budget % shape.compress_ratio != 0
            || shape.num_heads % shape.num_kv_heads != 0
            || !shape.rope_theta.is_finite()
            || shape.rope_theta <= 0.0
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(QsaError::InvalidDimensions);
        }
        let q_dim = shape
            .num_heads
            .checked_mul(shape.head_dim)
            .ok_or(QsaError::InvalidDimensions)?;
        let kv_dim = shape
            .num_kv_heads
            .checked_mul(shape.head_dim)
            .ok_or(QsaError::InvalidDimensions)?;
        let indexer_q_dim = shape
            .indexer_heads
            .checked_mul(shape.indexer_dim)
            .ok_or(QsaError::InvalidDimensions)?;
        let indexer_proj_dim = shape
            .indexer_heads
            .checked_add(1)
            .and_then(|value| value.checked_mul(shape.indexer_dim))
            .ok_or(QsaError::InvalidDimensions)?;
        if weights.q_proj.len()
            != q_dim
                .checked_mul(2)
                .and_then(|value| value.checked_mul(shape.hidden))
                .ok_or(QsaError::InvalidWeights)?
            || weights.k_proj.len()
                != kv_dim
                    .checked_mul(shape.hidden)
                    .ok_or(QsaError::InvalidWeights)?
            || weights.v_proj.len()
                != kv_dim
                    .checked_mul(shape.hidden)
                    .ok_or(QsaError::InvalidWeights)?
            || weights.o_proj.len()
                != shape
                    .hidden
                    .checked_mul(q_dim)
                    .ok_or(QsaError::InvalidWeights)?
            || weights.q_norm.len() != shape.head_dim
            || weights.k_norm.len() != shape.head_dim
            || weights.indexer_qk_proj.len()
                != indexer_proj_dim
                    .checked_mul(shape.hidden)
                    .ok_or(QsaError::InvalidWeights)?
            || weights.indexer_q_norm.len() != shape.indexer_dim
            || weights.indexer_k_norm.len() != shape.indexer_dim
            || !finite(&weights.q_proj)
            || !finite(&weights.k_proj)
            || !finite(&weights.v_proj)
            || !finite(&weights.o_proj)
            || !finite(&weights.q_norm)
            || !finite(&weights.k_norm)
            || !finite(&weights.indexer_qk_proj)
            || !finite(&weights.indexer_q_norm)
            || !finite(&weights.indexer_k_norm)
        {
            return Err(QsaError::InvalidWeights);
        }
        let half_rotary = shape.rotary_dim / 2;
        let mut inv_freq = Vec::with_capacity(half_rotary);
        for index in (0..shape.rotary_dim).step_by(2) {
            let exponent = index as f64 / shape.rotary_dim as f64;
            let inverse = (1.0 / pow_f64(shape.rope_theta, exponent)) as f32;
            inv_freq.push(inverse);
        }
        if inv_freq
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(QsaError::InvalidDimensions);
        }
        let query_scale = (1.0_f64 / sqrt_f64(shape.head_dim as f64)) as f32;
        let indexer_scale = (1.0_f64 / sqrt_f64(shape.indexer_dim as f64)) as f32;
        let index_tail_size = shape
            .compress_ratio
            .checked_mul(shape.indexer_dim)
            .ok_or(QsaError::InvalidDimensions)?;
        let hidden = shape.hidden;
        let head_dim = shape.head_dim;
        let indexer_dim = shape.indexer_dim;
        let rotary_dim = shape.rotary_dim;
        let max_positions = shape.max_positions;
        let max_complete_groups = max_positions / shape.compress_ratio;
        let group_budget = shape.indexer_budget / shape.compress_ratio;
        let max_selected_positions = max_positions.min(
            group_budget
                .saturating_mul(shape.compress_ratio)
                .saturating_add(shape.compress_ratio.saturating_sub(1)),
        );
        let key_capacity = max_positions
            .checked_mul(shape.num_kv_heads)
            .and_then(|value| value.checked_mul(shape.head_dim))
            .ok_or(QsaError::InvalidDimensions)?;
        let compressed_capacity = max_complete_groups
            .checked_mul(indexer_dim)
            .ok_or(QsaError::InvalidDimensions)?;
        let mut index_tail = reserved_vec::<u16>(index_tail_size)?;
        index_tail.resize(index_tail_size, 0);
        let mut saved_tail = reserved_vec::<u16>(index_tail_size)?;
        saved_tail.resize(index_tail_size, 0);
        let mut scores = reserved_vec::<f32>(max_complete_groups)?;
        scores.resize(max_complete_groups, 0.0);
        scores.clear();
        let mut order = reserved_vec::<(f32, usize)>(max_complete_groups)?;
        order.clear();
        let selected_groups = reserved_vec::<usize>(group_budget.min(max_complete_groups))?;
        let mut positions = reserved_vec::<usize>(max_selected_positions)?;
        positions.clear();
        let mut logits = reserved_vec::<f32>(max_selected_positions)?;
        logits.clear();
        let mut probabilities = reserved_vec::<f32>(max_selected_positions)?;
        probabilities.clear();
        let trace_capacity = shape
            .num_heads
            .checked_mul(max_selected_positions)
            .ok_or(QsaError::InvalidDimensions)?;
        let mut trace_logits = reserved_vec::<f32>(trace_capacity)?;
        trace_logits.clear();
        Ok(Self {
            weights,
            shape,
            epsilon,
            cursor: 0,
            query_scale,
            indexer_scale,
            inv_freq,
            keys: reserved_vec::<u16>(key_capacity)?,
            values: reserved_vec::<u16>(key_capacity)?,
            compressed_keys: reserved_vec::<u16>(compressed_capacity)?,
            index_tail,
            tail_count: 0,
            q_proj: vec![0.0_f32; q_dim * 2],
            k_proj: vec![0.0_f32; kv_dim],
            v_proj: vec![0.0_f32; kv_dim],
            indexer_proj: vec![0.0_f32; indexer_proj_dim],
            q_norm: vec![0.0_f32; head_dim],
            k_norm: vec![0.0_f32; head_dim],
            indexer_q_norm: vec![0.0_f32; indexer_dim],
            indexer_k_norm: vec![0.0_f32; indexer_dim],
            query_heads: vec![0.0_f32; q_dim],
            gate_values: vec![0.0_f32; q_dim],
            indexer_queries: vec![0.0_f32; indexer_q_dim],
            cosines: vec![0.0_f32; rotary_dim],
            sines: vec![0.0_f32; rotary_dim],
            group_key: vec![0.0_f32; indexer_dim],
            scores,
            order,
            selected_groups,
            positions,
            logits,
            probabilities,
            trace_logits,
            saved_tail,
            head_output: vec![0.0_f32; head_dim],
            token_output: vec![0.0_f32; q_dim],
            gated: vec![0.0_f32; q_dim],
            projected_row: vec![0.0_f32; hidden],
        })
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
        self.keys.clear();
        self.values.clear();
        self.compressed_keys.clear();
        self.index_tail.fill(0);
        self.tail_count = 0;
        self.scores.clear();
        self.order.clear();
        self.selected_groups.clear();
        self.positions.clear();
        self.logits.clear();
        self.probabilities.clear();
        self.trace_logits.clear();
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn keys(&self) -> &[u16] {
        &self.keys
    }

    pub fn values(&self) -> &[u16] {
        &self.values
    }

    pub fn compressed_keys(&self) -> &[u16] {
        &self.compressed_keys
    }

    pub fn index_tail(&self) -> &[u16] {
        &self.index_tail[..self.tail_count * self.shape.indexer_dim]
    }

    pub fn last_scores(&self) -> &[f32] {
        &self.scores
    }

    pub fn last_selected_groups(&self) -> &[usize] {
        &self.selected_groups
    }

    pub fn last_positions(&self) -> &[usize] {
        &self.positions
    }

    pub fn last_logits(&self) -> &[f32] {
        &self.trace_logits
    }

    pub fn state_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(
            16 + (self.keys.len()
                + self.values.len()
                + self.compressed_keys.len()
                + self.index_tail.len())
                * 2,
        );
        bytes.extend_from_slice(&(self.cursor as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.tail_count as u64).to_le_bytes());
        for value in &self.keys {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in &self.values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in &self.compressed_keys {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in self.index_tail() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    pub fn validate_state(&self, bytes: &[u8]) -> Result<usize, QsaError> {
        if bytes.len() < 16 {
            return Err(QsaError::InvalidCursor);
        }
        let mut cursor_bytes = [0_u8; 8];
        cursor_bytes.copy_from_slice(&bytes[..8]);
        let cursor = usize::try_from(u64::from_le_bytes(cursor_bytes))
            .map_err(|_| QsaError::InvalidCursor)?;
        let mut tail_bytes = [0_u8; 8];
        tail_bytes.copy_from_slice(&bytes[8..16]);
        let tail_count =
            usize::try_from(u64::from_le_bytes(tail_bytes)).map_err(|_| QsaError::InvalidCursor)?;
        if cursor > self.shape.max_positions
            || tail_count >= self.shape.compress_ratio
            || tail_count != cursor % self.shape.compress_ratio
        {
            return Err(QsaError::InvalidCursor);
        }
        let key_len = cursor
            .checked_mul(self.shape.num_kv_heads)
            .and_then(|value| value.checked_mul(self.shape.head_dim))
            .ok_or(QsaError::InvalidCursor)?;
        let compressed_len = (cursor / self.shape.compress_ratio)
            .checked_mul(self.shape.indexer_dim)
            .ok_or(QsaError::InvalidCursor)?;
        let tail_len = tail_count
            .checked_mul(self.shape.indexer_dim)
            .ok_or(QsaError::InvalidCursor)?;
        let expected = key_len
            .checked_mul(2)
            .and_then(|value| value.checked_add(compressed_len))
            .and_then(|value| value.checked_add(tail_len))
            .and_then(|value| value.checked_mul(2))
            .and_then(|value| value.checked_add(16))
            .ok_or(QsaError::InvalidCursor)?;
        if bytes.len() != expected {
            return Err(QsaError::InvalidCursor);
        }
        for chunk in bytes[16..].chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            if !bf16_to_f32(bits).is_finite() {
                return Err(QsaError::NonFinite);
            }
        }
        Ok(cursor)
    }

    pub fn restore_state(&mut self, bytes: &[u8]) -> Result<(), QsaError> {
        let cursor = self.validate_state(bytes)?;
        let mut tail_bytes = [0_u8; 8];
        tail_bytes.copy_from_slice(&bytes[8..16]);
        let tail_count =
            usize::try_from(u64::from_le_bytes(tail_bytes)).map_err(|_| QsaError::InvalidCursor)?;
        let key_len = cursor
            .checked_mul(self.shape.num_kv_heads)
            .and_then(|value| value.checked_mul(self.shape.head_dim))
            .ok_or(QsaError::InvalidCursor)?;
        let compressed_len = (cursor / self.shape.compress_ratio)
            .checked_mul(self.shape.indexer_dim)
            .ok_or(QsaError::InvalidCursor)?;
        let tail_len = tail_count
            .checked_mul(self.shape.indexer_dim)
            .ok_or(QsaError::InvalidCursor)?;
        let mut offset = 16;
        let mut next_u16 = || -> u16 {
            let value = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
            offset += 2;
            value
        };
        self.keys.clear();
        for _ in 0..key_len {
            self.keys.push(next_u16());
        }
        self.values.clear();
        for _ in 0..key_len {
            self.values.push(next_u16());
        }
        self.compressed_keys.clear();
        for _ in 0..compressed_len {
            self.compressed_keys.push(next_u16());
        }
        self.index_tail.fill(0);
        for slot in self.index_tail.iter_mut().take(tail_len) {
            *slot = next_u16();
        }
        self.tail_count = tail_count;
        self.cursor = cursor;
        self.scores.clear();
        self.order.clear();
        self.selected_groups.clear();
        self.positions.clear();
        self.logits.clear();
        self.probabilities.clear();
        self.trace_logits.clear();
        Ok(())
    }

    fn token_index(&self, position: usize, kv_head: usize, index: usize) -> usize {
        (position * self.shape.num_kv_heads + kv_head) * self.shape.head_dim + index
    }

    fn process_token(&mut self, row: &[f32]) -> Result<(), QsaError> {
        let snapshot = (
            self.cursor,
            self.keys.len(),
            self.values.len(),
            self.compressed_keys.len(),
            self.tail_count,
        );
        match self.process_token_inner(row) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.cursor = snapshot.0;
                self.keys.truncate(snapshot.1);
                self.values.truncate(snapshot.2);
                self.compressed_keys.truncate(snapshot.3);
                self.tail_count = snapshot.4;
                self.scores.clear();
                self.order.clear();
                self.selected_groups.clear();
                self.positions.clear();
                self.logits.clear();
                self.probabilities.clear();
                self.trace_logits.clear();
                Err(error)
            }
        }
    }

    fn process_token_inner(&mut self, row: &[f32]) -> Result<(), QsaError> {
        let shape = &self.shape;
        let q_dim = shape.num_heads * shape.head_dim;
        let indexer_dim = shape.indexer_dim;
        let position = self.cursor;
        linear_bf16(&self.weights.q_proj, &mut self.q_proj, row);
        linear_bf16(&self.weights.k_proj, &mut self.k_proj, row);
        linear_bf16(&self.weights.v_proj, &mut self.v_proj, row);
        linear_bf16(&self.weights.indexer_qk_proj, &mut self.indexer_proj, row);
        if !finite(&self.q_proj)
            || !finite(&self.k_proj)
            || !finite(&self.v_proj)
            || !finite(&self.indexer_proj)
        {
            return Err(QsaError::NonFinite);
        }
        fill_rope(
            &self.inv_freq,
            shape.rotary_dim,
            position,
            &mut self.cosines,
            &mut self.sines,
        );
        for head in 0..shape.num_heads {
            let start = head * shape.head_dim * 2;
            let gate_start = start + shape.head_dim;
            for index in 0..shape.head_dim {
                self.gate_values[head * shape.head_dim + index] = self.q_proj[gate_start + index];
            }
            let q_start = start;
            rms_norm_one_plus(
                &self.q_proj[q_start..q_start + shape.head_dim],
                &self.weights.q_norm,
                self.epsilon,
                &mut self.q_norm,
            );
            for index in 0..shape.head_dim {
                self.query_heads[head * shape.head_dim + index] = self.q_norm[index];
            }
            apply_rope(
                &mut self.query_heads[head * shape.head_dim..(head + 1) * shape.head_dim],
                shape.rotary_dim,
                &self.cosines,
                &self.sines,
            );
            if !finite(&self.query_heads[head * shape.head_dim..(head + 1) * shape.head_dim]) {
                return Err(QsaError::NonFinite);
            }
        }
        for kv_head in 0..shape.num_kv_heads {
            let start = kv_head * shape.head_dim;
            rms_norm_one_plus(
                &self.k_proj[start..start + shape.head_dim],
                &self.weights.k_norm,
                self.epsilon,
                &mut self.k_norm,
            );
            apply_rope(
                &mut self.k_norm,
                shape.rotary_dim,
                &self.cosines,
                &self.sines,
            );
            if !finite(&self.k_norm) {
                return Err(QsaError::NonFinite);
            }
            for value in &self.k_norm {
                self.keys.push(f32_to_bf16(*value));
            }
            for value in &self.v_proj[start..start + shape.head_dim] {
                self.values.push(f32_to_bf16(*value));
            }
        }
        let indexer_q_end = shape.indexer_heads * indexer_dim;
        for head in 0..shape.indexer_heads {
            let start = head * indexer_dim;
            rms_norm_one_plus(
                &self.indexer_proj[start..start + indexer_dim],
                &self.weights.indexer_q_norm,
                self.epsilon,
                &mut self.indexer_q_norm,
            );
            apply_rope(
                &mut self.indexer_q_norm,
                shape.rotary_dim,
                &self.cosines,
                &self.sines,
            );
            if !finite(&self.indexer_q_norm) {
                return Err(QsaError::NonFinite);
            }
            for index in 0..indexer_dim {
                self.indexer_queries[head * indexer_dim + index] = self.indexer_q_norm[index];
            }
        }
        for index in 0..indexer_dim {
            self.index_tail[self.tail_count * indexer_dim + index] =
                f32_to_bf16(self.indexer_proj[indexer_q_end + index]);
        }
        self.tail_count += 1;
        if self.tail_count == shape.compress_ratio {
            let group_position = position + 1 - shape.compress_ratio;
            for index in 0..indexer_dim {
                let mut sum = 0.0_f64;
                for token in 0..shape.compress_ratio {
                    sum += f64::from(bf16_to_f32(self.index_tail[token * indexer_dim + index]));
                }
                self.group_key[index] = bf16_round((sum / shape.compress_ratio as f64) as f32);
            }
            rms_norm_one_plus(
                &self.group_key,
                &self.weights.indexer_k_norm,
                self.epsilon,
                &mut self.indexer_k_norm,
            );
            fill_rope(
                &self.inv_freq,
                shape.rotary_dim,
                group_position,
                &mut self.cosines,
                &mut self.sines,
            );
            apply_rope(
                &mut self.indexer_k_norm,
                shape.rotary_dim,
                &self.cosines,
                &self.sines,
            );
            if !finite(&self.indexer_k_norm) {
                return Err(QsaError::NonFinite);
            }
            for value in &self.indexer_k_norm {
                self.compressed_keys.push(f32_to_bf16(*value));
            }
            self.tail_count = 0;
        }
        let visible = position + 1;
        let complete_groups = visible / shape.compress_ratio;
        self.scores.clear();
        for group in 0..complete_groups {
            let mut score = 0.0_f64;
            for head in 0..shape.indexer_heads {
                let mut dot = 0.0_f32;
                for index in 0..indexer_dim {
                    let key = bf16_to_f32(self.compressed_keys[group * indexer_dim + index]);
                    dot += self.indexer_queries[head * indexer_dim + index] * key;
                }
                if !dot.is_finite() {
                    return Err(QsaError::NonFinite);
                }
                if dot > 0.0 {
                    score += f64::from(dot);
                }
            }
            if !score.is_finite() {
                return Err(QsaError::NonFinite);
            }
            self.scores
                .push((score * f64::from(self.indexer_scale)) as f32);
        }
        let group_budget = shape.indexer_budget / shape.compress_ratio;
        if self.scores.iter().any(|score| !score.is_finite()) {
            return Err(QsaError::NonFinite);
        }
        select_groups_into(
            &self.scores,
            group_budget,
            &mut self.order,
            &mut self.selected_groups,
        );
        fill_positions(
            &self.selected_groups,
            complete_groups,
            shape.compress_ratio,
            visible,
            &mut self.positions,
        );
        self.trace_logits.clear();
        let kv_group_size = shape.num_heads / shape.num_kv_heads;
        for head in 0..shape.num_heads {
            let kv_head = head / kv_group_size;
            self.logits.clear();
            for &selected in &self.positions {
                let mut sum = 0.0_f64;
                for index in 0..shape.head_dim {
                    let key = bf16_to_f32(self.keys[self.token_index(selected, kv_head, index)]);
                    sum += f64::from(self.query_heads[head * shape.head_dim + index] * key);
                }
                let inner = bf16_round(sum as f32);
                let logit = bf16_round(inner * self.query_scale);
                if !logit.is_finite() {
                    return Err(QsaError::NonFinite);
                }
                self.logits.push(logit);
            }
            self.trace_logits.extend_from_slice(&self.logits);
            let mut maximum = f32::NEG_INFINITY;
            for logit in &self.logits {
                if *logit > maximum {
                    maximum = *logit;
                }
            }
            let mut total = 0.0_f32;
            self.probabilities.clear();
            for logit in &self.logits {
                let exponential = exp_f32(*logit - maximum);
                self.probabilities.push(exponential);
                total += exponential;
            }
            if !total.is_finite() || total == 0.0 {
                return Err(QsaError::NonFinite);
            }
            for probability in &mut self.probabilities {
                *probability = bf16_round(*probability / total);
            }
            self.head_output.fill(0.0);
            for (probability, &selected) in self.probabilities.iter().zip(self.positions.iter()) {
                for index in 0..shape.head_dim {
                    let value =
                        bf16_to_f32(self.values[self.token_index(selected, kv_head, index)]);
                    self.head_output[index] += *probability * value;
                }
            }
            for index in 0..shape.head_dim {
                self.token_output[head * shape.head_dim + index] =
                    bf16_round(self.head_output[index]);
            }
        }
        for index in 0..q_dim {
            let gate = bf16_round(sigmoid_f32(self.gate_values[index]));
            self.gated[index] = bf16_round(self.token_output[index] * gate);
        }
        linear_bf16(&self.weights.o_proj, &mut self.projected_row, &self.gated);
        if !finite(&self.projected_row) {
            return Err(QsaError::NonFinite);
        }
        self.cursor = self.cursor.checked_add(1).ok_or(QsaError::InvalidCursor)?;
        Ok(())
    }
}

/// Run causal indexed QSA attention over a chunk of hidden activations.
pub fn qsa(state: &mut QsaState, input: &Activations) -> Result<Activations, QsaError> {
    if input.width() != state.shape.hidden {
        return Err(QsaError::InvalidActivations);
    }
    if !finite(input.values()) {
        return Err(QsaError::NonFinite);
    }
    let tokens = input.tokens();
    let end = state
        .cursor
        .checked_add(tokens)
        .ok_or(QsaError::InvalidCursor)?;
    if end > state.shape.max_positions {
        return Err(QsaError::InvalidCursor);
    }
    let output_capacity = tokens
        .checked_mul(state.shape.hidden)
        .ok_or(QsaError::InvalidDimensions)?;
    let mut output_values = reserved_vec::<f32>(output_capacity)?;
    let snapshot = (
        state.cursor,
        state.keys.len(),
        state.values.len(),
        state.compressed_keys.len(),
        state.tail_count,
    );
    let tail_len = state
        .tail_count
        .saturating_mul(state.shape.indexer_dim)
        .min(state.index_tail.len());
    state.saved_tail[..tail_len].copy_from_slice(&state.index_tail[..tail_len]);
    let result: Result<(), QsaError> = (|| {
        for token in 0..tokens {
            let start = token * state.shape.hidden;
            let row = &input.values()[start..start + state.shape.hidden];
            state.process_token(row)?;
            output_values.extend_from_slice(&state.projected_row);
        }
        Ok(())
    })();
    if let Err(error) = result {
        state.cursor = snapshot.0;
        state.keys.truncate(snapshot.1);
        state.values.truncate(snapshot.2);
        state.compressed_keys.truncate(snapshot.3);
        state.tail_count = snapshot.4;
        state.index_tail[..tail_len].copy_from_slice(&state.saved_tail[..tail_len]);
        state.scores.clear();
        state.order.clear();
        state.selected_groups.clear();
        state.positions.clear();
        state.logits.clear();
        state.probabilities.clear();
        state.trace_logits.clear();
        return Err(error);
    }
    Activations::new(tokens, state.shape.hidden, output_values)
        .map_err(|_| QsaError::InvalidDimensions)
}
