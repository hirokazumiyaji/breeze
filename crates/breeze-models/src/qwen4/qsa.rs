//! Causal indexed QSA attention with retained BF16 KV state.

use alloc::vec;
use alloc::vec::Vec;

use breeze_core::pages::{
    KvEncoding, MAX_PAGES, PAGE_POSITIONS, PageError, PageId, PagePool, kv_bytes_per_position,
};
use breeze_core::quant::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};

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
    Page(PageError),
}

impl core::fmt::Display for QsaError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDimensions => formatter.write_str("QSA dimensions are invalid"),
            Self::InvalidWeights => formatter.write_str("QSA weights are invalid"),
            Self::InvalidActivations => formatter.write_str("QSA activations are invalid"),
            Self::InvalidCursor => formatter.write_str("QSA cursor is invalid"),
            Self::NonFinite => formatter.write_str("QSA values must be finite"),
            Self::Page(error) => write!(formatter, "QSA page failure: {error}"),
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

const PAGED_MAGIC: [u8; 4] = *b"BQSP";
const PAGED_VERSION: u32 = 1;

fn map_page(error: PageError) -> QsaError {
    QsaError::Page(error)
}

fn round_code(value: f32) -> i8 {
    let negative = value < 0.0;
    let magnitude = if negative { -value } else { value };
    let code = if magnitude >= 127.0 {
        127_u32
    } else {
        let truncated = magnitude as u32;
        let fraction = magnitude - truncated as f32;
        if fraction > 0.5 || (fraction == 0.5 && truncated % 2 != 0) {
            truncated + 1
        } else {
            truncated
        }
    };
    let signed = code as i8;
    if negative { -signed } else { signed }
}

fn encode_q8_position(values: &[f32], output: &mut [u8]) -> Result<(), QsaError> {
    let groups = values.len().div_ceil(32);
    if output.len() != groups * 34 {
        return Err(QsaError::InvalidDimensions);
    }
    for group in 0..groups {
        let start = group * 32;
        let end = (start + 32).min(values.len());
        let mut maximum = 0.0_f32;
        for value in &values[start..end] {
            if !value.is_finite() {
                return Err(QsaError::NonFinite);
            }
            maximum = maximum.max(value.abs());
        }
        let group_offset = group * 34;
        if maximum == 0.0 {
            output[group_offset..group_offset + 34].fill(0);
            continue;
        }
        let mut scale_bits = f32_to_f16(maximum / 127.0);
        let mut scale = f16_to_f32(scale_bits);
        while !scale.is_finite() || scale <= 0.0 || scale * 127.0 < maximum {
            if scale_bits >= 0x7bff {
                return Err(QsaError::NonFinite);
            }
            scale_bits += 1;
            scale = f16_to_f32(scale_bits);
        }
        output[group_offset..group_offset + 2].copy_from_slice(&scale_bits.to_le_bytes());
        for index in start..start + 32 {
            let code = if index < end {
                round_code(values[index] / scale)
            } else {
                0_i8
            };
            output[group_offset + 2 + (index - start)] = code as u8;
        }
    }
    Ok(())
}

fn decode_q8_position(bytes: &[u8], values: &mut [f32]) -> Result<(), QsaError> {
    let groups = values.len().div_ceil(32);
    if bytes.len() != groups * 34 {
        return Err(QsaError::InvalidDimensions);
    }
    for group in 0..groups {
        let start = group * 32;
        let end = (start + 32).min(values.len());
        let group_offset = group * 34;
        let scale_bits = u16::from_le_bytes([bytes[group_offset], bytes[group_offset + 1]]);
        let mut nonzero = false;
        for byte in &bytes[group_offset + 2..group_offset + 34] {
            if *byte == 0x80 {
                return Err(QsaError::NonFinite);
            }
            if *byte != 0 {
                nonzero = true;
            }
        }
        if scale_bits == 0 {
            if nonzero {
                return Err(QsaError::NonFinite);
            }
            values[start..end].fill(0.0);
            continue;
        }
        let scale = f16_to_f32(scale_bits);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(QsaError::NonFinite);
        }
        for index in 0..32 {
            let value = if start + index < end {
                let code = bytes[group_offset + 2 + index] as i8;
                (code as f32) * scale
            } else {
                0.0
            };
            if start + index < end {
                values[start + index] = value;
            }
        }
    }
    Ok(())
}

struct PagedKv {
    encoding: KvEncoding,
    pool: PagePool,
    page_ids: Vec<Option<PageId>>,
    page_data: Vec<u8>,
    position_bytes: usize,
    page_bytes: usize,
    staged: Vec<u8>,
    pending: Vec<f32>,
}

impl PagedKv {
    fn new(shape: &QsaShape, encoding: KvEncoding) -> Result<Self, QsaError> {
        let values_per_position = shape
            .num_kv_heads
            .checked_mul(shape.head_dim)
            .and_then(|value| value.checked_mul(2))
            .ok_or(QsaError::InvalidDimensions)?;
        let pages = shape
            .max_positions
            .checked_add(PAGE_POSITIONS - 1)
            .ok_or(QsaError::InvalidDimensions)?
            / PAGE_POSITIONS;
        if pages == 0 || pages > MAX_PAGES {
            return Err(QsaError::InvalidDimensions);
        }
        let bytes = kv_bytes_per_position(shape.num_kv_heads, shape.head_dim, &encoding)
            .map_err(map_page)?;
        let position_bytes = usize::try_from(bytes).map_err(|_| QsaError::InvalidDimensions)?;
        let q8 = encoding.is_q8();
        let pool = PagePool::new(pages, encoding, bytes).map_err(map_page)?;
        let page_bytes =
            usize::try_from(pool.page_bytes()).map_err(|_| QsaError::InvalidDimensions)?;
        let data_len = pages
            .checked_mul(page_bytes)
            .ok_or(QsaError::InvalidDimensions)?;
        let mut page_ids = Vec::new();
        page_ids.resize_with(pages, || None);
        Ok(Self {
            encoding: if q8 { KvEncoding::Q8 } else { KvEncoding::Bf16 },
            pool,
            page_ids,
            page_data: vec![0_u8; data_len],
            position_bytes,
            page_bytes,
            staged: vec![0_u8; position_bytes],
            pending: vec![0.0_f32; values_per_position],
        })
    }

    fn reset(&mut self) {
        self.pool.reset();
        for id in &mut self.page_ids {
            *id = None;
        }
        self.page_data.fill(0);
        self.staged.fill(0);
        self.pending.fill(0.0);
    }

    fn stage(&mut self) -> Result<(), QsaError> {
        match self.encoding {
            KvEncoding::Bf16 => {
                for index in 0..self.pending.len() {
                    let bits = f32_to_bf16(self.pending[index]);
                    self.staged[index * 2..index * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                    let decoded = bf16_to_f32(bits);
                    if !decoded.is_finite() {
                        return Err(QsaError::NonFinite);
                    }
                    self.pending[index] = decoded;
                }
            }
            KvEncoding::Q8 => {
                encode_q8_position(&self.pending, &mut self.staged)?;
                decode_q8_position(&self.staged, &mut self.pending)?;
            }
        }
        Ok(())
    }

    fn channel(&self, position: usize, channel: usize) -> Result<f32, QsaError> {
        let page_index = position / PAGE_POSITIONS;
        let within = position % PAGE_POSITIONS;
        let page = self
            .page_ids
            .get(page_index)
            .and_then(|id| id.as_ref())
            .ok_or(QsaError::InvalidCursor)?;
        if !self.pool.is_live(page) {
            return Err(QsaError::InvalidCursor);
        }
        let slot = usize::try_from(page.slot()).map_err(|_| QsaError::InvalidCursor)?;
        let offset = slot
            .checked_mul(self.page_bytes)
            .and_then(|value| value.checked_add(within * self.position_bytes))
            .ok_or(QsaError::InvalidDimensions)?;
        match self.encoding {
            KvEncoding::Bf16 => {
                let channel_offset = offset
                    .checked_add(channel.checked_mul(2).ok_or(QsaError::InvalidDimensions)?)
                    .ok_or(QsaError::InvalidDimensions)?;
                let bytes = self
                    .page_data
                    .get(channel_offset..channel_offset + 2)
                    .ok_or(QsaError::InvalidDimensions)?;
                let value = bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
                if !value.is_finite() {
                    return Err(QsaError::NonFinite);
                }
                Ok(value)
            }
            KvEncoding::Q8 => {
                let group = channel / 32;
                let group_offset = offset
                    .checked_add(group.checked_mul(34).ok_or(QsaError::InvalidDimensions)?)
                    .ok_or(QsaError::InvalidDimensions)?;
                let bytes = self
                    .page_data
                    .get(group_offset..group_offset + 34)
                    .ok_or(QsaError::InvalidDimensions)?;
                let scale_bits = u16::from_le_bytes([bytes[0], bytes[1]]);
                if scale_bits == 0 {
                    if bytes[2..].iter().any(|byte| *byte != 0) {
                        return Err(QsaError::NonFinite);
                    }
                    return Ok(0.0);
                }
                let scale = f16_to_f32(scale_bits);
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(QsaError::NonFinite);
                }
                let code_byte = bytes[2 + (channel % 32)];
                if code_byte == 0x80 {
                    return Err(QsaError::NonFinite);
                }
                let code = code_byte as i8;
                let value = (code as f32) * scale;
                if !value.is_finite() {
                    return Err(QsaError::NonFinite);
                }
                Ok(value)
            }
        }
    }

    fn commit(&mut self, position: usize) -> Result<(), QsaError> {
        let page_index = position / PAGE_POSITIONS;
        let within = position % PAGE_POSITIONS;
        let newly_reserved = self.page_ids[page_index].is_none();
        if newly_reserved {
            let id = self.pool.reserve().map_err(map_page)?;
            self.page_ids[page_index] = Some(id);
        }
        let page = self.page_ids[page_index]
            .as_ref()
            .ok_or(QsaError::InvalidCursor)?;
        let id = PageId::new(page.slot(), page.generation());
        if !self.pool.is_live(&id) {
            return Err(QsaError::InvalidCursor);
        }
        if let Err(error) = self.pool.write(&id, within, 1) {
            if newly_reserved {
                let _ = self.pool.retire(&id);
                self.page_ids[page_index] = None;
            }
            return Err(map_page(error));
        }
        let slot = usize::try_from(id.slot()).map_err(|_| QsaError::InvalidDimensions)?;
        let offset = slot
            .checked_mul(self.page_bytes)
            .and_then(|value| value.checked_add(within * self.position_bytes))
            .ok_or(QsaError::InvalidDimensions)?;
        let end = offset
            .checked_add(self.position_bytes)
            .ok_or(QsaError::InvalidDimensions)?;
        let destination = self
            .page_data
            .get_mut(offset..end)
            .ok_or(QsaError::InvalidDimensions)?;
        destination.copy_from_slice(&self.staged);
        Ok(())
    }

    fn validate_position(&self, position: usize) -> Result<(), QsaError> {
        let page = self
            .page_ids
            .get(position / PAGE_POSITIONS)
            .and_then(|id| id.as_ref())
            .ok_or(QsaError::InvalidCursor)?;
        if !self.pool.is_live(page) {
            return Err(QsaError::InvalidCursor);
        }
        Ok(())
    }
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
    paged: Option<PagedKv>,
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
        Self::build(weights, shape, epsilon, None)
    }

    fn build(
        weights: QsaWeights,
        shape: QsaShape,
        epsilon: f32,
        paged_encoding: Option<KvEncoding>,
    ) -> Result<Self, QsaError> {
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
        let paged = match paged_encoding {
            Some(encoding) => Some(PagedKv::new(&shape, encoding)?),
            None => None,
        };
        let (keys, values) = if paged.is_some() {
            (Vec::new(), Vec::new())
        } else {
            (
                reserved_vec::<u16>(key_capacity)?,
                reserved_vec::<u16>(key_capacity)?,
            )
        };
        Ok(Self {
            weights,
            shape,
            epsilon,
            cursor: 0,
            query_scale,
            indexer_scale,
            inv_freq,
            keys,
            values,
            paged,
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
        if let Some(paged) = self.paged.as_mut() {
            paged.reset();
        }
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

    /// Enable paged KV storage behind explicit opt-in before any tokens.
    pub fn enable_paged(&mut self, encoding: KvEncoding) -> Result<(), QsaError> {
        if self.paged.is_some()
            || self.cursor != 0
            || !self.keys.is_empty()
            || !self.values.is_empty()
        {
            return Err(QsaError::InvalidCursor);
        }
        let paged = PagedKv::new(&self.shape, encoding)?;
        self.keys = Vec::new();
        self.values = Vec::new();
        self.paged = Some(paged);
        Ok(())
    }

    /// Construct a paged QSA state with the chosen KV encoding.
    pub fn new_paged(
        weights: QsaWeights,
        shape: QsaShape,
        epsilon: f32,
        encoding: KvEncoding,
    ) -> Result<Self, QsaError> {
        Self::build(weights, shape, epsilon, Some(encoding))
    }

    /// Page-pool metadata bytes for this state's pages.
    pub fn paged_pool_metadata_bytes(&self) -> Option<usize> {
        self.paged.as_ref().map(|paged| paged.pool.metadata_bytes())
    }

    /// Page-table bytes (Option<PageId> per page) for this state.
    pub fn paged_page_table_bytes(&self) -> Option<usize> {
        self.paged
            .as_ref()
            .map(|paged| paged.page_ids.len() * core::mem::size_of::<Option<PageId>>())
    }

    /// Staged position bytes plus pending f32 K/V decode bytes per layer.
    pub fn paged_staging_bytes(&self) -> Option<usize> {
        self.paged
            .as_ref()
            .map(|paged| paged.staged.len() + paged.pending.len() * core::mem::size_of::<f32>())
    }

    /// Allocated page-data bytes per layer (payload plus page padding).
    pub fn paged_page_data_bytes(&self) -> Option<usize> {
        self.paged.as_ref().map(|paged| paged.page_data.len())
    }

    /// Compressed index keys and tail bytes kept outside KV pages.
    pub fn index_state_bytes(&self) -> usize {
        (self.compressed_keys.capacity() + self.index_tail.capacity() + self.saved_tail.capacity())
            * core::mem::size_of::<u16>()
    }

    pub fn is_paged(&self) -> bool {
        self.paged.is_some()
    }

    pub fn paged_encoding(&self) -> Option<&KvEncoding> {
        self.paged.as_ref().map(|paged| &paged.encoding)
    }

    /// Direct read of a committed paged key channel.
    pub fn paged_key(&self, position: usize, kv_head: usize, dim: usize) -> Result<f32, QsaError> {
        let paged = self.paged.as_ref().ok_or(QsaError::InvalidCursor)?;
        if position >= self.cursor
            || kv_head >= self.shape.num_kv_heads
            || dim >= self.shape.head_dim
        {
            return Err(QsaError::InvalidCursor);
        }
        paged.validate_position(position)?;
        paged.channel(position, kv_head * self.shape.head_dim + dim)
    }

    /// Direct read of a committed paged value channel.
    pub fn paged_value(
        &self,
        position: usize,
        kv_head: usize,
        dim: usize,
    ) -> Result<f32, QsaError> {
        let paged = self.paged.as_ref().ok_or(QsaError::InvalidCursor)?;
        let kv_dim = self
            .shape
            .num_kv_heads
            .checked_mul(self.shape.head_dim)
            .ok_or(QsaError::InvalidDimensions)?;
        if position >= self.cursor
            || kv_head >= self.shape.num_kv_heads
            || dim >= self.shape.head_dim
        {
            return Err(QsaError::InvalidCursor);
        }
        paged.validate_position(position)?;
        paged.channel(position, kv_dim + kv_head * self.shape.head_dim + dim)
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
        if self.paged.is_some() {
            return self.paged_state_bytes();
        }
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

    fn paged_state_bytes(&self) -> Vec<u8> {
        let Some(paged) = self.paged.as_ref() else {
            return Vec::new();
        };
        let cursor = self.cursor;
        let tail_len = self.index_tail().len();
        let compressed_len = self.compressed_keys.len();
        let capacity =
            28 + (compressed_len + tail_len) * 2 + cursor.saturating_mul(paged.position_bytes);
        let mut bytes = Vec::with_capacity(capacity);
        bytes.extend_from_slice(&PAGED_MAGIC);
        bytes.extend_from_slice(&PAGED_VERSION.to_le_bytes());
        let tag = if paged.encoding.is_q8() { 1_u8 } else { 0_u8 };
        bytes.push(tag);
        bytes.extend_from_slice(&[0_u8; 3]);
        bytes.extend_from_slice(&(cursor as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.tail_count as u64).to_le_bytes());
        for value in &self.compressed_keys {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in self.index_tail() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for position in 0..cursor {
            let page_index = position / PAGE_POSITIONS;
            let within = position % PAGE_POSITIONS;
            let Some(Some(page)) = paged.page_ids.get(page_index) else {
                return bytes;
            };
            let Ok(slot) = usize::try_from(page.slot()) else {
                return bytes;
            };
            let Some(offset) = slot
                .checked_mul(paged.page_bytes)
                .and_then(|value| value.checked_add(within * paged.position_bytes))
            else {
                return bytes;
            };
            let Some(slice) = paged.page_data.get(offset..offset + paged.position_bytes) else {
                return bytes;
            };
            bytes.extend_from_slice(slice);
        }
        bytes
    }

    fn validate_paged_state(&self, bytes: &[u8]) -> Result<usize, QsaError> {
        let paged = self.paged.as_ref().ok_or(QsaError::InvalidCursor)?;
        if bytes.len() < 28 || bytes[..4] != PAGED_MAGIC {
            return Err(QsaError::InvalidCursor);
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != PAGED_VERSION {
            return Err(QsaError::InvalidCursor);
        }
        let tag = bytes[8];
        let expected_tag = if paged.encoding.is_q8() { 1_u8 } else { 0_u8 };
        if tag != expected_tag || bytes[9..12].iter().any(|byte| *byte != 0) {
            return Err(QsaError::InvalidCursor);
        }
        let cursor = usize::try_from(u64::from_le_bytes([
            bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
        ]))
        .map_err(|_| QsaError::InvalidCursor)?;
        let tail_count = usize::try_from(u64::from_le_bytes([
            bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
        ]))
        .map_err(|_| QsaError::InvalidCursor)?;
        if cursor > self.shape.max_positions
            || tail_count >= self.shape.compress_ratio
            || tail_count != cursor % self.shape.compress_ratio
        {
            return Err(QsaError::InvalidCursor);
        }
        let compressed_len = (cursor / self.shape.compress_ratio)
            .checked_mul(self.shape.indexer_dim)
            .ok_or(QsaError::InvalidCursor)?;
        let tail_len = tail_count
            .checked_mul(self.shape.indexer_dim)
            .ok_or(QsaError::InvalidCursor)?;
        let index_bytes = compressed_len
            .checked_add(tail_len)
            .and_then(|value| value.checked_mul(2))
            .ok_or(QsaError::InvalidCursor)?;
        let data_len = cursor
            .checked_mul(paged.position_bytes)
            .ok_or(QsaError::InvalidCursor)?;
        let expected = 28_usize
            .checked_add(index_bytes)
            .and_then(|value| value.checked_add(data_len))
            .ok_or(QsaError::InvalidCursor)?;
        if bytes.len() != expected {
            return Err(QsaError::InvalidCursor);
        }
        let index_end = 28 + index_bytes;
        for chunk in bytes[28..index_end].chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            if !bf16_to_f32(bits).is_finite() {
                return Err(QsaError::NonFinite);
            }
        }
        let data = &bytes[index_end..];
        if paged.encoding.is_q8() {
            let values = paged.pending.len();
            let mut scratch = vec![0.0_f32; values];
            for position in 0..cursor {
                let start = position * paged.position_bytes;
                let slice = &data[start..start + paged.position_bytes];
                decode_q8_position(slice, &mut scratch).map_err(|_| QsaError::NonFinite)?;
            }
        } else {
            for position in 0..cursor {
                let start = position * paged.position_bytes;
                for chunk in data[start..start + paged.position_bytes].chunks_exact(2) {
                    if !bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])).is_finite() {
                        return Err(QsaError::NonFinite);
                    }
                }
            }
        }
        Ok(cursor)
    }

    pub fn validate_state(&self, bytes: &[u8]) -> Result<usize, QsaError> {
        if bytes.starts_with(&PAGED_MAGIC) {
            if self.paged.is_none() {
                return Err(QsaError::InvalidCursor);
            }
            return self.validate_paged_state(bytes);
        }
        if self.paged.is_some() {
            return Err(QsaError::InvalidCursor);
        }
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
        if bytes.starts_with(&PAGED_MAGIC) {
            return self.restore_paged_state(bytes);
        }
        if self.paged.is_some() {
            return Err(QsaError::InvalidCursor);
        }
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

    fn restore_paged_state(&mut self, bytes: &[u8]) -> Result<(), QsaError> {
        let cursor = self.validate_paged_state(bytes)?;
        let tail_count = usize::try_from(u64::from_le_bytes([
            bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
        ]))
        .map_err(|_| QsaError::InvalidCursor)?;
        let compressed_len = (cursor / self.shape.compress_ratio)
            .checked_mul(self.shape.indexer_dim)
            .ok_or(QsaError::InvalidCursor)?;
        let tail_len = tail_count
            .checked_mul(self.shape.indexer_dim)
            .ok_or(QsaError::InvalidCursor)?;
        let index_end = 28 + (compressed_len + tail_len) * 2;
        let data = &bytes[index_end..];
        let mut offset = 28;
        let mut next_u16 = || -> u16 {
            let value = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
            offset += 2;
            value
        };
        self.compressed_keys.clear();
        for _ in 0..compressed_len {
            self.compressed_keys.push(next_u16());
        }
        self.index_tail.fill(0);
        for slot in self.index_tail.iter_mut().take(tail_len) {
            *slot = next_u16();
        }
        let paged = self.paged.as_mut().ok_or(QsaError::InvalidCursor)?;
        paged.reset();
        let pages = cursor.div_ceil(PAGE_POSITIONS);
        let mut data_offset: usize = 0;
        for page_index in 0..pages {
            let used = (cursor - page_index * PAGE_POSITIONS).min(PAGE_POSITIONS);
            let id = paged.pool.reserve().map_err(map_page)?;
            let slot = usize::try_from(id.slot()).map_err(|_| QsaError::InvalidDimensions)?;
            let copy_len = used
                .checked_mul(paged.position_bytes)
                .ok_or(QsaError::InvalidDimensions)?;
            let end_offset = data_offset
                .checked_add(copy_len)
                .ok_or(QsaError::InvalidDimensions)?;
            let source = data
                .get(data_offset..end_offset)
                .ok_or(QsaError::InvalidCursor)?;
            let base = slot
                .checked_mul(paged.page_bytes)
                .ok_or(QsaError::InvalidDimensions)?;
            let destination = paged
                .page_data
                .get_mut(base..base + copy_len)
                .ok_or(QsaError::InvalidDimensions)?;
            destination.copy_from_slice(source);
            paged.pool.write(&id, 0, used).map_err(map_page)?;
            paged.page_ids[page_index] = Some(id);
            data_offset = end_offset;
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
        let kv_dim = shape.num_kv_heads * shape.head_dim;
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
            if let Some(paged) = self.paged.as_mut() {
                for index in 0..shape.head_dim {
                    paged.pending[kv_head * shape.head_dim + index] = self.k_norm[index];
                    paged.pending[kv_dim + kv_head * shape.head_dim + index] =
                        self.v_proj[start + index];
                }
            } else {
                for value in &self.k_norm {
                    self.keys.push(f32_to_bf16(*value));
                }
                for value in &self.v_proj[start..start + shape.head_dim] {
                    self.values.push(f32_to_bf16(*value));
                }
            }
        }
        if let Some(paged) = self.paged.as_mut() {
            paged.stage()?;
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
        let paged = self.paged.as_ref();
        for head in 0..shape.num_heads {
            let kv_head = head / kv_group_size;
            self.logits.clear();
            for &selected in &self.positions {
                let mut sum = 0.0_f64;
                for index in 0..shape.head_dim {
                    let key = if let Some(paged) = paged {
                        let channel = kv_head * shape.head_dim + index;
                        if selected == position {
                            paged.pending[channel]
                        } else {
                            paged.channel(selected, channel)?
                        }
                    } else {
                        bf16_to_f32(self.keys[self.token_index(selected, kv_head, index)])
                    };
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
                    let value = if let Some(paged) = paged {
                        let channel = kv_dim + kv_head * shape.head_dim + index;
                        if selected == position {
                            paged.pending[channel]
                        } else {
                            paged.channel(selected, channel)?
                        }
                    } else {
                        bf16_to_f32(self.values[self.token_index(selected, kv_head, index)])
                    };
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
        let next_cursor = self.cursor.checked_add(1).ok_or(QsaError::InvalidCursor)?;
        if let Some(paged) = self.paged.as_mut() {
            paged.commit(position)?;
        }
        self.cursor = next_cursor;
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

#[cfg(test)]
mod tests {
    use super::{decode_q8_position, encode_q8_position};

    #[test]
    fn q8_groups_of_thirty_two_encode_round_even_and_validate_scales() {
        let mut values = [0.0_f32; 64];
        for (index, value) in values.iter_mut().enumerate() {
            *value = if index < 32 {
                ((index as f32) - 16.0) * 0.25
            } else {
                ((index - 32) as f32) * 0.01
            };
        }
        let mut bytes = [0_u8; 68];
        encode_q8_position(&values, &mut bytes).expect("encode q8");
        let mut decoded = [0.0_f32; 64];
        decode_q8_position(&bytes, &mut decoded).expect("decode q8");
        for index in 0..64 {
            let scale = if index < 32 {
                let maximum = 16.0_f32 * 0.25;
                breeze_core::quant::f16_to_f32(breeze_core::quant::f32_to_f16(maximum / 127.0))
            } else {
                let maximum = 31.0_f32 * 0.01;
                breeze_core::quant::f16_to_f32(breeze_core::quant::f32_to_f16(maximum / 127.0))
            };
            assert!((decoded[index] - values[index]).abs() <= scale * 0.5 + 1e-6);
        }

        let zero = [0.0_f32; 32];
        let mut zero_bytes = [0_u8; 34];
        encode_q8_position(&zero, &mut zero_bytes).expect("encode zero");
        assert_eq!(&zero_bytes[..2], &[0, 0]);
        assert!(zero_bytes[2..].iter().all(|byte| *byte == 0));
        let mut zero_decoded = [1.0_f32; 32];
        decode_q8_position(&zero_bytes, &mut zero_decoded).expect("decode zero");
        assert!(zero_decoded.iter().all(|value| *value == 0.0));

        let mut bad_zero = zero_bytes;
        bad_zero[2] = 1;
        assert!(decode_q8_position(&bad_zero, &mut zero_decoded).is_err());

        let mut bad_scale = bytes;
        bad_scale[0] = 0x00;
        bad_scale[1] = 0x7c;
        assert!(decode_q8_position(&bad_scale, &mut decoded).is_err());
        let mut bad_negative = bytes;
        bad_negative[0] = 0x00;
        bad_negative[1] = 0xbc;
        assert!(decode_q8_position(&bad_negative, &mut decoded).is_err());
        assert!(encode_q8_position(&[f32::NAN; 32], &mut [0_u8; 34]).is_err());

        for maximum in [1.128e-5_f32, 1e-4, 5e-4] {
            let mut boundary = [0.0_f32; 32];
            for (index, value) in boundary.iter_mut().enumerate() {
                let sign = if index % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                *value = sign * maximum * (0.25 + 0.75 * (index as f32) / 31.0);
            }
            boundary[0] = maximum;
            boundary[1] = -maximum;
            let mut boundary_bytes = [0_u8; 34];
            encode_q8_position(&boundary, &mut boundary_bytes).expect("encode boundary");
            let mut boundary_decoded = [0.0_f32; 32];
            decode_q8_position(&boundary_bytes, &mut boundary_decoded).expect("decode boundary");
            let scale = breeze_core::quant::f16_to_f32(u16::from_le_bytes([
                boundary_bytes[0],
                boundary_bytes[1],
            ]));
            for index in 0..32 {
                assert!(
                    (boundary_decoded[index] - boundary[index]).abs() <= scale * 0.5 + 1e-10,
                    "maximum {maximum} index {index}"
                );
            }
            assert!(scale * 127.0 >= maximum);
        }

        let tiny = [1e-6_f32; 32];
        let mut tiny_bytes = [0_u8; 34];
        encode_q8_position(&tiny, &mut tiny_bytes).expect("encode tiny");
        assert_ne!(&tiny_bytes[..2], &[0, 0]);
        let mut tiny_decoded = [0.0_f32; 32];
        decode_q8_position(&tiny_bytes, &mut tiny_decoded).expect("decode tiny");
        for value in tiny_decoded {
            assert!((value - 1e-6).abs() < 1e-7);
        }

        let mut bad_code = zero_bytes;
        bad_code[2] = 0x80;
        assert!(decode_q8_position(&bad_code, &mut zero_decoded).is_err());
        let mut bad_nonzero = bytes;
        bad_nonzero[36] = 0x80;
        assert!(decode_q8_position(&bad_nonzero, &mut decoded).is_err());
    }
}
