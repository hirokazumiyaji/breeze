//! Exact Qwen4 per-layer embedding hashing, gathering and injection.

use alloc::vec;
use alloc::vec::Vec;

use breeze_core::quant::{bf16_to_f32, f32_to_bf16};

use super::math::{bf16_round, linear_bf16, sigmoid_f32, silu_f32, sqrt_f32};

const SPLITMIX_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const SPLITMIX_M1: u64 = 0xbf58_476d_1ce4_e5b9;
const SPLITMIX_M2: u64 = 0x94d0_49bb_1331_11eb;
const PRIME_ONE: u64 = 10_007;
const PRODUCTION_VOCAB_SIZE: u64 = 248_320;
const PRODUCTION_NGRAM_SIZE: usize = 3;
const PRODUCTION_HEADS_PER_NGRAM: usize = 8;
const PRODUCTION_NGRAM_HEADS: usize = 16;
const PRODUCTION_SEED: u64 = 1234;
const PRODUCTION_HEAD_SIZES: [u64; PRODUCTION_NGRAM_HEADS] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
    10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
];
const PRODUCTION_HEAD_OFFSETS: [u64; PRODUCTION_NGRAM_HEADS] = [
    0,
    10_000_019,
    20_000_098,
    30_000_201,
    40_000_322,
    50_000_461,
    60_000_602,
    70_000_771,
    80_000_960,
    90_001_183,
    100_001_412,
    110_001_659,
    120_001_912,
    130_002_173,
    140_002_444,
    150_002_747,
];
const PRODUCTION_TOTAL_VOCAB_SIZE: u64 = 160_003_086;
const PRODUCTION_PADDED_VOCAB_SIZE: u64 = 160_003_584;
const PRODUCTION_MULTIPLIERS: [u64; PRODUCTION_NGRAM_SIZE] =
    [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];

/// A token ID in the Qwen4 vocabulary.
#[derive(Debug, PartialEq, Eq)]
pub struct TokenId(u32);

impl TokenId {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn value(&self) -> u32 {
        self.0
    }
}

/// PLE token history since the most recent EOS.
#[derive(Debug, PartialEq, Eq)]
pub struct History {
    eos: u32,
    recent: [u32; 2],
    len: usize,
}

impl History {
    pub fn new(eos: TokenId) -> Self {
        Self {
            eos: eos.value(),
            recent: [eos.value(); 2],
            len: 0,
        }
    }

    pub fn eos(&self) -> TokenId {
        TokenId::new(self.eos)
    }

    pub fn push(&mut self, token: TokenId) {
        if token.value() == self.eos {
            self.len = 0;
            return;
        }
        match self.len {
            0 => self.recent[0] = token.value(),
            1 => {
                self.recent[1] = token.value();
                self.len = 2;
            }
            _ => {
                self.recent[0] = self.recent[1];
                self.recent[1] = token.value();
            }
        }
        if self.len < 2 {
            self.len += 1;
        }
    }

    fn previous(&self, index: usize) -> u32 {
        if index < self.len {
            self.recent[self.len - 1 - index]
        } else {
            self.eos
        }
    }

    /// Return the token `index` positions before the current chunk position,
    /// padding missing history or history before EOS with the model EOS.
    pub fn previous_token(&self, index: usize) -> TokenId {
        TokenId::new(self.previous(index))
    }
}

/// Pinned PLE hashing layout.
#[derive(Debug, PartialEq, Eq)]
pub struct PleLayout {
    vocab_size: u64,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_heads: usize,
    head_vocab_sizes: Vec<u64>,
    head_offsets: Vec<u64>,
    multipliers: Vec<u64>,
    total_vocab_size: u64,
    padded_vocab_size: u64,
    ple_layer_index: u32,
    seed: u64,
}

impl PleLayout {
    /// Build a layout from the pinned SplitMix64/prime rules.
    pub fn build(
        vocab_size: u64,
        ngram_size: usize,
        heads_per_ngram: usize,
        ngram_vocab_base: u64,
        divisible_by: u64,
        ple_layer_index: u32,
        seed: u64,
    ) -> Result<Self, PleError> {
        if vocab_size == 0
            || !(2..=3).contains(&ngram_size)
            || heads_per_ngram == 0
            || divisible_by == 0
            || ngram_vocab_base == 0
        {
            return Err(PleError::InvalidLayout);
        }
        let ngram_heads = (ngram_size - 1)
            .checked_mul(heads_per_ngram)
            .ok_or(PleError::InvalidLayout)?;
        let global_heads = (ple_layer_index as usize)
            .checked_mul(ngram_heads)
            .ok_or(PleError::InvalidLayout)?;
        let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
        let mut total_vocab_size = 0_u64;
        for head in 0..ngram_heads {
            let size = nth_prime_after(
                ngram_vocab_base - 1,
                global_heads
                    .checked_add(head)
                    .and_then(|index| index.checked_add(1))
                    .ok_or(PleError::InvalidLayout)?,
            )?;
            head_vocab_sizes.push(size);
            total_vocab_size = total_vocab_size
                .checked_add(size)
                .ok_or(PleError::InvalidLayout)?;
        }
        let padded_vocab_size = total_vocab_size
            .checked_add(divisible_by - 1)
            .ok_or(PleError::InvalidLayout)?
            / divisible_by
            * divisible_by;
        let head_offsets = head_offsets(&head_vocab_sizes)?;
        let multipliers = build_multipliers(vocab_size, ngram_size, ple_layer_index, seed)?;
        Ok(Self {
            vocab_size,
            ngram_size,
            heads_per_ngram,
            ngram_heads,
            head_vocab_sizes,
            head_offsets,
            multipliers,
            total_vocab_size,
            padded_vocab_size,
            ple_layer_index,
            seed,
        })
    }

    pub fn production() -> Self {
        let mut head_vocab_sizes = Vec::with_capacity(PRODUCTION_NGRAM_HEADS);
        let mut head_offsets_vec = Vec::with_capacity(PRODUCTION_NGRAM_HEADS);
        for index in 0..PRODUCTION_NGRAM_HEADS {
            head_vocab_sizes.push(PRODUCTION_HEAD_SIZES[index]);
            head_offsets_vec.push(PRODUCTION_HEAD_OFFSETS[index]);
        }
        let mut multipliers = Vec::with_capacity(PRODUCTION_NGRAM_SIZE);
        for value in PRODUCTION_MULTIPLIERS {
            multipliers.push(value);
        }
        Self {
            vocab_size: PRODUCTION_VOCAB_SIZE,
            ngram_size: PRODUCTION_NGRAM_SIZE,
            heads_per_ngram: PRODUCTION_HEADS_PER_NGRAM,
            ngram_heads: PRODUCTION_NGRAM_HEADS,
            head_vocab_sizes,
            head_offsets: head_offsets_vec,
            multipliers,
            total_vocab_size: PRODUCTION_TOTAL_VOCAB_SIZE,
            padded_vocab_size: PRODUCTION_PADDED_VOCAB_SIZE,
            ple_layer_index: 0,
            seed: PRODUCTION_SEED,
        }
    }

    pub fn ngram_size(&self) -> usize {
        self.ngram_size
    }

    pub fn heads_per_ngram(&self) -> usize {
        self.heads_per_ngram
    }

    pub fn ngram_heads(&self) -> usize {
        self.ngram_heads
    }

    pub fn head_vocab_sizes(&self) -> &[u64] {
        &self.head_vocab_sizes
    }

    pub fn head_offsets(&self) -> &[u64] {
        &self.head_offsets
    }

    pub fn multipliers(&self) -> &[u64] {
        &self.multipliers
    }

    pub fn total_vocab_size(&self) -> u64 {
        self.total_vocab_size
    }

    pub fn padded_vocab_size(&self) -> u64 {
        self.padded_vocab_size
    }

    pub fn ple_layer_index(&self) -> u32 {
        self.ple_layer_index
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }
}

/// Portable PLE layout/hash/state failures.
#[derive(Debug, PartialEq, Eq)]
pub enum PleError {
    InvalidLayout,
    InvalidDimensions,
    InvalidWeights,
    InvalidStreams,
    RowOutOfRange,
    RowSource,
    NonFinite,
}

impl core::fmt::Display for PleError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidLayout => formatter.write_str("PLE layout is invalid"),
            Self::InvalidDimensions => formatter.write_str("PLE dimensions are invalid"),
            Self::InvalidWeights => formatter.write_str("PLE weights are invalid"),
            Self::InvalidStreams => formatter.write_str("PLE stream values are invalid"),
            Self::RowOutOfRange => formatter.write_str("PLE row is outside the embedding table"),
            Self::RowSource => formatter.write_str("PLE row source failed"),
            Self::NonFinite => formatter.write_str("PLE values must be finite"),
        }
    }
}

impl core::error::Error for PleError {}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

fn splitmix64(value: u64) -> u64 {
    mix64(value.wrapping_add(SPLITMIX_GAMMA))
}

fn build_multipliers(
    vocab_size: u64,
    ngram_size: usize,
    ple_layer_index: u32,
    seed: u64,
) -> Result<Vec<u64>, PleError> {
    let max_long = (1_u64 << 63) - 1;
    let multiplier_max = max_long / vocab_size.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_ONE.wrapping_mul(u64::from(ple_layer_index)));
    let mut multipliers = Vec::with_capacity(ngram_size);
    for index in 0..ngram_size {
        let offset = SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1);
        let value = base_seed.wrapping_add(offset);
        let mixed = splitmix64(value);
        multipliers.push(2 * (mixed % half_bound) + 1);
    }
    Ok(multipliers)
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut divisor = 3_u64;
    while divisor.saturating_mul(divisor) <= value {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

fn nth_prime_after(start: u64, count: usize) -> Result<u64, PleError> {
    let mut prime = start;
    for _ in 0..count {
        loop {
            prime = prime.checked_add(1).ok_or(PleError::InvalidLayout)?;
            if is_prime(prime) {
                break;
            }
        }
    }
    Ok(prime)
}

fn head_offsets(sizes: &[u64]) -> Result<Vec<u64>, PleError> {
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut total = 0_u64;
    for size in sizes {
        offsets.push(total);
        total = total.checked_add(*size).ok_or(PleError::InvalidLayout)?;
    }
    Ok(offsets)
}

fn hash_rows(
    history: &History,
    token: TokenId,
    layout: &PleLayout,
    output: &mut [u64],
) -> Result<(), PleError> {
    if token.value() as u64 >= layout.vocab_size
        || history.eos as u64 >= layout.vocab_size
        || !(2..=3).contains(&layout.ngram_size)
        || layout.multipliers.len() != layout.ngram_size
        || layout.head_vocab_sizes.len() != layout.ngram_heads
        || layout.head_offsets.len() != layout.ngram_heads
        || layout.ngram_heads != (layout.ngram_size - 1) * layout.heads_per_ngram
    {
        return Err(PleError::InvalidLayout);
    }
    let expected = layout.ngram_heads;
    if output.len() != expected {
        return Err(PleError::InvalidDimensions);
    }
    let mut tokens = [0_u32; 3];
    tokens[0] = token.value();
    for (order, slot) in tokens
        .iter_mut()
        .enumerate()
        .take(layout.ngram_size)
        .skip(1)
    {
        *slot = history.previous(order - 1);
    }
    for value in tokens.iter().take(layout.ngram_size) {
        if u64::from(*value) >= layout.vocab_size {
            return Err(PleError::InvalidLayout);
        }
    }
    for ngram in 2..=layout.ngram_size {
        let mut mixed = 0_u64;
        for order in 0..ngram {
            mixed ^= u64::from(tokens[order]).wrapping_mul(layout.multipliers[order]);
        }
        let start = (ngram - 2) * layout.heads_per_ngram;
        for head_offset in 0..layout.heads_per_ngram {
            let head = start + head_offset;
            let size = layout.head_vocab_sizes[head];
            if size == 0 {
                return Err(PleError::InvalidLayout);
            }
            output[head] = layout.head_offsets[head]
                .checked_add(mixed % size)
                .ok_or(PleError::InvalidLayout)?;
        }
    }
    Ok(())
}

/// Production Qwen4 PLE rows (16 heads, two- and three-token hashes).
pub fn ple_rows(history: &History, token: TokenId) -> [u64; 16] {
    let tokens = [token.value(), history.previous(0), history.previous(1)];
    let mut output = [0_u64; 16];
    for ngram in 2..=PRODUCTION_NGRAM_SIZE {
        let mut mixed = 0_u64;
        for order in 0..ngram {
            mixed ^= u64::from(tokens[order]).wrapping_mul(PRODUCTION_MULTIPLIERS[order]);
        }
        let start = (ngram - 2) * PRODUCTION_HEADS_PER_NGRAM;
        for head_offset in 0..PRODUCTION_HEADS_PER_NGRAM {
            let head = start + head_offset;
            output[head] = PRODUCTION_HEAD_OFFSETS[head] + mixed % PRODUCTION_HEAD_SIZES[head];
        }
    }
    output
}

/// Order-parameterized PLE rows for fixture and custom layouts.
pub fn ple_rows_with_layout(
    history: &History,
    token: TokenId,
    layout: &PleLayout,
) -> Result<Vec<u64>, PleError> {
    let mut output = vec![0_u64; layout.ngram_heads];
    hash_rows(history, token, layout, &mut output)?;
    Ok(output)
}

/// Packed BF16 row source for PLE embedding rows.
pub trait PleRowSource: Send {
    fn read_row(&mut self, row: u64, destination: &mut [f32]) -> Result<(), PleError>;
}

/// Four-stream hidden activations for a chunk of tokens.
pub struct Streams {
    token_ids: Vec<u32>,
    width: usize,
    values: Vec<f32>,
}

impl Streams {
    pub fn new(token_ids: Vec<u32>, width: usize, values: Vec<f32>) -> Result<Self, PleError> {
        if width == 0 || values.len() != token_ids.len().saturating_mul(width) {
            return Err(PleError::InvalidStreams);
        }
        Ok(Self {
            token_ids,
            width,
            values,
        })
    }

    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn len(&self) -> usize {
        self.token_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.token_ids.is_empty()
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }
}

/// Small projection/norm/convolution weights for one PLE layer.
pub struct PleWeights {
    key_proj: Vec<f32>,
    value_proj: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

impl PleWeights {
    pub fn new(
        key_proj: Vec<f32>,
        value_proj: Vec<f32>,
        norm_key: Vec<f32>,
        norm_query: Vec<f32>,
        norm_conv: Vec<f32>,
        conv1d: Vec<f32>,
    ) -> Self {
        Self {
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
        }
    }
}

/// State and weights owned by one PLE layer.
pub struct PleState<'a> {
    layout: PleLayout,
    weights: PleWeights,
    rows: Option<&'a mut dyn PleRowSource>,
    history: History,
    conv_buffer: Vec<f32>,
    hc_count: usize,
    hidden: usize,
    head_dim: usize,
    conv_kernel: usize,
    epsilon: f32,
    scratch_embedding: Vec<f32>,
    scratch_key: Vec<f32>,
    scratch_value: Vec<f32>,
    scratch_key_normed: Vec<f32>,
    scratch_query_normed: Vec<f32>,
    scratch_gated: Vec<f32>,
    scratch_normalized_gated: Vec<f32>,
    scratch_convolved: Vec<f32>,
    row_ids: Vec<u64>,
}

impl<'a> PleState<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layout: PleLayout,
        weights: PleWeights,
        rows: &'a mut dyn PleRowSource,
        hc_count: usize,
        hidden: usize,
        ple_embed_dim: usize,
        head_dim: usize,
        conv_kernel: usize,
        eos: TokenId,
        epsilon: f32,
    ) -> Result<Self, PleError> {
        Self::build(
            layout,
            weights,
            Some(rows),
            hc_count,
            hidden,
            ple_embed_dim,
            head_dim,
            conv_kernel,
            eos,
            epsilon,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn without_rows(
        layout: PleLayout,
        weights: PleWeights,
        hc_count: usize,
        hidden: usize,
        ple_embed_dim: usize,
        head_dim: usize,
        conv_kernel: usize,
        eos: TokenId,
        epsilon: f32,
    ) -> Result<Self, PleError> {
        Self::build(
            layout,
            weights,
            None,
            hc_count,
            hidden,
            ple_embed_dim,
            head_dim,
            conv_kernel,
            eos,
            epsilon,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        layout: PleLayout,
        weights: PleWeights,
        rows: Option<&'a mut dyn PleRowSource>,
        hc_count: usize,
        hidden: usize,
        ple_embed_dim: usize,
        head_dim: usize,
        conv_kernel: usize,
        eos: TokenId,
        epsilon: f32,
    ) -> Result<Self, PleError> {
        if hc_count == 0
            || hidden == 0
            || ple_embed_dim == 0
            || head_dim == 0
            || conv_kernel < 2
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(PleError::InvalidDimensions);
        }
        if u64::from(eos.value()) >= layout.vocab_size {
            return Err(PleError::InvalidLayout);
        }
        let hc_hidden = hc_count
            .checked_mul(hidden)
            .ok_or(PleError::InvalidDimensions)?;
        if layout.ngram_heads().checked_mul(head_dim) != Some(ple_embed_dim) {
            return Err(PleError::InvalidDimensions);
        }
        if weights.key_proj.len()
            != hc_hidden
                .checked_mul(ple_embed_dim)
                .ok_or(PleError::InvalidWeights)?
            || weights.value_proj.len()
                != hidden
                    .checked_mul(ple_embed_dim)
                    .ok_or(PleError::InvalidWeights)?
            || weights.norm_key.len() != hc_hidden
            || weights.norm_query.len() != hc_hidden
            || weights.norm_conv.len() != hc_hidden
            || weights.conv1d.len()
                != hc_hidden
                    .checked_mul(conv_kernel)
                    .ok_or(PleError::InvalidWeights)?
            || !finite(&weights.key_proj)
            || !finite(&weights.value_proj)
            || !finite(&weights.norm_key)
            || !finite(&weights.norm_query)
            || !finite(&weights.norm_conv)
            || !finite(&weights.conv1d)
        {
            return Err(PleError::InvalidWeights);
        }
        let dilation = layout.ngram_size();
        let buffer_rows = (conv_kernel - 1)
            .checked_mul(dilation)
            .ok_or(PleError::InvalidDimensions)?;
        let buffer_len = buffer_rows
            .checked_mul(hc_hidden)
            .ok_or(PleError::InvalidDimensions)?;
        let ngram_heads = layout.ngram_heads();
        Ok(Self {
            layout,
            weights,
            rows,
            history: History::new(eos),
            conv_buffer: vec![0.0_f32; buffer_len],
            hc_count,
            hidden,
            head_dim,
            conv_kernel,
            epsilon,
            scratch_embedding: vec![0.0_f32; ple_embed_dim],
            scratch_key: vec![0.0_f32; hc_hidden],
            scratch_value: vec![0.0_f32; hidden],
            scratch_key_normed: vec![0.0_f32; hc_hidden],
            scratch_query_normed: vec![0.0_f32; hc_hidden],
            scratch_gated: vec![0.0_f32; hc_hidden],
            scratch_normalized_gated: vec![0.0_f32; hc_hidden],
            scratch_convolved: vec![0.0_f32; hc_hidden],
            row_ids: vec![0_u64; ngram_heads],
        })
    }

    pub fn layout(&self) -> &PleLayout {
        &self.layout
    }

    pub fn history(&self) -> &History {
        &self.history
    }

    pub fn conv_buffer(&self) -> &[f32] {
        &self.conv_buffer
    }

    pub fn hc_count(&self) -> usize {
        self.hc_count
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn reset(&mut self) {
        let eos = self.history.eos;
        self.history = History::new(TokenId::new(eos));
        self.conv_buffer.fill(0.0);
    }

    pub fn snapshot(&self) -> PleStateSnapshot {
        let mut conv_buffer = Vec::with_capacity(self.conv_buffer.len());
        conv_buffer.extend_from_slice(&self.conv_buffer);
        PleStateSnapshot {
            eos: self.history.eos,
            recent: self.history.recent,
            len: self.history.len,
            conv_buffer,
        }
    }

    pub fn validate_snapshot(&self, snapshot: &PleStateSnapshot) -> Result<(), PleError> {
        if snapshot.eos != self.history.eos
            || u64::from(snapshot.eos) >= self.layout.vocab_size
            || snapshot
                .recent
                .iter()
                .any(|value| u64::from(*value) >= self.layout.vocab_size)
            || snapshot.len > 2
            || snapshot.conv_buffer.len() != self.conv_buffer.len()
            || !finite(&snapshot.conv_buffer)
        {
            return Err(PleError::InvalidDimensions);
        }
        Ok(())
    }

    pub fn restore(&mut self, snapshot: &PleStateSnapshot) -> Result<(), PleError> {
        self.validate_snapshot(snapshot)?;
        self.history.recent = snapshot.recent;
        self.history.len = snapshot.len;
        self.conv_buffer.copy_from_slice(&snapshot.conv_buffer);
        Ok(())
    }
}

/// Persistent PLE history and convolution state without the row reader.
pub struct PleStateSnapshot {
    pub(crate) eos: u32,
    pub(crate) recent: [u32; 2],
    pub(crate) len: usize,
    pub(crate) conv_buffer: Vec<f32>,
}

fn rms_norm_bf16(input: &[f32], weight: &[f32], epsilon: f32, groups: usize, output: &mut [f32]) {
    let group_size = input.len() / groups;
    for group in 0..groups {
        let start = group * group_size;
        let mut variance = 0.0_f32;
        for index in 0..group_size {
            let value = input[start + index];
            variance += value * value;
        }
        variance /= group_size as f32;
        let inverse = 1.0 / sqrt_f32(variance + epsilon);
        for index in 0..group_size {
            let position = start + index;
            let scale = 1.0 + weight[position];
            output[position] = bf16_round((input[position] * inverse) * scale);
        }
    }
}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn inject<'a, 's, 'b>(
    streams: &mut Streams,
    state: &'s mut PleState<'a>,
    external_rows: Option<&'b mut dyn PleRowSource>,
) -> Result<(), PleError>
where
    'a: 'b,
    's: 'b,
{
    let PleState {
        layout,
        weights,
        rows,
        history,
        conv_buffer,
        hc_count,
        hidden,
        head_dim,
        conv_kernel,
        epsilon,
        scratch_embedding,
        scratch_key,
        scratch_value,
        scratch_key_normed,
        scratch_query_normed,
        scratch_gated,
        scratch_normalized_gated,
        scratch_convolved,
        row_ids,
        ..
    } = state;
    let rows: &'b mut dyn PleRowSource = match external_rows {
        Some(rows) => rows,
        None => match rows.as_deref_mut() {
            Some(rows) => rows,
            None => return Err(PleError::RowSource),
        },
    };
    let hc_count = *hc_count;
    let hidden = *hidden;
    let head_dim = *head_dim;
    let conv_kernel = *conv_kernel;
    let epsilon = *epsilon;
    let hc_hidden = hc_count * hidden;
    if streams.width() != hc_hidden || streams.token_ids().is_empty() {
        return Err(PleError::InvalidStreams);
    }
    if !finite(streams.values()) {
        return Err(PleError::NonFinite);
    }
    if streams
        .token_ids()
        .iter()
        .any(|token| u64::from(*token) >= layout.vocab_size)
    {
        return Err(PleError::InvalidStreams);
    }
    let token_count = streams.token_ids().len();
    let buffer_rows = (conv_kernel - 1) * layout.ngram_size();
    for token_index in 0..token_count {
        let token_value = streams.token_ids()[token_index];
        let token = TokenId::new(token_value);
        hash_rows(history, token, layout, row_ids)?;
        for (head, row) in row_ids.iter().enumerate() {
            let start = head * head_dim;
            rows.read_row(*row, &mut scratch_embedding[start..start + head_dim])?;
        }
        if !finite(scratch_embedding) {
            return Err(PleError::NonFinite);
        }
        linear_bf16(&weights.key_proj, scratch_key, scratch_embedding);
        linear_bf16(&weights.value_proj, scratch_value, scratch_embedding);
        let stream_start = token_index * hc_hidden;
        let stream_end = stream_start + hc_hidden;
        rms_norm_bf16(
            &streams.values()[stream_start..stream_end],
            &weights.norm_query,
            epsilon,
            hc_count,
            scratch_query_normed,
        );
        rms_norm_bf16(
            scratch_key,
            &weights.norm_key,
            epsilon,
            hc_count,
            scratch_key_normed,
        );
        for stream in 0..hc_count {
            let mut dot = 0.0_f32;
            for index in 0..hidden {
                let offset = stream * hidden + index;
                let product = bf16_round(scratch_key_normed[offset] * scratch_query_normed[offset]);
                dot += product;
            }
            let dot = bf16_round(dot / sqrt_f32(hidden as f32));
            let sign = if dot == 0.0 {
                0.0
            } else if dot > 0.0 {
                1.0
            } else {
                -1.0
            };
            let absolute = dot.abs();
            let bounded = if absolute > 1e-6 { absolute } else { 1e-6 };
            let gate = bf16_round(sqrt_f32(bf16_round(bounded)) * sign);
            let scale = bf16_round(sigmoid_f32(gate));
            for (index, value_value) in scratch_value.iter().enumerate() {
                let offset = stream * hidden + index;
                scratch_gated[offset] = bf16_round(scale * value_value);
            }
        }
        rms_norm_bf16(
            scratch_gated,
            &weights.norm_conv,
            epsilon,
            hc_count,
            scratch_normalized_gated,
        );
        let dilation = layout.ngram_size();
        scratch_convolved.fill(0.0);
        for channel in 0..hc_hidden {
            let mut total = 0.0_f32;
            for lag in 0..conv_kernel {
                let back = lag * dilation;
                let source = if back == 0 {
                    &*scratch_normalized_gated
                } else if back <= buffer_rows {
                    let index = buffer_rows - back;
                    let start = index * hc_hidden;
                    &conv_buffer[start..start + hc_hidden]
                } else {
                    continue;
                };
                let coefficient = weights.conv1d[channel * conv_kernel + (conv_kernel - 1 - lag)];
                total += coefficient * source[channel];
            }
            let activated = silu_f32(bf16_round(total));
            scratch_convolved[channel] = bf16_round(activated);
        }
        for channel in 0..hc_hidden {
            let ple_value = bf16_round(scratch_gated[channel] + scratch_convolved[channel]);
            let position = stream_start + channel;
            let hidden_value = bf16_round(streams.values()[position] + ple_value);
            streams.values_mut()[position] = hidden_value;
        }
        if buffer_rows > 0 {
            conv_buffer.copy_within(hc_hidden.., 0);
            let start = conv_buffer.len() - hc_hidden;
            conv_buffer[start..].copy_from_slice(scratch_normalized_gated);
        }
        history.push(TokenId::new(token_value));
    }
    Ok(())
}

/// Inject PLE into four hidden streams for every token in the chunk.
pub fn inject_ple(streams: &mut Streams, state: &mut PleState<'_>) -> Result<(), PleError> {
    inject(streams, state, None)
}

/// Inject PLE using an explicit row reader while keeping state weights and
/// persistent history/convolution state in the state object.
pub fn inject_ple_with_rows(
    streams: &mut Streams,
    state: &mut PleState<'_>,
    rows: &mut dyn PleRowSource,
) -> Result<(), PleError> {
    inject(streams, state, Some(rows))
}

/// Decode one packed BF16 embedding row.
pub fn decode_bf16_row(bytes: &[u8], output: &mut [f32]) -> Result<(), PleError> {
    if bytes.len() != output.len() * 2 {
        return Err(PleError::RowSource);
    }
    for (index, value) in output.iter_mut().enumerate() {
        let bits = u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]);
        *value = bf16_to_f32(bits);
    }
    Ok(())
}

/// Convert f32 values to BF16 bytes for fixture/test sources.
pub fn encode_bf16_row(values: &[f32], bytes: &mut [u8]) -> Result<(), PleError> {
    if bytes.len() != values.len() * 2 {
        return Err(PleError::InvalidDimensions);
    }
    for value in values {
        if !value.is_finite() {
            return Err(PleError::NonFinite);
        }
        let bits = f32_to_bf16(*value);
        if !bf16_to_f32(bits).is_finite() {
            return Err(PleError::NonFinite);
        }
    }
    for (index, value) in values.iter().enumerate() {
        let bits = f32_to_bf16(*value);
        bytes[index * 2..index * 2 + 2].copy_from_slice(&bits.to_le_bytes());
    }
    Ok(())
}
