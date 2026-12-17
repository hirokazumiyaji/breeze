//! Qwen4 forward composition and checkpointed serial transitions.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use breeze_core::budget::{Bytes, MemoryPlan};
use breeze_core::lifetime::{ArenaError, ArenaPlan, Interval, layout};
use breeze_core::quant::bf16_to_f32;

use super::config::Qwen4Config;
use super::gdn::{GdnError, GdnGate, GdnShape, GdnState, GdnWeights, gdn};
use super::math::linear_bf16;
use super::moe::{Experts, MoeError, moe, route_token};
use super::ple::{
    PleError, PleLayout, PleRowSource, PleState, PleStateSnapshot, PleWeights, Streams, TokenId,
    inject_ple_with_rows, ple_rows_with_layout,
};
use super::qsa::{QsaError, QsaShape, QsaState, QsaWeights, qsa};
use super::streams::{Mixer, StreamError, try_mix};
use super::weights::ValidatedIndex;
use crate::{Architecture, Checkpoint, Logits, Model, ModelError, WeightSource};

/// Extra configuration values not stored by the metadata-only Qwen4Config.
pub struct ModelOptions {
    pub eos_token_id: u32,
    pub epsilon: f32,
    pub rope_theta: f64,
    pub rotary_dim: usize,
    pub sigmoid_output_gate: bool,
    pub max_positions: usize,
    pub normalize_topk: bool,
    pub ple_seed: u64,
}

impl ModelOptions {
    pub fn tiny() -> Self {
        Self {
            eos_token_id: 1,
            epsilon: 1e-6,
            rope_theta: 10_000_000.0,
            rotary_dim: 4,
            sigmoid_output_gate: true,
            max_positions: 8192,
            normalize_topk: true,
            ple_seed: 1234,
        }
    }
}

/// Scratch intervals used by one top-level forward pass of `tokens` tokens.
///
/// The persistent four-stream residual is bound separately and is not part of
/// this scratch plan. IDs are stable: `2*layer` is that layer's attention output
/// (first producer through residual-merge consumer), `2*layer + 1` is its
/// MoE/MLP output, `2*layers` is the final mixer output (through the logits
/// step), and `2*layers + 1` is the logits row. Output lifetimes are disjoint
/// across layers, so the arena can alias them while keeping final output and
/// logits separate.
pub fn model_scratch_intervals(
    layers: usize,
    hidden: usize,
    vocab: usize,
    tokens: usize,
    alignment: Bytes,
) -> Result<Vec<Interval>, ArenaError> {
    if layers == 0 || hidden == 0 || vocab == 0 || tokens == 0 {
        return Err(ArenaError::InvalidInterval);
    }
    fn bytes(value: usize, factor: usize) -> Result<u64, ArenaError> {
        let value = u64::try_from(value).map_err(|_| ArenaError::Overflow)?;
        let factor = u64::try_from(factor).map_err(|_| ArenaError::Overflow)?;
        value.checked_mul(factor).ok_or(ArenaError::Overflow)
    }
    let hidden_bytes = bytes(hidden, tokens)?
        .checked_mul(4)
        .ok_or(ArenaError::Overflow)?;
    let vocab_bytes = bytes(vocab, 4)?;
    let mut intervals = Vec::with_capacity(2 * layers + 2);
    for layer in 0..layers {
        let layer_use = u64::try_from(layer)
            .map_err(|_| ArenaError::Overflow)?
            .checked_mul(4)
            .ok_or(ArenaError::Overflow)?;
        let attention_use = layer_use.checked_add(1).ok_or(ArenaError::Overflow)?;
        let attention_last = layer_use.checked_add(2).ok_or(ArenaError::Overflow)?;
        let mlp_use = layer_use.checked_add(3).ok_or(ArenaError::Overflow)?;
        let mlp_last = layer_use.checked_add(4).ok_or(ArenaError::Overflow)?;
        let attention_id = u64::try_from(2 * layer).map_err(|_| ArenaError::Overflow)?;
        let mlp_id = u64::try_from(2 * layer + 1).map_err(|_| ArenaError::Overflow)?;
        intervals.push(Interval::new(
            attention_id,
            attention_use,
            attention_last,
            Bytes::new(hidden_bytes),
            Bytes::new(alignment.as_u64()),
        )?);
        intervals.push(Interval::new(
            mlp_id,
            mlp_use,
            mlp_last,
            Bytes::new(hidden_bytes),
            Bytes::new(alignment.as_u64()),
        )?);
    }
    let final_use = u64::try_from(layers)
        .map_err(|_| ArenaError::Overflow)?
        .checked_mul(4)
        .and_then(|value| value.checked_add(5))
        .ok_or(ArenaError::Overflow)?;
    let logits_use = final_use.checked_add(1).ok_or(ArenaError::Overflow)?;
    let final_id = u64::try_from(2 * layers).map_err(|_| ArenaError::Overflow)?;
    let logits_id = u64::try_from(2 * layers + 1).map_err(|_| ArenaError::Overflow)?;
    intervals.push(Interval::new(
        final_id,
        final_use,
        logits_use,
        Bytes::new(hidden_bytes),
        Bytes::new(alignment.as_u64()),
    )?);
    intervals.push(Interval::new(
        logits_id,
        logits_use,
        logits_use,
        Bytes::new(vocab_bytes),
        Bytes::new(alignment.as_u64()),
    )?);
    Ok(intervals)
}

/// Precreated CPU scratch storage bound to one immutable arena plan.
pub struct ScratchStorage {
    plan: ArenaPlan,
    storage: Vec<u8>,
}

impl ScratchStorage {
    /// Reserve the complete arena storage once from a layout plan.
    pub fn new(plan: ArenaPlan) -> Result<Self, ModelError> {
        let total =
            usize::try_from(plan.total_bytes().as_u64()).map_err(|_| ModelError::InvalidInput)?;
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(total)
            .map_err(|_| ModelError::InvalidInput)?;
        storage.resize(total, 0);
        Ok(Self { plan, storage })
    }

    pub const fn plan(&self) -> &ArenaPlan {
        &self.plan
    }

    pub fn len(&self) -> usize {
        self.storage.len()
    }

    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }

    fn range(&self, id: u64) -> Option<(usize, usize)> {
        let (offset, size) = self.plan.range(id)?;
        let start = usize::try_from(offset.as_u64()).ok()?;
        let len = usize::try_from(size.as_u64()).ok()?;
        let end = start.checked_add(len)?;
        if end <= self.storage.len() {
            Some((start, end))
        } else {
            None
        }
    }

    pub fn slice(&self, id: u64) -> Option<&[u8]> {
        let (start, end) = self.range(id)?;
        Some(&self.storage[start..end])
    }

    pub fn slice_mut(&mut self, id: u64) -> Option<&mut [u8]> {
        let (start, end) = self.range(id)?;
        Some(&mut self.storage[start..end])
    }

    pub fn write(&mut self, id: u64, data: &[u8]) -> Result<(), ModelError> {
        let slice = self.slice_mut(id).ok_or(ModelError::InvalidState)?;
        if data.len() > slice.len() {
            return Err(ModelError::InvalidInput);
        }
        slice[..data.len()].copy_from_slice(data);
        Ok(())
    }

    pub fn read(&self, id: u64) -> Result<&[u8], ModelError> {
        self.slice(id).ok_or(ModelError::InvalidState)
    }
}

/// Qwen4 architecture factory holding host-supplied semantic options.
pub struct Qwen4Architecture {
    options: ModelOptions,
}

impl Qwen4Architecture {
    pub fn new(options: ModelOptions) -> Self {
        Self { options }
    }
}

impl Architecture for Qwen4Architecture {
    type Engine = Qwen4Model;

    fn load(
        &mut self,
        index: ValidatedIndex,
        plan: MemoryPlan,
        source: &mut dyn WeightSource,
    ) -> Result<Self::Engine, ModelError> {
        let mut reader = IndexReader {
            index: &index,
            source,
        };
        load_qwen4_reader(index.config(), &self.options, &mut reader, Some(plan))
    }
}

struct PleRuntime {
    state: PleState<'static>,
    embedding: Vec<f32>,
    rows: usize,
    head_dim: usize,
}

struct EmbeddingRows<'a> {
    table: &'a [f32],
    rows: usize,
    head_dim: usize,
}

impl PleRowSource for EmbeddingRows<'_> {
    fn read_row(&mut self, row: u64, destination: &mut [f32]) -> Result<(), PleError> {
        let row = usize::try_from(row).map_err(|_| PleError::RowOutOfRange)?;
        if row >= self.rows || destination.len() != self.head_dim {
            return Err(PleError::RowOutOfRange);
        }
        let start = row * self.head_dim;
        destination.copy_from_slice(&self.table[start..start + self.head_dim]);
        Ok(())
    }
}

enum AttentionRuntime {
    Gdn(alloc::boxed::Box<GdnState>),
    Qsa(alloc::boxed::Box<QsaState>),
}

struct LayerRuntime {
    ple: Option<PleRuntime>,
    attn_mixer: Mixer,
    attention: AttentionRuntime,
    mlp_mixer: Mixer,
    experts: Experts,
}

struct ParsedLayerState {
    ple: Option<PleStateSnapshot>,
    attention: Vec<u8>,
}

/// Complete serial state returned by model transitions.
pub struct Qwen4State {
    cursor: usize,
    stamp: u64,
    valid: bool,
}

impl Qwen4State {
    pub fn cursor(&self) -> usize {
        self.cursor
    }
}

/// Selection trace for one layer at one position.
pub struct LayerTrace {
    pub ple_rows: Vec<u64>,
    pub attention_groups: Vec<usize>,
    pub attention_positions: Vec<usize>,
    pub moe_experts: Vec<usize>,
    pub moe_weights: Vec<f32>,
}

/// Logits and layer selections for one candidate position.
pub struct PositionTrace {
    pub logits: Logits,
    pub layers: Vec<LayerTrace>,
}

/// Loaded Qwen4 model with runtime layer weights and states.
pub struct Qwen4Model {
    layers: Vec<LayerRuntime>,
    embedding: Vec<f32>,
    lm_head: Vec<f32>,
    final_mixer: Mixer,
    vocab: usize,
    hidden: usize,
    hc_count: usize,
    hc_hidden: usize,
    max_positions: usize,
    fingerprint: u64,
    active_stamp: u64,
    next_stamp: u64,
    plan: Option<MemoryPlan>,
}

fn hash_u64(mut hash: u64, value: u64) -> u64 {
    for byte in value.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

fn map_ple(error: PleError) -> ModelError {
    match error {
        PleError::NonFinite => ModelError::NonFinite,
        _ => ModelError::InvalidWeights,
    }
}

fn map_gdn(error: GdnError) -> ModelError {
    match error {
        GdnError::NonFinite => ModelError::NonFinite,
        GdnError::InvalidActivations => ModelError::InvalidActivations,
        _ => ModelError::InvalidState,
    }
}

fn map_qsa(error: QsaError) -> ModelError {
    match error {
        QsaError::NonFinite => ModelError::NonFinite,
        QsaError::InvalidActivations => ModelError::InvalidActivations,
        QsaError::InvalidCursor => ModelError::ContextOverflow,
        _ => ModelError::InvalidState,
    }
}

fn map_moe(error: MoeError) -> ModelError {
    match error {
        MoeError::NonFinite => ModelError::NonFinite,
        MoeError::InvalidActivations => ModelError::InvalidActivations,
        _ => ModelError::InvalidState,
    }
}

fn map_arena(error: ArenaError) -> ModelError {
    match error {
        ArenaError::InvalidInterval | ArenaError::InvalidAlignment => ModelError::InvalidInput,
        ArenaError::DuplicateId | ArenaError::TooManyIntervals => ModelError::Unsupported,
        ArenaError::CapacityExceeded | ArenaError::Overflow => ModelError::ContextOverflow,
    }
}

fn map_stream(error: StreamError) -> ModelError {
    match error {
        StreamError::NonFinite => ModelError::NonFinite,
        StreamError::InvalidStreams | StreamError::InvalidLayerOutput => {
            ModelError::InvalidActivations
        }
        _ => ModelError::InvalidState,
    }
}

/// Decoded logical tensor reader used by the forward loader.
pub trait TensorReader {
    fn read_tensor(&mut self, name: &str) -> Result<Vec<f32>, ModelError>;

    fn artifact_tag(&self) -> u64 {
        0x534f55524345_u64
    }
}

struct IndexReader<'a> {
    index: &'a ValidatedIndex,
    source: &'a mut dyn WeightSource,
}

impl TensorReader for IndexReader<'_> {
    fn read_tensor(&mut self, name: &str) -> Result<Vec<f32>, ModelError> {
        let tensor = self
            .index
            .tensor_by_name(name)
            .ok_or(ModelError::MissingTensor)?;
        if tensor.encoding().dtype_name() != "BF16" {
            return Err(ModelError::InvalidTensor);
        }
        let bytes = self.source.read_tensor(tensor)?;
        if bytes.len() % 2 != 0 {
            return Err(ModelError::InvalidTensor);
        }
        let mut values = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            let value = bf16_to_f32(bits);
            if !value.is_finite() {
                return Err(ModelError::NonFinite);
            }
            values.push(value);
        }
        Ok(values)
    }
}

fn tensor_name(prefix: &str, suffix: &str) -> String {
    format!("{prefix}.{suffix}")
}

struct HashingReader<'a> {
    inner: &'a mut dyn TensorReader,
    hash: u64,
}

impl TensorReader for HashingReader<'_> {
    fn read_tensor(&mut self, name: &str) -> Result<Vec<f32>, ModelError> {
        let values = self.inner.read_tensor(name)?;
        let mut hash = self.hash;
        for byte in name.bytes() {
            hash = hash_u64(hash, u64::from(byte));
        }
        for value in &values {
            hash = hash_u64(hash, u64::from(value.to_bits()));
        }
        self.hash = hash;
        Ok(values)
    }
}

fn load_qwen4_reader(
    config: &Qwen4Config,
    options: &ModelOptions,
    reader: &mut dyn TensorReader,
    plan: Option<MemoryPlan>,
) -> Result<Qwen4Model, ModelError> {
    if config.split_ngram_parts() != 1 {
        return Err(ModelError::Unsupported);
    }
    let vocab = usize::try_from(config.vocab_size()).map_err(|_| ModelError::InvalidInput)?;
    let hidden = usize::try_from(config.hidden_size()).map_err(|_| ModelError::InvalidInput)?;
    let hc_count = usize::try_from(config.hc_count()).map_err(|_| ModelError::InvalidInput)?;
    let lowrank = usize::try_from(config.hc_lowrank()).map_err(|_| ModelError::InvalidInput)?;
    let layer_count = usize::from(config.num_hidden_layers());
    let epsilon = options.epsilon;
    if options.eos_token_id as usize >= vocab
        || !epsilon.is_finite()
        || epsilon <= 0.0
        || !options.rope_theta.is_finite()
        || options.rope_theta <= 0.0
        || options.rotary_dim == 0
        || options.rotary_dim % 2 != 0
        || options.max_positions == 0
    {
        return Err(ModelError::InvalidInput);
    }
    let hc_hidden = hc_count
        .checked_mul(hidden)
        .ok_or(ModelError::InvalidInput)?;
    let mut initial_hash = 0xcbf2_9ce4_8422_2325_u64;
    initial_hash = hash_u64(initial_hash, reader.artifact_tag());
    for value in [
        vocab as u64,
        hidden as u64,
        hc_count as u64,
        lowrank as u64,
        layer_count as u64,
        options.max_positions as u64,
        options.eos_token_id as u64,
        u64::from(options.epsilon.to_bits()),
        options.rope_theta.to_bits(),
        options.rotary_dim as u64,
        options.sigmoid_output_gate as u64,
        options.normalize_topk as u64,
        options.ple_seed,
        config.head_dim(),
        config.num_attention_heads(),
        config.num_key_value_heads(),
        config.linear_num_key_heads(),
        config.linear_num_value_heads(),
        config.linear_key_head_dim(),
        config.linear_value_head_dim(),
        config.linear_conv_kernel_dim(),
        config.num_experts(),
        config.num_experts_per_tok(),
        config.moe_intermediate_size(),
        config.shared_expert_intermediate_size(),
        config.indexer_n_heads(),
        config.indexer_kv_heads(),
        config.indexer_head_dim(),
        config.indexer_budget(),
        config.indexer_compress_ratio(),
        config.ple_embed_dim(),
        config.ple_conv_kernel_size(),
        config.ngram_size(),
        config.heads_per_ngram(),
        config.ngram_vocab_size_base(),
        config.make_ngram_vocab_size_divisible_by(),
        config.split_ngram_parts(),
    ] {
        initial_hash = hash_u64(initial_hash, value);
    }
    for layer_index in 0..layer_count {
        let index = config
            .ple_layer_indices()
            .iter()
            .position(|value| *value == layer_index as u16)
            .map(|value| value as u64 + 1)
            .unwrap_or(0);
        initial_hash = hash_u64(initial_hash, index);
    }
    let mut hashing = HashingReader {
        inner: reader,
        hash: initial_hash,
    };
    let reader: &mut dyn TensorReader = &mut hashing;
    let embedding = reader.read_tensor("model.embed_tokens.weight")?;
    if embedding.len() != vocab.checked_mul(hidden).ok_or(ModelError::InvalidInput)? {
        return Err(ModelError::InvalidWeights);
    }
    if !embedding.iter().all(|value| value.is_finite()) {
        return Err(ModelError::NonFinite);
    }
    let lm_head = reader.read_tensor("lm_head.weight")?;
    if lm_head.len() != vocab.checked_mul(hidden).ok_or(ModelError::InvalidInput)? {
        return Err(ModelError::InvalidWeights);
    }
    if !lm_head.iter().all(|value| value.is_finite()) {
        return Err(ModelError::NonFinite);
    }
    let final_norm = reader.read_tensor("model.hyper_connection_mixer.hc_norm.weight")?;
    let final_down =
        reader.read_tensor("model.hyper_connection_mixer.input_mix_weight_down.weight")?;
    let final_up = reader.read_tensor("model.hyper_connection_mixer.input_mix_weight_up.weight")?;
    let final_mixer = Mixer::new(
        hc_count, hidden, lowrank, final_norm, final_down, final_up, None, epsilon,
    )
    .map_err(map_stream)?;
    let mut layers = Vec::with_capacity(layer_count);
    let ple_indices = config.ple_layer_indices();
    let ngram_size = usize::try_from(config.ngram_size()).map_err(|_| ModelError::InvalidInput)?;
    let heads_per_ngram =
        usize::try_from(config.heads_per_ngram()).map_err(|_| ModelError::InvalidInput)?;
    let ple_embed_dim =
        usize::try_from(config.ple_embed_dim()).map_err(|_| ModelError::InvalidInput)?;
    let ngram_heads = (ngram_size - 1)
        .checked_mul(heads_per_ngram)
        .ok_or(ModelError::InvalidInput)?;
    if ngram_heads == 0 || ple_embed_dim % ngram_heads != 0 {
        return Err(ModelError::InvalidWeights);
    }
    let ple_head_dim = ple_embed_dim / ngram_heads;
    for layer_index in 0..layer_count {
        let prefix = format!("model.layers.{layer_index}");
        let layer_type = config
            .layer_types()
            .get(layer_index)
            .ok_or(ModelError::InvalidWeights)?;
        let ple = if ple_indices.contains(&(layer_index as u16)) {
            let ple_slot = ple_indices
                .iter()
                .position(|index| *index == layer_index as u16)
                .ok_or(ModelError::InvalidWeights)?;
            let layout = PleLayout::build(
                config.vocab_size(),
                ngram_size,
                heads_per_ngram,
                config.ngram_vocab_size_base(),
                config.make_ngram_vocab_size_divisible_by(),
                ple_slot as u32,
                options.ple_seed,
            )
            .map_err(map_ple)?;
            let ple_prefix = tensor_name(&prefix, "ple");
            let key_proj = reader.read_tensor(&tensor_name(&ple_prefix, "key_proj.weight"))?;
            let value_proj = reader.read_tensor(&tensor_name(&ple_prefix, "value_proj.weight"))?;
            let norm_key = reader.read_tensor(&tensor_name(&ple_prefix, "norm_key.weight"))?;
            let norm_query = reader.read_tensor(&tensor_name(&ple_prefix, "norm_query.weight"))?;
            let norm_conv = reader.read_tensor(&tensor_name(&ple_prefix, "norm_conv.weight"))?;
            let conv1d = reader.read_tensor(&tensor_name(&ple_prefix, "conv1d.weight"))?;
            let ple_embedding = reader.read_tensor(&tensor_name(
                &ple_prefix,
                "ple_embedding.ngram_embedding.weight",
            ))?;
            let rows = usize::try_from(layout.padded_vocab_size())
                .map_err(|_| ModelError::InvalidWeights)?;
            if ple_embedding.len()
                != rows
                    .checked_mul(ple_head_dim)
                    .ok_or(ModelError::InvalidWeights)?
            {
                return Err(ModelError::InvalidWeights);
            }
            if !ple_embedding.iter().all(|value| value.is_finite()) {
                return Err(ModelError::NonFinite);
            }
            let weights = PleWeights::new(
                key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d,
            );
            let state = PleState::without_rows(
                layout,
                weights,
                hc_count,
                hidden,
                ple_embed_dim,
                ple_head_dim,
                usize::try_from(config.ple_conv_kernel_size())
                    .map_err(|_| ModelError::InvalidWeights)?,
                TokenId::new(options.eos_token_id),
                epsilon,
            )
            .map_err(map_ple)?;
            Some(PleRuntime {
                state,
                embedding: ple_embedding,
                rows,
                head_dim: ple_head_dim,
            })
        } else {
            None
        };
        let attn_prefix = tensor_name(&prefix, "attn_hyper_connection");
        let attn_norm = reader.read_tensor(&tensor_name(&attn_prefix, "hc_norm.weight"))?;
        let attn_down =
            reader.read_tensor(&tensor_name(&attn_prefix, "input_mix_weight_down.weight"))?;
        let attn_up =
            reader.read_tensor(&tensor_name(&attn_prefix, "input_mix_weight_up.weight"))?;
        let attn_inject =
            reader.read_tensor(&tensor_name(&attn_prefix, "block_inject_weight.weight"))?;
        let attn_mixer = Mixer::new(
            hc_count,
            hidden,
            lowrank,
            attn_norm,
            attn_down,
            attn_up,
            Some(attn_inject),
            epsilon,
        )
        .map_err(map_stream)?;
        let attention = match layer_type {
            super::config::LayerType::LinearAttention => {
                let attn = tensor_name(&prefix, "linear_attn");
                let in_proj_qkv = reader.read_tensor(&tensor_name(&attn, "in_proj_qkv.weight"))?;
                let in_proj_z = reader.read_tensor(&tensor_name(&attn, "in_proj_z.weight"))?;
                let in_proj_b = reader.read_tensor(&tensor_name(&attn, "in_proj_b.weight"))?;
                let in_proj_a = reader.read_tensor(&tensor_name(&attn, "in_proj_a.weight"))?;
                let conv1d = reader.read_tensor(&tensor_name(&attn, "conv1d.weight"))?;
                let a_log = reader.read_tensor(&tensor_name(&attn, "A_log"))?;
                let dt_bias = reader.read_tensor(&tensor_name(&attn, "dt_bias"))?;
                let norm = reader.read_tensor(&tensor_name(&attn, "norm.weight"))?;
                let out_proj = reader.read_tensor(&tensor_name(&attn, "out_proj.weight"))?;
                let shape = GdnShape {
                    hidden,
                    key_heads: usize::try_from(config.linear_num_key_heads())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    key_head_dim: usize::try_from(config.linear_key_head_dim())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    value_heads: usize::try_from(config.linear_num_value_heads())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    value_head_dim: usize::try_from(config.linear_value_head_dim())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    conv_kernel: usize::try_from(config.linear_conv_kernel_dim())
                        .map_err(|_| ModelError::InvalidWeights)?,
                };
                let gate = if options.sigmoid_output_gate {
                    GdnGate::Sigmoid
                } else {
                    GdnGate::Silu
                };
                let state = GdnState::new(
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
                    shape,
                    gate,
                    epsilon,
                )
                .map_err(map_gdn)?;
                AttentionRuntime::Gdn(alloc::boxed::Box::new(state))
            }
            super::config::LayerType::IndexedAttention => {
                let attn = tensor_name(&prefix, "self_attn");
                let q_proj = reader.read_tensor(&tensor_name(&attn, "q_proj.weight"))?;
                let k_proj = reader.read_tensor(&tensor_name(&attn, "k_proj.weight"))?;
                let v_proj = reader.read_tensor(&tensor_name(&attn, "v_proj.weight"))?;
                let o_proj = reader.read_tensor(&tensor_name(&attn, "o_proj.weight"))?;
                let q_norm = reader.read_tensor(&tensor_name(&attn, "q_norm.weight"))?;
                let k_norm = reader.read_tensor(&tensor_name(&attn, "k_norm.weight"))?;
                let indexer = tensor_name(&attn, "indexer");
                let indexer_qk_proj =
                    reader.read_tensor(&tensor_name(&indexer, "index_qk_proj.weight"))?;
                let indexer_q_norm =
                    reader.read_tensor(&tensor_name(&indexer, "q_layernorm.weight"))?;
                let indexer_k_norm =
                    reader.read_tensor(&tensor_name(&indexer, "k_layernorm.weight"))?;
                let shape = QsaShape {
                    hidden,
                    num_heads: usize::try_from(config.num_attention_heads())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    num_kv_heads: usize::try_from(config.num_key_value_heads())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    head_dim: usize::try_from(config.head_dim())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    rotary_dim: options.rotary_dim,
                    rope_theta: options.rope_theta,
                    indexer_heads: usize::try_from(config.indexer_n_heads())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    indexer_dim: usize::try_from(config.indexer_head_dim())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    indexer_budget: usize::try_from(config.indexer_budget())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    compress_ratio: usize::try_from(config.indexer_compress_ratio())
                        .map_err(|_| ModelError::InvalidWeights)?,
                    max_positions: options.max_positions,
                };
                let state = QsaState::new(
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
                    ),
                    shape,
                    epsilon,
                )
                .map_err(map_qsa)?;
                AttentionRuntime::Qsa(alloc::boxed::Box::new(state))
            }
        };
        let mlp_prefix = tensor_name(&prefix, "mlp_hyper_connection");
        let mlp_norm = reader.read_tensor(&tensor_name(&mlp_prefix, "hc_norm.weight"))?;
        let mlp_down =
            reader.read_tensor(&tensor_name(&mlp_prefix, "input_mix_weight_down.weight"))?;
        let mlp_up = reader.read_tensor(&tensor_name(&mlp_prefix, "input_mix_weight_up.weight"))?;
        let mlp_inject =
            reader.read_tensor(&tensor_name(&mlp_prefix, "block_inject_weight.weight"))?;
        let mlp_mixer = Mixer::new(
            hc_count,
            hidden,
            lowrank,
            mlp_norm,
            mlp_down,
            mlp_up,
            Some(mlp_inject),
            epsilon,
        )
        .map_err(map_stream)?;
        let mlp = tensor_name(&prefix, "mlp");
        let router = reader.read_tensor(&tensor_name(&mlp, "gate.weight"))?;
        let gate_up = reader.read_tensor(&tensor_name(&mlp, "experts.gate_up_proj"))?;
        let down = reader.read_tensor(&tensor_name(&mlp, "experts.down_proj"))?;
        let shared_gate =
            reader.read_tensor(&tensor_name(&mlp, "shared_expert.gate_proj.weight"))?;
        let shared_up = reader.read_tensor(&tensor_name(&mlp, "shared_expert.up_proj.weight"))?;
        let shared_down =
            reader.read_tensor(&tensor_name(&mlp, "shared_expert.down_proj.weight"))?;
        let shared_router = reader.read_tensor(&tensor_name(&mlp, "shared_expert_gate.weight"))?;
        let experts = Experts::new(
            hidden,
            usize::try_from(config.num_experts()).map_err(|_| ModelError::InvalidWeights)?,
            usize::try_from(config.num_experts_per_tok())
                .map_err(|_| ModelError::InvalidWeights)?,
            usize::try_from(config.moe_intermediate_size())
                .map_err(|_| ModelError::InvalidWeights)?,
            usize::try_from(config.shared_expert_intermediate_size())
                .map_err(|_| ModelError::InvalidWeights)?,
            options.normalize_topk,
            router,
            gate_up,
            down,
            shared_gate,
            shared_up,
            shared_down,
            shared_router,
        )
        .map_err(map_moe)?;
        layers.push(LayerRuntime {
            ple,
            attn_mixer,
            attention,
            mlp_mixer,
            experts,
        });
    }
    let fingerprint = hashing.hash;
    Ok(Qwen4Model {
        layers,
        embedding,
        lm_head,
        final_mixer,
        vocab,
        hidden,
        hc_count,
        hc_hidden,
        max_positions: options.max_positions,
        fingerprint,
        active_stamp: 0,
        next_stamp: 1,
        plan,
    })
}

/// Load a Qwen4 model from a validated index and host storage.
pub fn load_qwen4(
    index: &ValidatedIndex,
    options: &ModelOptions,
    source: &mut dyn WeightSource,
) -> Result<Qwen4Model, ModelError> {
    let mut reader = IndexReader { index, source };
    load_qwen4_reader(index.config(), options, &mut reader, None)
}

/// Load a Qwen4 model from a host-provided decoded tensor reader.
pub fn load_qwen4_with_reader(
    config: &Qwen4Config,
    options: &ModelOptions,
    reader: &mut dyn TensorReader,
) -> Result<Qwen4Model, ModelError> {
    load_qwen4_reader(config, options, reader, None)
}

/// Load a Qwen4 model from a decoded tensor reader with an admitted plan.
pub fn load_qwen4_with_reader_plan(
    config: &Qwen4Config,
    options: &ModelOptions,
    reader: &mut dyn TensorReader,
    plan: MemoryPlan,
) -> Result<Qwen4Model, ModelError> {
    load_qwen4_reader(config, options, reader, Some(plan))
}

impl Qwen4Model {
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    pub fn hc_count(&self) -> usize {
        self.hc_count
    }

    pub fn max_positions(&self) -> usize {
        self.max_positions
    }

    pub fn memory_plan(&self) -> Option<&MemoryPlan> {
        self.plan.as_ref()
    }

    /// Build the top-level scratch arena plan for `tokens` tokens.
    pub fn scratch_plan(
        &self,
        tokens: usize,
        alignment: Bytes,
        capacity: Bytes,
    ) -> Result<ArenaPlan, ArenaError> {
        let intervals = model_scratch_intervals(
            self.layers.len(),
            self.hidden,
            self.vocab,
            tokens,
            alignment,
        )?;
        layout(&intervals, capacity)
    }

    /// Precreate CPU scratch slices bound to an admitted plan.
    pub fn precreate_scratch(
        &self,
        tokens: usize,
        alignment: Bytes,
        capacity: Bytes,
    ) -> Result<ScratchStorage, ModelError> {
        let plan = self
            .scratch_plan(tokens, alignment, capacity)
            .map_err(map_arena)?;
        ScratchStorage::new(plan)
    }

    fn validate_ids(&self, ids: &[u32]) -> Result<(), ModelError> {
        if ids.is_empty() {
            return Err(ModelError::InvalidInput);
        }
        for id in ids {
            if *id as usize >= self.vocab {
                return Err(ModelError::InvalidInput);
            }
        }
        Ok(())
    }

    fn copy_ids(ids: &[u32]) -> Vec<u32> {
        let mut copy = Vec::with_capacity(ids.len());
        copy.extend_from_slice(ids);
        copy
    }

    fn next_stamp(&mut self) -> u64 {
        let stamp = self.next_stamp;
        self.next_stamp = self.next_stamp.wrapping_add(1);
        if self.next_stamp == 0 {
            self.next_stamp = 1;
        }
        stamp
    }

    fn snapshot_layers(&self) -> Result<Vec<ParsedLayerState>, ModelError> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let ple = layer.ple.as_ref().map(|ple| ple.state.snapshot());
            let attention = match &layer.attention {
                AttentionRuntime::Gdn(gdn_state) => gdn_state.state_bytes(),
                AttentionRuntime::Qsa(qsa_state) => qsa_state.state_bytes(),
            };
            layers.push(ParsedLayerState { ple, attention });
        }
        Ok(layers)
    }

    fn restore_layers(
        &mut self,
        layers: &[ParsedLayerState],
        cursor: usize,
    ) -> Result<(), ModelError> {
        if layers.len() != self.layers.len() {
            return Err(ModelError::InvalidCheckpoint);
        }
        for (layer, saved) in self.layers.iter_mut().zip(layers.iter()) {
            match (&mut layer.ple, &saved.ple) {
                (Some(ple), Some(snapshot)) => {
                    ple.state.restore(snapshot).map_err(map_ple)?;
                }
                (None, None) => {}
                _ => return Err(ModelError::InvalidCheckpoint),
            }
            match &mut layer.attention {
                AttentionRuntime::Gdn(gdn_state) => {
                    gdn_state.restore_state(&saved.attention).map_err(map_gdn)?;
                    if gdn_state.cursor() != cursor {
                        return Err(ModelError::InvalidCheckpoint);
                    }
                }
                AttentionRuntime::Qsa(qsa_state) => {
                    qsa_state.restore_state(&saved.attention).map_err(map_qsa)?;
                    if qsa_state.cursor() != cursor {
                        return Err(ModelError::InvalidCheckpoint);
                    }
                }
            }
        }
        Ok(())
    }

    fn logits_from_row(&self, row: &[f32]) -> Result<Logits, ModelError> {
        let mut values = vec![0.0_f32; self.vocab];
        linear_bf16(&self.lm_head, &mut values, row);
        if !values.iter().all(|value| value.is_finite()) {
            return Err(ModelError::NonFinite);
        }
        Ok(Logits::new(values))
    }

    fn forward_hidden(
        &mut self,
        ids: &[u32],
        trace: Option<&mut Vec<LayerTrace>>,
    ) -> Result<Vec<f32>, ModelError> {
        let tokens = ids.len();
        let mut stream_values = Vec::with_capacity(tokens * self.hc_hidden);
        for id in ids {
            let row_start = *id as usize * self.hidden;
            let row = &self.embedding[row_start..row_start + self.hidden];
            for _stream in 0..self.hc_count {
                stream_values.extend_from_slice(row);
            }
        }
        let mut streams =
            Streams::new(Self::copy_ids(ids), self.hc_hidden, stream_values).map_err(map_ple)?;
        let mut trace = trace;
        for layer in self.layers.iter_mut() {
            let mut layer_trace = if trace.is_some() {
                let mut ple_rows = Vec::new();
                if let Some(ple) = &layer.ple {
                    if tokens == 1 {
                        let rows = ple_rows_with_layout(
                            ple.state.history(),
                            TokenId::new(ids[0]),
                            ple.state.layout(),
                        )
                        .map_err(map_ple)?;
                        ple_rows.extend_from_slice(&rows);
                    }
                }
                Some(LayerTrace {
                    ple_rows,
                    attention_groups: Vec::new(),
                    attention_positions: Vec::new(),
                    moe_experts: Vec::new(),
                    moe_weights: Vec::new(),
                })
            } else {
                None
            };
            if let Some(ple) = &mut layer.ple {
                let mut rows = EmbeddingRows {
                    table: &ple.embedding,
                    rows: ple.rows,
                    head_dim: ple.head_dim,
                };
                inject_ple_with_rows(&mut streams, &mut ple.state, &mut rows).map_err(map_ple)?;
            }
            let attn_mixed = try_mix(&streams, &layer.attn_mixer).map_err(map_stream)?;
            let attention_output = match &mut layer.attention {
                AttentionRuntime::Gdn(gdn_state) => {
                    gdn(gdn_state, attn_mixed.activations()).map_err(map_gdn)?
                }
                AttentionRuntime::Qsa(qsa_state) => {
                    let output = qsa(qsa_state, attn_mixed.activations()).map_err(map_qsa)?;
                    if let Some(trace) = layer_trace.as_mut()
                        && tokens == 1
                    {
                        trace
                            .attention_groups
                            .extend_from_slice(qsa_state.last_selected_groups());
                        trace
                            .attention_positions
                            .extend_from_slice(qsa_state.last_positions());
                    }
                    output
                }
            };
            let combined = attn_mixed
                .combine_residual(streams.values(), attention_output.values())
                .map_err(map_stream)?;
            streams =
                Streams::new(Self::copy_ids(ids), self.hc_hidden, combined).map_err(map_ple)?;
            let mlp_mixed = try_mix(&streams, &layer.mlp_mixer).map_err(map_stream)?;
            if let Some(trace) = layer_trace.as_mut()
                && tokens == 1
            {
                let row = &mlp_mixed.activations().values()[..self.hidden];
                let route = route_token(row, &layer.experts).map_err(map_moe)?;
                trace.moe_experts.extend_from_slice(route.experts());
                trace.moe_weights.extend_from_slice(route.weights());
            }
            let moe_output = moe(mlp_mixed.activations(), &layer.experts).map_err(map_moe)?;
            let combined = mlp_mixed
                .combine_residual(streams.values(), moe_output.values())
                .map_err(map_stream)?;
            streams =
                Streams::new(Self::copy_ids(ids), self.hc_hidden, combined).map_err(map_ple)?;
            if let (Some(trace), Some(layer_trace)) = (trace.as_deref_mut(), layer_trace) {
                trace.push(layer_trace);
            }
        }
        let final_mixed = try_mix(&streams, &self.final_mixer).map_err(map_stream)?;
        let values = final_mixed.activations().values();
        let mut output = Vec::with_capacity(values.len());
        output.extend_from_slice(values);
        Ok(output)
    }

    fn start_inner(&mut self) -> Result<Qwen4State, ModelError> {
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                ple.state.reset();
            }
            match &mut layer.attention {
                AttentionRuntime::Gdn(gdn_state) => gdn_state.reset(),
                AttentionRuntime::Qsa(qsa_state) => qsa_state.reset(),
            }
        }
        let stamp = self.next_stamp();
        self.active_stamp = stamp;
        Ok(Qwen4State {
            cursor: 0,
            stamp,
            valid: true,
        })
    }

    fn advance_inner(&mut self, state: &mut Qwen4State, ids: &[u32]) -> Result<Logits, ModelError> {
        if !state.valid || state.stamp != self.active_stamp {
            return Err(ModelError::InvalidState);
        }
        let result = (|| {
            self.validate_ids(ids)?;
            let end = state
                .cursor
                .checked_add(ids.len())
                .ok_or(ModelError::ContextOverflow)?;
            if end > self.max_positions {
                return Err(ModelError::ContextOverflow);
            }
            let hidden = self.forward_hidden(ids, None)?;
            let row_start = (ids.len() - 1) * self.hidden;
            let logits = self.logits_from_row(&hidden[row_start..row_start + self.hidden])?;
            state.cursor = end;
            Ok(logits)
        })();
        if result.is_err() {
            state.valid = false;
        }
        result
    }

    /// Return per-position logits and intermediate selections for verification.
    pub fn verify(
        &mut self,
        state: &mut Qwen4State,
        ids: &[u32],
    ) -> Result<Vec<PositionTrace>, ModelError> {
        if !state.valid || state.stamp != self.active_stamp {
            return Err(ModelError::InvalidState);
        }
        let result = (|| {
            self.validate_ids(ids)?;
            let end = state
                .cursor
                .checked_add(ids.len())
                .ok_or(ModelError::ContextOverflow)?;
            if end > self.max_positions {
                return Err(ModelError::ContextOverflow);
            }
            let mut positions = Vec::with_capacity(ids.len());
            for id in ids {
                let single = [*id];
                let mut trace_layers = Vec::with_capacity(self.layers.len());
                let hidden = self.forward_hidden(&single, Some(&mut trace_layers))?;
                let logits = self.logits_from_row(&hidden[..self.hidden])?;
                positions.push(PositionTrace {
                    logits,
                    layers: trace_layers,
                });
            }
            state.cursor = end;
            Ok(positions)
        })();
        if result.is_err() {
            state.valid = false;
        }
        result
    }

    fn checkpoint_inner(&self, state: &Qwen4State) -> Result<Checkpoint, ModelError> {
        if !state.valid || state.stamp != self.active_stamp {
            return Err(ModelError::InvalidState);
        }
        let layers = self.snapshot_layers()?;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"BQ4S");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&(state.cursor as u64).to_le_bytes());
        bytes.extend_from_slice(&self.fingerprint.to_le_bytes());
        bytes.extend_from_slice(
            &u32::try_from(self.layers.len())
                .map_err(|_| ModelError::InvalidCheckpoint)?
                .to_le_bytes(),
        );
        for saved in &layers {
            match &saved.ple {
                Some(snapshot) => {
                    bytes.push(1);
                    bytes.extend_from_slice(&snapshot.eos.to_le_bytes());
                    for value in snapshot.recent {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                    bytes.extend_from_slice(
                        &u32::try_from(snapshot.len)
                            .map_err(|_| ModelError::InvalidCheckpoint)?
                            .to_le_bytes(),
                    );
                    bytes.extend_from_slice(
                        &u32::try_from(snapshot.conv_buffer.len())
                            .map_err(|_| ModelError::InvalidCheckpoint)?
                            .to_le_bytes(),
                    );
                    for value in &snapshot.conv_buffer {
                        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                    }
                }
                None => bytes.push(0),
            }
            bytes.extend_from_slice(
                &u32::try_from(saved.attention.len())
                    .map_err(|_| ModelError::InvalidCheckpoint)?
                    .to_le_bytes(),
            );
            bytes.extend_from_slice(&saved.attention);
        }
        Ok(Checkpoint::new(bytes))
    }

    fn restore_inner(&mut self, snapshot: &Checkpoint) -> Result<Qwen4State, ModelError> {
        let bytes = snapshot.bytes();
        if bytes.len() < 28 || &bytes[..4] != b"BQ4S" {
            return Err(ModelError::InvalidCheckpoint);
        }
        let mut offset = 4;
        let take_u32 = |offset: &mut usize| -> Result<u32, ModelError> {
            let end = offset.checked_add(4).ok_or(ModelError::InvalidCheckpoint)?;
            if end > bytes.len() {
                return Err(ModelError::InvalidCheckpoint);
            }
            let mut chunk = [0_u8; 4];
            chunk.copy_from_slice(&bytes[*offset..end]);
            *offset = end;
            Ok(u32::from_le_bytes(chunk))
        };
        let take_u64 = |offset: &mut usize| -> Result<u64, ModelError> {
            let end = offset.checked_add(8).ok_or(ModelError::InvalidCheckpoint)?;
            if end > bytes.len() {
                return Err(ModelError::InvalidCheckpoint);
            }
            let mut chunk = [0_u8; 8];
            chunk.copy_from_slice(&bytes[*offset..end]);
            *offset = end;
            Ok(u64::from_le_bytes(chunk))
        };
        let version = take_u32(&mut offset)?;
        if version != 1 {
            return Err(ModelError::InvalidCheckpoint);
        }
        let cursor_u64 = take_u64(&mut offset)?;
        let cursor = usize::try_from(cursor_u64).map_err(|_| ModelError::InvalidCheckpoint)?;
        let fingerprint = take_u64(&mut offset)?;
        if fingerprint != self.fingerprint || cursor > self.max_positions {
            return Err(ModelError::InvalidCheckpoint);
        }
        let layer_count = take_u32(&mut offset)? as usize;
        if layer_count != self.layers.len() {
            return Err(ModelError::InvalidCheckpoint);
        }
        let mut layers = Vec::with_capacity(layer_count);
        for layer in &self.layers {
            if offset >= bytes.len() {
                return Err(ModelError::InvalidCheckpoint);
            }
            let has_ple = bytes[offset];
            offset += 1;
            let ple = match (has_ple, &layer.ple) {
                (1, Some(ple)) => {
                    let eos = take_u32(&mut offset)?;
                    let mut recent = [0_u32; 2];
                    recent[0] = take_u32(&mut offset)?;
                    recent[1] = take_u32(&mut offset)?;
                    let len = take_u32(&mut offset)? as usize;
                    let conv_len = take_u32(&mut offset)? as usize;
                    let expected_conv = ple.state.conv_buffer().len();
                    let conv_bytes = conv_len
                        .checked_mul(4)
                        .ok_or(ModelError::InvalidCheckpoint)?;
                    let end = offset
                        .checked_add(conv_bytes)
                        .ok_or(ModelError::InvalidCheckpoint)?;
                    if conv_len != expected_conv || end > bytes.len() {
                        return Err(ModelError::InvalidCheckpoint);
                    }
                    let mut conv_buffer = Vec::with_capacity(conv_len);
                    for _ in 0..conv_len {
                        let value_end =
                            offset.checked_add(4).ok_or(ModelError::InvalidCheckpoint)?;
                        let mut chunk = [0_u8; 4];
                        chunk.copy_from_slice(&bytes[offset..value_end]);
                        offset = value_end;
                        let value = f32::from_bits(u32::from_le_bytes(chunk));
                        if !value.is_finite() {
                            return Err(ModelError::InvalidCheckpoint);
                        }
                        conv_buffer.push(value);
                    }
                    Some(PleStateSnapshot {
                        eos,
                        recent,
                        len,
                        conv_buffer,
                    })
                }
                (0, None) => None,
                _ => return Err(ModelError::InvalidCheckpoint),
            };
            let attention_len = take_u32(&mut offset)? as usize;
            let end = offset
                .checked_add(attention_len)
                .ok_or(ModelError::InvalidCheckpoint)?;
            if end > bytes.len() {
                return Err(ModelError::InvalidCheckpoint);
            }
            let mut attention = Vec::with_capacity(attention_len);
            attention.extend_from_slice(&bytes[offset..end]);
            offset = end;
            layers.push(ParsedLayerState { ple, attention });
        }
        if offset != bytes.len() {
            return Err(ModelError::InvalidCheckpoint);
        }
        for (layer, saved) in self.layers.iter().zip(layers.iter()) {
            match (&layer.ple, &saved.ple) {
                (Some(ple), Some(snapshot)) => {
                    ple.state
                        .validate_snapshot(snapshot)
                        .map_err(|_| ModelError::InvalidCheckpoint)?;
                }
                (None, None) => {}
                _ => return Err(ModelError::InvalidCheckpoint),
            }
            match &layer.attention {
                AttentionRuntime::Gdn(gdn_state) => {
                    let layer_cursor = gdn_state
                        .validate_state(&saved.attention)
                        .map_err(|_| ModelError::InvalidCheckpoint)?;
                    if layer_cursor != cursor {
                        return Err(ModelError::InvalidCheckpoint);
                    }
                }
                AttentionRuntime::Qsa(qsa_state) => {
                    let layer_cursor = qsa_state
                        .validate_state(&saved.attention)
                        .map_err(|_| ModelError::InvalidCheckpoint)?;
                    if layer_cursor != cursor {
                        return Err(ModelError::InvalidCheckpoint);
                    }
                }
            }
        }
        if self.restore_layers(&layers, cursor).is_err() {
            self.active_stamp = 0;
            return Err(ModelError::InvalidCheckpoint);
        }
        let stamp = self.next_stamp();
        self.active_stamp = stamp;
        Ok(Qwen4State {
            cursor,
            stamp,
            valid: true,
        })
    }
}

impl Model for Qwen4Model {
    type State = Qwen4State;

    fn start(&mut self) -> Result<Self::State, ModelError> {
        self.start_inner()
    }

    fn advance(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<Logits, ModelError> {
        self.advance_inner(state, ids)
    }

    fn checkpoint(&mut self, state: &Self::State) -> Result<Checkpoint, ModelError> {
        self.checkpoint_inner(state)
    }

    fn restore(&mut self, snapshot: &Checkpoint) -> Result<Self::State, ModelError> {
        self.restore_inner(snapshot)
    }

    fn context_limit(&self) -> usize {
        self.max_positions
    }

    fn valid_token_count(&self) -> usize {
        self.vocab
    }
}
