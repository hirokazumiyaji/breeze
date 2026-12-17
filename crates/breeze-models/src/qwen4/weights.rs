//! Logical Qwen4 tensor plan and validated checkpoint metadata.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use breeze_core::index::TensorRole;
use breeze_core::tensor::{ByteRange, Encoding, Shape, TensorError};

use super::config::{ConfigError, LayerType, Qwen4Config};

fn checked_add(left: u64, right: u64) -> Result<u64, ConfigError> {
    left.checked_add(right)
        .ok_or(ConfigError::DimensionOverflow)
}

fn checked_mul(left: u64, right: u64) -> Result<u64, ConfigError> {
    left.checked_mul(right)
        .ok_or(ConfigError::DimensionOverflow)
}

fn shape(dims: &[u64]) -> Result<Shape, ConfigError> {
    Shape::new(dims).map_err(|error| match error {
        TensorError::InvalidRank
        | TensorError::EmptyShape
        | TensorError::ZeroDimension
        | TensorError::InvalidEncoding
        | TensorError::RangeOverflow
        | TensorError::BufferLengthMismatch => ConfigError::InvalidDimension,
        TensorError::DimensionOverflow => ConfigError::DimensionOverflow,
    })
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut divisor = 3_u64;
    while divisor <= value / divisor {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

fn nth_prime_after(start: u64, count: u64) -> Result<u64, ConfigError> {
    let mut prime = start;
    for _ in 0..count {
        prime = checked_add(prime, 1)?;
        while !is_prime(prime) {
            prime = checked_add(prime, 1)?;
        }
    }
    Ok(prime)
}

struct PleLayout {
    padded_vocab: u64,
    rows_per_part: u64,
    head_dim: u64,
}

fn ple_layout(config: &Qwen4Config, prime_cursor: &mut u64) -> Result<PleLayout, ConfigError> {
    let ngram_heads = checked_mul(config.ngram_size - 1, config.heads_per_ngram)?;
    let head_dim = config
        .ple_embed_dim
        .checked_div(ngram_heads)
        .ok_or(ConfigError::InvalidPle)?;
    let mut total = 0_u64;
    for _ in 0..ngram_heads {
        *prime_cursor = nth_prime_after(*prime_cursor, 1)?;
        let size = *prime_cursor;
        total = checked_add(total, size)?;
    }
    let divisor = config.make_ngram_vocab_size_divisible_by;
    let rounded = total
        .checked_add(divisor - 1)
        .ok_or(ConfigError::DimensionOverflow)?
        .checked_div(divisor)
        .ok_or(ConfigError::InvalidPle)?;
    let padded_vocab = checked_mul(rounded, divisor)?;
    if padded_vocab % config.split_ngram_parts != 0 {
        return Err(ConfigError::PleRowsNotDivisible);
    }
    let rows_per_part = padded_vocab / config.split_ngram_parts;
    Ok(PleLayout {
        padded_vocab,
        rows_per_part,
        head_dim,
    })
}

/// A logical tensor expected from the source checkpoint.
#[derive(Debug, PartialEq, Eq)]
pub struct TensorExpectation {
    logical_name: String,
    role: TensorRole,
    layer: Option<u16>,
    shape: Shape,
    slice_shape: Shape,
    slice_count: u64,
    encoding: Encoding,
    optional: bool,
    ple_ngram: bool,
}

impl TensorExpectation {
    /// Canonical logical name.
    pub fn logical_name(&self) -> &str {
        &self.logical_name
    }

    /// Semantic role.
    pub const fn role(&self) -> &TensorRole {
        &self.role
    }

    /// Zero-based layer index when the tensor belongs to a layer.
    pub const fn layer(&self) -> Option<u16> {
        self.layer
    }

    /// Full logical shape.
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Shape of one source slice (equal to [`Self::shape`] for non-split tensors).
    pub const fn slice_shape(&self) -> &Shape {
        &self.slice_shape
    }

    /// Number of source slices required for this logical tensor.
    pub const fn slice_count(&self) -> u64 {
        self.slice_count
    }

    /// Required source encoding.
    pub const fn encoding(&self) -> &Encoding {
        &self.encoding
    }

    /// Whether the source tensor is optional derived PLE metadata.
    pub const fn is_optional(&self) -> bool {
        self.optional
    }

    /// Whether this is the PLE n-gram embedding table split across shards.
    pub const fn is_ple_ngram(&self) -> bool {
        self.ple_ngram
    }
}

#[allow(clippy::too_many_arguments)]
fn push_expectation(
    expectations: &mut Vec<TensorExpectation>,
    logical_name: String,
    role: TensorRole,
    layer: Option<u16>,
    dims: &[u64],
    encoding: Encoding,
    optional: bool,
    ple_ngram: bool,
    slice_count: u64,
    slice_dims: &[u64],
) -> Result<(), ConfigError> {
    let logical_shape = shape(dims)?;
    let slice_shape = shape(slice_dims)?;
    logical_shape
        .byte_len(&encoding)
        .map_err(|_| ConfigError::DimensionOverflow)?;
    slice_shape
        .byte_len(&encoding)
        .map_err(|_| ConfigError::DimensionOverflow)?;
    expectations.push(TensorExpectation {
        logical_name,
        role,
        layer,
        shape: logical_shape,
        slice_shape,
        slice_count,
        encoding,
        optional,
        ple_ngram,
    });
    Ok(())
}

/// Build the complete sorted logical tensor plan for a validated config.
pub fn expected_tensors(config: &Qwen4Config) -> Result<Vec<TensorExpectation>, ConfigError> {
    let hidden = config.hidden_size;
    let vocab = config.vocab_size;
    let hc_hidden = checked_mul(hidden, config.hc_count)?;
    let lowrank = config.hc_lowrank;
    let head_dim = config.head_dim;
    let heads = config.num_attention_heads;
    let kv_heads = config.num_key_value_heads;
    let key_heads = config.linear_num_key_heads;
    let value_heads = config.linear_num_value_heads;
    let key_dim = checked_mul(key_heads, config.linear_key_head_dim)?;
    let value_dim = checked_mul(value_heads, config.linear_value_head_dim)?;
    let conv_dim = checked_add(checked_mul(key_dim, 2)?, value_dim)?;
    let q_proj_out = checked_mul(checked_mul(heads, head_dim)?, 2)?;
    let o_proj_in = checked_mul(heads, head_dim)?;
    let kv_out = checked_mul(kv_heads, head_dim)?;
    let indexer_out = checked_mul(
        checked_add(config.indexer_n_heads, config.indexer_kv_heads)?,
        config.indexer_head_dim,
    )?;
    let gate_up_rows = checked_mul(config.moe_intermediate_size, 2)?;
    let experts = config.num_experts;
    let ngram_heads = checked_mul(config.ngram_size - 1, config.heads_per_ngram)?;
    let mut ple_prime_cursor = config
        .ngram_vocab_size_base
        .checked_sub(1)
        .ok_or(ConfigError::InvalidPle)?;

    let mut expectations = Vec::new();
    push_expectation(
        &mut expectations,
        String::from("model.embed_tokens.weight"),
        TensorRole::EmbedTokens,
        None,
        &[vocab, hidden],
        Encoding::Bf16,
        false,
        false,
        1,
        &[vocab, hidden],
    )?;
    push_expectation(
        &mut expectations,
        String::from("lm_head.weight"),
        TensorRole::LmHead,
        None,
        &[vocab, hidden],
        Encoding::Bf16,
        false,
        false,
        1,
        &[vocab, hidden],
    )?;
    push_expectation(
        &mut expectations,
        String::from("model.hyper_connection_mixer.hc_norm.weight"),
        TensorRole::HyperMixerNorm,
        None,
        &[hc_hidden],
        Encoding::Bf16,
        false,
        false,
        1,
        &[hc_hidden],
    )?;
    push_expectation(
        &mut expectations,
        String::from("model.hyper_connection_mixer.input_mix_weight_down.weight"),
        TensorRole::HyperMixerDown,
        None,
        &[lowrank, hc_hidden],
        Encoding::Bf16,
        false,
        false,
        1,
        &[lowrank, hc_hidden],
    )?;
    push_expectation(
        &mut expectations,
        String::from("model.hyper_connection_mixer.input_mix_weight_up.weight"),
        TensorRole::HyperMixerUp,
        None,
        &[hc_hidden, lowrank],
        Encoding::Bf16,
        false,
        false,
        1,
        &[hc_hidden, lowrank],
    )?;

    for (layer_index, layer_type) in config.layer_types().iter().enumerate() {
        let layer = u16::try_from(layer_index).map_err(|_| ConfigError::InvalidLayerCount)?;
        let prefix = format!("model.layers.{layer_index}");
        for (mixer_name, norm_role, down_role, up_role, inject_role) in [
            (
                "attn_hyper_connection",
                TensorRole::AttnHyperNorm,
                TensorRole::AttnHyperDown,
                TensorRole::AttnHyperUp,
                TensorRole::AttnHyperInject,
            ),
            (
                "mlp_hyper_connection",
                TensorRole::MlpHyperNorm,
                TensorRole::MlpHyperDown,
                TensorRole::MlpHyperUp,
                TensorRole::MlpHyperInject,
            ),
        ] {
            push_expectation(
                &mut expectations,
                format!("{prefix}.{mixer_name}.hc_norm.weight"),
                norm_role,
                Some(layer),
                &[hc_hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[hc_hidden],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.{mixer_name}.input_mix_weight_down.weight"),
                down_role,
                Some(layer),
                &[lowrank, hc_hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[lowrank, hc_hidden],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.{mixer_name}.input_mix_weight_up.weight"),
                up_role,
                Some(layer),
                &[hc_hidden, lowrank],
                Encoding::Bf16,
                false,
                false,
                1,
                &[hc_hidden, lowrank],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.{mixer_name}.block_inject_weight.weight"),
                inject_role,
                Some(layer),
                &[config.hc_count, hc_hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[config.hc_count, hc_hidden],
            )?;
        }
        if matches!(layer_type, LayerType::LinearAttention) {
            push_expectation(
                &mut expectations,
                format!("{prefix}.linear_attn.in_proj_qkv.weight"),
                TensorRole::GdnInProjQkv,
                Some(layer),
                &[conv_dim, hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[conv_dim, hidden],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.linear_attn.in_proj_z.weight"),
                TensorRole::GdnInProjZ,
                Some(layer),
                &[value_dim, hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[value_dim, hidden],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.linear_attn.in_proj_b.weight"),
                TensorRole::GdnInProjB,
                Some(layer),
                &[value_heads, hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[value_heads, hidden],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.linear_attn.in_proj_a.weight"),
                TensorRole::GdnInProjA,
                Some(layer),
                &[value_heads, hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[value_heads, hidden],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.linear_attn.conv1d.weight"),
                TensorRole::GdnConv1d,
                Some(layer),
                &[conv_dim, 1, config.linear_conv_kernel_dim],
                Encoding::Bf16,
                false,
                false,
                1,
                &[conv_dim, 1, config.linear_conv_kernel_dim],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.linear_attn.A_log"),
                TensorRole::GdnALog,
                Some(layer),
                &[value_heads],
                Encoding::Bf16,
                false,
                false,
                1,
                &[value_heads],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.linear_attn.dt_bias"),
                TensorRole::GdnDtBias,
                Some(layer),
                &[value_heads],
                Encoding::Bf16,
                false,
                false,
                1,
                &[value_heads],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.linear_attn.norm.weight"),
                TensorRole::GdnNorm,
                Some(layer),
                &[config.linear_value_head_dim],
                Encoding::Bf16,
                false,
                false,
                1,
                &[config.linear_value_head_dim],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.linear_attn.out_proj.weight"),
                TensorRole::GdnOutProj,
                Some(layer),
                &[hidden, value_dim],
                Encoding::Bf16,
                false,
                false,
                1,
                &[hidden, value_dim],
            )?;
        } else {
            push_expectation(
                &mut expectations,
                format!("{prefix}.self_attn.q_proj.weight"),
                TensorRole::QsaQProj,
                Some(layer),
                &[q_proj_out, hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[q_proj_out, hidden],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.self_attn.k_proj.weight"),
                TensorRole::QsaKProj,
                Some(layer),
                &[kv_out, hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[kv_out, hidden],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.self_attn.v_proj.weight"),
                TensorRole::QsaVProj,
                Some(layer),
                &[kv_out, hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[kv_out, hidden],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.self_attn.o_proj.weight"),
                TensorRole::QsaOProj,
                Some(layer),
                &[hidden, o_proj_in],
                Encoding::Bf16,
                false,
                false,
                1,
                &[hidden, o_proj_in],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.self_attn.q_norm.weight"),
                TensorRole::QsaQNorm,
                Some(layer),
                &[head_dim],
                Encoding::Bf16,
                false,
                false,
                1,
                &[head_dim],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.self_attn.k_norm.weight"),
                TensorRole::QsaKNorm,
                Some(layer),
                &[head_dim],
                Encoding::Bf16,
                false,
                false,
                1,
                &[head_dim],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.self_attn.indexer.index_qk_proj.weight"),
                TensorRole::IndexerQkProj,
                Some(layer),
                &[indexer_out, hidden],
                Encoding::Bf16,
                false,
                false,
                1,
                &[indexer_out, hidden],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.self_attn.indexer.q_layernorm.weight"),
                TensorRole::IndexerQLayerNorm,
                Some(layer),
                &[config.indexer_head_dim],
                Encoding::Bf16,
                false,
                false,
                1,
                &[config.indexer_head_dim],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.self_attn.indexer.k_layernorm.weight"),
                TensorRole::IndexerKLayerNorm,
                Some(layer),
                &[config.indexer_head_dim],
                Encoding::Bf16,
                false,
                false,
                1,
                &[config.indexer_head_dim],
            )?;
        }
        push_expectation(
            &mut expectations,
            format!("{prefix}.mlp.gate.weight"),
            TensorRole::MoeRouter,
            Some(layer),
            &[experts, hidden],
            Encoding::Bf16,
            false,
            false,
            1,
            &[experts, hidden],
        )?;
        push_expectation(
            &mut expectations,
            format!("{prefix}.mlp.experts.gate_up_proj"),
            TensorRole::ExpertGateUp,
            Some(layer),
            &[experts, gate_up_rows, hidden],
            Encoding::Bf16,
            false,
            false,
            1,
            &[experts, gate_up_rows, hidden],
        )?;
        push_expectation(
            &mut expectations,
            format!("{prefix}.mlp.experts.down_proj"),
            TensorRole::ExpertDown,
            Some(layer),
            &[experts, hidden, config.moe_intermediate_size],
            Encoding::Bf16,
            false,
            false,
            1,
            &[experts, hidden, config.moe_intermediate_size],
        )?;
        push_expectation(
            &mut expectations,
            format!("{prefix}.mlp.shared_expert.gate_proj.weight"),
            TensorRole::SharedExpertGateProj,
            Some(layer),
            &[config.shared_expert_intermediate_size, hidden],
            Encoding::Bf16,
            false,
            false,
            1,
            &[config.shared_expert_intermediate_size, hidden],
        )?;
        push_expectation(
            &mut expectations,
            format!("{prefix}.mlp.shared_expert.up_proj.weight"),
            TensorRole::SharedExpertUpProj,
            Some(layer),
            &[config.shared_expert_intermediate_size, hidden],
            Encoding::Bf16,
            false,
            false,
            1,
            &[config.shared_expert_intermediate_size, hidden],
        )?;
        push_expectation(
            &mut expectations,
            format!("{prefix}.mlp.shared_expert.down_proj.weight"),
            TensorRole::SharedExpertDownProj,
            Some(layer),
            &[hidden, config.shared_expert_intermediate_size],
            Encoding::Bf16,
            false,
            false,
            1,
            &[hidden, config.shared_expert_intermediate_size],
        )?;
        push_expectation(
            &mut expectations,
            format!("{prefix}.mlp.shared_expert_gate.weight"),
            TensorRole::SharedExpertGateScalar,
            Some(layer),
            &[1, hidden],
            Encoding::Bf16,
            false,
            false,
            1,
            &[1, hidden],
        )?;
        if config.ple_layer_indices().contains(&layer) {
            let layout = ple_layout(config, &mut ple_prime_cursor)?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.ple.ple_embedding.ngram_embedding.weight"),
                TensorRole::PleNgramEmbedding,
                Some(layer),
                &[layout.padded_vocab, layout.head_dim],
                Encoding::Bf16,
                false,
                true,
                config.split_ngram_parts,
                &[layout.rows_per_part, layout.head_dim],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.ple.key_proj.weight"),
                TensorRole::PleKeyProj,
                Some(layer),
                &[hc_hidden, config.ple_embed_dim],
                Encoding::Bf16,
                false,
                false,
                1,
                &[hc_hidden, config.ple_embed_dim],
            )?;
            push_expectation(
                &mut expectations,
                format!("{prefix}.ple.value_proj.weight"),
                TensorRole::PleValueProj,
                Some(layer),
                &[hidden, config.ple_embed_dim],
                Encoding::Bf16,
                false,
                false,
                1,
                &[hidden, config.ple_embed_dim],
            )?;
            for (suffix, role) in [
                ("norm_key", TensorRole::PleNormKey),
                ("norm_query", TensorRole::PleNormQuery),
                ("norm_conv", TensorRole::PleNormConv),
            ] {
                push_expectation(
                    &mut expectations,
                    format!("{prefix}.ple.{suffix}.weight"),
                    role,
                    Some(layer),
                    &[hc_hidden],
                    Encoding::Bf16,
                    false,
                    false,
                    1,
                    &[hc_hidden],
                )?;
            }
            push_expectation(
                &mut expectations,
                format!("{prefix}.ple.conv1d.weight"),
                TensorRole::PleConv1d,
                Some(layer),
                &[hc_hidden, 1, config.ple_conv_kernel_size],
                Encoding::Bf16,
                false,
                false,
                1,
                &[hc_hidden, 1, config.ple_conv_kernel_size],
            )?;
            for (suffix, role, dims) in [
                (
                    "layer_multipliers",
                    TensorRole::PleLayerMultipliers,
                    config.ngram_size,
                ),
                (
                    "ngram_heads_offsets",
                    TensorRole::PleHeadOffsets,
                    ngram_heads,
                ),
                (
                    "ngram_heads_vocab_sizes",
                    TensorRole::PleHeadVocabSizes,
                    ngram_heads,
                ),
            ] {
                push_expectation(
                    &mut expectations,
                    format!("{prefix}.ple.ple_embedding.{suffix}"),
                    role,
                    Some(layer),
                    &[dims],
                    Encoding::I64,
                    true,
                    false,
                    1,
                    &[dims],
                )?;
            }
        }
    }
    expectations.sort_by(|left, right| left.logical_name.cmp(&right.logical_name));
    Ok(expectations)
}

/// One source slice contributing bytes to a logical tensor.
#[derive(Debug, PartialEq, Eq)]
pub struct SourceSlice {
    shard_index: u32,
    source_name: String,
    range: ByteRange,
    shape: Shape,
}

impl SourceSlice {
    /// Build a source slice descriptor.
    pub fn new(shard_index: u32, source_name: String, range: ByteRange, shape: Shape) -> Self {
        Self {
            shard_index,
            source_name,
            range,
            shape,
        }
    }

    /// Index into [`ValidatedIndex::shards`].
    pub const fn shard_index(&self) -> u32 {
        self.shard_index
    }

    /// Source tensor key in the safetensors header.
    pub fn source_name(&self) -> &str {
        &self.source_name
    }

    /// Byte range relative to the shard data section.
    pub const fn range(&self) -> &ByteRange {
        &self.range
    }

    /// Shape of the source slice.
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }
}

/// A logical tensor validated against the source shards.
#[derive(Debug, PartialEq, Eq)]
pub struct ValidatedTensor {
    logical_name: String,
    role: TensorRole,
    layer: Option<u16>,
    shape: Shape,
    encoding: Encoding,
    slices: Vec<SourceSlice>,
}

impl ValidatedTensor {
    /// Build a validated tensor from an expectation and its source slices.
    pub fn from_expectation(
        expectation: TensorExpectation,
        slices: Vec<SourceSlice>,
    ) -> Result<Self, TensorError> {
        if slices.len() as u64 != expectation.slice_count {
            return Err(TensorError::BufferLengthMismatch);
        }
        let expected_bytes = expectation.shape.byte_len(&expectation.encoding)?;
        let mut actual_bytes = 0_u64;
        for slice in &slices {
            if slice.shape != expectation.slice_shape
                || slice.range.len() != slice.shape.byte_len(&expectation.encoding)?
            {
                return Err(TensorError::BufferLengthMismatch);
            }
            actual_bytes = actual_bytes
                .checked_add(slice.shape.byte_len(&expectation.encoding)?)
                .ok_or(TensorError::DimensionOverflow)?;
        }
        if actual_bytes != expected_bytes {
            return Err(TensorError::BufferLengthMismatch);
        }
        Ok(Self {
            logical_name: expectation.logical_name,
            role: expectation.role,
            layer: expectation.layer,
            shape: expectation.shape,
            encoding: expectation.encoding,
            slices,
        })
    }

    /// Canonical logical name.
    pub fn logical_name(&self) -> &str {
        &self.logical_name
    }

    /// Semantic role.
    pub const fn role(&self) -> &TensorRole {
        &self.role
    }

    /// Zero-based layer index when applicable.
    pub const fn layer(&self) -> Option<u16> {
        self.layer
    }

    /// Full logical shape.
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Source encoding.
    pub const fn encoding(&self) -> &Encoding {
        &self.encoding
    }

    /// Source slices in logical row order.
    pub fn slices(&self) -> &[SourceSlice] {
        &self.slices
    }
}

/// Metadata about one validated shard file.
#[derive(Debug, PartialEq, Eq)]
pub struct ShardInfo {
    name: String,
    data_start: u64,
    data_len: u64,
}

impl ShardInfo {
    /// Build a shard descriptor.
    pub fn new(name: String, data_start: u64, data_len: u64) -> Result<Self, TensorError> {
        data_start
            .checked_add(data_len)
            .ok_or(TensorError::RangeOverflow)?;
        Ok(Self {
            name,
            data_start,
            data_len,
        })
    }

    /// Relative shard filename.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Absolute file offset of the data section.
    pub const fn data_start(&self) -> u64 {
        self.data_start
    }

    /// Length of the data section in bytes.
    pub const fn data_len(&self) -> u64 {
        self.data_len
    }
}

/// Counts for an auxiliary checkpoint section.
#[derive(Debug, PartialEq, Eq)]
pub struct SectionSummary {
    tensor_count: u64,
    total_bytes: u64,
}

impl SectionSummary {
    /// Build a section summary.
    pub const fn new(tensor_count: u64, total_bytes: u64) -> Self {
        Self {
            tensor_count,
            total_bytes,
        }
    }

    /// An empty section summary.
    pub const fn empty() -> Self {
        Self {
            tensor_count: 0,
            total_bytes: 0,
        }
    }

    /// Number of source tensors in the section.
    pub const fn tensor_count(&self) -> u64 {
        self.tensor_count
    }

    /// Total source bytes in the section.
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

fn validate_sorted_tensors(tensors: &[ValidatedTensor]) -> Result<(), TensorError> {
    for pair in tensors.windows(2) {
        if pair[0].logical_name >= pair[1].logical_name {
            return Err(TensorError::BufferLengthMismatch);
        }
    }
    Ok(())
}

/// A validated checkpoint inventory with logical tensor roles and source slices.
#[derive(Debug)]
pub struct ValidatedIndex {
    config: Qwen4Config,
    shards: Vec<ShardInfo>,
    tensors: Vec<ValidatedTensor>,
    metadata: Vec<ValidatedTensor>,
    vision: SectionSummary,
    draft: SectionSummary,
}

impl ValidatedIndex {
    /// Build a validated index from CLI-validated parts.
    pub fn new(
        config: Qwen4Config,
        shards: Vec<ShardInfo>,
        tensors: Vec<ValidatedTensor>,
        metadata: Vec<ValidatedTensor>,
        vision: SectionSummary,
        draft: SectionSummary,
    ) -> Result<Self, TensorError> {
        for pair in shards.windows(2) {
            if pair[0].name >= pair[1].name {
                return Err(TensorError::BufferLengthMismatch);
            }
        }
        validate_sorted_tensors(&tensors)?;
        validate_sorted_tensors(&metadata)?;
        for tensor in tensors.iter().chain(metadata.iter()) {
            for slice in &tensor.slices {
                let shard = shards
                    .get(slice.shard_index as usize)
                    .ok_or(TensorError::BufferLengthMismatch)?;
                if slice.range.end() > shard.data_len
                    || slice.range.len() != slice.shape.byte_len(&tensor.encoding)?
                {
                    return Err(TensorError::BufferLengthMismatch);
                }
            }
        }
        Ok(Self {
            config,
            shards,
            tensors,
            metadata,
            vision,
            draft,
        })
    }

    /// Validated model configuration.
    pub const fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Target text tensors sorted by logical name.
    pub fn tensors(&self) -> &[ValidatedTensor] {
        &self.tensors
    }

    /// Optional derived PLE metadata tensors present in the source.
    pub fn metadata(&self) -> &[ValidatedTensor] {
        &self.metadata
    }

    /// Validated shard descriptors sorted by name.
    pub fn shards(&self) -> &[ShardInfo] {
        &self.shards
    }

    /// Skipped vision section inventory.
    pub const fn vision(&self) -> &SectionSummary {
        &self.vision
    }

    /// Draft/MTP section inventory kept separate from target tensors.
    pub const fn draft(&self) -> &SectionSummary {
        &self.draft
    }

    /// Look up a target tensor by logical name.
    pub fn tensor_by_name(&self, name: &str) -> Option<&ValidatedTensor> {
        self.tensors
            .binary_search_by(|tensor| tensor.logical_name().cmp(name))
            .ok()
            .map(|index| &self.tensors[index])
    }

    /// Look up a target tensor by role and optional zero-based layer.
    pub fn tensor_by_role(
        &self,
        role: &TensorRole,
        layer: Option<u16>,
    ) -> Option<&ValidatedTensor> {
        self.tensors
            .iter()
            .find(|tensor| tensor.role() == role && tensor.layer() == layer)
    }
}
