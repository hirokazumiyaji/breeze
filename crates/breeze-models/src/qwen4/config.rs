//! Validated Qwen4 text configuration and tensor-shape preconditions.

use alloc::string::String;
use alloc::vec::Vec;

/// A typed configuration validation error.
#[derive(Debug, PartialEq, Eq)]
pub enum ConfigError {
    InvalidArchitecture,
    InvalidOuterModel,
    InvalidTextModel,
    UnsupportedDtype,
    TiedEmbeddings,
    InvalidLayerCount,
    InvalidLayerTypes,
    UnsupportedLayerType,
    InvalidDimension,
    InvalidHeadCount,
    InvalidExpertCount,
    InvalidIndexer,
    InvalidPle,
    DimensionOverflow,
    PleRowsNotDivisible,
}

impl core::fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidArchitecture => formatter.write_str("unsupported outer architecture"),
            Self::InvalidOuterModel => formatter.write_str("outer model_type is not qwen4_moe"),
            Self::InvalidTextModel => {
                formatter.write_str("text_config model_type is not qwen4_moe_text")
            }
            Self::UnsupportedDtype => formatter.write_str("source dtype is not bfloat16"),
            Self::TiedEmbeddings => formatter.write_str("tied LM head is unsupported"),
            Self::InvalidLayerCount => formatter.write_str("invalid layer count"),
            Self::InvalidLayerTypes => formatter.write_str("layer_types length mismatch"),
            Self::UnsupportedLayerType => formatter.write_str("unsupported layer type"),
            Self::InvalidDimension => formatter.write_str("dimension must be positive"),
            Self::InvalidHeadCount => formatter.write_str("invalid head count"),
            Self::InvalidExpertCount => formatter.write_str("invalid expert configuration"),
            Self::InvalidIndexer => formatter.write_str("invalid indexer configuration"),
            Self::InvalidPle => formatter.write_str("invalid PLE configuration"),
            Self::DimensionOverflow => formatter.write_str("dimension arithmetic overflowed"),
            Self::PleRowsNotDivisible => {
                formatter.write_str("PLE rows do not divide by split_ngram_parts")
            }
        }
    }
}

impl core::error::Error for ConfigError {}

/// A normalized layer type.
#[derive(Debug, PartialEq, Eq)]
pub enum LayerType {
    LinearAttention,
    IndexedAttention,
}

/// Raw values parsed from `config.json` before validation.
#[derive(Debug, Default)]
pub struct RawQwen4Config {
    pub architectures: Vec<String>,
    pub outer_model_type: String,
    pub text_model_type: String,
    pub dtype: String,
    pub tie_word_embeddings: bool,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub hc_count: u64,
    pub hc_lowrank: u64,
    pub num_hidden_layers: u64,
    pub layer_types: Vec<String>,
    pub head_dim: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub linear_num_key_heads: u64,
    pub linear_num_value_heads: u64,
    pub linear_key_head_dim: u64,
    pub linear_value_head_dim: u64,
    pub linear_conv_kernel_dim: u64,
    pub num_experts: u64,
    pub num_experts_per_tok: u64,
    pub moe_intermediate_size: u64,
    pub shared_expert_intermediate_size: u64,
    pub indexer_n_heads: u64,
    pub indexer_kv_heads: u64,
    pub indexer_head_dim: u64,
    pub indexer_budget: u64,
    pub indexer_compress_ratio: u64,
    pub ple_layer_ids: Vec<u64>,
    pub ple_embed_dim: u64,
    pub ple_conv_kernel_size: u64,
    pub ngram_size: u64,
    pub heads_per_ngram: u64,
    pub ngram_vocab_size_base: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    pub split_ngram_parts: u64,
}

/// A validated Qwen4 text configuration.
#[derive(Debug)]
pub struct Qwen4Config {
    pub(crate) vocab_size: u64,
    pub(crate) hidden_size: u64,
    pub(crate) hc_count: u64,
    pub(crate) hc_lowrank: u64,
    pub(crate) num_hidden_layers: u16,
    pub(crate) layer_types: Vec<LayerType>,
    pub(crate) head_dim: u64,
    pub(crate) num_attention_heads: u64,
    pub(crate) num_key_value_heads: u64,
    pub(crate) linear_num_key_heads: u64,
    pub(crate) linear_num_value_heads: u64,
    pub(crate) linear_key_head_dim: u64,
    pub(crate) linear_value_head_dim: u64,
    pub(crate) linear_conv_kernel_dim: u64,
    pub(crate) num_experts: u64,
    pub(crate) num_experts_per_tok: u64,
    pub(crate) moe_intermediate_size: u64,
    pub(crate) shared_expert_intermediate_size: u64,
    pub(crate) indexer_n_heads: u64,
    pub(crate) indexer_kv_heads: u64,
    pub(crate) indexer_head_dim: u64,
    pub(crate) indexer_budget: u64,
    pub(crate) indexer_compress_ratio: u64,
    pub(crate) ple_layer_indices: Vec<u16>,
    pub(crate) ple_embed_dim: u64,
    pub(crate) ple_conv_kernel_size: u64,
    pub(crate) ngram_size: u64,
    pub(crate) heads_per_ngram: u64,
    pub(crate) ngram_vocab_size_base: u64,
    pub(crate) make_ngram_vocab_size_divisible_by: u64,
    pub(crate) split_ngram_parts: u64,
}

impl Qwen4Config {
    /// Validate raw configuration values and normalize layer types and PLE ids.
    pub fn new(raw: RawQwen4Config) -> Result<Self, ConfigError> {
        let supported_architecture = raw.architectures.iter().any(|architecture| {
            architecture == "Qwen4MoeForConditionalGeneration"
                || architecture == "Qwen4MoeForCausalLM"
        });
        if raw.architectures.is_empty() || !supported_architecture {
            return Err(ConfigError::InvalidArchitecture);
        }
        if raw.outer_model_type != "qwen4_moe" {
            return Err(ConfigError::InvalidOuterModel);
        }
        if raw.text_model_type != "qwen4_moe_text" {
            return Err(ConfigError::InvalidTextModel);
        }
        if raw.dtype != "bfloat16" {
            return Err(ConfigError::UnsupportedDtype);
        }
        if raw.tie_word_embeddings {
            return Err(ConfigError::TiedEmbeddings);
        }
        for dimension in [
            raw.vocab_size,
            raw.hidden_size,
            raw.hc_count,
            raw.hc_lowrank,
            raw.num_hidden_layers,
            raw.head_dim,
            raw.num_attention_heads,
            raw.num_key_value_heads,
            raw.linear_num_key_heads,
            raw.linear_num_value_heads,
            raw.linear_key_head_dim,
            raw.linear_value_head_dim,
            raw.linear_conv_kernel_dim,
            raw.num_experts,
            raw.moe_intermediate_size,
            raw.shared_expert_intermediate_size,
            raw.indexer_n_heads,
            raw.indexer_kv_heads,
            raw.indexer_head_dim,
            raw.indexer_budget,
            raw.indexer_compress_ratio,
            raw.ple_embed_dim,
            raw.ple_conv_kernel_size,
            raw.ngram_size,
            raw.heads_per_ngram,
            raw.ngram_vocab_size_base,
            raw.make_ngram_vocab_size_divisible_by,
            raw.split_ngram_parts,
        ] {
            if dimension == 0 {
                return Err(ConfigError::InvalidDimension);
            }
        }
        if raw.num_hidden_layers > u64::from(u16::MAX) {
            return Err(ConfigError::InvalidLayerCount);
        }
        if raw.hc_count <= 1 {
            return Err(ConfigError::InvalidDimension);
        }
        if raw.num_attention_heads % raw.num_key_value_heads != 0 {
            return Err(ConfigError::InvalidHeadCount);
        }
        if raw.linear_num_value_heads % raw.linear_num_key_heads != 0 {
            return Err(ConfigError::InvalidHeadCount);
        }
        if raw.num_experts == 0
            || raw.num_experts_per_tok == 0
            || raw.num_experts_per_tok > raw.num_experts
        {
            return Err(ConfigError::InvalidExpertCount);
        }
        if raw.indexer_kv_heads != 1 || raw.indexer_budget % raw.indexer_compress_ratio != 0 {
            return Err(ConfigError::InvalidIndexer);
        }
        if raw.ngram_size < 2 {
            return Err(ConfigError::InvalidPle);
        }
        let ngram_heads = raw
            .ngram_size
            .checked_sub(1)
            .and_then(|orders| orders.checked_mul(raw.heads_per_ngram))
            .ok_or(ConfigError::DimensionOverflow)?;
        if ngram_heads == 0 || raw.ple_embed_dim % ngram_heads != 0 {
            return Err(ConfigError::InvalidPle);
        }
        if ngram_heads > 4096 || raw.ngram_vocab_size_base > 1_000_000_000 {
            return Err(ConfigError::InvalidPle);
        }
        let layer_count =
            usize::try_from(raw.num_hidden_layers).map_err(|_| ConfigError::InvalidLayerCount)?;
        if raw.layer_types.len() != layer_count {
            return Err(ConfigError::InvalidLayerTypes);
        }
        let mut layer_types = Vec::with_capacity(layer_count);
        for text in &raw.layer_types {
            let layer_type = match text.as_str() {
                "linear_attention" => LayerType::LinearAttention,
                "indexed_attention" | "full_attention" => LayerType::IndexedAttention,
                _ => return Err(ConfigError::UnsupportedLayerType),
            };
            layer_types.push(layer_type);
        }
        let mut ple_ids = raw.ple_layer_ids;
        ple_ids.sort_unstable();
        ple_ids.dedup();
        let mut ple_layer_indices = Vec::with_capacity(ple_ids.len());
        for layer_id in ple_ids {
            if layer_id < 1 || layer_id > raw.num_hidden_layers {
                return Err(ConfigError::InvalidPle);
            }
            let index = u16::try_from(layer_id - 1).map_err(|_| ConfigError::InvalidPle)?;
            if !matches!(&layer_types[usize::from(index)], LayerType::LinearAttention) {
                return Err(ConfigError::InvalidPle);
            }
            ple_layer_indices.push(index);
        }
        let total_ple_heads = (ple_layer_indices.len() as u64)
            .checked_mul(ngram_heads)
            .ok_or(ConfigError::DimensionOverflow)?;
        if total_ple_heads > 4096 {
            return Err(ConfigError::InvalidPle);
        }
        Ok(Self {
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            hc_count: raw.hc_count,
            hc_lowrank: raw.hc_lowrank,
            num_hidden_layers: raw.num_hidden_layers as u16,
            layer_types,
            head_dim: raw.head_dim,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            linear_num_key_heads: raw.linear_num_key_heads,
            linear_num_value_heads: raw.linear_num_value_heads,
            linear_key_head_dim: raw.linear_key_head_dim,
            linear_value_head_dim: raw.linear_value_head_dim,
            linear_conv_kernel_dim: raw.linear_conv_kernel_dim,
            num_experts: raw.num_experts,
            num_experts_per_tok: raw.num_experts_per_tok,
            moe_intermediate_size: raw.moe_intermediate_size,
            shared_expert_intermediate_size: raw.shared_expert_intermediate_size,
            indexer_n_heads: raw.indexer_n_heads,
            indexer_kv_heads: raw.indexer_kv_heads,
            indexer_head_dim: raw.indexer_head_dim,
            indexer_budget: raw.indexer_budget,
            indexer_compress_ratio: raw.indexer_compress_ratio,
            ple_layer_indices,
            ple_embed_dim: raw.ple_embed_dim,
            ple_conv_kernel_size: raw.ple_conv_kernel_size,
            ngram_size: raw.ngram_size,
            heads_per_ngram: raw.heads_per_ngram,
            ngram_vocab_size_base: raw.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by: raw.make_ngram_vocab_size_divisible_by,
            split_ngram_parts: raw.split_ngram_parts,
        })
    }

    /// Normalized layer schedule.
    pub fn layer_types(&self) -> &[LayerType] {
        &self.layer_types
    }

    /// Zero-based PLE layer indices in sorted order.
    pub fn ple_layer_indices(&self) -> &[u16] {
        &self.ple_layer_indices
    }

    /// Validated head dimension.
    pub fn head_dim(&self) -> u64 {
        self.head_dim
    }

    /// Validated hidden width.
    pub fn hidden_size(&self) -> u64 {
        self.hidden_size
    }

    /// Validated vocabulary size.
    pub fn vocab_size(&self) -> u64 {
        self.vocab_size
    }

    /// Number of hidden layers.
    pub fn num_hidden_layers(&self) -> u16 {
        self.num_hidden_layers
    }

    /// Number of experts selected per token.
    pub fn num_experts_per_tok(&self) -> u64 {
        self.num_experts_per_tok
    }

    /// QSA indexer token budget.
    pub fn indexer_budget(&self) -> u64 {
        self.indexer_budget
    }

    /// QSA indexer compression group size.
    pub fn indexer_compress_ratio(&self) -> u64 {
        self.indexer_compress_ratio
    }

    pub fn hc_count(&self) -> u64 {
        self.hc_count
    }

    pub fn hc_lowrank(&self) -> u64 {
        self.hc_lowrank
    }

    pub fn num_attention_heads(&self) -> u64 {
        self.num_attention_heads
    }

    pub fn num_key_value_heads(&self) -> u64 {
        self.num_key_value_heads
    }

    pub fn linear_num_key_heads(&self) -> u64 {
        self.linear_num_key_heads
    }

    pub fn linear_num_value_heads(&self) -> u64 {
        self.linear_num_value_heads
    }

    pub fn linear_key_head_dim(&self) -> u64 {
        self.linear_key_head_dim
    }

    pub fn linear_value_head_dim(&self) -> u64 {
        self.linear_value_head_dim
    }

    pub fn linear_conv_kernel_dim(&self) -> u64 {
        self.linear_conv_kernel_dim
    }

    pub fn num_experts(&self) -> u64 {
        self.num_experts
    }

    pub fn moe_intermediate_size(&self) -> u64 {
        self.moe_intermediate_size
    }

    pub fn shared_expert_intermediate_size(&self) -> u64 {
        self.shared_expert_intermediate_size
    }

    pub fn indexer_n_heads(&self) -> u64 {
        self.indexer_n_heads
    }

    pub fn indexer_kv_heads(&self) -> u64 {
        self.indexer_kv_heads
    }

    pub fn indexer_head_dim(&self) -> u64 {
        self.indexer_head_dim
    }

    pub fn ple_embed_dim(&self) -> u64 {
        self.ple_embed_dim
    }

    pub fn ple_conv_kernel_size(&self) -> u64 {
        self.ple_conv_kernel_size
    }

    pub fn ngram_size(&self) -> u64 {
        self.ngram_size
    }

    pub fn heads_per_ngram(&self) -> u64 {
        self.heads_per_ngram
    }

    pub fn ngram_vocab_size_base(&self) -> u64 {
        self.ngram_vocab_size_base
    }

    pub fn make_ngram_vocab_size_divisible_by(&self) -> u64 {
        self.make_ngram_vocab_size_divisible_by
    }

    pub fn split_ngram_parts(&self) -> u64 {
        self.split_ngram_parts
    }
}
