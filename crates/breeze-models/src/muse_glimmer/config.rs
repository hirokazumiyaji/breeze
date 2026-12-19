//! Validated Muse Glimmer 1.5 text configuration.

use alloc::string::String;
use alloc::vec::Vec;

/// Configuration validation failure.
#[derive(Debug, PartialEq, Eq)]
pub enum ConfigError {
    InvalidArchitecture,
    InvalidOuterModel,
    InvalidTextModel,
    UnsupportedDtype,
    TiedEmbeddings,
    AttentionBias,
    UnsupportedActivation,
    InvalidLayerCount,
    InvalidLayerTypes,
    UnsupportedLayerType,
    InvalidDimension,
    InvalidHeadCount,
    InvalidNorm,
    InvalidRope,
    InvalidSoftcap,
    DimensionOverflow,
}

impl core::fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidArchitecture => formatter.write_str("unsupported outer architecture"),
            Self::InvalidOuterModel => formatter.write_str("outer model_type is not muse_glimmer"),
            Self::InvalidTextModel => {
                formatter.write_str("text_config model_type is not muse_glimmer_text")
            }
            Self::UnsupportedDtype => formatter.write_str("source dtype is not bfloat16"),
            Self::TiedEmbeddings => formatter.write_str("tied LM head is unsupported"),
            Self::AttentionBias => formatter.write_str("attention bias is unsupported"),
            Self::UnsupportedActivation => formatter.write_str("only silu activation is supported"),
            Self::InvalidLayerCount => formatter.write_str("invalid layer count"),
            Self::InvalidLayerTypes => formatter.write_str("layer_types length mismatch"),
            Self::UnsupportedLayerType => formatter.write_str("unsupported layer type"),
            Self::InvalidDimension => formatter.write_str("dimension must be positive"),
            Self::InvalidHeadCount => formatter.write_str("invalid attention head count"),
            Self::InvalidNorm => formatter.write_str("invalid normalization epsilon"),
            Self::InvalidRope => formatter.write_str("invalid rotary configuration"),
            Self::InvalidSoftcap => formatter.write_str("invalid logit softcap or scaling"),
            Self::DimensionOverflow => formatter.write_str("dimension arithmetic overflowed"),
        }
    }
}

impl core::error::Error for ConfigError {}

/// One text attention layer kind.
#[derive(Debug, PartialEq, Eq)]
pub enum LayerType {
    Sliding,
    Full,
}

/// Raw text configuration parsed from `config.json`.
#[derive(Debug)]
pub struct RawMuseGlimmerConfig {
    pub architectures: Vec<String>,
    pub outer_model_type: String,
    pub text_model_type: String,
    pub dtype: String,
    pub tie_word_embeddings: bool,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_hidden_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub hidden_activation: String,
    pub max_position_embeddings: u64,
    pub rms_norm_eps: f64,
    pub post_norm_eps: f64,
    pub sliding_window: u64,
    pub attention_bias: bool,
    pub layer_types: Vec<String>,
    pub layer_rope_theta: Vec<f64>,
    pub rope_theta: f64,
    pub final_logit_softcapping: f64,
    pub qk_scale_factor: f64,
    pub output_multiplier: f64,
}

/// Validated Muse Glimmer 1.5 text configuration.
#[derive(Debug)]
pub struct MuseGlimmerConfig {
    pub(crate) vocab_size: u64,
    pub(crate) hidden_size: u64,
    pub(crate) intermediate_size: u64,
    pub(crate) num_hidden_layers: u16,
    pub(crate) num_attention_heads: u64,
    pub(crate) num_key_value_heads: u64,
    pub(crate) head_dim: u64,
    pub(crate) max_position_embeddings: u64,
    pub(crate) rms_norm_eps: f32,
    pub(crate) post_norm_eps: f32,
    pub(crate) sliding_window: u64,
    pub(crate) layer_types: Vec<LayerType>,
    pub(crate) layer_rope_theta: Vec<f32>,
    pub(crate) final_logit_softcapping: f32,
    pub(crate) qk_scale_factor: f32,
    pub(crate) output_multiplier: f32,
}

fn positive(value: u64) -> Result<(), ConfigError> {
    if value == 0 {
        Err(ConfigError::InvalidDimension)
    } else {
        Ok(())
    }
}

fn checked_product(left: u64, right: u64) -> Result<u64, ConfigError> {
    left.checked_mul(right)
        .ok_or(ConfigError::DimensionOverflow)
}

fn project_dimension(count: u64, head_dim: u64) -> Result<u64, ConfigError> {
    checked_product(count, head_dim)
}

impl MuseGlimmerConfig {
    pub fn new(raw: RawMuseGlimmerConfig) -> Result<Self, ConfigError> {
        if raw.architectures.is_empty()
            || !raw.architectures.iter().any(|architecture| {
                architecture == "MuseGlimmerForConditionalGeneration"
                    || architecture == "MuseGlimmerForCausalLM"
            })
        {
            return Err(ConfigError::InvalidArchitecture);
        }
        if raw.outer_model_type != "muse_glimmer" {
            return Err(ConfigError::InvalidOuterModel);
        }
        if raw.text_model_type != "muse_glimmer_text" {
            return Err(ConfigError::InvalidTextModel);
        }
        if raw.dtype != "bfloat16" {
            return Err(ConfigError::UnsupportedDtype);
        }
        if raw.tie_word_embeddings {
            return Err(ConfigError::TiedEmbeddings);
        }
        if raw.attention_bias {
            return Err(ConfigError::AttentionBias);
        }
        if raw.hidden_activation != "silu" {
            return Err(ConfigError::UnsupportedActivation);
        }
        for dimension in [
            raw.vocab_size,
            raw.hidden_size,
            raw.intermediate_size,
            raw.num_hidden_layers,
            raw.num_attention_heads,
            raw.num_key_value_heads,
            raw.head_dim,
            raw.max_position_embeddings,
            raw.sliding_window,
        ] {
            positive(dimension)?;
        }
        if raw.num_hidden_layers > u64::from(u16::MAX) {
            return Err(ConfigError::InvalidLayerCount);
        }
        if raw.hidden_size % raw.num_attention_heads != 0 {
            return Err(ConfigError::InvalidDimension);
        }
        if raw.num_attention_heads % raw.num_key_value_heads != 0 {
            return Err(ConfigError::InvalidHeadCount);
        }
        project_dimension(raw.num_attention_heads, raw.head_dim)?;
        project_dimension(raw.num_key_value_heads, raw.head_dim)?;
        if !raw.rms_norm_eps.is_finite() || raw.rms_norm_eps <= 0.0 {
            return Err(ConfigError::InvalidNorm);
        }
        if !raw.post_norm_eps.is_finite() || raw.post_norm_eps <= 0.0 {
            return Err(ConfigError::InvalidNorm);
        }
        if !raw.rope_theta.is_finite() || raw.rope_theta <= 0.0 {
            return Err(ConfigError::InvalidRope);
        }
        if !raw.final_logit_softcapping.is_finite() || raw.final_logit_softcapping <= 0.0 {
            return Err(ConfigError::InvalidSoftcap);
        }
        if !raw.qk_scale_factor.is_finite() || raw.qk_scale_factor <= 0.0 {
            return Err(ConfigError::InvalidSoftcap);
        }
        if !raw.output_multiplier.is_finite() || raw.output_multiplier <= 0.0 {
            return Err(ConfigError::InvalidSoftcap);
        }
        let layers =
            usize::try_from(raw.num_hidden_layers).map_err(|_| ConfigError::DimensionOverflow)?;
        let layer_types = if raw.layer_types.is_empty() {
            let mut derived = Vec::with_capacity(layers);
            for index in 0..layers {
                if (layers - 1 - index) % 4 == 0 {
                    derived.push(LayerType::Full);
                } else {
                    derived.push(LayerType::Sliding);
                }
            }
            derived
        } else {
            if raw.layer_types.len() != layers {
                return Err(ConfigError::InvalidLayerTypes);
            }
            let mut parsed = Vec::with_capacity(layers);
            for name in &raw.layer_types {
                match name.as_str() {
                    "sliding_attention" => parsed.push(LayerType::Sliding),
                    "full_attention" => parsed.push(LayerType::Full),
                    _ => return Err(ConfigError::UnsupportedLayerType),
                }
            }
            parsed
        };
        let layer_rope_theta = if raw.layer_rope_theta.is_empty() {
            let mut derived = Vec::with_capacity(layers);
            for (index, layer) in layer_types.iter().enumerate() {
                if *layer == LayerType::Full && (layers - 1 - index) % 4 == 0 {
                    derived.push(0.0_f32);
                } else {
                    derived.push(raw.rope_theta as f32);
                }
            }
            derived
        } else {
            if raw.layer_rope_theta.len() != layers {
                return Err(ConfigError::InvalidLayerTypes);
            }
            let mut parsed = Vec::with_capacity(layers);
            for theta in &raw.layer_rope_theta {
                if !theta.is_finite() || *theta < 0.0 {
                    return Err(ConfigError::InvalidRope);
                }
                parsed.push(*theta as f32);
            }
            parsed
        };
        Ok(Self {
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers as u16,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            max_position_embeddings: raw.max_position_embeddings,
            rms_norm_eps: raw.rms_norm_eps as f32,
            post_norm_eps: raw.post_norm_eps as f32,
            sliding_window: raw.sliding_window,
            layer_types,
            layer_rope_theta,
            final_logit_softcapping: raw.final_logit_softcapping as f32,
            qk_scale_factor: raw.qk_scale_factor as f32,
            output_multiplier: raw.output_multiplier as f32,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size as usize
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size as usize
    }

    pub fn intermediate_size(&self) -> usize {
        self.intermediate_size as usize
    }

    pub fn num_hidden_layers(&self) -> usize {
        self.num_hidden_layers as usize
    }

    pub fn num_attention_heads(&self) -> usize {
        self.num_attention_heads as usize
    }

    pub fn num_key_value_heads(&self) -> usize {
        self.num_key_value_heads as usize
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim as usize
    }

    pub fn max_position_embeddings(&self) -> usize {
        self.max_position_embeddings as usize
    }

    pub fn rms_norm_eps(&self) -> f32 {
        self.rms_norm_eps
    }

    pub fn post_norm_eps(&self) -> f32 {
        self.post_norm_eps
    }

    pub fn sliding_window(&self) -> usize {
        self.sliding_window as usize
    }

    pub fn layer_types(&self) -> &[LayerType] {
        &self.layer_types
    }

    pub fn layer_rope_theta(&self) -> &[f32] {
        &self.layer_rope_theta
    }

    pub fn final_logit_softcapping(&self) -> f32 {
        self.final_logit_softcapping
    }

    pub fn qk_scale_factor(&self) -> f32 {
        self.qk_scale_factor
    }

    pub fn output_multiplier(&self) -> f32 {
        self.output_multiplier
    }
}
