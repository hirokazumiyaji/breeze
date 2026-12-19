//! Dense weight storage for the Muse Glimmer 1.5 text model.

use alloc::vec::Vec;

use crate::ModelError;

use super::config::MuseGlimmerConfig;

/// Weights for one decoder layer (row-major linear matrices).
pub struct MuseLayerWeights {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub pre_feedforward_layernorm: Vec<f32>,
    pub post_feedforward_layernorm: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub attention_gate: Vec<f32>,
    pub mlp_gate: Vec<f32>,
    pub mlp_up: Vec<f32>,
    pub mlp_down: Vec<f32>,
}

/// Complete text-model weights.
pub struct MuseWeights {
    pub embed_tokens: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub layers: Vec<MuseLayerWeights>,
}

fn product(left: usize, right: usize) -> Result<usize, ModelError> {
    left.checked_mul(right).ok_or(ModelError::InvalidWeights)
}

fn expect_len(actual: usize, expected: usize) -> Result<(), ModelError> {
    if actual == expected {
        Ok(())
    } else {
        Err(ModelError::InvalidWeights)
    }
}

impl MuseWeights {
    /// Validate every dense matrix and norm vector against the configuration.
    pub fn validate(&self, config: &MuseGlimmerConfig) -> Result<(), ModelError> {
        let hidden = config.hidden_size();
        let intermediate = config.intermediate_size();
        let vocab = config.vocab_size();
        let q_dim = product(config.num_attention_heads(), config.head_dim())?;
        let kv_dim = product(config.num_key_value_heads(), config.head_dim())?;
        expect_len(self.embed_tokens.len(), product(vocab, hidden)?)?;
        expect_len(self.lm_head.len(), product(vocab, hidden)?)?;
        expect_len(self.final_norm.len(), hidden)?;
        if self.layers.len() != config.num_hidden_layers() {
            return Err(ModelError::InvalidWeights);
        }
        for layer in &self.layers {
            expect_len(layer.input_layernorm.len(), hidden)?;
            expect_len(layer.post_attention_layernorm.len(), hidden)?;
            expect_len(layer.pre_feedforward_layernorm.len(), hidden)?;
            expect_len(layer.post_feedforward_layernorm.len(), hidden)?;
            expect_len(layer.q_proj.len(), product(q_dim, hidden)?)?;
            expect_len(layer.k_proj.len(), product(kv_dim, hidden)?)?;
            expect_len(layer.v_proj.len(), product(kv_dim, hidden)?)?;
            expect_len(layer.o_proj.len(), product(hidden, q_dim)?)?;
            expect_len(layer.attention_gate.len(), product(q_dim, hidden)?)?;
            expect_len(layer.mlp_gate.len(), product(intermediate, hidden)?)?;
            expect_len(layer.mlp_up.len(), product(intermediate, hidden)?)?;
            expect_len(layer.mlp_down.len(), product(hidden, intermediate)?)?;
        }
        Ok(())
    }
}
