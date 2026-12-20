//! Metal (wgpu) Muse Glimmer 1.5 forward path using Breeze affine4 GEMV.

use breeze_metal::{GemvError, GemvExecutor};
use breeze_models::muse_glimmer::config::{LayerType, MuseGlimmerConfig};
use breeze_models::qwen4::math::{
    cos_f32, exp_f32, pow_f64, sigmoid_f32, silu_f32, sin_f32, sqrt_f32,
};
use breeze_models::{Checkpoint, Logits, Model, ModelError};

use crate::backend::BackendError;
use crate::muse_backend::{LoadedMuseParts, load_muse_parts};
use crate::muse_metal::{AffineMuseWeights, ResidentMuseWeights};
use crate::muse_tokenizer::MuseTokenizer;

struct LayerCache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// Metal execution state for one Muse request.
pub struct MuseMetalState {
    position: usize,
    caches: Vec<LayerCache>,
}

impl MuseMetalState {
    pub fn position(&self) -> usize {
        self.position
    }
}

/// Muse model whose linear projections run through Breeze Metal GEMV.
pub struct MuseMetalModel {
    config: MuseGlimmerConfig,
    weights: ResidentMuseWeights,
    executor: GemvExecutor,
}

/// Loaded Metal Muse model and tokenizer.
pub struct LoadedMuseMetal {
    pub model: MuseMetalModel,
    pub tokenizer: MuseTokenizer,
}

fn rms_norm_no_scale(input: &[f32], eps: f32) -> Vec<f32> {
    let mut total = 0.0_f32;
    for value in input {
        total += *value * *value;
    }
    let inv = 1.0_f32 / sqrt_f32(total / input.len() as f32 + eps);
    let mut output = Vec::with_capacity(input.len());
    for value in input {
        output.push(*value * inv);
    }
    output
}

fn rms_norm_with_scale(input: &[f32], weight: &[f32], eps: f32, centered: bool) -> Vec<f32> {
    let mut total = 0.0_f32;
    for value in input {
        total += *value * *value;
    }
    let inv = 1.0_f32 / sqrt_f32(total / input.len() as f32 + eps);
    let mut output = Vec::with_capacity(input.len());
    for (value, scale) in input.iter().zip(weight.iter()) {
        let factor = if centered { 1.0 + *scale } else { *scale };
        output.push(*value * inv * factor);
    }
    output
}

fn head_rms_norm(values: &mut [f32], heads: usize, head_dim: usize, eps: f32, scale: f32) {
    for head in 0..heads {
        let start = head * head_dim;
        let end = start + head_dim;
        let normed = rms_norm_no_scale(&values[start..end], eps);
        for index in start..end {
            values[index] = normed[index - start] * scale;
        }
    }
}

fn apply_rope(values: &mut [f32], heads: usize, head_dim: usize, position: usize, theta: f32) {
    if theta <= 0.0 {
        return;
    }
    let half = head_dim / 2;
    let mut cos = vec![0.0_f32; head_dim];
    let mut sin = vec![0.0_f32; head_dim];
    for index in 0..head_dim {
        let frequency_index = index % half;
        let exponent = (2 * frequency_index) as f32 / head_dim as f32;
        let inverse = 1.0_f32 / pow_f64(f64::from(theta), f64::from(exponent)) as f32;
        let angle = position as f32 * inverse;
        cos[index] = cos_f32(angle);
        sin[index] = sin_f32(angle);
    }
    for head in 0..heads {
        let start = head * head_dim;
        for index in 0..half {
            let first = values[start + index];
            let second = values[start + index + half];
            values[start + index] = first * cos[index] - second * sin[index];
            values[start + index + half] = second * cos[index + half] + first * sin[index + half];
        }
    }
}

fn tanh_f32(value: f32) -> f32 {
    let magnitude = if value < 0.0 { -value } else { value };
    let exponential = exp_f32(-2.0 * magnitude);
    let result = (1.0 - exponential) / (1.0 + exponential);
    if value < 0.0 { -result } else { result }
}

fn linear(
    executor: &mut GemvExecutor,
    matrix: &mut breeze_metal::ResidentMatrix,
    input: &[f32],
    output: &mut [f32],
) -> Result<(), ModelError> {
    executor
        .linear_resident(matrix, input, output)
        .map(|_| ())
        .map_err(|error: GemvError| match error {
            GemvError::Linear(_) | GemvError::Metal(_) => ModelError::InvalidTensor,
        })
}

fn process_token(
    config: &MuseGlimmerConfig,
    weights: &mut ResidentMuseWeights,
    executor: &mut GemvExecutor,
    state: &mut MuseMetalState,
    token: u32,
) -> Result<Vec<f32>, ModelError> {
    let hidden_size = config.hidden_size();
    let vocab = config.vocab_size();
    let token_index = token as usize;
    if token_index >= vocab {
        return Err(ModelError::InvalidInput);
    }
    let embed = weights
        .embed_tokens
        .row_values(token_index)
        .map_err(|_| ModelError::InvalidInput)?;
    let mut hidden = rms_norm_no_scale(&embed, config.rms_norm_eps());
    let head_dim = config.head_dim();
    let num_heads = config.num_attention_heads();
    let num_kv = config.num_key_value_heads();
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv * head_dim;
    let position = state.position;
    let layer_count = config.num_hidden_layers();
    if state.caches.len() != layer_count {
        return Err(ModelError::InvalidState);
    }
    for layer_index in 0..layer_count {
        let layer = &mut weights.layers[layer_index];
        let normed =
            rms_norm_with_scale(&hidden, &layer.input_layernorm, config.rms_norm_eps(), true);
        let mut qkv_gate_values = vec![0.0_f32; q_dim * 2 + kv_dim * 2];
        linear(executor, &mut layer.qkv_gate, &normed, &mut qkv_gate_values)?;
        let q_end = q_dim;
        let k_end = q_end + kv_dim;
        let v_end = k_end + kv_dim;
        let gate_start = v_end;
        let mut q = Vec::with_capacity(q_dim);
        q.extend_from_slice(&qkv_gate_values[..q_end]);
        let mut k = Vec::with_capacity(kv_dim);
        k.extend_from_slice(&qkv_gate_values[q_end..k_end]);
        let mut v = Vec::with_capacity(kv_dim);
        v.extend_from_slice(&qkv_gate_values[k_end..v_end]);
        head_rms_norm(
            &mut q,
            num_heads,
            head_dim,
            config.rms_norm_eps(),
            config.qk_scale_factor(),
        );
        head_rms_norm(&mut k, num_kv, head_dim, config.rms_norm_eps(), 1.0);
        let theta = config.layer_rope_theta()[layer_index];
        if theta > 0.0 {
            apply_rope(&mut q, num_heads, head_dim, position, theta);
            apply_rope(&mut k, num_kv, head_dim, position, theta);
        }
        let cache = &mut state.caches[layer_index];
        let expected_length = position * kv_dim;
        if cache.keys.len() != expected_length || cache.values.len() != expected_length {
            return Err(ModelError::InvalidState);
        }
        cache.keys.extend_from_slice(&k);
        cache.values.extend_from_slice(&v);
        let mut attention = vec![0.0_f32; q_dim];
        let group = num_heads / num_kv;
        let scale = 1.0_f32 / sqrt_f32(head_dim as f32);
        let window = config.sliding_window();
        let first = if config.layer_types()[layer_index] == LayerType::Sliding {
            position.saturating_sub(window - 1)
        } else {
            0
        };
        let count = position + 1 - first;
        let mut scores = vec![0.0_f32; count];
        for head in 0..num_heads {
            let kv_head = head / group;
            let query_start = head * head_dim;
            for (offset, token_index) in (first..=position).enumerate() {
                let key_start = token_index * kv_dim + kv_head * head_dim;
                let mut dot = 0.0_f32;
                for dimension in 0..head_dim {
                    dot += q[query_start + dimension] * cache.keys[key_start + dimension];
                }
                scores[offset] = dot * scale;
            }
            let mut maximum = f32::NEG_INFINITY;
            for score in &scores {
                if *score > maximum {
                    maximum = *score;
                }
            }
            let mut total = 0.0_f32;
            for score in &mut scores {
                *score = exp_f32(*score - maximum);
                total += *score;
            }
            for value in &mut scores {
                *value /= total;
            }
            for (offset, token_index) in (first..=position).enumerate() {
                let value_start = token_index * kv_dim + kv_head * head_dim;
                let weight = scores[offset];
                for dimension in 0..head_dim {
                    attention[query_start + dimension] +=
                        weight * cache.values[value_start + dimension];
                }
            }
        }
        for index in 0..q_dim {
            attention[index] *= sigmoid_f32(qkv_gate_values[gate_start + index]);
        }
        let mut projected = vec![0.0_f32; hidden_size];
        linear(executor, &mut layer.o_proj, &attention, &mut projected)?;
        let post_attention = rms_norm_with_scale(
            &projected,
            &layer.post_attention_layernorm,
            config.post_norm_eps(),
            true,
        );
        for index in 0..hidden_size {
            hidden[index] += post_attention[index];
        }
        let pre_mlp = rms_norm_with_scale(
            &hidden,
            &layer.pre_feedforward_layernorm,
            config.rms_norm_eps(),
            true,
        );
        let intermediate = config.intermediate_size();
        let mut gate_up = vec![0.0_f32; intermediate * 2];
        linear(executor, &mut layer.mlp_gate_up, &pre_mlp, &mut gate_up)?;
        let mut activated = vec![0.0_f32; intermediate];
        for (index, value) in activated.iter_mut().enumerate() {
            *value = silu_f32(gate_up[index]) * gate_up[intermediate + index];
        }
        let mut down = vec![0.0_f32; hidden_size];
        linear(executor, &mut layer.mlp_down, &activated, &mut down)?;
        let post_mlp = rms_norm_with_scale(
            &down,
            &layer.post_feedforward_layernorm,
            config.post_norm_eps(),
            true,
        );
        for index in 0..hidden_size {
            hidden[index] += post_mlp[index];
        }
    }
    Ok(hidden)
}

fn push_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(bytes: &mut Vec<u8>, value: f32) {
    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
}

fn read_u64(bytes: &[u8], cursor: &mut usize) -> Result<u64, ModelError> {
    let end = cursor.checked_add(8).ok_or(ModelError::InvalidCheckpoint)?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or(ModelError::InvalidCheckpoint)?;
    let mut array = [0_u8; 8];
    array.copy_from_slice(slice);
    *cursor = end;
    Ok(u64::from_le_bytes(array))
}

fn read_f32(bytes: &[u8], cursor: &mut usize) -> Result<f32, ModelError> {
    let end = cursor.checked_add(4).ok_or(ModelError::InvalidCheckpoint)?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or(ModelError::InvalidCheckpoint)?;
    let mut array = [0_u8; 4];
    array.copy_from_slice(slice);
    *cursor = end;
    Ok(f32::from_bits(u32::from_le_bytes(array)))
}

impl MuseMetalModel {
    pub fn new(
        config: MuseGlimmerConfig,
        weights: ResidentMuseWeights,
        executor: GemvExecutor,
    ) -> Self {
        Self {
            config,
            weights,
            executor,
        }
    }

    /// Trigger Metal pipeline compilation and a first resident GEMV before use.
    pub fn warmup(&mut self) -> Result<(), ModelError> {
        if let Some(layer) = self.weights.layers.first_mut() {
            let input = vec![0.0_f32; self.config.hidden_size()];
            let rows = self.config.num_attention_heads() * self.config.head_dim() * 2
                + self.config.num_key_value_heads() * self.config.head_dim() * 2;
            let mut output = vec![0.0_f32; rows];
            linear(&mut self.executor, &mut layer.qkv_gate, &input, &mut output)?;
        }
        Ok(())
    }

    fn new_state(&self) -> MuseMetalState {
        let mut caches = Vec::with_capacity(self.config.num_hidden_layers());
        for _ in 0..self.config.num_hidden_layers() {
            caches.push(LayerCache {
                keys: Vec::new(),
                values: Vec::new(),
            });
        }
        MuseMetalState {
            position: 0,
            caches,
        }
    }

    fn checkpoint_state(&self, state: &MuseMetalState) -> Result<Checkpoint, ModelError> {
        if state.caches.len() != self.config.num_hidden_layers() {
            return Err(ModelError::InvalidState);
        }
        let mut bytes = Vec::new();
        push_u64(&mut bytes, state.position as u64);
        push_u64(&mut bytes, state.caches.len() as u64);
        for cache in &state.caches {
            push_u64(&mut bytes, cache.keys.len() as u64);
            for value in &cache.keys {
                push_f32(&mut bytes, *value);
            }
            push_u64(&mut bytes, cache.values.len() as u64);
            for value in &cache.values {
                push_f32(&mut bytes, *value);
            }
        }
        Ok(Checkpoint::new(bytes))
    }

    fn restore_state(&self, snapshot: &Checkpoint) -> Result<MuseMetalState, ModelError> {
        let bytes = snapshot.bytes();
        let mut cursor = 0_usize;
        let position = usize::try_from(read_u64(bytes, &mut cursor)?)
            .map_err(|_| ModelError::InvalidCheckpoint)?;
        let layer_count = usize::try_from(read_u64(bytes, &mut cursor)?)
            .map_err(|_| ModelError::InvalidCheckpoint)?;
        if layer_count != self.config.num_hidden_layers() {
            return Err(ModelError::InvalidCheckpoint);
        }
        let kv_dim = self.config.num_key_value_heads() * self.config.head_dim();
        let expected_length = position
            .checked_mul(kv_dim)
            .ok_or(ModelError::InvalidCheckpoint)?;
        let mut caches = Vec::with_capacity(layer_count);
        for _ in 0..layer_count {
            let keys_length = usize::try_from(read_u64(bytes, &mut cursor)?)
                .map_err(|_| ModelError::InvalidCheckpoint)?;
            if keys_length != expected_length {
                return Err(ModelError::InvalidCheckpoint);
            }
            let mut keys = Vec::with_capacity(keys_length);
            for _ in 0..keys_length {
                keys.push(read_f32(bytes, &mut cursor)?);
            }
            let values_length = usize::try_from(read_u64(bytes, &mut cursor)?)
                .map_err(|_| ModelError::InvalidCheckpoint)?;
            if values_length != expected_length {
                return Err(ModelError::InvalidCheckpoint);
            }
            let mut values = Vec::with_capacity(values_length);
            for _ in 0..values_length {
                values.push(read_f32(bytes, &mut cursor)?);
            }
            caches.push(LayerCache { keys, values });
        }
        if cursor != bytes.len() || position > self.config.max_position_embeddings() {
            return Err(ModelError::InvalidCheckpoint);
        }
        Ok(MuseMetalState { position, caches })
    }

    fn advance_inner(
        &mut self,
        state: &mut MuseMetalState,
        ids: &[u32],
    ) -> Result<Logits, ModelError> {
        if ids.is_empty() {
            return Err(ModelError::InvalidInput);
        }
        if state.caches.len() != self.config.num_hidden_layers() {
            return Err(ModelError::InvalidState);
        }
        let end_position = state
            .position
            .checked_add(ids.len())
            .ok_or(ModelError::ContextOverflow)?;
        if end_position > self.config.max_position_embeddings() {
            return Err(ModelError::ContextOverflow);
        }
        let mut last = Vec::new();
        for id in ids {
            if state.position >= self.config.max_position_embeddings() {
                return Err(ModelError::ContextOverflow);
            }
            last = process_token(
                &self.config,
                &mut self.weights,
                &mut self.executor,
                state,
                *id,
            )?;
            state.position += 1;
        }
        let hidden = rms_norm_with_scale(
            &last,
            &self.weights.final_norm,
            self.config.rms_norm_eps(),
            false,
        );
        let mut logits = vec![0.0_f32; self.config.vocab_size()];
        linear(
            &mut self.executor,
            &mut self.weights.lm_head,
            &hidden,
            &mut logits,
        )?;
        let softcap = self.config.final_logit_softcapping();
        let multiplier = self.config.output_multiplier();
        for value in &mut logits {
            let scaled = *value * multiplier / softcap;
            *value = softcap * tanh_f32(scaled);
        }
        Ok(Logits::new(logits))
    }
}

impl Model for MuseMetalModel {
    type State = MuseMetalState;

    fn start(&mut self) -> Result<Self::State, ModelError> {
        Ok(self.new_state())
    }

    fn advance(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<Logits, ModelError> {
        self.advance_inner(state, ids)
    }

    fn checkpoint(&mut self, state: &Self::State) -> Result<Checkpoint, ModelError> {
        self.checkpoint_state(state)
    }

    fn restore(&mut self, snapshot: &Checkpoint) -> Result<Self::State, ModelError> {
        self.restore_state(snapshot)
    }

    fn context_limit(&self) -> usize {
        self.config.max_position_embeddings()
    }

    fn valid_token_count(&self) -> usize {
        self.config.vocab_size()
    }
}

/// Load Muse weights and convert them to affine4 for Metal execution.
pub fn load_muse_metal(directory: &std::path::Path) -> Result<LoadedMuseMetal, BackendError> {
    let loaded_config = crate::muse_backend::load_config(directory)?;
    let gguf_path = crate::muse_gguf::find_gguf(directory)?;
    let cache = gguf_path
        .as_ref()
        .filter(|path| {
            std::fs::metadata(path)
                .map(|metadata| metadata.len() >= 1024 * 1024 * 1024)
                .unwrap_or(false)
        })
        .and_then(|path| {
            let key = crate::muse_cache::cache_key(path, &loaded_config);
            crate::muse_cache::cache_file(key).map(|file| (file, key))
        });
    let cached = cache
        .as_ref()
        .and_then(|(file, key)| crate::muse_cache::load(file, *key, &loaded_config));
    let (config, tokenizer, affine) = if let Some(affine) = cached {
        let tokenizer = MuseTokenizer::from_file(&directory.join("tokenizer.json"))
            .map_err(|error| BackendError::Io(error.to_string()))?;
        (loaded_config, tokenizer, affine)
    } else {
        let LoadedMuseParts {
            config,
            weights,
            tokenizer,
        } = load_muse_parts(directory)?;
        let affine = AffineMuseWeights::from_muse(&config, &weights)?;
        drop(weights);
        if let Some((file, key)) = cache.as_ref() {
            let _ = crate::muse_cache::save(file, *key, &config, &affine);
        }
        (config, tokenizer, affine)
    };
    let executor = GemvExecutor::open(4 * 1024 * 1024)
        .map_err(|error| BackendError::Budget(format!("Metal GEMV setup failed: {error}")))?;
    let resident = ResidentMuseWeights::from_affine(&executor, affine)?;
    let mut model = MuseMetalModel::new(config, resident, executor);
    model.warmup()?;
    Ok(LoadedMuseMetal { model, tokenizer })
}
