//! Recurrent GDN layer with chunk-stable FP32 state.

use alloc::vec;
use alloc::vec::Vec;

use super::math::{
    bf16_round, exp_f32, linear_bf16, sigmoid_f32, silu_f32, softplus_f32, sqrt_f64,
};

/// Token-major activation matrix used by the model operators.
pub struct Activations {
    tokens: usize,
    width: usize,
    values: Vec<f32>,
}

impl Activations {
    pub fn new(tokens: usize, width: usize, values: Vec<f32>) -> Result<Self, GdnError> {
        let expected = tokens
            .checked_mul(width)
            .ok_or(GdnError::InvalidDimensions)?;
        if width == 0 || values.len() != expected {
            return Err(GdnError::InvalidDimensions);
        }
        Ok(Self {
            tokens,
            width,
            values,
        })
    }

    pub(crate) fn from_validated(tokens: usize, width: usize, values: Vec<f32>) -> Self {
        Self {
            tokens,
            width,
            values,
        }
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }
}

/// Output gate activation for gated RMS normalization.
#[derive(Debug, PartialEq, Eq)]
pub enum GdnGate {
    Sigmoid,
    Silu,
}

/// Shape parameters for one GDN layer.
#[derive(Debug, PartialEq, Eq)]
pub struct GdnShape {
    pub hidden: usize,
    pub key_heads: usize,
    pub key_head_dim: usize,
    pub value_heads: usize,
    pub value_head_dim: usize,
    pub conv_kernel: usize,
}

/// GDN weights for one layer.
pub struct GdnWeights {
    in_proj_qkv: Vec<f32>,
    in_proj_z: Vec<f32>,
    in_proj_b: Vec<f32>,
    in_proj_a: Vec<f32>,
    conv1d: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    out_proj: Vec<f32>,
}

impl GdnWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_proj_qkv: Vec<f32>,
        in_proj_z: Vec<f32>,
        in_proj_b: Vec<f32>,
        in_proj_a: Vec<f32>,
        conv1d: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        norm: Vec<f32>,
        out_proj: Vec<f32>,
    ) -> Self {
        Self {
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            conv1d,
            a_log,
            dt_bias,
            norm,
            out_proj,
        }
    }
}

/// GDN failures.
#[derive(Debug, PartialEq, Eq)]
pub enum GdnError {
    InvalidDimensions,
    InvalidWeights,
    InvalidActivations,
    NonFinite,
}

impl core::fmt::Display for GdnError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDimensions => formatter.write_str("GDN dimensions are invalid"),
            Self::InvalidWeights => formatter.write_str("GDN weights are invalid"),
            Self::InvalidActivations => formatter.write_str("GDN activations are invalid"),
            Self::NonFinite => formatter.write_str("GDN values must be finite"),
        }
    }
}

impl core::error::Error for GdnError {}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

/// Recurrent and convolution state for one GDN layer.
pub struct GdnState {
    weights: GdnWeights,
    shape: GdnShape,
    gate: GdnGate,
    epsilon: f32,
    conv_state: Vec<f32>,
    recurrent_state: Vec<f32>,
    cursor: usize,
    proj_qkv: Vec<f32>,
    proj_z: Vec<f32>,
    proj_b: Vec<f32>,
    proj_a: Vec<f32>,
    convolved: Vec<f32>,
    q_normed: Vec<f32>,
    k_normed: Vec<f32>,
    core: Vec<f32>,
    normalized: Vec<f32>,
    delta: Vec<f32>,
    projected_row: Vec<f32>,
}

impl GdnState {
    pub fn new(
        weights: GdnWeights,
        shape: GdnShape,
        gate: GdnGate,
        epsilon: f32,
    ) -> Result<Self, GdnError> {
        if shape.hidden == 0
            || shape.key_heads == 0
            || shape.key_head_dim == 0
            || shape.value_heads == 0
            || shape.value_head_dim == 0
            || shape.conv_kernel == 0
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(GdnError::InvalidDimensions);
        }
        if shape.value_heads % shape.key_heads != 0 {
            return Err(GdnError::InvalidDimensions);
        }
        let key_dim = shape
            .key_heads
            .checked_mul(shape.key_head_dim)
            .ok_or(GdnError::InvalidDimensions)?;
        let value_dim = shape
            .value_heads
            .checked_mul(shape.value_head_dim)
            .ok_or(GdnError::InvalidDimensions)?;
        let conv_dim = key_dim
            .checked_mul(2)
            .and_then(|value| value.checked_add(value_dim))
            .ok_or(GdnError::InvalidDimensions)?;
        let conv_state_len = (shape.conv_kernel - 1)
            .checked_mul(conv_dim)
            .ok_or(GdnError::InvalidDimensions)?;
        let hidden = shape.hidden;
        let value_heads = shape.value_heads;
        let value_head_dim = shape.value_head_dim;
        let recurrent_len = shape
            .value_heads
            .checked_mul(shape.key_head_dim)
            .and_then(|value| value.checked_mul(shape.value_head_dim))
            .ok_or(GdnError::InvalidDimensions)?;
        if weights.in_proj_qkv.len()
            != conv_dim
                .checked_mul(shape.hidden)
                .ok_or(GdnError::InvalidWeights)?
            || weights.in_proj_z.len()
                != value_dim
                    .checked_mul(shape.hidden)
                    .ok_or(GdnError::InvalidWeights)?
            || weights.in_proj_b.len()
                != shape
                    .value_heads
                    .checked_mul(shape.hidden)
                    .ok_or(GdnError::InvalidWeights)?
            || weights.in_proj_a.len()
                != shape
                    .value_heads
                    .checked_mul(shape.hidden)
                    .ok_or(GdnError::InvalidWeights)?
            || weights.conv1d.len()
                != conv_dim
                    .checked_mul(shape.conv_kernel)
                    .ok_or(GdnError::InvalidWeights)?
            || weights.a_log.len() != shape.value_heads
            || weights.dt_bias.len() != shape.value_heads
            || weights.norm.len() != shape.value_head_dim
            || weights.out_proj.len()
                != shape
                    .hidden
                    .checked_mul(value_dim)
                    .ok_or(GdnError::InvalidWeights)?
            || !finite(&weights.in_proj_qkv)
            || !finite(&weights.in_proj_z)
            || !finite(&weights.in_proj_b)
            || !finite(&weights.in_proj_a)
            || !finite(&weights.conv1d)
            || !finite(&weights.a_log)
            || !finite(&weights.dt_bias)
            || !finite(&weights.norm)
            || !finite(&weights.out_proj)
        {
            return Err(GdnError::InvalidWeights);
        }
        Ok(Self {
            weights,
            shape,
            gate,
            epsilon,
            conv_state: vec![0.0_f32; conv_state_len],
            recurrent_state: vec![0.0_f32; recurrent_len],
            cursor: 0,
            proj_qkv: vec![0.0_f32; conv_dim],
            proj_z: vec![0.0_f32; value_dim],
            proj_b: vec![0.0_f32; value_heads],
            proj_a: vec![0.0_f32; value_heads],
            convolved: vec![0.0_f32; conv_dim],
            q_normed: vec![0.0_f32; key_dim],
            k_normed: vec![0.0_f32; key_dim],
            core: vec![0.0_f32; value_dim],
            normalized: vec![0.0_f32; value_dim],
            delta: vec![0.0_f32; value_head_dim],
            projected_row: vec![0.0_f32; hidden],
        })
    }

    pub fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.recurrent_state.fill(0.0);
        self.cursor = 0;
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn conv_state(&self) -> &[f32] {
        &self.conv_state
    }

    pub fn recurrent_state(&self) -> &[f32] {
        &self.recurrent_state
    }

    pub fn state_bytes(&self) -> Vec<u8> {
        let mut bytes =
            Vec::with_capacity(8 + (self.conv_state.len() + self.recurrent_state.len()) * 4);
        bytes.extend_from_slice(&(self.cursor as u64).to_le_bytes());
        for value in &self.conv_state {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        for value in &self.recurrent_state {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        bytes
    }

    pub fn validate_state(&self, bytes: &[u8]) -> Result<usize, GdnError> {
        let expected = (self.conv_state.len() + self.recurrent_state.len())
            .checked_mul(4)
            .and_then(|value| value.checked_add(8))
            .ok_or(GdnError::InvalidDimensions)?;
        if bytes.len() != expected {
            return Err(GdnError::InvalidDimensions);
        }
        let mut cursor_bytes = [0_u8; 8];
        cursor_bytes.copy_from_slice(&bytes[..8]);
        let cursor = usize::try_from(u64::from_le_bytes(cursor_bytes))
            .map_err(|_| GdnError::InvalidDimensions)?;
        for chunk in bytes[8..].chunks_exact(4) {
            let value =
                f32::from_bits(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            if !value.is_finite() {
                return Err(GdnError::NonFinite);
            }
        }
        Ok(cursor)
    }

    pub fn restore_state(&mut self, bytes: &[u8]) -> Result<(), GdnError> {
        let cursor = self.validate_state(bytes)?;
        let mut offset = 8;
        for value in &mut self.conv_state {
            let mut chunk = [0_u8; 4];
            chunk.copy_from_slice(&bytes[offset..offset + 4]);
            offset += 4;
            *value = f32::from_bits(u32::from_le_bytes(chunk));
        }
        for value in &mut self.recurrent_state {
            let mut chunk = [0_u8; 4];
            chunk.copy_from_slice(&bytes[offset..offset + 4]);
            offset += 4;
            *value = f32::from_bits(u32::from_le_bytes(chunk));
        }
        self.cursor = cursor;
        Ok(())
    }

    fn process_token(&mut self, row: &[f32]) -> Result<(), GdnError> {
        let shape = &self.shape;
        let key_dim = shape.key_heads * shape.key_head_dim;
        let value_dim = shape.value_heads * shape.value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        linear_bf16(&self.weights.in_proj_qkv, &mut self.proj_qkv, row);
        linear_bf16(&self.weights.in_proj_z, &mut self.proj_z, row);
        linear_bf16(&self.weights.in_proj_b, &mut self.proj_b, row);
        linear_bf16(&self.weights.in_proj_a, &mut self.proj_a, row);
        let state_rows = shape.conv_kernel - 1;
        for channel in 0..conv_dim {
            let mut total = 0.0_f32;
            for lag in 0..shape.conv_kernel {
                let source = if lag == 0 {
                    self.proj_qkv[channel]
                } else {
                    let state_row = state_rows - lag;
                    self.conv_state[state_row * conv_dim + channel]
                };
                let coefficient = self.weights.conv1d
                    [channel * shape.conv_kernel + (shape.conv_kernel - 1 - lag)];
                total += coefficient * source;
            }
            self.convolved[channel] = bf16_round(silu_f32(bf16_round(total)));
        }
        let key_scale = (1.0_f64 / sqrt_f64(shape.key_head_dim as f64)) as f32;
        for head in 0..shape.key_heads {
            let start = head * shape.key_head_dim;
            let mut q_sum = 0.0_f32;
            let mut k_sum = 0.0_f32;
            for index in 0..shape.key_head_dim {
                let q_value = self.convolved[start + index];
                let k_value = self.convolved[key_dim + start + index];
                q_sum += q_value * q_value;
                k_sum += k_value * k_value;
            }
            let q_norm = sqrt_f64((q_sum + 1e-6) as f64);
            let k_norm = sqrt_f64((k_sum + 1e-6) as f64);
            for index in 0..shape.key_head_dim {
                let q_value = self.convolved[start + index];
                let k_value = self.convolved[key_dim + start + index];
                let normalized_q = (q_value as f64 / q_norm) as f32;
                self.q_normed[start + index] = (normalized_q as f64 * key_scale as f64) as f32;
                self.k_normed[start + index] = (k_value as f64 / k_norm) as f32;
            }
        }
        let group_ratio = shape.value_heads / shape.key_heads;
        let value_offset_raw = key_dim * 2;
        for head in 0..shape.value_heads {
            let group = head / group_ratio;
            let key_start = group * shape.key_head_dim;
            let value_start = head * shape.value_head_dim;
            let state_start = head * shape.key_head_dim * shape.value_head_dim;
            let a_value = self.proj_a[head] + self.weights.dt_bias[head];
            let exp_a = exp_f32(self.weights.a_log[head]);
            let decay = exp_f32(-(exp_a * softplus_f32(a_value)));
            let beta = bf16_round(sigmoid_f32(self.proj_b[head]));
            for value in &mut self.recurrent_state
                [state_start..state_start + shape.key_head_dim * shape.value_head_dim]
            {
                *value *= decay;
            }
            for column in 0..shape.value_head_dim {
                let mut memory = 0.0_f32;
                for index in 0..shape.key_head_dim {
                    memory += self.k_normed[key_start + index]
                        * self.recurrent_state[state_start + index * shape.value_head_dim + column];
                }
                let value = self.convolved[value_offset_raw + value_start + column];
                self.delta[column] = (value - memory) * beta;
            }
            for index in 0..shape.key_head_dim {
                let key = self.k_normed[key_start + index];
                let row_start = state_start + index * shape.value_head_dim;
                for column in 0..shape.value_head_dim {
                    self.recurrent_state[row_start + column] += key * self.delta[column];
                }
            }
            for column in 0..shape.value_head_dim {
                let mut output = 0.0_f32;
                for index in 0..shape.key_head_dim {
                    output += self.q_normed[key_start + index]
                        * self.recurrent_state[state_start + index * shape.value_head_dim + column];
                }
                self.core[value_start + column] = bf16_round(output);
            }
        }
        for head in 0..shape.value_heads {
            let start = head * shape.value_head_dim;
            let mut variance = 0.0_f32;
            for index in 0..shape.value_head_dim {
                let value = self.core[start + index];
                variance += value * value;
            }
            variance /= shape.value_head_dim as f32;
            let inverse = (1.0_f64 / sqrt_f64((variance + self.epsilon) as f64)) as f32;
            for index in 0..shape.value_head_dim {
                let position = start + index;
                let gated = match self.gate {
                    GdnGate::Sigmoid => sigmoid_f32(self.proj_z[position]),
                    GdnGate::Silu => silu_f32(self.proj_z[position]),
                };
                let normalized = bf16_round(self.core[position] * inverse);
                let weighted = bf16_round(normalized * self.weights.norm[index]);
                self.normalized[position] = bf16_round(weighted * gated);
            }
        }
        linear_bf16(
            &self.weights.out_proj,
            &mut self.projected_row,
            &self.normalized,
        );
        if state_rows > 0 {
            self.conv_state.copy_within(conv_dim.., 0);
            let start = self.conv_state.len() - conv_dim;
            self.conv_state[start..].copy_from_slice(&self.proj_qkv);
        }
        self.cursor = self
            .cursor
            .checked_add(1)
            .ok_or(GdnError::InvalidDimensions)?;
        Ok(())
    }
}

/// Run GDN over a chunk of hidden activations.
pub fn gdn(state: &mut GdnState, input: &Activations) -> Result<Activations, GdnError> {
    if input.width() != state.shape.hidden {
        return Err(GdnError::InvalidActivations);
    }
    if !finite(input.values()) {
        return Err(GdnError::NonFinite);
    }
    let tokens = input.tokens();
    let _ = state
        .cursor
        .checked_add(tokens)
        .ok_or(GdnError::InvalidDimensions)?;
    let mut output_values = Vec::with_capacity(
        tokens
            .checked_mul(state.shape.hidden)
            .ok_or(GdnError::InvalidDimensions)?,
    );
    for token in 0..tokens {
        let start = token * state.shape.hidden;
        let row = &input.values()[start..start + state.shape.hidden];
        state.process_token(row)?;
        output_values.extend_from_slice(&state.projected_row);
    }
    Activations::new(tokens, state.shape.hidden, output_values)
}
