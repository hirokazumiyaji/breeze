//! Dense and packed-INT4 weight storage for the Muse Glimmer 1.5 text model.

use alloc::vec::Vec;

use breeze_core::quant::f16_to_f32;

use crate::ModelError;

use super::config::MuseGlimmerConfig;

/// Packed INT4 (fractional_q4) matrix from the Muse Glimmer 1.5 QAD checkpoint.
///
/// Layout follows `packed_quant_config.json`: packed nibbles are row-major with
/// the low nibble holding the even column, and each group of 256 columns has a
/// float16 scale and fractional offset.
pub struct MuseQuantMatrix {
    rows: usize,
    columns: usize,
    group: usize,
    packed: Vec<u8>,
    scales: Vec<u16>,
    offsets: Vec<u16>,
}

impl MuseQuantMatrix {
    pub const GROUP_SIZE: usize = 256;

    pub fn new(
        rows: usize,
        columns: usize,
        packed: Vec<u8>,
        scales: Vec<u16>,
        offsets: Vec<u16>,
    ) -> Result<Self, ModelError> {
        if rows == 0 || columns == 0 || columns % Self::GROUP_SIZE != 0 {
            return Err(ModelError::InvalidWeights);
        }
        let groups = columns / Self::GROUP_SIZE;
        if packed.len()
            != rows
                .checked_mul(columns / 2)
                .ok_or(ModelError::InvalidWeights)?
            || scales.len() != rows.checked_mul(groups).ok_or(ModelError::InvalidWeights)?
            || offsets.len() != scales.len()
        {
            return Err(ModelError::InvalidWeights);
        }
        Ok(Self {
            rows,
            columns,
            group: Self::GROUP_SIZE,
            packed,
            scales,
            offsets,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    fn dequant_group(&self, row: usize, group: usize) -> Result<(u16, u16), ModelError> {
        let groups = self.columns / self.group;
        let index = row
            .checked_mul(groups)
            .and_then(|value| value.checked_add(group))
            .ok_or(ModelError::InvalidWeights)?;
        Ok((self.scales[index], self.offsets[index]))
    }

    fn dequant_pair(scale_bits: u16, offset_bits: u16, byte: u8) -> (f32, f32) {
        let scale = f16_to_f32(scale_bits);
        let offset = f16_to_f32(offset_bits);
        (
            (f32::from(byte & 0x0f) + offset) * scale,
            (f32::from(byte >> 4) + offset) * scale,
        )
    }

    fn row_values(&self, row: usize) -> Result<Vec<f32>, ModelError> {
        if row >= self.rows {
            return Err(ModelError::InvalidInput);
        }
        let groups = self.columns / self.group;
        let mut values = Vec::with_capacity(self.columns);
        for group in 0..groups {
            let (scale, offset) = self.dequant_group(row, group)?;
            let start = row * (self.columns / 2) + group * (self.group / 2);
            for byte in &self.packed[start..start + self.group / 2] {
                let (even, odd) = Self::dequant_pair(scale, offset, *byte);
                values.push(even);
                values.push(odd);
            }
        }
        Ok(values)
    }

    fn matvec(&self, input: &[f32], output: &mut [f32]) -> Result<(), ModelError> {
        if input.len() != self.columns || output.len() != self.rows {
            return Err(ModelError::InvalidInput);
        }
        let groups = self.columns / self.group;
        for (row, target) in output.iter_mut().enumerate() {
            let mut total = 0.0_f32;
            for group in 0..groups {
                let (scale_bits, offset_bits) = self.dequant_group(row, group)?;
                let start = row * (self.columns / 2) + group * (self.group / 2);
                let input_start = group * self.group;
                for (pair, byte) in self.packed[start..start + self.group / 2]
                    .iter()
                    .enumerate()
                {
                    let (even, odd) = Self::dequant_pair(scale_bits, offset_bits, *byte);
                    let column = input_start + pair * 2;
                    total += even * input[column] + odd * input[column + 1];
                }
            }
            *target = total;
        }
        Ok(())
    }
}

/// One text weight matrix, either dense f32 or packed INT4.
pub enum MuseMatrix {
    Dense(Vec<f32>),
    Quant(MuseQuantMatrix),
}

impl MuseMatrix {
    pub fn dense(values: Vec<f32>) -> Self {
        Self::Dense(values)
    }

    pub fn rows_columns(&self, rows: usize, columns: usize) -> Result<(), ModelError> {
        match self {
            Self::Dense(values) => {
                if values.len()
                    == rows
                        .checked_mul(columns)
                        .ok_or(ModelError::InvalidWeights)?
                {
                    Ok(())
                } else {
                    Err(ModelError::InvalidWeights)
                }
            }
            Self::Quant(matrix) => {
                if matrix.rows() == rows && matrix.columns() == columns {
                    Ok(())
                } else {
                    Err(ModelError::InvalidWeights)
                }
            }
        }
    }

    pub fn row(&self, row: usize, columns: usize) -> Result<Vec<f32>, ModelError> {
        if row >= self.rows(columns)? {
            return Err(ModelError::InvalidInput);
        }
        match self {
            Self::Dense(values) => {
                let start = row.checked_mul(columns).ok_or(ModelError::InvalidInput)?;
                let end = start.checked_add(columns).ok_or(ModelError::InvalidInput)?;
                if end > values.len() {
                    return Err(ModelError::InvalidInput);
                }
                let mut output = Vec::with_capacity(columns);
                output.extend_from_slice(&values[start..end]);
                Ok(output)
            }
            Self::Quant(matrix) => matrix.row_values(row),
        }
    }

    fn rows(&self, columns: usize) -> Result<usize, ModelError> {
        match self {
            Self::Dense(values) => {
                if columns == 0 || values.len() % columns != 0 {
                    Err(ModelError::InvalidWeights)
                } else {
                    Ok(values.len() / columns)
                }
            }
            Self::Quant(matrix) => {
                if matrix.columns() != columns {
                    Err(ModelError::InvalidWeights)
                } else {
                    Ok(matrix.rows())
                }
            }
        }
    }

    pub fn matvec(&self, input: &[f32], output: &mut [f32]) -> Result<(), ModelError> {
        match self {
            Self::Dense(values) => {
                let columns = input.len();
                if columns == 0 || output.len().checked_mul(columns) != Some(values.len()) {
                    return Err(ModelError::InvalidInput);
                }
                for (row, target) in output.iter_mut().enumerate() {
                    let base = row * columns;
                    let mut total = 0.0_f32;
                    for (column, value) in input.iter().enumerate() {
                        total += values[base + column] * *value;
                    }
                    *target = total;
                }
                Ok(())
            }
            Self::Quant(matrix) => matrix.matvec(input, output),
        }
    }

    pub fn quantized_len(&self) -> usize {
        match self {
            Self::Dense(values) => values.len(),
            Self::Quant(matrix) => matrix.packed.len() + matrix.scales.len() + matrix.offsets.len(),
        }
    }
}

/// Weights for one decoder layer.
pub struct MuseLayerWeights {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub pre_feedforward_layernorm: Vec<f32>,
    pub post_feedforward_layernorm: Vec<f32>,
    pub q_proj: MuseMatrix,
    pub k_proj: MuseMatrix,
    pub v_proj: MuseMatrix,
    pub o_proj: MuseMatrix,
    pub attention_gate: MuseMatrix,
    pub mlp_gate: MuseMatrix,
    pub mlp_up: MuseMatrix,
    pub mlp_down: MuseMatrix,
}

/// Complete text-model weights.
pub struct MuseWeights {
    pub embed_tokens: MuseMatrix,
    pub lm_head: MuseMatrix,
    pub final_norm: Vec<f32>,
    pub layers: Vec<MuseLayerWeights>,
}

fn expect_len(actual: usize, expected: usize) -> Result<(), ModelError> {
    if actual == expected {
        Ok(())
    } else {
        Err(ModelError::InvalidWeights)
    }
}

impl MuseWeights {
    /// Validate every matrix and norm vector against the configuration.
    pub fn validate(&self, config: &MuseGlimmerConfig) -> Result<(), ModelError> {
        let hidden = config.hidden_size();
        let intermediate = config.intermediate_size();
        let vocab = config.vocab_size();
        let q_dim = config
            .num_attention_heads()
            .checked_mul(config.head_dim())
            .ok_or(ModelError::InvalidWeights)?;
        let kv_dim = config
            .num_key_value_heads()
            .checked_mul(config.head_dim())
            .ok_or(ModelError::InvalidWeights)?;
        self.embed_tokens.rows_columns(vocab, hidden)?;
        self.lm_head.rows_columns(vocab, hidden)?;
        expect_len(self.final_norm.len(), hidden)?;
        if self.layers.len() != config.num_hidden_layers() {
            return Err(ModelError::InvalidWeights);
        }
        for layer in &self.layers {
            expect_len(layer.input_layernorm.len(), hidden)?;
            expect_len(layer.post_attention_layernorm.len(), hidden)?;
            expect_len(layer.pre_feedforward_layernorm.len(), hidden)?;
            expect_len(layer.post_feedforward_layernorm.len(), hidden)?;
            layer.q_proj.rows_columns(q_dim, hidden)?;
            layer.k_proj.rows_columns(kv_dim, hidden)?;
            layer.v_proj.rows_columns(kv_dim, hidden)?;
            layer.o_proj.rows_columns(hidden, q_dim)?;
            layer.attention_gate.rows_columns(q_dim, hidden)?;
            layer.mlp_gate.rows_columns(intermediate, hidden)?;
            layer.mlp_up.rows_columns(intermediate, hidden)?;
            layer.mlp_down.rows_columns(hidden, intermediate)?;
        }
        Ok(())
    }
}
