//! Dense and packed-INT4 weight storage for the Muse Glimmer 1.5 text model.

use alloc::vec;
use alloc::vec::Vec;

use breeze_core::quant::{bf16_to_f32, f16_to_f32, f32_to_f16};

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

/// One text weight matrix, backed by dense f32, packed INT4 or GGUF data.
pub enum MuseMatrix {
    Dense(Vec<f32>),
    Quant(MuseQuantMatrix),
    Gguf(MuseGgufMatrix),
}
/// Raw GGUF tensor data for a Muse matrix.
pub enum MuseGgufData {
    F32(Vec<f32>),
    Bf16(Vec<u8>),
    Q4K(Vec<u8>),
}

/// GGUF-backed matrix that dequantizes rows on demand.
pub struct MuseGgufMatrix {
    rows: usize,
    columns: usize,
    data: MuseGgufData,
}

fn quantize_block(values: &[f32], block: &mut [u8]) {
    let mut minimums = [0.0_f32; 8];
    let mut scales = [0.0_f32; 8];
    for (j, group) in values.chunks_exact(32).enumerate() {
        minimums[j] = -group.iter().copied().fold(0.0, f32::min);
        scales[j] = (group.iter().copied().fold(0.0, f32::max) + minimums[j]) / 15.0;
    }
    let mut step = |at: usize, values: &[f32; 8]| {
        let bits = f32_to_f16(values.iter().copied().fold(0.0, f32::max) / 63.0);
        block[at..at + 2].copy_from_slice(&bits.to_le_bytes());
        f16_to_f32(bits).max(f32::MIN_POSITIVE)
    };
    let (d, dmin) = (step(0, &scales), step(2, &minimums));
    for (j, group) in values.chunks_exact(32).enumerate() {
        let scale = (scales[j] / d + 0.5).min(63.0) as u8;
        let minimum = (minimums[j] / dmin + 0.5).min(63.0) as u8;
        if j < 4 {
            block[4 + j] |= scale;
            block[8 + j] |= minimum;
        } else {
            block[j] |= scale >> 4 << 6;
            block[4 + j] |= minimum >> 4 << 6;
            block[8 + j] = (scale & 15) | minimum << 4;
        }
        let inverse = (d * f32::from(scale)).max(f32::MIN_POSITIVE).recip();
        let offset = dmin * f32::from(minimum);
        for (i, value) in group.iter().enumerate() {
            let code = ((value + offset) * inverse + 0.5).min(15.0) as u8;
            block[16 + j / 2 * 32 + i] |= code << (j % 2 * 4);
        }
    }
}

impl MuseGgufMatrix {
    pub fn from_f32(rows: usize, columns: usize, values: Vec<f32>) -> Result<Self, ModelError> {
        if rows == 0
            || columns == 0
            || values.len()
                != rows
                    .checked_mul(columns)
                    .ok_or(ModelError::InvalidWeights)?
        {
            return Err(ModelError::InvalidWeights);
        }
        Ok(Self {
            rows,
            columns,
            data: MuseGgufData::F32(values),
        })
    }

    pub fn from_bf16(rows: usize, columns: usize, raw: Vec<u8>) -> Result<Self, ModelError> {
        if rows == 0 || columns == 0 || raw.len() != rows * columns * 2 {
            return Err(ModelError::InvalidWeights);
        }
        Ok(Self {
            rows,
            columns,
            data: MuseGgufData::Bf16(raw),
        })
    }

    pub fn from_q4k(rows: usize, columns: usize, raw: Vec<u8>) -> Result<Self, ModelError> {
        if rows == 0 || columns == 0 || columns % 256 != 0 {
            return Err(ModelError::InvalidWeights);
        }
        let blocks = columns / 256;
        let expected = rows
            .checked_mul(blocks)
            .and_then(|value| value.checked_mul(144))
            .ok_or(ModelError::InvalidWeights)?;
        if raw.len() != expected {
            return Err(ModelError::InvalidWeights);
        }
        Ok(Self {
            rows,
            columns,
            data: MuseGgufData::Q4K(raw),
        })
    }

    /// Converts the matrix to Q4_K with a plain range fit of every group.
    pub fn quantized(self) -> Result<Self, ModelError> {
        if self.q4k_bytes().is_some() {
            return Ok(self);
        }
        let mut raw = vec![0; self.rows * self.columns / 256 * 144];
        let mut blocks = raw.chunks_exact_mut(144);
        for row in 0..self.rows {
            let values = self.row_values(row)?;
            for (values, block) in values.chunks_exact(256).zip(&mut blocks) {
                quantize_block(values, block);
            }
        }
        Self::from_q4k(self.rows, self.columns, raw)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn q4k_bytes(&self) -> Option<&[u8]> {
        match &self.data {
            MuseGgufData::Q4K(bytes) => Some(bytes),
            MuseGgufData::F32(_) | MuseGgufData::Bf16(_) => None,
        }
    }

    fn q4k_scale_min(scales: &[u8], j: usize) -> (u8, u8) {
        if j < 4 {
            (scales[j] & 63, scales[j + 4] & 63)
        } else {
            (
                (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
                (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
            )
        }
    }

    fn q4k_block(block: &[u8]) -> Result<[f32; 256], ModelError> {
        if block.len() != 144 {
            return Err(ModelError::InvalidTensor);
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        if !d.is_finite() || !dmin.is_finite() {
            return Err(ModelError::NonFinite);
        }
        let scales = &block[4..16];
        let qs = &block[16..144];
        let mut values = [0.0_f32; 256];
        let mut output = 0_usize;
        for group in 0..4 {
            let (sc1, m1) = Self::q4k_scale_min(scales, group * 2);
            let (sc2, m2) = Self::q4k_scale_min(scales, group * 2 + 1);
            let d1 = d * f32::from(sc1);
            let d2 = d * f32::from(sc2);
            let min1 = dmin * f32::from(m1);
            let min2 = dmin * f32::from(m2);
            let q = &qs[group * 32..group * 32 + 32];
            for byte in q {
                values[output] = d1 * f32::from(byte & 0x0f) - min1;
                output += 1;
            }
            for byte in q {
                values[output] = d2 * f32::from(byte >> 4) - min2;
                output += 1;
            }
        }
        Ok(values)
    }

    fn row_values(&self, row: usize) -> Result<Vec<f32>, ModelError> {
        if row >= self.rows {
            return Err(ModelError::InvalidInput);
        }
        match &self.data {
            MuseGgufData::F32(values) => {
                let start = row * self.columns;
                let mut output = Vec::with_capacity(self.columns);
                output.extend_from_slice(&values[start..start + self.columns]);
                Ok(output)
            }
            MuseGgufData::Bf16(raw) => {
                let start = row * self.columns * 2;
                let values = raw[start..start + self.columns * 2].chunks_exact(2);
                Ok(values
                    .map(|v| bf16_to_f32(u16::from_le_bytes([v[0], v[1]])))
                    .collect())
            }
            MuseGgufData::Q4K(raw) => {
                let blocks = self.columns / 256;
                let mut output = Vec::with_capacity(self.columns);
                for block_index in 0..blocks {
                    let start = (row * blocks + block_index) * 144;
                    let block = Self::q4k_block(&raw[start..start + 144])?;
                    output.extend_from_slice(&block);
                }
                Ok(output)
            }
        }
    }

    fn matvec(&self, input: &[f32], output: &mut [f32]) -> Result<(), ModelError> {
        if input.len() != self.columns || output.len() != self.rows {
            return Err(ModelError::InvalidInput);
        }
        for (row, target) in output.iter_mut().enumerate() {
            let values = self.row_values(row)?;
            let mut total = 0.0_f32;
            for (weight, activation) in values.iter().zip(input.iter()) {
                total += weight * activation;
            }
            *target = total;
        }
        Ok(())
    }
}

impl MuseMatrix {
    pub fn dense(values: Vec<f32>) -> Self {
        Self::Dense(values)
    }

    pub fn q4k_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Gguf(matrix) => matrix.q4k_bytes(),
            Self::Dense(_) | Self::Quant(_) => None,
        }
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
            Self::Gguf(matrix) => {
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
            Self::Gguf(matrix) => matrix.row_values(row),
        }
    }

    pub fn rows(&self, columns: usize) -> Result<usize, ModelError> {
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
            Self::Gguf(matrix) => {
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
            Self::Gguf(matrix) => matrix.matvec(input, output),
        }
    }

    pub fn quantized_len(&self) -> usize {
        match self {
            Self::Dense(values) => values.len(),
            Self::Quant(matrix) => matrix.packed.len() + matrix.scales.len() + matrix.offsets.len(),
            Self::Gguf(matrix) => match &matrix.data {
                MuseGgufData::F32(values) => values.len(),
                MuseGgufData::Bf16(raw) | MuseGgufData::Q4K(raw) => raw.len(),
            },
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

impl MuseLayerWeights {
    pub fn matrices(&self) -> [&MuseMatrix; 8] {
        [
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.attention_gate,
            &self.mlp_gate,
            &self.mlp_up,
            &self.mlp_down,
        ]
    }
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
