//! GGUF reader and Muse Glimmer text-weight loader.
//!
//! Supports the GGUF v3 container used by Unsloth's Muse Glimmer 1.5
//! `UD-Q4_K_XL` export and its DFlash2 draft model: F32 norms with GGML Q4_K
//! and BF16 matrices. The Q4_K payload is kept packed and dequantized per row
//! during matvec. The picture encoder has a file of its own with Q4_1 and Q8_0
//! matrices, which only Metal kernels read.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use breeze_models::ModelError;
use breeze_models::muse_glimmer::config::MuseGlimmerConfig;
use breeze_models::muse_glimmer::weights::{
    MuseGgufMatrix, MuseLayerWeights, MuseMatrix, MuseWeights,
};

use crate::backend::BackendError;
use crate::muse_draft::{
    DRAFT_KV_HEADS, DraftLayerWeights, DraftWeights, SELECTOR_RANK, SelectorWeights,
};
use crate::sampling::Sampling;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_HEADER_BYTES: usize = 256 * 1024 * 1024;
const GGML_TYPE_F32: u32 = 0;
pub(crate) const GGML_TYPE_Q4_1: u32 = 3;
pub(crate) const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q4_K: u32 = 12;
pub(crate) const GGML_TYPE_BF16: u32 = 30;
const Q4_K_BLOCK_ELEMENTS: u64 = 256;

const DRAFT_CONV_TAPS: usize = 2;
const DRAFT_CONV_GROUP: usize = 16;

struct GgufTensor {
    dims: Vec<u64>,
    kind: u32,
    offset: u64,
    size: u64,
}

pub(crate) struct GgufFile {
    file: File,
    data_start: u64,
    tensors: BTreeMap<String, GgufTensor>,
    numbers: BTreeMap<String, u32>,
    fractions: BTreeMap<String, f32>,
    draft_target_layers: Vec<u32>,
}

struct HeaderReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> HeaderReader<'a> {
    fn read(&mut self, count: usize) -> Result<&'a [u8], BackendError> {
        let end = self
            .pos
            .checked_add(count)
            .ok_or_else(|| BackendError::Json(String::from("GGUF header overflow")))?;
        if end > self.bytes.len() {
            return Err(BackendError::Json(String::from(
                "GGUF header exceeds the supported header read limit",
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, BackendError> {
        let bytes = self.read(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64, BackendError> {
        let bytes = self.read(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn string(&mut self) -> Result<String, BackendError> {
        let len = self.u64()?;
        let len = usize::try_from(len)
            .map_err(|_| BackendError::Json(String::from("GGUF string is too large")))?;
        let bytes = self.read(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_string(&mut self) -> Result<(), BackendError> {
        let len = self.u64()?;
        let len = usize::try_from(len)
            .map_err(|_| BackendError::Json(String::from("GGUF string is too large")))?;
        let _ = self.read(len)?;
        Ok(())
    }

    fn u32_array(&mut self) -> Result<Vec<u32>, BackendError> {
        let kind = self.u32()?;
        if !matches!(kind, 4 | 5) {
            return Err(BackendError::Json(format!(
                "GGUF array holds type {kind} instead of 32-bit integers"
            )));
        }
        (0..self.u64()?).map(|_| self.u32()).collect()
    }

    fn skip_scalar(kind: u32) -> Option<usize> {
        match kind {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }

    fn skip_value(&mut self, kind: u32) -> Result<(), BackendError> {
        if let Some(size) = Self::skip_scalar(kind) {
            let _ = self.read(size)?;
            return Ok(());
        }
        match kind {
            8 => self.skip_string(),
            9 => {
                let element_kind = self.u32()?;
                let count = self.u64()?;
                if element_kind == 8 {
                    for _ in 0..count {
                        self.skip_string()?;
                    }
                } else if let Some(size) = Self::skip_scalar(element_kind) {
                    let total = count
                        .checked_mul(size as u64)
                        .ok_or_else(|| BackendError::Json(String::from("GGUF array overflow")))?;
                    let total = usize::try_from(total)
                        .map_err(|_| BackendError::Json(String::from("GGUF array is too large")))?;
                    let _ = self.read(total)?;
                } else {
                    return Err(BackendError::Json(format!(
                        "unsupported GGUF array element type {element_kind}"
                    )));
                }
                Ok(())
            }
            other => Err(BackendError::Json(format!(
                "unsupported GGUF metadata type {other}"
            ))),
        }
    }
}

fn tensor_element_count(dims: &[u64]) -> Result<u64, BackendError> {
    let mut total = 1_u64;
    for dim in dims {
        if *dim == 0 {
            return Err(BackendError::Json(String::from(
                "GGUF tensor has a zero dimension",
            )));
        }
        total = total
            .checked_mul(*dim)
            .ok_or_else(|| BackendError::Json(String::from("GGUF tensor dimension overflow")))?;
    }
    Ok(total)
}

fn parse_header(file: File, len: u64) -> Result<GgufFile, BackendError> {
    let read_len = usize::try_from(len.min(MAX_HEADER_BYTES as u64))
        .map_err(|_| BackendError::Json(String::from("GGUF file is too large")))?;
    let mut bytes = vec![0_u8; read_len];
    file.read_exact_at(&mut bytes, 0)
        .map_err(|error| BackendError::Io(error.to_string()))?;
    let mut reader = HeaderReader {
        bytes: &bytes,
        pos: 0,
    };
    if reader.read(4)? != GGUF_MAGIC {
        return Err(BackendError::Json(String::from("not a GGUF file")));
    }
    let version = reader.u32()?;
    if version != 3 {
        return Err(BackendError::Json(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let tensor_count = reader.u64()?;
    let metadata_count = reader.u64()?;
    let mut numbers = BTreeMap::new();
    let mut fractions = BTreeMap::new();
    let mut draft_target_layers = Vec::new();
    for _ in 0..metadata_count {
        let key = reader.string()?;
        match reader.u32()? {
            4 => {
                numbers.insert(key, reader.u32()?);
            }
            6 => {
                fractions.insert(key, f32::from_bits(reader.u32()?));
            }
            9 if key == "dflash.target_layers" => draft_target_layers = reader.u32_array()?,
            kind => reader.skip_value(kind)?,
        }
    }
    let alignment = numbers
        .get("general.alignment")
        .map_or(32, |&n| u64::from(n));
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(BackendError::Json(String::from(
            "GGUF alignment must be a nonzero power of two",
        )));
    }
    let mut tensors = BTreeMap::new();
    for _ in 0..tensor_count {
        let name = reader.string()?;
        let dimensions = reader.u32()?;
        let mut dims = Vec::with_capacity(dimensions as usize);
        for _ in 0..dimensions {
            dims.push(reader.u64()?);
        }
        let kind = reader.u32()?;
        let offset = reader.u64()?;
        let elements = tensor_element_count(&dims)?;
        let (block_elements, block_bytes) = match kind {
            GGML_TYPE_F32 => (1, 4),
            GGML_TYPE_BF16 => (1, 2),
            GGML_TYPE_Q4_1 => (32, 20),
            GGML_TYPE_Q8_0 => (32, 34),
            GGML_TYPE_Q4_K => (Q4_K_BLOCK_ELEMENTS, 144),
            other => {
                return Err(BackendError::Json(format!(
                    "unsupported GGUF tensor type {other} in {name}"
                )));
            }
        };
        if !elements.is_multiple_of(block_elements) {
            return Err(BackendError::Json(format!(
                "GGUF tensor {name} does not consist of whole blocks"
            )));
        }
        let size = (elements / block_elements)
            .checked_mul(block_bytes)
            .ok_or_else(|| BackendError::Json(String::from("GGUF tensor size overflow")))?;
        if tensors
            .insert(
                name,
                GgufTensor {
                    dims,
                    kind,
                    offset,
                    size,
                },
            )
            .is_some()
        {
            return Err(BackendError::Json(String::from(
                "duplicate GGUF tensor name",
            )));
        }
    }
    let header_end = reader.pos as u64;
    let data_start = header_end
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or_else(|| BackendError::Json(String::from("GGUF data offset overflow")))?;
    if data_start > len {
        return Err(BackendError::Json(String::from("GGUF header is truncated")));
    }
    let data_len = len - data_start;
    for tensor in tensors.values() {
        let end = tensor
            .offset
            .checked_add(tensor.size)
            .ok_or_else(|| BackendError::Json(String::from("GGUF tensor range overflow")))?;
        if end > data_len {
            return Err(BackendError::Json(String::from(
                "GGUF tensor range exceeds the data section",
            )));
        }
    }
    Ok(GgufFile {
        file,
        data_start,
        tensors,
        numbers,
        fractions,
        draft_target_layers,
    })
}

pub(crate) fn find_file(
    directory: &Path,
    wanted: impl Fn(&str) -> bool,
) -> Result<Option<PathBuf>, BackendError> {
    let entries = fs::read_dir(directory).map_err(|error| BackendError::Io(error.to_string()))?;
    let mut candidates = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| BackendError::Io(error.to_string()))?;
        let path = entry.path();
        if !path.is_file() || path.extension().and_then(|value| value.to_str()) != Some("gguf") {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("model.gguf");
        if wanted(name) {
            candidates.push(path);
        }
    }
    candidates.sort();
    match candidates.len() {
        0 => Ok(None),
        1 => Ok(candidates.into_iter().next()),
        _ => Err(BackendError::Io(String::from(
            "multiple GGUF model files in directory",
        ))),
    }
}

pub(crate) fn find_gguf(directory: &Path) -> Result<Option<PathBuf>, BackendError> {
    find_file(directory, |name| {
        !name.starts_with("mmproj") && !name.starts_with("dflash")
    })
}

/// True when the directory contains a Muse GGUF model file.
pub fn is_gguf_model(directory: &Path) -> Result<bool, BackendError> {
    Ok(find_gguf(directory)?.is_some())
}

// GGUF interleaves rotary pairs. Breeze rotates the two halves of each head.
fn split_rotary_pairs(data: &mut [u8], rows: usize, head_dim: usize) -> Result<(), BackendError> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) || !rows.is_multiple_of(head_dim) {
        return Err(BackendError::Model(ModelError::InvalidTensor));
    }
    let stride = data.len() / rows;
    let mut scratch = vec![0; head_dim * stride];
    for head in data.chunks_exact_mut(scratch.len()) {
        scratch.copy_from_slice(head);
        for (i, row) in head.chunks_exact_mut(stride).enumerate() {
            let src = (2 * (i % (head_dim / 2)) + i / (head_dim / 2)) * stride;
            row.copy_from_slice(&scratch[src..src + stride]);
        }
    }
    Ok(())
}

impl GgufFile {
    pub(crate) fn open(path: &Path) -> Result<Self, BackendError> {
        let file = File::open(path).map_err(|error| BackendError::Io(error.to_string()))?;
        let len = file
            .metadata()
            .map_err(|error| BackendError::Io(error.to_string()))?
            .len();
        parse_header(file, len)
    }

    pub(crate) fn number(&self, key: &str) -> Result<usize, BackendError> {
        let number = self.numbers.get(key).map(|&number| number as usize);
        number.ok_or_else(|| BackendError::Json(format!("GGUF file has no {key}")))
    }

    /// The columns and the rows of a matrix.
    pub(crate) fn shape(&self, name: &str) -> Result<[usize; 2], BackendError> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or(BackendError::Model(ModelError::MissingTensor))?;
        match tensor.dims[..] {
            [columns, rows] => Ok([columns, rows].map(|count| count as usize)),
            _ => Err(BackendError::Model(ModelError::InvalidTensor)),
        }
    }

    /// The type of a matrix and its rows as the file stores them.
    pub(crate) fn rows(
        &self,
        name: &str,
        shape: [usize; 2],
    ) -> Result<(u32, Vec<u8>), BackendError> {
        if self.shape(name)? != shape {
            return Err(BackendError::Model(ModelError::InvalidTensor));
        }
        let kind = self.tensors[name].kind;
        Ok((kind, self.read_tensor(name, kind)?))
    }

    fn read_tensor(&self, name: &str, expected_kind: u32) -> Result<Vec<u8>, BackendError> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or(BackendError::Model(ModelError::MissingTensor))?;
        if tensor.kind != expected_kind {
            return Err(BackendError::Model(ModelError::InvalidTensor));
        }
        let length = usize::try_from(tensor.size)
            .map_err(|_| BackendError::Model(ModelError::InvalidTensor))?;
        let mut bytes = vec![0_u8; length];
        let offset = self
            .data_start
            .checked_add(tensor.offset)
            .ok_or(BackendError::Model(ModelError::InvalidTensor))?;
        self.file
            .read_exact_at(&mut bytes, offset)
            .map_err(|error| BackendError::Io(error.to_string()))?;
        Ok(bytes)
    }

    pub(crate) fn f32_values(&self, name: &str, expected: usize) -> Result<Vec<f32>, BackendError> {
        Self::decode_f32(&self.read_tensor(name, GGML_TYPE_F32)?, expected)
    }

    fn layer_norm(&self, name: &str, hidden: usize) -> Result<Vec<f32>, BackendError> {
        let mut values = self.f32_values(name, hidden)?;
        // GGUF folds the unit offset into all four per-layer RMSNorm scales.
        for value in &mut values {
            *value -= 1.0;
        }
        Ok(values)
    }

    fn decode_f32(bytes: &[u8], expected: usize) -> Result<Vec<f32>, BackendError> {
        if bytes.len() != expected * 4 {
            return Err(BackendError::Model(ModelError::InvalidTensor));
        }
        let mut values = Vec::with_capacity(expected);
        for index in (0..bytes.len()).step_by(4) {
            let value = f32::from_le_bytes([
                bytes[index],
                bytes[index + 1],
                bytes[index + 2],
                bytes[index + 3],
            ]);
            if !value.is_finite() {
                return Err(BackendError::Model(ModelError::NonFinite));
            }
            values.push(value);
        }
        Ok(values)
    }

    fn matrix(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
        rotary_head: Option<usize>,
    ) -> Result<MuseMatrix, BackendError> {
        self.stored_matrix(name, rows, columns, rotary_head)
            .map(MuseMatrix::Gguf)
    }

    fn stored_matrix(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
        rotary_head: Option<usize>,
    ) -> Result<MuseGgufMatrix, BackendError> {
        let (kind, mut bytes) = self.rows(name, [columns, rows])?;
        if kind == GGML_TYPE_Q4_K && !(columns as u64).is_multiple_of(Q4_K_BLOCK_ELEMENTS) {
            return Err(BackendError::Model(ModelError::InvalidTensor));
        }
        if let Some(head_dim) = rotary_head {
            split_rotary_pairs(&mut bytes, rows, head_dim)?;
        }
        match kind {
            GGML_TYPE_Q4_K => MuseGgufMatrix::from_q4k(rows, columns, bytes),
            GGML_TYPE_BF16 => MuseGgufMatrix::from_bf16(rows, columns, bytes),
            GGML_TYPE_F32 => {
                MuseGgufMatrix::from_f32(rows, columns, Self::decode_f32(&bytes, rows * columns)?)
            }
            _ => Err(ModelError::InvalidTensor),
        }
        .map_err(BackendError::Model)
    }

    /// The fast Metal kernels need Q4_K, which draft files do not use for every matrix.
    fn quantized_matrix(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<MuseMatrix, BackendError> {
        let matrix = self.stored_matrix(name, rows, columns, None)?;
        Ok(MuseMatrix::Gguf(matrix.quantized()?))
    }

    fn validate_qk_norm(
        &self,
        name: &str,
        head_dim: usize,
        allow_scale: Option<f32>,
    ) -> Result<(), BackendError> {
        let Some(tensor) = self.tensors.get(name) else {
            return Ok(());
        };
        if tensor.dims.len() != 1 || tensor.dims[0] != head_dim as u64 {
            return Err(BackendError::Model(ModelError::InvalidTensor));
        }
        let values = self.f32_values(name, head_dim)?;
        let valid = values.iter().all(|value| {
            (*value - 1.0).abs() <= 1e-5
                || allow_scale.is_some_and(|scale| (*value - scale).abs() <= 1e-5)
        });
        if !valid {
            return Err(BackendError::Model(ModelError::InvalidTensor));
        }
        Ok(())
    }

    fn layer_weights(
        &self,
        index: usize,
        config: &MuseGlimmerConfig,
    ) -> Result<MuseLayerWeights, BackendError> {
        let hidden = config.hidden_size();
        let intermediate = config.intermediate_size();
        let q_dim = config.num_attention_heads() * config.head_dim();
        let kv_dim = config.num_key_value_heads() * config.head_dim();
        let head_dim = config.head_dim();
        let qk_scale_factor = config.qk_scale_factor();
        let prefix = format!("blk.{index}");
        self.validate_qk_norm(
            &format!("{prefix}.attn_q_norm.weight"),
            head_dim,
            Some(qk_scale_factor),
        )?;
        self.validate_qk_norm(&format!("{prefix}.attn_k_norm.weight"), head_dim, None)?;
        Ok(MuseLayerWeights {
            input_layernorm: self.layer_norm(&format!("{prefix}.attn_norm.weight"), hidden)?,
            post_attention_layernorm: self
                .layer_norm(&format!("{prefix}.post_attention_norm.weight"), hidden)?,
            pre_feedforward_layernorm: self
                .layer_norm(&format!("{prefix}.ffn_norm.weight"), hidden)?,
            post_feedforward_layernorm: self
                .layer_norm(&format!("{prefix}.post_ffw_norm.weight"), hidden)?,
            q_proj: self.matrix(
                &format!("{prefix}.attn_q.weight"),
                q_dim,
                hidden,
                Some(head_dim),
            )?,
            k_proj: self.matrix(
                &format!("{prefix}.attn_k.weight"),
                kv_dim,
                hidden,
                Some(head_dim),
            )?,
            v_proj: self.matrix(&format!("{prefix}.attn_v.weight"), kv_dim, hidden, None)?,
            o_proj: self.matrix(&format!("{prefix}.attn_output.weight"), hidden, q_dim, None)?,
            attention_gate: self.matrix(
                &format!("{prefix}.attn_gate.weight"),
                q_dim,
                hidden,
                None,
            )?,
            mlp_gate: self.matrix(
                &format!("{prefix}.ffn_gate.weight"),
                intermediate,
                hidden,
                None,
            )?,
            mlp_up: self.matrix(
                &format!("{prefix}.ffn_up.weight"),
                intermediate,
                hidden,
                None,
            )?,
            mlp_down: self.matrix(
                &format!("{prefix}.ffn_down.weight"),
                hidden,
                intermediate,
                None,
            )?,
        })
    }
}

impl GgufFile {
    fn draft_layer(
        &self,
        index: usize,
        config: &MuseGlimmerConfig,
    ) -> Result<DraftLayerWeights, BackendError> {
        let hidden = config.hidden_size();
        let intermediate = config.intermediate_size();
        let head_dim = config.head_dim();
        let q_dim = config.num_attention_heads() * head_dim;
        let kv_dim = DRAFT_KV_HEADS * head_dim;
        let offsets = 2 * DRAFT_CONV_TAPS * hidden / DRAFT_CONV_GROUP;
        let name = |tensor: &str| format!("blk.{index}.{tensor}");
        let matrix = |tensor, rows, columns| self.quantized_matrix(&name(tensor), rows, columns);
        let mut qk_norm = self.f32_values(&name("attn_q_norm.weight"), head_dim)?;
        qk_norm.extend(self.f32_values(&name("attn_k_norm.weight"), head_dim)?);
        let conv = 2 * DRAFT_CONV_TAPS * hidden;
        Ok(DraftLayerWeights {
            attention_norm: self.f32_values(&name("attn_norm.weight"), hidden)?,
            attention_conv: self.f32_values(&name("attn_conv_base"), conv)?,
            attention_conv_offsets: matrix("attn_conv_proj.weight", offsets, hidden)?,
            qk_norm,
            q_proj: matrix("attn_q.weight", q_dim, hidden)?,
            k_proj: matrix("attn_k.weight", kv_dim, hidden)?,
            v_proj: matrix("attn_v.weight", kv_dim, hidden)?,
            o_proj: matrix("attn_output.weight", hidden, q_dim)?,
            mlp_norm: self.f32_values(&name("ffn_norm.weight"), hidden)?,
            mlp_conv: self.f32_values(&name("ffn_conv_base"), conv)?,
            mlp_conv_offsets: matrix("ffn_conv_proj.weight", offsets, hidden)?,
            mlp_gate: matrix("ffn_gate.weight", intermediate, hidden)?,
            mlp_up: matrix("ffn_up.weight", intermediate, hidden)?,
            mlp_down: matrix("ffn_down.weight", hidden, intermediate)?,
        })
    }
}

/// How the publisher of the model wants its tokens chosen.
pub fn recommended_sampling(directory: &Path) -> Result<Sampling, BackendError> {
    let mut sampling = Sampling::GREEDY;
    if let Some(path) = find_gguf(directory)? {
        let settings = GgufFile::open(&path)?.fractions;
        for (key, setting) in [
            ("general.sampling.temp", &mut sampling.temperature),
            ("general.sampling.top_p", &mut sampling.top_p),
        ] {
            if let Some(recommended) = settings.get(key) {
                *setting = *recommended;
            }
        }
    }
    Ok(sampling)
}

/// Load the DFlash2 draft model that lies next to the GGUF model file, if any.
pub fn load_draft(
    directory: &Path,
    config: &MuseGlimmerConfig,
) -> Result<Option<DraftWeights>, BackendError> {
    let Some(path) = find_file(directory, |name| name.starts_with("dflash"))? else {
        return Ok(None);
    };
    let gguf = GgufFile::open(&path)?;
    let layers = gguf.number("dflash.block_count")?;
    let mask_token = gguf.number("tokenizer.ggml.mask_token_id")?;
    let target_layers = gguf.draft_target_layers.iter();
    let target_layers: Vec<_> = target_layers.map(|&layer| layer as usize).collect();
    let hidden = config.hidden_size();
    let vocab = config.vocab_size();
    let count = config.num_hidden_layers();
    if mask_token >= vocab || target_layers.iter().any(|&layer| layer >= count) {
        return Err(BackendError::Json(String::from(
            "draft model needs tokens or layers that its target does not have",
        )));
    }
    let captured = target_layers.len() * hidden;
    Ok(Some(DraftWeights {
        target_layers,
        mask_token: mask_token as u32,
        features: gguf.quantized_matrix("fc.weight", hidden, captured)?,
        feature_norm: gguf.f32_values("enc.output_norm.weight", hidden)?,
        layers: crate::muse_backend::map_layers(0..layers, |i| gguf.draft_layer(i, config))?,
        final_norm: gguf.f32_values("output_norm.weight", hidden)?,
        selector: SelectorWeights {
            hidden: gguf.quantized_matrix("selector_hidden.weight", SELECTOR_RANK, hidden)?,
            predecessors: gguf.matrix("selector_predecessor.weight", vocab, SELECTOR_RANK, None)?,
            successors: gguf.matrix("selector_successor.weight", vocab, SELECTOR_RANK, None)?,
        },
    }))
}

/// Load Muse Glimmer text weights from the directory's GGUF model file.
pub fn load_weights(
    directory: &Path,
    config: &MuseGlimmerConfig,
) -> Result<MuseWeights, BackendError> {
    let path = find_gguf(directory)?
        .ok_or_else(|| BackendError::Io(String::from("no GGUF model file")))?;
    let gguf = GgufFile::open(&path)?;
    let hidden = config.hidden_size();
    let vocab = config.vocab_size();
    let count = config.num_hidden_layers();
    let layers = crate::muse_backend::map_layers(0..count, |i| gguf.layer_weights(i, config))?;
    Ok(MuseWeights {
        embed_tokens: gguf.matrix("token_embd.weight", vocab, hidden, None)?,
        lm_head: gguf.matrix("output.weight", vocab, hidden, None)?,
        final_norm: gguf.f32_values("output_norm.weight", hidden)?,
        layers,
    })
}
