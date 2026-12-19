//! Loader for the Muse Glimmer 1.5 packed INT4 (fractional_q4) checkpoint.
//!
//! Meta's INT4 export stores each language matrix as three safetensors:
//! `weight_packed` (U8, low nibble = even column), `weight_scale` (F16 per 256
//! columns) and `weight_offset` (F16 fractional zero point per 256 columns).
//! We keep the packed representation and dequantize only during matvec; f32
//! activations are used for the initial reference path.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use breeze_core::quant::{bf16_to_f32, f16_to_f32};
use breeze_core::tensor::{ByteRange, Shape};
use breeze_models::ModelError;
use breeze_models::muse_glimmer::config::MuseGlimmerConfig;
use breeze_models::muse_glimmer::weights::{
    MuseLayerWeights, MuseMatrix, MuseQuantMatrix, MuseWeights,
};

use crate::backend::BackendError;
use crate::json::JsonValue;

const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

struct RawTensor {
    dtype: String,
    shape: Shape,
    range: ByteRange,
}

struct RawShard {
    file: File,
    data_start: u64,
    tensors: BTreeMap<String, RawTensor>,
}

fn dtype_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "U8" | "I8" => Some(1),
        "F16" | "BF16" => Some(2),
        "F32" => Some(4),
        "I64" => Some(8),
        _ => None,
    }
}

fn parse_raw_shard(path: &Path) -> Result<RawShard, BackendError> {
    let file = File::open(path).map_err(|error| BackendError::Io(error.to_string()))?;
    let metadata = file
        .metadata()
        .map_err(|error| BackendError::Io(error.to_string()))?;
    if metadata.len() < 8 {
        return Err(BackendError::Io(String::from(
            "safetensors shard is truncated",
        )));
    }
    let mut length = [0_u8; 8];
    file.read_exact_at(&mut length, 0)
        .map_err(|error| BackendError::Io(error.to_string()))?;
    let header_len = u64::from_le_bytes(length);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(BackendError::Io(String::from(
            "safetensors header length is out of range",
        )));
    }
    let data_start = 8_u64
        .checked_add(header_len)
        .ok_or_else(|| BackendError::Io(String::from("safetensors header overflow")))?;
    if data_start > metadata.len() {
        return Err(BackendError::Io(String::from(
            "safetensors header is truncated",
        )));
    }
    let mut header = vec![
        0_u8;
        usize::try_from(header_len)
            .map_err(|_| BackendError::Io(String::from("header too large")))?
    ];
    file.read_exact_at(&mut header, 8)
        .map_err(|error| BackendError::Io(error.to_string()))?;
    let text = String::from_utf8(header)
        .map_err(|_| BackendError::Io(String::from("safetensors header is not UTF-8")))?;
    let value = JsonValue::parse(&text).map_err(|error| BackendError::Json(error.to_string()))?;
    let root = value
        .as_object()
        .ok_or_else(|| BackendError::Json(String::from("safetensors header is not an object")))?;
    let data_len = metadata.len() - data_start;
    let mut tensors = BTreeMap::new();
    for (name, descriptor) in root {
        if name == "__metadata__" {
            continue;
        }
        let fields = descriptor.as_object().ok_or_else(|| {
            BackendError::Json(String::from("tensor descriptor is not an object"))
        })?;
        let dtype = fields
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| BackendError::Json(String::from("tensor dtype is missing")))?
            .to_string();
        let bytes = dtype_bytes(&dtype)
            .ok_or_else(|| BackendError::Json(format!("unsupported Muse tensor dtype {dtype}")))?;
        let shape_values = fields
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| BackendError::Json(String::from("tensor shape is missing")))?;
        let mut dimensions = Vec::with_capacity(shape_values.len());
        for dimension in shape_values {
            let value = match dimension {
                JsonValue::Number(text) => text
                    .parse::<u64>()
                    .map_err(|_| BackendError::Json(String::from("invalid tensor dimension")))?,
                _ => {
                    return Err(BackendError::Json(String::from(
                        "tensor dimension is not a number",
                    )));
                }
            };
            dimensions.push(value);
        }
        let shape =
            Shape::new(&dimensions).map_err(|_| BackendError::Model(ModelError::InvalidTensor))?;
        let offsets = fields
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| BackendError::Json(String::from("tensor offsets are missing")))?;
        if offsets.len() != 2 {
            return Err(BackendError::Json(String::from(
                "tensor offsets are invalid",
            )));
        }
        let mut bounds = [0_u64; 2];
        for (index, bound) in offsets.iter().enumerate() {
            bounds[index] = match bound {
                JsonValue::Number(text) => text
                    .parse::<u64>()
                    .map_err(|_| BackendError::Json(String::from("invalid tensor offset")))?,
                _ => {
                    return Err(BackendError::Json(String::from(
                        "tensor offset is not a number",
                    )));
                }
            };
        }
        if bounds[1] < bounds[0] || bounds[1] > data_len {
            return Err(BackendError::Json(String::from(
                "tensor offsets are out of range",
            )));
        }
        let range = ByteRange::new(bounds[0], bounds[1] - bounds[0])
            .map_err(|_| BackendError::Model(ModelError::InvalidTensor))?;
        let elements = shape
            .num_elements()
            .map_err(|_| BackendError::Model(ModelError::InvalidTensor))?;
        if elements.checked_mul(bytes) != Some(range.len()) {
            return Err(BackendError::Json(String::from(
                "tensor byte length does not match shape",
            )));
        }
        tensors.insert(
            name.as_str().to_string(),
            RawTensor {
                dtype,
                shape,
                range,
            },
        );
    }
    Ok(RawShard {
        file,
        data_start,
        tensors,
    })
}

impl RawShard {
    fn read(
        &self,
        name: &str,
        expected_dtype: &str,
        expected: usize,
    ) -> Result<Vec<u8>, BackendError> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or(BackendError::Model(ModelError::MissingTensor))?;
        if tensor.dtype != expected_dtype {
            return Err(BackendError::Model(ModelError::InvalidTensor));
        }
        let elements = tensor
            .shape
            .num_elements()
            .map_err(|_| BackendError::Model(ModelError::InvalidTensor))?;
        if usize::try_from(elements).ok() != Some(expected) {
            return Err(BackendError::Model(ModelError::InvalidTensor));
        }
        let length = usize::try_from(tensor.range.len())
            .map_err(|_| BackendError::Model(ModelError::InvalidTensor))?;
        let mut bytes = vec![0_u8; length];
        self.file
            .read_exact_at(
                &mut bytes,
                self.data_start
                    .checked_add(tensor.range.offset())
                    .ok_or(BackendError::Model(ModelError::InvalidTensor))?,
            )
            .map_err(|error| BackendError::Io(error.to_string()))?;
        Ok(bytes)
    }
}

struct Int4Shards {
    shards: Vec<RawShard>,
    map: BTreeMap<String, (usize, String)>,
}

impl Int4Shards {
    fn read(&self, name: &str, dtype: &str, expected: usize) -> Result<Vec<u8>, BackendError> {
        let (shard_index, actual_dtype) = self
            .map
            .get(name)
            .ok_or(BackendError::Model(ModelError::MissingTensor))?;
        if actual_dtype != dtype {
            return Err(BackendError::Model(ModelError::InvalidTensor));
        }
        let shard = self
            .shards
            .get(*shard_index)
            .ok_or(BackendError::Model(ModelError::InvalidTensor))?;
        shard.read(name, dtype, expected)
    }

    fn read_bf16_f32(&self, name: &str, expected: usize) -> Result<Vec<f32>, BackendError> {
        let bytes = self.read(name, "BF16", expected)?;
        let mut values = Vec::with_capacity(expected);
        for index in (0..bytes.len()).step_by(2) {
            let value = bf16_to_f32(u16::from_le_bytes([bytes[index], bytes[index + 1]]));
            if !value.is_finite() {
                return Err(BackendError::Model(ModelError::NonFinite));
            }
            values.push(value);
        }
        Ok(values)
    }

    fn read_f16_bits(&self, name: &str, expected: usize) -> Result<Vec<u16>, BackendError> {
        let bytes = self.read(name, "F16", expected)?;
        let mut values = Vec::with_capacity(expected);
        for index in (0..bytes.len()).step_by(2) {
            let value = u16::from_le_bytes([bytes[index], bytes[index + 1]]);
            if !f16_to_f32(value).is_finite() {
                return Err(BackendError::Model(ModelError::NonFinite));
            }
            values.push(value);
        }
        Ok(values)
    }
}

fn shard_path(root: &Path, directory: &Path, name: &str) -> Result<PathBuf, BackendError> {
    let path = fs::canonicalize(directory.join(name))
        .map_err(|error| BackendError::Io(format!("{name}: {error}")))?;
    if !path.starts_with(root) {
        return Err(BackendError::Json(format!(
            "shard {name} escapes the model directory"
        )));
    }
    Ok(path)
}

fn open_int4_shards(directory: &Path) -> Result<Int4Shards, BackendError> {
    let root = fs::canonicalize(directory).map_err(|error| BackendError::Io(error.to_string()))?;
    let text = crate::backend::read_contained_text(
        directory,
        "model.safetensors.index.json",
        64 * 1024 * 1024,
    )?;
    let value = JsonValue::parse(&text).map_err(|error| BackendError::Json(error.to_string()))?;
    let object = value
        .as_object()
        .ok_or_else(|| BackendError::Json(String::from("INT4 index is not an object")))?;
    let weight_map = object
        .get("weight_map")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| BackendError::Json(String::from("INT4 index weight_map is missing")))?;
    let mut by_file: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tensor, file) in weight_map {
        let file_name = file
            .as_str()
            .ok_or_else(|| BackendError::Json(String::from("weight_map file must be a string")))?;
        by_file
            .entry(file_name.to_string())
            .or_default()
            .push(tensor.as_str().to_string());
    }
    let mut shards = Vec::new();
    let mut map = BTreeMap::new();
    for (file, expected) in by_file {
        let path = shard_path(&root, directory, &file)?;
        let shard = parse_raw_shard(&path)?;
        let shard_index = shards.len();
        for name in expected {
            let tensor = shard
                .tensors
                .get(&name)
                .ok_or_else(|| BackendError::Json(format!("shard {file} lacks tensor {name}")))?;
            map.insert(name, (shard_index, String::from(tensor.dtype.as_str())));
        }
        shards.push(shard);
    }
    Ok(Int4Shards { shards, map })
}

fn quant_matrix(
    shards: &Int4Shards,
    prefix: &str,
    rows: usize,
    columns: usize,
) -> Result<MuseMatrix, BackendError> {
    let packed = shards.read(&format!("{prefix}.weight_packed"), "U8", rows * columns / 2)?;
    let groups = columns / MuseQuantMatrix::GROUP_SIZE;
    let scales = shards.read_f16_bits(&format!("{prefix}.weight_scale"), rows * groups)?;
    let offsets = shards.read_f16_bits(&format!("{prefix}.weight_offset"), rows * groups)?;
    let matrix = MuseQuantMatrix::new(rows, columns, packed, scales, offsets)
        .map_err(BackendError::Model)?;
    Ok(MuseMatrix::Quant(matrix))
}

fn layer_weights(
    shards: &Int4Shards,
    index: usize,
    hidden: usize,
    intermediate: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Result<MuseLayerWeights, BackendError> {
    let prefix = format!("model.language_model.layers.{index}");
    let matrix = |name: &str, rows: usize, columns: usize| {
        quant_matrix(shards, &format!("{prefix}.{name}"), rows, columns)
    };
    Ok(MuseLayerWeights {
        input_layernorm: shards
            .read_bf16_f32(&format!("{prefix}.input_layernorm.weight"), hidden)?,
        post_attention_layernorm: shards
            .read_bf16_f32(&format!("{prefix}.post_attention_layernorm.weight"), hidden)?,
        pre_feedforward_layernorm: shards.read_bf16_f32(
            &format!("{prefix}.pre_feedforward_layernorm.weight"),
            hidden,
        )?,
        post_feedforward_layernorm: shards.read_bf16_f32(
            &format!("{prefix}.post_feedforward_layernorm.weight"),
            hidden,
        )?,
        q_proj: matrix("self_attn.q_proj", q_dim, hidden)?,
        k_proj: matrix("self_attn.k_proj", kv_dim, hidden)?,
        v_proj: matrix("self_attn.v_proj", kv_dim, hidden)?,
        o_proj: matrix("self_attn.o_proj", hidden, q_dim)?,
        attention_gate: matrix("self_attn.gate_proj", q_dim, hidden)?,
        mlp_gate: matrix("mlp.gate_proj", intermediate, hidden)?,
        mlp_up: matrix("mlp.up_proj", intermediate, hidden)?,
        mlp_down: matrix("mlp.down_proj", hidden, intermediate)?,
    })
}

/// True when the model directory contains a packed INT4 index.
pub fn is_int4_model(directory: &Path) -> Result<bool, BackendError> {
    let index = directory.join("model.safetensors.index.json");
    if !index.is_file() {
        return Ok(false);
    }
    let text = crate::backend::read_contained_text(
        directory,
        "model.safetensors.index.json",
        64 * 1024 * 1024,
    )?;
    Ok(text.contains(".weight_packed"))
}

/// Load packed INT4 language-model weights into the Muse matrix representation.
pub fn load_weights(
    directory: &Path,
    config: &MuseGlimmerConfig,
) -> Result<MuseWeights, BackendError> {
    let shards = open_int4_shards(directory)?;
    let hidden = config.hidden_size();
    let intermediate = config.intermediate_size();
    let vocab = config.vocab_size();
    let q_dim = config.num_attention_heads() * config.head_dim();
    let kv_dim = config.num_key_value_heads() * config.head_dim();
    let mut layers = Vec::with_capacity(config.num_hidden_layers());
    for index in 0..config.num_hidden_layers() {
        layers.push(layer_weights(
            &shards,
            index,
            hidden,
            intermediate,
            q_dim,
            kv_dim,
        )?);
    }
    Ok(MuseWeights {
        embed_tokens: quant_matrix(&shards, "model.language_model.embed_tokens", vocab, hidden)?,
        lm_head: quant_matrix(&shards, "lm_head", vocab, hidden)?,
        final_norm: shards.read_bf16_f32("model.language_model.norm.weight", hidden)?,
        layers,
    })
}
