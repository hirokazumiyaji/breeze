//! Muse Glimmer 1.5 model-directory loader for the safe host reference path.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use breeze_core::quant::bf16_to_f32;
use breeze_core::tensor::ByteRange;
use breeze_models::muse_glimmer::config::{ConfigError, MuseGlimmerConfig, RawMuseGlimmerConfig};
use breeze_models::muse_glimmer::forward::MuseModel;
use breeze_models::muse_glimmer::weights::{MuseLayerWeights, MuseMatrix, MuseWeights};

use crate::backend::{BackendError, read_contained_text};
use crate::json::JsonValue;
use crate::muse_tokenizer::{MuseTokenizer, MuseTokenizerError};
use crate::shards::{HeaderTensor, ImportError, Shard};

/// Loaded Muse Glimmer text model and tokenizer.
pub struct LoadedMuse {
    pub model: MuseModel,
    pub tokenizer: MuseTokenizer,
}

const LOAD_WORKERS: usize = 8;

pub(crate) fn map_layers<T: Send, U: Send>(
    mut layers: impl ExactSizeIterator<Item = T>,
    load: impl Fn(T) -> Result<U, BackendError> + Sync,
) -> Result<Vec<U>, BackendError> {
    let mut loaded = Vec::with_capacity(layers.len());
    let per_worker = layers.len().div_ceil(LOAD_WORKERS);
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        while layers.len() > 0 {
            let batch: Vec<_> = layers.by_ref().take(per_worker).collect();
            let load = &load;
            workers.push(
                scope.spawn(move || batch.into_iter().map(load).collect::<Result<Vec<_>, _>>()),
            );
        }
        for worker in workers {
            loaded.extend(
                worker
                    .join()
                    .map_err(|_| BackendError::Io(String::from("layer loader panicked")))??,
            );
        }
        Ok(loaded)
    })
}

/// Muse configuration, validated raw weights and tokenizer before model construction.
pub struct LoadedMuseParts {
    pub config: MuseGlimmerConfig,
    pub weights: MuseWeights,
    pub tokenizer: MuseTokenizer,
}

fn json_u64(value: &JsonValue, context: &str) -> Result<u64, BackendError> {
    match value {
        JsonValue::Number(text) => text
            .parse::<u64>()
            .map_err(|_| BackendError::Json(format!("{context} must be a nonnegative integer"))),
        _ => Err(BackendError::Json(format!(
            "{context} must be a nonnegative integer"
        ))),
    }
}

fn json_number(value: &JsonValue, context: &str) -> Result<f64, BackendError> {
    match value {
        JsonValue::Number(text) => text
            .parse::<f64>()
            .map_err(|_| BackendError::Json(format!("{context} must be a number"))),
        _ => Err(BackendError::Json(format!("{context} must be a number"))),
    }
}

fn required<'a>(
    object: &'a BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<&'a JsonValue, BackendError> {
    object
        .get(key)
        .ok_or_else(|| BackendError::Json(format!("{context}.{key} is missing")))
}

fn json_string<'a>(
    object: &'a BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<&'a str, BackendError> {
    required(object, key, context)?
        .as_str()
        .ok_or_else(|| BackendError::Json(format!("{context}.{key} must be a string")))
}

fn optional_bool(
    object: &BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
    default: bool,
) -> Result<bool, BackendError> {
    match object.get(key) {
        Some(value) => value
            .as_bool()
            .ok_or_else(|| BackendError::Json(format!("{context}.{key} must be a boolean"))),
        None => Ok(default),
    }
}

fn json_strings(
    object: &BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<Vec<String>, BackendError> {
    match object.get(key) {
        None => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => {
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                let text = item.as_str().ok_or_else(|| {
                    BackendError::Json(format!("{context}.{key} must contain strings"))
                })?;
                values.push(String::from(text));
            }
            Ok(values)
        }
        Some(_) => Err(BackendError::Json(format!(
            "{context}.{key} must be an array"
        ))),
    }
}

fn json_numbers(
    object: &BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<Vec<f64>, BackendError> {
    match object.get(key) {
        None => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => {
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                values.push(json_number(item, context)?);
            }
            Ok(values)
        }
        Some(_) => Err(BackendError::Json(format!(
            "{context}.{key} must be an array"
        ))),
    }
}

fn is_muse_config(value: &JsonValue) -> bool {
    let Some(root) = value.as_object() else {
        return false;
    };
    if root
        .get("architectures")
        .and_then(JsonValue::as_array)
        .is_some_and(|items| {
            items.iter().any(|item| {
                item.as_str()
                    .is_some_and(|name| name == "MuseGlimmerForConditionalGeneration")
            })
        })
    {
        return true;
    }
    root.get("model_type").and_then(JsonValue::as_str) == Some("muse_glimmer")
        || root
            .get("text_config")
            .and_then(JsonValue::as_object)
            .and_then(|text| text.get("model_type"))
            .and_then(JsonValue::as_str)
            == Some("muse_glimmer_text")
}

pub(crate) fn is_muse_model(directory: &Path) -> Result<bool, BackendError> {
    if !directory.join("config.json").is_file() {
        return Ok(false);
    }
    let text = read_contained_text(directory, "config.json", 4 * 1024 * 1024)?;
    let value = JsonValue::parse(&text).map_err(|error| BackendError::Json(error.to_string()))?;
    Ok(is_muse_config(&value))
}

pub(crate) fn load_config(directory: &Path) -> Result<MuseGlimmerConfig, BackendError> {
    let text = read_contained_text(directory, "config.json", 4 * 1024 * 1024)?;
    let value = JsonValue::parse(&text).map_err(|error| BackendError::Json(error.to_string()))?;
    let root = value
        .as_object()
        .ok_or_else(|| BackendError::Json(String::from("config.json is not an object")))?;
    let architectures = json_strings(root, "architectures", "config")?;
    if architectures.is_empty() {
        return Err(BackendError::Json(String::from(
            "config.architectures is empty",
        )));
    }
    let outer_model_type = json_string(root, "model_type", "config")?.to_string();
    let outer_tie = optional_bool(root, "tie_word_embeddings", "config", false)?;
    let outer_dtype = root
        .get("dtype")
        .and_then(JsonValue::as_str)
        .unwrap_or("bfloat16")
        .to_string();
    let text_config = root
        .get("text_config")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| BackendError::Json(String::from("config.text_config is missing")))?;
    let text_model_type = json_string(text_config, "model_type", "text_config")?.to_string();
    let dtype = text_config
        .get("dtype")
        .and_then(JsonValue::as_str)
        .unwrap_or(outer_dtype.as_str())
        .to_string();
    let tie = outer_tie || optional_bool(text_config, "tie_word_embeddings", "text_config", false)?;
    let rope_theta = match text_config
        .get("rope_parameters")
        .and_then(JsonValue::as_object)
    {
        Some(rope) => json_number(
            rope.get("rope_theta").ok_or_else(|| {
                BackendError::Json(String::from(
                    "text_config.rope_parameters.rope_theta is missing",
                ))
            })?,
            "text_config.rope_parameters.rope_theta",
        )?,
        None => {
            return Err(BackendError::Json(String::from(
                "text_config.rope_parameters is missing",
            )));
        }
    };
    let raw = RawMuseGlimmerConfig {
        architectures,
        outer_model_type,
        text_model_type,
        dtype,
        tie_word_embeddings: tie,
        vocab_size: json_u64(
            required(text_config, "vocab_size", "text_config")?,
            "text_config.vocab_size",
        )?,
        hidden_size: json_u64(
            required(text_config, "hidden_size", "text_config")?,
            "text_config.hidden_size",
        )?,
        intermediate_size: json_u64(
            required(text_config, "intermediate_size", "text_config")?,
            "text_config.intermediate_size",
        )?,
        num_hidden_layers: json_u64(
            required(text_config, "num_hidden_layers", "text_config")?,
            "text_config.num_hidden_layers",
        )?,
        num_attention_heads: json_u64(
            required(text_config, "num_attention_heads", "text_config")?,
            "text_config.num_attention_heads",
        )?,
        num_key_value_heads: json_u64(
            required(text_config, "num_key_value_heads", "text_config")?,
            "text_config.num_key_value_heads",
        )?,
        head_dim: json_u64(
            required(text_config, "head_dim", "text_config")?,
            "text_config.head_dim",
        )?,
        hidden_activation: json_string(text_config, "hidden_activation", "text_config")?
            .to_string(),
        max_position_embeddings: json_u64(
            required(text_config, "max_position_embeddings", "text_config")?,
            "text_config.max_position_embeddings",
        )?,
        rms_norm_eps: json_number(
            required(text_config, "rms_norm_eps", "text_config")?,
            "text_config.rms_norm_eps",
        )?,
        post_norm_eps: json_number(
            required(text_config, "post_norm_eps", "text_config")?,
            "text_config.post_norm_eps",
        )?,
        sliding_window: json_u64(
            required(text_config, "sliding_window", "text_config")?,
            "text_config.sliding_window",
        )?,
        attention_bias: optional_bool(text_config, "attention_bias", "text_config", false)?,
        layer_types: json_strings(text_config, "layer_types", "text_config")?,
        layer_rope_theta: json_numbers(text_config, "layer_rope_theta", "text_config")?,
        rope_theta,
        final_logit_softcapping: json_number(
            required(text_config, "final_logit_softcapping", "text_config")?,
            "text_config.final_logit_softcapping",
        )?,
        qk_scale_factor: json_number(
            required(text_config, "qk_scale_factor", "text_config")?,
            "text_config.qk_scale_factor",
        )?,
        output_multiplier: json_number(
            required(text_config, "output_multiplier", "text_config")?,
            "text_config.output_multiplier",
        )?,
    };
    MuseGlimmerConfig::new(raw).map_err(|error: ConfigError| BackendError::Json(error.to_string()))
}

struct MuseShards {
    shards: Vec<Shard>,
    tensors: BTreeMap<String, (usize, HeaderTensor)>,
}

fn shard_path(directory: &Path, root: &Path, name: &str) -> Result<PathBuf, BackendError> {
    let canonical = fs::canonicalize(directory.join(name))
        .map_err(|error| BackendError::Io(format!("{name}: {error}")))?;
    if !canonical.starts_with(root) {
        return Err(BackendError::Json(format!(
            "shard {name} escapes the model directory"
        )));
    }
    Ok(canonical)
}

fn open_shards(directory: &Path) -> Result<MuseShards, BackendError> {
    let root = fs::canonicalize(directory).map_err(|error| BackendError::Io(error.to_string()))?;
    let mut shards = Vec::new();
    let mut tensors = BTreeMap::new();
    let index_path = directory.join("model.safetensors.index.json");
    let mut tensor_files: BTreeMap<String, String> = BTreeMap::new();
    if index_path.is_file() {
        let text =
            read_contained_text(directory, "model.safetensors.index.json", 64 * 1024 * 1024)?;
        let value =
            JsonValue::parse(&text).map_err(|error| BackendError::Json(error.to_string()))?;
        let root_object = value
            .as_object()
            .ok_or_else(|| BackendError::Json(String::from("index is not an object")))?;
        let weight_map = root_object
            .get("weight_map")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| BackendError::Json(String::from("index.weight_map is missing")))?;
        for (tensor, file) in weight_map {
            let file_name = file.as_str().ok_or_else(|| {
                BackendError::Json(String::from("weight_map file must be a string"))
            })?;
            tensor_files.insert(String::from(tensor.as_str()), file_name.to_string());
        }
    } else {
        let path = shard_path(directory, &root, "model.safetensors")?;
        let shard = Shard::open(&path).map_err(BackendError::Import)?;
        let headers = shard.headers().map_err(BackendError::Import)?;
        for (name, header) in headers {
            tensors.insert(name, (0, header));
        }
        shards.push(shard);
        return Ok(MuseShards { shards, tensors });
    }
    let mut by_file: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tensor, file) in tensor_files {
        by_file.entry(file).or_default().push(tensor);
    }
    for (file, expected) in by_file {
        let path = shard_path(directory, &root, &file)?;
        let shard = Shard::open(&path).map_err(BackendError::Import)?;
        let mut headers = shard.headers().map_err(BackendError::Import)?;
        let shard_index = shards.len();
        for name in expected {
            let header = headers
                .remove(&name)
                .ok_or_else(|| BackendError::Json(format!("shard {file} lacks tensor {name}")))?;
            tensors.insert(name, (shard_index, header));
        }
        shards.push(shard);
    }
    Ok(MuseShards { shards, tensors })
}

fn read_tensor(
    shards: &MuseShards,
    name: &str,
    expected_elements: usize,
) -> Result<Vec<f32>, BackendError> {
    let (shard_index, header) = shards.tensors.get(name).ok_or(BackendError::Model(
        breeze_models::ModelError::MissingTensor,
    ))?;
    if header.encoding != breeze_core::tensor::Encoding::Bf16 {
        return Err(BackendError::Model(
            breeze_models::ModelError::InvalidTensor,
        ));
    }
    let elements = header
        .shape
        .num_elements()
        .map_err(|_| BackendError::Model(breeze_models::ModelError::InvalidTensor))?;
    if usize::try_from(elements).ok() != Some(expected_elements) {
        return Err(BackendError::Model(
            breeze_models::ModelError::InvalidTensor,
        ));
    }
    let byte_len = usize::try_from(header.range.len())
        .map_err(|_| BackendError::Model(breeze_models::ModelError::InvalidTensor))?;
    if byte_len
        != expected_elements.checked_mul(2).ok_or(BackendError::Model(
            breeze_models::ModelError::InvalidTensor,
        ))?
    {
        return Err(BackendError::Model(
            breeze_models::ModelError::InvalidTensor,
        ));
    }
    let mut bytes = vec![0_u8; byte_len];
    shards
        .shards
        .get(*shard_index)
        .ok_or(BackendError::Model(
            breeze_models::ModelError::InvalidTensor,
        ))?
        .read_into(
            ByteRange::new(header.range.offset(), header.range.len())
                .map_err(|_| BackendError::Model(breeze_models::ModelError::InvalidTensor))?,
            &mut bytes,
        )
        .map_err(|error: ImportError| BackendError::Import(error))?;
    let mut values = Vec::with_capacity(expected_elements);
    for index in (0..bytes.len()).step_by(2) {
        let bits = u16::from_le_bytes([bytes[index], bytes[index + 1]]);
        let value = bf16_to_f32(bits);
        if !value.is_finite() {
            return Err(BackendError::Model(breeze_models::ModelError::NonFinite));
        }
        values.push(value);
    }
    Ok(values)
}

fn shape_elements(dimensions: &[usize]) -> Result<usize, BackendError> {
    let mut total = 1_usize;
    for dimension in dimensions {
        total = total.checked_mul(*dimension).ok_or(BackendError::Model(
            breeze_models::ModelError::InvalidTensor,
        ))?;
    }
    Ok(total)
}

fn layer_weights(
    shards: &MuseShards,
    index: usize,
    hidden: usize,
    intermediate: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Result<MuseLayerWeights, BackendError> {
    let prefix = format!("model.language_model.layers.{index}");
    let field = |name: &str| format!("{prefix}.{name}");
    Ok(MuseLayerWeights {
        input_layernorm: read_tensor(shards, &field("input_layernorm.weight"), hidden)?,
        post_attention_layernorm: read_tensor(
            shards,
            &field("post_attention_layernorm.weight"),
            hidden,
        )?,
        pre_feedforward_layernorm: read_tensor(
            shards,
            &field("pre_feedforward_layernorm.weight"),
            hidden,
        )?,
        post_feedforward_layernorm: read_tensor(
            shards,
            &field("post_feedforward_layernorm.weight"),
            hidden,
        )?,
        q_proj: MuseMatrix::dense(read_tensor(
            shards,
            &field("self_attn.q_proj.weight"),
            shape_elements(&[q_dim, hidden])?,
        )?),
        k_proj: MuseMatrix::dense(read_tensor(
            shards,
            &field("self_attn.k_proj.weight"),
            shape_elements(&[kv_dim, hidden])?,
        )?),
        v_proj: MuseMatrix::dense(read_tensor(
            shards,
            &field("self_attn.v_proj.weight"),
            shape_elements(&[kv_dim, hidden])?,
        )?),
        o_proj: MuseMatrix::dense(read_tensor(
            shards,
            &field("self_attn.o_proj.weight"),
            shape_elements(&[hidden, q_dim])?,
        )?),
        attention_gate: MuseMatrix::dense(read_tensor(
            shards,
            &field("self_attn.gate_proj.weight"),
            shape_elements(&[q_dim, hidden])?,
        )?),
        mlp_gate: MuseMatrix::dense(read_tensor(
            shards,
            &field("mlp.gate_proj.weight"),
            shape_elements(&[intermediate, hidden])?,
        )?),
        mlp_up: MuseMatrix::dense(read_tensor(
            shards,
            &field("mlp.up_proj.weight"),
            shape_elements(&[intermediate, hidden])?,
        )?),
        mlp_down: MuseMatrix::dense(read_tensor(
            shards,
            &field("mlp.down_proj.weight"),
            shape_elements(&[hidden, intermediate])?,
        )?),
    })
}

pub fn load_muse_parts(directory: &Path) -> Result<LoadedMuseParts, BackendError> {
    let config = load_config(directory)?;
    let load = || load_weights_for_directory(directory, &config);
    let (weights, tokenizer) = with_tokenizer(directory, load)?;
    Ok(LoadedMuseParts {
        config,
        weights,
        tokenizer,
    })
}

/// Reads the tokenizer while `load` runs.
pub(crate) fn with_tokenizer<T>(
    directory: &Path,
    load: impl FnOnce() -> Result<T, BackendError>,
) -> Result<(T, MuseTokenizer), BackendError> {
    let path = directory.join("tokenizer.json");
    std::thread::scope(|scope| {
        let tokenizer = scope.spawn(|| MuseTokenizer::from_file(&path));
        let loaded = load();
        let tokenizer = tokenizer
            .join()
            .map_err(|_| BackendError::Io(String::from("tokenizer loader panicked")))?
            .map_err(|error: MuseTokenizerError| BackendError::Io(error.to_string()))?;
        Ok((loaded?, tokenizer))
    })
}

pub(crate) fn load_weights_for_directory(
    directory: &Path,
    config: &MuseGlimmerConfig,
) -> Result<MuseWeights, BackendError> {
    if crate::muse_gguf::is_gguf_model(directory)? {
        return crate::muse_gguf::load_weights(directory, config);
    }
    if crate::muse_int4::is_int4_model(directory)? {
        return crate::muse_int4::load_weights(directory, config);
    }
    {
        let shards = open_shards(directory)?;
        let vocab = config.vocab_size();
        let hidden = config.hidden_size();
        let intermediate = config.intermediate_size();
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
            embed_tokens: MuseMatrix::dense(read_tensor(
                &shards,
                "model.language_model.embed_tokens.weight",
                shape_elements(&[vocab, hidden])?,
            )?),
            lm_head: MuseMatrix::dense(read_tensor(
                &shards,
                "lm_head.weight",
                shape_elements(&[vocab, hidden])?,
            )?),
            final_norm: read_tensor(&shards, "model.language_model.norm.weight", hidden)?,
            layers,
        })
    }
}

pub fn load_muse(directory: &Path) -> Result<LoadedMuse, BackendError> {
    let parts = load_muse_parts(directory)?;
    let model = MuseModel::new(parts.config, parts.weights)?;
    Ok(LoadedMuse {
        model,
        tokenizer: parts.tokenizer,
    })
}
