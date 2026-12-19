//! Qwen4 checkpoint inspection and bounded shard reads.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Component, Path, PathBuf};

use breeze_core::tensor::{ByteRange, Encoding, Shape, TensorError};
use breeze_models::qwen4::config::{ConfigError, Qwen4Config, RawQwen4Config};
use breeze_models::qwen4::weights::{
    SectionSummary, ShardInfo, SourceSlice, ValidatedIndex, ValidatedTensor, expected_tensors,
};

use crate::json::{JsonError, JsonValue};

const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;
const MAX_INDEX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// A typed category for checkpoint import failures.
#[derive(Debug, PartialEq, Eq)]
pub enum ImportErrorKind {
    Io,
    Config,
    Json,
    Header,
    Path,
    DuplicateTensor,
    MissingTensor,
    UnexpectedTensor,
    Shape,
    Range,
    Overlap,
    Truncated,
    BufferLength,
    ShortRead,
    TooLarge,
    UnsupportedEncoding,
}

/// A checkpoint import failure with a human-readable diagnostic.
#[derive(Debug, PartialEq, Eq)]
pub struct ImportError {
    kind: ImportErrorKind,
    detail: String,
}

impl ImportError {
    fn new(kind: ImportErrorKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }

    /// Error category.
    pub const fn kind(&self) -> &ImportErrorKind {
        &self.kind
    }

    /// Diagnostic text.
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl std::fmt::Display for ImportError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:?}: {}", self.kind, self.detail)
    }
}

impl std::error::Error for ImportError {}

fn config_error(error: ConfigError) -> ImportError {
    ImportError::new(ImportErrorKind::Config, error.to_string())
}

fn tensor_error(error: TensorError) -> ImportError {
    let kind = match error {
        TensorError::RangeOverflow => ImportErrorKind::Range,
        TensorError::BufferLengthMismatch => ImportErrorKind::BufferLength,
        TensorError::InvalidEncoding => ImportErrorKind::UnsupportedEncoding,
        _ => ImportErrorKind::Shape,
    };
    ImportError::new(kind, error.to_string())
}

fn json_parse_error(context: &str, error: JsonError) -> ImportError {
    ImportError::new(
        ImportErrorKind::Json,
        format!("{context}: {}", error.message()),
    )
}

fn read_limited_text(
    path: &Path,
    limit: u64,
    context: &str,
    model_root: &Path,
) -> Result<String, ImportError> {
    let canonical = fs::canonicalize(path).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Path,
            format!("{context}: cannot resolve {}: {error}", path.display()),
        )
    })?;
    if !canonical.starts_with(model_root) {
        return Err(ImportError::new(
            ImportErrorKind::Path,
            format!("{context}: {} escapes the model directory", path.display()),
        ));
    }
    let pre_metadata = fs::metadata(&canonical).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Io,
            format!("{context}: cannot stat {}: {error}", path.display()),
        )
    })?;
    if !pre_metadata.is_file() {
        return Err(ImportError::new(
            ImportErrorKind::Path,
            format!("{context}: {} is not a regular file", path.display()),
        ));
    }
    let file = File::open(&canonical).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Io,
            format!("{context}: cannot read {}: {error}", path.display()),
        )
    })?;
    let metadata = file.metadata().map_err(|error| {
        ImportError::new(
            ImportErrorKind::Io,
            format!("{context}: cannot stat {}: {error}", path.display()),
        )
    })?;
    if !metadata.is_file() {
        return Err(ImportError::new(
            ImportErrorKind::Path,
            format!("{context}: {} is not a regular file", path.display()),
        ));
    }
    if metadata.len() > limit {
        return Err(ImportError::new(
            ImportErrorKind::TooLarge,
            format!("{context}: {} exceeds the size limit", path.display()),
        ));
    }
    let mut bytes = Vec::new();
    let mut limited = file.take(limit.saturating_add(1));
    limited.read_to_end(&mut bytes).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Io,
            format!("{context}: cannot read {}: {error}", path.display()),
        )
    })?;
    if bytes.len() as u64 > limit {
        return Err(ImportError::new(
            ImportErrorKind::TooLarge,
            format!("{context}: {} exceeds the size limit", path.display()),
        ));
    }
    String::from_utf8(bytes).map_err(|_| {
        ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: {} is not UTF-8", path.display()),
        )
    })
}

fn take_object(
    fields: &mut BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<BTreeMap<String, JsonValue>, ImportError> {
    match fields.remove(key) {
        Some(JsonValue::Object(object)) => Ok(object),
        Some(_) => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: {key} is not an object"),
        )),
        None => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: missing {key}"),
        )),
    }
}

fn take_string(
    fields: &mut BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<String, ImportError> {
    match fields.remove(key) {
        Some(JsonValue::String(value)) => Ok(value),
        Some(_) => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: {key} is not a string"),
        )),
        None => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: missing {key}"),
        )),
    }
}

fn take_bool(
    fields: &mut BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<bool, ImportError> {
    match fields.remove(key) {
        Some(JsonValue::Bool(value)) => Ok(value),
        Some(_) => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: {key} is not a boolean"),
        )),
        None => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: missing {key}"),
        )),
    }
}

fn take_u64(
    fields: &mut BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<u64, ImportError> {
    match fields.remove(key) {
        Some(value) => value.into_u64().ok_or_else(|| {
            ImportError::new(
                ImportErrorKind::Json,
                format!("{context}: {key} is not an unsigned integer"),
            )
        }),
        None => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: missing {key}"),
        )),
    }
}

fn take_string_array(
    fields: &mut BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<Vec<String>, ImportError> {
    match fields.remove(key) {
        Some(JsonValue::Array(items)) => items
            .into_iter()
            .map(|item| {
                item.into_string().ok_or_else(|| {
                    ImportError::new(
                        ImportErrorKind::Json,
                        format!("{context}: {key} contains a non-string"),
                    )
                })
            })
            .collect(),
        Some(_) => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: {key} is not an array"),
        )),
        None => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: missing {key}"),
        )),
    }
}

fn take_u64_array(
    fields: &mut BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<Vec<u64>, ImportError> {
    match fields.remove(key) {
        Some(JsonValue::Array(items)) => items
            .into_iter()
            .map(|item| {
                item.into_u64().ok_or_else(|| {
                    ImportError::new(
                        ImportErrorKind::Json,
                        format!("{context}: {key} contains a non-integer"),
                    )
                })
            })
            .collect(),
        Some(_) => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: {key} is not an array"),
        )),
        None => Err(ImportError::new(
            ImportErrorKind::Json,
            format!("{context}: missing {key}"),
        )),
    }
}

pub(crate) fn parse_config(
    model_dir: &Path,
    model_root: &Path,
) -> Result<Qwen4Config, ImportError> {
    let path = model_dir.join("config.json");
    let text = read_limited_text(&path, MAX_CONFIG_BYTES, "config", model_root)?;
    let value = JsonValue::parse(&text).map_err(|error| json_parse_error("config.json", error))?;
    let mut root = value
        .into_object()
        .ok_or_else(|| ImportError::new(ImportErrorKind::Json, "config.json is not an object"))?;
    if let Some(vision) = root.remove("vision_config")
        && vision.into_object().is_none()
    {
        return Err(ImportError::new(
            ImportErrorKind::Config,
            "vision_config is not an object",
        ));
    }
    let architectures = take_string_array(&mut root, "architectures", "config")?;
    let outer_model_type = take_string(&mut root, "model_type", "config")?;
    let outer_tie_word_embeddings = take_bool(&mut root, "tie_word_embeddings", "config")?;
    let mut text_config = take_object(&mut root, "text_config", "config")?;
    if let Some(mtp) = text_config.remove("mtp")
        && mtp.into_object().is_none()
    {
        return Err(ImportError::new(
            ImportErrorKind::Config,
            "text_config.mtp is not an object",
        ));
    }
    let text_tie_word_embeddings = match text_config.remove("tie_word_embeddings") {
        Some(JsonValue::Bool(value)) => value,
        Some(_) => {
            return Err(ImportError::new(
                ImportErrorKind::Json,
                "text_config.tie_word_embeddings is not a boolean",
            ));
        }
        None => outer_tie_word_embeddings,
    };
    let tie_word_embeddings = outer_tie_word_embeddings || text_tie_word_embeddings;
    let raw = RawQwen4Config {
        architectures,
        outer_model_type,
        text_model_type: take_string(&mut text_config, "model_type", "text_config")?,
        dtype: take_string(&mut text_config, "dtype", "text_config")?,
        tie_word_embeddings,
        vocab_size: take_u64(&mut text_config, "vocab_size", "text_config")?,
        hidden_size: take_u64(&mut text_config, "hidden_size", "text_config")?,
        hc_count: take_u64(&mut text_config, "hc_count", "text_config")?,
        hc_lowrank: take_u64(&mut text_config, "hc_lowrank", "text_config")?,
        num_hidden_layers: take_u64(&mut text_config, "num_hidden_layers", "text_config")?,
        layer_types: take_string_array(&mut text_config, "layer_types", "text_config")?,
        head_dim: take_u64(&mut text_config, "head_dim", "text_config")?,
        num_attention_heads: take_u64(&mut text_config, "num_attention_heads", "text_config")?,
        num_key_value_heads: take_u64(&mut text_config, "num_key_value_heads", "text_config")?,
        linear_num_key_heads: take_u64(&mut text_config, "linear_num_key_heads", "text_config")?,
        linear_num_value_heads: take_u64(
            &mut text_config,
            "linear_num_value_heads",
            "text_config",
        )?,
        linear_key_head_dim: take_u64(&mut text_config, "linear_key_head_dim", "text_config")?,
        linear_value_head_dim: take_u64(&mut text_config, "linear_value_head_dim", "text_config")?,
        linear_conv_kernel_dim: take_u64(
            &mut text_config,
            "linear_conv_kernel_dim",
            "text_config",
        )?,
        num_experts: take_u64(&mut text_config, "num_experts", "text_config")?,
        num_experts_per_tok: take_u64(&mut text_config, "num_experts_per_tok", "text_config")?,
        moe_intermediate_size: take_u64(&mut text_config, "moe_intermediate_size", "text_config")?,
        shared_expert_intermediate_size: take_u64(
            &mut text_config,
            "shared_expert_intermediate_size",
            "text_config",
        )?,
        indexer_n_heads: take_u64(&mut text_config, "indexer_n_heads", "text_config")?,
        indexer_kv_heads: take_u64(&mut text_config, "indexer_kv_heads", "text_config")?,
        indexer_head_dim: take_u64(&mut text_config, "indexer_head_dim", "text_config")?,
        indexer_budget: take_u64(&mut text_config, "indexer_budget", "text_config")?,
        indexer_compress_ratio: take_u64(
            &mut text_config,
            "indexer_compress_ratio",
            "text_config",
        )?,
        ple_layer_ids: take_u64_array(&mut text_config, "ple_layer_ids", "text_config")?,
        ple_embed_dim: take_u64(&mut text_config, "ple_embed_dim", "text_config")?,
        ple_conv_kernel_size: take_u64(&mut text_config, "ple_conv_kernel_size", "text_config")?,
        ngram_size: take_u64(&mut text_config, "ngram_size", "text_config")?,
        heads_per_ngram: take_u64(&mut text_config, "heads_per_ngram", "text_config")?,
        ngram_vocab_size_base: take_u64(&mut text_config, "ngram_vocab_size_base", "text_config")?,
        make_ngram_vocab_size_divisible_by: take_u64(
            &mut text_config,
            "make_ngram_vocab_size_divisible_by",
            "text_config",
        )?,
        split_ngram_parts: take_u64(&mut text_config, "split_ngram_parts", "text_config")?,
    };
    Qwen4Config::new(raw).map_err(config_error)
}

fn parse_index(model_dir: &Path, model_root: &Path) -> Result<Vec<(String, String)>, ImportError> {
    let path = model_dir.join("model.safetensors.index.json");
    let text = read_limited_text(&path, MAX_INDEX_BYTES, "index", model_root)?;
    let value = JsonValue::parse(&text)
        .map_err(|error| json_parse_error("model.safetensors.index.json", error))?;
    let mut root = value.into_object().ok_or_else(|| {
        ImportError::new(
            ImportErrorKind::Json,
            "model.safetensors.index.json is not an object",
        )
    })?;
    if let Some(metadata) = root.remove("metadata")
        && metadata.into_object().is_none()
    {
        return Err(ImportError::new(
            ImportErrorKind::Json,
            "index metadata is not an object",
        ));
    }
    let weight_map = take_object(&mut root, "weight_map", "index")?;
    if weight_map.is_empty() {
        return Err(ImportError::new(
            ImportErrorKind::Json,
            "index weight_map is empty",
        ));
    }
    let mut entries = Vec::with_capacity(weight_map.len());
    for (source, value) in weight_map {
        let Some(shard) = value.into_string() else {
            return Err(ImportError::new(
                ImportErrorKind::Json,
                format!("index entry {source} does not name a shard"),
            ));
        };
        entries.push((source, shard));
    }
    Ok(entries)
}

pub(crate) struct HeaderTensor {
    pub(crate) encoding: Encoding,
    pub(crate) shape: Shape,
    pub(crate) range: ByteRange,
}

struct ShardData {
    name: String,
    data_start: u64,
    data_len: u64,
    entries: BTreeMap<String, HeaderTensor>,
}

fn validate_shard_path(
    model_root: &Path,
    model_dir: &Path,
    shard_name: &str,
    canonical_paths: &mut BTreeMap<(u64, u64), ()>,
) -> Result<PathBuf, ImportError> {
    if shard_name.is_empty() {
        return Err(ImportError::new(
            ImportErrorKind::Path,
            "shard path is empty",
        ));
    }
    let relative = Path::new(shard_name);
    if relative.is_absolute() {
        return Err(ImportError::new(
            ImportErrorKind::Path,
            format!("shard path '{shard_name}' is absolute"),
        ));
    }
    if shard_name
        .split('/')
        .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err(ImportError::new(
            ImportErrorKind::Path,
            format!("shard path '{shard_name}' is not normalized"),
        ));
    }
    for component in relative.components() {
        if !matches!(component, Component::Normal(_)) {
            return Err(ImportError::new(
                ImportErrorKind::Path,
                format!("shard path '{shard_name}' is not normalized"),
            ));
        }
    }
    let path = model_dir.join(relative);
    let canonical = fs::canonicalize(&path).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Path,
            format!("shard '{shard_name}' cannot be resolved: {error}"),
        )
    })?;
    if !canonical.starts_with(model_root) {
        return Err(ImportError::new(
            ImportErrorKind::Path,
            format!("shard '{shard_name}' escapes the model directory"),
        ));
    }
    let metadata = fs::metadata(&canonical).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Path,
            format!("shard '{shard_name}' cannot be inspected: {error}"),
        )
    })?;
    if !metadata.is_file() {
        return Err(ImportError::new(
            ImportErrorKind::Path,
            format!("shard '{shard_name}' is not a regular file"),
        ));
    }
    let identity = (metadata.dev(), metadata.ino());
    if canonical_paths.contains_key(&identity) {
        return Err(ImportError::new(
            ImportErrorKind::Path,
            format!("shard '{shard_name}' aliases another shard path"),
        ));
    }
    canonical_paths.insert(identity, ());
    Ok(canonical)
}

pub(crate) fn parse_header(
    bytes: &[u8],
    data_len: u64,
    shard_name: &str,
) -> Result<BTreeMap<String, HeaderTensor>, ImportError> {
    let text = core::str::from_utf8(bytes).map_err(|_| {
        ImportError::new(
            ImportErrorKind::Header,
            format!("shard '{shard_name}' header is not UTF-8"),
        )
    })?;
    let value = JsonValue::parse(text).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Header,
            format!("shard '{shard_name}' header is invalid JSON: {error}"),
        )
    })?;
    let root = value.into_object().ok_or_else(|| {
        ImportError::new(
            ImportErrorKind::Header,
            format!("shard '{shard_name}' header is not an object"),
        )
    })?;
    let mut entries = BTreeMap::new();
    for (name, tensor) in root {
        if name == "__metadata__" {
            if tensor.into_object().is_none() {
                return Err(ImportError::new(
                    ImportErrorKind::Header,
                    format!("shard '{shard_name}' metadata is not an object"),
                ));
            }
            continue;
        }
        let mut fields = tensor.into_object().ok_or_else(|| {
            ImportError::new(
                ImportErrorKind::Header,
                format!("shard '{shard_name}' tensor '{name}' is not an object"),
            )
        })?;
        let dtype = take_string(&mut fields, "dtype", "header")?;
        let dims = take_u64_array(&mut fields, "shape", "header")?;
        let offsets = take_u64_array(&mut fields, "data_offsets", "header")?;
        if offsets.len() != 2 {
            return Err(ImportError::new(
                ImportErrorKind::Header,
                format!("shard '{shard_name}' tensor '{name}' has invalid offsets"),
            ));
        }
        let shape = Shape::new(&dims).map_err(tensor_error)?;
        let encoding = match dtype.as_str() {
            "BF16" => Encoding::Bf16,
            "I64" => Encoding::I64,
            other => {
                return Err(ImportError::new(
                    ImportErrorKind::UnsupportedEncoding,
                    format!("shard '{shard_name}' tensor '{name}' uses unsupported dtype {other}"),
                ));
            }
        };
        let start = offsets[0];
        let end = offsets[1];
        if end < start {
            return Err(ImportError::new(
                ImportErrorKind::Range,
                format!("shard '{shard_name}' tensor '{name}' has reversed offsets"),
            ));
        }
        let range = ByteRange::new(start, end - start).map_err(tensor_error)?;
        if range.end() > data_len {
            return Err(ImportError::new(
                ImportErrorKind::Truncated,
                format!("shard '{shard_name}' tensor '{name}' is truncated"),
            ));
        }
        if shape.byte_len(&encoding).map_err(tensor_error)? != range.len() {
            return Err(ImportError::new(
                ImportErrorKind::Shape,
                format!(
                    "shard '{shard_name}' tensor '{name}' byte length does not match its shape"
                ),
            ));
        }
        entries.insert(
            name,
            HeaderTensor {
                encoding,
                shape,
                range,
            },
        );
    }
    let mut ranges = Vec::with_capacity(entries.len());
    for tensor in entries.values() {
        ranges.push((tensor.range.offset(), tensor.range.end()));
    }
    ranges.sort_by_key(|(start, _)| *start);
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(ImportError::new(
                ImportErrorKind::Overlap,
                format!("shard '{shard_name}' has overlapping tensor ranges"),
            ));
        }
    }
    Ok(entries)
}

fn read_shard(
    model_root: &Path,
    model_dir: &Path,
    shard_name: String,
    expected_sources: &[String],
    canonical_paths: &mut BTreeMap<(u64, u64), ()>,
) -> Result<ShardData, ImportError> {
    let path = validate_shard_path(model_root, model_dir, &shard_name, canonical_paths)?;
    let file = File::open(&path).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Io,
            format!("cannot open shard '{shard_name}': {error}"),
        )
    })?;
    let file_metadata = file.metadata().map_err(|error| {
        ImportError::new(
            ImportErrorKind::Io,
            format!("cannot stat shard '{shard_name}': {error}"),
        )
    })?;
    if !file_metadata.is_file() {
        return Err(ImportError::new(
            ImportErrorKind::Path,
            format!("shard '{shard_name}' is not a regular file"),
        ));
    }
    let file_len = file_metadata.len();
    if file_len < 8 {
        return Err(ImportError::new(
            ImportErrorKind::Truncated,
            format!("shard '{shard_name}' has no header length"),
        ));
    }
    let mut length_bytes = [0_u8; 8];
    file.read_exact_at(&mut length_bytes, 0).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Truncated,
            format!("shard '{shard_name}' header length is truncated: {error}"),
        )
    })?;
    let header_len = u64::from_le_bytes(length_bytes);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(ImportError::new(
            ImportErrorKind::Header,
            format!("shard '{shard_name}' header length is out of range"),
        ));
    }
    let data_start = 8_u64.checked_add(header_len).ok_or_else(|| {
        ImportError::new(
            ImportErrorKind::Range,
            format!("shard '{shard_name}' header offset overflowed"),
        )
    })?;
    if data_start > file_len {
        return Err(ImportError::new(
            ImportErrorKind::Truncated,
            format!("shard '{shard_name}' header is truncated"),
        ));
    }
    let data_len = file_len - data_start;
    let header_size = usize::try_from(header_len).map_err(|_| {
        ImportError::new(
            ImportErrorKind::Header,
            format!("shard '{shard_name}' header is too large"),
        )
    })?;
    let mut header_bytes = vec![0_u8; header_size];
    file.read_exact_at(&mut header_bytes, 8).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Truncated,
            format!("shard '{shard_name}' header is truncated: {error}"),
        )
    })?;
    let entries = parse_header(&header_bytes, data_len, &shard_name)?;
    if entries.len() != expected_sources.len() {
        return Err(ImportError::new(
            ImportErrorKind::Header,
            format!("shard '{shard_name}' header does not match the index"),
        ));
    }
    for source in expected_sources {
        if !entries.contains_key(source) {
            return Err(ImportError::new(
                ImportErrorKind::Header,
                format!("shard '{shard_name}' is missing indexed tensor '{source}'"),
            ));
        }
    }
    Ok(ShardData {
        name: shard_name,
        data_start,
        data_len,
        entries,
    })
}

fn source_core(source: &str) -> Option<&str> {
    if source == "lm_head.weight" {
        Some(source)
    } else if let Some(rest) = source.strip_prefix("model.language_model.") {
        Some(rest)
    } else if let Some(rest) = source.strip_prefix("model.") {
        Some(rest)
    } else {
        None
    }
}

fn expectation_core(name: &str) -> &str {
    name.strip_prefix("model.").unwrap_or(name)
}

fn ple_shard_core(core: &str) -> Option<(String, u64)> {
    let marker = ".shard_";
    let suffix = ".weight";
    let position = core.rfind(marker)?;
    let rest = &core[position + marker.len()..];
    let digits = rest.strip_suffix(suffix)?;
    if digits.is_empty()
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let index = digits.parse().ok()?;
    let mut logical = String::with_capacity(core.len() - digits.len() + 1);
    logical.push_str(&core[..position]);
    logical.push_str(suffix);
    Some((logical, index))
}

enum LookupCore<'a> {
    Borrowed(&'a str),
    Owned(String),
}

impl LookupCore<'_> {
    fn as_str(&self) -> &str {
        match self {
            Self::Borrowed(value) => value,
            Self::Owned(value) => value,
        }
    }
}

fn checked_add_bytes(total: u64, amount: u64, context: &str) -> Result<u64, ImportError> {
    total.checked_add(amount).ok_or_else(|| {
        ImportError::new(
            ImportErrorKind::Shape,
            format!("{context} byte count overflowed"),
        )
    })
}

/// Inspect a local Qwen4 model directory without reading weight payloads.
pub fn inspect(model_dir: &Path) -> Result<ValidatedIndex, ImportError> {
    let metadata = fs::metadata(model_dir).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Io,
            format!("cannot stat model directory: {error}"),
        )
    })?;
    if !metadata.is_dir() {
        return Err(ImportError::new(
            ImportErrorKind::Io,
            "model path is not a directory",
        ));
    }
    let model_root = fs::canonicalize(model_dir).map_err(|error| {
        ImportError::new(
            ImportErrorKind::Path,
            format!("cannot resolve model directory: {error}"),
        )
    })?;
    let config = parse_config(model_dir, &model_root)?;
    let index_entries = parse_index(model_dir, &model_root)?;
    let mut shard_groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (source, shard) in index_entries {
        if let Some(sources) = shard_groups.get_mut(&shard) {
            sources.push(source);
        } else {
            shard_groups.insert(shard, vec![source]);
        }
    }
    let mut shards = Vec::with_capacity(shard_groups.len());
    let mut canonical_paths = BTreeMap::new();
    for (shard_name, sources) in shard_groups {
        shards.push(read_shard(
            &model_root,
            model_dir,
            shard_name,
            &sources,
            &mut canonical_paths,
        )?);
    }
    drop(canonical_paths);
    let expectations = expected_tensors(&config).map_err(config_error)?;
    let mut lookup: BTreeMap<&str, usize> = BTreeMap::new();
    for (index, expectation) in expectations.iter().enumerate() {
        lookup.insert(expectation_core(expectation.logical_name()), index);
    }
    let mut collected: Vec<Vec<(u64, SourceSlice)>> =
        (0..expectations.len()).map(|_| Vec::new()).collect();
    let mut vision_count = 0_u64;
    let mut vision_bytes = 0_u64;
    let mut draft_count = 0_u64;
    let mut draft_bytes = 0_u64;
    for (shard_index, shard) in shards.iter_mut().enumerate() {
        let shard_index = u32::try_from(shard_index).map_err(|_| {
            ImportError::new(
                ImportErrorKind::Shape,
                "too many shards for the validated index",
            )
        })?;
        let entries = core::mem::take(&mut shard.entries);
        for (source, header) in entries {
            if source.starts_with("model.visual.") || source.starts_with("mtp.") {
                let bytes = header
                    .shape
                    .byte_len(&header.encoding)
                    .map_err(tensor_error)?;
                if source.starts_with("model.visual.") {
                    vision_count = vision_count.checked_add(1).ok_or_else(|| {
                        ImportError::new(ImportErrorKind::Shape, "vision tensor count overflowed")
                    })?;
                    vision_bytes = checked_add_bytes(vision_bytes, bytes, "vision")?;
                } else {
                    draft_count = draft_count.checked_add(1).ok_or_else(|| {
                        ImportError::new(ImportErrorKind::Shape, "draft tensor count overflowed")
                    })?;
                    draft_bytes = checked_add_bytes(draft_bytes, bytes, "draft")?;
                }
                continue;
            }
            let Some(core) = source_core(&source) else {
                return Err(ImportError::new(
                    ImportErrorKind::UnexpectedTensor,
                    format!("unexpected source tensor '{source}'"),
                ));
            };
            let (lookup_core, slice_index_option) = match ple_shard_core(core) {
                Some((logical, slice_index)) => (LookupCore::Owned(logical), Some(slice_index)),
                None => (LookupCore::Borrowed(core), None),
            };
            let Some(&expectation_index) = lookup.get(lookup_core.as_str()) else {
                return Err(ImportError::new(
                    ImportErrorKind::UnexpectedTensor,
                    format!("unexpected source tensor '{source}'"),
                ));
            };
            let expectation = &expectations[expectation_index];
            let is_lm_head = expectation.logical_name() == "lm_head.weight";
            if is_lm_head != (source == "lm_head.weight") {
                return Err(ImportError::new(
                    ImportErrorKind::UnexpectedTensor,
                    format!("unexpected source tensor '{source}'"),
                ));
            }
            let slice_index = match slice_index_option {
                Some(index) => {
                    if !expectation.is_ple_ngram() || index >= expectation.slice_count() {
                        return Err(ImportError::new(
                            ImportErrorKind::UnexpectedTensor,
                            format!("unexpected sharded tensor '{source}'"),
                        ));
                    }
                    index
                }
                None => {
                    if expectation.is_ple_ngram() && expectation.slice_count() > 1 {
                        return Err(ImportError::new(
                            ImportErrorKind::MissingTensor,
                            format!("PLE embedding '{source}' must use its sharded source keys"),
                        ));
                    }
                    0
                }
            };
            if &header.encoding != expectation.encoding() {
                return Err(ImportError::new(
                    ImportErrorKind::UnsupportedEncoding,
                    format!("tensor '{source}' has an unexpected dtype"),
                ));
            }
            if &header.shape != expectation.slice_shape() {
                return Err(ImportError::new(
                    ImportErrorKind::Shape,
                    format!("tensor '{source}' has an unexpected shape"),
                ));
            }
            let HeaderTensor {
                encoding: _,
                shape,
                range,
            } = header;
            collected[expectation_index].push((
                slice_index,
                SourceSlice::new(shard_index, source, range, shape),
            ));
        }
    }
    drop(lookup);
    let mut shard_infos = Vec::with_capacity(shards.len());
    for shard in shards {
        shard_infos.push(
            ShardInfo::new(shard.name, shard.data_start, shard.data_len).map_err(tensor_error)?,
        );
    }
    let mut tensors = Vec::new();
    let mut metadata_tensors = Vec::new();
    for (expectation_index, expectation) in expectations.into_iter().enumerate() {
        let mut slices_with_index = core::mem::take(&mut collected[expectation_index]);
        let optional = expectation.is_optional();
        let expected_slices = expectation.slice_count();
        if slices_with_index.is_empty() {
            if optional {
                continue;
            }
            return Err(ImportError::new(
                ImportErrorKind::MissingTensor,
                format!("missing tensor '{}'", expectation.logical_name()),
            ));
        }
        if slices_with_index.len() as u64 > expected_slices {
            return Err(ImportError::new(
                ImportErrorKind::DuplicateTensor,
                format!(
                    "tensor '{}' has duplicate source slices",
                    expectation.logical_name()
                ),
            ));
        }
        slices_with_index.sort_by_key(|(slice_index, _)| *slice_index);
        let mut previous_index: Option<u64> = None;
        for (slice_index, _) in &slices_with_index {
            if previous_index == Some(*slice_index) {
                return Err(ImportError::new(
                    ImportErrorKind::DuplicateTensor,
                    format!(
                        "tensor '{}' has duplicate source slices",
                        expectation.logical_name()
                    ),
                ));
            }
            previous_index = Some(*slice_index);
        }
        for (position, (slice_index, _)) in slices_with_index.iter().enumerate() {
            if *slice_index != position as u64 {
                return Err(ImportError::new(
                    ImportErrorKind::MissingTensor,
                    format!(
                        "tensor '{}' has missing source slices",
                        expectation.logical_name()
                    ),
                ));
            }
        }
        if slices_with_index.len() as u64 != expected_slices {
            return Err(ImportError::new(
                ImportErrorKind::MissingTensor,
                format!(
                    "tensor '{}' has missing source slices",
                    expectation.logical_name()
                ),
            ));
        }
        let mut slices = Vec::with_capacity(slices_with_index.len());
        for (_, slice) in slices_with_index {
            slices.push(slice);
        }
        let tensor =
            ValidatedTensor::from_expectation(expectation, slices).map_err(tensor_error)?;
        if optional {
            metadata_tensors.push(tensor);
        } else {
            tensors.push(tensor);
        }
    }
    ValidatedIndex::new(
        config,
        shard_infos,
        tensors,
        metadata_tensors,
        SectionSummary::new(vision_count, vision_bytes),
        SectionSummary::new(draft_count, draft_bytes),
    )
    .map_err(tensor_error)
}

/// A read-only handle to one safetensors shard.
pub struct Shard {
    file: File,
    data_start: u64,
    data_len: u64,
}

impl Shard {
    /// Open a shard and compute its bounded data section.
    pub fn open(path: &Path) -> Result<Self, ImportError> {
        let pre_metadata = fs::metadata(path).map_err(|error| {
            ImportError::new(
                ImportErrorKind::Io,
                format!("cannot stat shard {}: {error}", path.display()),
            )
        })?;
        if !pre_metadata.is_file() {
            return Err(ImportError::new(
                ImportErrorKind::Path,
                "shard is not a regular file",
            ));
        }
        let file = File::open(path).map_err(|error| {
            ImportError::new(
                ImportErrorKind::Io,
                format!("cannot open shard {}: {error}", path.display()),
            )
        })?;
        let file_metadata = file.metadata().map_err(|error| {
            ImportError::new(
                ImportErrorKind::Io,
                format!("cannot stat shard {}: {error}", path.display()),
            )
        })?;
        if !file_metadata.is_file() {
            return Err(ImportError::new(
                ImportErrorKind::Path,
                "shard is not a regular file",
            ));
        }
        let file_len = file_metadata.len();
        if file_len < 8 {
            return Err(ImportError::new(
                ImportErrorKind::Truncated,
                "shard has no header length",
            ));
        }
        let mut length_bytes = [0_u8; 8];
        file.read_exact_at(&mut length_bytes, 0).map_err(|error| {
            ImportError::new(
                ImportErrorKind::Truncated,
                format!("shard header length is truncated: {error}"),
            )
        })?;
        let header_len = u64::from_le_bytes(length_bytes);
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            return Err(ImportError::new(
                ImportErrorKind::Header,
                "shard header length is out of range",
            ));
        }
        let data_start = 8_u64.checked_add(header_len).ok_or_else(|| {
            ImportError::new(ImportErrorKind::Range, "shard header offset overflowed")
        })?;
        if data_start > file_len {
            return Err(ImportError::new(
                ImportErrorKind::Truncated,
                "shard header is truncated",
            ));
        }
        Ok(Self {
            file,
            data_start,
            data_len: file_len - data_start,
        })
    }

    /// Parse the shard header into tensor metadata.
    pub(crate) fn headers(&self) -> Result<BTreeMap<String, HeaderTensor>, ImportError> {
        let header_len = self
            .data_start
            .checked_sub(8)
            .ok_or_else(|| ImportError::new(ImportErrorKind::Header, "invalid data start"))?;
        let mut bytes = vec![
            0_u8;
            usize::try_from(header_len).map_err(|_| {
                ImportError::new(
                    ImportErrorKind::Header,
                    "shard header does not fit in memory",
                )
            })?
        ];
        self.file.read_exact_at(&mut bytes, 8).map_err(|error| {
            ImportError::new(
                ImportErrorKind::Truncated,
                format!("shard header is truncated: {error}"),
            )
        })?;
        parse_header(&bytes, self.data_len, "shard")
    }

    /// Read one validated byte range into a caller-provided buffer.
    pub fn read_into(&self, range: ByteRange, buffer: &mut [u8]) -> Result<(), ImportError> {
        let requested = usize::try_from(range.len()).map_err(|_| {
            buffer.fill(0);
            ImportError::new(
                ImportErrorKind::BufferLength,
                "byte range does not fit in the host buffer",
            )
        })?;
        if buffer.len() != requested {
            buffer.fill(0);
            return Err(ImportError::new(
                ImportErrorKind::BufferLength,
                "buffer length does not match the byte range",
            ));
        }
        if range.end() > self.data_len {
            buffer.fill(0);
            return Err(ImportError::new(
                ImportErrorKind::Truncated,
                "byte range exceeds the shard data section",
            ));
        }
        let offset = match self.data_start.checked_add(range.offset()) {
            Some(offset) => offset,
            None => {
                buffer.fill(0);
                return Err(ImportError::new(
                    ImportErrorKind::Range,
                    "byte offset overflowed",
                ));
            }
        };
        match self.file.read_exact_at(buffer, offset) {
            Ok(()) => Ok(()),
            Err(error) => {
                buffer.fill(0);
                Err(ImportError::new(
                    ImportErrorKind::ShortRead,
                    format!("short read at offset {offset}: {error}"),
                ))
            }
        }
    }
}
