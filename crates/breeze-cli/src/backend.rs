//! CLI-owned model loading and device adapter.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::OnceLock;

use breeze_core::budget::{Bytes, Hardware, MemoryPlan, Options, Requirements, plan};
use breeze_core::quant::{Encoding as QuantEncoding, unpack_row};
use breeze_core::tensor::{ByteRange, Shape};
use breeze_models::qwen4::config::Qwen4Config;
use breeze_models::qwen4::convert::row_layout;
use breeze_models::qwen4::forward::{
    ModelOptions, Qwen4Architecture, Qwen4Model, Qwen4State, TensorReader,
    load_qwen4_with_reader_plan,
};
use breeze_models::qwen4::weights::ValidatedTensor;
use breeze_models::{Architecture, Model, ModelError, WeightSource};

use crate::convert::validate as validate_converted;
use crate::json::JsonValue;
use crate::shards::{ImportError, Shard, inspect, parse_config};

/// Model loading failures.
#[derive(Debug)]
pub enum BackendError {
    Import(ImportError),
    Model(ModelError),
    Json(String),
    Io(String),
    LossyRequiresOptIn,
    Convert(String),
    Budget(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Import(error) => write!(formatter, "checkpoint import failed: {error}"),
            Self::Model(error) => write!(formatter, "model failed: {error}"),
            Self::Json(detail) => write!(formatter, "configuration is invalid: {detail}"),
            Self::Io(detail) => write!(formatter, "I/O failed: {detail}"),
            Self::LossyRequiresOptIn => {
                formatter.write_str("lossy artifact requires --allow-lossy")
            }
            Self::Convert(detail) => write!(formatter, "converted artifact is invalid: {detail}"),
            Self::Budget(detail) => write!(formatter, "memory admission failed: {detail}"),
        }
    }
}

impl std::error::Error for BackendError {}

impl From<ImportError> for BackendError {
    fn from(error: ImportError) -> Self {
        Self::Import(error)
    }
}

impl From<ModelError> for BackendError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

impl From<std::io::Error> for BackendError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

/// CLI-owned host adapter. On macOS this holds the validated safe Metal device.
pub struct DeviceAdapter {
    #[cfg(target_os = "macos")]
    _device: Option<breeze_metal::Device>,
}

impl DeviceAdapter {
    pub fn open() -> Result<Self, BackendError> {
        #[cfg(target_os = "macos")]
        {
            let device = breeze_metal::Device::open().map_err(|error| {
                BackendError::Budget(format!("Metal device is unavailable: {error}"))
            })?;
            Ok(Self {
                _device: Some(device),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(BackendError::Budget(String::from(
                "Metal device is unavailable on this host",
            )))
        }
    }

    fn offline() -> Self {
        Self {
            #[cfg(target_os = "macos")]
            _device: None,
        }
    }
}

/// Loaded model and initial state.
pub struct LoadedModel {
    pub model: Qwen4Model,
    pub adapter: DeviceAdapter,
}

impl Model for LoadedModel {
    type State = Qwen4State;

    fn start(&mut self) -> Result<Self::State, ModelError> {
        self.model.start()
    }

    fn advance(
        &mut self,
        state: &mut Self::State,
        ids: &[u32],
    ) -> Result<breeze_models::Logits, ModelError> {
        self.model.advance(state, ids)
    }

    fn checkpoint(&mut self, state: &Self::State) -> Result<breeze_models::Checkpoint, ModelError> {
        self.model.checkpoint(state)
    }

    fn restore(&mut self, snapshot: &breeze_models::Checkpoint) -> Result<Self::State, ModelError> {
        self.model.restore(snapshot)
    }

    fn context_limit(&self) -> usize {
        self.model.context_limit()
    }

    fn valid_token_count(&self) -> usize {
        self.model
            .valid_token_count()
            .min(crate::tokenizer::VALID_TOKEN_COUNT as usize)
    }
}

struct ShardWeightSource {
    shards: Vec<Shard>,
}

impl WeightSource for ShardWeightSource {
    fn read_tensor(&mut self, tensor: &ValidatedTensor) -> Result<Vec<u8>, ModelError> {
        let expected = usize::try_from(
            tensor
                .shape()
                .byte_len(tensor.encoding())
                .map_err(|_| ModelError::InvalidTensor)?,
        )
        .map_err(|_| ModelError::InvalidTensor)?;
        let mut output = vec![0_u8; expected];
        let mut offset = 0_usize;
        for slice in tensor.slices() {
            let shard = self
                .shards
                .get(slice.shard_index() as usize)
                .ok_or(ModelError::InvalidTensor)?;
            let length =
                usize::try_from(slice.range().len()).map_err(|_| ModelError::InvalidTensor)?;
            let end = offset
                .checked_add(length)
                .ok_or(ModelError::InvalidTensor)?;
            if end > expected {
                return Err(ModelError::InvalidTensor);
            }
            shard
                .read_into(
                    ByteRange::new(slice.range().offset(), slice.range().len())
                        .map_err(|_| ModelError::InvalidTensor)?,
                    &mut output[offset..end],
                )
                .map_err(|_| ModelError::InvalidTensor)?;
            offset = end;
        }
        if offset != expected {
            return Err(ModelError::InvalidTensor);
        }
        Ok(output)
    }
}

pub(crate) fn read_contained_text(
    directory: &Path,
    name: &str,
    limit: u64,
) -> Result<String, BackendError> {
    let root = fs::canonicalize(directory).map_err(|error| BackendError::Io(error.to_string()))?;
    let path = directory.join(name);
    let canonical = fs::canonicalize(&path).map_err(|error| BackendError::Io(error.to_string()))?;
    if !canonical.starts_with(&root) {
        return Err(BackendError::Json(format!(
            "{name} escapes the model directory"
        )));
    }
    let pre_metadata =
        fs::metadata(&canonical).map_err(|error| BackendError::Io(error.to_string()))?;
    if !pre_metadata.is_file() {
        return Err(BackendError::Json(format!("{name} is not a regular file")));
    }
    if pre_metadata.len() > limit {
        return Err(BackendError::Json(format!("{name} exceeds the size limit")));
    }
    let file = File::open(&canonical).map_err(|error| BackendError::Io(error.to_string()))?;
    let metadata = file
        .metadata()
        .map_err(|error| BackendError::Io(error.to_string()))?;
    if !metadata.is_file() {
        return Err(BackendError::Json(format!("{name} is not a regular file")));
    }
    if metadata.len() > limit {
        return Err(BackendError::Json(format!("{name} exceeds the size limit")));
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| BackendError::Io(error.to_string()))?;
    if bytes.len() as u64 > limit {
        return Err(BackendError::Json(format!("{name} exceeds the size limit")));
    }
    String::from_utf8(bytes).map_err(|_| BackendError::Json(format!("{name} is not UTF-8")))
}

fn optional_number(
    fields: &BTreeMap<String, JsonValue>,
    name: &str,
) -> Result<Option<f64>, BackendError> {
    match fields.get(name) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(text)) => text
            .parse::<f64>()
            .map(Some)
            .map_err(|_| BackendError::Json(format!("{name} is not a number"))),
        Some(_) => Err(BackendError::Json(format!("{name} is not a number"))),
    }
}

fn optional_u64(
    fields: &BTreeMap<String, JsonValue>,
    name: &str,
) -> Result<Option<u64>, BackendError> {
    match fields.get(name) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(text)) => text
            .parse::<u64>()
            .map(Some)
            .map_err(|_| BackendError::Json(format!("{name} is not an unsigned integer"))),
        Some(_) => Err(BackendError::Json(format!(
            "{name} is not an unsigned integer"
        ))),
    }
}

fn parse_model_options(directory: &Path, context: usize) -> Result<ModelOptions, BackendError> {
    let text = read_contained_text(directory, "config.json", 1024 * 1024)?;
    let config = JsonValue::parse(&text).map_err(|error| BackendError::Json(error.to_string()))?;
    let root = config
        .as_object()
        .ok_or_else(|| BackendError::Json(String::from("config is not an object")))?;
    let text_config = root
        .get("text_config")
        .ok_or_else(|| BackendError::Json(String::from("missing text_config")))?;
    let text_object = text_config
        .as_object()
        .ok_or_else(|| BackendError::Json(String::from("text_config is not an object")))?;
    let eos = match text_object.get("eos_token_id") {
        Some(JsonValue::Number(text)) => text
            .parse::<u64>()
            .map_err(|_| BackendError::Json(String::from("invalid eos_token_id")))?,
        Some(JsonValue::Array(items)) => items
            .first()
            .and_then(|item| match item {
                JsonValue::Number(text) => text.parse::<u64>().ok(),
                _ => None,
            })
            .ok_or_else(|| BackendError::Json(String::from("invalid eos_token_id")))?,
        _ => return Err(BackendError::Json(String::from("missing eos_token_id"))),
    };
    let eos = u32::try_from(eos).map_err(|_| BackendError::Json(String::from("eos too large")))?;
    let epsilon = match optional_number(text_object, "rms_norm_eps")? {
        Some(value) if value.is_finite() && value > 0.0 => value as f32,
        Some(_) => {
            return Err(BackendError::Json(String::from(
                "rms_norm_eps must be positive",
            )));
        }
        None => 1e-6_f32,
    };
    let head_dim = usize::try_from(
        optional_u64(text_object, "head_dim")?
            .ok_or_else(|| BackendError::Json(String::from("missing head_dim")))?,
    )
    .map_err(|_| BackendError::Json(String::from("head_dim is too large")))?;
    let rope_fields = match text_object.get("rope_parameters") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Object(fields)) => Some(fields),
        Some(_) => {
            return Err(BackendError::Json(String::from(
                "rope_parameters is not an object",
            )));
        }
    };
    let partial_factor = match rope_fields {
        Some(fields) => match optional_number(fields, "partial_rotary_factor")? {
            Some(value) => value,
            None => optional_number(text_object, "partial_rotary_factor")?.unwrap_or(1.0),
        },
        None => optional_number(text_object, "partial_rotary_factor")?.unwrap_or(1.0),
    };
    if !partial_factor.is_finite() || partial_factor <= 0.0 || partial_factor > 1.0 {
        return Err(BackendError::Json(String::from(
            "partial_rotary_factor must be in (0, 1]",
        )));
    }
    let rotary_width = match text_object.get("rotary_width") {
        None | Some(JsonValue::Null) => {
            let width = (head_dim as f64) * partial_factor;
            if !width.is_finite() || width < 1.0 || width > head_dim as f64 {
                return Err(BackendError::Json(String::from(
                    "computed rotary_width is out of range",
                )));
            }
            width as usize
        }
        Some(JsonValue::Number(text)) => {
            let width = text.parse::<u64>().map_err(|_| {
                BackendError::Json(String::from("rotary_width is not an unsigned integer"))
            })?;
            if width == 0 || width > head_dim as u64 {
                return Err(BackendError::Json(String::from(
                    "rotary_width is out of range",
                )));
            }
            usize::try_from(width)
                .map_err(|_| BackendError::Json(String::from("rotary_width is too large")))?
        }
        Some(_) => {
            return Err(BackendError::Json(String::from(
                "rotary_width is not an unsigned integer",
            )));
        }
    };
    let rope_theta = match rope_fields {
        Some(fields) => match optional_number(fields, "rope_theta")? {
            Some(value) => value,
            None => optional_number(text_object, "rope_theta")?.unwrap_or(10_000_000.0),
        },
        None => optional_number(text_object, "rope_theta")?.unwrap_or(10_000_000.0),
    };
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(BackendError::Json(String::from(
            "rope_theta must be positive",
        )));
    }
    let hidden_act = match text_object.get("hidden_act") {
        None | Some(JsonValue::Null) => "sigmoid",
        Some(JsonValue::String(text)) => text.as_str(),
        Some(_) => {
            return Err(BackendError::Json(String::from(
                "hidden_act is not a string",
            )));
        }
    };
    let gate = match text_object.get("output_gate_type") {
        None | Some(JsonValue::Null) => hidden_act,
        Some(JsonValue::String(text)) if text.is_empty() => hidden_act,
        Some(JsonValue::String(text)) => text.as_str(),
        Some(_) => {
            return Err(BackendError::Json(String::from(
                "output_gate_type is not a string",
            )));
        }
    };
    let sigmoid_output_gate = match gate {
        "sigmoid" => true,
        "silu" => false,
        other => {
            return Err(BackendError::Json(format!(
                "unsupported output gate: {other}"
            )));
        }
    };
    let normalize_topk = match text_object.get("norm_topk_prob") {
        None | Some(JsonValue::Null) => true,
        Some(JsonValue::Bool(value)) => *value,
        Some(_) => {
            return Err(BackendError::Json(String::from(
                "norm_topk_prob is not a boolean",
            )));
        }
    };
    let ple_seed = optional_u64(text_object, "seed")?.unwrap_or(1234);
    if context == 0 {
        return Err(BackendError::Json(String::from("context must be positive")));
    }
    Ok(ModelOptions {
        eos_token_id: eos,
        epsilon,
        rope_theta,
        rotary_dim: rotary_width,
        sigmoid_output_gate,
        max_positions: context,
        normalize_topk,
        ple_seed,
    })
}

struct ConvertedTensor {
    file: String,
    offset: u64,
    length: u64,
    shape: Vec<u64>,
    encoding_name: String,
    group: Option<usize>,
    row_stride: usize,
}

struct ConvertedReader {
    tensors: BTreeMap<String, ConvertedTensor>,
    files: BTreeMap<String, File>,
    tag: u64,
}

fn json_u64(value: &JsonValue, field: &str) -> Result<u64, BackendError> {
    let JsonValue::Number(text) = value else {
        return Err(BackendError::Json(format!("{field} is not a number")));
    };
    text.parse::<u64>()
        .map_err(|_| BackendError::Json(format!("{field} is not an unsigned integer")))
}

fn json_u64_array(value: &JsonValue, field: &str) -> Result<Vec<u64>, BackendError> {
    let JsonValue::Array(items) = value else {
        return Err(BackendError::Json(format!("{field} is not an array")));
    };
    let mut values = Vec::with_capacity(items.len());
    for item in items {
        values.push(json_u64(item, field)?);
    }
    Ok(values)
}

impl ConvertedReader {
    fn from_manifest(directory: &Path, value: &JsonValue) -> Result<Self, BackendError> {
        let root = value
            .as_object()
            .ok_or_else(|| BackendError::Json(String::from("manifest is not an object")))?;
        let tensors = root
            .get("tensors")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| BackendError::Json(String::from("manifest tensors are missing")))?;
        let mut map = BTreeMap::new();
        let mut files = BTreeMap::new();
        let mut tag = 0xcbf2_9ce4_8422_2325_u64;
        let mut hash_byte = |value: u8| {
            tag ^= u64::from(value);
            tag = tag.wrapping_mul(0x0000_0100_0000_01b3);
        };
        if let Some(recipe) = root.get("recipe").and_then(JsonValue::as_str) {
            for byte in recipe.bytes() {
                hash_byte(byte);
            }
        }
        if let Some(lossy) = root.get("lossy").and_then(JsonValue::as_bool) {
            hash_byte(u8::from(lossy));
        }
        for tensor in tensors {
            let fields = tensor
                .as_object()
                .ok_or_else(|| BackendError::Json(String::from("tensor is not an object")))?;
            let name = fields
                .get("name")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| BackendError::Json(String::from("tensor name is missing")))?
                .to_string();
            let file = fields
                .get("file")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| BackendError::Json(String::from("tensor file is missing")))?
                .to_string();
            let offset = json_u64(
                fields
                    .get("offset")
                    .ok_or_else(|| BackendError::Json(String::from("tensor offset is missing")))?,
                "offset",
            )?;
            let length = json_u64(
                fields
                    .get("length")
                    .ok_or_else(|| BackendError::Json(String::from("tensor length is missing")))?,
                "length",
            )?;
            let shape = json_u64_array(
                fields
                    .get("shape")
                    .ok_or_else(|| BackendError::Json(String::from("tensor shape is missing")))?,
                "shape",
            )?;
            let encoding_name = fields
                .get("encoding")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| BackendError::Json(String::from("tensor encoding is missing")))?;
            let group = match fields.get("group") {
                Some(JsonValue::Number(text)) => Some(
                    text.parse::<usize>()
                        .map_err(|_| BackendError::Json(String::from("invalid group")))?,
                ),
                Some(JsonValue::Null) | None => None,
                _ => return Err(BackendError::Json(String::from("invalid group"))),
            };
            QuantEncoding::from_manifest(encoding_name, group)
                .map_err(|error| BackendError::Json(error.to_string()))?;
            for byte in encoding_name.bytes() {
                hash_byte(byte);
            }
            hash_byte(u8::from(group.is_some()));
            if let Some(group) = group {
                hash_byte(group as u8);
            }
            let row_stride = usize::try_from(json_u64(
                fields
                    .get("row_stride")
                    .ok_or_else(|| BackendError::Json(String::from("row_stride is missing")))?,
                "row_stride",
            )?)
            .map_err(|_| BackendError::Json(String::from("row_stride is too large")))?;
            map.insert(
                name,
                ConvertedTensor {
                    file,
                    offset,
                    length,
                    shape,
                    encoding_name: String::from(encoding_name),
                    group,
                    row_stride,
                },
            );
        }
        let root =
            fs::canonicalize(directory).map_err(|error| BackendError::Io(error.to_string()))?;
        for tensor in map.values() {
            if files.contains_key(&tensor.file) {
                continue;
            }
            let path = directory.join(&tensor.file);
            let canonical =
                fs::canonicalize(&path).map_err(|error| BackendError::Io(error.to_string()))?;
            if !canonical.starts_with(&root) {
                return Err(BackendError::Json(format!(
                    "tensor file {} escapes the model directory",
                    tensor.file
                )));
            }
            let pre_metadata =
                fs::metadata(&canonical).map_err(|error| BackendError::Io(error.to_string()))?;
            if !pre_metadata.is_file() {
                return Err(BackendError::Json(format!(
                    "tensor file {} is not a regular file",
                    tensor.file
                )));
            }
            let file =
                File::open(&canonical).map_err(|error| BackendError::Io(error.to_string()))?;
            let post_metadata = file
                .metadata()
                .map_err(|error| BackendError::Io(error.to_string()))?;
            if !post_metadata.is_file() {
                return Err(BackendError::Json(format!(
                    "tensor file {} is not a regular file",
                    tensor.file
                )));
            }
            files.insert(String::from(tensor.file.as_str()), file);
        }
        Ok(Self {
            tensors: map,
            files,
            tag,
        })
    }
}

impl TensorReader for ConvertedReader {
    fn artifact_tag(&self) -> u64 {
        self.tag
    }

    fn read_tensor(&mut self, name: &str) -> Result<Vec<f32>, ModelError> {
        let tensor = self.tensors.get(name).ok_or(ModelError::MissingTensor)?;
        if tensor.shape.is_empty() {
            return Err(ModelError::InvalidTensor);
        }
        let shape = Shape::new(&tensor.shape).map_err(|_| ModelError::InvalidTensor)?;
        let layout = row_layout(&shape).map_err(|_| ModelError::InvalidTensor)?;
        let columns = layout.columns();
        let rows = layout.rows();
        let encoding = QuantEncoding::from_manifest(&tensor.encoding_name, tensor.group)
            .map_err(|_| ModelError::InvalidTensor)?;
        let row_bytes = encoding
            .row_bytes(columns)
            .map_err(|_| ModelError::InvalidTensor)?;
        if row_bytes != tensor.row_stride {
            return Err(ModelError::InvalidTensor);
        }
        let expected = row_bytes
            .checked_mul(rows)
            .ok_or(ModelError::InvalidTensor)?;
        if expected as u64 != tensor.length {
            return Err(ModelError::InvalidTensor);
        }
        let total_values = rows.checked_mul(columns).ok_or(ModelError::InvalidTensor)?;
        let file = self
            .files
            .get_mut(&tensor.file)
            .ok_or(ModelError::InvalidTensor)?;
        file.seek(SeekFrom::Start(tensor.offset))
            .map_err(|_| ModelError::InvalidTensor)?;
        let mut bytes = vec![0_u8; expected];
        file.read_exact(&mut bytes)
            .map_err(|_| ModelError::InvalidTensor)?;
        let mut values = vec![0.0_f32; total_values];
        for row in 0..rows {
            let input = &bytes[row * row_bytes..(row + 1) * row_bytes];
            let output = &mut values[row * columns..(row + 1) * columns];
            let row_encoding = QuantEncoding::from_manifest(&tensor.encoding_name, tensor.group)
                .map_err(|_| ModelError::InvalidTensor)?;
            unpack_row(input, columns, row_encoding, output)
                .map_err(|_| ModelError::InvalidTensor)?;
        }
        if !values.iter().all(|value| value.is_finite()) {
            return Err(ModelError::NonFinite);
        }
        Ok(values)
    }
}

fn converted_config(directory: &Path) -> Result<Qwen4Config, BackendError> {
    let root = fs::canonicalize(directory).map_err(|error| BackendError::Io(error.to_string()))?;
    parse_config(directory, &root).map_err(BackendError::Import)
}

pub(crate) fn host_hardware() -> Result<&'static Hardware, BackendError> {
    static HARDWARE: OnceLock<Result<Hardware, String>> = OnceLock::new();
    let cached = HARDWARE.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            crate::hardware::discover().map_err(|error| error.to_string())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(String::from("Metal device is unavailable on this host"))
        }
    });
    match cached {
        Ok(hardware) => Ok(hardware),
        Err(detail) => Err(BackendError::Budget(String::from(detail.as_str()))),
    }
}

fn element_count(shape: &[u64]) -> Result<u64, BackendError> {
    if shape.is_empty() {
        return Err(BackendError::Model(ModelError::InvalidTensor));
    }
    let mut count = 1_u64;
    for dimension in shape {
        count = count
            .checked_mul(*dimension)
            .ok_or(BackendError::Model(ModelError::InvalidInput))?;
    }
    Ok(count)
}

fn multiply_size(value: usize, factor: usize) -> Result<u64, BackendError> {
    let value = u64::try_from(value).map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
    let factor =
        u64::try_from(factor).map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
    value
        .checked_mul(factor)
        .ok_or(BackendError::Model(ModelError::InvalidInput))
}

fn add_size(target: &mut u64, value: u64) -> Result<(), BackendError> {
    *target = target
        .checked_add(value)
        .ok_or(BackendError::Model(ModelError::InvalidInput))?;
    Ok(())
}

fn estimate_requirements(
    config: &Qwen4Config,
    context: usize,
    weight_bytes: u64,
    largest_tensor: u64,
) -> Result<Requirements, BackendError> {
    let hidden = usize::try_from(config.hidden_size())
        .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
    let hc_count = usize::try_from(config.hc_count())
        .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
    let hc_hidden = hidden
        .checked_mul(hc_count)
        .ok_or(BackendError::Model(ModelError::InvalidInput))?;
    let mut active_state = 0_u64;
    let mut scratch = 0_u64;
    add_size(&mut active_state, multiply_size(hc_hidden, 4)?)?;
    let chunk_values = 128_usize
        .checked_mul(hc_hidden)
        .ok_or(BackendError::Model(ModelError::InvalidInput))?;
    add_size(&mut scratch, multiply_size(chunk_values, 16)?)?;
    let ple_indices = config.ple_layer_indices();
    for (layer_index, layer_type) in config.layer_types().iter().enumerate() {
        if ple_indices.contains(&(layer_index as u16)) {
            let kernel = usize::try_from(config.ple_conv_kernel_size())
                .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
            let ngram = usize::try_from(config.ngram_size())
                .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
            let rows = (kernel - 1)
                .checked_mul(ngram)
                .ok_or(BackendError::Model(ModelError::InvalidInput))?;
            let buffer = rows
                .checked_mul(hc_hidden)
                .ok_or(BackendError::Model(ModelError::InvalidInput))?;
            add_size(&mut active_state, multiply_size(buffer, 4)?)?;
        }
        match layer_type {
            breeze_models::qwen4::config::LayerType::LinearAttention => {
                let key_heads = usize::try_from(config.linear_num_key_heads())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let key_head_dim = usize::try_from(config.linear_key_head_dim())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let value_heads = usize::try_from(config.linear_num_value_heads())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let value_head_dim = usize::try_from(config.linear_value_head_dim())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let conv_kernel = usize::try_from(config.linear_conv_kernel_dim())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let key_dim = key_heads
                    .checked_mul(key_head_dim)
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let value_dim = value_heads
                    .checked_mul(value_head_dim)
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let conv_dim = key_dim
                    .checked_mul(2)
                    .and_then(|value| value.checked_add(value_dim))
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let recurrent = value_heads
                    .checked_mul(key_head_dim)
                    .and_then(|value| value.checked_mul(value_head_dim))
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let conv_state = (conv_kernel - 1)
                    .checked_mul(conv_dim)
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let state_values = recurrent
                    .checked_add(conv_state)
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                add_size(&mut active_state, multiply_size(state_values, 4)?)?;
            }
            breeze_models::qwen4::config::LayerType::IndexedAttention => {
                let kv_heads = usize::try_from(config.num_key_value_heads())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let head_dim = usize::try_from(config.head_dim())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let ratio = usize::try_from(config.indexer_compress_ratio())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let indexer_dim = usize::try_from(config.indexer_head_dim())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let heads = usize::try_from(config.num_attention_heads())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let budget = usize::try_from(config.indexer_budget())
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let kv = context
                    .checked_mul(kv_heads)
                    .and_then(|value| value.checked_mul(head_dim))
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let compressed = (context / ratio)
                    .checked_mul(indexer_dim)
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let tail = ratio
                    .checked_mul(indexer_dim)
                    .and_then(|value| value.checked_mul(4))
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let groups = context / ratio;
                let queue_entry = 4_usize
                    .checked_add(core::mem::size_of::<(f32, usize)>())
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let queue = groups
                    .checked_mul(queue_entry)
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let selected = context.min(
                    budget
                        .checked_add(ratio.saturating_sub(1))
                        .ok_or(BackendError::Model(ModelError::InvalidInput))?,
                );
                let trace = heads
                    .checked_mul(selected)
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                let kv_bytes = multiply_size(kv, 4)?;
                let compressed_bytes = multiply_size(compressed, 2)?;
                let tail_bytes = u64::try_from(tail)
                    .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
                let queue_bytes = multiply_size(queue, 1)?;
                let trace_bytes = multiply_size(trace, 4)?;
                let total = kv_bytes
                    .checked_add(compressed_bytes)
                    .and_then(|value| value.checked_add(tail_bytes))
                    .and_then(|value| value.checked_add(queue_bytes))
                    .and_then(|value| value.checked_add(trace_bytes))
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                add_size(&mut active_state, total)?;
            }
        }
    }
    let vocab = usize::try_from(config.vocab_size())
        .map_err(|_| BackendError::Model(ModelError::InvalidInput))?;
    let host = multiply_size(vocab, 4)?
        .checked_add(multiply_size(hc_hidden, 4)?)
        .ok_or(BackendError::Model(ModelError::InvalidInput))?;
    let mut requirements = Requirements::new();
    requirements.weight_windows = Bytes::new(weight_bytes);
    requirements.active_state = Bytes::new(active_state);
    requirements.scratch_arena = Bytes::new(scratch);
    requirements.host_buffers = Bytes::new(host);
    requirements.largest_buffer = Bytes::new(largest_tensor);
    requirements.largest_binding = Bytes::new(largest_tensor);
    Ok(requirements)
}

fn admit_plan(
    config: &Qwen4Config,
    context: usize,
    weight_bytes: u64,
    largest_tensor: u64,
    hardware: &Hardware,
    budget: &Options,
) -> Result<MemoryPlan, BackendError> {
    let requirements = estimate_requirements(config, context, weight_bytes, largest_tensor)?;
    plan(hardware, &requirements, budget).map_err(|error| BackendError::Budget(error.to_string()))
}

/// Load using the host hardware inventory and default budget options.
pub fn load_source(
    directory: &Path,
    context: usize,
    allow_lossy: bool,
) -> Result<LoadedModel, BackendError> {
    load_source_with_budget(directory, context, allow_lossy, &Options::default())
}

/// Load using explicit budget admission options and the host hardware inventory.
pub fn load_source_with_budget(
    directory: &Path,
    context: usize,
    allow_lossy: bool,
    budget: &Options,
) -> Result<LoadedModel, BackendError> {
    let hardware = host_hardware()?;
    load_source_impl(directory, context, allow_lossy, hardware, budget, true)
}

/// Load with explicit host hardware and budget options for tests/embedders.
pub fn load_source_with_hardware(
    directory: &Path,
    context: usize,
    allow_lossy: bool,
    hardware: &Hardware,
    budget: &Options,
) -> Result<LoadedModel, BackendError> {
    load_source_impl(directory, context, allow_lossy, hardware, budget, false)
}

fn load_source_impl(
    directory: &Path,
    context: usize,
    allow_lossy: bool,
    hardware: &Hardware,
    budget: &Options,
    require_device: bool,
) -> Result<LoadedModel, BackendError> {
    let adapter = if require_device {
        DeviceAdapter::open()?
    } else {
        DeviceAdapter::offline()
    };
    if directory.join("breeze.json").exists() {
        validate_converted(directory).map_err(|error| BackendError::Convert(error.to_string()))?;
        let text = read_contained_text(directory, "breeze.json", 16 * 1024 * 1024)?;
        let value =
            JsonValue::parse(&text).map_err(|error| BackendError::Json(error.to_string()))?;
        let root = value
            .as_object()
            .ok_or_else(|| BackendError::Json(String::from("manifest is not an object")))?;
        let recipe = root.get("recipe").and_then(JsonValue::as_str).unwrap_or("");
        let lossy_flag = root
            .get("lossy")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let lossy = lossy_flag || recipe != "source";
        if lossy && !allow_lossy {
            return Err(BackendError::LossyRequiresOptIn);
        }
        let config = converted_config(directory)?;
        let options = parse_model_options(directory, context)?;
        let mut weight_bytes = 0_u64;
        let mut largest_tensor = 0_u64;
        if let Some(tensors) = root.get("tensors").and_then(JsonValue::as_array) {
            for tensor in tensors {
                let fields = tensor
                    .as_object()
                    .ok_or_else(|| BackendError::Json(String::from("tensor is not an object")))?;
                let shape = json_u64_array(
                    fields.get("shape").ok_or_else(|| {
                        BackendError::Json(String::from("tensor shape is missing"))
                    })?,
                    "shape",
                )?;
                let count = element_count(&shape)?;
                let length = count
                    .checked_mul(4)
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                weight_bytes = weight_bytes
                    .checked_add(length)
                    .ok_or(BackendError::Model(ModelError::InvalidInput))?;
                largest_tensor = largest_tensor.max(length);
            }
        }
        let plan = admit_plan(
            &config,
            context,
            weight_bytes,
            largest_tensor,
            hardware,
            budget,
        )?;
        let mut reader = ConvertedReader::from_manifest(directory, &value)?;
        let model = load_qwen4_with_reader_plan(&config, &options, &mut reader, plan)?;
        return Ok(LoadedModel { model, adapter });
    }
    let index = inspect(directory)?;
    let options = parse_model_options(directory, context)?;
    let mut weight_bytes = 0_u64;
    let mut largest_tensor = 0_u64;
    for tensor in index.tensors() {
        let count = tensor
            .shape()
            .num_elements()
            .map_err(|_| BackendError::Model(ModelError::InvalidTensor))?;
        let length = count
            .checked_mul(4)
            .ok_or(BackendError::Model(ModelError::InvalidInput))?;
        weight_bytes = weight_bytes
            .checked_add(length)
            .ok_or(BackendError::Model(ModelError::InvalidInput))?;
        largest_tensor = largest_tensor.max(length);
    }
    let plan = admit_plan(
        index.config(),
        context,
        weight_bytes,
        largest_tensor,
        hardware,
        budget,
    )?;
    let root = fs::canonicalize(directory).map_err(|error| BackendError::Io(error.to_string()))?;
    let mut shards = Vec::with_capacity(index.shards().len());
    for shard in index.shards() {
        let canonical = fs::canonicalize(directory.join(shard.name()))
            .map_err(|error| BackendError::Io(error.to_string()))?;
        if !canonical.starts_with(&root) {
            return Err(BackendError::Json(format!(
                "shard {} escapes the model directory",
                shard.name()
            )));
        }
        shards.push(Shard::open(&canonical).map_err(|error| BackendError::Io(error.to_string()))?);
    }
    let mut source = ShardWeightSource { shards };
    let mut architecture = Qwen4Architecture::new(options);
    let model = architecture.load(index, plan, &mut source)?;
    Ok(LoadedModel { model, adapter })
}
