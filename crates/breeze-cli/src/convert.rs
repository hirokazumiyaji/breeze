//! Host-side Qwen4 artifact conversion and validation.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process;

use breeze_core::quant::{Encoding as QuantEncoding, QuantError, pack_row, unpack_row};
use breeze_core::tensor::{ByteRange, Encoding as SourceEncoding, Shape, TensorError};
use breeze_models::qwen4::convert::{
    ARTIFACT_VERSION, MODEL_REVISION, Recipe, RowLayout, TENSOR_ALIGNMENT, output_file, row_layout,
};
use breeze_models::qwen4::weights::expected_tensors;

use crate::json::{JsonError, JsonValue};
use crate::shards::{ImportError, Shard, inspect, parse_config};

const CONFIG_FILE: &str = "config.json";
const INDEX_FILE: &str = "model.safetensors.index.json";
const MANIFEST_FILE: &str = "breeze.json";
const WEIGHTS_FILE: &str = "weights-0.bin";
const PLE_FILE: &str = "ple-0.bin";
const TOKENIZER_ASSETS: [&str; 4] = [
    "tiktoken.model",
    "tokenizer_config.json",
    "generation_config.json",
    "encoding_qwen4.py",
];
const COPY_BUFFER: usize = 64 * 1024;
const TILE_BYTES: usize = 1024 * 1024;
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;

/// Conversion and artifact validation failures.
#[derive(Debug, PartialEq, Eq)]
pub enum ConvertError {
    Import(ImportError),
    Quant(QuantError),
    Io(String),
    Json(String),
    Tensor(TensorError),
    ExistingDestination,
    InvalidDestination,
    MissingTokenizerAsset(String),
    InvalidLayout,
    InvalidManifest(String),
    Path(String),
}

impl fmt::Display for ConvertError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Import(error) => write!(formatter, "source import failed: {error}"),
            Self::Quant(error) => write!(formatter, "quantization failed: {error}"),
            Self::Io(error) => write!(formatter, "I/O failed: {error}"),
            Self::Json(error) => write!(formatter, "JSON failed: {error}"),
            Self::Tensor(error) => write!(formatter, "tensor failed: {error}"),
            Self::ExistingDestination => formatter.write_str("destination already exists"),
            Self::InvalidDestination => {
                formatter.write_str("destination must name a new sibling path")
            }
            Self::MissingTokenizerAsset(name) => {
                write!(formatter, "missing tokenizer asset: {name}")
            }
            Self::InvalidLayout => formatter.write_str("tensor row layout is invalid"),
            Self::InvalidManifest(detail) => {
                write!(formatter, "invalid artifact manifest: {detail}")
            }
            Self::Path(detail) => write!(formatter, "invalid path: {detail}"),
        }
    }
}

impl std::error::Error for ConvertError {}

impl From<ImportError> for ConvertError {
    fn from(error: ImportError) -> Self {
        Self::Import(error)
    }
}

impl From<QuantError> for ConvertError {
    fn from(error: QuantError) -> Self {
        Self::Quant(error)
    }
}

impl From<TensorError> for ConvertError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<std::io::Error> for ConvertError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

impl From<JsonError> for ConvertError {
    fn from(error: JsonError) -> Self {
        Self::Json(error.to_string())
    }
}

pub(crate) struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub(crate) fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buffer: [0_u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buffer_len > 0 {
            let needed = 64 - self.buffer_len;
            let take = if data.len() < needed {
                data.len()
            } else {
                needed
            };
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                compress(&mut self.state, &block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let (block, rest) = data.split_at(64);
            let mut array = [0_u8; 64];
            array.copy_from_slice(block);
            compress(&mut self.state, &array);
            data = rest;
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    pub(crate) fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0]);
        }
        let length_bytes = bit_len.to_be_bytes();
        self.buffer[self.buffer_len..64].copy_from_slice(&length_bytes);
        let block = self.buffer;
        compress(&mut self.state, &block);
        let mut output = [0_u8; 32];
        for (index, word) in self.state.iter().enumerate() {
            output[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        output
    }
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn compress(state: &mut [u32; 8], chunk: &[u8; 64]) {
    let mut words = [0_u32; 64];
    for (index, word) in words.iter_mut().take(16).enumerate() {
        let start = index * 4;
        *word = u32::from_be_bytes([
            chunk[start],
            chunk[start + 1],
            chunk[start + 2],
            chunk[start + 3],
        ]);
    }
    for index in 16..64 {
        let s0 = words[index - 15].rotate_right(7)
            ^ words[index - 15].rotate_right(18)
            ^ (words[index - 15] >> 3);
        let s1 = words[index - 2].rotate_right(17)
            ^ words[index - 2].rotate_right(19)
            ^ (words[index - 2] >> 10);
        words[index] = words[index - 16]
            .wrapping_add(s0)
            .wrapping_add(words[index - 7])
            .wrapping_add(s1);
    }
    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];
    for index in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[index])
            .wrapping_add(words[index]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

pub(crate) fn hex(bytes: &[u8; 32]) -> String {
    let mut output = String::with_capacity(64);
    for byte in bytes {
        write!(&mut output, "{byte:02x}").expect("hex formatting");
    }
    output
}

fn hash_file(path: &Path) -> Result<[u8; 32], ConvertError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; COPY_BUFFER];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher.finalize())
}

fn copy_file_hashed(source: &Path, destination: &Path) -> Result<[u8; 32], ConvertError> {
    let mut input = File::open(source)?;
    let mut output = File::create(destination)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; COPY_BUFFER];
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        output.write_all(&buffer[..read])?;
    }
    output.sync_all()?;
    Ok(hasher.finalize())
}

struct StagingDir {
    path: PathBuf,
    committed: bool,
}

impl StagingDir {
    fn create(parent: &Path) -> Result<Self, ConvertError> {
        for attempt in 0..128_u32 {
            let name = format!(".breeze-staging-{}-{attempt}", process::id());
            let path = parent.join(name);
            match fs::create_dir(&path) {
                Ok(()) => {
                    return Ok(Self {
                        path,
                        committed: false,
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    continue;
                }
                Err(error) => return Err(ConvertError::Io(error.to_string())),
            }
        }
        Err(ConvertError::Io(String::from(
            "could not allocate a staging directory",
        )))
    }

    fn commit(mut self, destination: &Path) -> Result<(), ConvertError> {
        fs::rename(&self.path, destination)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

struct OutputWriter {
    file: File,
    hasher: Sha256,
    offset: u64,
}

impl OutputWriter {
    fn create(path: &Path) -> Result<Self, ConvertError> {
        Ok(Self {
            file: File::create(path)?,
            hasher: Sha256::new(),
            offset: 0,
        })
    }

    fn pad_to_alignment(&mut self, alignment: u64) -> Result<(), ConvertError> {
        let remainder = self.offset % alignment;
        if remainder == 0 {
            return Ok(());
        }
        let padding = alignment - remainder;
        let zeros = [0_u8; 256];
        let mut remaining = padding;
        while remaining > 0 {
            let count = if remaining > 256 { 256 } else { remaining };
            self.write_all(&zeros[..count as usize])?;
            remaining -= count;
        }
        Ok(())
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<(), ConvertError> {
        self.file.write_all(bytes)?;
        self.hasher.update(bytes);
        self.offset = self
            .offset
            .checked_add(bytes.len() as u64)
            .ok_or(ConvertError::InvalidLayout)?;
        Ok(())
    }

    fn sync_and_hash(self) -> Result<[u8; 32], ConvertError> {
        self.file.sync_all()?;
        let hash = self.hasher.finalize();
        self.file
            .set_permissions(fs::Permissions::from_mode(0o444))?;
        Ok(hash)
    }
}

fn push_json_string(output: &mut String, text: &str) {
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            value if (value as u32) < 0x20 => {
                write!(output, "\\u{:04x}", value as u32).expect("string formatting");
            }
            value => output.push(value),
        }
    }
    output.push('"');
}

fn write_shape(output: &mut String, dims: &[u64]) {
    output.push('[');
    for (index, dimension) in dims.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        write!(output, "{dimension}").expect("shape formatting");
    }
    output.push(']');
}

struct DescriptorInput<'a> {
    offset: u64,
    length: u64,
    shape: &'a Shape,
    encoding: &'a QuantEncoding,
    row_stride: u64,
}

fn write_descriptor(output: &mut String, name: &str, file: &str, input: &DescriptorInput<'_>) {
    output.push_str("{\"name\":");
    push_json_string(output, name);
    output.push_str(",\"file\":");
    push_json_string(output, file);
    write!(
        output,
        ",\"offset\":{},\"length\":{},\"shape\":",
        input.offset, input.length
    )
    .expect("descriptor formatting");
    write_shape(output, input.shape.dims());
    output.push_str(",\"encoding\":");
    push_json_string(output, input.encoding.name());
    if let Some(group) = input.encoding.group() {
        write!(output, ",\"group\":{group}").expect("descriptor formatting");
    }
    write!(output, ",\"row_stride\":{}}}", input.row_stride).expect("descriptor formatting");
}

fn source_quant_encoding(source: &SourceEncoding) -> Result<QuantEncoding, ConvertError> {
    match source {
        SourceEncoding::Bf16 => Ok(QuantEncoding::Bf16),
        SourceEncoding::I64 => Ok(QuantEncoding::I64),
    }
}

fn read_tensor_rows(
    shards: &[Shard],
    tensor: &breeze_models::qwen4::weights::ValidatedTensor,
    writer: &mut OutputWriter,
    target_encoding: &QuantEncoding,
    layout: &RowLayout,
    raw_copy: bool,
) -> Result<(), ConvertError> {
    let columns = layout.columns();
    let rows = layout.rows();
    let source_encoding = source_quant_encoding(tensor.encoding())?;
    let source_row_bytes = source_encoding.row_bytes(columns)?;
    let target_row_bytes = target_encoding.row_bytes(columns)?;
    let row_width = source_row_bytes.max(target_row_bytes).max(1);
    let rows_per_tile = (TILE_BYTES / row_width).max(1).min(rows);
    let mut source_tile = vec![0_u8; rows_per_tile * source_row_bytes];
    let mut target_tile = if raw_copy {
        Vec::new()
    } else {
        vec![0_u8; rows_per_tile * target_row_bytes]
    };
    let mut values = vec![0.0_f32; columns];
    let mut written_rows = 0_usize;
    for slice in tensor.slices() {
        let shard = &shards[slice.shard_index() as usize];
        let slice_layout = row_layout(slice.shape())?;
        if slice_layout.columns() != columns {
            return Err(ConvertError::InvalidLayout);
        }
        let slice_bytes = slice_layout
            .rows()
            .checked_mul(source_row_bytes)
            .ok_or(ConvertError::InvalidLayout)?;
        if u64::try_from(slice_bytes).map_err(|_| ConvertError::InvalidLayout)?
            != slice.range().len()
        {
            return Err(ConvertError::InvalidLayout);
        }
        let slice_rows = slice_layout.rows();
        let mut tile_start = 0_usize;
        while tile_start < slice_rows {
            let tile_rows = (slice_rows - tile_start).min(rows_per_tile);
            let source_bytes = tile_rows
                .checked_mul(source_row_bytes)
                .ok_or(ConvertError::InvalidLayout)?;
            let row_offset = tile_start
                .checked_mul(source_row_bytes)
                .ok_or(ConvertError::InvalidLayout)?;
            let absolute_offset = slice
                .range()
                .offset()
                .checked_add(row_offset as u64)
                .ok_or(ConvertError::InvalidLayout)?;
            let range = ByteRange::new(absolute_offset, source_bytes as u64)?;
            shard.read_into(range, &mut source_tile[..source_bytes])?;
            if raw_copy {
                if matches!(tensor.encoding(), SourceEncoding::Bf16) {
                    for row in 0..tile_rows {
                        let start = row * source_row_bytes;
                        unpack_row(
                            &source_tile[start..start + source_row_bytes],
                            columns,
                            QuantEncoding::Bf16,
                            &mut values,
                        )?;
                    }
                }
                writer.write_all(&source_tile[..source_bytes])?;
            } else {
                if !matches!(tensor.encoding(), SourceEncoding::Bf16) {
                    return Err(ConvertError::InvalidLayout);
                }
                for row in 0..tile_rows {
                    let source_start = row * source_row_bytes;
                    unpack_row(
                        &source_tile[source_start..source_start + source_row_bytes],
                        columns,
                        QuantEncoding::Bf16,
                        &mut values,
                    )?;
                    let target_start = row * target_row_bytes;
                    let row_encoding = match target_encoding {
                        QuantEncoding::Affine { bits, group } => QuantEncoding::Affine {
                            bits: *bits,
                            group: *group,
                        },
                        _ => return Err(ConvertError::InvalidLayout),
                    };
                    pack_row(
                        &values,
                        row_encoding,
                        &mut target_tile[target_start..target_start + target_row_bytes],
                    )?;
                }
                writer.write_all(&target_tile[..tile_rows * target_row_bytes])?;
            }
            written_rows += tile_rows;
            tile_start += tile_rows;
        }
    }
    if written_rows != rows {
        return Err(ConvertError::InvalidLayout);
    }
    Ok(())
}

/// Convert a validated local Qwen4 model directory into a new artifact
/// directory. The destination must not exist and is published atomically from
/// a sibling staging directory.
pub fn convert(source: &Path, destination: &Path, recipe: Recipe) -> Result<(), ConvertError> {
    if fs::symlink_metadata(destination).is_ok() {
        return Err(ConvertError::ExistingDestination);
    }
    if destination.file_name().is_none() {
        return Err(ConvertError::InvalidDestination);
    }
    let parent = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !parent.is_dir() {
        return Err(ConvertError::InvalidDestination);
    }
    let index = inspect(source)?;
    let source_root = fs::canonicalize(source)
        .map_err(|error| ConvertError::Path(format!("cannot resolve source directory: {error}")))?;
    for shard in index.shards() {
        if !is_safe_shard_path(shard.name()) {
            return Err(ConvertError::Path(format!(
                "source shard path is not a safe safetensors path: {}",
                shard.name()
            )));
        }
    }
    let destination_name = destination
        .file_name()
        .ok_or(ConvertError::InvalidDestination)?;
    let canonical_parent =
        fs::canonicalize(parent).map_err(|_| ConvertError::InvalidDestination)?;
    if !canonical_parent.is_dir() || canonical_parent.starts_with(&source_root) {
        return Err(ConvertError::InvalidDestination);
    }
    let target = canonical_parent.join(destination_name);
    if fs::symlink_metadata(&target).is_ok() {
        return Err(ConvertError::ExistingDestination);
    }
    let staging = StagingDir::create(&canonical_parent)?;

    let config_path = contained_file(&source_root, &source.join(CONFIG_FILE), "source config")?;
    let config_hash = copy_file_hashed(&config_path, &staging.path.join(CONFIG_FILE))?;
    let mut tokenizer_assets = BTreeMap::new();
    let mut tokenizer_digest = None;
    for asset in TOKENIZER_ASSETS {
        let asset_source = source.join(asset);
        if !asset_source.is_file() {
            return Err(ConvertError::MissingTokenizerAsset(String::from(asset)));
        }
        let asset_path = contained_file(&source_root, &asset_source, "tokenizer asset")?;
        let hash = copy_file_hashed(&asset_path, &staging.path.join(asset))?;
        let hex_hash = hex(&hash);
        if asset == "tiktoken.model" {
            tokenizer_digest = Some(String::from(hex_hash.as_str()));
        }
        tokenizer_assets.insert(String::from(asset), hex_hash);
    }
    let tokenizer_digest = tokenizer_digest
        .ok_or_else(|| ConvertError::MissingTokenizerAsset(String::from("tiktoken.model")))?;

    let mut source_files: BTreeMap<String, String> = BTreeMap::new();
    source_files.insert(String::from(CONFIG_FILE), hex(&config_hash));
    let index_path = contained_file(&source_root, &source.join(INDEX_FILE), "source index")?;
    source_files.insert(String::from(INDEX_FILE), hex(&hash_file(&index_path)?));
    let mut source_shards = Vec::with_capacity(index.shards().len());
    for shard in index.shards() {
        let shard_path = contained_file(&source_root, &source.join(shard.name()), "source shard")?;
        source_files.insert(String::from(shard.name()), hex(&hash_file(&shard_path)?));
        source_shards.push(Shard::open(&shard_path)?);
    }
    for (name, hash) in &tokenizer_assets {
        source_files.insert(String::from(name.as_str()), String::from(hash.as_str()));
    }

    let mut weights_writer = OutputWriter::create(&staging.path.join(WEIGHTS_FILE))?;
    let mut ple_writer = OutputWriter::create(&staging.path.join(PLE_FILE))?;
    let mut tensors_json = String::new();
    let mut tensor_count = 0_usize;
    let mut target_index = 0_usize;
    let mut metadata_index = 0_usize;
    loop {
        let next_target = index.tensors().get(target_index);
        let next_metadata = index.metadata().get(metadata_index);
        let (tensor, advance_target) = match (next_target, next_metadata) {
            (Some(target), Some(metadata)) => {
                if target.logical_name() < metadata.logical_name() {
                    (Some(target), true)
                } else {
                    (Some(metadata), false)
                }
            }
            (Some(target), None) => (Some(target), true),
            (None, Some(metadata)) => (Some(metadata), false),
            (None, None) => (None, false),
        };
        let Some(tensor) = tensor else {
            break;
        };
        if advance_target {
            target_index += 1;
        } else {
            metadata_index += 1;
        }
        let file = output_file(tensor.role());
        let target_encoding = recipe.encoding_for(tensor.role(), tensor.encoding())?;
        let source_encoding = source_quant_encoding(tensor.encoding())?;
        let layout = row_layout(tensor.shape())?;
        let columns = layout.columns();
        let rows = layout.rows();
        let source_row_bytes = source_encoding.row_bytes(columns)?;
        let target_row_bytes = target_encoding.row_bytes(columns)?;
        let raw_copy = matches!(
            (&source_encoding, &target_encoding),
            (QuantEncoding::Bf16, QuantEncoding::Bf16) | (QuantEncoding::I64, QuantEncoding::I64)
        );
        if raw_copy && source_row_bytes != target_row_bytes {
            return Err(ConvertError::InvalidLayout);
        }
        let length = rows
            .checked_mul(target_row_bytes)
            .ok_or(ConvertError::InvalidLayout)?;
        let length_u64 = u64::try_from(length).map_err(|_| ConvertError::InvalidLayout)?;
        let row_stride =
            u64::try_from(target_row_bytes).map_err(|_| ConvertError::InvalidLayout)?;
        let writer = if file == PLE_FILE {
            &mut ple_writer
        } else {
            &mut weights_writer
        };
        writer.pad_to_alignment(TENSOR_ALIGNMENT)?;
        let offset = writer.offset;
        read_tensor_rows(
            &source_shards,
            tensor,
            writer,
            &target_encoding,
            &layout,
            raw_copy,
        )?;
        if writer.offset != offset + length_u64 {
            return Err(ConvertError::InvalidLayout);
        }
        if tensor_count > 0 {
            tensors_json.push(',');
        }
        write_descriptor(
            &mut tensors_json,
            tensor.logical_name(),
            file,
            &DescriptorInput {
                offset,
                length: length_u64,
                shape: tensor.shape(),
                encoding: &target_encoding,
                row_stride,
            },
        );
        tensor_count += 1;
    }
    let weights_hash = weights_writer.sync_and_hash()?;
    let ple_hash = ple_writer.sync_and_hash()?;

    let mut manifest = String::new();
    manifest.push_str("{\"format\":\"breeze-artifact\",\"version\":");
    write!(&mut manifest, "{ARTIFACT_VERSION}").expect("manifest formatting");
    manifest.push_str(",\"revision\":");
    push_json_string(&mut manifest, MODEL_REVISION);
    manifest.push_str(",\"tokenizer_digest\":");
    push_json_string(&mut manifest, &tokenizer_digest);
    manifest.push_str(",\"recipe\":");
    push_json_string(&mut manifest, recipe.name());
    manifest.push_str(",\"lossy\":");
    manifest.push_str(if recipe.is_lossy() { "true" } else { "false" });
    manifest.push_str(",\"byte_order\":\"little\",\"alignment\":");
    write!(&mut manifest, "{TENSOR_ALIGNMENT}").expect("manifest formatting");
    manifest.push_str(",\"source\":{\"config\":{\"name\":");
    push_json_string(&mut manifest, CONFIG_FILE);
    manifest.push_str(",\"sha256\":");
    push_json_string(&mut manifest, &hex(&config_hash));
    manifest.push_str("},\"tokenizer_assets\":[");
    for (position, (name, hash)) in tokenizer_assets.iter().enumerate() {
        if position > 0 {
            manifest.push(',');
        }
        manifest.push_str("{\"name\":");
        push_json_string(&mut manifest, name);
        manifest.push_str(",\"sha256\":");
        push_json_string(&mut manifest, hash);
        manifest.push('}');
    }
    manifest.push_str("],\"files\":[");
    for (position, (name, hash)) in source_files.iter().enumerate() {
        if position > 0 {
            manifest.push(',');
        }
        manifest.push_str("{\"name\":");
        push_json_string(&mut manifest, name);
        manifest.push_str(",\"sha256\":");
        push_json_string(&mut manifest, hash);
        manifest.push('}');
    }
    manifest.push_str("]},\"outputs\":[{\"name\":");
    push_json_string(&mut manifest, PLE_FILE);
    manifest.push_str(",\"sha256\":");
    push_json_string(&mut manifest, &hex(&ple_hash));
    manifest.push_str("},{\"name\":");
    push_json_string(&mut manifest, WEIGHTS_FILE);
    manifest.push_str(",\"sha256\":");
    push_json_string(&mut manifest, &hex(&weights_hash));
    manifest.push_str("}],\"tensors\":[");
    manifest.push_str(&tensors_json);
    manifest.push_str("]}\n");

    let manifest_path = staging.path.join(MANIFEST_FILE);
    {
        let mut file = File::create(&manifest_path)?;
        file.write_all(manifest.as_bytes())?;
        file.sync_all()?;
    }
    validate_artifact(&staging.path)?;
    let _ = File::open(&staging.path).and_then(|file| file.sync_all());
    staging.commit(&target)?;
    Ok(())
}

fn take_object(
    fields: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<BTreeMap<String, JsonValue>, ConvertError> {
    match fields.remove(key) {
        Some(JsonValue::Object(object)) => Ok(object),
        _ => Err(ConvertError::InvalidManifest(format!(
            "{key} is not an object"
        ))),
    }
}

fn take_array(
    fields: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Vec<JsonValue>, ConvertError> {
    match fields.remove(key) {
        Some(JsonValue::Array(items)) => Ok(items),
        _ => Err(ConvertError::InvalidManifest(format!(
            "{key} is not an array"
        ))),
    }
}

fn take_string(
    fields: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<String, ConvertError> {
    match fields.remove(key) {
        Some(JsonValue::String(text)) => Ok(text),
        _ => Err(ConvertError::InvalidManifest(format!(
            "{key} is not a string"
        ))),
    }
}

fn take_u64(fields: &mut BTreeMap<String, JsonValue>, key: &str) -> Result<u64, ConvertError> {
    match fields.remove(key) {
        Some(value) => value.into_u64().ok_or_else(|| {
            ConvertError::InvalidManifest(format!("{key} is not an unsigned integer"))
        }),
        None => Err(ConvertError::InvalidManifest(format!("missing {key}"))),
    }
}

fn take_bool(fields: &mut BTreeMap<String, JsonValue>, key: &str) -> Result<bool, ConvertError> {
    match fields.remove(key) {
        Some(JsonValue::Bool(value)) => Ok(value),
        _ => Err(ConvertError::InvalidManifest(format!(
            "{key} is not a boolean"
        ))),
    }
}

fn take_u64_array(
    fields: &mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Vec<u64>, ConvertError> {
    let items = take_array(fields, key)?;
    let mut values = Vec::with_capacity(items.len());
    for item in items {
        values.push(item.into_u64().ok_or_else(|| {
            ConvertError::InvalidManifest(format!("{key} contains a non-integer"))
        })?);
    }
    Ok(values)
}

fn safe_file_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains('/') && !name.contains('\\')
}

fn safe_relative_path(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.ends_with('/')
        && !name.contains('\\')
        && name
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}

fn is_safe_shard_path(name: &str) -> bool {
    safe_relative_path(name)
        && Path::new(name)
            .extension()
            .and_then(|extension| extension.to_str())
            == Some("safetensors")
}

fn is_lower_hex64(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn ensure_empty(fields: &BTreeMap<String, JsonValue>, context: &str) -> Result<(), ConvertError> {
    if fields.is_empty() {
        Ok(())
    } else {
        Err(ConvertError::InvalidManifest(format!(
            "{context} has unexpected fields"
        )))
    }
}

fn contained_file(root: &Path, path: &Path, label: &str) -> Result<PathBuf, ConvertError> {
    let canonical = fs::canonicalize(path)
        .map_err(|error| ConvertError::Path(format!("{label} cannot be resolved: {error}")))?;
    if !canonical.starts_with(root) {
        return Err(ConvertError::Path(format!(
            "{label} escapes the root directory"
        )));
    }
    let metadata = fs::metadata(&canonical)
        .map_err(|error| ConvertError::Path(format!("{label} cannot be inspected: {error}")))?;
    if !metadata.is_file() {
        return Err(ConvertError::Path(format!("{label} is not a regular file")));
    }
    Ok(canonical)
}

fn check_overlap(ranges: &mut [(u64, u64)]) -> Result<(), ConvertError> {
    ranges.sort_by_key(|(start, _)| *start);
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(ConvertError::InvalidManifest(String::from(
                "tensor ranges overlap",
            )));
        }
    }
    Ok(())
}

fn verify_asset(
    root: &Path,
    name: &str,
    expected_hash: &str,
    label: &str,
) -> Result<(), ConvertError> {
    if !safe_file_name(name) {
        return Err(ConvertError::InvalidManifest(format!(
            "unsafe {label} file name"
        )));
    }
    if !is_lower_hex64(expected_hash) {
        return Err(ConvertError::InvalidManifest(format!(
            "invalid {label} hash"
        )));
    }
    let canonical = contained_file(root, &root.join(name), label)?;
    let actual = hex(&hash_file(&canonical)?);
    if actual != expected_hash {
        return Err(ConvertError::InvalidManifest(format!(
            "{label} hash mismatch for {name}"
        )));
    }
    Ok(())
}

fn read_manifest(path: &Path) -> Result<String, ConvertError> {
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if metadata.len() > MAX_MANIFEST_BYTES {
        return Err(ConvertError::InvalidManifest(String::from(
            "manifest exceeds the size limit",
        )));
    }
    let mut bytes = Vec::new();
    let mut limited = file.take(MAX_MANIFEST_BYTES.saturating_add(1));
    limited.read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(ConvertError::InvalidManifest(String::from(
            "manifest exceeds the size limit",
        )));
    }
    String::from_utf8(bytes)
        .map_err(|_| ConvertError::InvalidManifest(String::from("manifest is not UTF-8")))
}

/// Reopen and validate an artifact directory, including every tensor range
/// and every affine/BF16 row.
pub fn validate(directory: &Path) -> Result<(), ConvertError> {
    validate_artifact(directory)
}

fn validate_artifact(directory: &Path) -> Result<(), ConvertError> {
    let root_dir = fs::canonicalize(directory).map_err(|error| {
        ConvertError::Path(format!("cannot resolve artifact directory: {error}"))
    })?;
    let manifest_path = contained_file(&root_dir, &directory.join(MANIFEST_FILE), "manifest")?;
    let manifest_text = read_manifest(&manifest_path)?;
    let value = JsonValue::parse(&manifest_text)?;
    let mut root = value
        .into_object()
        .ok_or_else(|| ConvertError::InvalidManifest(String::from("root is not an object")))?;
    let format = take_string(&mut root, "format")?;
    if format != "breeze-artifact" {
        return Err(ConvertError::InvalidManifest(String::from(
            "unknown manifest format",
        )));
    }
    let version = take_u64(&mut root, "version")?;
    if version != u64::from(ARTIFACT_VERSION) {
        return Err(ConvertError::InvalidManifest(String::from(
            "unknown manifest version",
        )));
    }
    let revision = take_string(&mut root, "revision")?;
    if revision != MODEL_REVISION {
        return Err(ConvertError::InvalidManifest(String::from(
            "unknown model revision",
        )));
    }
    let tokenizer_digest = take_string(&mut root, "tokenizer_digest")?;
    if !is_lower_hex64(&tokenizer_digest) {
        return Err(ConvertError::InvalidManifest(String::from(
            "invalid tokenizer digest",
        )));
    }
    let recipe_name = take_string(&mut root, "recipe")?;
    let recipe = Recipe::from_name(&recipe_name)
        .ok_or_else(|| ConvertError::InvalidManifest(String::from("unknown recipe")))?;
    if take_bool(&mut root, "lossy")? != recipe.is_lossy() {
        return Err(ConvertError::InvalidManifest(String::from(
            "lossy flag does not match recipe",
        )));
    }
    if take_string(&mut root, "byte_order")? != "little" {
        return Err(ConvertError::InvalidManifest(String::from(
            "unsupported byte order",
        )));
    }
    if take_u64(&mut root, "alignment")? != TENSOR_ALIGNMENT {
        return Err(ConvertError::InvalidManifest(String::from(
            "unsupported alignment",
        )));
    }
    let mut source = take_object(&mut root, "source")?;
    let mut config = take_object(&mut source, "config")?;
    let config_name = take_string(&mut config, "name")?;
    let config_hash = take_string(&mut config, "sha256")?;
    if config_name != CONFIG_FILE {
        return Err(ConvertError::InvalidManifest(String::from(
            "unexpected config file name",
        )));
    }
    ensure_empty(&config, "source.config")?;
    verify_asset(&root_dir, &config_name, &config_hash, "config")?;
    let assets = take_array(&mut source, "tokenizer_assets")?;
    let mut tokenizer_model_hash = None;
    let mut seen_assets = [false; TOKENIZER_ASSETS.len()];
    let mut expected_source_entries: Vec<(String, String)> = Vec::new();
    expected_source_entries.push((
        String::from(config_name.as_str()),
        String::from(config_hash.as_str()),
    ));
    for asset in assets {
        let mut fields = asset.into_object().ok_or_else(|| {
            ConvertError::InvalidManifest(String::from("tokenizer asset is not an object"))
        })?;
        let name = take_string(&mut fields, "name")?;
        let hash = take_string(&mut fields, "sha256")?;
        ensure_empty(&fields, "tokenizer asset")?;
        let Some(asset_index) = TOKENIZER_ASSETS
            .iter()
            .position(|asset_name| *asset_name == name.as_str())
        else {
            return Err(ConvertError::InvalidManifest(String::from(
                "unexpected tokenizer asset",
            )));
        };
        if seen_assets[asset_index] {
            return Err(ConvertError::InvalidManifest(String::from(
                "duplicate tokenizer asset",
            )));
        }
        seen_assets[asset_index] = true;
        verify_asset(&root_dir, &name, &hash, "tokenizer")?;
        expected_source_entries.push((String::from(name.as_str()), String::from(hash.as_str())));
        if name == "tiktoken.model" {
            tokenizer_model_hash = Some(hash);
        }
    }
    if !seen_assets.iter().all(|seen| *seen) {
        return Err(ConvertError::InvalidManifest(String::from(
            "missing tokenizer asset",
        )));
    }
    match tokenizer_model_hash {
        Some(hash) if hash == tokenizer_digest => {}
        _ => {
            return Err(ConvertError::InvalidManifest(String::from(
                "tokenizer digest does not match tiktoken.model",
            )));
        }
    }
    let parsed_config = parse_config(&root_dir, &root_dir).map_err(ConvertError::Import)?;
    let expectations = expected_tensors(&parsed_config)
        .map_err(|error| ConvertError::InvalidManifest(error.to_string()))?;
    if expectations.is_empty() {
        return Err(ConvertError::InvalidManifest(String::from(
            "model has no expected tensors",
        )));
    }
    let source_files = take_array(&mut source, "files")?;
    let mut previous_source: Option<String> = None;
    let mut source_entries: Vec<(String, String)> = Vec::new();
    let mut shard_entries = 0_usize;
    for entry in source_files {
        let mut fields = entry.into_object().ok_or_else(|| {
            ConvertError::InvalidManifest(String::from("source file entry is not an object"))
        })?;
        let name = take_string(&mut fields, "name")?;
        let hash = take_string(&mut fields, "sha256")?;
        ensure_empty(&fields, "source file entry")?;
        if !safe_relative_path(&name) || !is_lower_hex64(&hash) {
            return Err(ConvertError::InvalidManifest(String::from(
                "invalid source file entry",
            )));
        }
        if let Some(previous) = &previous_source
            && name.as_str() <= previous.as_str()
        {
            return Err(ConvertError::InvalidManifest(String::from(
                "source file entries are not strictly sorted",
            )));
        }
        let fixed =
            name == CONFIG_FILE || name == INDEX_FILE || TOKENIZER_ASSETS.contains(&name.as_str());
        if !fixed {
            if !is_safe_shard_path(&name) {
                return Err(ConvertError::InvalidManifest(String::from(
                    "source files contain an unreviewed entry",
                )));
            }
            shard_entries += 1;
        }
        previous_source = Some(String::from(name.as_str()));
        source_entries.push((name, hash));
    }
    if !source_entries.iter().any(|(name, _)| name == INDEX_FILE) {
        return Err(ConvertError::InvalidManifest(String::from(
            "source files omit the safetensors index",
        )));
    }
    if shard_entries == 0 {
        return Err(ConvertError::InvalidManifest(String::from(
            "source files omit safetensors shards",
        )));
    }
    for (name, hash) in &expected_source_entries {
        if !source_entries
            .iter()
            .any(|(entry_name, entry_hash)| entry_name == name && entry_hash == hash)
        {
            return Err(ConvertError::InvalidManifest(String::from(
                "source files do not match config/tokenizer assets",
            )));
        }
    }
    ensure_empty(&source, "source")?;
    let outputs = take_array(&mut root, "outputs")?;
    let mut output_names = Vec::new();
    for output in outputs {
        let mut fields = output.into_object().ok_or_else(|| {
            ConvertError::InvalidManifest(String::from("output entry is not an object"))
        })?;
        let name = take_string(&mut fields, "name")?;
        let hash = take_string(&mut fields, "sha256")?;
        ensure_empty(&fields, "output")?;
        verify_asset(&root_dir, &name, &hash, "output")?;
        output_names.push(name);
    }
    output_names.sort();
    if output_names != vec![String::from(PLE_FILE), String::from(WEIGHTS_FILE)] {
        return Err(ConvertError::InvalidManifest(String::from(
            "unexpected output files",
        )));
    }
    let weights_path = contained_file(&root_dir, &root_dir.join(WEIGHTS_FILE), "output")?;
    let ple_path = contained_file(&root_dir, &root_dir.join(PLE_FILE), "output")?;
    let weights_handle = File::open(weights_path)?;
    let ple_handle = File::open(ple_path)?;
    let weights_metadata = weights_handle.metadata()?;
    let ple_metadata = ple_handle.metadata()?;
    if weights_metadata.dev() == ple_metadata.dev() && weights_metadata.ino() == ple_metadata.ino()
    {
        return Err(ConvertError::InvalidManifest(String::from(
            "output files alias the same backing storage",
        )));
    }
    let weights_len = weights_metadata.len();
    let ple_len = ple_metadata.len();
    let tensors = take_array(&mut root, "tensors")?;
    if tensors.is_empty() {
        return Err(ConvertError::InvalidManifest(String::from(
            "manifest has no tensors",
        )));
    }
    let mut previous_name: Option<String> = None;
    let mut expected_index = 0_usize;
    let mut weights_ranges: Vec<(u64, u64)> = Vec::new();
    let mut ple_ranges: Vec<(u64, u64)> = Vec::new();
    for tensor in tensors {
        let mut fields = tensor.into_object().ok_or_else(|| {
            ConvertError::InvalidManifest(String::from("tensor entry is not an object"))
        })?;
        let name = take_string(&mut fields, "name")?;
        if let Some(previous) = &previous_name
            && name.as_str() <= previous.as_str()
        {
            return Err(ConvertError::InvalidManifest(String::from(
                "tensor names are not strictly sorted",
            )));
        }
        while let Some(expectation) = expectations.get(expected_index) {
            if expectation.is_optional() && expectation.logical_name() < name.as_str() {
                expected_index += 1;
            } else {
                break;
            }
        }
        let Some(expectation) = expectations.get(expected_index) else {
            return Err(ConvertError::InvalidManifest(String::from(
                "manifest contains extra tensors",
            )));
        };
        if name != expectation.logical_name() {
            return Err(ConvertError::InvalidManifest(String::from(
                "manifest tensor names do not match the model",
            )));
        }
        expected_index += 1;
        let file = take_string(&mut fields, "file")?;
        if file != PLE_FILE && file != WEIGHTS_FILE {
            return Err(ConvertError::InvalidManifest(String::from(
                "unexpected tensor file",
            )));
        }
        if file != output_file(expectation.role()) {
            return Err(ConvertError::InvalidManifest(String::from(
                "tensor file does not match its role",
            )));
        }
        let offset = take_u64(&mut fields, "offset")?;
        let length = take_u64(&mut fields, "length")?;
        let dims = take_u64_array(&mut fields, "shape")?;
        let encoding_name = take_string(&mut fields, "encoding")?;
        let group = match fields.remove("group") {
            Some(value) => Some(
                value
                    .into_u64()
                    .ok_or_else(|| {
                        ConvertError::InvalidManifest(String::from("group is not an integer"))
                    })
                    .and_then(|value| {
                        usize::try_from(value).map_err(|_| {
                            ConvertError::InvalidManifest(String::from("group is too large"))
                        })
                    })?,
            ),
            None => None,
        };
        let row_stride = take_u64(&mut fields, "row_stride")?;
        ensure_empty(&fields, "tensor descriptor")?;
        let encoding = QuantEncoding::from_manifest(&encoding_name, group)
            .map_err(|error| ConvertError::InvalidManifest(error.to_string()))?;
        if group.is_some() && encoding.group().is_none() {
            return Err(ConvertError::InvalidManifest(String::from(
                "non-affine tensor carries a group",
            )));
        }
        let target_encoding = recipe
            .encoding_for(expectation.role(), expectation.encoding())
            .map_err(|error| ConvertError::InvalidManifest(error.to_string()))?;
        if encoding != target_encoding || group != target_encoding.group() {
            return Err(ConvertError::InvalidManifest(String::from(
                "tensor encoding does not match the recipe",
            )));
        }
        let shape = Shape::new(&dims)?;
        if shape.dims() != expectation.shape().dims() {
            return Err(ConvertError::InvalidManifest(String::from(
                "tensor shape does not match the model",
            )));
        }
        let layout =
            row_layout(&shape).map_err(|error| ConvertError::InvalidManifest(error.to_string()))?;
        let expected_row = encoding
            .row_bytes(layout.columns())
            .map_err(|error| ConvertError::InvalidManifest(error.to_string()))?;
        if row_stride != expected_row as u64 {
            return Err(ConvertError::InvalidManifest(String::from(
                "row stride does not match encoding",
            )));
        }
        let expected_length = (layout.rows() as u64)
            .checked_mul(row_stride)
            .ok_or_else(|| ConvertError::InvalidManifest(String::from("tensor length overflow")))?;
        if length != expected_length || offset % TENSOR_ALIGNMENT != 0 {
            return Err(ConvertError::InvalidManifest(String::from(
                "invalid tensor range",
            )));
        }
        let end = offset
            .checked_add(length)
            .ok_or_else(|| ConvertError::InvalidManifest(String::from("tensor range overflow")))?;
        let handle = if file == PLE_FILE {
            &ple_handle
        } else {
            &weights_handle
        };
        let file_len = if file == PLE_FILE {
            ple_len
        } else {
            weights_len
        };
        if end > file_len {
            return Err(ConvertError::InvalidManifest(String::from(
                "tensor range exceeds output file",
            )));
        }
        if file == PLE_FILE {
            ple_ranges.push((offset, end));
        } else {
            weights_ranges.push((offset, end));
        }
        let rows_per_tile = (TILE_BYTES / expected_row.max(1)).max(1).min(layout.rows());
        let mut tile_buffer = vec![0_u8; rows_per_tile * expected_row];
        let mut values = vec![0.0_f32; layout.columns()];
        let mut tile_start = 0_usize;
        while tile_start < layout.rows() {
            let tile_rows = (layout.rows() - tile_start).min(rows_per_tile);
            let tile_bytes = tile_rows * expected_row;
            let tile_offset = offset
                .checked_add((tile_start as u64).checked_mul(row_stride).ok_or_else(|| {
                    ConvertError::InvalidManifest(String::from("row offset overflow"))
                })?)
                .ok_or_else(|| {
                    ConvertError::InvalidManifest(String::from("row offset overflow"))
                })?;
            handle.read_exact_at(&mut tile_buffer[..tile_bytes], tile_offset)?;
            if encoding_name != "i64" {
                for row in 0..tile_rows {
                    let row_encoding = QuantEncoding::from_manifest(&encoding_name, group)
                        .map_err(|error| ConvertError::InvalidManifest(error.to_string()))?;
                    let start = row * expected_row;
                    unpack_row(
                        &tile_buffer[start..start + expected_row],
                        layout.columns(),
                        row_encoding,
                        &mut values,
                    )
                    .map_err(|error| ConvertError::InvalidManifest(error.to_string()))?;
                }
            }
            tile_start += tile_rows;
        }
        previous_name = Some(name);
    }
    if expectations[expected_index..]
        .iter()
        .any(|expectation| !expectation.is_optional())
    {
        return Err(ConvertError::InvalidManifest(String::from(
            "manifest is missing required tensors",
        )));
    }
    check_overlap(&mut weights_ranges)?;
    check_overlap(&mut ple_ranges)?;
    ensure_empty(&root, "manifest root")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Sha256, hex};

    #[test]
    fn sha256_matches_known_vector() {
        let mut hasher = Sha256::new();
        hasher.update(b"abc");
        assert_eq!(
            hex(&hasher.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
