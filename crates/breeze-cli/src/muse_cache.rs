//! Disk cache for the Muse affine4 conversion used by the Metal path.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use breeze_core::quant::Encoding;
use breeze_models::muse_glimmer::config::MuseGlimmerConfig;

use crate::backend::BackendError;
use crate::muse_metal::{AffineMatrix, AffineMuseLayerWeights, AffineMuseWeights};

const MAGIC: &[u8; 8] = b"BZMUSE4\0";
const VERSION: u32 = 1;
const CACHE_FORMAT: &[u8] = b"breeze-muse-affine4-v1";

fn hash_bytes(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash ^= u64::from(*byte);
        *hash = hash.wrapping_mul(0x100_0000_01b3);
    }
}

fn hash_u64(hash: &mut u64, value: u64) {
    hash_bytes(hash, &value.to_le_bytes());
}

/// Stable cache key for a GGUF file and the Muse text configuration.
pub fn cache_key(gguf: &Path, config: &MuseGlimmerConfig) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash_bytes(&mut hash, CACHE_FORMAT);
    if let Some(text) = gguf.to_str() {
        hash_bytes(&mut hash, text.as_bytes());
    }
    if let Ok(metadata) = fs::metadata(gguf) {
        hash_u64(&mut hash, metadata.len());
        if let Ok(modified) = metadata.modified()
            && let Ok(duration) = modified.duration_since(UNIX_EPOCH)
        {
            hash_u64(&mut hash, duration.as_secs());
            hash_u64(&mut hash, u64::from(duration.subsec_nanos()));
        }
    }
    hash_u64(&mut hash, config.vocab_size() as u64);
    hash_u64(&mut hash, config.hidden_size() as u64);
    hash_u64(&mut hash, config.intermediate_size() as u64);
    hash_u64(&mut hash, config.num_hidden_layers() as u64);
    hash_u64(&mut hash, config.num_attention_heads() as u64);
    hash_u64(&mut hash, config.num_key_value_heads() as u64);
    hash_u64(&mut hash, config.head_dim() as u64);
    hash_u64(&mut hash, config.sliding_window() as u64);
    hash
}

/// Cache file path in the user cache directory, or a configured directory.
pub fn cache_file(key: u64) -> Option<PathBuf> {
    if std::env::var("BREEZE_MUSE_CACHE").ok().as_deref() == Some("0") {
        return None;
    }
    let directory = if let Some(value) = std::env::var_os("BREEZE_MUSE_CACHE_DIR") {
        PathBuf::from(value)
    } else {
        let home = PathBuf::from(std::env::var_os("HOME")?);
        #[cfg(target_os = "macos")]
        {
            home.join("Library").join("Caches").join("breeze")
        }
        #[cfg(not(target_os = "macos"))]
        {
            home.join(".cache").join("breeze")
        }
    };
    if fs::create_dir_all(&directory).is_err() {
        return None;
    }
    Some(directory.join(format!("muse-affine4-{key:016x}.bin")))
}

fn write_u64(writer: &mut dyn Write, value: u64) -> Result<(), BackendError> {
    writer
        .write_all(&value.to_le_bytes())
        .map_err(|error| BackendError::Io(error.to_string()))
}

fn write_f32s(writer: &mut dyn Write, values: &[f32]) -> Result<(), BackendError> {
    write_u64(writer, values.len() as u64)?;
    for value in values {
        writer
            .write_all(&value.to_bits().to_le_bytes())
            .map_err(|error| BackendError::Io(error.to_string()))?;
    }
    Ok(())
}

fn write_matrix(writer: &mut dyn Write, matrix: &AffineMatrix) -> Result<(), BackendError> {
    writer
        .write_all(matrix.bytes())
        .map_err(|error| BackendError::Io(error.to_string()))
}

fn read_u64(reader: &mut dyn Read) -> Option<u64> {
    let mut bytes = [0_u8; 8];
    reader.read_exact(&mut bytes).ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn read_f32s(reader: &mut dyn Read, expected: usize) -> Option<Vec<f32>> {
    let length = usize::try_from(read_u64(reader)?).ok()?;
    if length != expected {
        return None;
    }
    let mut values = Vec::with_capacity(expected);
    for _ in 0..expected {
        let mut bytes = [0_u8; 4];
        reader.read_exact(&mut bytes).ok()?;
        values.push(f32::from_bits(u32::from_le_bytes(bytes)));
    }
    Some(values)
}

fn matrix_size(rows: usize, columns: usize) -> Option<usize> {
    let encoding = Encoding::affine4();
    rows.checked_mul(encoding.row_bytes(columns).ok()?)
}

fn read_matrix(reader: &mut dyn Read, rows: usize, columns: usize) -> Option<AffineMatrix> {
    let length = matrix_size(rows, columns)?;
    let mut bytes = vec![0_u8; length];
    reader.read_exact(&mut bytes).ok()?;
    AffineMatrix::from_parts(rows, columns, bytes).ok()
}

/// Save converted affine4 weights atomically. Failures are the caller's to ignore.
pub fn save(
    path: &Path,
    key: u64,
    config: &MuseGlimmerConfig,
    weights: &AffineMuseWeights,
) -> Result<(), BackendError> {
    let parent = path
        .parent()
        .ok_or_else(|| BackendError::Io(String::from("cache path has no parent")))?;
    fs::create_dir_all(parent).map_err(|error| BackendError::Io(error.to_string()))?;
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    let file = File::create(&temporary).map_err(|error| BackendError::Io(error.to_string()))?;
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);
    let result = (|| -> Result<(), BackendError> {
        writer
            .write_all(MAGIC)
            .map_err(|error| BackendError::Io(error.to_string()))?;
        writer
            .write_all(&VERSION.to_le_bytes())
            .map_err(|error| BackendError::Io(error.to_string()))?;
        write_u64(&mut writer, key)?;
        write_f32s(&mut writer, &weights.final_norm)?;
        write_matrix(&mut writer, &weights.embed_tokens)?;
        write_matrix(&mut writer, &weights.lm_head)?;
        if weights.layers.len() != config.num_hidden_layers() {
            return Err(BackendError::Io(String::from("cache layer count mismatch")));
        }
        for layer in &weights.layers {
            write_f32s(&mut writer, &layer.input_layernorm)?;
            write_f32s(&mut writer, &layer.post_attention_layernorm)?;
            write_f32s(&mut writer, &layer.pre_feedforward_layernorm)?;
            write_f32s(&mut writer, &layer.post_feedforward_layernorm)?;
            write_matrix(&mut writer, &layer.q_proj)?;
            write_matrix(&mut writer, &layer.k_proj)?;
            write_matrix(&mut writer, &layer.v_proj)?;
            write_matrix(&mut writer, &layer.o_proj)?;
            write_matrix(&mut writer, &layer.attention_gate)?;
            write_matrix(&mut writer, &layer.mlp_gate)?;
            write_matrix(&mut writer, &layer.mlp_up)?;
            write_matrix(&mut writer, &layer.mlp_down)?;
        }
        writer
            .flush()
            .map_err(|error| BackendError::Io(error.to_string()))?;
        Ok(())
    })();
    drop(writer);
    match result {
        Ok(()) => {
            fs::rename(&temporary, path).map_err(|error| BackendError::Io(error.to_string()))?;
            Ok(())
        }
        Err(error) => {
            let _ = fs::remove_file(&temporary);
            Err(error)
        }
    }
}

/// Load cached affine4 weights if the file matches the key and config.
pub fn load(path: &Path, key: u64, config: &MuseGlimmerConfig) -> Option<AffineMuseWeights> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    let mut magic = [0_u8; 8];
    reader.read_exact(&mut magic).ok()?;
    if &magic != MAGIC {
        return None;
    }
    let mut version = [0_u8; 4];
    reader.read_exact(&mut version).ok()?;
    if u32::from_le_bytes(version) != VERSION {
        return None;
    }
    if read_u64(&mut reader)? != key {
        return None;
    }
    let hidden = config.hidden_size();
    let intermediate = config.intermediate_size();
    let vocab = config.vocab_size();
    let q_dim = config.num_attention_heads() * config.head_dim();
    let kv_dim = config.num_key_value_heads() * config.head_dim();
    let final_norm = read_f32s(&mut reader, hidden)?;
    let embed_tokens = read_matrix(&mut reader, vocab, hidden)?;
    let lm_head = read_matrix(&mut reader, vocab, hidden)?;
    let mut layers = Vec::with_capacity(config.num_hidden_layers());
    for _ in 0..config.num_hidden_layers() {
        let input_layernorm = read_f32s(&mut reader, hidden)?;
        let post_attention_layernorm = read_f32s(&mut reader, hidden)?;
        let pre_feedforward_layernorm = read_f32s(&mut reader, hidden)?;
        let post_feedforward_layernorm = read_f32s(&mut reader, hidden)?;
        layers.push(AffineMuseLayerWeights {
            input_layernorm,
            post_attention_layernorm,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
            q_proj: read_matrix(&mut reader, q_dim, hidden)?,
            k_proj: read_matrix(&mut reader, kv_dim, hidden)?,
            v_proj: read_matrix(&mut reader, kv_dim, hidden)?,
            o_proj: read_matrix(&mut reader, hidden, q_dim)?,
            attention_gate: read_matrix(&mut reader, q_dim, hidden)?,
            mlp_gate: read_matrix(&mut reader, intermediate, hidden)?,
            mlp_up: read_matrix(&mut reader, intermediate, hidden)?,
            mlp_down: read_matrix(&mut reader, hidden, intermediate)?,
        });
    }
    Some(AffineMuseWeights {
        embed_tokens,
        lm_head,
        final_norm,
        layers,
    })
}
