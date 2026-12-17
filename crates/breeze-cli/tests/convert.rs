use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use breeze_cli::convert::{ConvertError, convert, validate};
use breeze_cli::json::{JsonValue, OrderedJson};
use breeze_core::quant::{
    Encoding, QuantError, f16_to_f32, f32_to_f16, pack_row, row_bytes, unpack_row,
};
use breeze_models::qwen4::config::{Qwen4Config, RawQwen4Config};
use breeze_models::qwen4::convert::{MODEL_REVISION, Recipe};
use breeze_models::qwen4::convert::{
    is_expert_role, is_ple_matrix_role, is_protected_role, is_sensitive_role, role_byte_report,
};
use breeze_models::qwen4::weights::expected_tensors;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "breeze-convert-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn tiny_config() -> Qwen4Config {
    let layer_types = vec![
        String::from("linear_attention"),
        String::from("linear_attention"),
        String::from("linear_attention"),
        String::from("full_attention"),
    ];
    let raw = RawQwen4Config {
        architectures: vec![String::from("Qwen4MoeForConditionalGeneration")],
        outer_model_type: String::from("qwen4_moe"),
        text_model_type: String::from("qwen4_moe_text"),
        dtype: String::from("bfloat16"),
        tie_word_embeddings: false,
        vocab_size: 64,
        hidden_size: 32,
        hc_count: 4,
        hc_lowrank: 8,
        num_hidden_layers: 4,
        layer_types,
        head_dim: 8,
        num_attention_heads: 4,
        num_key_value_heads: 1,
        linear_num_key_heads: 2,
        linear_num_value_heads: 4,
        linear_key_head_dim: 8,
        linear_value_head_dim: 8,
        linear_conv_kernel_dim: 4,
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: 16,
        shared_expert_intermediate_size: 16,
        indexer_n_heads: 2,
        indexer_kv_heads: 1,
        indexer_head_dim: 8,
        indexer_budget: 8,
        indexer_compress_ratio: 4,
        ple_layer_ids: vec![2],
        ple_embed_dim: 32,
        ple_conv_kernel_size: 4,
        ngram_size: 3,
        heads_per_ngram: 2,
        ngram_vocab_size_base: 101,
        make_ngram_vocab_size_divisible_by: 8,
        split_ngram_parts: 2,
    };
    Qwen4Config::new(raw).expect("tiny config")
}

fn tiny_bf16_value(index: usize) -> f32 {
    ((index % 19) as f32 - 9.0) * 0.5
}

struct SourceTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<u64>,
    payload: Vec<u8>,
}

fn build_tiny_model(directory: &Path) {
    build_tiny_model_with_options(directory, true);
}

fn build_tiny_model_with_options(directory: &Path, include_optional_metadata: bool) {
    fs::create_dir_all(directory).expect("create model directory");
    let fixture_config =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny/config.json");
    let original_config = fs::read_to_string(&fixture_config).expect("read fixture config");
    let config_text =
        original_config.replace("\"split_ngram_parts\": 1", "\"split_ngram_parts\": 2");
    assert_ne!(original_config, config_text);
    fs::write(directory.join("config.json"), config_text).expect("write config");
    fs::write(directory.join("tiktoken.model"), b"tokenizer model\n").expect("tokenizer model");
    fs::write(directory.join("tokenizer_config.json"), b"{}").expect("tokenizer config");
    fs::write(directory.join("generation_config.json"), b"{}").expect("generation config");
    fs::write(directory.join("encoding_qwen4.py"), b"# fixture\n").expect("encoding script");

    let config = tiny_config();
    let expectations = expected_tensors(&config).expect("expected tensors");
    let mut shards: BTreeMap<String, Vec<SourceTensor>> = BTreeMap::new();
    let mut weight_map = BTreeMap::new();
    for expectation in &expectations {
        if !include_optional_metadata && expectation.is_optional() {
            continue;
        }
        let encoding = expectation.encoding();
        let shape = expectation.shape();
        let elements = shape.num_elements().expect("elements") as usize;
        if expectation.is_ple_ngram() && expectation.slice_count() > 1 {
            let mut values = Vec::with_capacity(elements);
            for index in 0..elements {
                values.push(tiny_bf16_value(index));
            }
            let bytes = shape.byte_len(encoding).expect("bytes") as usize;
            let mut full_payload = vec![0_u8; bytes];
            pack_row(&values, Encoding::Bf16, &mut full_payload).expect("pack bf16");
            let slice_dims = expectation.slice_shape().dims();
            let slice_elements = expectation
                .slice_shape()
                .num_elements()
                .expect("slice elements") as usize;
            let part_bytes = slice_elements * 2;
            let parts = expectation.slice_count();
            assert_eq!(parts * part_bytes as u64, bytes as u64);
            for part in 0..parts {
                let start = part as usize * part_bytes;
                let end = start + part_bytes;
                let mut part_payload = Vec::with_capacity(part_bytes);
                part_payload.extend_from_slice(&full_payload[start..end]);
                let stem = expectation
                    .logical_name()
                    .strip_suffix(".weight")
                    .expect("embedding suffix");
                let name = format!("{stem}.shard_{part}.weight");
                let shard_name = format!("ple-{part}.safetensors");
                weight_map.insert(
                    String::from(name.as_str()),
                    String::from(shard_name.as_str()),
                );
                let mut slice_shape = Vec::with_capacity(slice_dims.len());
                for dimension in slice_dims {
                    slice_shape.push(*dimension);
                }
                let tensor = SourceTensor {
                    name,
                    dtype: "BF16",
                    shape: slice_shape,
                    payload: part_payload,
                };
                if let Some(list) = shards.get_mut(&shard_name) {
                    list.push(tensor);
                } else {
                    shards.insert(String::from(shard_name.as_str()), vec![tensor]);
                }
            }
        } else {
            let payload = if encoding.dtype_name() == "BF16" {
                let mut values = Vec::with_capacity(elements);
                for index in 0..elements {
                    values.push(tiny_bf16_value(index));
                }
                let bytes = shape.byte_len(encoding).expect("bytes") as usize;
                let mut payload = vec![0_u8; bytes];
                pack_row(&values, Encoding::Bf16, &mut payload).expect("pack bf16");
                payload
            } else if encoding.dtype_name() == "I64" {
                let mut payload = Vec::with_capacity(elements * 8);
                for index in 0..elements {
                    payload.extend_from_slice(&((index as u64) + 1).to_le_bytes());
                }
                payload
            } else {
                panic!("unsupported source encoding");
            };
            let name = String::from(expectation.logical_name());
            let shard_name = String::from("model.safetensors");
            weight_map.insert(
                String::from(name.as_str()),
                String::from(shard_name.as_str()),
            );
            let mut shape_dims = Vec::with_capacity(shape.dims().len());
            for dimension in shape.dims() {
                shape_dims.push(*dimension);
            }
            let tensor = SourceTensor {
                name,
                dtype: encoding.dtype_name(),
                shape: shape_dims,
                payload,
            };
            if let Some(list) = shards.get_mut(&shard_name) {
                list.push(tensor);
            } else {
                shards.insert(shard_name, vec![tensor]);
            }
        }
    }
    let mut total_size = 0_u64;
    for (shard_name, tensors) in shards {
        let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
        let mut payload = Vec::new();
        let mut offset = 0_u64;
        for tensor in tensors {
            let mut shape_text = String::new();
            for (index, dimension) in tensor.shape.iter().enumerate() {
                if index > 0 {
                    shape_text.push(',');
                }
                shape_text.push_str(&dimension.to_string());
            }
            header.push_str(",\"");
            header.push_str(&tensor.name);
            header.push_str("\":{\"dtype\":\"");
            header.push_str(tensor.dtype);
            header.push_str("\",\"shape\":[");
            header.push_str(&shape_text);
            header.push_str("],\"data_offsets\":[");
            header.push_str(&offset.to_string());
            header.push(',');
            header.push_str(&(offset + tensor.payload.len() as u64).to_string());
            header.push_str("]}");
            payload.extend_from_slice(&tensor.payload);
            offset += tensor.payload.len() as u64;
        }
        header.push('}');
        let header_bytes = header.as_bytes();
        let mut shard = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        shard.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        shard.extend_from_slice(header_bytes);
        shard.extend_from_slice(&payload);
        fs::write(directory.join(&shard_name), shard).expect("write shard");
        total_size += offset;
    }
    let mut index = String::from("{\"metadata\":{\"total_size\":");
    index.push_str(&total_size.to_string());
    index.push_str("},\"weight_map\":{");
    for (position, (name, shard)) in weight_map.iter().enumerate() {
        if position > 0 {
            index.push(',');
        }
        index.push('"');
        index.push_str(name);
        index.push_str("\":\"");
        index.push_str(shard);
        index.push('"');
    }
    index.push_str("}}");
    fs::write(directory.join("model.safetensors.index.json"), index).expect("write index");
}

fn snapshot(directory: &Path) -> Vec<(String, Vec<u8>)> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(directory).expect("read directory") {
        let entry = entry.expect("directory entry");
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.path().is_file() {
            entries.push((name, fs::read(entry.path()).expect("read file")));
        }
    }
    entries.sort_by(|left, right| left.0.cmp(&right.0));
    entries
}

fn has_staging_entry(parent: &Path) -> bool {
    fs::read_dir(parent)
        .expect("read parent")
        .filter_map(Result::ok)
        .any(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with(".breeze-staging-")
        })
}

fn manifest_pairs(directory: &Path) -> Vec<(String, OrderedJson)> {
    let text = fs::read_to_string(directory.join("breeze.json")).expect("manifest");
    match OrderedJson::parse(&text).expect("ordered manifest") {
        OrderedJson::Object(pairs) => pairs,
        _ => panic!("manifest root is not an object"),
    }
}

fn write_manifest_pairs(directory: &Path, pairs: Vec<(String, OrderedJson)>) {
    let mut text = String::new();
    OrderedJson::Object(pairs).render_json(&mut text);
    fs::write(directory.join("breeze.json"), text).expect("write manifest");
}

fn descriptor_offset(descriptor: &OrderedJson) -> String {
    let OrderedJson::Object(fields) = descriptor else {
        panic!("descriptor is not an object");
    };
    for (key, value) in fields {
        if key == "offset"
            && let OrderedJson::Number(text) = value
        {
            return String::from(text.as_str());
        }
    }
    panic!("missing descriptor offset");
}

fn ordered_string_field(value: &OrderedJson, wanted: &str) -> String {
    let OrderedJson::Object(fields) = value else {
        panic!("value is not an object");
    };
    for (key, field) in fields {
        if key == wanted
            && let OrderedJson::String(text) = field
        {
            return String::from(text.as_str());
        }
    }
    panic!("missing string field");
}

fn take_string(fields: &mut BTreeMap<String, JsonValue>, key: &str) -> String {
    fields
        .remove(key)
        .and_then(JsonValue::into_string)
        .unwrap_or_else(|| panic!("missing string field {key}"))
}

fn take_u64(fields: &mut BTreeMap<String, JsonValue>, key: &str) -> u64 {
    fields
        .remove(key)
        .and_then(JsonValue::into_u64)
        .unwrap_or_else(|| panic!("missing integer field {key}"))
}

fn take_array(fields: &mut BTreeMap<String, JsonValue>, key: &str) -> Vec<JsonValue> {
    match fields.remove(key) {
        Some(JsonValue::Array(items)) => items,
        _ => panic!("missing array field {key}"),
    }
}

#[test]
fn affine_row_format_matches_independent_vectors() {
    assert_eq!(row_bytes(4, 64, 4), Ok(36));
    assert_eq!(row_bytes(4, 32, 4), Ok(20));
    assert_eq!(row_bytes(65, 64, 4), Ok(72));
    assert_eq!(row_bytes(64, 64, 6), Ok(52));
    assert_eq!(row_bytes(64, 64, 2), Ok(20));
    assert_eq!(row_bytes(4, 32, 6), Ok(28));
    assert_eq!(row_bytes(0, 64, 4), Ok(0));
    assert_eq!(row_bytes(4, 16, 4), Err(QuantError::InvalidGroup));
    assert_eq!(row_bytes(4, 64, 5), Err(QuantError::InvalidBits));
    assert_eq!(
        row_bytes(usize::MAX, 64, 4),
        Err(QuantError::DimensionOverflow)
    );
    assert_eq!(f32_to_f16(1.0), 0x3c00);
    assert_eq!(f32_to_f16(-2.0), 0xc000);
    assert_eq!(f32_to_f16(0.5), 0x3800);
    assert_eq!(f32_to_f16(65504.0), 0x7bff);
    assert_eq!(f32_to_f16(70000.0), 0x7c00);
    assert_eq!(f32_to_f16(2.0_f32.powi(-24)), 0x0001);
    assert_eq!(f32_to_f16(2.0_f32.powi(-25)), 0x0000);
    assert_eq!(f32_to_f16(3.0 * 2.0_f32.powi(-25)), 0x0002);
    assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
    assert_eq!(f16_to_f32(0x7bff), 65504.0);

    let bf16_values = [1.0_f32, -2.0, 0.0];
    let mut bf16_row = vec![0_u8; 6];
    pack_row(&bf16_values, Encoding::Bf16, &mut bf16_row).expect("pack bf16");
    assert_eq!(bf16_row, [0x80, 0x3f, 0x00, 0xc0, 0x00, 0x00]);
    let mut bf16_decoded = [0.0_f32; 3];
    unpack_row(&bf16_row, 3, Encoding::Bf16, &mut bf16_decoded).expect("unpack bf16");
    assert_eq!(bf16_decoded, bf16_values);

    let mut values = vec![0.0_f32; 64];
    for (index, value) in values.iter_mut().take(8).enumerate() {
        *value = index as f32;
    }
    let mut packed = vec![0_u8; row_bytes(64, 64, 3).expect("row bytes")];
    pack_row(
        &values,
        Encoding::Affine { bits: 3, group: 64 },
        &mut packed,
    )
    .expect("pack 3-bit row");
    assert_eq!(&packed[4..7], &[0x88, 0xc6, 0xfa]);
    let mut decoded = vec![0.0_f32; 64];
    unpack_row(
        &packed,
        64,
        Encoding::Affine { bits: 3, group: 64 },
        &mut decoded,
    )
    .expect("unpack 3-bit row");
    for (index, value) in decoded.iter().enumerate() {
        let expected = if index < 8 { index as f32 } else { 0.0 };
        assert_eq!(*value, expected, "3-bit value {index}");
    }

    let constant = vec![5.0_f32; 4];
    let mut constant_packed = vec![0_u8; 36];
    pack_row(
        &constant,
        Encoding::Affine { bits: 4, group: 64 },
        &mut constant_packed,
    )
    .expect("pack constant");
    assert_eq!(&constant_packed[..4], &[0x00, 0x00, 0x00, 0x45]);
    assert!(constant_packed[4..].iter().all(|byte| *byte == 0));
    let mut constant_decoded = vec![0.0_f32; 4];
    unpack_row(
        &constant_packed,
        4,
        Encoding::Affine { bits: 4, group: 64 },
        &mut constant_decoded,
    )
    .expect("unpack constant");
    assert!(constant_decoded.iter().all(|value| *value == 5.0));
    let mut bad_constant = vec![0_u8; 36];
    pack_row(
        &constant,
        Encoding::Affine { bits: 4, group: 64 },
        &mut bad_constant,
    )
    .expect("pack constant for padding check");
    bad_constant[4] |= 0x01;
    assert_eq!(
        unpack_row(
            &bad_constant,
            4,
            Encoding::Affine { bits: 4, group: 64 },
            &mut constant_decoded,
        ),
        Err(QuantError::NonZeroPadding)
    );

    let halfway = vec![0.5_f32, 1.5, 2.5, 2.6, 15.0, 0.0, 0.0, 0.0];
    let mut rounded = vec![0_u8; 36];
    pack_row(
        &halfway,
        Encoding::Affine { bits: 4, group: 64 },
        &mut rounded,
    )
    .expect("pack halfway");
    assert_eq!(rounded[4], 0x20);
    assert_eq!(rounded[5], 0x32);
    assert_eq!(rounded[6], 0x0f);
    let mut rounded_values = vec![0.0_f32; 8];
    unpack_row(
        &rounded,
        8,
        Encoding::Affine { bits: 4, group: 64 },
        &mut rounded_values,
    )
    .expect("unpack halfway");
    assert_eq!(
        rounded_values,
        vec![0.0, 2.0, 2.0, 3.0, 15.0, 0.0, 0.0, 0.0]
    );

    let partial = vec![0.0_f32, 15.0];
    let mut partial_packed = vec![0_u8; 20];
    pack_row(
        &partial,
        Encoding::Affine { bits: 4, group: 32 },
        &mut partial_packed,
    )
    .expect("pack partial");
    assert_eq!(partial_packed[4], 0xf0);
    assert!(partial_packed[5..].iter().all(|byte| *byte == 0));
    let mut partial_values = vec![1.0_f32; 2];
    unpack_row(
        &partial_packed,
        2,
        Encoding::Affine { bits: 4, group: 32 },
        &mut partial_values,
    )
    .expect("unpack partial");
    assert_eq!(partial_values, vec![0.0, 15.0]);
    let mut padded_code = vec![0_u8; 20];
    pack_row(
        &partial,
        Encoding::Affine { bits: 4, group: 32 },
        &mut padded_code,
    )
    .expect("pack for padding check");
    padded_code[5] |= 0x01;
    assert_eq!(
        unpack_row(
            &padded_code,
            2,
            Encoding::Affine { bits: 4, group: 32 },
            &mut partial_values,
        ),
        Err(QuantError::NonZeroPadding)
    );

    let underflow = vec![0.0_f32, 1e-12];
    let mut underflow_packed = vec![0_u8; 36];
    assert_eq!(
        pack_row(
            &underflow,
            Encoding::Affine { bits: 4, group: 64 },
            &mut underflow_packed,
        ),
        Err(QuantError::NonConstantUnderflow)
    );
    let non_finite = vec![0.0_f32, f32::NAN];
    assert_eq!(
        pack_row(
            &non_finite,
            Encoding::Affine { bits: 4, group: 64 },
            &mut underflow_packed,
        ),
        Err(QuantError::NonFiniteInput)
    );
    let overflow = vec![0.0_f32, 1e10];
    assert_eq!(
        pack_row(
            &overflow,
            Encoding::Affine { bits: 4, group: 64 },
            &mut underflow_packed,
        ),
        Err(QuantError::NonFiniteMetadata)
    );
    let large_constant = vec![70000.0_f32; 4];
    assert_eq!(
        pack_row(
            &large_constant,
            Encoding::Affine { bits: 4, group: 64 },
            &mut underflow_packed,
        ),
        Err(QuantError::NonFiniteMetadata)
    );
    let mut short = vec![0_u8; 35];
    assert_eq!(
        pack_row(
            &partial,
            Encoding::Affine { bits: 4, group: 64 },
            &mut short,
        ),
        Err(QuantError::InvalidLength)
    );
    let mut i64_buffer = vec![0_u8; 16];
    assert_eq!(
        pack_row(&partial, Encoding::I64, &mut i64_buffer),
        Err(QuantError::InvalidEncoding)
    );
    assert_eq!(
        Encoding::from_manifest("affine4", None),
        Err(QuantError::InvalidGroup)
    );
    assert_eq!(
        Encoding::from_manifest("unknown", None),
        Err(QuantError::InvalidEncoding)
    );
    assert_eq!(
        Encoding::from_manifest("bf16", Some(64)),
        Err(QuantError::InvalidGroup)
    );
    assert_eq!(
        Encoding::from_manifest("i64", Some(64)),
        Err(QuantError::InvalidGroup)
    );
    assert_eq!(
        Encoding::from_manifest("affine2", None),
        Err(QuantError::InvalidGroup)
    );

    let mut bf16_buffer = vec![0_u8; 6];
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        let values = [0.0_f32, bad, 1.0];
        assert_eq!(
            pack_row(&values, Encoding::Bf16, &mut bf16_buffer),
            Err(QuantError::NonFiniteInput)
        );
    }
    let bad_bf16 = [0x80, 0x7f, 0xc0, 0x7f, 0x80, 0xff];
    let mut bf16_decoded = [0.0_f32; 3];
    assert_eq!(
        unpack_row(&bad_bf16, 3, Encoding::Bf16, &mut bf16_decoded),
        Err(QuantError::NonFiniteInput)
    );

    let mut bits2 = vec![0_u8; row_bytes(2, 64, 2).expect("row")];
    pack_row(
        &[0.0_f32, 3.0],
        Encoding::Affine { bits: 2, group: 64 },
        &mut bits2,
    )
    .expect("pack 2-bit");
    assert_eq!(bits2[4], 0x0c);
    let mut bits2_values = vec![0.0_f32; 2];
    unpack_row(
        &bits2,
        2,
        Encoding::Affine { bits: 2, group: 64 },
        &mut bits2_values,
    )
    .expect("unpack 2-bit");
    assert_eq!(bits2_values, vec![0.0, 3.0]);

    let mut bits6 = vec![0_u8; row_bytes(2, 64, 6).expect("row")];
    pack_row(
        &[0.0_f32, 63.0],
        Encoding::Affine { bits: 6, group: 64 },
        &mut bits6,
    )
    .expect("pack 6-bit");
    assert_eq!(bits6[4], 0xc0);
    assert_eq!(bits6[5], 0x0f);
    let mut bits6_values = vec![0.0_f32; 2];
    unpack_row(
        &bits6,
        2,
        Encoding::Affine { bits: 6, group: 64 },
        &mut bits6_values,
    )
    .expect("unpack 6-bit");
    assert_eq!(bits6_values, vec![0.0, 63.0]);

    let mut metadata_row = vec![0_u8; 36];
    pack_row(
        &[0.0_f32, 15.0],
        Encoding::Affine { bits: 4, group: 64 },
        &mut metadata_row,
    )
    .expect("pack metadata row");
    let mut metadata_values = vec![0.0_f32; 2];
    for (offset, bytes) in [
        (0_usize, [0x00, 0x7c]),
        (0, [0x00, 0x7e]),
        (0, [0x00, 0xbc]),
        (0, [0x00, 0x80]),
        (2, [0x00, 0x7c]),
        (2, [0x00, 0x7e]),
    ] {
        let mut corrupted = vec![0_u8; 36];
        pack_row(
            &[0.0_f32, 15.0],
            Encoding::Affine { bits: 4, group: 64 },
            &mut corrupted,
        )
        .expect("pack for metadata error");
        corrupted[offset] = bytes[0];
        corrupted[offset + 1] = bytes[1];
        assert_eq!(
            unpack_row(
                &corrupted,
                2,
                Encoding::Affine { bits: 4, group: 64 },
                &mut metadata_values,
            ),
            Err(QuantError::NonFiniteMetadata)
        );
    }
    assert_eq!(
        unpack_row(
            &metadata_row[..35],
            2,
            Encoding::Affine { bits: 4, group: 64 },
            &mut metadata_values,
        ),
        Err(QuantError::InvalidLength)
    );
}

#[test]
fn half_conversion_matches_offline_oracle() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny/f16_to_f32.bin");
    let oracle = fs::read(path).expect("f16 oracle fixture");
    assert_eq!(oracle.len(), 65_536 * 4);
    for bits in 0..=u16::MAX {
        let expected = u32::from_le_bytes([
            oracle[bits as usize * 4],
            oracle[bits as usize * 4 + 1],
            oracle[bits as usize * 4 + 2],
            oracle[bits as usize * 4 + 3],
        ]);
        let decoded = f16_to_f32(bits);
        assert_eq!(decoded.to_bits(), expected, "half {bits:04x}");
        if (bits >> 10) & 0x1f != 0x1f {
            assert_eq!(f32_to_f16(decoded), bits, "half roundtrip {bits:04x}");
        }
    }
}

#[test]
fn converts_tiny_model_and_reopens_every_row() {
    let temp = TempDir::new("tiny");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    let before = snapshot(&source);
    let destination = temp.path().join("artifact");
    convert(&source, &destination, Recipe::Q4).expect("convert q4");
    assert!(
        fs::metadata(destination.join("weights-0.bin"))
            .expect("weights metadata")
            .permissions()
            .readonly()
    );
    assert!(
        fs::metadata(destination.join("ple-0.bin"))
            .expect("ple metadata")
            .permissions()
            .readonly()
    );
    assert!(!has_staging_entry(temp.path()));
    assert_eq!(snapshot(&source), before, "source remains immutable");
    validate(&destination).expect("validate artifact");
    let manifest_text = fs::read_to_string(destination.join("breeze.json")).expect("manifest");
    let mut root = JsonValue::parse(&manifest_text)
        .expect("manifest JSON")
        .into_object()
        .expect("manifest object");
    assert_eq!(
        root.remove("version").and_then(JsonValue::into_u64),
        Some(1)
    );
    assert_eq!(
        root.remove("format")
            .and_then(JsonValue::into_string)
            .as_deref(),
        Some("breeze-artifact")
    );
    assert_eq!(
        root.remove("revision")
            .and_then(JsonValue::into_string)
            .as_deref(),
        Some(MODEL_REVISION)
    );
    assert_eq!(
        root.remove("recipe")
            .and_then(JsonValue::into_string)
            .as_deref(),
        Some("q4")
    );
    assert!(matches!(root.remove("lossy"), Some(JsonValue::Bool(true))));
    assert_eq!(
        root.remove("byte_order")
            .and_then(JsonValue::into_string)
            .as_deref(),
        Some("little")
    );
    assert_eq!(
        root.remove("alignment").and_then(JsonValue::into_u64),
        Some(256)
    );
    let tokenizer_digest = root
        .remove("tokenizer_digest")
        .and_then(JsonValue::into_string)
        .expect("tokenizer digest");
    assert_eq!(tokenizer_digest.len(), 64);
    let tensors = take_array(&mut root, "tensors");
    let expectations = expected_tensors(&tiny_config()).expect("expectations");
    assert_eq!(tensors.len(), expectations.len());
    let mut previous_name: Option<String> = None;
    let mut protected_seen = false;
    let mut quantized_seen = false;
    let mut ple_seen = false;
    let mut metadata_seen = false;
    let mut expert_seen = false;
    let mut protected_range = None;
    let mut quantized_range = None;
    let mut metadata_range = None;
    let mut expert_range = None;
    for descriptor in tensors {
        let mut fields = descriptor.into_object().expect("descriptor object");
        let name = take_string(&mut fields, "name");
        if let Some(previous) = &previous_name {
            assert!(name > *previous, "tensor names sorted");
        }
        let file = take_string(&mut fields, "file");
        let offset = take_u64(&mut fields, "offset");
        let length = take_u64(&mut fields, "length");
        let shape = take_array(&mut fields, "shape");
        assert!(!shape.is_empty());
        let encoding = take_string(&mut fields, "encoding");
        let row_stride = take_u64(&mut fields, "row_stride");
        let group = fields
            .remove("group")
            .map(|value| value.into_u64().expect("group"));
        assert_eq!(offset % 256, 0);
        assert!(length > 0);
        assert!(row_stride > 0);
        let file_path = destination.join(&file);
        let file_len = fs::metadata(&file_path).expect("output metadata").len();
        assert!(offset + length <= file_len);
        if name == "model.layers.0.linear_attn.norm.weight" {
            assert_eq!(encoding, "bf16");
            assert_eq!(group, None);
            assert_eq!(file, "weights-0.bin");
            protected_seen = true;
            protected_range = Some((offset, length));
        }
        if name == "model.layers.0.linear_attn.in_proj_qkv.weight" {
            assert_eq!(encoding, "affine4");
            assert_eq!(group, Some(64));
            assert_eq!(shape.len(), 2);
            let columns = shape[1].as_u64().expect("columns") as usize;
            assert_eq!(row_stride, row_bytes(columns, 64, 4).expect("row") as u64);
            assert_eq!(file, "weights-0.bin");
            quantized_seen = true;
            quantized_range = Some((offset, row_stride, columns, length));
        }
        if name == "model.layers.1.ple.ple_embedding.ngram_embedding.weight" {
            assert_eq!(encoding, "affine4");
            assert_eq!(file, "ple-0.bin");
            ple_seen = true;
        }
        if name == "model.layers.1.ple.ple_embedding.layer_multipliers" {
            assert_eq!(encoding, "i64");
            assert_eq!(group, None);
            assert_eq!(file, "ple-0.bin");
            metadata_seen = true;
            metadata_range = Some((offset, length));
        }
        if name == "model.layers.0.mlp.experts.gate_up_proj" {
            assert_eq!(encoding, "affine4");
            assert_eq!(shape.len(), 3);
            assert_eq!(file, "weights-0.bin");
            expert_seen = true;
            let columns = shape[2].as_u64().expect("columns") as usize;
            expert_range = Some((offset, row_stride, columns, length));
        }
        previous_name = Some(name);
    }
    assert!(protected_seen && quantized_seen && ple_seen && metadata_seen && expert_seen);
    let (protected_offset, protected_length) = protected_range.expect("protected range");
    let weights = fs::read(destination.join("weights-0.bin")).expect("read weights");
    let protected =
        &weights[protected_offset as usize..(protected_offset + protected_length) as usize];
    let protected_values: Vec<f32> = (0..protected.len() / 2).map(tiny_bf16_value).collect();
    let mut expected_protected = vec![0_u8; protected.len()];
    pack_row(&protected_values, Encoding::Bf16, &mut expected_protected)
        .expect("pack expected protected");
    assert_eq!(protected, expected_protected.as_slice());
    let (quantized_offset, quantized_stride, quantized_columns, _) =
        quantized_range.expect("quantized range");
    let row_start = quantized_offset as usize;
    let row_end = row_start + quantized_stride as usize;
    let mut quantized_values = vec![0.0_f32; quantized_columns];
    unpack_row(
        &weights[row_start..row_end],
        quantized_columns,
        Encoding::Affine { bits: 4, group: 64 },
        &mut quantized_values,
    )
    .expect("unpack quantized row");
    let mut varied = false;
    for (column, value) in quantized_values.iter().enumerate() {
        let expected = tiny_bf16_value(column);
        assert!((*value - expected).abs() <= 0.5);
        if (*value - tiny_bf16_value(0)).abs() > 0.01 {
            varied = true;
        }
    }
    assert!(varied, "quantized row must not be constant");
    let (metadata_offset, metadata_length) = metadata_range.expect("metadata range");
    let ple = fs::read(destination.join("ple-0.bin")).expect("read ple");
    let metadata = &ple[metadata_offset as usize..(metadata_offset + metadata_length) as usize];
    let mut expected_metadata = Vec::new();
    for value in 1_u64..=3 {
        expected_metadata.extend_from_slice(&value.to_le_bytes());
    }
    assert_eq!(metadata, expected_metadata.as_slice());
    let (expert_offset, expert_stride, expert_columns, _) = expert_range.expect("expert range");
    let mut row_zero = vec![0.0_f32; expert_columns];
    let mut row_expert_one = vec![0.0_f32; expert_columns];
    let row_zero_start = expert_offset as usize;
    unpack_row(
        &weights[row_zero_start..row_zero_start + expert_stride as usize],
        expert_columns,
        Encoding::Affine { bits: 4, group: 64 },
        &mut row_zero,
    )
    .expect("unpack expert row 0");
    let expert_row = 32_u64;
    let row_one_start = expert_offset as usize + (expert_row * expert_stride) as usize;
    unpack_row(
        &weights[row_one_start..row_one_start + expert_stride as usize],
        expert_columns,
        Encoding::Affine { bits: 4, group: 64 },
        &mut row_expert_one,
    )
    .expect("unpack expert row 1");
    for column in 0..expert_columns {
        assert!(
            (row_zero[column] - tiny_bf16_value(column)).abs() <= 0.5,
            "expert row order"
        );
        let source_index = 32 * expert_columns + column;
        assert!(
            (row_expert_one[column] - tiny_bf16_value(source_index)).abs() <= 0.5,
            "expert row order"
        );
    }
    assert_ne!(row_zero, row_expert_one);
    assert!(manifest_text.contains("ple-0.safetensors"));
    assert!(manifest_text.contains("ple-1.safetensors"));

    let second = temp.path().join("artifact2");
    convert(&source, &second, Recipe::Q4).expect("second conversion");
    assert_eq!(
        fs::read(destination.join("breeze.json")).expect("first manifest"),
        fs::read(second.join("breeze.json")).expect("second manifest")
    );
    assert_eq!(
        fs::read(destination.join("weights-0.bin")).expect("first weights"),
        fs::read(second.join("weights-0.bin")).expect("second weights")
    );
    assert_eq!(
        fs::read(destination.join("ple-0.bin")).expect("first ple"),
        fs::read(second.join("ple-0.bin")).expect("second ple")
    );
}

#[test]
fn source_recipe_preserves_bf16_and_i64_tensors() {
    let temp = TempDir::new("source-recipe");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    let destination = temp.path().join("artifact");
    convert(&source, &destination, Recipe::Source).expect("convert source");
    validate(&destination).expect("validate source artifact");
    let manifest_text = fs::read_to_string(destination.join("breeze.json")).expect("manifest");
    assert!(!manifest_text.contains("affine"));
    let root = JsonValue::parse(&manifest_text)
        .expect("manifest JSON")
        .into_object()
        .expect("manifest object");
    let mut root = root;
    assert_eq!(
        root.remove("recipe")
            .and_then(JsonValue::into_string)
            .as_deref(),
        Some("source")
    );
    assert!(matches!(root.remove("lossy"), Some(JsonValue::Bool(false))));
    let tensors = take_array(&mut root, "tensors");
    let mut saw_bf16 = false;
    let mut saw_i64 = false;
    for descriptor in tensors {
        let mut fields = descriptor.into_object().expect("descriptor object");
        let encoding = take_string(&mut fields, "encoding");
        if encoding == "bf16" {
            saw_bf16 = true;
        }
        if encoding == "i64" {
            saw_i64 = true;
        }
        assert!(encoding == "bf16" || encoding == "i64");
    }
    assert!(saw_bf16 && saw_i64);
}

#[test]
fn rejects_existing_destination_and_cleans_interrupted_staging() {
    let temp = TempDir::new("errors");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    let destination = temp.path().join("existing");
    fs::create_dir(&destination).expect("existing destination");
    assert_eq!(
        convert(&source, &destination, Recipe::Q4),
        Err(ConvertError::ExistingDestination)
    );
    assert!(!has_staging_entry(temp.path()));
    assert!(
        fs::read_dir(&destination)
            .expect("existing directory")
            .next()
            .is_none()
    );

    let interrupted_source = temp.path().join("interrupted-source");
    build_tiny_model(&interrupted_source);
    fs::remove_file(interrupted_source.join("tiktoken.model")).expect("remove tokenizer");
    let interrupted_destination = temp.path().join("interrupted-out");
    assert_eq!(
        convert(&interrupted_source, &interrupted_destination, Recipe::Q4),
        Err(ConvertError::MissingTokenizerAsset(String::from(
            "tiktoken.model"
        )))
    );
    assert!(!interrupted_destination.exists());
    assert!(!has_staging_entry(temp.path()));

    let valid_destination = temp.path().join("versioned");
    convert(&source, &valid_destination, Recipe::Q4).expect("valid convert");
    let manifest_path = valid_destination.join("breeze.json");
    let manifest = fs::read_to_string(&manifest_path).expect("manifest");
    let replaced = manifest.replace("\"version\":1", "\"version\":2");
    assert_ne!(manifest, replaced);
    fs::write(&manifest_path, replaced).expect("mutate version");
    assert!(matches!(
        validate(&valid_destination),
        Err(ConvertError::InvalidManifest(_))
    ));
    fs::write(&manifest_path, manifest).expect("restore manifest");
    let weights_path = valid_destination.join("weights-0.bin");
    fs::set_permissions(&weights_path, fs::Permissions::from_mode(0o644)).expect("make writable");
    let mut weights = fs::read(&weights_path).expect("read weights");
    weights[0] ^= 0xff;
    fs::write(&weights_path, weights).expect("tamper weights");
    assert!(matches!(
        validate(&valid_destination),
        Err(ConvertError::InvalidManifest(_))
    ));
}

#[test]
fn rejects_malformed_and_overlapping_manifests() {
    let temp = TempDir::new("manifest-errors");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    let destination = temp.path().join("artifact");
    convert(&source, &destination, Recipe::Q4).expect("convert");
    let manifest_path = destination.join("breeze.json");
    let original = fs::read_to_string(&manifest_path).expect("original manifest");

    let mut pairs = manifest_pairs(&destination);
    let position = pairs
        .iter()
        .position(|(key, _)| key == "tensors")
        .expect("tensors key");
    pairs[position].1 = OrderedJson::Array(Vec::new());
    write_manifest_pairs(&destination, pairs);
    assert!(matches!(
        validate(&destination),
        Err(ConvertError::InvalidManifest(_))
    ));
    fs::write(&manifest_path, &original).expect("restore");

    let mut pairs = manifest_pairs(&destination);
    let position = pairs
        .iter()
        .position(|(key, _)| key == "tensors")
        .expect("tensors key");
    let value = core::mem::replace(&mut pairs[position].1, OrderedJson::Array(Vec::new()));
    let OrderedJson::Array(mut tensors) = value else {
        panic!("tensors array");
    };
    let first_offset = descriptor_offset(&tensors[0]);
    let OrderedJson::Object(fields) = &mut tensors[1] else {
        panic!("second descriptor");
    };
    for (key, value) in fields.iter_mut() {
        if key == "offset" {
            *value = OrderedJson::Number(String::from(first_offset.as_str()));
        }
    }
    pairs[position].1 = OrderedJson::Array(tensors);
    write_manifest_pairs(&destination, pairs);
    assert!(matches!(
        validate(&destination),
        Err(ConvertError::InvalidManifest(_))
    ));
    fs::write(&manifest_path, &original).expect("restore");

    let mut pairs = manifest_pairs(&destination);
    let position = pairs
        .iter()
        .position(|(key, _)| key == "tensors")
        .expect("tensors key");
    let value = core::mem::replace(&mut pairs[position].1, OrderedJson::Array(Vec::new()));
    let OrderedJson::Array(mut tensors) = value else {
        panic!("tensors array");
    };
    tensors.pop();
    pairs[position].1 = OrderedJson::Array(tensors);
    write_manifest_pairs(&destination, pairs);
    assert!(matches!(
        validate(&destination),
        Err(ConvertError::InvalidManifest(_))
    ));
    fs::write(&manifest_path, &original).expect("restore");

    let mut pairs = manifest_pairs(&destination);
    pairs.push((String::from("unexpected"), OrderedJson::Bool(true)));
    write_manifest_pairs(&destination, pairs);
    assert!(matches!(
        validate(&destination),
        Err(ConvertError::InvalidManifest(_))
    ));
    fs::write(&manifest_path, &original).expect("restore");

    let mut pairs = manifest_pairs(&destination);
    for (key, value) in pairs.iter_mut() {
        if key == "recipe" {
            *value = OrderedJson::String(String::from("source"));
        }
        if key == "lossy" {
            *value = OrderedJson::Bool(false);
        }
    }
    write_manifest_pairs(&destination, pairs);
    assert!(matches!(
        validate(&destination),
        Err(ConvertError::InvalidManifest(_))
    ));
    fs::write(&manifest_path, &original).expect("restore");

    let mut pairs = manifest_pairs(&destination);
    let source_position = pairs
        .iter()
        .position(|(key, _)| key == "source")
        .expect("source key");
    let source_value = core::mem::replace(
        &mut pairs[source_position].1,
        OrderedJson::Object(Vec::new()),
    );
    let OrderedJson::Object(mut source_fields) = source_value else {
        panic!("source object");
    };
    let files_position = source_fields
        .iter()
        .position(|(key, _)| key == "files")
        .expect("files key");
    let files_value = core::mem::replace(
        &mut source_fields[files_position].1,
        OrderedJson::Array(Vec::new()),
    );
    let OrderedJson::Array(mut files) = files_value else {
        panic!("files array");
    };
    files.push(OrderedJson::Object(vec![
        (
            String::from("name"),
            OrderedJson::String(String::from("unrelated.bin")),
        ),
        (
            String::from("sha256"),
            OrderedJson::String(String::from(
                "0000000000000000000000000000000000000000000000000000000000000000",
            )),
        ),
    ]));
    source_fields[files_position].1 = OrderedJson::Array(files);
    pairs[source_position].1 = OrderedJson::Object(source_fields);
    write_manifest_pairs(&destination, pairs);
    assert!(matches!(
        validate(&destination),
        Err(ConvertError::InvalidManifest(_))
    ));
    fs::write(&manifest_path, &original).expect("restore");

    let mut pairs = manifest_pairs(&destination);
    let source_position = pairs
        .iter()
        .position(|(key, _)| key == "source")
        .expect("source key");
    let source_value = core::mem::replace(
        &mut pairs[source_position].1,
        OrderedJson::Object(Vec::new()),
    );
    let OrderedJson::Object(mut source_fields) = source_value else {
        panic!("source object");
    };
    let files_position = source_fields
        .iter()
        .position(|(key, _)| key == "files")
        .expect("files key");
    let files_value = core::mem::replace(
        &mut source_fields[files_position].1,
        OrderedJson::Array(Vec::new()),
    );
    let OrderedJson::Array(files) = files_value else {
        panic!("files array");
    };
    let mut filtered = Vec::new();
    for entry in files {
        if !ordered_string_field(&entry, "name").ends_with(".safetensors") {
            filtered.push(entry);
        }
    }
    source_fields[files_position].1 = OrderedJson::Array(filtered);
    pairs[source_position].1 = OrderedJson::Object(source_fields);
    write_manifest_pairs(&destination, pairs);
    assert!(matches!(
        validate(&destination),
        Err(ConvertError::InvalidManifest(_))
    ));
    fs::write(&manifest_path, &original).expect("restore");

    fs::write(&manifest_path, vec![0_u8; 16 * 1024 * 1024 + 1]).expect("oversized manifest");
    assert!(matches!(
        validate(&destination),
        Err(ConvertError::InvalidManifest(_))
    ));
    fs::write(&manifest_path, &original).expect("restore");
    validate(&destination).expect("restored manifest validates");
}

#[test]
fn accepts_missing_optional_metadata() {
    let temp = TempDir::new("optional-metadata");
    let source = temp.path().join("source");
    build_tiny_model_with_options(&source, false);
    let destination = temp.path().join("artifact");
    convert(&source, &destination, Recipe::Q4).expect("convert without optional metadata");
    validate(&destination).expect("validate without optional metadata");
    let manifest = fs::read_to_string(destination.join("breeze.json")).expect("manifest");
    let mut root = JsonValue::parse(&manifest)
        .expect("manifest JSON")
        .into_object()
        .expect("manifest object");
    let tensors = take_array(&mut root, "tensors");
    let expected = expected_tensors(&tiny_config()).expect("expected tensors");
    let required_count = expected.iter().filter(|item| !item.is_optional()).count();
    assert_eq!(tensors.len(), required_count);
}

#[test]
fn rejects_symlink_escapes_and_accepts_subdirectory_shards() {
    let temp = TempDir::new("symlink-source");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    let outside = TempDir::new("outside-tokenizer");
    fs::write(outside.path().join("tiktoken.model"), b"tokenizer model\n")
        .expect("outside tokenizer");
    fs::remove_file(source.join("tiktoken.model")).expect("remove tokenizer");
    symlink(
        outside.path().join("tiktoken.model"),
        source.join("tiktoken.model"),
    )
    .expect("symlink tokenizer");
    let destination = temp.path().join("out");
    assert!(matches!(
        convert(&source, &destination, Recipe::Q4),
        Err(ConvertError::Path(_))
    ));
    assert!(!destination.exists());

    let temp = TempDir::new("destination-inside-source");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    fs::create_dir(source.join("nested")).expect("nested directory");
    let destination = source.join("nested/artifact");
    assert_eq!(
        convert(&source, &destination, Recipe::Q4),
        Err(ConvertError::InvalidDestination)
    );
    assert!(!destination.exists());
    assert!(!has_staging_entry(&source.join("nested")));

    let temp = TempDir::new("symlink-artifact");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    let destination = temp.path().join("artifact");
    convert(&source, &destination, Recipe::Q4).expect("convert");
    let outside = TempDir::new("outside-weights");
    let weights = fs::read(destination.join("weights-0.bin")).expect("weights");
    fs::write(outside.path().join("weights-0.bin"), weights).expect("outside weights");
    fs::remove_file(destination.join("weights-0.bin")).expect("remove weights");
    symlink(
        outside.path().join("weights-0.bin"),
        destination.join("weights-0.bin"),
    )
    .expect("symlink weights");
    assert!(matches!(validate(&destination), Err(ConvertError::Path(_))));

    let temp = TempDir::new("subdir-shards");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    fs::create_dir(source.join("shards")).expect("shards directory");
    fs::rename(
        source.join("model.safetensors"),
        source.join("shards/model.safetensors"),
    )
    .expect("move shard");
    let index_path = source.join("model.safetensors.index.json");
    let index = fs::read_to_string(&index_path).expect("index");
    let updated = index.replace("\"model.safetensors\"", "\"shards/model.safetensors\"");
    assert_ne!(index, updated);
    fs::write(&index_path, updated).expect("update index");
    let destination = temp.path().join("artifact");
    convert(&source, &destination, Recipe::Q4).expect("convert subdir shards");
    validate(&destination).expect("validate subdir shards");
    let manifest = fs::read_to_string(destination.join("breeze.json")).expect("manifest");
    assert!(manifest.contains("\"shards/model.safetensors\""));

    let temp = TempDir::new("bad-shard-name");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    fs::rename(source.join("model.safetensors"), source.join("weights.bin")).expect("rename shard");
    let index_path = source.join("model.safetensors.index.json");
    let index = fs::read_to_string(&index_path).expect("index");
    let updated = index.replace("\"model.safetensors\"", "\"weights.bin\"");
    assert_ne!(index, updated);
    fs::write(&index_path, updated).expect("update index");
    let destination = temp.path().join("artifact");
    assert!(matches!(
        convert(&source, &destination, Recipe::Q4),
        Err(ConvertError::Path(_))
    ));
    assert!(!destination.exists());
    assert!(!has_staging_entry(temp.path()));
}

#[test]
fn rejects_aliased_output_files() {
    let temp = TempDir::new("alias-outputs");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    let destination = temp.path().join("artifact");
    convert(&source, &destination, Recipe::Q4).expect("convert");
    let mut pairs = manifest_pairs(&destination);
    let position = pairs
        .iter()
        .position(|(key, _)| key == "outputs")
        .expect("outputs key");
    let value = core::mem::replace(&mut pairs[position].1, OrderedJson::Array(Vec::new()));
    let OrderedJson::Array(mut outputs) = value else {
        panic!("outputs array");
    };
    let mut weights_hash = None;
    for output in &outputs {
        if ordered_string_field(output, "name") == "weights-0.bin" {
            weights_hash = Some(ordered_string_field(output, "sha256"));
        }
    }
    let weights_hash = weights_hash.expect("weights hash");
    for output in &mut outputs {
        if ordered_string_field(output, "name") == "ple-0.bin" {
            let OrderedJson::Object(fields) = output else {
                panic!("output object");
            };
            for (key, value) in fields.iter_mut() {
                if key == "sha256" {
                    *value = OrderedJson::String(String::from(weights_hash.as_str()));
                }
            }
        }
    }
    pairs[position].1 = OrderedJson::Array(outputs);
    write_manifest_pairs(&destination, pairs);
    fs::remove_file(destination.join("ple-0.bin")).expect("remove ple");
    fs::hard_link(
        destination.join("weights-0.bin"),
        destination.join("ple-0.bin"),
    )
    .expect("hardlink ple to weights");
    assert!(matches!(
        validate(&destination),
        Err(ConvertError::InvalidManifest(_))
    ));
}

#[test]
fn converts_mixed_recipes_with_role_specific_encodings() {
    let temp = TempDir::new("mixed");
    let source = temp.path().join("source");
    build_tiny_model(&source);
    for (recipe, expert_encoding, sensitive_encoding, ple_bits) in [
        (Recipe::Mixed, "affine3", "affine6", "affine3"),
        (Recipe::MixedPle2, "affine3", "affine6", "affine2"),
        (Recipe::MixedExperts3, "affine3", "affine4", "affine4"),
        (Recipe::MixedSensitive6, "affine4", "affine6", "affine4"),
        (Recipe::MixedPle3, "affine4", "affine4", "affine3"),
        (Recipe::MixedPle2Only, "affine4", "affine4", "affine2"),
    ] {
        let name = recipe.name();
        let destination = temp.path().join(name);
        convert(&source, &destination, recipe).expect("convert mixed");
        validate(&destination).expect("validate mixed");
        let manifest_text = fs::read_to_string(destination.join("breeze.json")).expect("manifest");
        let mut root = JsonValue::parse(&manifest_text)
            .expect("manifest JSON")
            .into_object()
            .expect("manifest object");
        assert_eq!(
            root.remove("recipe")
                .and_then(JsonValue::into_string)
                .as_deref(),
            Some(name)
        );
        assert!(matches!(root.remove("lossy"), Some(JsonValue::Bool(true))));
        let tensors = take_array(&mut root, "tensors");
        let mut seen = 0_usize;
        for descriptor in tensors {
            let mut fields = descriptor.into_object().expect("descriptor");
            let tensor_name = take_string(&mut fields, "name");
            let encoding = take_string(&mut fields, "encoding");
            let _ = take_u64(&mut fields, "offset");
            let _ = take_u64(&mut fields, "length");
            let _ = take_u64(&mut fields, "row_stride");
            let _ = take_array(&mut fields, "shape");
            if tensor_name == "model.layers.0.mlp.experts.gate_up_proj" {
                assert_eq!(encoding, expert_encoding);
                seen += 1;
            }
            if tensor_name == "model.layers.0.linear_attn.in_proj_qkv.weight" {
                assert_eq!(encoding, sensitive_encoding);
                seen += 1;
            }
            if tensor_name == "model.layers.1.ple.ple_embedding.ngram_embedding.weight" {
                assert_eq!(encoding, ple_bits);
                seen += 1;
            }
            if tensor_name == "model.layers.0.linear_attn.norm.weight"
                || tensor_name == "model.layers.0.mlp.router.weight"
                || tensor_name == "model.layers.0.mlp.experts.shared_expert_gate.weight"
            {
                assert_eq!(encoding, "bf16");
            }
        }
        assert_eq!(seen, 3);
    }
}

#[test]
fn mixed_role_byte_report_tiny_fixture_matches_precision_document() {
    let expectations = expected_tensors(&tiny_config()).expect("expectations");
    let expected_groups = [
        (Recipe::Source, [7_072_u64, 17_024, 49_152, 67_584, 32_768]),
        (Recipe::Q4, [7_072, 21_024, 36_864, 50_688, 31_680]),
        (Recipe::Mixed, [7_072, 16_352, 28_672, 73_216, 31_680]),
        (Recipe::MixedPle2, [7_072, 11_680, 28_672, 73_216, 31_680]),
        (
            Recipe::MixedExperts3,
            [7_072, 21_024, 28_672, 50_688, 31_680],
        ),
        (
            Recipe::MixedSensitive6,
            [7_072, 21_024, 36_864, 73_216, 31_680],
        ),
        (Recipe::MixedPle3, [7_072, 16_352, 36_864, 50_688, 31_680]),
        (
            Recipe::MixedPle2Only,
            [7_072, 11_680, 36_864, 50_688, 31_680],
        ),
    ];
    for (recipe, expected) in expected_groups {
        let mut groups = [0_u64; 5];
        for expectation in &expectations {
            if expectation.is_optional() {
                continue;
            }
            let role = expectation.role();
            let index = if is_protected_role(role)
                || matches!(expectation.encoding(), breeze_core::tensor::Encoding::I64)
            {
                0
            } else if is_ple_matrix_role(role) {
                1
            } else if is_expert_role(role) {
                2
            } else if is_sensitive_role(role) {
                3
            } else {
                4
            };
            let report =
                role_byte_report(&recipe, role, expectation.encoding(), expectation.shape())
                    .expect("role byte report");
            groups[index] += report.bytes;
        }
        assert_eq!(groups, expected, "recipe {} per-role groups", recipe.name());
        assert_eq!(
            groups.iter().sum::<u64>(),
            expected.iter().sum::<u64>(),
            "recipe {} total",
            recipe.name()
        );
    }
}
