use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use breeze_cli::json::JsonValue;
use breeze_cli::shards::{ImportErrorKind, Shard, inspect};
use breeze_core::index::TensorRole;
use breeze_core::tensor::ByteRange;
use breeze_models::qwen4::config::{LayerType, Qwen4Config, RawQwen4Config};
use breeze_models::qwen4::weights::expected_tensors;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("breeze-{prefix}-{}-{id}", std::process::id()));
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

fn fixtures_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tiny_config_text() -> String {
    fs::read_to_string(fixtures_root().join("fixtures/tiny/config.json")).expect("read tiny config")
}

fn copy_tiny_config(dir: &Path) {
    fs::write(dir.join("config.json"), tiny_config_text()).expect("write tiny config");
}

struct Descriptor {
    name: String,
    shape: Vec<u64>,
    sha256: String,
}

fn load_descriptors() -> Vec<Descriptor> {
    let text = fs::read_to_string(fixtures_root().join("fixtures/tiny/manifest.json"))
        .expect("read tiny manifest");
    let value = JsonValue::parse(&text).expect("parse tiny manifest");
    let mut root = value.into_object().expect("manifest object");
    let Some(JsonValue::Array(tensors)) = root.remove("tensors") else {
        panic!("manifest has no tensor descriptors");
    };
    let mut descriptors = Vec::new();
    for tensor in tensors {
        let mut fields = tensor.into_object().expect("tensor descriptor");
        let name = match fields.remove("name") {
            Some(JsonValue::String(value)) => value,
            _ => panic!("tensor name"),
        };
        let dtype = match fields.remove("dtype") {
            Some(JsonValue::String(value)) => value,
            _ => panic!("tensor dtype"),
        };
        assert_eq!(dtype, "bfloat16");
        let shape = match fields.remove("shape") {
            Some(JsonValue::Array(items)) => items
                .into_iter()
                .map(|item| item.into_u64().expect("shape dimension"))
                .collect(),
            _ => panic!("tensor shape"),
        };
        let sha256 = match fields.remove("sha256") {
            Some(JsonValue::String(value)) => value,
            _ => panic!("tensor hash"),
        };
        descriptors.push(Descriptor {
            name,
            shape,
            sha256,
        });
    }
    descriptors.sort_by(|left, right| left.name.cmp(&right.name));
    descriptors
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

fn sha256_hex(data: &[u8]) -> String {
    let mut state = [
        0x6a09e667_u32,
        0xbb67ae85,
        0x3c6ef372,
        0xa54ff53a,
        0x510e527f,
        0x9b05688c,
        0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut message = Vec::with_capacity(data.len() + 72);
    message.extend_from_slice(data);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_be_bytes());
    let (chunks, _remainder) = message.as_chunks::<64>();
    for chunk in chunks {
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
    let mut hex = String::new();
    for word in state {
        write!(&mut hex, "{word:08x}").expect("format SHA-256 word");
    }
    hex
}

struct WeightRng {
    state: u64,
}

impl WeightRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
        value ^ (value >> 31)
    }
}

fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn constant_override(name: &str) -> Option<f32> {
    if name.ends_with(".linear_attn.norm.weight") || name.ends_with(".dt_bias") {
        return Some(1.0);
    }
    if name.ends_with(".hc_norm.weight")
        || name.ends_with(".q_norm.weight")
        || name.ends_with(".k_norm.weight")
        || name.ends_with(".q_layernorm.weight")
        || name.ends_with(".k_layernorm.weight")
        || name.ends_with(".norm_key.weight")
        || name.ends_with(".norm_query.weight")
        || name.ends_with(".norm_conv.weight")
    {
        return Some(0.0);
    }
    None
}

fn generate_payload(descriptor: &Descriptor, rng: &mut WeightRng) -> Vec<u8> {
    let elements = descriptor.shape.iter().fold(1_u64, |total, dimension| {
        total.checked_mul(*dimension).expect("shape product")
    });
    let count = usize::try_from(elements).expect("element count fits usize");
    let constant = constant_override(&descriptor.name);
    let mut payload = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let random = rng.next_u64();
        let unit = ((random >> 40) as f64) / ((1_u64 << 24) as f64);
        let generated = ((unit * 2.0 - 1.0) * 0.125) as f32;
        let value = constant.unwrap_or(generated);
        payload.extend_from_slice(&bf16_bits(value).to_le_bytes());
    }
    payload
}

struct GeneratedTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<u64>,
    payload: Vec<u8>,
}

fn source_name(name: &str, language_model_prefix: bool) -> String {
    if language_model_prefix && let Some(rest) = name.strip_prefix("model.") {
        return format!("model.language_model.{rest}");
    }
    String::from(name)
}

fn write_model_files(
    dir: &Path,
    config_text: &str,
    descriptors: Vec<Descriptor>,
    split_ple_parts: u64,
    extra_sections: bool,
    language_model_prefix: bool,
    include_ple_metadata: bool,
) {
    fs::write(dir.join("config.json"), config_text).expect("write config");
    let mut rng = WeightRng::new(17);
    let mut generated = Vec::new();
    for descriptor in descriptors {
        let payload = generate_payload(&descriptor, &mut rng);
        let digest = sha256_hex(&payload);
        assert_eq!(
            digest, descriptor.sha256,
            "generated payload hash mismatch for {}",
            descriptor.name
        );
        if split_ple_parts > 1
            && descriptor
                .name
                .ends_with(".ple_embedding.ngram_embedding.weight")
        {
            assert_eq!(descriptor.shape.len(), 2);
            let rows = descriptor.shape[0];
            let columns = descriptor.shape[1];
            assert_eq!(rows % split_ple_parts, 0);
            let rows_per_part = rows / split_ple_parts;
            let row_bytes = usize::try_from(columns * 2).expect("row bytes");
            for part in 0..split_ple_parts {
                let start = usize::try_from(part * rows_per_part).expect("row offset") * row_bytes;
                let end = start + usize::try_from(rows_per_part).expect("part rows") * row_bytes;
                let mut part_payload = Vec::with_capacity(end - start);
                part_payload.extend_from_slice(&payload[start..end]);
                let logical_name = source_name(&descriptor.name, language_model_prefix);
                let stem = logical_name
                    .strip_suffix(".weight")
                    .expect("embedding suffix");
                generated.push(GeneratedTensor {
                    name: format!("{stem}.shard_{part}.weight"),
                    dtype: "BF16",
                    shape: vec![rows_per_part, columns],
                    payload: part_payload,
                });
            }
        } else {
            generated.push(GeneratedTensor {
                name: source_name(&descriptor.name, language_model_prefix),
                dtype: "BF16",
                shape: descriptor.shape,
                payload,
            });
        }
    }
    if extra_sections {
        generated.push(GeneratedTensor {
            name: String::from("model.visual.test.weight"),
            dtype: "BF16",
            shape: vec![2],
            payload: vec![0_u8; 4],
        });
        generated.push(GeneratedTensor {
            name: String::from("mtp.test.weight"),
            dtype: "BF16",
            shape: vec![2],
            payload: vec![0_u8; 4],
        });
    }
    if include_ple_metadata {
        for (suffix, shape, payload_length) in [
            ("layer_multipliers", vec![3_u64], 3_usize * 8),
            ("ngram_heads_offsets", vec![4_u64], 4_usize * 8),
            ("ngram_heads_vocab_sizes", vec![4_u64], 4_usize * 8),
        ] {
            generated.push(GeneratedTensor {
                name: source_name(
                    &format!("model.layers.1.ple.ple_embedding.{suffix}"),
                    language_model_prefix,
                ),
                dtype: "I64",
                shape,
                payload: vec![0_u8; payload_length],
            });
        }
    }
    let mut shard_tensors: BTreeMap<String, Vec<GeneratedTensor>> = BTreeMap::new();
    for tensor in generated {
        let shard_name = if tensor.name.contains(".mlp.experts.") {
            "experts.safetensors"
        } else if tensor.name.contains(".shard_0.") {
            "ple-0.safetensors"
        } else if tensor.name.contains(".shard_1.") {
            "ple-1.safetensors"
        } else if tensor.name.contains(".ple.") {
            "ple.safetensors"
        } else {
            "base.safetensors"
        };
        if let Some(tensors) = shard_tensors.get_mut(shard_name) {
            tensors.push(tensor);
        } else {
            shard_tensors.insert(String::from(shard_name), vec![tensor]);
        }
    }
    let mut weight_map = BTreeMap::new();
    let mut total_size = 0_u64;
    for (shard_name, tensors) in shard_tensors {
        let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
        let mut payload = Vec::new();
        let mut offset = 0_u64;
        for tensor in tensors {
            let length = tensor.payload.len() as u64;
            let mut shape_text = String::new();
            for (index, dimension) in tensor.shape.iter().enumerate() {
                if index > 0 {
                    shape_text.push(',');
                }
                write!(&mut shape_text, "{dimension}").expect("format shape");
            }
            write!(
                &mut header,
                ",\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                tensor.name,
                tensor.dtype,
                shape_text,
                offset,
                offset + length
            )
            .expect("format header");
            weight_map.insert(tensor.name, String::from(shard_name.as_str()));
            payload.extend_from_slice(&tensor.payload);
            offset += length;
        }
        header.push('}');
        let header_bytes = header.as_bytes();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(header_bytes);
        file_bytes.extend_from_slice(&payload);
        fs::write(dir.join(&shard_name), file_bytes).expect("write shard");
        total_size += offset;
    }
    let mut index = String::from("{\"metadata\":{\"total_size\":");
    write!(&mut index, "{total_size}").expect("format total size");
    index.push_str("},\"weight_map\":{");
    for (position, (name, shard)) in weight_map.iter().enumerate() {
        if position > 0 {
            index.push(',');
        }
        write!(&mut index, "\"{name}\":\"{shard}\"").expect("format weight map");
    }
    index.push_str("}}");
    fs::write(dir.join("model.safetensors.index.json"), index).expect("write index");
}

fn write_minimal_shard(path: &Path, header: &str, payload: &[u8]) {
    let header_bytes = header.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header_bytes);
    file_bytes.extend_from_slice(payload);
    fs::write(path, file_bytes).expect("write minimal shard");
}

fn write_text(path: &Path, text: &str) {
    fs::write(path, text).expect("write text file");
}

fn assert_shard_header_error(
    prefix: &str,
    header: &str,
    payload: &[u8],
    expected: &ImportErrorKind,
) {
    let directory = TempDir::new(prefix);
    copy_tiny_config(directory.path());
    write_minimal_shard(&directory.path().join("shard.safetensors"), header, payload);
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard.safetensors"}}"#,
    );
    let error = inspect(directory.path()).expect_err("invalid header must fail");
    assert_eq!(error.kind(), expected);
}

fn read_tensor_payload(
    model_dir: &Path,
    index: &breeze_models::qwen4::weights::ValidatedIndex,
    tensor: &breeze_models::qwen4::weights::ValidatedTensor,
) -> Vec<u8> {
    let total = usize::try_from(
        tensor
            .shape()
            .byte_len(tensor.encoding())
            .expect("logical byte length"),
    )
    .expect("byte length fits usize");
    let mut result = Vec::with_capacity(total);
    for slice in tensor.slices() {
        let shard_name =
            index.shards()[usize::try_from(slice.shard_index()).expect("shard index")].name();
        let shard = Shard::open(&model_dir.join(shard_name)).expect("open shard");
        let length = usize::try_from(slice.range().len()).expect("slice length");
        let mut buffer = vec![0_u8; length];
        shard
            .read_into(
                ByteRange::new(slice.range().offset(), slice.range().len()).expect("slice range"),
                &mut buffer,
            )
            .expect("read slice");
        result.extend_from_slice(&buffer);
    }
    result
}

#[test]
fn acceptance_example_rejects_truncated_shard() {
    let directory = TempDir::new("truncated");
    write_model_files(
        directory.path(),
        &tiny_config_text(),
        load_descriptors(),
        1,
        false,
        false,
        false,
    );
    let shard_path = directory.path().join("experts.safetensors");
    let length = fs::metadata(&shard_path).expect("shard metadata").len();
    OpenOptions::new()
        .write(true)
        .open(&shard_path)
        .expect("open shard for truncation")
        .set_len(length - 1)
        .expect("truncate shard");
    assert!(inspect(directory.path()).is_err());
}

#[test]
fn loads_complete_tiny_index_and_compares_names_shapes_hashes() {
    let directory = TempDir::new("tiny-valid");
    let config = tiny_config_text().replace("\"split_ngram_parts\": 1", "\"split_ngram_parts\": 2");
    assert_ne!(config, tiny_config_text());
    write_model_files(
        directory.path(),
        &config,
        load_descriptors(),
        2,
        true,
        true,
        true,
    );
    let index = inspect(directory.path()).expect("inspect tiny model");
    let descriptors = load_descriptors();
    assert_eq!(index.tensors().len(), descriptors.len());
    assert_eq!(index.metadata().len(), 3);
    assert!(index.metadata().iter().all(|tensor| {
        tensor.encoding().dtype_name() == "I64"
            && tensor.slices()[0]
                .source_name()
                .starts_with("model.language_model.")
    }));
    assert!(index.metadata().iter().any(|tensor| {
        matches!(tensor.role(), TensorRole::PleLayerMultipliers) && tensor.shape().dims() == [3]
    }));
    assert_eq!(index.vision().tensor_count(), 1);
    assert_eq!(index.vision().total_bytes(), 4);
    assert_eq!(index.draft().tensor_count(), 1);
    assert_eq!(index.draft().total_bytes(), 4);
    assert_eq!(index.shards().len(), 5);
    assert!(matches!(
        &index.config().layer_types()[3],
        LayerType::IndexedAttention
    ));
    assert_eq!(index.config().ple_layer_indices(), &[1]);
    for (tensor, descriptor) in index.tensors().iter().zip(&descriptors) {
        assert_eq!(tensor.logical_name(), descriptor.name);
        assert_eq!(tensor.shape().dims(), descriptor.shape.as_slice());
        let payload = read_tensor_payload(directory.path(), &index, tensor);
        assert_eq!(sha256_hex(&payload), descriptor.sha256);
    }
    let embedding = index
        .tensor_by_role(&TensorRole::EmbedTokens, None)
        .expect("embedding tensor");
    assert_eq!(embedding.shape().dims(), [64, 32]);
    let ple = index
        .tensor_by_name("model.layers.1.ple.ple_embedding.ngram_embedding.weight")
        .expect("PLE embedding");
    assert_eq!(ple.shape().dims(), [424, 8]);
    assert_eq!(ple.slices().len(), 2);
    for (part, slice) in ple.slices().iter().enumerate() {
        assert_eq!(slice.shape().dims(), [212, 8]);
        assert_eq!(
            index.shards()[slice.shard_index() as usize].name(),
            if part == 0 {
                "ple-0.safetensors"
            } else {
                "ple-1.safetensors"
            }
        );
        assert!(slice.source_name().starts_with("model.language_model."));
        assert!(
            slice
                .source_name()
                .ends_with(&format!(".shard_{part}.weight"))
        );
    }
    let expert = index
        .tensor_by_name("model.layers.0.mlp.experts.gate_up_proj")
        .expect("expert tensor");
    assert_eq!(expert.shape().dims(), [4, 32, 32]);
    assert_eq!(
        index.shards()[expert.slices()[0].shard_index() as usize].name(),
        "experts.safetensors"
    );
    assert_eq!(
        index
            .tensor_by_name("model.layers.0.mlp.experts.down_proj")
            .expect("expert down")
            .shape()
            .dims(),
        [4, 32, 16]
    );
    let mut source_keys = BTreeMap::new();
    for tensor in index.tensors() {
        source_keys.insert(tensor.logical_name(), tensor.slices().len());
    }
    assert_eq!(
        source_keys.get("model.layers.1.ple.ple_embedding.ngram_embedding.weight"),
        Some(&2)
    );
}

#[test]
fn rejects_overlapping_shard_ranges() {
    let directory = TempDir::new("overlap");
    copy_tiny_config(directory.path());
    let header = r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
    write_minimal_shard(
        &directory.path().join("shard.safetensors"),
        header,
        &[0_u8; 4],
    );
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard.safetensors","b":"shard.safetensors"}}"#,
    );
    let error = inspect(directory.path()).expect_err("overlap must fail");
    assert_eq!(error.kind(), &ImportErrorKind::Overlap);
}

#[test]
fn rejects_duplicate_index_keys() {
    let directory = TempDir::new("duplicate");
    copy_tiny_config(directory.path());
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard.safetensors","a":"shard.safetensors"}}"#,
    );
    let error = inspect(directory.path()).expect_err("duplicate keys must fail");
    assert_eq!(error.kind(), &ImportErrorKind::Json);
}

#[test]
fn rejects_aliasing_shard_paths() {
    let directory = TempDir::new("alias");
    copy_tiny_config(directory.path());
    let header = r#"{"b":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
    write_minimal_shard(
        &directory.path().join("shard.safetensors"),
        header,
        &[0_u8; 4],
    );
    symlink(
        directory.path().join("shard.safetensors"),
        directory.path().join("alias.safetensors"),
    )
    .expect("create alias symlink");
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard.safetensors","b":"alias.safetensors"}}"#,
    );
    let error = inspect(directory.path()).expect_err("aliased shard must fail");
    assert_eq!(error.kind(), &ImportErrorKind::Path);
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"../outside.safetensors"}}"#,
    );
    let escape = inspect(directory.path()).expect_err("escaping shard must fail");
    assert_eq!(escape.kind(), &ImportErrorKind::Path);
    for shard in ["./shard.safetensors", "sub//shard.safetensors"] {
        write_text(
            &directory.path().join("model.safetensors.index.json"),
            &format!(r#"{{"weight_map":{{"a":"{shard}"}}}}"#),
        );
        let error = inspect(directory.path()).expect_err("non-normalized shard path must fail");
        assert_eq!(error.kind(), &ImportErrorKind::Path);
    }

    let outside = TempDir::new("alias-outside");
    write_minimal_shard(
        &outside.path().join("shard.safetensors"),
        header,
        &[0_u8; 4],
    );
    let directory = TempDir::new("alias-symlink");
    copy_tiny_config(directory.path());
    symlink(
        outside.path().join("shard.safetensors"),
        directory.path().join("link.safetensors"),
    )
    .expect("create escaping symlink");
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"link.safetensors"}}"#,
    );
    let symlink_escape = inspect(directory.path()).expect_err("symlink escape must fail");
    assert_eq!(symlink_escape.kind(), &ImportErrorKind::Path);

    let directory = TempDir::new("alias-hardlink");
    copy_tiny_config(directory.path());
    let shard_path = directory.path().join("shard.safetensors");
    write_minimal_shard(&shard_path, header, &[0_u8; 4]);
    fs::hard_link(&shard_path, directory.path().join("alias.safetensors"))
        .expect("create hard link");
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard.safetensors","b":"alias.safetensors"}}"#,
    );
    let hard_link = inspect(directory.path()).expect_err("hard-linked shard must fail");
    assert_eq!(hard_link.kind(), &ImportErrorKind::Path);
}

#[test]
fn rejects_invalid_header_fields_and_index_mismatches() {
    assert_shard_header_error(
        "bad-dtype",
        r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        &[0_u8; 8],
        &ImportErrorKind::UnsupportedEncoding,
    );
    assert_shard_header_error(
        "reversed-offsets",
        r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[4,0]}}"#,
        &[0_u8; 4],
        &ImportErrorKind::Range,
    );
    assert_shard_header_error(
        "bad-offsets-arity",
        r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,2,4]}}"#,
        &[0_u8; 4],
        &ImportErrorKind::Header,
    );
    assert_shard_header_error(
        "byte-length",
        r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,8]}}"#,
        &[0_u8; 8],
        &ImportErrorKind::Shape,
    );

    let directory = TempDir::new("header-index-mismatch");
    copy_tiny_config(directory.path());
    write_minimal_shard(
        &directory.path().join("shard.safetensors"),
        r#"{"b":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#,
        &[0_u8; 4],
    );
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard.safetensors"}}"#,
    );
    let mismatch = inspect(directory.path()).expect_err("header/index mismatch must fail");
    assert_eq!(mismatch.kind(), &ImportErrorKind::Header);

    let directory = TempDir::new("expect-dtype");
    copy_tiny_config(directory.path());
    write_minimal_shard(
        &directory.path().join("shard.safetensors"),
        r#"{"model.embed_tokens.weight":{"dtype":"I64","shape":[64,32],"data_offsets":[0,16384]}}"#,
        &vec![0_u8; 16_384],
    );
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"shard.safetensors"}}"#,
    );
    let dtype = inspect(directory.path()).expect_err("dtype mismatch must fail");
    assert_eq!(dtype.kind(), &ImportErrorKind::UnsupportedEncoding);

    let directory = TempDir::new("expect-shape");
    copy_tiny_config(directory.path());
    write_minimal_shard(
        &directory.path().join("shard.safetensors"),
        r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[64,31],"data_offsets":[0,3968]}}"#,
        &vec![0_u8; 3_968],
    );
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"shard.safetensors"}}"#,
    );
    let shape = inspect(directory.path()).expect_err("shape mismatch must fail");
    assert_eq!(shape.kind(), &ImportErrorKind::Shape);

    let directory = TempDir::new("unexpected-text");
    copy_tiny_config(directory.path());
    write_minimal_shard(
        &directory.path().join("shard.safetensors"),
        r#"{"model.bogus.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"model.embed_tokens.weight":{"dtype":"BF16","shape":[64,32],"data_offsets":[4,4100]}}"#,
        &vec![0_u8; 4_100],
    );
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.bogus.weight":"shard.safetensors","model.embed_tokens.weight":"shard.safetensors"}}"#,
    );
    let unexpected = inspect(directory.path()).expect_err("unexpected tensor must fail");
    assert_eq!(unexpected.kind(), &ImportErrorKind::UnexpectedTensor);
}

#[test]
fn rejects_invalid_ple_ids_and_tied_embeddings() {
    let original = tiny_config_text();
    let target = "\"ple_layer_ids\": [\n      2\n    ]";
    assert!(original.contains(target));
    for replacement in ["[0]", "[5]", "[4]"] {
        let directory = TempDir::new("bad-ple");
        let config = original.replace(target, &format!("\"ple_layer_ids\": {}", replacement));
        write_text(&directory.path().join("config.json"), &config);
        let error = inspect(directory.path()).expect_err("bad PLE id must fail");
        assert_eq!(error.kind(), &ImportErrorKind::Config);
    }
    let directory = TempDir::new("tied-text");
    let config = original.replacen(
        "\"tie_word_embeddings\": false",
        "\"tie_word_embeddings\": true",
        1,
    );
    write_text(&directory.path().join("config.json"), &config);
    let error = inspect(directory.path()).expect_err("tied text config must fail");
    assert_eq!(error.kind(), &ImportErrorKind::Config);
}

#[test]
fn rejects_duplicate_logical_tensors() {
    let directory = TempDir::new("duplicate-logical");
    copy_tiny_config(directory.path());
    let header = r#"{"lm_head.weight":{"dtype":"BF16","shape":[64,32],"data_offsets":[0,4096]},"model.embed_tokens.weight":{"dtype":"BF16","shape":[64,32],"data_offsets":[4096,8192]},"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[64,32],"data_offsets":[8192,12288]}}"#;
    write_minimal_shard(
        &directory.path().join("shard.safetensors"),
        header,
        &vec![0_u8; 12_288],
    );
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"lm_head.weight":"shard.safetensors","model.embed_tokens.weight":"shard.safetensors","model.language_model.embed_tokens.weight":"shard.safetensors"}}"#,
    );
    let error = inspect(directory.path()).expect_err("duplicate logical tensor must fail");
    assert_eq!(error.kind(), &ImportErrorKind::DuplicateTensor);
}

#[test]
fn rejects_non_normalized_source_keys_and_non_regular_shards() {
    for (prefix, source) in [
        ("lm-head-prefix", "model.lm_head.weight"),
        ("bare-embedding", "embed_tokens.weight"),
        ("non-ple-shard", "model.embed_tokens.shard_0.weight"),
    ] {
        let directory = TempDir::new(prefix);
        copy_tiny_config(directory.path());
        let header =
            format!(r#"{{"{source}":{{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}}}"#);
        write_minimal_shard(
            &directory.path().join("shard.safetensors"),
            &header,
            &[0_u8; 4],
        );
        let index = format!(r#"{{"weight_map":{{"{source}":"shard.safetensors"}}}}"#);
        write_text(
            &directory.path().join("model.safetensors.index.json"),
            &index,
        );
        let error = inspect(directory.path()).expect_err("non-normalized key must fail");
        assert_eq!(error.kind(), &ImportErrorKind::UnexpectedTensor);
    }

    let directory = TempDir::new("directory-shard");
    copy_tiny_config(directory.path());
    fs::create_dir(directory.path().join("shard.safetensors")).expect("create directory shard");
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard.safetensors"}}"#,
    );
    let error = inspect(directory.path()).expect_err("directory shard must fail");
    assert_eq!(error.kind(), &ImportErrorKind::Path);

    let outside = TempDir::new("config-outside");
    write_text(&outside.path().join("config.json"), &tiny_config_text());
    let directory = TempDir::new("config-symlink");
    symlink(
        outside.path().join("config.json"),
        directory.path().join("config.json"),
    )
    .expect("create config symlink");
    let error = inspect(directory.path()).expect_err("config symlink escape must fail");
    assert_eq!(error.kind(), &ImportErrorKind::Path);
}

#[test]
fn rejects_missing_required_tensor() {
    let directory = TempDir::new("missing");
    let mut descriptors = load_descriptors();
    descriptors.pop().expect("last descriptor");
    write_model_files(
        directory.path(),
        &tiny_config_text(),
        descriptors,
        1,
        false,
        false,
        false,
    );
    let error = inspect(directory.path()).expect_err("missing tensor must fail");
    assert_eq!(error.kind(), &ImportErrorKind::MissingTensor);
}

#[test]
fn rejects_bad_layer_types() {
    let directory = TempDir::new("bad-layer");
    let config = tiny_config_text().replace("\"full_attention\"", "\"sliding_attention\"");
    write_text(&directory.path().join("config.json"), &config);
    let error = inspect(directory.path()).expect_err("bad layer type must fail");
    assert_eq!(error.kind(), &ImportErrorKind::Config);
}

#[test]
fn rejects_overflow_dimensions() {
    let directory = TempDir::new("overflow");
    copy_tiny_config(directory.path());
    let header = r#"{"a":{"dtype":"BF16","shape":[18446744073709551615,2],"data_offsets":[0,4]}}"#;
    write_minimal_shard(
        &directory.path().join("shard.safetensors"),
        header,
        &[0_u8; 4],
    );
    write_text(
        &directory.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard.safetensors"}}"#,
    );
    let error = inspect(directory.path()).expect_err("overflow must fail");
    assert_eq!(error.kind(), &ImportErrorKind::Shape);
}

#[test]
fn rejects_early_eof_without_exposing_stale_bytes() {
    let directory = TempDir::new("read-eof");
    write_model_files(
        directory.path(),
        &tiny_config_text(),
        load_descriptors(),
        1,
        false,
        false,
        false,
    );
    let index = inspect(directory.path()).expect("inspect model");
    let tensor = index
        .tensor_by_name("model.embed_tokens.weight")
        .expect("embedding tensor");
    let slice = &tensor.slices()[0];
    let shard_name = index.shards()[slice.shard_index() as usize].name();
    let shard_path = directory.path().join(shard_name);
    let shard = Shard::open(&shard_path).expect("open shard");
    OpenOptions::new()
        .write(true)
        .open(&shard_path)
        .expect("open for truncation")
        .set_len(0)
        .expect("truncate shard");
    let length = usize::try_from(slice.range().len()).expect("slice length");
    let mut buffer = vec![0xAA_u8; length];
    let error = shard
        .read_into(
            ByteRange::new(slice.range().offset(), slice.range().len()).expect("slice range"),
            &mut buffer,
        )
        .expect_err("short read must fail");
    assert!(
        matches!(
            error.kind(),
            ImportErrorKind::ShortRead | ImportErrorKind::Truncated
        ),
        "unexpected error kind: {:?}",
        error.kind()
    );
    assert!(buffer.iter().all(|byte| *byte == 0));
}

#[test]
fn inventories_full_model_metadata_without_model_buffers() {
    let mut layer_types = Vec::new();
    for layer in 0..40 {
        layer_types.push(String::from(if (layer + 1) % 4 == 0 {
            "full_attention"
        } else {
            "linear_attention"
        }));
    }
    let raw = RawQwen4Config {
        architectures: vec![String::from("Qwen4MoeForConditionalGeneration")],
        outer_model_type: String::from("qwen4_moe"),
        text_model_type: String::from("qwen4_moe_text"),
        dtype: String::from("bfloat16"),
        tie_word_embeddings: false,
        vocab_size: 248320,
        hidden_size: 2048,
        hc_count: 4,
        hc_lowrank: 256,
        num_hidden_layers: 40,
        layer_types,
        head_dim: 256,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        linear_num_key_heads: 16,
        linear_num_value_heads: 32,
        linear_key_head_dim: 128,
        linear_value_head_dim: 128,
        linear_conv_kernel_dim: 4,
        num_experts: 256,
        num_experts_per_tok: 8,
        moe_intermediate_size: 512,
        shared_expert_intermediate_size: 512,
        indexer_n_heads: 4,
        indexer_kv_heads: 1,
        indexer_head_dim: 128,
        indexer_budget: 2048,
        indexer_compress_ratio: 4,
        ple_layer_ids: vec![2],
        ple_embed_dim: 2048,
        ple_conv_kernel_size: 4,
        ngram_size: 3,
        heads_per_ngram: 8,
        ngram_vocab_size_base: 10_000_000,
        make_ngram_vocab_size_divisible_by: 512,
        split_ngram_parts: 128,
    };
    let config = Qwen4Config::new(raw).expect("production config");
    let plan = expected_tensors(&config).expect("production metadata plan");
    let required = plan.iter().filter(|item| !item.is_optional()).count();
    let metadata = plan.iter().filter(|item| item.is_optional()).count();
    assert_eq!(required, 972);
    assert_eq!(metadata, 3);
    let mut total_bytes = 0_u64;
    for item in &plan {
        total_bytes = total_bytes
            .checked_add(
                item.shape()
                    .byte_len(item.encoding())
                    .expect("tensor byte length"),
            )
            .expect("total metadata bytes");
    }
    assert!(total_bytes > 100_000_000_000);
    let ple = plan
        .iter()
        .find(|item| item.is_ple_ngram())
        .expect("PLE embedding plan");
    assert_eq!(ple.shape().dims(), [160_003_584, 128]);
    assert_eq!(ple.slice_count(), 128);
    assert_eq!(ple.slice_shape().dims(), [1_250_028, 128]);
    let expert = plan
        .iter()
        .find(|item| item.layer() == Some(0) && matches!(item.role(), TensorRole::ExpertGateUp))
        .expect("expert plan");
    assert_eq!(expert.shape().dims(), [256, 1024, 2048]);
}
