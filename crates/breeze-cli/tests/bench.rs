use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::Ordering;

use breeze_cli::bench::run_command_with_hardware;
use breeze_cli::json::JsonValue;
use breeze_core::budget::{Bytes, Chip, Hardware};

static TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("breeze-run-{prefix}-{}-{id}", std::process::id()));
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

fn fallback_hardware() -> Hardware {
    Hardware {
        physical_ram: Bytes::gib(32),
        chip: Chip::M2Pro,
        gpu_cores: None,
        unified_memory: true,
        metal_device: true,
        working_set_limit: None,
        max_buffer_bytes: None,
        max_binding_bytes: None,
    }
}

struct Descriptor {
    name: String,
    shape: Vec<u64>,
}

fn fixture_manifest() -> (PathBuf, JsonValue) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = fs::read_to_string(root.join("fixtures/tiny/manifest.json"))
        .expect("read fixture manifest");
    (
        root,
        JsonValue::parse(&text).expect("parse fixture manifest"),
    )
}

fn manifest_descriptors(manifest: &JsonValue) -> Vec<Descriptor> {
    let mut descriptors = manifest
        .as_object()
        .expect("manifest object")
        .get("tensors")
        .and_then(JsonValue::as_array)
        .expect("tensor list")
        .iter()
        .map(|tensor| {
            let fields = tensor.as_object().expect("tensor descriptor");
            let name = fields
                .get("name")
                .and_then(JsonValue::as_str)
                .expect("tensor name")
                .to_string();
            let shape = fields
                .get("shape")
                .and_then(JsonValue::as_array)
                .expect("tensor shape")
                .iter()
                .map(|value| value.as_u64().expect("shape dimension"))
                .collect();
            Descriptor { name, shape }
        })
        .collect::<Vec<_>>();
    descriptors.sort_by(|left, right| left.name.cmp(&right.name));
    descriptors
}

fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn constant_payload(_name: &str, shape: &[u64], value: f32) -> Vec<u8> {
    let mut elements = 1_usize;
    for dimension in shape {
        elements *= usize::try_from(*dimension).expect("dimension fits usize");
    }
    let bits = bf16_bits(value);
    let bytes = bits.to_le_bytes();
    let mut payload = Vec::with_capacity(elements * 2);
    for _ in 0..elements {
        payload.extend_from_slice(&bytes);
    }
    payload
}

fn write_source_artifact(directory: &Path, config_text: &str, tensors: &[(Descriptor, Vec<u8>)]) {
    fs::create_dir_all(directory).expect("create source directory");
    fs::write(directory.join("config.json"), config_text).expect("write config");
    fs::write(directory.join("tiktoken.model"), b"fixture tokenizer\n").expect("tokenizer");
    fs::write(directory.join("tokenizer_config.json"), b"{}").expect("tokenizer config");
    fs::write(directory.join("generation_config.json"), b"{}").expect("generation config");
    fs::write(directory.join("encoding_qwen4.py"), b"# fixture\n").expect("encoding script");
    let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut payload = Vec::new();
    let mut offset = 0_u64;
    let mut weight_map = BTreeMap::new();
    for (descriptor, tensor_payload) in tensors {
        let length = tensor_payload.len() as u64;
        let mut shape_text = String::new();
        for (index, dimension) in descriptor.shape.iter().enumerate() {
            if index > 0 {
                shape_text.push(',');
            }
            write!(&mut shape_text, "{dimension}").expect("format shape");
        }
        write!(
            &mut header,
            ",\"{}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            descriptor.name,
            shape_text,
            offset,
            offset + length
        )
        .expect("format header");
        weight_map.insert(
            String::from(descriptor.name.as_str()),
            String::from("model.safetensors"),
        );
        payload.extend_from_slice(tensor_payload);
        offset += length;
    }
    header.push('}');
    let header_bytes = header.as_bytes();
    let mut shard = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    shard.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    shard.extend_from_slice(header_bytes);
    shard.extend_from_slice(&payload);
    fs::write(directory.join("model.safetensors"), shard).expect("write shard");
    let mut index = String::from("{\"metadata\":{\"total_size\":");
    write!(&mut index, "{offset}").expect("format total_size");
    index.push_str("},\"weight_map\":{");
    for (position, (name, shard_name)) in weight_map.iter().enumerate() {
        if position > 0 {
            index.push(',');
        }
        write!(&mut index, "\"{name}\":\"{shard_name}\"").expect("format weight map");
    }
    index.push_str("}}");
    fs::write(directory.join("model.safetensors.index.json"), index).expect("write index");
}

fn build_text_source(root: &Path, manifest: &JsonValue, stop_token: Option<u32>) -> TempDir {
    let temp = TempDir::new("text");
    let config_text = fs::read_to_string(root.join("fixtures/tiny/config.json"))
        .expect("read fixture config")
        .replace("\"vocab_size\": 64", "\"vocab_size\": 250000");
    let descriptors = manifest_descriptors(manifest);
    let mut tensors = Vec::with_capacity(descriptors.len());
    for mut descriptor in descriptors {
        if descriptor.name == "model.embed_tokens.weight" || descriptor.name == "lm_head.weight" {
            descriptor.shape = vec![250000, 32];
        }
        let payload = if descriptor.name == "model.embed_tokens.weight" {
            constant_payload(&descriptor.name, &descriptor.shape, 1.0)
        } else if descriptor.name == "lm_head.weight" {
            let mut payload = constant_payload(&descriptor.name, &descriptor.shape, 0.0);
            let row = stop_token.unwrap_or(32) as usize;
            let row_bytes = 32 * 2;
            let start = row * row_bytes;
            for (offset, byte) in payload.iter_mut().skip(start).take(row_bytes).enumerate() {
                *byte = if offset.is_multiple_of(2) { 0x80 } else { 0x3f };
            }
            let padded_start = 249_000_usize * row_bytes;
            let bits = bf16_bits(100.0).to_le_bytes();
            for (offset, byte) in payload
                .iter_mut()
                .skip(padded_start)
                .take(row_bytes)
                .enumerate()
            {
                *byte = bits[offset % 2];
            }
            payload
        } else {
            constant_payload(&descriptor.name, &descriptor.shape, 0.0)
        };
        tensors.push((descriptor, payload));
    }
    write_source_artifact(temp.path(), &config_text, &tensors);
    temp
}

fn run_bench(arguments: &[String]) -> (u8, String, String) {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = run_command_with_hardware(arguments, &fallback_hardware(), &mut stdout, &mut stderr);
    (
        code,
        String::from_utf8(stdout).expect("utf8 stdout"),
        String::from_utf8(stderr).expect("utf8 stderr"),
    )
}

fn string_array(values: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        out.push(String::from(value.as_str()));
    }
    out
}

fn number(value: &JsonValue) -> Option<f64> {
    match value {
        JsonValue::Number(text) => text.parse::<f64>().ok(),
        _ => None,
    }
}

fn field<'a>(value: &'a JsonValue, name: &str) -> &'a JsonValue {
    value
        .as_object()
        .expect("object")
        .get(name)
        .unwrap_or_else(|| panic!("missing field {name}"))
}

#[test]
fn bench_emits_versioned_jsonl_and_one_token_output() {
    let (root, manifest) = fixture_manifest();
    let source = build_text_source(&root, &manifest, None);
    let path = source.path().to_str().expect("path");
    let arguments = string_array(&[
        String::from(path),
        String::from("--prompt-len"),
        String::from("2"),
        String::from("--gen-len"),
        String::from("2"),
        String::from("--context"),
        String::from("64"),
        String::from("--runs"),
        String::from("2"),
        String::from("--json"),
    ]);
    let (code, stdout, stderr) = run_bench(&arguments);
    assert_eq!(code, 0, "stderr={stderr}");
    assert!(stderr.is_empty());
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2);
    let mut ends = Vec::new();
    let mut starts = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let record = JsonValue::parse(line).expect("jsonl record");
        assert_eq!(field(&record, "schema_version").as_u64(), Some(1));
        assert_eq!(field(&record, "engine").as_str(), Some("breeze"));
        assert_eq!(field(&record, "block").as_u64(), Some(0));
        assert_eq!(field(&record, "repetition").as_u64(), Some(index as u64));
        assert_eq!(field(&record, "status").as_str(), Some("completed"));
        assert!(
            field(&record, "manifest_hash")
                .as_str()
                .is_some_and(|value| value.starts_with("fnv1a64:"))
        );
        let timestamps = field(&record, "timestamps_ns");
        let start = field(timestamps, "start").as_u64().expect("start");
        starts.push(start);
        let prefill_end = field(timestamps, "prefill_end")
            .as_u64()
            .expect("prefill_end");
        let first_token = field(timestamps, "first_token")
            .as_u64()
            .expect("first_token");
        let end = field(timestamps, "end").as_u64().expect("end");
        ends.push(end);
        assert!(start <= prefill_end && prefill_end <= first_token && first_token <= end);
        let tokens = field(timestamps, "tokens").as_array().expect("tokens");
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens[0].as_u64(), Some(first_token));
        let counts = field(&record, "counts");
        assert_eq!(field(counts, "prompt_tokens").as_u64(), Some(2));
        assert_eq!(field(counts, "prefill_tokens").as_u64(), Some(2));
        assert_eq!(field(counts, "committed_tokens").as_u64(), Some(2));
        assert_eq!(field(counts, "decode_tokens").as_u64(), Some(2));
        assert_eq!(field(counts, "requested_tokens").as_u64(), Some(2));
        assert_eq!(field(counts, "stop_reason").as_str(), Some("length"));
        assert_eq!(field(counts, "cancelled").as_bool(), Some(false));
        let rates = field(&record, "rates");
        assert_eq!(field(rates, "ttft_ns").as_u64(), Some(first_token - start));
        assert!(number(field(rates, "prefill_tokens_per_second")).is_some());
        if number(field(rates, "decode_tokens_per_second")).is_none() {
            assert!(
                field(rates, "decode_rate_reason")
                    .as_str()
                    .is_some_and(|value| !value.is_empty())
            );
        }
        let memory = field(&record, "memory");
        assert!(field(memory, "source").as_str().is_some());
        assert!(
            memory
                .as_object()
                .expect("memory")
                .contains_key("peak_bytes")
        );
        if field(memory, "peak_bytes").as_u64().is_none() {
            assert!(
                field(memory, "reason")
                    .as_str()
                    .is_some_and(|value| !value.is_empty())
            );
        }
        let device = field(&record, "device");
        assert_eq!(field(device, "chip").as_str(), Some("M2Pro"));
        assert_eq!(field(device, "unified_memory").as_bool(), Some(true));
        let artifact = field(&record, "artifact");
        assert_eq!(field(artifact, "kind").as_str(), Some("source"));
        assert_eq!(field(artifact, "recipe").as_str(), Some("source"));
        assert_eq!(field(artifact, "lossy").as_bool(), Some(false));
        for name in ["cache", "draft"] {
            let counters = field(&record, name);
            assert!(
                counters.as_object().expect("counters").contains_key("hits")
                    || counters
                        .as_object()
                        .expect("counters")
                        .contains_key("proposed")
            );
        }
        assert!(field(&record, "meter_trace_id").as_str().is_none());
        assert!(field(&record, "power_watts").as_u64().is_none());
        assert!(field(&record, "energy_joules").as_u64().is_none());
        assert!(
            field(&record, "measurement_reason")
                .as_str()
                .is_some_and(|value| !value.is_empty())
        );
        assert_eq!(
            field(&record, "errors").as_array().expect("errors").len(),
            0
        );
        assert!(
            field(&record, "machine")
                .as_str()
                .is_some_and(|value| value.ends_with("-gpu-unknown"))
        );
    }
    assert_eq!(starts.len(), 2);
    assert_eq!(ends.len(), 2);
    assert!(ends[0] <= starts[1]);
    assert!(starts[1] > 0);

    let one_token_args = string_array(&[
        String::from(path),
        String::from("--prompt-len"),
        String::from("2"),
        String::from("--gen-len"),
        String::from("1"),
        String::from("--context"),
        String::from("64"),
        String::from("--json"),
    ]);
    let (code, stdout, stderr) = run_bench(&one_token_args);
    assert_eq!(code, 0, "stderr={stderr}");
    let record = JsonValue::parse(stdout.trim()).expect("one-token record");
    let counts = field(&record, "counts");
    assert_eq!(field(counts, "committed_tokens").as_u64(), Some(1));
    assert_eq!(field(counts, "requested_tokens").as_u64(), Some(1));
    let rates = field(&record, "rates");
    assert!(number(field(rates, "decode_tokens_per_second")).is_none());
    assert!(
        field(rates, "decode_rate_reason")
            .as_str()
            .is_some_and(|value| !value.is_empty())
    );
    let timestamps = field(&record, "timestamps_ns");
    let start = field(timestamps, "start").as_u64().expect("start");
    let first = field(timestamps, "first_token").as_u64().expect("first");
    assert_eq!(field(rates, "ttft_ns").as_u64(), Some(first - start));
    assert_eq!(
        field(timestamps, "tokens")
            .as_array()
            .expect("tokens")
            .len(),
        1
    );
}

#[test]
fn bench_help_and_argument_errors() {
    let (code, stdout, stderr) = run_bench(&string_array(&[String::from("--help")]));
    assert_eq!(code, 0);
    assert!(stdout.contains("Usage: breeze bench"));
    assert!(stderr.is_empty());

    let (root, manifest) = fixture_manifest();
    let source = build_text_source(&root, &manifest, None);
    let path = source.path().to_str().expect("path");
    let (code, stdout, stderr) = run_bench(&string_array(&[
        String::from(path),
        String::from("--prompt-len"),
        String::from("4"),
        String::from("--gen-len"),
        String::from("4"),
        String::from("--context"),
        String::from("4"),
    ]));
    assert_eq!(code, 2);
    assert!(stdout.is_empty());
    assert!(stderr.contains("context"));

    let (code, stdout, stderr) =
        run_bench(&string_array(&[String::from("--kv"), String::from("q8")]));
    assert_eq!(code, 2);
    assert!(stdout.is_empty());
    assert!(stderr.contains("unavailable in this build"));

    let (code, stdout, stderr) = run_bench(&string_array(&[
        String::from("--kv"),
        String::from("bogus"),
    ]));
    assert_eq!(code, 2);
    assert!(stdout.is_empty());
    assert!(stderr.contains("invalid value for kv"));

    let (code, stdout, stderr) = run_bench(&string_array(&[String::from("--offload-ple")]));
    assert_eq!(code, 2);
    assert!(stdout.is_empty());
    assert!(stderr.contains("unavailable in this build"));

    let (code, stdout, stderr) = run_bench(&[]);
    assert_eq!(code, 2);
    assert!(stdout.is_empty());
    assert!(stderr.contains("missing model path"));

    let (code, stdout, stderr) = run_bench(&string_array(&[
        String::from("/nonexistent/breeze-bench-model"),
        String::from("--prompt-len"),
        String::from("1"),
        String::from("--gen-len"),
        String::from("1"),
    ]));
    assert_eq!(code, 1);
    assert!(stdout.is_empty());
    assert!(!stderr.is_empty());
}

#[test]
fn binary_bench_help_is_wired_cross_platform() {
    let output = Command::new(env!("CARGO_BIN_EXE_breeze"))
        .args(["bench", "--help"])
        .output()
        .expect("bench help");
    assert!(output.status.success());
    assert!(
        String::from_utf8(output.stdout)
            .expect("utf8")
            .contains("Usage: breeze bench")
    );
    assert!(output.stderr.is_empty());
}
