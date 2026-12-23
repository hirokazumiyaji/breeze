use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

use breeze_cli::backend::{BackendError, LoadedModel, load_source_with_hardware};
use breeze_cli::convert::convert;
use breeze_cli::generate::{
    FinishReason, GenerateError, Worker, greedy_token, greedy_token_masked,
};
use breeze_cli::json::JsonValue;
use breeze_cli::run::run_command_with_hardware;
use breeze_core::budget::{Bytes, Chip, Hardware, Options, Profile};
use breeze_models::qwen4::convert::Recipe;
use breeze_models::{Checkpoint, Logits, Model, ModelError};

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

fn fallback_budget() -> Options {
    Options {
        profile: Some(Profile::EcoStream),
        cap: None,
        measured_empty_process_peak: None,
    }
}

fn load_source(
    directory: &Path,
    context: usize,
    allow_lossy: bool,
) -> Result<LoadedModel, BackendError> {
    load_source_with_hardware(
        directory,
        context,
        allow_lossy,
        &fallback_hardware(),
        &fallback_budget(),
    )
}

fn budget_cli_args() -> Vec<String> {
    #[cfg(target_os = "macos")]
    {
        if let Ok(hardware) = breeze_cli::hardware::discover() {
            let known = (hardware.chip == Chip::M2Pro
                && hardware.physical_ram.as_u64() == Bytes::gib(32).as_u64())
                || (hardware.chip == Chip::M3Max
                    && hardware.physical_ram.as_u64() == Bytes::gib(48).as_u64()
                    && hardware.gpu_cores == Some(40));
            if !known && hardware.physical_ram.as_u64() >= Bytes::gib(13).as_u64() {
                return vec![
                    String::from("--profile"),
                    String::from("eco"),
                    String::from("--max-mem"),
                    String::from("1G"),
                ];
            }
        }
    }
    Vec::new()
}

fn run_command(
    arguments: &[String],
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> u8 {
    run_command_with_hardware(arguments, &fallback_hardware(), stdin, stdout, stderr)
}

fn args_with_budget(parts: &[String]) -> Vec<String> {
    let mut args = Vec::with_capacity(parts.len() + 4);
    for part in parts {
        args.push(String::from(part.as_str()));
    }
    args.extend(budget_cli_args());
    args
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

struct WeightRng {
    state: u64,
}

impl WeightRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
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

fn generated_payload(descriptor: &Descriptor, rng: &mut WeightRng) -> Vec<u8> {
    let mut elements = 1_usize;
    for dimension in &descriptor.shape {
        elements *= usize::try_from(*dimension).expect("dimension fits usize");
    }
    let constant = constant_override(&descriptor.name);
    let mut payload = Vec::with_capacity(elements * 2);
    for _ in 0..elements {
        let random = rng.next_u64();
        let unit = ((random >> 40) as f64) / ((1_u64 << 24) as f64);
        let generated = ((unit * 2.0 - 1.0) * 0.125) as f32;
        let value = constant.unwrap_or(generated);
        payload.extend_from_slice(&bf16_bits(value).to_le_bytes());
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

fn build_fixture_source_with_seed(root: &Path, manifest: &JsonValue, seed: u64) -> TempDir {
    let temp = TempDir::new("fixture");
    let config_text =
        fs::read_to_string(root.join("fixtures/tiny/config.json")).expect("read fixture config");
    let descriptors = manifest_descriptors(manifest);
    let mut rng = WeightRng::new(seed);
    let mut tensors = Vec::with_capacity(descriptors.len());
    for descriptor in descriptors {
        let payload = generated_payload(&descriptor, &mut rng);
        tensors.push((descriptor, payload));
    }
    write_source_artifact(temp.path(), &config_text, &tensors);
    temp
}

fn build_fixture_source(root: &Path, manifest: &JsonValue) -> TempDir {
    build_fixture_source_with_seed(root, manifest, 17)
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

fn manifest_trace_array<'a>(manifest: &'a JsonValue, key: &str) -> &'a [JsonValue] {
    manifest
        .as_object()
        .expect("manifest")
        .get("trace")
        .and_then(JsonValue::as_object)
        .expect("trace")
        .get(key)
        .and_then(JsonValue::as_array)
        .expect("trace array")
}

fn json_number(value: &JsonValue) -> f64 {
    match value {
        JsonValue::Number(text) => text.parse::<f64>().expect("json number"),
        _ => panic!("expected json number"),
    }
}

fn assert_generate_error(
    result: Result<breeze_cli::generate::Generated, GenerateError>,
    expected: GenerateError,
) {
    match result {
        Err(error) => assert_eq!(error, expected),
        Ok(_) => panic!("expected generation error"),
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0_u32;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in logits.iter().enumerate() {
        if *value > best_value {
            best_value = *value;
            best = index as u32;
        }
    }
    best
}

#[test]
fn reasoning_effort_and_tools_are_refused_for_qwen() {
    let (root, manifest) = fixture_manifest();
    let source = build_fixture_source(&root, &manifest);
    let model = source.path().display().to_string();
    let arguments = [&model, "-p", "x", "--reasoning-effort", "low"].map(String::from);
    let mut stderr = Vec::new();
    let code = run_command(
        &arguments,
        &mut Cursor::new(b""),
        &mut Vec::new(),
        &mut stderr,
    );
    assert_eq!(code, 1);
    assert!(String::from_utf8_lossy(&stderr).contains("--reasoning-effort requires Muse"));

    #[cfg(feature = "serve")]
    {
        use breeze_cli::serve::{ChatBackend, WorkerBackend};
        let loaded = load_source(source.path(), 64, false).expect("load fixture model");
        let mut backend = WorkerBackend::new(Worker::new(loaded), String::from("qwen"));
        for (param, value) in [
            ("reasoning_effort", r#""low""#),
            (
                "tools",
                r#"[{"type":"function","function":{"name":"now"}}]"#,
            ),
        ] {
            let body = format!(
                r#"{{"model":"qwen","{param}":{value},"messages":[{{"role":"user","content":"x"}}]}}"#
            );
            let request =
                breeze_cli::api::parse_chat_request(body.as_bytes(), "qwen").expect("request");
            let refused = backend.generate(&request, &AtomicBool::new(false), &mut |_| true);
            let error = refused.err().expect("refused");
            assert_eq!(error.status, 400);
            assert_eq!(error.param.as_deref(), Some(param));
        }
    }
}

#[test]
fn fixture_forward_matches_all_positions_and_checkpoint_restore() {
    let (root, manifest) = fixture_manifest();
    let temp = build_fixture_source(&root, &manifest);
    let mut loaded = load_source(temp.path(), 64, false).expect("load fixture model");
    let ids: Vec<u32> = manifest_trace_array(&manifest, "ids")
        .iter()
        .map(|value| value.as_u64().expect("id") as u32)
        .collect();
    let greedy: Vec<u32> = manifest_trace_array(&manifest, "greedy")
        .iter()
        .map(|value| value.as_u64().expect("greedy") as u32)
        .collect();
    let logits_trace = manifest_trace_array(&manifest, "logits");
    let selected_experts = manifest_trace_array(&manifest, "selected_experts");
    let attention_groups = manifest_trace_array(&manifest, "attention_groups")[0]
        .as_object()
        .expect("attention group")
        .get("positions")
        .and_then(JsonValue::as_array)
        .expect("attention positions");
    let ple_rows = manifest
        .as_object()
        .expect("manifest")
        .get("ple")
        .and_then(JsonValue::as_object)
        .expect("ple")
        .get("layers")
        .and_then(JsonValue::as_array)
        .expect("ple layers")[0]
        .as_object()
        .expect("ple layer")
        .get("rows")
        .and_then(JsonValue::as_array)
        .expect("ple rows");
    let mut state = loaded.model.start().expect("start");
    let traces = loaded
        .model
        .verify(&mut state, &ids)
        .expect("verify fixture");
    assert_eq!(traces.len(), ids.len());
    for (position, trace) in traces.iter().enumerate() {
        assert_eq!(trace.logits.values().len(), 64);
        assert_eq!(argmax(trace.logits.values()), greedy[position]);
        let expected_logits = logits_trace[position].as_array().expect("logits row");
        for (index, (actual, expected)) in trace
            .logits
            .values()
            .iter()
            .zip(expected_logits.iter())
            .enumerate()
        {
            let expected = json_number(expected) as f32;
            assert!(
                (*actual - expected).abs() <= 5e-5 * (1.0 + expected.abs()),
                "logits {position}/{index}: {actual} vs {expected}"
            );
        }
        for layer_index in 0..4 {
            let layer = &trace.layers[layer_index];
            if layer_index == 1 {
                let expected_rows: Vec<u64> = ple_rows[position]
                    .as_array()
                    .expect("ple row")
                    .iter()
                    .map(|value| value.as_u64().expect("ple id"))
                    .collect();
                assert_eq!(layer.ple_rows, expected_rows);
            } else {
                assert!(layer.ple_rows.is_empty());
            }
            let expected_selections = selected_experts[layer_index]
                .as_object()
                .expect("selected layer")
                .get("positions")
                .and_then(JsonValue::as_array)
                .expect("selected positions")[position]
                .as_object()
                .expect("selection");
            let expected_experts: Vec<usize> = expected_selections
                .get("experts")
                .and_then(JsonValue::as_array)
                .expect("experts")
                .iter()
                .map(|value| value.as_u64().expect("expert") as usize)
                .collect();
            assert_eq!(layer.moe_experts, expected_experts);
            let expected_weights = expected_selections
                .get("weights")
                .and_then(JsonValue::as_array)
                .expect("weights");
            for (actual, expected) in layer.moe_weights.iter().zip(expected_weights.iter()) {
                let expected = json_number(expected) as f32;
                assert!(
                    (*actual - expected).abs() <= 5e-5 * (1.0 + expected.abs()),
                    "moe weight {position}/{layer_index}: {actual} vs {expected}"
                );
            }
            if layer_index == 3 {
                let expected_group = &attention_groups[position];
                let groups: Vec<usize> = expected_group
                    .as_object()
                    .expect("qsa")
                    .get("selected_groups")
                    .and_then(JsonValue::as_array)
                    .expect("groups")
                    .iter()
                    .map(|value| value.as_u64().expect("group") as usize)
                    .collect();
                let positions: Vec<usize> = expected_group
                    .as_object()
                    .expect("qsa")
                    .get("selected_positions")
                    .and_then(JsonValue::as_array)
                    .expect("positions")
                    .iter()
                    .map(|value| value.as_u64().expect("position") as usize)
                    .collect();
                assert_eq!(layer.attention_groups, groups);
                assert_eq!(layer.attention_positions, positions);
            }
        }
    }

    let mut prefix_state = loaded.model.start().expect("prefix start");
    let _ = loaded
        .model
        .advance(&mut prefix_state, &ids[..5])
        .expect("prefix");
    let snapshot = loaded.model.checkpoint(&prefix_state).expect("checkpoint");
    let mut restored = loaded.model.restore(&snapshot).expect("restore");
    let mut continuation = Vec::with_capacity(ids.len() - 5);
    for id in &ids[5..] {
        let logits = loaded
            .model
            .advance(&mut restored, &[*id])
            .expect("restored advance");
        continuation.push(argmax(logits.values()));
    }
    let mut fresh_state = loaded.model.start().expect("fresh start");
    let _ = loaded
        .model
        .advance(&mut fresh_state, &ids[..5])
        .expect("fresh prefix");
    let mut fresh_continuation = Vec::new();
    for id in &ids[5..] {
        let logits = loaded
            .model
            .advance(&mut fresh_state, &[*id])
            .expect("fresh advance");
        fresh_continuation.push(argmax(logits.values()));
    }
    assert_eq!(continuation, fresh_continuation);
    assert_eq!(restored.cursor(), ids.len());
    let mut active = loaded.model.start().expect("active state");
    let _ = loaded
        .model
        .advance(&mut active, &ids[..2])
        .expect("active advance");
    let snapshot_before = loaded.model.checkpoint(&active).expect("active checkpoint");
    let bad = breeze_models::Checkpoint::new(vec![0; 4]);
    assert!(loaded.model.restore(&bad).is_err());
    let mut corrupted = Vec::with_capacity(snapshot_before.bytes().len());
    corrupted.extend_from_slice(snapshot_before.bytes());
    let last = corrupted.len();
    corrupted[last - 2] = 0xc0;
    corrupted[last - 1] = 0x7f;
    let corrupted = breeze_models::Checkpoint::new(corrupted);
    assert_eq!(
        loaded.model.restore(&corrupted).err(),
        Some(ModelError::InvalidCheckpoint)
    );
    let snapshot_after = loaded
        .model
        .checkpoint(&active)
        .expect("active state preserved after rejected restore");
    assert_eq!(snapshot_before.bytes(), snapshot_after.bytes());
}

#[test]
fn greedy_worker_limits_early_stop_two_turns_and_cancellation() {
    let (root, manifest) = fixture_manifest();
    let temp = build_fixture_source(&root, &manifest);
    let ids: Vec<u32> = manifest_trace_array(&manifest, "ids")
        .iter()
        .map(|value| value.as_u64().expect("id") as u32)
        .collect();
    let greedy: Vec<u32> = manifest_trace_array(&manifest, "greedy")
        .iter()
        .map(|value| value.as_u64().expect("greedy") as u32)
        .collect();
    let prompt: Vec<u32> = ids[..5].to_vec();
    let mut expected = Vec::new();
    {
        let mut reference = load_source(temp.path(), 64, false).expect("reference model");
        let mut state = reference.model.start().expect("reference start");
        let mut logits = reference
            .model
            .advance(&mut state, &prompt)
            .expect("reference prompt");
        for _ in 0..8 {
            let next = greedy_token(&logits).expect("greedy");
            expected.push(next);
            logits = reference
                .model
                .advance(&mut state, &[next])
                .expect("reference step");
        }
    }
    assert_eq!(expected[0], greedy[4]);

    let loaded = load_source(temp.path(), 64, false).expect("worker model");
    let mut worker = Worker::new(loaded.model);
    let cancel = AtomicBool::new(false);
    let generated = worker
        .run(&prompt, 8, &[], &cancel)
        .expect("worker generation");
    assert_eq!(generated.tokens, expected);
    let mut streamed = Vec::new();
    let (stream_generated, timings) = worker
        .run_stream(&prompt, 8, &[], &cancel, &mut |token| {
            streamed.push(token);
            true
        })
        .expect("stream generation");
    assert_eq!(streamed, expected);
    assert_eq!(stream_generated.tokens, expected);
    assert!(timings.total_ns >= timings.prefill_ns);
    assert!(timings.ttft_ns.is_some());
    assert!(timings.ttft_ns.unwrap_or(0) >= timings.prefill_ns);
    assert_eq!(generated.stop_token, None);
    assert_eq!(generated.completion_tokens, 8);
    assert_eq!(generated.finish_reason, FinishReason::Length);

    let stopped = worker
        .run(&prompt, 8, &[expected[0]], &cancel)
        .expect("early stop");
    assert!(stopped.tokens.is_empty());
    assert_eq!(stopped.stop_token, Some(expected[0]));
    assert_eq!(stopped.finish_reason, FinishReason::Stop);
    assert_eq!(stopped.completion_tokens, 1);

    let cancelled = AtomicBool::new(true);
    assert_generate_error(
        worker.run(&prompt, 8, &[], &cancelled),
        GenerateError::Cancelled,
    );
    let again = worker
        .run(&prompt, 8, &[], &cancel)
        .expect("worker usable after cancel");
    assert_eq!(again.tokens, expected);

    let second_prompt: Vec<u32> = ids[..7].to_vec();
    let second = worker
        .run(&second_prompt, 3, &[], &cancel)
        .expect("second turn");
    let mut fresh = load_source(temp.path(), 64, false).expect("second reference");
    let mut fresh_state = fresh.model.start().expect("second state");
    let mut fresh_logits = fresh
        .model
        .advance(&mut fresh_state, &second_prompt)
        .expect("second prompt");
    let mut second_expected = Vec::new();
    for _ in 0..3 {
        let next = greedy_token(&fresh_logits).expect("second greedy");
        second_expected.push(next);
        fresh_logits = fresh
            .model
            .advance(&mut fresh_state, &[next])
            .expect("second step");
    }
    assert_eq!(second.tokens, second_expected);
    assert_eq!(second.tokens.len(), 3);

    let tight = load_source(temp.path(), 8, false).expect("tight context model");
    let mut tight_worker = Worker::new(tight.model);
    let exact = tight_worker
        .run(&prompt, 3, &[], &cancel)
        .expect("exact context limit");
    assert_eq!(exact.tokens.len(), 3);
    assert_generate_error(
        tight_worker.run(&prompt, 4, &[], &cancel),
        GenerateError::ContextOverflow,
    );
    let too_long = load_source(temp.path(), 5, false).expect("short context model");
    let mut long_worker = Worker::new(too_long.model);
    let long_prompt: Vec<u32> = ids[..6].to_vec();
    assert_generate_error(
        long_worker.run(&long_prompt, 1, &[], &cancel),
        GenerateError::ContextOverflow,
    );
    let empty_prompt = load_source(temp.path(), 16, false).expect("empty prompt model");
    let mut empty_worker = Worker::new(empty_prompt.model);
    assert_generate_error(
        empty_worker.run(&[], 1, &[], &cancel),
        GenerateError::InvalidInput,
    );
}

#[test]
fn run_command_one_shot_interactive_overflow_and_lossy() {
    let (root, manifest) = fixture_manifest();
    let text_source = build_text_source(&root, &manifest, None);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut stdin = Cursor::new(Vec::<u8>::new());
    let code = run_command(
        &args_with_budget(&[
            String::from(text_source.path().to_str().expect("path")),
            String::from("-p"),
            String::from("A!"),
            String::from("--max-tokens"),
            String::from("1"),
            String::from("--context"),
            String::from("64"),
        ]),
        &mut stdin,
        &mut stdout,
        &mut stderr,
    );
    assert_eq!(code, 0, "stderr={}", String::from_utf8_lossy(&stderr));
    assert_eq!(String::from_utf8(stdout).expect("utf8"), "A\n");
    assert!(stderr.is_empty());

    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut stdin = Cursor::new(b"A\nA\n".to_vec());
    let code = run_command(
        &args_with_budget(&[
            String::from(text_source.path().to_str().expect("path")),
            String::from("--max-tokens"),
            String::from("1"),
            String::from("--context"),
            String::from("64"),
        ]),
        &mut stdin,
        &mut stdout,
        &mut stderr,
    );
    assert_eq!(code, 0, "stderr={}", String::from_utf8_lossy(&stderr));
    assert_eq!(String::from_utf8(stdout).expect("utf8"), "A\nA\n");
    assert!(stderr.is_empty());

    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut stdin = Cursor::new(Vec::<u8>::new());
    let code = run_command(
        &args_with_budget(&[
            String::from(text_source.path().to_str().expect("path")),
            String::from("-p"),
            String::from("A!"),
            String::from("--max-tokens"),
            String::from("1"),
            String::from("--context"),
            String::from("8"),
        ]),
        &mut stdin,
        &mut stdout,
        &mut stderr,
    );
    assert_eq!(code, 1);
    assert!(stdout.is_empty());
    assert!(String::from_utf8(stderr).expect("utf8").contains("context"));

    let stop_id = breeze_cli::tokenizer::stop_token_ids()[0].value();
    let stop_source = build_text_source(&root, &manifest, Some(stop_id));
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut stdin = Cursor::new(Vec::<u8>::new());
    let code = run_command(
        &args_with_budget(&[
            String::from(stop_source.path().to_str().expect("path")),
            String::from("-p"),
            String::from("A!"),
            String::from("--max-tokens"),
            String::from("1"),
            String::from("--context"),
            String::from("64"),
        ]),
        &mut stdin,
        &mut stdout,
        &mut stderr,
    );
    assert_eq!(code, 0, "stderr={}", String::from_utf8_lossy(&stderr));
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
}

#[test]
fn binary_help_exit_codes_and_stderr_separation() {
    let binary = env!("CARGO_BIN_EXE_breeze");
    let help = Command::new(binary)
        .args(["run", "--help"])
        .output()
        .expect("run help");
    assert!(help.status.success());
    assert!(
        String::from_utf8(help.stdout)
            .expect("utf8")
            .contains("Usage: breeze run")
    );
    assert!(help.stderr.is_empty());

    let missing = Command::new(binary)
        .arg("run")
        .output()
        .expect("missing model");
    assert_eq!(missing.status.code(), Some(2));
    assert!(missing.stdout.is_empty());
    assert!(
        String::from_utf8(missing.stderr)
            .expect("utf8")
            .contains("missing model path")
    );

    let unsupported = Command::new(binary)
        .args(["run", "--kv", "q8", "ignored"])
        .output()
        .expect("unsupported");
    assert_eq!(unsupported.status.code(), Some(2));
    assert!(unsupported.stdout.is_empty());
    assert!(
        String::from_utf8(unsupported.stderr)
            .expect("utf8")
            .contains("unavailable in this build")
    );

    let bad_kv = Command::new(binary)
        .args(["run", "--kv", "bogus", "ignored"])
        .output()
        .expect("bad kv");
    assert_eq!(bad_kv.status.code(), Some(2));
    assert!(bad_kv.stdout.is_empty());
    assert!(
        String::from_utf8(bad_kv.stderr)
            .expect("utf8")
            .contains("invalid value for kv")
    );

    let missing_path = Command::new(binary)
        .args(["run", "/nonexistent/breeze-model", "-p", "A!"])
        .output()
        .expect("missing path");
    assert_eq!(missing_path.status.code(), Some(1));
    assert!(missing_path.stdout.is_empty());
    assert!(!missing_path.stderr.is_empty());

    #[cfg(target_os = "macos")]
    {
        let hardware = breeze_cli::hardware::discover().ok();
        let can_admit = hardware.as_ref().is_some_and(|hardware| {
            let known = (hardware.chip == Chip::M2Pro
                && hardware.physical_ram.as_u64() == Bytes::gib(32).as_u64())
                || (hardware.chip == Chip::M3Max
                    && hardware.physical_ram.as_u64() == Bytes::gib(48).as_u64()
                    && hardware.gpu_cores == Some(40));
            hardware.unified_memory
                && hardware.metal_device
                && (known || hardware.physical_ram.as_u64() >= Bytes::gib(13).as_u64())
        });
        if can_admit {
            let (root, manifest) = fixture_manifest();
            let text_source = build_text_source(&root, &manifest, None);
            let mut one_shot_args = vec![
                String::from("run"),
                String::from(text_source.path().to_str().expect("path")),
                String::from("-p"),
                String::from("A!"),
                String::from("--max-tokens"),
                String::from("1"),
                String::from("--context"),
                String::from("64"),
                String::from("--kv"),
                String::from("bf16"),
            ];
            one_shot_args.extend(budget_cli_args());
            let one_shot = Command::new(binary)
                .args(&one_shot_args)
                .output()
                .expect("one shot");
            assert!(
                one_shot.status.success(),
                "stderr={}",
                String::from_utf8_lossy(&one_shot.stderr)
            );
            assert_eq!(String::from_utf8(one_shot.stdout).expect("utf8"), "A\n");
            assert!(one_shot.stderr.is_empty());
        }
    }
}

#[test]
fn converted_source_and_lossy_q4_artifacts_load_with_opt_in() {
    let (root, manifest) = fixture_manifest();
    let source = build_fixture_source(&root, &manifest);
    let source_artifact = TempDir::new("converted-source");
    fs::remove_dir_all(source_artifact.path()).expect("clear destination");
    convert(source.path(), source_artifact.path(), Recipe::Source).expect("convert source recipe");
    let ids: Vec<u32> = manifest_trace_array(&manifest, "ids")
        .iter()
        .map(|value| value.as_u64().expect("id") as u32)
        .collect();
    let greedy: Vec<u32> = manifest_trace_array(&manifest, "greedy")
        .iter()
        .map(|value| value.as_u64().expect("greedy") as u32)
        .collect();
    let mut loaded = load_source(source_artifact.path(), 64, false).expect("load converted source");
    let mut state = loaded.model.start().expect("state");
    let traces = loaded
        .model
        .verify(&mut state, &ids)
        .expect("verify converted");
    for (position, trace) in traces.iter().enumerate() {
        assert_eq!(argmax(trace.logits.values()), greedy[position]);
    }
    let mut prefix_state = loaded.model.start().expect("source prefix");
    let _ = loaded
        .model
        .advance(&mut prefix_state, &ids[..2])
        .expect("source advance");
    let source_checkpoint = loaded
        .model
        .checkpoint(&prefix_state)
        .expect("source checkpoint");
    let mut narrow = load_source(source_artifact.path(), 32, false).expect("narrow context");
    match narrow.model.restore(&source_checkpoint) {
        Ok(_) => panic!("different options must reject checkpoint"),
        Err(error) => assert_eq!(error, ModelError::InvalidCheckpoint),
    }
    let different = build_fixture_source_with_seed(&root, &manifest, 18);
    let mut other_weights = load_source(different.path(), 64, false).expect("different weights");
    match other_weights.model.restore(&source_checkpoint) {
        Ok(_) => panic!("different weights must reject checkpoint"),
        Err(error) => assert_eq!(error, ModelError::InvalidCheckpoint),
    }

    let q4_artifact = TempDir::new("converted-q4");
    fs::remove_dir_all(q4_artifact.path()).expect("clear q4 destination");
    convert(source.path(), q4_artifact.path(), Recipe::Q4).expect("convert q4 recipe");
    match load_source(q4_artifact.path(), 64, false) {
        Ok(_) => panic!("lossy artifact requires opt-in"),
        Err(error) => assert!(error.to_string().contains("allow-lossy")),
    }
    let mut q4 = load_source(q4_artifact.path(), 64, true).expect("load q4 with opt-in");
    match q4.model.restore(&source_checkpoint) {
        Ok(_) => panic!("cross-precision checkpoint must be rejected"),
        Err(error) => assert_eq!(error, ModelError::InvalidCheckpoint),
    }
    let mut q4_state = q4.model.start().expect("q4 state");
    let logits = q4
        .model
        .advance(&mut q4_state, &ids[..2])
        .expect("q4 advance");
    assert_eq!(logits.values().len(), 64);
    assert!(logits.values().iter().all(|value| value.is_finite()));
}

#[test]
fn cli_rejects_empty_input_and_discards_incomplete_utf8_on_length() {
    let (root, manifest) = fixture_manifest();
    let text_source = build_text_source(&root, &manifest, None);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut stdin = Cursor::new(Vec::<u8>::new());
    let code = run_command(
        &args_with_budget(&[
            String::from(text_source.path().to_str().expect("path")),
            String::from("-p"),
            String::new(),
        ]),
        &mut stdin,
        &mut stdout,
        &mut stderr,
    );
    assert_eq!(code, 2);
    assert!(stdout.is_empty());
    assert!(String::from_utf8(stderr).expect("utf8").contains("empty"));

    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut stdin = Cursor::new(b"\n".to_vec());
    let code = run_command(
        &args_with_budget(&[
            String::from(text_source.path().to_str().expect("path")),
            String::from("--max-tokens"),
            String::from("1"),
            String::from("--context"),
            String::from("64"),
        ]),
        &mut stdin,
        &mut stdout,
        &mut stderr,
    );
    assert_eq!(code, 1);
    assert!(stdout.is_empty());
    assert!(!stderr.is_empty());

    let partial = breeze_cli::tokenizer::raw_byte_token(0xE2)
        .expect("utf8 byte")
        .value();
    let partial_source = build_text_source(&root, &manifest, Some(partial));
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut stdin = Cursor::new(Vec::<u8>::new());
    let code = run_command(
        &args_with_budget(&[
            String::from(partial_source.path().to_str().expect("path")),
            String::from("-p"),
            String::from("A!"),
            String::from("--max-tokens"),
            String::from("1"),
            String::from("--context"),
            String::from("64"),
        ]),
        &mut stdin,
        &mut stdout,
        &mut stderr,
    );
    assert_eq!(code, 0, "stderr={}", String::from_utf8_lossy(&stderr));
    assert!(stdout.is_empty());
    assert!(stderr.is_empty());
}

#[test]
fn greedy_checks_nonfinite_values_and_keeps_the_first_transformed_tie() {
    let logits = Logits::new(vec![-5.0, 5.0, 6.0, 4.0, f32::NAN]);
    let cap = |v: f32| v.min(5.0);
    assert_eq!(logits.greedy_monotonic(4, cap), Ok(1));
    assert_eq!(logits.greedy_monotonic(5, cap), Err(ModelError::NonFinite));
    assert_eq!(greedy_token(&logits), Err(GenerateError::NonFinite));
    assert_eq!(greedy_token_masked(&logits, 4), Ok(2));
    let long = |last| {
        let mut values = vec![1.0; 600];
        values[300] = 4.0;
        values[599] = last;
        Logits::new(values).greedy_monotonic(600, cap)
    };
    assert_eq!(long(4.0), Ok(300));
    assert_eq!(long(4.5), Ok(599));
    assert_eq!(long(f32::NAN), Err(ModelError::NonFinite));
    assert_eq!(long(f32::NEG_INFINITY), Err(ModelError::NonFinite));
    assert_eq!(greedy_token(&Logits::new(vec![0.0, -0.0])), Ok(0));
    assert_eq!(
        greedy_token(&Logits::new(vec![1.0, f32::NEG_INFINITY])),
        Err(GenerateError::NonFinite)
    );
}

#[test]
fn greedy_mask_interactive_history_invalid_state_and_mid_cancel() {
    let logits = Logits::new(vec![1.0, 2.0, 100.0]);
    assert_eq!(greedy_token_masked(&logits, 2), Ok(1));
    assert_eq!(greedy_token(&logits), Ok(2));
    assert_eq!(
        greedy_token_masked(&logits, 0),
        Err(GenerateError::InvalidInput)
    );

    let (root, manifest) = fixture_manifest();
    let text_source = build_text_source(&root, &manifest, None);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut stdin = Cursor::new(b"A!\nA!\n".to_vec());
    let code = run_command(
        &args_with_budget(&[
            String::from(text_source.path().to_str().expect("path")),
            String::from("--max-tokens"),
            String::from("1"),
            String::from("--context"),
            String::from("30"),
        ]),
        &mut stdin,
        &mut stdout,
        &mut stderr,
    );
    assert_eq!(code, 1);
    assert_eq!(String::from_utf8(stdout).expect("utf8"), "A\n");
    assert!(String::from_utf8(stderr).expect("utf8").contains("context"));

    let fixture = build_fixture_source(&root, &manifest);
    let mut loaded = load_source(fixture.path(), 16, false).expect("fixture model");
    let mut state = loaded.model.start().expect("state");
    assert_eq!(
        loaded.model.advance(&mut state, &[64]).err(),
        Some(ModelError::InvalidInput)
    );
    assert_eq!(
        loaded.model.advance(&mut state, &[2]).err(),
        Some(ModelError::InvalidState)
    );
    assert_eq!(
        loaded.model.checkpoint(&state).err(),
        Some(ModelError::InvalidState)
    );
    let mut fresh = loaded.model.start().expect("fresh state");
    let _ = loaded
        .model
        .advance(&mut fresh, &[2])
        .expect("fresh advance");
    let _ = loaded.model.checkpoint(&fresh).expect("fresh checkpoint");

    struct CancelAfter<'a> {
        inner: breeze_models::qwen4::forward::Qwen4Model,
        cancel: &'a AtomicBool,
        remaining: usize,
    }
    impl Model for CancelAfter<'_> {
        type State = breeze_models::qwen4::forward::Qwen4State;
        fn start(&mut self) -> Result<Self::State, ModelError> {
            self.inner.start()
        }
        fn advance(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<Logits, ModelError> {
            if self.remaining == 0 {
                self.cancel.store(true, Ordering::SeqCst);
            } else {
                self.remaining -= 1;
            }
            self.inner.advance(state, ids)
        }
        fn checkpoint(&mut self, state: &Self::State) -> Result<Checkpoint, ModelError> {
            self.inner.checkpoint(state)
        }
        fn restore(&mut self, snapshot: &Checkpoint) -> Result<Self::State, ModelError> {
            self.inner.restore(snapshot)
        }
        fn context_limit(&self) -> usize {
            self.inner.context_limit()
        }
        fn valid_token_count(&self) -> usize {
            self.inner.valid_token_count()
        }
    }
    let ids: Vec<u32> = manifest_trace_array(&manifest, "ids")
        .iter()
        .map(|value| value.as_u64().expect("id") as u32)
        .collect();
    let prompt: Vec<u32> = ids[..5].to_vec();
    let second = load_source(fixture.path(), 16, false).expect("cancel model");
    let cancel = AtomicBool::new(false);
    let mut worker = Worker::new(CancelAfter {
        inner: second.model,
        cancel: &cancel,
        remaining: 1,
    });
    let one = worker.run(&prompt, 1, &[], &cancel).unwrap();
    assert_eq!(worker.model().remaining, 0);
    worker.model().remaining = 1;
    let stopped = worker.run(&prompt, 8, &one.tokens, &cancel).unwrap();
    assert_eq!(stopped.stop_token, Some(one.tokens[0]));
    assert_eq!(worker.model().remaining, 0);
    worker.model().remaining = 2;
    let result = worker.run(&prompt, 8, &[], &cancel);
    match result {
        Err(error) => assert_eq!(error, GenerateError::Cancelled),
        Ok(_) => panic!("mid-generation cancellation must fail"),
    }
}

#[test]
fn invalid_gate_and_rotary_configuration_are_rejected() {
    let (root, manifest) = fixture_manifest();
    let source = build_fixture_source(&root, &manifest);
    let config_path = source.path().join("config.json");
    let original = fs::read_to_string(&config_path).expect("read config");
    let bad_gate = original.replace(
        "\"output_gate_type\": \"sigmoid\"",
        "\"output_gate_type\": 123",
    );
    assert_ne!(bad_gate, original);
    fs::write(&config_path, bad_gate).expect("write bad gate");
    match load_source(source.path(), 16, false) {
        Ok(_) => panic!("non-string gate must be rejected"),
        Err(error) => assert!(error.to_string().contains("output_gate_type")),
    }
    let bad_width = original.replace(
        "\"rms_norm_eps\": 1e-06,",
        "\"rms_norm_eps\": 1e-06,\n    \"rotary_width\": 0,",
    );
    assert_ne!(bad_width, original);
    fs::write(&config_path, bad_width).expect("write bad width");
    match load_source(source.path(), 16, false) {
        Ok(_) => panic!("zero rotary width must be rejected"),
        Err(error) => assert!(error.to_string().contains("rotary_width")),
    }
    let object_width = original.replace(
        "\"rms_norm_eps\": 1e-06,",
        "\"rms_norm_eps\": 1e-06,\n    \"rotary_width\": {\"rotary_width\": 4},",
    );
    fs::write(&config_path, object_width).expect("write object width");
    match load_source(source.path(), 16, false) {
        Ok(_) => panic!("object rotary width must be rejected"),
        Err(error) => assert!(error.to_string().contains("rotary_width")),
    }
    let bad_partial = original.replace(
        "\"partial_rotary_factor\": 0.5",
        "\"partial_rotary_factor\": 2.0",
    );
    assert_ne!(bad_partial, original);
    fs::write(&config_path, bad_partial).expect("write bad partial");
    match load_source(source.path(), 16, false) {
        Ok(_) => panic!("partial factor above one must be rejected"),
        Err(error) => assert!(error.to_string().contains("partial_rotary_factor")),
    }
    let bad_rope = original.replace(
        "\"rope_parameters\": {",
        "\"rope_parameters\": 0.5, \"unused_rope\": {",
    );
    assert_ne!(bad_rope, original);
    fs::write(&config_path, bad_rope).expect("write bad rope");
    match load_source(source.path(), 16, false) {
        Ok(_) => panic!("non-object rope parameters must be rejected"),
        Err(error) => assert!(error.to_string().contains("rope_parameters")),
    }
    let bad_topk = original.replace("\"norm_topk_prob\": true", "\"norm_topk_prob\": \"false\"");
    assert_ne!(bad_topk, original);
    fs::write(&config_path, bad_topk).expect("write bad topk");
    match load_source(source.path(), 16, false) {
        Ok(_) => panic!("non-boolean norm_topk_prob must be rejected"),
        Err(error) => assert!(error.to_string().contains("norm_topk_prob")),
    }
    fs::write(&config_path, original).expect("restore config");
}
