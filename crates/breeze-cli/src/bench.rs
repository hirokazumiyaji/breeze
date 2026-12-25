//! Serial CLI microbenchmark events with calibrated-energy placeholders.

use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use breeze_core::budget::{Hardware, Options};
use breeze_metal as _;

use breeze_models::{Model, ModelError};

use crate::backend::{BackendError, load_source_with_budget, load_source_with_hardware};
use crate::generate::next_batch;
use crate::json::{JsonValue, OrderedJson};
use crate::muse_backend::{is_muse_model, load_muse};
use crate::muse_tokenizer::stop_token_ids as muse_stop_token_ids;
use crate::options::parse_options;
use crate::tokenizer::stop_token_ids;

const BENCH_USAGE: &str = "\
Usage: breeze bench MODEL [OPTIONS]

Options:
      --prompt-len N   Prompt token count (default: 4096)
      --gen-len N      Maximum generated tokens (default: 256)
      --context N      Maximum context positions (default: 8192)
      --runs N         Repeated runs in this block (default: 1)
      --json           Emit versioned JSONL run records
      --kv bf16        KV precision (q8 is unavailable in this build)
      --profile NAME   Explicit EcoStream or BalancedFast admission profile
      --cap SIZE       Explicit admission cap (alias --max-mem)
      --max-mem SIZE   Explicit admission cap
      --measured-empty-process-peak SIZE
                       Measured empty-process peak for headroom admission
      --allow-lossy    Allow a lossy converted artifact
  -h, --help           Show this help and exit

Unavailable in this build: --mtp-depth, --prefix-cache, --offload-ple
";

/// Argument parsing outcomes for `breeze bench`.
pub enum BenchParse {
    Help,
    Error(String),
    Run(BenchArguments),
}

/// Parsed `breeze bench` arguments.
pub struct BenchArguments {
    pub model: PathBuf,
    pub prompt_len: usize,
    pub gen_len: usize,
    pub context: usize,
    pub runs: usize,
    pub json: bool,
    pub allow_lossy: bool,
    pub budget: Options,
}

fn parse_positive(text: &str, name: &str) -> Result<usize, String> {
    let value = text
        .parse::<usize>()
        .map_err(|_| format!("{name} must be a positive integer"))?;
    if value == 0 {
        return Err(format!("{name} must be a positive integer"));
    }
    Ok(value)
}

/// Parse benchmark arguments without reading any model files.
pub fn parse_bench_arguments(arguments: &[String]) -> BenchParse {
    let mut model: Option<PathBuf> = None;
    let mut prompt_len = 4096_usize;
    let mut gen_len = 256_usize;
    let mut context = 8192_usize;
    let mut runs = 1_usize;
    let mut json = false;
    let mut allow_lossy = false;
    let mut prompt_set = false;
    let mut gen_set = false;
    let mut context_set = false;
    let mut runs_set = false;
    let mut kv_set = false;
    let mut help = false;
    let mut budget_args: Vec<String> = Vec::new();
    let mut index = 0_usize;
    while index < arguments.len() {
        let argument = &arguments[index];
        index += 1;
        match argument.as_str() {
            "-h" | "--help" => help = true,
            "--prompt-len" => {
                if prompt_set {
                    return BenchParse::Error(String::from("duplicate option: prompt-len"));
                }
                prompt_set = true;
                let Some(value) = arguments.get(index) else {
                    return BenchParse::Error(String::from("missing value for prompt-len"));
                };
                index += 1;
                match parse_positive(value, "prompt-len") {
                    Ok(parsed) => prompt_len = parsed,
                    Err(error) => return BenchParse::Error(error),
                }
            }
            "--gen-len" => {
                if gen_set {
                    return BenchParse::Error(String::from("duplicate option: gen-len"));
                }
                gen_set = true;
                let Some(value) = arguments.get(index) else {
                    return BenchParse::Error(String::from("missing value for gen-len"));
                };
                index += 1;
                match parse_positive(value, "gen-len") {
                    Ok(parsed) => gen_len = parsed,
                    Err(error) => return BenchParse::Error(error),
                }
            }
            "--context" => {
                if context_set {
                    return BenchParse::Error(String::from("duplicate option: context"));
                }
                context_set = true;
                let Some(value) = arguments.get(index) else {
                    return BenchParse::Error(String::from("missing value for context"));
                };
                index += 1;
                match parse_positive(value, "context") {
                    Ok(parsed) => context = parsed,
                    Err(error) => return BenchParse::Error(error),
                }
            }
            "--runs" => {
                if runs_set {
                    return BenchParse::Error(String::from("duplicate option: runs"));
                }
                runs_set = true;
                let Some(value) = arguments.get(index) else {
                    return BenchParse::Error(String::from("missing value for runs"));
                };
                index += 1;
                match parse_positive(value, "runs") {
                    Ok(parsed) => runs = parsed,
                    Err(error) => return BenchParse::Error(error),
                }
            }
            "--json" => json = true,
            "--allow-lossy" => allow_lossy = true,
            "--kv" => {
                if kv_set {
                    return BenchParse::Error(String::from("duplicate option: kv"));
                }
                kv_set = true;
                let Some(value) = arguments.get(index) else {
                    return BenchParse::Error(String::from("missing value for kv"));
                };
                index += 1;
                match value.as_str() {
                    "bf16" => {}
                    "q8" => {
                        return BenchParse::Error(String::from(
                            "--kv q8 is unavailable in this build",
                        ));
                    }
                    other => {
                        return BenchParse::Error(format!("invalid value for kv: {other}"));
                    }
                }
            }
            "--profile" | "--cap" | "--max-mem" | "--measured-empty-process-peak" => {
                let Some(value) = arguments.get(index) else {
                    return BenchParse::Error(format!("missing value for {argument}"));
                };
                index += 1;
                budget_args.push(String::from(argument.as_str()));
                budget_args.push(String::from(value.as_str()));
            }
            "--mtp-depth" | "--prefix-cache" | "--offload-ple" => {
                return BenchParse::Error(format!("{argument} is unavailable in this build"));
            }
            option if option.starts_with('-') => {
                return BenchParse::Error(format!("unknown option: {option}"));
            }
            value => {
                if model.is_some() {
                    return BenchParse::Error(String::from("more than one model path was given"));
                }
                model = Some(PathBuf::from(value));
            }
        }
    }
    if help {
        return BenchParse::Help;
    }
    let budget = match parse_options(&budget_args) {
        Ok(budget) => budget,
        Err(error) => return BenchParse::Error(error.to_string()),
    };
    let Some(model) = model else {
        return BenchParse::Error(String::from("missing model path"));
    };
    let Some(total) = prompt_len.checked_add(gen_len) else {
        return BenchParse::Error(String::from("prompt and generation lengths overflow"));
    };
    if total > context {
        return BenchParse::Error(String::from(
            "prompt-len + gen-len exceeds the context limit",
        ));
    }
    BenchParse::Run(BenchArguments {
        model,
        prompt_len,
        gen_len,
        context,
        runs,
        json,
        allow_lossy,
        budget,
    })
}

/// Runtime failures for `breeze bench`.
pub enum BenchError {
    Backend(BackendError),
    Model(ModelError),
    Generate(String),
    Io(String),
    InvalidInput(String),
}

impl fmt::Display for BenchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend(error) => write!(formatter, "{error}"),
            Self::Model(error) => write!(formatter, "{error}"),
            Self::Generate(error) => write!(formatter, "generation failed: {error}"),
            Self::Io(error) => write!(formatter, "benchmark I/O failed: {error}"),
            Self::InvalidInput(error) => write!(formatter, "invalid benchmark input: {error}"),
        }
    }
}

impl From<BackendError> for BenchError {
    fn from(error: BackendError) -> Self {
        Self::Backend(error)
    }
}

impl From<ModelError> for BenchError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

struct ArtifactInfo {
    path: String,
    kind: &'static str,
    recipe: String,
    lossy: bool,
    manifest_hash: String,
}

fn read_bounded_bytes(path: &Path, root: &Path, limit: u64) -> Result<Vec<u8>, BenchError> {
    let canonical =
        std::fs::canonicalize(path).map_err(|error| BenchError::Io(error.to_string()))?;
    if !canonical.starts_with(root) {
        return Err(BenchError::Io(format!(
            "{} escapes the artifact directory",
            path.display()
        )));
    }
    let pre = std::fs::metadata(&canonical).map_err(|error| BenchError::Io(error.to_string()))?;
    if !pre.is_file() {
        return Err(BenchError::Io(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    if pre.len() > limit {
        return Err(BenchError::Io(format!(
            "{} exceeds the size limit",
            path.display()
        )));
    }
    let file = File::open(&canonical).map_err(|error| BenchError::Io(error.to_string()))?;
    let metadata = file
        .metadata()
        .map_err(|error| BenchError::Io(error.to_string()))?;
    if !metadata.is_file() || metadata.len() > limit {
        return Err(BenchError::Io(format!(
            "{} is not a bounded file",
            path.display()
        )));
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| BenchError::Io(error.to_string()))?;
    if bytes.len() as u64 > limit {
        return Err(BenchError::Io(format!(
            "{} exceeds the size limit",
            path.display()
        )));
    }
    Ok(bytes)
}

fn hash_bytes(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash ^= u64::from(*byte);
        *hash = hash.wrapping_mul(0x100_0000_01b3);
    }
}

fn hash_label(hash: &mut u64, label: &str) {
    hash_bytes(hash, label.as_bytes());
    hash_bytes(hash, &[0]);
}

fn inspect_artifact(directory: &Path) -> Result<ArtifactInfo, BenchError> {
    let root =
        std::fs::canonicalize(directory).map_err(|error| BenchError::Io(error.to_string()))?;
    let manifest_path = directory.join("breeze.json");
    let converted = manifest_path.exists();
    let mut gguf_size = 0_u64;
    let (kind, recipe, lossy, manifest_bytes, manifest_name) = if converted {
        let bytes = read_bounded_bytes(&manifest_path, &root, 16 * 1024 * 1024)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| BenchError::Io(String::from("breeze.json is not UTF-8")))?;
        let value = JsonValue::parse(text).map_err(|error| BenchError::Io(error.to_string()))?;
        let object = value
            .as_object()
            .ok_or_else(|| BenchError::Io(String::from("breeze.json is not an object")))?;
        let recipe = object
            .get("recipe")
            .and_then(JsonValue::as_str)
            .unwrap_or("unknown")
            .to_string();
        let lossy_flag = object
            .get("lossy")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let lossy = lossy_flag || recipe != "source";
        ("converted", recipe, lossy, bytes, "breeze.json")
    } else {
        let index_path = directory.join("model.safetensors.index.json");
        if let Some(gguf_path) =
            crate::muse_gguf::find_gguf(directory).map_err(BenchError::Backend)?
        {
            let metadata =
                std::fs::metadata(&gguf_path).map_err(|error| BenchError::Io(error.to_string()))?;
            gguf_size = metadata.len();
            let mut bytes = Vec::new();
            File::open(&gguf_path)
                .map_err(|error| BenchError::Io(error.to_string()))?
                .take(64 * 1024 * 1024)
                .read_to_end(&mut bytes)
                .map_err(|error| BenchError::Io(error.to_string()))?;
            ("source", String::from("source"), false, bytes, "model.gguf")
        } else if index_path.is_file() {
            (
                "source",
                String::from("source"),
                false,
                read_bounded_bytes(&index_path, &root, 64 * 1024 * 1024)?,
                "model.safetensors.index.json",
            )
        } else {
            (
                "source",
                String::from("source"),
                false,
                read_bounded_bytes(
                    &directory.join("model.safetensors"),
                    &root,
                    64 * 1024 * 1024,
                )?,
                "model.safetensors",
            )
        }
    };
    let config_bytes = read_bounded_bytes(&directory.join("config.json"), &root, 1024 * 1024)?;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash_label(&mut hash, kind);
    hash_label(&mut hash, &recipe);
    hash_bytes(&mut hash, &[u8::from(lossy)]);
    hash_label(&mut hash, manifest_name);
    hash_bytes(&mut hash, &manifest_bytes);
    hash_label(&mut hash, "config.json");
    hash_bytes(&mut hash, &config_bytes);
    if gguf_size != 0 {
        hash_label(&mut hash, "gguf_size");
        hash_bytes(&mut hash, &gguf_size.to_le_bytes());
    }
    Ok(ArtifactInfo {
        path: directory.display().to_string(),
        kind,
        recipe,
        lossy,
        manifest_hash: format!("fnv1a64:{hash:016x}"),
    })
}

struct MemoryObservation {
    peak_bytes: Option<u64>,
    rss_bytes: Option<u64>,
    source: String,
    reason: Option<String>,
}

fn parse_kib(text: &str) -> Option<u64> {
    let value = text.trim().parse::<u64>().ok()?;
    value.checked_mul(1024)
}

fn observe_memory() -> MemoryObservation {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            let mut peak = None;
            let mut rss = None;
            for line in status.lines() {
                if let Some(value) = line.strip_prefix("VmHWM:") {
                    peak = parse_kib(value.split_whitespace().next().unwrap_or(""));
                } else if let Some(value) = line.strip_prefix("VmRSS:") {
                    rss = parse_kib(value.split_whitespace().next().unwrap_or(""));
                }
            }
            let reason = if peak.is_none() || rss.is_none() {
                Some(String::from(
                    "memory peak or RSS was not reported by /proc/self/status",
                ))
            } else {
                None
            };
            return MemoryObservation {
                peak_bytes: peak,
                rss_bytes: rss,
                source: String::from("/proc/self/status"),
                reason,
            };
        }
        return MemoryObservation {
            peak_bytes: None,
            rss_bytes: None,
            source: String::from("/proc/self/status"),
            reason: Some(String::from("cannot read /proc/self/status")),
        };
    }
    #[cfg(target_os = "macos")]
    {
        let pid = std::process::id().to_string();
        let output = std::process::Command::new("/bin/ps")
            .args(["-o", "rss=", "-p", &pid])
            .output();
        let rss = output
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .and_then(|text| parse_kib(text.trim()));
        let reason = if rss.is_some() {
            String::from("peak RSS requires getrusage; current RSS observed via /bin/ps")
        } else {
            String::from("cannot observe RSS via /bin/ps")
        };
        return MemoryObservation {
            peak_bytes: None,
            rss_bytes: rss,
            source: String::from("/bin/ps -o rss="),
            reason: Some(reason),
        };
    }
    #[allow(unreachable_code)]
    {
        MemoryObservation {
            peak_bytes: None,
            rss_bytes: None,
            source: String::from("unavailable"),
            reason: Some(String::from("no supported host memory probe")),
        }
    }
}

fn chip_name(chip: &breeze_core::budget::Chip) -> &'static str {
    match chip {
        breeze_core::budget::Chip::M2Pro => "M2Pro",
        breeze_core::budget::Chip::M3Max => "M3Max",
        breeze_core::budget::Chip::Other => "Other",
    }
}

fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn number_u64(value: u64) -> OrderedJson {
    OrderedJson::Number(value.to_string())
}

fn optional_number_u64(value: Option<u64>) -> OrderedJson {
    match value {
        Some(value) => number_u64(value),
        None => OrderedJson::Null,
    }
}

fn number_f64(value: f64) -> OrderedJson {
    OrderedJson::Number(format!("{value}"))
}

fn optional_string(value: Option<String>) -> OrderedJson {
    match value {
        Some(value) => OrderedJson::String(value),
        None => OrderedJson::Null,
    }
}

fn empty_cache() -> OrderedJson {
    OrderedJson::Object(vec![
        (String::from("hits"), number_u64(0)),
        (String::from("hit_bytes"), number_u64(0)),
        (String::from("misses"), number_u64(0)),
    ])
}

fn empty_draft() -> OrderedJson {
    OrderedJson::Object(vec![
        (String::from("proposed"), number_u64(0)),
        (String::from("accepted"), number_u64(0)),
        (String::from("rejected"), number_u64(0)),
    ])
}

struct IterationSettings<'a> {
    arguments: &'a BenchArguments,
    hardware: &'a Hardware,
    artifact: &'a ArtifactInfo,
    stops: &'a [u32],
    block_start: Instant,
}

fn run_iteration<M: Model>(
    model: &mut M,
    settings: &IterationSettings<'_>,
    repetition: usize,
    cancel: &AtomicBool,
) -> Result<(OrderedJson, &'static str), BenchError> {
    let arguments = settings.arguments;
    let hardware = settings.hardware;
    let artifact = settings.artifact;
    let stops = settings.stops;
    let block_start = settings.block_start;
    let start_ns = elapsed_ns(block_start);
    let prompt = vec![2_u32; arguments.prompt_len];
    let mut state = model.start()?;
    let mut status = "completed";
    let mut stop_reason = "length";
    let mut first = None;
    let mut prefill_tokens = 0_usize;
    while prefill_tokens < prompt.len() {
        if cancel.load(Ordering::SeqCst) {
            status = "cancelled";
            stop_reason = "cancel";
            break;
        }
        let rest = &prompt[prefill_tokens..];
        let chunk = &rest[..next_batch(rest.len())];
        if chunk.len() == rest.len() {
            first = Some(model.candidates(&mut state, chunk)?[0].1);
        } else {
            model.prefill(&mut state, chunk)?;
        }
        prefill_tokens += chunk.len();
    }
    let prefill_end_ns = elapsed_ns(block_start);
    let mut token_times: Vec<u64> = Vec::new();
    let mut committed = 0_usize;
    if status != "cancelled" && prefill_tokens == arguments.prompt_len {
        let mut next = first.ok_or_else(|| {
            BenchError::InvalidInput(String::from("benchmark prompt must not be empty"))
        })?;
        while committed < arguments.gen_len {
            if cancel.load(Ordering::SeqCst) {
                status = "cancelled";
                stop_reason = "cancel";
                break;
            }
            if stops.contains(&next) {
                stop_reason = "stop";
                break;
            }
            if cancel.load(Ordering::SeqCst) {
                status = "cancelled";
                stop_reason = "cancel";
                break;
            }
            let timestamp = elapsed_ns(block_start);
            token_times.push(timestamp);
            committed += 1;
            if committed < arguments.gen_len {
                next = model.candidates(&mut state, &[next])?[0].1;
            }
        }
    }
    let end_ns = elapsed_ns(block_start);
    let first_token = token_times.first().copied();
    let ttft_ns = first_token.map(|value| value.saturating_sub(start_ns));
    let prefill_duration_ns = prefill_end_ns.saturating_sub(start_ns);
    let prefill_rate = if prefill_tokens > 0 && prefill_duration_ns > 0 {
        Some((prefill_tokens as f64) / ((prefill_duration_ns as f64) / 1_000_000_000.0))
    } else {
        None
    };
    let (decode_rate, decode_reason) = if committed < 2 {
        (
            None,
            Some(if status == "cancelled" {
                String::from("cancelled before two committed tokens")
            } else {
                String::from("fewer than two committed tokens")
            }),
        )
    } else if let (Some(first), Some(last)) = (token_times.first(), token_times.last()) {
        if last > first {
            let elapsed_seconds = ((last - first) as f64) / 1_000_000_000.0;
            (Some(((committed - 1) as f64) / elapsed_seconds), None)
        } else {
            (None, Some(String::from("token timestamps did not advance")))
        }
    } else {
        (None, Some(String::from("fewer than two committed tokens")))
    };
    let memory = observe_memory();
    let mut token_json = Vec::with_capacity(token_times.len());
    for timestamp in &token_times {
        token_json.push(number_u64(*timestamp));
    }
    let gpu_label = match hardware.gpu_cores {
        Some(value) => format!("gpu{value}"),
        None => String::from("gpu-unknown"),
    };
    let record = OrderedJson::Object(vec![
        (String::from("schema_version"), number_u64(1)),
        (
            String::from("machine"),
            OrderedJson::String(format!(
                "{}-ram{}-{}",
                chip_name(&hardware.chip),
                hardware.physical_ram.as_u64(),
                gpu_label
            )),
        ),
        (
            String::from("workload"),
            OrderedJson::String(format!(
                "cli-bench-{}-{}",
                arguments.prompt_len, arguments.gen_len
            )),
        ),
        (String::from("block"), number_u64(0)),
        (
            String::from("engine"),
            OrderedJson::String(String::from("breeze")),
        ),
        (String::from("repetition"), number_u64(repetition as u64)),
        (
            String::from("manifest_hash"),
            OrderedJson::String(String::from(artifact.manifest_hash.as_str())),
        ),
        (
            String::from("status"),
            OrderedJson::String(String::from(status)),
        ),
        (
            String::from("timestamps_ns"),
            OrderedJson::Object(vec![
                (String::from("start"), number_u64(start_ns)),
                (String::from("prefill_end"), number_u64(prefill_end_ns)),
                (
                    String::from("first_token"),
                    optional_number_u64(first_token),
                ),
                (String::from("end"), number_u64(end_ns)),
                (String::from("tokens"), OrderedJson::Array(token_json)),
            ]),
        ),
        (
            String::from("counts"),
            OrderedJson::Object(vec![
                (
                    String::from("prompt_tokens"),
                    number_u64(arguments.prompt_len as u64),
                ),
                (
                    String::from("prefill_tokens"),
                    number_u64(prefill_tokens as u64),
                ),
                (
                    String::from("committed_tokens"),
                    number_u64(committed as u64),
                ),
                (String::from("decode_tokens"), number_u64(committed as u64)),
                (
                    String::from("requested_tokens"),
                    number_u64(arguments.gen_len as u64),
                ),
                (
                    String::from("stop_reason"),
                    OrderedJson::String(String::from(stop_reason)),
                ),
                (
                    String::from("cancelled"),
                    OrderedJson::Bool(status == "cancelled"),
                ),
            ]),
        ),
        (
            String::from("rates"),
            OrderedJson::Object(vec![
                (String::from("ttft_ns"), optional_number_u64(ttft_ns)),
                (
                    String::from("prefill_tokens_per_second"),
                    match prefill_rate {
                        Some(value) => number_f64(value),
                        None => OrderedJson::Null,
                    },
                ),
                (
                    String::from("decode_tokens_per_second"),
                    match decode_rate {
                        Some(value) => number_f64(value),
                        None => OrderedJson::Null,
                    },
                ),
                (
                    String::from("decode_rate_reason"),
                    optional_string(decode_reason),
                ),
            ]),
        ),
        (
            String::from("memory"),
            OrderedJson::Object(vec![
                (
                    String::from("peak_bytes"),
                    optional_number_u64(memory.peak_bytes),
                ),
                (
                    String::from("rss_bytes"),
                    optional_number_u64(memory.rss_bytes),
                ),
                (String::from("source"), OrderedJson::String(memory.source)),
                (String::from("reason"), optional_string(memory.reason)),
            ]),
        ),
        (String::from("cache"), empty_cache()),
        (String::from("draft"), empty_draft()),
        (
            String::from("device"),
            OrderedJson::Object(vec![
                (
                    String::from("chip"),
                    OrderedJson::String(String::from(chip_name(&hardware.chip))),
                ),
                (
                    String::from("physical_ram_bytes"),
                    number_u64(hardware.physical_ram.as_u64()),
                ),
                (
                    String::from("gpu_cores"),
                    optional_number_u64(hardware.gpu_cores.map(u64::from)),
                ),
                (
                    String::from("unified_memory"),
                    OrderedJson::Bool(hardware.unified_memory),
                ),
                (
                    String::from("metal_device"),
                    OrderedJson::Bool(hardware.metal_device),
                ),
            ]),
        ),
        (
            String::from("artifact"),
            OrderedJson::Object(vec![
                (
                    String::from("path"),
                    OrderedJson::String(String::from(artifact.path.as_str())),
                ),
                (
                    String::from("kind"),
                    OrderedJson::String(String::from(artifact.kind)),
                ),
                (
                    String::from("recipe"),
                    OrderedJson::String(String::from(artifact.recipe.as_str())),
                ),
                (String::from("lossy"), OrderedJson::Bool(artifact.lossy)),
            ]),
        ),
        (String::from("meter_trace_id"), OrderedJson::Null),
        (String::from("power_watts"), OrderedJson::Null),
        (String::from("energy_joules"), OrderedJson::Null),
        (
            String::from("measurement_reason"),
            OrderedJson::String(String::from("no power meter configured")),
        ),
        (String::from("errors"), OrderedJson::Array(Vec::new())),
    ]);
    Ok((record, status))
}

fn run_loaded_model<M: Model>(
    mut model: M,
    arguments: &BenchArguments,
    hardware_info: &Hardware,
    artifact: &ArtifactInfo,
    stops: &[u32],
    stdout: &mut dyn Write,
) -> Result<(), BenchError> {
    let block_start = Instant::now();
    for repetition in 0..arguments.runs {
        let cancel = AtomicBool::new(false);
        let settings = IterationSettings {
            arguments,
            hardware: hardware_info,
            artifact,
            stops,
            block_start,
        };
        let (record, status) = run_iteration(&mut model, &settings, repetition, &cancel)?;
        if arguments.json {
            let mut text = String::new();
            record.render_json(&mut text);
            writeln!(stdout, "{text}").map_err(|error| BenchError::Io(error.to_string()))?;
        } else {
            writeln!(
                stdout,
                "bench repetition={repetition} artifact={} status={status}",
                artifact.path
            )
            .map_err(|error| BenchError::Io(error.to_string()))?;
        }
    }
    Ok(())
}

fn execute(
    arguments: &BenchArguments,
    hardware: Option<&Hardware>,
    stdout: &mut dyn Write,
) -> Result<(), BenchError> {
    let artifact = inspect_artifact(&arguments.model)?;
    let hardware_info: &Hardware = match hardware {
        Some(hardware) => hardware,
        None => crate::backend::host_hardware().map_err(BenchError::Backend)?,
    };
    let muse = is_muse_model(&arguments.model).map_err(BenchError::Backend)?;
    if muse {
        let stops: Vec<u32> = muse_stop_token_ids()
            .iter()
            .map(|token| token.value())
            .collect();
        #[cfg(target_os = "macos")]
        {
            let metal = match std::env::var("BREEZE_MUSE_BACKEND") {
                Ok(value) => value != "cpu",
                Err(_) => true,
            };
            if metal {
                match crate::muse_gpu::load_muse_gpu(&arguments.model, arguments.context) {
                    Ok(loaded) => {
                        return run_loaded_model(
                            loaded.model,
                            arguments,
                            hardware_info,
                            &artifact,
                            &stops,
                            stdout,
                        );
                    }
                    Err(error)
                        if std::env::var("BREEZE_MUSE_BACKEND").ok().as_deref()
                            == Some("metal") =>
                    {
                        return Err(BenchError::Backend(error));
                    }
                    Err(error) => eprintln!("Metal failed, running on the CPU instead: {error}"),
                }
            }
        }
        let loaded = load_muse(&arguments.model).map_err(BenchError::Backend)?;
        return run_loaded_model(
            loaded.model,
            arguments,
            hardware_info,
            &artifact,
            &stops,
            stdout,
        );
    }
    let loaded = match hardware {
        Some(hardware) => load_source_with_hardware(
            &arguments.model,
            arguments.context,
            arguments.allow_lossy,
            hardware,
            &arguments.budget,
        )?,
        None => load_source_with_budget(
            &arguments.model,
            arguments.context,
            arguments.allow_lossy,
            &arguments.budget,
        )?,
    };
    let stops: Vec<u32> = stop_token_ids().iter().map(|token| token.value()).collect();
    run_loaded_model(loaded, arguments, hardware_info, &artifact, &stops, stdout)
}

fn run_inner(
    arguments: &[String],
    hardware: Option<&Hardware>,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> u8 {
    match parse_bench_arguments(arguments) {
        BenchParse::Help => {
            let _ = write!(stdout, "{BENCH_USAGE}");
            0
        }
        BenchParse::Error(error) => {
            let _ = writeln!(stderr, "breeze: {error}");
            let _ = write!(stderr, "{BENCH_USAGE}");
            2
        }
        BenchParse::Run(parsed) => match execute(&parsed, hardware, stdout) {
            Ok(()) => 0,
            Err(error) => {
                let _ = writeln!(stderr, "breeze: {error}");
                1
            }
        },
    }
}

/// Execute the `bench` command with explicit streams and return an exit code.
pub fn run_command(arguments: &[String], stdout: &mut dyn Write, stderr: &mut dyn Write) -> u8 {
    run_inner(arguments, None, stdout, stderr)
}

/// Test/embedder entry point with explicit host hardware and offline adapter.
pub fn run_command_with_hardware(
    arguments: &[String],
    hardware: &Hardware,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> u8 {
    run_inner(arguments, Some(hardware), stdout, stderr)
}

/// Execute `breeze bench` from the binary entry point.
pub fn run_cli(arguments: &[String]) -> ExitCode {
    let mut stdout = std::io::stdout();
    let mut stderr = std::io::stderr();
    match run_command(arguments, &mut stdout, &mut stderr) {
        0 => ExitCode::SUCCESS,
        2 => ExitCode::from(2),
        _ => ExitCode::from(1),
    }
}
