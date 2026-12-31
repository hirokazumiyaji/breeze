//! `breeze run` command and serial generation loop.

use std::fmt;
use std::io::{BufRead, Write};
use std::mem::take;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

use breeze_core::budget::{Hardware, Options};
use breeze_metal as _;
use breeze_models::Model;
use breeze_models::qwen4::forward::Qwen4State;

use crate::backend::{BackendError, load_source_with_budget, load_source_with_hardware};
use crate::generate::{FinishReason, GenerateError, Prompt, StateCursor, Worker};
use crate::muse_backend::{is_muse_model, load_muse};
use crate::muse_gguf::recommended_sampling;
use crate::muse_tokenizer::{MuseTokenizer, ReasoningEffort, ReplyText};
use crate::options::parse_options;
use crate::sampling::{Reply, Sampling};
use crate::tokenizer::{Message, TokenId, Utf8Decoder, encode_chat, stop_token_ids};

const RUN_USAGE: &str = "\
Usage: breeze run MODEL [OPTIONS]

Options:
  -p, --prompt TEXT    One-shot user prompt (otherwise read lines interactively)
      --max-tokens N   Maximum generated tokens (default: 256)
      --context N      Maximum context positions (default: 8192)
      --prefix-cache   Reuse the conversation in memory (Muse Metal, local use)
      --reasoning-effort LEVEL
                       Muse reasoning: low, medium, high or xhigh (default)
      --kv bf16        KV precision (q8 is unavailable in this build)
      --profile NAME   Explicit EcoStream or BalancedFast admission profile
      --cap SIZE       Explicit admission cap (alias --max-mem)
      --max-mem SIZE   Explicit admission cap
      --measured-empty-process-peak SIZE
                       Measured empty-process peak for headroom admission
      --allow-lossy    Allow a lossy converted artifact
  -h, --help           Show this help and exit

Unavailable in this build: --idle-evict, --mtp-depth, --offload-ple
";

/// Argument parsing outcomes.
pub enum RunParse {
    Help,
    Error(String),
    Run(RunArguments),
}

/// Parsed `breeze run` arguments.
pub struct RunArguments {
    pub model: PathBuf,
    pub prompt: Option<String>,
    pub max_tokens: usize,
    pub context: usize,
    pub allow_lossy: bool,
    pub prefix_cache: bool,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub budget: Options,
}

fn parse_positive(text: &str, option: &str) -> Result<usize, String> {
    let value = text
        .parse::<usize>()
        .map_err(|_| format!("invalid value for {option}: {text}"))?;
    if value == 0 {
        return Err(format!("{option} must be positive"));
    }
    Ok(value)
}

/// Parse `breeze run` arguments (not including the `run` word).
pub fn parse_run_arguments(arguments: &[String]) -> RunParse {
    let mut model: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut max_tokens = 256_usize;
    let mut context = 8192_usize;
    let mut allow_lossy = false;
    let mut prefix_cache = false;
    let mut reasoning_effort = None;
    let mut max_tokens_set = false;
    let mut context_set = false;
    let mut kv_set = false;
    let mut help = false;
    let mut budget_args: Vec<String> = Vec::new();
    let mut index = 0_usize;
    while index < arguments.len() {
        let argument = &arguments[index];
        index += 1;
        match argument.as_str() {
            "-h" | "--help" => help = true,
            "-p" | "--prompt" => {
                if prompt.is_some() {
                    return RunParse::Error(String::from("duplicate option: prompt"));
                }
                let Some(value) = arguments.get(index) else {
                    return RunParse::Error(String::from("missing value for prompt"));
                };
                index += 1;
                prompt = Some(String::from(value.as_str()));
            }
            "--max-tokens" => {
                if max_tokens_set {
                    return RunParse::Error(String::from("duplicate option: max-tokens"));
                }
                max_tokens_set = true;
                let Some(value) = arguments.get(index) else {
                    return RunParse::Error(String::from("missing value for max-tokens"));
                };
                index += 1;
                match parse_positive(value, "max-tokens") {
                    Ok(parsed) => max_tokens = parsed,
                    Err(error) => return RunParse::Error(error),
                }
            }
            "--context" => {
                if context_set {
                    return RunParse::Error(String::from("duplicate option: context"));
                }
                context_set = true;
                let Some(value) = arguments.get(index) else {
                    return RunParse::Error(String::from("missing value for context"));
                };
                index += 1;
                match parse_positive(value, "context") {
                    Ok(parsed) => context = parsed,
                    Err(error) => return RunParse::Error(error),
                }
            }
            "--profile" | "--cap" | "--max-mem" | "--measured-empty-process-peak" => {
                let Some(value) = arguments.get(index) else {
                    return RunParse::Error(format!("missing value for {argument}"));
                };
                index += 1;
                budget_args.push(String::from(argument.as_str()));
                budget_args.push(String::from(value.as_str()));
            }
            "--allow-lossy" => allow_lossy = true,
            "--kv" => {
                if kv_set {
                    return RunParse::Error(String::from("duplicate option: kv"));
                }
                kv_set = true;
                let Some(value) = arguments.get(index) else {
                    return RunParse::Error(String::from("missing value for kv"));
                };
                index += 1;
                match value.as_str() {
                    "bf16" => {}
                    "q8" => {
                        return RunParse::Error(String::from(
                            "--kv q8 is unavailable in this build",
                        ));
                    }
                    other => {
                        return RunParse::Error(format!("invalid value for kv: {other}"));
                    }
                }
            }
            "--prefix-cache" => {
                if prefix_cache {
                    return RunParse::Error(String::from("duplicate option: prefix-cache"));
                }
                prefix_cache = true;
            }
            "--reasoning-effort" => {
                if reasoning_effort.is_some() {
                    return RunParse::Error(String::from("duplicate option: reasoning-effort"));
                }
                let Some(value) = arguments.get(index) else {
                    return RunParse::Error(String::from("missing value for reasoning-effort"));
                };
                index += 1;
                match value.parse::<ReasoningEffort>() {
                    Ok(effort) => reasoning_effort = Some(effort),
                    Err(error) => return RunParse::Error(String::from(error)),
                }
            }
            "--mtp-depth" | "--offload-ple" | "--idle-evict" => {
                return RunParse::Error(format!("{argument} is unavailable in this build"));
            }
            option if option.starts_with('-') => {
                return RunParse::Error(format!("unknown option: {option}"));
            }
            value => {
                if model.is_some() {
                    return RunParse::Error(String::from("more than one model path was given"));
                }
                model = Some(PathBuf::from(value));
            }
        }
    }
    if help {
        return RunParse::Help;
    }
    let budget = match parse_options(&budget_args) {
        Ok(budget) => budget,
        Err(error) => return RunParse::Error(error.to_string()),
    };
    let Some(model) = model else {
        return RunParse::Error(String::from("missing model path"));
    };
    if prompt.as_deref() == Some("") {
        return RunParse::Error(String::from("prompt must not be empty"));
    }
    RunParse::Run(RunArguments {
        model,
        prompt,
        max_tokens,
        context,
        allow_lossy,
        prefix_cache,
        reasoning_effort,
        budget,
    })
}

/// Errors from one run request.
#[derive(Debug)]
pub enum RunError {
    InvalidInput(&'static str),
    Backend(BackendError),
    Encode(String),
    Generate(GenerateError),
    Decode(String),
    Io(String),
}

impl fmt::Display for RunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(detail) => formatter.write_str(detail),
            Self::Backend(error) => write!(formatter, "{error}"),
            Self::Encode(error) => write!(formatter, "tokenizer failed: {error}"),
            Self::Generate(error) => write!(formatter, "{error}"),
            Self::Decode(error) => write!(formatter, "decoding failed: {error}"),
            Self::Io(error) => write!(formatter, "I/O failed: {error}"),
        }
    }
}

impl std::error::Error for RunError {}

impl From<BackendError> for RunError {
    fn from(error: BackendError) -> Self {
        Self::Backend(error)
    }
}

impl From<GenerateError> for RunError {
    fn from(error: GenerateError) -> Self {
        Self::Generate(error)
    }
}

pub(crate) fn decode_visible(
    tokens: &[u32],
    finish_reason: FinishReason,
) -> Result<String, RunError> {
    let mut decoder = Utf8Decoder::new();
    let mut text = String::new();
    for token in tokens {
        decoder
            .push_token(TokenId::new(*token), &mut text)
            .map_err(|error| RunError::Decode(error.to_string()))?;
    }
    if finish_reason == FinishReason::Stop {
        decoder
            .finish()
            .map_err(|error| RunError::Decode(error.to_string()))?;
    }
    Ok(text)
}

fn encode_user(prompt: &str) -> Result<Vec<u32>, RunError> {
    let messages = [Message::user(prompt)];
    let tokens =
        encode_chat(&messages, &[]).map_err(|error| RunError::Encode(error.to_string()))?;
    let mut values = Vec::with_capacity(tokens.len());
    for token in tokens {
        values.push(token.value());
    }
    Ok(values)
}

fn run_once<M: Model<State = Qwen4State>>(
    worker: &Worker<M>,
    prompt_ids: &[u32],
    max_tokens: usize,
    cancel: &AtomicBool,
) -> Result<String, RunError> {
    let stops = stop_token_ids();
    let mut stop_values = Vec::with_capacity(stops.len());
    for token in stops {
        stop_values.push(token.value());
    }
    let generated = worker.run(prompt_ids, max_tokens, &stop_values, cancel)?;
    let crate::generate::Generated {
        tokens,
        finish_reason,
        ..
    } = generated;
    decode_visible(&tokens, finish_reason)
}

fn encode_muse_chat(
    tokenizer: &MuseTokenizer,
    messages: &[Message],
    add_generation_prompt: bool,
    reasoning_effort: &ReasoningEffort,
) -> Result<Vec<u32>, RunError> {
    let tokens = tokenizer
        .encode_chat(messages, &[], add_generation_prompt, None, reasoning_effort)
        .map_err(|error| RunError::Encode(error.to_string()))?;
    Ok(tokens.iter().map(|token| token.value()).collect())
}

pub(crate) fn muse_metal_enabled() -> bool {
    cfg!(target_os = "macos") && std::env::var("BREEZE_MUSE_BACKEND").as_deref() != Ok("cpu")
}

pub(crate) const PREFIX_CACHE_ERROR: &str = "--prefix-cache requires Muse on Metal";
pub(crate) const REASONING_EFFORT_ERROR: &str = "--reasoning-effort requires Muse";

fn publish(output: &mut dyn Write, text: &str) -> std::io::Result<()> {
    output.write_all(text.as_bytes())?;
    output.flush()
}

fn run_muse_model<M>(
    model: M,
    tokenizer: &MuseTokenizer,
    sampling: &Sampling,
    arguments: &RunArguments,
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> Result<(), RunError>
where
    M: Model + Send,
    M::State: StateCursor + Send,
{
    let worker = Worker::new(model);
    let cancel = AtomicBool::new(false);
    let default = ReasoningEffort::default();
    let effort = arguments.reasoning_effort.as_ref().unwrap_or(&default);
    let mut respond = |messages: &[Message]| -> Result<String, RunError> {
        let prompt = encode_muse_chat(tokenizer, messages, true, effort)?;
        let mut response = String::new();
        let mut reasoning = false;
        let mut write_error = None;
        let result = worker.stream_muse(
            tokenizer,
            Prompt::text(&prompt),
            arguments.max_tokens,
            Reply::new(sampling),
            &cancel,
            |text| {
                let written = match text {
                    ReplyText::Reasoning(delta) => {
                        reasoning = true;
                        publish(stderr, &delta)
                    }
                    ReplyText::Content(delta) | ReplyText::Call { body: delta, .. } => {
                        response.push_str(&delta);
                        let gap = if take(&mut reasoning) { "\n\n" } else { "" };
                        publish(stderr, gap).and_then(|_| publish(stdout, &delta))
                    }
                };
                write_error = written.err();
                write_error.is_none()
            },
        );
        if let Some(error) = write_error {
            return Err(RunError::Io(error.to_string()));
        }
        let (generated, _) = result?;
        if response.is_empty() && generated.finish_reason == FinishReason::Length {
            writeln!(
                stderr,
                "\nbreeze: --max-tokens {} ended the reply before its answer",
                arguments.max_tokens
            )
            .map_err(|error| RunError::Io(error.to_string()))?;
        }
        if !response.is_empty() || arguments.prompt.is_none() {
            writeln!(stdout)
                .and_then(|_| stdout.flush())
                .map_err(|error| RunError::Io(error.to_string()))?;
        }
        Ok(response)
    };
    if let Some(prompt) = &arguments.prompt {
        respond(&[Message::user(prompt.as_str())])?;
        return Ok(());
    }
    let mut messages: Vec<Message> = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        let read = worker
            .ready_while(|| stdin.read_line(&mut line))
            .map_err(|error| RunError::Io(error.to_string()))?;
        if read == 0 {
            break;
        }
        let user_text = line.trim_end_matches(['\r', '\n']);
        if user_text.is_empty() {
            return Err(RunError::InvalidInput("user input must not be empty"));
        }
        messages.push(Message::user(user_text));
        let response = respond(&messages)?;
        messages.push(Message::assistant(response));
        // The next turn starts with this text, and the user is still reading.
        worker.read_ahead(&encode_muse_chat(tokenizer, &messages, false, effort)?)?;
    }
    Ok(())
}

fn execute_muse(
    arguments: &RunArguments,
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> Result<(), RunError> {
    let sampling = recommended_sampling(&arguments.model)?;
    #[cfg(target_os = "macos")]
    let strict_metal = arguments.prefix_cache
        || std::env::var("BREEZE_MUSE_BACKEND").ok().as_deref() == Some("metal");
    #[cfg(target_os = "macos")]
    if muse_metal_enabled() {
        match crate::muse_gpu::load_muse_gpu_with_cache(
            &arguments.model,
            arguments.context,
            arguments.prefix_cache.then_some(arguments.context),
        ) {
            Ok(loaded) => {
                return run_muse_model(
                    loaded.model,
                    &loaded.tokenizer,
                    &sampling,
                    arguments,
                    stdin,
                    stdout,
                    stderr,
                );
            }
            Err(error) if strict_metal => return Err(RunError::Backend(error)),
            Err(error) => eprintln!("Metal failed, running on the CPU instead: {error}"),
        }
    }
    let loaded = load_muse(&arguments.model)?;
    run_muse_model(
        loaded.model,
        &loaded.tokenizer,
        &sampling,
        arguments,
        stdin,
        stdout,
        stderr,
    )
}

fn execute(
    arguments: &RunArguments,
    hardware: Option<&Hardware>,
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> Result<(), RunError> {
    let muse = is_muse_model(&arguments.model)?;
    if arguments.prefix_cache && !(muse && muse_metal_enabled()) {
        return Err(RunError::InvalidInput(PREFIX_CACHE_ERROR));
    }
    if muse {
        return execute_muse(arguments, stdin, stdout, stderr);
    }
    if arguments.reasoning_effort.is_some() {
        return Err(RunError::InvalidInput(REASONING_EFFORT_ERROR));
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
    let worker = Worker::new(loaded);
    let cancel = AtomicBool::new(false);
    if let Some(prompt) = &arguments.prompt {
        let prompt_ids = encode_user(prompt)?;
        let text = run_once(&worker, &prompt_ids, arguments.max_tokens, &cancel)?;
        if !text.is_empty() {
            writeln!(stdout, "{text}").map_err(|error| RunError::Io(error.to_string()))?;
        }
        stdout
            .flush()
            .map_err(|error| RunError::Io(error.to_string()))?;
        return Ok(());
    }
    let mut messages: Vec<Message> = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        let read = stdin
            .read_line(&mut line)
            .map_err(|error| RunError::Io(error.to_string()))?;
        if read == 0 {
            break;
        }
        let user_text = line.trim_end_matches(['\r', '\n']);
        if user_text.is_empty() {
            return Err(RunError::InvalidInput("user input must not be empty"));
        }
        messages.push(Message::user(user_text));
        let tokens =
            encode_chat(&messages, &[]).map_err(|error| RunError::Encode(error.to_string()))?;
        let mut prompt_ids = Vec::with_capacity(tokens.len());
        for token in tokens {
            prompt_ids.push(token.value());
        }
        let response = run_once(&worker, &prompt_ids, arguments.max_tokens, &cancel)?;
        writeln!(stdout, "{response}").map_err(|error| RunError::Io(error.to_string()))?;
        stdout
            .flush()
            .map_err(|error| RunError::Io(error.to_string()))?;
        messages.push(Message::assistant(response));
    }
    Ok(())
}

fn run_command_inner(
    arguments: &[String],
    hardware: Option<&Hardware>,
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> u8 {
    match parse_run_arguments(arguments) {
        RunParse::Help => {
            let _ = write!(stdout, "{RUN_USAGE}");
            0
        }
        RunParse::Error(error) => {
            let _ = writeln!(stderr, "breeze: {error}");
            let _ = write!(stderr, "{RUN_USAGE}");
            2
        }
        RunParse::Run(parsed) => match execute(&parsed, hardware, stdin, stdout, stderr) {
            Ok(()) => 0,
            Err(error) => {
                let _ = writeln!(stderr, "breeze: {error}");
                1
            }
        },
    }
}

/// Execute the `run` command with explicit streams and return an exit code.
pub fn run_command(
    arguments: &[String],
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> u8 {
    run_command_inner(arguments, None, stdin, stdout, stderr)
}

/// Test/embedder entry point with explicit host hardware and offline adapter.
pub fn run_command_with_hardware(
    arguments: &[String],
    hardware: &Hardware,
    stdin: &mut dyn BufRead,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> u8 {
    run_command_inner(arguments, Some(hardware), stdin, stdout, stderr)
}

/// Entry point for the binary's `run` subcommand.
pub fn run_cli(arguments: &[String]) -> ExitCode {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let stderr = std::io::stderr();
    let mut stdin_lock = stdin.lock();
    let mut stdout_lock = stdout.lock();
    let mut stderr_lock = stderr.lock();
    let code = run_command(
        arguments,
        &mut stdin_lock,
        &mut stdout_lock,
        &mut stderr_lock,
    );
    if code == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(code)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Read};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::*;
    use crate::generate::ScriptedModel;
    use crate::muse_tokenizer::{REPLY, STRENGTH_512, reply_tokenizer};

    #[derive(Default)]
    struct Output {
        bytes: Vec<u8>,
        flushes: Vec<usize>,
    }

    impl Write for Output {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes.push(self.bytes.len());
            Ok(())
        }
    }

    fn run_script(
        reply: impl FnMut(&[u32], usize) -> Vec<u32> + Send,
        options: &[&str],
        input: &str,
    ) -> (Output, String) {
        run_model(ScriptedModel::new(reply), options, &mut input.as_bytes())
    }

    fn run_model(
        model: ScriptedModel<impl FnMut(&[u32], usize) -> Vec<u32> + Send>,
        options: &[&str],
        input: &mut dyn BufRead,
    ) -> (Output, String) {
        let mut arguments = vec![String::from("model")];
        arguments.extend(options.iter().map(|option| String::from(*option)));
        let RunParse::Run(arguments) = parse_run_arguments(&arguments) else {
            panic!("invalid options {options:?}");
        };
        let mut stdout = Output::default();
        let mut stderr = Vec::new();
        run_muse_model(
            model,
            &reply_tokenizer(),
            &Sampling::GREEDY,
            &arguments,
            input,
            &mut stdout,
            &mut stderr,
        )
        .unwrap();
        (stdout, String::from_utf8(stderr).unwrap())
    }
    #[test]
    fn muse_sends_the_answer_and_the_reasoning_to_different_streams() {
        let (stdout, stderr) = run_script(|_, _| REPLY.into(), &["-p", "a"], "");
        assert_eq!(String::from_utf8(stdout.bytes).unwrap(), "あa\n");
        assert_eq!(stdout.flushes, [3, 4, 5]);
        assert_eq!(stderr, "aa\n\n");
    }

    #[test]
    fn muse_chats_remember_answers_without_the_reasoning() {
        let mut remembered = Vec::new();
        let reply = |prompt: &[u32], _| {
            assert!(!prompt.contains(&200_007));
            let answer = [200_023, 1, 2, 3, 0, 200_008];
            remembered.push(prompt.windows(6).filter(|ids| *ids == answer).count());
            REPLY.into()
        };
        let (stdout, _) = run_script(reply, &[], "a\na\n");
        assert_eq!(String::from_utf8(stdout.bytes).unwrap(), "あa\nあa\n");
        assert_eq!(remembered, [0, 1]);
    }

    #[test]
    fn muse_reads_an_answer_ahead_of_the_next_question() {
        let mut unread = Vec::new();
        let reply = |prompt: &[u32], cached| {
            unread.push(prompt.len() - cached);
            [&REPLY[..], &[0; 200]].concat()
        };
        run_script(reply, &[], "a\na\n");
        assert!(unread[1] < 100, "{unread:?}");
    }

    /// Leaves the chat after the model has used its memory twice.
    struct SlowUser(&'static AtomicUsize);

    impl Read for SlowUser {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            let started = Instant::now();
            while self.0.load(Ordering::SeqCst) < 2 {
                assert!(started.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(0)
        }
    }

    #[test]
    fn muse_stays_ready_while_the_user_types() {
        let model = ScriptedModel::new(|_: &[u32], _| REPLY.into());
        let user = SlowUser(model.touches);
        run_model(model, &[], &mut BufReader::new(user));
    }

    #[test]
    fn muse_reasons_as_long_as_the_option_says() {
        let mut strong = Vec::new();
        for options in [&["-p", "a"][..], &["-p", "a", "--reasoning-effort", "low"]] {
            let reply = |prompt: &[u32], _| {
                strong.push(prompt.contains(&STRENGTH_512));
                REPLY.into()
            };
            run_script(reply, options, "");
        }
        assert_eq!(strong, [true, false]);
    }

    #[test]
    fn muse_explains_a_reply_that_ends_before_the_answer() {
        let options = ["-p", "a", "--max-tokens", "4"];
        let (stdout, stderr) = run_script(|_, _| REPLY.into(), &options, "");
        assert!(stdout.bytes.is_empty());
        assert_eq!(
            stderr,
            "aa\nbreeze: --max-tokens 4 ended the reply before its answer\n"
        );
    }
}
