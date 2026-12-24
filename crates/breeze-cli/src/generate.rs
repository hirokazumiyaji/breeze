//! Greedy generation and single-worker execution.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[cfg(feature = "structured")]
use crate::grammar::{Constraint, ConstraintError, TokenMask, forced_span_with_mask};
use crate::muse_tokenizer::{
    MUSE_START_ID, MuseTokenizer, MuseTokenizerError, ReplyDecoder, ReplyText,
};
#[cfg(feature = "structured")]
use crate::speculate::{consume_forced_token, verify_constrained_candidate};
use breeze_core::session::{Command, Session, decide};
use breeze_models::Logits;
use breeze_models::Model;
use breeze_models::ModelError;
use breeze_models::muse_glimmer::forward::MuseState;
use breeze_models::qwen4::forward::Qwen4State;
#[cfg(feature = "structured")]
use breeze_models::qwen4::mtp::SpeculativeState;

pub(crate) const PREFILL_BATCH: usize = 512;
pub(crate) const PROMPT_TILE: usize = 64;
/// Copies of this much text are right as often as a draft model's guesses.
const RELIABLE_MATCH: usize = 8;

/// Muse runs whole tiles of 64 prompt tokens on other kernels than smaller
/// batches, which round differently. Giving the tail its own batch keeps results
/// the same when a cached prefix ends on a tile boundary.
pub(crate) fn next_batch(remaining: usize) -> usize {
    if remaining < PROMPT_TILE {
        remaining
    } else {
        remaining.min(PREFILL_BATCH) / PROMPT_TILE * PROMPT_TILE
    }
}

/// Why generation finished.
#[derive(Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

/// Measured phase timings for one generation request.
pub struct GenerationTimings {
    pub cached_prompt_tokens: usize,
    pub prefill_ns: u64,
    pub ttft_ns: Option<u64>,
    pub decode_ns: u64,
    pub total_ns: u64,
}

/// Committed generation result.
pub struct Generated {
    pub tokens: Vec<u32>,
    pub stop_token: Option<u32>,
    pub completion_tokens: usize,
    pub finish_reason: FinishReason,
}

/// Generation failures.
#[derive(Debug, PartialEq, Eq)]
pub enum GenerateError {
    InvalidInput,
    ContextOverflow,
    Model(ModelError),
    NonFinite,
    Decode(String),
    Cancelled,
    #[cfg(feature = "structured")]
    EmptyMask,
    #[cfg(feature = "structured")]
    Constraint(ConstraintError),
}

impl fmt::Display for GenerateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput => formatter.write_str("generation input is invalid"),
            Self::ContextOverflow => formatter.write_str("prompt and output exceed context"),
            Self::Model(error) => write!(formatter, "model failed: {error}"),
            Self::NonFinite => formatter.write_str("model produced non-finite logits"),
            Self::Decode(error) => write!(formatter, "decoding failed: {error}"),
            Self::Cancelled => formatter.write_str("generation was cancelled"),
            #[cfg(feature = "structured")]
            Self::EmptyMask => formatter.write_str("constraint permits no token"),
            #[cfg(feature = "structured")]
            Self::Constraint(error) => write!(formatter, "constraint failed: {error}"),
        }
    }
}

impl std::error::Error for GenerateError {}

impl From<ModelError> for GenerateError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

#[cfg(feature = "structured")]
impl From<ConstraintError> for GenerateError {
    fn from(error: ConstraintError) -> Self {
        Self::Constraint(error)
    }
}

/// Choose the largest finite logit among the permitted prefix IDs.
pub fn greedy_token_masked(logits: &Logits, valid_count: usize) -> Result<u32, GenerateError> {
    logits
        .greedy_monotonic(valid_count, std::convert::identity)
        .map_err(greedy_error)
}

fn greedy_error(error: ModelError) -> GenerateError {
    match error {
        ModelError::NonFinite => GenerateError::NonFinite,
        ModelError::InvalidInput => GenerateError::InvalidInput,
        other => GenerateError::Model(other),
    }
}

/// Per-model generation state exposes its committed position.
pub trait StateCursor {
    fn cursor(&self) -> usize;

    /// Go on after `position` tokens of an earlier request. The KV cache is a ring
    /// of `context_limit` slots, rounded up to a whole `PROMPT_TILE`, and the
    /// first token is in slot `origin`. False if the model does not keep them.
    fn resume(&mut self, _origin: usize, _position: usize) -> bool {
        false
    }
}

impl StateCursor for Qwen4State {
    fn cursor(&self) -> usize {
        Qwen4State::cursor(self)
    }
}

impl StateCursor for MuseState {
    fn cursor(&self) -> usize {
        self.position()
    }
}

#[cfg(target_os = "macos")]
impl StateCursor for crate::muse_metal_forward::MuseMetalState {
    fn cursor(&self) -> usize {
        self.position()
    }
}

#[cfg(target_os = "macos")]
impl StateCursor for crate::muse_gpu::MuseGpuState {
    fn cursor(&self) -> usize {
        self.position()
    }

    fn resume(&mut self, origin: usize, position: usize) -> bool {
        self.resume_at(origin, position)
    }
}

/// Choose the largest finite logit, breaking ties by smallest token ID.
pub fn greedy_token(logits: &Logits) -> Result<u32, GenerateError> {
    greedy_token_masked(logits, logits.len())
}

/// Generate greedily from token IDs using the pure transition API.
pub fn generate_greedy<M, S>(
    model: &mut M,
    state: &mut S,
    prompt: &[u32],
    max_tokens: usize,
    stop_ids: &[u32],
    cancel: &AtomicBool,
) -> Result<Generated, GenerateError>
where
    M: Model<State = S>,
    S: StateCursor,
{
    let (generated, _) = generate_greedy_timed(
        model,
        state,
        GreedyInput {
            prompt,
            cached: 0,
            first: None,
        },
        max_tokens,
        stop_ids,
        cancel,
        None,
    )?;
    Ok(generated)
}

fn elapsed_ns(start: Instant, end: Instant) -> u64 {
    end.saturating_duration_since(start)
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

fn build_timings(
    start: Instant,
    prefill_end: Instant,
    first_token: Option<Instant>,
    end: Instant,
) -> GenerationTimings {
    GenerationTimings {
        cached_prompt_tokens: 0,
        prefill_ns: elapsed_ns(start, prefill_end),
        ttft_ns: first_token.map(|at| elapsed_ns(start, at)),
        decode_ns: first_token.map(|at| elapsed_ns(at, end)).unwrap_or(0),
        total_ns: elapsed_ns(start, end),
    }
}

fn prompt_tail<'a, M: Model>(
    model: &mut M,
    state: &mut M::State,
    mut prompt: &'a [u32],
    cancel: &AtomicBool,
) -> Result<&'a [u32], GenerateError> {
    while next_batch(prompt.len()) < prompt.len() {
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        let (batch, rest) = prompt.split_at(next_batch(prompt.len()));
        model.prefill(state, batch)?;
        prompt = rest;
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(GenerateError::Cancelled);
    }
    Ok(prompt)
}

struct GreedyInput<'a> {
    prompt: &'a [u32],
    cached: usize,
    first: Option<u32>,
}

/// Finds the latest copy of the longest possible end of `text`. Returns how many
/// tokens match, and the last token with guesses for the next ones.
fn lookup(text: &[u32], limit: usize) -> (usize, Vec<u32>) {
    const MAX_MATCH: usize = 16;
    let last = text.len() - 1;
    let mut longest = 0;
    let mut start = last;
    for end in (1..text.len()).rev() {
        let pairs = text[..end].iter().rev().zip(text.iter().rev());
        let matched = pairs.take(MAX_MATCH).take_while(|(a, b)| a == b).count();
        if matched > longest {
            (longest, start) = (matched, end - 1);
        }
    }
    // A copy that reaches the end of the text goes on with its own beginning.
    let copied = text[start..last].iter().cycle().skip(1);
    let guesses = text[last..].iter().chain(copied).take(limit);
    (longest, guesses.copied().collect())
}

fn generate_greedy_timed<M: Model>(
    model: &mut M,
    state: &mut M::State,
    input: GreedyInput<'_>,
    max_tokens: usize,
    stop_ids: &[u32],
    cancel: &AtomicBool,
    mut on_token: Option<&mut dyn FnMut(u32) -> bool>,
) -> Result<(Generated, GenerationTimings), GenerateError>
where
    M::State: StateCursor,
{
    let start = Instant::now();
    let suffix = input
        .prompt
        .get(input.cached..)
        .ok_or(GenerateError::InvalidInput)?;
    if input.prompt.is_empty() || max_tokens == 0 {
        return Err(GenerateError::InvalidInput);
    }
    let required = state
        .cursor()
        .checked_add(suffix.len())
        .and_then(|value| value.checked_add(max_tokens))
        .ok_or(GenerateError::ContextOverflow)?;
    if required > model.context_limit() {
        return Err(GenerateError::ContextOverflow);
    }
    let mut next = if suffix.is_empty() {
        input.first.ok_or(GenerateError::InvalidInput)?
    } else {
        let tail = prompt_tail(model, state, suffix, cancel)?;
        model.advance_greedy(state, tail).map_err(greedy_error)?
    };
    let mut pending = Vec::new().into_iter();
    let window = if on_token.is_some() {
        model.greedy_window()
    } else {
        0
    };
    let prefill_end = Instant::now();
    let end = input.prompt.len() + max_tokens;
    let mut text = Vec::with_capacity(end);
    text.extend_from_slice(input.prompt);
    let mut first_token = None;
    let stop_token = loop {
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        if stop_ids.contains(&next) {
            break Some(next);
        }
        text.push(next);
        first_token.get_or_insert_with(Instant::now);
        if let Some(publish) = &mut on_token
            && (!publish(next) || cancel.load(Ordering::SeqCst))
        {
            return Err(GenerateError::Cancelled);
        }
        if text.len() == end {
            break None;
        }
        let limit = window.min(end - text.len());
        next = if let Some(token) = pending.next() {
            token
        } else if limit > 1 {
            let (matched, copied) = lookup(&text, limit);
            let guesses = if matched < RELIABLE_MATCH && limit == window {
                model.draft(state, next)?
            } else {
                None
            };
            pending = model
                .verify_greedy(state, &guesses.unwrap_or(copied))
                .map_err(greedy_error)?
                .into_iter();
            pending.next().ok_or(ModelError::InvalidState)?
        } else {
            model.advance_greedy(state, &[next]).map_err(greedy_error)?
        };
    };
    // Only callers keeping the state need the terminal token committed.
    if on_token.is_none() {
        model.prefill(state, &[next])?;
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(GenerateError::Cancelled);
    }
    let timings = build_timings(start, prefill_end, first_token, Instant::now());
    let tokens = text.split_off(input.prompt.len());
    Ok((
        Generated {
            completion_tokens: tokens.len() + usize::from(stop_token.is_some()),
            tokens,
            stop_token,
            finish_reason: if stop_token.is_some() {
                FinishReason::Stop
            } else {
                FinishReason::Length
            },
        },
        timings,
    ))
}

/// Result of constrained greedy generation, counting forced versus evaluated IDs.
#[cfg(feature = "structured")]
pub struct ConstrainedGenerated {
    pub generated: Generated,
    pub forced_tokens: usize,
    pub evaluated_tokens: usize,
}

#[cfg(feature = "structured")]
fn greedy_token_constrained(
    logits: &Logits,
    valid_count: usize,
    mask: &TokenMask,
) -> Result<u32, GenerateError> {
    let values = logits.values();
    let permitted = valid_count.min(values.len());
    if permitted == 0 {
        return Err(GenerateError::InvalidInput);
    }
    for value in values.iter().take(permitted) {
        if !value.is_finite() {
            return Err(GenerateError::NonFinite);
        }
    }
    let mut best: Option<(u32, f32)> = None;
    for (index, value) in values.iter().take(permitted).enumerate() {
        let id = u32::try_from(index).map_err(|_| GenerateError::InvalidInput)?;
        if !mask.allows(id) {
            continue;
        }
        match best {
            None => best = Some((id, *value)),
            Some((_, best_value)) if *value > best_value => best = Some((id, *value)),
            _ => {}
        }
    }
    best.map(|(id, _)| id).ok_or(GenerateError::EmptyMask)
}

/// Serial greedy decoding with grammar masking and optional singleton forced spans.
#[cfg(feature = "structured")]
#[allow(clippy::too_many_arguments)]
pub fn generate_constrained_greedy<M: Model>(
    model: &mut M,
    state: &mut M::State,
    prompt: &[u32],
    max_tokens: usize,
    stop_ids: &[u32],
    constraint: &mut Constraint,
    force_limit: usize,
    cancel: &AtomicBool,
) -> Result<ConstrainedGenerated, GenerateError> {
    if prompt.is_empty() || max_tokens == 0 || force_limit > 32 {
        return Err(GenerateError::InvalidInput);
    }
    let tail = prompt_tail(model, state, prompt, cancel)?;
    let mut logits = model.advance(state, tail)?;
    let valid_count = model.valid_token_count();
    let mut tokens = Vec::with_capacity(max_tokens);
    let mut forced_tokens = 0_usize;
    let mut evaluated_tokens = 0_usize;
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        let remaining = max_tokens - tokens.len();
        let (forced, forced_mask) = if force_limit == 0 {
            (Vec::new(), None)
        } else {
            let (forced, mask) =
                forced_span_with_mask(constraint, force_limit.min(remaining).min(32))?;
            (forced, Some(mask))
        };
        for token in forced {
            if cancel.load(Ordering::SeqCst) {
                return Err(GenerateError::Cancelled);
            }
            logits = model.advance(state, &[token])?;
            constraint.commit(token)?;
            forced_tokens += 1;
            tokens.push(token);
            if tokens.len() == max_tokens {
                let completion_tokens = tokens.len();
                return Ok(ConstrainedGenerated {
                    generated: Generated {
                        tokens,
                        stop_token: None,
                        completion_tokens,
                        finish_reason: FinishReason::Length,
                    },
                    forced_tokens,
                    evaluated_tokens,
                });
            }
        }
        let mask = match forced_mask {
            Some(mask) => mask,
            None => constraint.allowed(),
        };
        if mask.is_empty() {
            return Err(GenerateError::EmptyMask);
        }
        let next = greedy_token_constrained(&logits, valid_count, &mask)?;
        evaluated_tokens += 1;
        if next == constraint.eos_token() || stop_ids.contains(&next) {
            let _ = model.advance(state, &[next])?;
            constraint.commit(next)?;
            let completion_tokens = tokens.len() + 1;
            let stop_token = Some(next);
            return Ok(ConstrainedGenerated {
                generated: Generated {
                    tokens,
                    stop_token,
                    completion_tokens,
                    finish_reason: FinishReason::Stop,
                },
                forced_tokens,
                evaluated_tokens,
            });
        }
        logits = model.advance(state, &[next])?;
        constraint.commit(next)?;
        tokens.push(next);
        if tokens.len() == max_tokens {
            let completion_tokens = tokens.len();
            return Ok(ConstrainedGenerated {
                generated: Generated {
                    tokens,
                    stop_token: None,
                    completion_tokens,
                    finish_reason: FinishReason::Length,
                },
                forced_tokens,
                evaluated_tokens,
            });
        }
    }
}

/// Constrained greedy decoding through verified MTP state with grammar masks.
#[cfg(feature = "structured")]
#[allow(clippy::too_many_arguments)]
pub fn generate_constrained_verified<M: Model>(
    spec: &mut SpeculativeState<M>,
    constraint: &mut Constraint,
    max_tokens: usize,
    stop_ids: &[u32],
    proposals: &[u32],
    force_limit: usize,
    cancel: &AtomicBool,
) -> Result<ConstrainedGenerated, GenerateError> {
    if max_tokens == 0 || force_limit > 32 || proposals.is_empty() {
        return Err(GenerateError::InvalidInput);
    }
    let mut tokens = Vec::with_capacity(max_tokens);
    let mut forced_tokens = 0_usize;
    let mut evaluated_tokens = 0_usize;
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        let remaining = max_tokens - tokens.len();
        let (forced, forced_mask) = if force_limit == 0 {
            (Vec::new(), None)
        } else {
            let (forced, mask) =
                forced_span_with_mask(constraint, force_limit.min(remaining).min(32))?;
            (forced, Some(mask))
        };
        for token in forced {
            if cancel.load(Ordering::SeqCst) {
                return Err(GenerateError::Cancelled);
            }
            consume_forced_token(spec, constraint, token)?;
            forced_tokens += 1;
            tokens.push(token);
            if tokens.len() == max_tokens {
                let completion_tokens = tokens.len();
                return Ok(ConstrainedGenerated {
                    generated: Generated {
                        tokens,
                        stop_token: None,
                        completion_tokens,
                        finish_reason: FinishReason::Length,
                    },
                    forced_tokens,
                    evaluated_tokens,
                });
            }
        }
        let mask = match forced_mask {
            Some(mask) => mask,
            None => constraint.allowed(),
        };
        if mask.is_empty() {
            return Err(GenerateError::EmptyMask);
        }
        let proposal = proposals[evaluated_tokens % proposals.len()];
        let batch = verify_constrained_candidate(spec, constraint, proposal, &mask)?;
        evaluated_tokens += 1;
        for token in batch.ids() {
            if stop_ids.contains(token) || *token == constraint.eos_token() {
                let stop_token = Some(*token);
                let completion_tokens = tokens.len() + 1;
                return Ok(ConstrainedGenerated {
                    generated: Generated {
                        tokens,
                        stop_token,
                        completion_tokens,
                        finish_reason: FinishReason::Stop,
                    },
                    forced_tokens,
                    evaluated_tokens,
                });
            }
            tokens.push(*token);
            if tokens.len() == max_tokens {
                let completion_tokens = tokens.len();
                return Ok(ConstrainedGenerated {
                    generated: Generated {
                        tokens,
                        stop_token: None,
                        completion_tokens,
                        finish_reason: FinishReason::Length,
                    },
                    forced_tokens,
                    evaluated_tokens,
                });
            }
        }
    }
}

/// Single model-owning worker processing greedy requests sequentially.
pub struct Worker<M: Model> {
    model: M,
    previous_prompt: Vec<u32>,
    previous_reply: Vec<u32>,
    first_prediction: Option<u32>,
}

impl<M: Model> Worker<M>
where
    M::State: StateCursor,
{
    pub fn new(model: M) -> Self {
        Self {
            model,
            previous_prompt: Vec::new(),
            previous_reply: Vec::new(),
            first_prediction: None,
        }
    }

    /// How many tokens at the start of the prompt the last request has left in
    /// the KV cache. A changed prompt starts at a tile, see `next_batch`.
    fn reusable(&self, prompt: &[u32]) -> usize {
        if self.first_prediction.is_some() && self.previous_prompt == prompt {
            return prompt.len();
        }
        let previous = self.previous_prompt.iter().chain(&self.previous_reply);
        let shared = previous.zip(prompt).take_while(|(a, b)| a == b).count();
        shared.min(prompt.len().saturating_sub(1)) / PROMPT_TILE * PROMPT_TILE
    }

    /// Process the start of the next prompt before the rest is known. What does
    /// not fill a tile waits for the prompt.
    pub fn read_ahead(&mut self, text: &[u32]) -> Result<(), GenerateError> {
        let mut state = self.model.start()?;
        if !state.resume(0, self.reusable(text)) {
            return Ok(());
        }
        self.forget();
        let end = text.len() / PROMPT_TILE * PROMPT_TILE;
        while state.cursor() < end {
            let start = state.cursor();
            let batch = &text[start..start + next_batch(end - start)];
            self.model.prefill(&mut state, batch)?;
        }
        self.previous_prompt.extend_from_slice(&text[..end]);
        Ok(())
    }

    pub fn run(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        cancel: &AtomicBool,
    ) -> Result<Generated, GenerateError> {
        self.run_stream(prompt, max_tokens, stop_ids, cancel, &mut |_| true)
            .map(|(generated, _)| generated)
    }

    pub fn run_stream(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Generated, GenerationTimings), GenerateError> {
        // A client that left the queue must not cost the others their cache.
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        let mut session = match decide(&Session::new(), Command::Cold) {
            Ok(transition) => transition.into_next(),
            Err(_) => return Err(GenerateError::Model(ModelError::InvalidState)),
        };
        let result = (|| {
            let mut state = self.model.start()?;
            let reusable = state.resume(0, self.reusable(prompt));
            let cached = state.cursor();
            let input = GreedyInput {
                prompt,
                cached,
                first: self.first_prediction,
            };
            self.forget();
            let mut reply = Vec::new();
            let mut result = generate_greedy_timed(
                &mut self.model,
                &mut state,
                input,
                max_tokens,
                stop_ids,
                cancel,
                Some(&mut |token| {
                    reply.push(token);
                    on_token(token)
                }),
            );
            let stop_token = match &mut result {
                Ok((generated, timings)) => {
                    timings.cached_prompt_tokens = cached;
                    generated.stop_token
                }
                Err(GenerateError::Cancelled) => None,
                Err(_) => return result,
            };
            if reusable {
                // The model has not read all of a prompt or reply that was cut short.
                let read = state.cursor();
                self.previous_prompt.extend(prompt.iter().take(read));
                self.first_prediction = reply.first().copied().or(stop_token);
                reply.truncate(read.saturating_sub(prompt.len()));
                self.previous_reply = reply;
            }
            result
        })();
        if let Ok(transition) = decide(&session, Command::Cancel) {
            session = transition.into_next();
            let _ = decide(&session, Command::Release);
        }
        result
    }

    pub(crate) fn stream_muse(
        &mut self,
        tokenizer: &MuseTokenizer,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        cancel: &AtomicBool,
        mut emit: impl FnMut(ReplyText) -> bool,
    ) -> Result<(Generated, GenerationTimings), GenerateError> {
        let failed = |error: MuseTokenizerError| GenerateError::Decode(error.to_string());
        let mut reply = ReplyDecoder::new(tokenizer);
        // The prompt opens the first message.
        let header = prompt.rsplit(|id| *id == MUSE_START_ID).next();
        for id in header.into_iter().flatten() {
            reply.step(*id).map_err(failed)?;
        }
        let mut decode_error = None;
        let result = self.run_stream(
            prompt,
            max_tokens,
            stop_ids,
            cancel,
            &mut |token| match reply.step(token) {
                Ok(text) => text.is_none_or(&mut emit),
                Err(error) => {
                    decode_error = Some(error);
                    false
                }
            },
        );
        if let Some(error) = decode_error {
            return Err(failed(error));
        }
        let (generated, timings) = result?;
        let tail = reply
            .finish(generated.finish_reason == FinishReason::Stop)
            .map_err(failed)?;
        if !tail.is_none_or(emit) {
            return Err(GenerateError::Cancelled);
        }
        Ok((generated, timings))
    }

    /// The longest reply to a prompt. It is never zero, so a prompt that fills
    /// the context is reported as too long.
    #[cfg(feature = "serve")]
    pub(crate) fn longest_reply(&self, prompt: &[u32]) -> usize {
        let free = self.model.context_limit().saturating_sub(prompt.len());
        free.max(1)
    }

    pub fn model(&mut self) -> &mut M {
        self.forget();
        &mut self.model
    }

    fn forget(&mut self) {
        self.previous_prompt.clear();
        self.previous_reply.clear();
        self.first_prediction = None;
    }
}

#[test]
fn lookup_copies_the_latest_text_after_the_longest_match() {
    let text = [1, 2, 3, 4, 9, 2, 3, 5, 8, 3, 6, 1, 2, 3];
    assert_eq!(lookup(&text, 8), (3, vec![3, 4, 9, 2, 3, 5, 8, 3]));
    assert_eq!(lookup(&text, 3), (3, vec![3, 4, 9]));
    assert_eq!(lookup(&text[..10], 8), (1, vec![3, 5, 8, 3, 5, 8, 3, 5]));
    assert_eq!(lookup(&text[..9], 8), (0, vec![8]));
}

/// Replies to a prompt with the tokens that the function returns for it and for
/// the number of its tokens that were cached.
#[cfg(test)]
pub(crate) struct ScriptedModel<F> {
    script: F,
    cache: Vec<u32>,
    /// The client leaves when the model has read this many tokens.
    leaves: Option<(usize, &'static AtomicBool)>,
}

#[cfg(test)]
impl<F: FnMut(&[u32], usize) -> Vec<u32>> ScriptedModel<F> {
    pub(crate) fn new(script: F) -> Self {
        Self {
            script,
            cache: Vec::new(),
            leaves: None,
        }
    }
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct ScriptedState {
    position: usize,
    cached: usize,
    reply: Option<std::vec::IntoIter<u32>>,
}

#[cfg(test)]
impl StateCursor for ScriptedState {
    fn cursor(&self) -> usize {
        self.position
    }

    fn resume(&mut self, _origin: usize, position: usize) -> bool {
        self.position = position;
        self.cached = position;
        true
    }
}

#[cfg(test)]
impl<F: FnMut(&[u32], usize) -> Vec<u32>> Model for ScriptedModel<F> {
    type State = ScriptedState;

    fn start(&mut self) -> Result<ScriptedState, ModelError> {
        Ok(ScriptedState::default())
    }

    fn advance(&mut self, _: &mut ScriptedState, _: &[u32]) -> Result<Logits, ModelError> {
        Err(ModelError::Unsupported)
    }

    fn advance_greedy(
        &mut self,
        state: &mut ScriptedState,
        ids: &[u32],
    ) -> Result<u32, ModelError> {
        self.prefill(state, ids)?;
        let reply = state
            .reply
            .get_or_insert_with(|| (self.script)(&self.cache, state.cached).into_iter());
        Ok(reply.next().unwrap_or(crate::muse_tokenizer::MUSE_EOT_ID))
    }

    fn prefill(&mut self, state: &mut ScriptedState, ids: &[u32]) -> Result<(), ModelError> {
        self.cache.truncate(state.position);
        self.cache.extend_from_slice(ids);
        state.position += ids.len();
        if let Some((end, cancel)) = self.leaves
            && state.position >= end
        {
            cancel.store(true, Ordering::SeqCst);
        }
        Ok(())
    }

    fn checkpoint(&mut self, _: &ScriptedState) -> Result<breeze_models::Checkpoint, ModelError> {
        Err(ModelError::Unsupported)
    }

    fn restore(&mut self, _: &breeze_models::Checkpoint) -> Result<ScriptedState, ModelError> {
        Err(ModelError::Unsupported)
    }

    fn context_limit(&self) -> usize {
        8192
    }
}

#[test]
fn a_cancelled_request_leaves_its_prompt_and_reply_in_the_cache() {
    let reply: Vec<u32> = (0..200).collect();
    let cancel = AtomicBool::new(false);
    let prompt = [7; 100];
    // The model has not read the last token when the client leaves.
    for (published, hit) in [(1, 64), (92, 128), (93, 192)] {
        let mut worker = Worker::new(ScriptedModel::new(|_: &[u32], _| (0..200).collect()));
        let mut left = published;
        let result = worker.run_stream(&prompt, 200, &[], &cancel, &mut |_| {
            left -= 1;
            left > 0
        });
        assert_eq!(result.err(), Some(GenerateError::Cancelled));
        let chat = [&prompt[..], &reply[..published], &[1, 2, 3]].concat();
        let (_, timings) = worker
            .run_stream(&chat, 1, &[], &cancel, &mut |_| true)
            .unwrap();
        assert_eq!(timings.cached_prompt_tokens, hit);
    }
}

#[test]
fn a_prompt_cut_short_leaves_what_the_model_has_read_in_the_cache() {
    let cancel = Box::leak(Box::new(AtomicBool::new(false)));
    let prompt: Vec<u32> = (0..1000).collect();
    let mut worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    worker.model.leaves = Some((300, cancel));
    let result = worker.run(&prompt, 1, &[], cancel);
    assert_eq!(result.err(), Some(GenerateError::Cancelled));
    let (_, timings) = worker
        .run_stream(&prompt, 1, &[], &AtomicBool::new(false), &mut |_| true)
        .unwrap();
    assert_eq!(timings.cached_prompt_tokens, 512);
}

#[test]
fn a_request_cancelled_before_its_start_leaves_the_cache_alone() {
    let mut worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    let cancel = AtomicBool::new(false);
    worker.run(&[7; 100], 1, &[], &cancel).unwrap();
    let result = worker.run(&[8; 100], 1, &[], &AtomicBool::new(true));
    assert_eq!(result.err(), Some(GenerateError::Cancelled));
    let (_, timings) = worker
        .run_stream(&[7; 100], 1, &[], &cancel, &mut |_| true)
        .unwrap();
    assert_eq!(timings.cached_prompt_tokens, 100);
}
