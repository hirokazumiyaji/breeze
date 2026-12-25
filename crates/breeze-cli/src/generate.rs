//! Greedy generation and single-worker execution.

#[cfg(test)]
use std::cell::Cell;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::disk_cache::DiskCache;
#[cfg(feature = "structured")]
use crate::grammar::{Constraint, ConstraintError, TokenMask, forced_span_with_mask};
#[cfg(test)]
use crate::muse_tokenizer::MUSE_EOT_ID;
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

    /// Go on after `position` tokens that the KV cache has. Each of these tiles holds
    /// the next `PROMPT_TILE` tokens of the text, see `Model::cache_tiles`.
    fn resume(&mut self, _tiles: &[u32], _position: usize) {}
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

    fn resume(&mut self, tiles: &[u32], position: usize) {
        self.resume_at(tiles, position);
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
            started: Instant::now(),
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
    started: Instant,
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
    let start = input.started;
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

/// One of the texts that share the KV cache.
struct Conversation {
    /// The tile of the cache that holds its first tokens.
    start: usize,
    tokens: Vec<u32>,
    /// How many of them belong to the last prompt.
    prompt: usize,
    /// The prediction after that prompt.
    first: Option<u32>,
}

impl Conversation {
    /// How many tokens at the start of the prompt it can take from the KV cache. A
    /// changed prompt starts at a tile, see `next_batch`. It overwrites the rest of
    /// the conversation, so a short common start does not count.
    fn reusable(&self, prompt: &[u32]) -> usize {
        let pairs = self.tokens.iter().zip(prompt);
        let shared = pairs.take_while(|(a, b)| a == b).count();
        if shared == prompt.len() && shared == self.prompt && self.first.is_some() {
            return shared;
        }
        if shared < self.prompt / 8 {
            return 0;
        }
        shared.min(prompt.len().saturating_sub(1)) / PROMPT_TILE * PROMPT_TILE
    }
}

/// Single model-owning worker processing greedy requests sequentially.
pub struct Worker<M: Model> {
    model: M,
    conversations: Vec<Conversation>,
    disk: Option<DiskCache>,
}

impl<M: Model> Worker<M>
where
    M::State: StateCursor,
{
    pub fn new(model: M) -> Self {
        Self {
            model,
            conversations: Vec::new(),
            disk: None,
        }
    }

    pub fn with_disk_cache(mut self, disk: Option<DiskCache>) -> Self {
        self.disk = disk;
        self
    }

    /// The tile where a prompt starts in the KV cache, how many of its tokens are
    /// there, and the prediction after it if all are. Takes the conversation that
    /// it goes on with out of the list.
    fn open(&mut self, prompt: &[u32]) -> (usize, usize, Option<u32>) {
        let hits = self.conversations.iter().map(|it| it.reusable(prompt));
        match hits.enumerate().max_by_key(|(_, cached)| *cached) {
            Some((index, cached @ 1..)) => {
                let Conversation { start, first, .. } = self.conversations.remove(index);
                (start, cached, first)
            }
            _ => (self.place(prompt), 0, None),
        }
    }

    /// The size of the KV cache, see `StateCursor::resume`.
    fn tiles(&self) -> usize {
        self.model.context_limit().div_ceil(PROMPT_TILE)
    }

    /// All tiles in the order of a text that starts with this one.
    fn tiles_from(&self, start: usize) -> Vec<u32> {
        let tiles = self.tiles();
        let order = (start..start + tiles).map(|tile| (tile % tiles) as u32);
        order.collect()
    }

    /// Centers a new prompt in the largest gap, because it and the conversation
    /// before it are likely to grow.
    fn place(&self, prompt: &[u32]) -> usize {
        let tiles = self.tiles();
        let gaps = self.conversations.iter().map(|it| {
            let end = it.start + it.tokens.len().div_ceil(PROMPT_TILE);
            let starts = self.conversations.iter().map(|next| next.start);
            // The end may already be in the next round of the ring.
            let distances = starts.map(|start| (start + 2 * tiles - end) % tiles);
            (distances.fold(tiles, usize::min), end)
        });
        let (gap, end) = gaps.max().unwrap_or_default();
        let free = gap.saturating_sub(prompt.len().div_ceil(PROMPT_TILE));
        (end + free / 2) % tiles
    }

    /// Adds the last conversation to the others and forgets those that it has
    /// overwritten. Rejected guesses reach up to a window beyond its tokens.
    fn keep(&mut self, mut others: Vec<Conversation>, last: Conversation) {
        let tiles = self.tiles();
        let used = (last.tokens.len() + self.model.greedy_window()).div_ceil(PROMPT_TILE);
        others.retain(|other| (other.start + tiles - last.start) % tiles >= used);
        others.push(last);
        self.conversations = others;
    }

    /// Process the start of the next prompt before the rest is known. What does
    /// not fill a tile waits for the prompt.
    pub fn read_ahead(&mut self, text: &[u32]) -> Result<(), GenerateError> {
        if self.model.cache_tiles() == 0 {
            return Ok(());
        }
        let mut state = self.model.start()?;
        let (start, cached, _) = self.open(text);
        state.resume(&self.tiles_from(start), cached);
        let others = std::mem::take(&mut self.conversations);
        let end = text.len() / PROMPT_TILE * PROMPT_TILE;
        while state.cursor() < end {
            let read = state.cursor();
            let batch = &text[read..read + next_batch(end - read)];
            self.model.prefill(&mut state, batch)?;
        }
        let conversation = Conversation {
            start,
            tokens: Vec::from(&text[..end]),
            prompt: end,
            first: None,
        };
        self.keep(others, conversation);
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
        // A request that does not start must not cost the others their cache.
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        if prompt.len().saturating_add(max_tokens) > self.model.context_limit() {
            return Err(GenerateError::ContextOverflow);
        }
        let mut session = match decide(&Session::new(), Command::Cold) {
            Ok(transition) => transition.into_next(),
            Err(_) => return Err(GenerateError::Model(ModelError::InvalidState)),
        };
        let result = (|| {
            let started = Instant::now();
            let mut state = self.model.start()?;
            let (start, held, first) = self.open(prompt);
            let tiles = self.tiles_from(start);
            let cached = match &self.disk {
                Some(disk) => disk.load(&mut self.model, &tiles, held, prompt),
                None => held,
            };
            state.resume(&tiles, cached);
            let input = GreedyInput {
                started,
                prompt,
                cached,
                first,
            };
            // An error leaves the cache in an unknown state.
            let others = std::mem::take(&mut self.conversations);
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
            if self.model.cache_tiles() > 0 {
                // The model has not read all of a prompt or reply that was cut short.
                let read = state.cursor();
                let text = prompt.iter().chain(&reply).take(read);
                let conversation = Conversation {
                    start,
                    tokens: text.copied().collect(),
                    prompt: prompt.len().min(read),
                    first: reply.first().copied().or(stop_token),
                };
                if let Some(disk) = &self.disk
                    && let Err(error) =
                        disk.save(&mut self.model, &tiles, held, &conversation.tokens)
                {
                    eprintln!("cannot keep instructions on disk: {error}");
                }
                self.keep(others, conversation);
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
        self.conversations.clear();
        &mut self.model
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

/// A token that `ScriptedModel` refuses.
#[cfg(test)]
pub(crate) const INVALID: u32 = u32::MAX;

#[cfg(test)]
thread_local! {
    /// The client of this thread leaves when the model has read this many tokens.
    pub(crate) static LEAVES: Cell<Option<(usize, &'static AtomicBool)>> = const { Cell::new(None) };
}

/// Replies to a prompt with the tokens that the function returns for it and for
/// the number of its tokens that were cached.
#[cfg(test)]
pub(crate) struct ScriptedModel<F> {
    script: F,
    context: usize,
    /// Tiles like those of the KV cache on the GPU.
    slots: Vec<u32>,
}

#[cfg(test)]
impl<F: FnMut(&[u32], usize) -> Vec<u32>> ScriptedModel<F> {
    pub(crate) fn new(script: F) -> Self {
        Self {
            script,
            context: 0,
            slots: Vec::new(),
        }
        .with_context(8192)
    }

    pub(crate) fn with_context(self, context: usize) -> Self {
        let slots = vec![0; context.next_multiple_of(PROMPT_TILE)];
        Self {
            context,
            slots,
            ..self
        }
    }

    fn slot(&mut self, state: &ScriptedState, position: usize) -> &mut u32 {
        let tile = state.tiles[position / PROMPT_TILE] as usize;
        &mut self.slots[tile * PROMPT_TILE + position % PROMPT_TILE]
    }

    fn next(&mut self, state: &mut ScriptedState) -> u32 {
        if state.reply.is_none() {
            let read: Vec<_> = (0..state.position)
                .map(|position| *self.slot(state, position))
                .collect();
            state.reply = Some((self.script)(&read, state.cached).into_iter());
        }
        let reply = state.reply.as_mut().and_then(Iterator::next);
        reply.unwrap_or(MUSE_EOT_ID)
    }
}

#[cfg(test)]
fn slots_of(tiles: &[u32]) -> impl Iterator<Item = usize> {
    let first = tiles.iter().map(|tile| *tile as usize * PROMPT_TILE);
    first.flat_map(|first| first..first + PROMPT_TILE)
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct ScriptedState {
    tiles: Vec<u32>,
    position: usize,
    cached: usize,
    reply: Option<std::vec::IntoIter<u32>>,
}

#[cfg(test)]
impl StateCursor for ScriptedState {
    fn cursor(&self) -> usize {
        self.position
    }

    fn resume(&mut self, tiles: &[u32], position: usize) {
        self.tiles = Vec::from(tiles);
        self.position = position;
        self.cached = position;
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
        Ok(self.next(state))
    }

    fn greedy_window(&self) -> usize {
        8
    }

    fn verify_greedy(
        &mut self,
        state: &mut ScriptedState,
        ids: &[u32],
    ) -> Result<Vec<u32>, ModelError> {
        let start = state.position;
        self.prefill(state, ids)?;
        state.position = start;
        let mut verified = Vec::new();
        for i in 1..=ids.len() {
            state.position += 1;
            verified.push(self.next(state));
            if verified.last() != ids.get(i) {
                break;
            }
        }
        Ok(verified)
    }

    fn prefill(&mut self, state: &mut ScriptedState, ids: &[u32]) -> Result<(), ModelError> {
        if ids.contains(&INVALID) {
            return Err(ModelError::InvalidInput);
        }
        for id in ids {
            *self.slot(state, state.position) = *id;
            state.position += 1;
        }
        if let Some((end, cancel)) = LEAVES.get()
            && state.position >= end
        {
            cancel.store(true, Ordering::SeqCst);
        }
        Ok(())
    }

    fn cache_tiles(&self) -> usize {
        self.context.div_ceil(PROMPT_TILE)
    }

    fn export_tiles(&mut self, tiles: &[u32]) -> Result<Vec<u8>, ModelError> {
        let tokens = slots_of(tiles).map(|slot| self.slots[slot]);
        Ok(tokens.flat_map(u32::to_le_bytes).collect())
    }

    fn import_tiles(&mut self, tiles: &[u32], saved: &[u8]) -> Result<(), ModelError> {
        let tokens = saved.as_chunks::<4>().0;
        if tokens.len() != tiles.len() * PROMPT_TILE {
            return Err(ModelError::InvalidCheckpoint);
        }
        for (slot, token) in slots_of(tiles).zip(tokens) {
            self.slots[slot] = u32::from_le_bytes(*token);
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
        self.context
    }
}

#[cfg(test)]
impl<F: FnMut(&[u32], usize) -> Vec<u32>> Worker<ScriptedModel<F>> {
    /// Runs a request and returns how many tokens of its prompt were in the cache.
    pub(crate) fn cached(&mut self, prompt: &[u32], limit: usize) -> usize {
        let cancel = AtomicBool::new(false);
        let result = self.run_stream(prompt, limit, &[], &cancel, &mut |_| true);
        result.unwrap().1.cached_prompt_tokens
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
        assert_eq!(worker.cached(&chat, 1), hit);
    }
}

#[test]
fn a_prompt_cut_short_leaves_what_the_model_has_read_in_the_cache() {
    let prompt: Vec<u32> = (0..5000).collect();
    // The second client leaves just before the first prediction.
    for (end, hit) in [(300, 512), (5000, 4992)] {
        let cancel = Box::leak(Box::new(AtomicBool::new(false)));
        let mut worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
        LEAVES.set(Some((end, cancel)));
        let result = worker.run(&prompt, 1, &[], cancel);
        assert_eq!(result.err(), Some(GenerateError::Cancelled));
        assert_eq!(worker.cached(&prompt, 1), hit);
    }
}

#[test]
fn a_request_that_cannot_start_leaves_the_cache_alone() {
    let mut worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    assert_eq!(worker.cached(&[7; 100], 1), 0);
    for (left, limit, error) in [
        (true, 1, GenerateError::Cancelled),
        (false, 8100, GenerateError::ContextOverflow),
    ] {
        let result = worker.run(&[8; 100], limit, &[], &AtomicBool::new(left));
        assert_eq!(result.err(), Some(error));
        assert_eq!(worker.cached(&[7; 100], 1), 100);
    }
}

#[test]
fn nothing_is_reused_after_an_error() {
    let mut worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    assert_eq!(worker.cached(&[7; 100], 1), 0);
    let result = worker.run(&[INVALID; 100], 1, &[], &AtomicBool::new(false));
    assert!(matches!(result, Err(GenerateError::Model(_))));
    assert_eq!(worker.cached(&[7; 100], 1), 0);
}

#[test]
fn a_short_request_leaves_the_instructions_of_an_agent_in_the_cache() {
    let instructions: Vec<u32> = (0..1000).collect();
    // The second short request begins like the instructions.
    for (short, sessions) in [
        (&[7; 600][..], [[0, 0], [576, 960], [576, 960]]),
        (&instructions[..400], [[0, 384], [0, 960], [384, 960]]),
    ] {
        let mut worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1; 300]));
        for (session, hits) in (1..).zip(sessions) {
            let prompts = [short, &instructions].map(|start| [start, &[session; 50]].concat());
            let cached = prompts.each_ref().map(|prompt| worker.cached(prompt, 300));
            assert_eq!(cached, hits);
            let next = [&prompts[1][..], &[8; 2500]].concat();
            assert_eq!(worker.cached(&next, 300), 1024);
        }
    }
}

#[test]
fn a_question_reuses_the_last_prompt_without_its_long_reply() {
    let mut worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1; 3000]));
    for (question, hit) in [(2, 0), (3, 192)] {
        let prompt = [&[7; 200][..], &[question; 10]].concat();
        assert_eq!(worker.cached(&prompt, 3000), hit);
    }
}

#[test]
fn conversations_have_room_to_grow_until_they_meet() {
    // The first prompts have five tiles each and leave two gaps of three tiles.
    let model = ScriptedModel::new(|_: &[u32], _| vec![1]).with_context(16 * PROMPT_TILE);
    let mut worker = Worker::new(model);
    for (token, length, hit) in [
        (1, 300, 0),
        (2, 300, 0),
        (1, 500, 256),
        (2, 500, 256),
        (1, 500, 500),
        (2, 510, 448),
        (1, 500, 0),
    ] {
        assert_eq!(worker.cached(&vec![token; length], 1), hit);
    }
}

#[test]
fn a_prompt_goes_on_with_the_conversation_that_has_most_of_it() {
    let mut worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![7; 100]));
    // The second prompt is too short to go on with the first conversation, but its
    // reply repeats more of it.
    for (length, limit, hit) in [(500, 1, 0), (50, 100, 0), (500, 1, 500), (500, 1, 500)] {
        assert_eq!(worker.cached(&vec![7; length], limit), hit);
    }
}

/// Compares random requests with a model that reads everything. Returns how many went
/// on with an earlier conversation, and how many found their instructions on disk
/// after a restart.
#[cfg(test)]
pub(crate) fn random_conversations(disk: &dyn Fn() -> Option<DiskCache>) -> [u32; 2] {
    const STOP: u32 = 9;
    // Each token depends on everything that the model has read before it.
    let reply = |read: &[u32]| -> Vec<u32> {
        let step = |hash: u32, id: u32| (hash ^ id).wrapping_mul(16_777_619);
        let mut hash = read.iter().fold(1, |hash, id| step(hash, *id));
        let next = || {
            let id = if hash >> 26 == 0 { STOP } else { hash >> 30 };
            hash = step(hash, id);
            id
        };
        std::iter::repeat_with(next).take(100).collect()
    };
    let instructions: Vec<u32> = (0..700).map(|i| i * i % 7).collect();
    let run = |worker: &mut Worker<_>, seed: &mut u32, chats: &mut [Vec<u32>; 4]| {
        let mut random = |end: usize| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (*seed >> 8) as usize % end
        };
        let cancel = Box::leak(Box::new(AtomicBool::new(false)));
        let (mut last, mut found) = (0, [0; 2]);
        for turn in 0..15 {
            let index = random(chats.len());
            let chat = &mut chats[index];
            chat.truncate(chat.len() - random(chat.len() / 8 + 1));
            if random(8) == 0 || chat.len() > 1500 {
                chat.clear();
                chat.extend_from_slice(&instructions[..random(700)]);
                chat.push(MUSE_EOT_ID);
            }
            chat.extend((0..=random(50)).map(|i| i as u32 % 5));
            cancel.store(false, Ordering::SeqCst);
            LEAVES.set(Some((random(9000), cancel)));
            let mut published = Vec::new();
            let result = worker.run_stream(chat, 1 + random(100), &[STOP], cancel, &mut |id| {
                published.push(id);
                true
            });
            match result {
                Ok((generated, timings)) => {
                    published.extend(generated.stop_token);
                    let cached = &chat[..timings.cached_prompt_tokens];
                    found[0] += u32::from(cached.contains(&MUSE_EOT_ID) && index != last);
                    found[1] += u32::from(!cached.is_empty() && turn == 0);
                }
                Err(error) => assert_eq!(error, GenerateError::Cancelled),
            }
            assert!(reply(chat).starts_with(&published));
            chat.append(&mut published);
            last = index;
        }
        found
    };
    let (mut seed, mut chats) = (0, Default::default());
    let mut found = [0; 2];
    for _ in 0..200 {
        let model = ScriptedModel::new(|read: &[u32], _| reply(read)).with_context(3000);
        let mut worker = Worker::new(model).with_disk_cache(disk());
        let [returns, restored] = run(&mut worker, &mut seed, &mut chats);
        found = [found[0] + returns, found[1] + restored];
    }
    found
}

#[test]
fn random_conversations_match_a_model_without_a_cache() {
    let [returns, restored] = random_conversations(&|| None);
    assert!(returns > 200 && restored == 0, "{returns} {restored}");
}
