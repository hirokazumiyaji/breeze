//! Generation, and the worker that shares a model between requests.

#[cfg(test)]
use std::cell::Cell;
use std::fmt;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use crate::disk_cache::{BLOCK, DiskCache, TILES, load};
#[cfg(feature = "structured")]
use crate::grammar::{Constraint, ConstraintError, TokenMask, forced_span_with_mask};
#[cfg(test)]
use crate::muse_tokenizer::MUSE_EOT_ID;
use crate::muse_tokenizer::{
    MUSE_START_ID, MuseTokenizer, MuseTokenizerError, ReplyDecoder, ReplyText, stop_token_ids,
};
use crate::pictures::{FIRST_NUMBER, Picture, places};
use crate::requests::Requests;
use crate::sampling::{Reply, Sampling};
#[cfg(feature = "structured")]
use crate::speculate::{consume_forced_token, verify_constrained_candidate};
use breeze_core::session::{Command, Session, decide};
use breeze_models::muse_glimmer::forward::MuseState;
use breeze_models::qwen4::forward::Qwen4State;
#[cfg(feature = "structured")]
use breeze_models::qwen4::mtp::SpeculativeState;
use breeze_models::{Candidate, Logits, Model, ModelError, Tile};
#[cfg(test)]
use breeze_models::{FULL, SLIDING, SharedCache};

pub(crate) const PREFILL_BATCH: usize = 512;
pub(crate) const PROMPT_TILE: usize = 64;
/// Copies of this much text are right as often as a draft model's guesses.
const RELIABLE_MATCH: usize = 8;
/// macOS takes memory away from a GPU that has done nothing for a second.
pub(crate) const TOUCH: Duration = Duration::from_millis(500);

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
    let valid = &logits.values()[..logits.len().min(valid_count)];
    let best = Logits::top(valid, 1).map_err(greedy_error)?;
    let &(_, token) = best.first().ok_or(GenerateError::InvalidInput)?;
    Ok(token)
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
    /// the next `PROMPT_TILE` tokens of the text, see `Model::shared_cache`.
    fn resume(&mut self, _tiles: &[Tile], _position: usize) {}

    /// The text has pictures, which begin at these positions.
    fn show(&mut self, _pictures: Vec<(usize, Picture)>) {}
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

    fn resume(&mut self, tiles: &[Tile], position: usize) {
        self.resume_at(tiles, position);
    }

    fn show(&mut self, pictures: Vec<(usize, Picture)>) {
        self.set_pictures(pictures);
    }
}

/// Choose the largest finite logit, breaking ties by smallest token ID.
pub fn greedy_token(logits: &Logits) -> Result<u32, GenerateError> {
    greedy_token_masked(logits, logits.len())
}

fn elapsed_ns(start: Instant, end: Instant) -> u64 {
    end.saturating_duration_since(start)
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

fn build_timings(
    cached_prompt_tokens: usize,
    start: Instant,
    prefill_end: Instant,
    first_token: Option<Instant>,
    end: Instant,
) -> GenerationTimings {
    GenerationTimings {
        cached_prompt_tokens,
        prefill_ns: elapsed_ns(start, prefill_end),
        ttft_ns: first_token.map(|at| elapsed_ns(start, at)),
        decode_ns: first_token.map(|at| elapsed_ns(at, end)).unwrap_or(0),
        total_ns: elapsed_ns(start, end),
    }
}

fn prompt_tail<'a>(
    mut prompt: &'a [u32],
    cancel: &AtomicBool,
    mut prefill: impl FnMut(&[u32]) -> Result<(), ModelError>,
) -> Result<&'a [u32], GenerateError> {
    while next_batch(prompt.len()) < prompt.len() {
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        let (batch, rest) = prompt.split_at(next_batch(prompt.len()));
        prefill(batch)?;
        prompt = rest;
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(GenerateError::Cancelled);
    }
    Ok(prompt)
}

struct Input<'a> {
    started: Instant,
    prompt: &'a [u32],
    reply: Reply,
}

pub struct Prompt<'a> {
    pub ids: &'a [u32],
    /// In the order of their numbers in `ids`.
    pub pictures: Vec<Picture>,
}

impl<'a> Prompt<'a> {
    /// A prompt without pictures.
    pub fn text(ids: &'a [u32]) -> Self {
        Self {
            ids,
            pictures: Vec::new(),
        }
    }
}

/// Finds the latest copy of the longest possible end of `text`. Returns how many
/// tokens match, and the last token with guesses for the next ones. They end where a picture
/// begins, because replies have none.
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
    let guesses = copied.take_while(|id| **id < FIRST_NUMBER);
    let ids = text[last..].iter().chain(guesses).take(limit);
    (longest, ids.copied().collect())
}

/// What a reply needs to go on in a pass.
struct Round<S> {
    request: u64,
    state: S,
    reply: Reply,
    /// The last token and guesses for the next ones. After the pass, the next ones.
    ids: Vec<u32>,
    /// The draft model may guess better.
    draft: bool,
}

/// Lets several replies go on in one pass, which they share evenly. Returns what the model
/// has read for each.
fn write_together<M: Model>(
    model: &mut M,
    rounds: &mut [Round<M::State>],
) -> Result<Vec<Vec<u32>>, ModelError> {
    let count = rounds.len();
    let mut guesses = Vec::from_iter(rounds.iter().map(|_| Vec::new()));
    let mut drafts = Vec::new();
    for (index, round) in rounds.iter_mut().enumerate() {
        let share = (model.verify_window() + count - 1 - index) / count;
        round.ids.truncate(share);
        if round.draft && share > 1 {
            drafts.push((index, share));
        }
    }
    if !drafts.is_empty() {
        let texts = drafts.iter().map(|(index, share)| {
            let round = &rounds[*index];
            (&round.state, round.ids[0], *share)
        });
        model.draft(&Vec::from_iter(texts), &mut |text, candidates| {
            let (index, _) = drafts[text];
            let guess = rounds[index].reply.guess(candidates);
            let token = guess.0;
            guesses[index].push(guess);
            token
        })?;
    }
    let mut texts = Vec::new();
    let mut replies = Vec::new();
    for (round, guesses) in rounds.iter_mut().zip(&guesses) {
        if !guesses.is_empty() {
            round.ids.truncate(1);
            round.ids.extend(guesses.iter().map(|(token, _)| token));
        }
        texts.push((&mut round.state, &round.ids[..]));
        replies.push((&mut round.reply, guesses.iter()));
    }
    let chosen = model.verify(&mut texts, &mut |text, candidates| {
        let (reply, guesses) = &mut replies[text];
        reply.choose(candidates, guesses.next())
    })?;
    let read = rounds.iter_mut().zip(chosen).map(|(round, chosen)| {
        round.ids.truncate(chosen.len());
        std::mem::replace(&mut round.ids, chosen)
    });
    Ok(read.collect())
}

fn generate_timed<M: Model>(
    seat: &mut Seat<'_, M>,
    mut state: M::State,
    input: Input<'_>,
    max_tokens: usize,
    stop_ids: &[u32],
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<(Generated, GenerationTimings), GenerateError>
where
    M::State: StateCursor,
{
    let start = input.started;
    let suffix = input
        .prompt
        .get(state.cursor()..)
        .ok_or(GenerateError::InvalidInput)?;
    if input.prompt.is_empty() || max_tokens == 0 {
        return Err(GenerateError::InvalidInput);
    }
    let cancel = seat.cancel;
    let tail = prompt_tail(suffix, cancel, |batch| seat.prefill(&mut state, batch))?;
    let candidates = seat.candidates(&mut state, tail).map_err(greedy_error)?;
    let mut round = Round {
        request: seat.id,
        state,
        reply: input.reply,
        ids: Vec::new(),
        draft: false,
    };
    let mut next = round.reply.choose(&candidates, None);
    let mut pending = Vec::new().into_iter();
    let window = seat.worker.window;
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
        if !on_token(next) || cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        // Other requests may need the rest of the KV cache.
        let end = end.min(seat.limit());
        if text.len() == end {
            break None;
        }
        let limit = window.min(end - text.len());
        next = if let Some(token) = pending.next() {
            token
        } else if limit > 1 {
            let (matched, ids) = lookup(&text, limit);
            round.ids = ids;
            round.draft = matched < RELIABLE_MATCH && limit == window;
            round = seat.write(round).map_err(greedy_error)?;
            pending = std::mem::take(&mut round.ids).into_iter();
            pending.next().ok_or(ModelError::InvalidState)?
        } else {
            let candidates = seat.candidates(&mut round.state, &[next]);
            let candidates = candidates.map_err(greedy_error)?;
            round.reply.choose(&candidates, None)
        };
    };
    if cancel.load(Ordering::SeqCst) {
        return Err(GenerateError::Cancelled);
    }
    let timings = build_timings(seat.cached, start, prefill_end, first_token, Instant::now());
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
    let tail = prompt_tail(prompt, cancel, |batch| model.prefill(state, batch))?;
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

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().expect("no request has failed inside")
}

/// Runs the requests of several threads on one model.
pub struct Worker<M: Model> {
    model: Mutex<M>,
    requests: Mutex<Requests<Round<M::State>>>,
    /// Another request may be the next one.
    changed: Condvar,
    /// Held by one request at a time if they cannot share the KV cache of the model.
    alone: Option<Mutex<()>>,
    context: usize,
    window: usize,
    disk: Option<DiskCache>,
}

impl<M: Model> Worker<M>
where
    M::State: StateCursor,
{
    pub fn new(model: M) -> Self {
        let context = model.context_limit();
        let cache = model.shared_cache();
        let requests = match &cache {
            Some(cache) => Requests::with_cache(cache),
            None => Requests::new(context.div_ceil(PROMPT_TILE)),
        };
        Self {
            requests: Mutex::new(requests),
            changed: Condvar::new(),
            alone: cache.is_none().then(Mutex::default),
            context,
            window: model.verify_window(),
            disk: None,
            model: Mutex::new(model),
        }
    }

    pub fn with_disk_cache(mut self, disk: Option<DiskCache>) -> Self {
        self.disk = disk;
        self
    }

    fn lock_model(&self) -> Result<MutexGuard<'_, M>, ModelError> {
        // A request may have panicked while it used the model.
        self.model.lock().map_err(|_| ModelError::InvalidState)
    }

    /// Lets a state go on after what the cache has of its text. One with a cache of its own
    /// is always there.
    fn resume(&self, state: &mut M::State, tiles: &[Tile], read: usize) {
        if self.alone.is_none() {
            state.resume(tiles, read);
        }
    }

    /// Hands over to the disk the blocks that the model completes with these tokens of a
    /// request. Until then no other request may go on with them, because the files of a text
    /// must come in order.
    fn save(&self, model: &mut M, id: u64, read: &[u32]) -> Result<(), ModelError> {
        let Some(disk) = &self.disk else {
            return Ok(());
        };
        let requests = lock(&self.requests);
        let earlier = &requests.text(id).tokens;
        let blocks = earlier.len() / BLOCK..(earlier.len() + read.len()) / BLOCK;
        if blocks.is_empty() {
            return Ok(());
        }
        let text = [&earlier[..], read].concat();
        let tiles = requests.table(id);
        drop(requests);
        let blocks = blocks.map(|block| model.export_tiles(&tiles[block * TILES..][..TILES]));
        disk.save(&text, blocks.collect::<Result<_, _>>()?);
        Ok(())
    }

    /// Adds a request. The cache may have the first `shared` tokens of its text.
    fn seat<'a>(
        &'a self,
        shared: &'a [u32],
        (prompt, reply): (usize, usize),
        cancel: &'a AtomicBool,
    ) -> Seat<'a, M> {
        let id = lock(&self.requests).start(prompt, reply);
        Seat {
            worker: self,
            id,
            shared,
            cancel,
            cached: 0,
            intact: false,
        }
    }

    /// Keeps the memory of the model ready between requests.
    pub fn touch(&self) {
        let ready = lock(&self.requests).stays_ready(Instant::now());
        if ready && let Ok(mut model) = self.lock_model() {
            model.touch();
        }
    }

    /// Keeps the model ready while the caller waits for something else.
    pub fn ready_while<T>(&self, wait: impl FnOnce() -> T) -> T
    where
        M: Send,
        M::State: Send,
    {
        let (waiting, done) = channel::<()>();
        thread::scope(|scope| {
            scope.spawn(move || {
                while done.recv_timeout(TOUCH) == Err(RecvTimeoutError::Timeout) {
                    self.touch();
                }
            });
            let result = wait();
            drop(waiting);
            result
        })
    }

    /// Process the start of the next prompt before the rest is known.
    pub fn read_ahead(&self, text: &[u32]) -> Result<(), GenerateError> {
        if self.alone.is_some() {
            return Ok(());
        }
        let text = &text[..text.len().min(self.context)];
        let cancel = AtomicBool::new(false);
        let mut seat = self.seat(text, (text.len(), 0), &cancel);
        let mut state = seat.start()?;
        while state.cursor() < text.len() {
            let rest = &text[state.cursor()..];
            seat.prefill(&mut state, &rest[..next_batch(rest.len())])?;
        }
        seat.intact = true;
        Ok(())
    }

    pub fn run(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        cancel: &AtomicBool,
    ) -> Result<Generated, GenerateError> {
        self.run_stream(prompt, max_tokens, stop_ids, cancel, &mut |_| true)
            .map(|(generated, _)| generated)
    }

    /// Always takes the most likely token.
    pub fn run_stream(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Generated, GenerationTimings), GenerateError> {
        let (prompt, reply) = (Prompt::text(prompt), Reply::new(&Sampling::GREEDY));
        self.run_sampled(prompt, max_tokens, stop_ids, reply, cancel, on_token)
    }

    pub fn run_sampled(
        &self,
        prompt: Prompt<'_>,
        max_tokens: usize,
        stop_ids: &[u32],
        reply: Reply,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Generated, GenerationTimings), GenerateError> {
        let started = Instant::now();
        let Prompt {
            ids: prompt,
            pictures,
        } = prompt;
        if prompt.len().saturating_add(max_tokens) > self.context {
            return Err(GenerateError::ContextOverflow);
        }
        let _alone = self.alone.as_ref().map(lock);
        // A request that does not start must not cost the others their cache.
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        let mut session = match decide(&Session::new(), Command::Cold) {
            Ok(transition) => transition.into_next(),
            Err(_) => return Err(GenerateError::Model(ModelError::InvalidState)),
        };
        // The model has to read the last token to predict the next one.
        let shared = prompt.split_last().map_or(&[][..], |(_, shared)| shared);
        let mut seat = self.seat(shared, (prompt.len(), max_tokens), cancel);
        let result = (|| {
            let mut state = seat.start()?;
            state.show(places(prompt).zip(pictures).collect());
            seat.cached = state.cursor();
            let input = Input {
                started,
                prompt,
                reply,
            };
            generate_timed(&mut seat, state, input, max_tokens, stop_ids, on_token)
        })();
        let result = match result {
            Err(_) if cancel.load(Ordering::SeqCst) => Err(GenerateError::Cancelled),
            result => result,
        };
        let complete = matches!(result, Ok(_) | Err(GenerateError::Cancelled));
        seat.intact = complete && self.alone.is_none();
        if let Ok(transition) = decide(&session, Command::Cancel) {
            session = transition.into_next();
            let _ = decide(&session, Command::Release);
        }
        result
    }

    pub(crate) fn stream_muse(
        &self,
        tokenizer: &MuseTokenizer,
        prompt: Prompt<'_>,
        max_tokens: usize,
        reply: Reply,
        cancel: &AtomicBool,
        mut emit: impl FnMut(ReplyText) -> bool,
    ) -> Result<(Generated, GenerationTimings), GenerateError> {
        let failed = |error: MuseTokenizerError| GenerateError::Decode(error.to_string());
        let mut decoder = ReplyDecoder::new(tokenizer);
        let ids = prompt.ids;
        // The prompt opens the first message.
        let header = ids.rsplit(|id| *id == MUSE_START_ID).next();
        let header = header.unwrap_or_default();
        for id in header {
            decoder.step(*id).map_err(failed)?;
        }
        let mut decode_error = None;
        let result = self.run_sampled(
            prompt,
            max_tokens,
            &stop_token_ids().map(|token| token.value()),
            reply,
            cancel,
            &mut |token| match decoder.step(token) {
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
        let start = ids.len() - header.len();
        let reply = [header, &generated.tokens].concat();
        tokenizer.remember(start, &reply).map_err(failed)?;
        let tail = decoder
            .finish(generated.finish_reason == FinishReason::Stop)
            .map_err(failed)?;
        if !tail.is_none_or(emit) {
            return Err(GenerateError::Cancelled);
        }
        Ok((generated, timings))
    }

    /// How many tokens a prompt and its reply may have together.
    #[cfg(feature = "serve")]
    pub(crate) fn context(&self) -> usize {
        self.context
    }

    /// The model for other uses. They may change the KV cache.
    pub fn model(&self) -> MutexGuard<'_, M> {
        lock(&self.requests).forget();
        lock(&self.model)
    }
}

/// The model as one request sees it. Others use it between the calls.
struct Seat<'a, M: Model> {
    worker: &'a Worker<M>,
    id: u64,
    /// The start of its text, as far as the cache may have it.
    shared: &'a [u32],
    cancel: &'a AtomicBool,
    /// How many tokens the model did not read for this request. Other requests may read some
    /// of them while this one waits.
    cached: usize,
    /// Later requests can use the text.
    intact: bool,
}

impl<M: Model> Drop for Seat<'_, M> {
    fn drop(&mut self) {
        // From now on, others may take the tiles of the text.
        if let Some(disk) = &self.worker.disk {
            disk.flush();
        }
        if let Ok(mut requests) = self.worker.requests.lock() {
            requests.finish(self.id, self.intact, Instant::now());
            self.worker.changed.notify_all();
        }
    }
}

impl<M: Model> Seat<'_, M>
where
    M::State: StateCursor,
{
    /// Waits until this request goes next and the function lets it. Returns nothing once a
    /// pass with its reply has ended.
    fn wait<T>(
        &self,
        mut go: impl FnMut(&mut Requests<Round<M::State>>, Instant) -> Option<T>,
    ) -> Result<Option<T>, ModelError> {
        let Worker { changed, .. } = self.worker;
        let mut requests = lock(&self.worker.requests);
        // A pass needs the tiles of its texts until it ends.
        while requests.writes(self.id) || !self.cancel.load(Ordering::SeqCst) {
            let now = Instant::now();
            if requests.sends(self.id) {
                return Ok(None);
            }
            if requests.next(now) == Some(self.id) {
                if let Some(turn) = go(&mut requests, now) {
                    return Ok(Some(turn));
                }
                changed.notify_all();
            }
            let pause = requests.pause(now);
            (requests, _) = changed
                .wait_timeout(requests, pause)
                .expect("no request has failed inside");
        }
        Err(ModelError::InvalidState)
    }

    /// Waits for the turn of this request and for room for a text of `end` tokens. Returns
    /// its tiles and how many of its tokens the cache has.
    fn room(&self, end: usize) -> Result<(Vec<Tile>, usize), ModelError> {
        self.come_back(None);
        let room = self.wait(|requests, _| {
            // Guesses go beyond the text.
            let possible = requests.extend(self.id, self.shared, end + self.worker.window);
            possible.then(|| (requests.table(self.id), requests.text(self.id).tokens.len()))
        })?;
        room.ok_or(ModelError::InvalidState)
    }

    fn come_back(&self, round: Option<Round<M::State>>) {
        lock(&self.worker.requests).come_back(self.id, round);
        self.worker.changed.notify_all();
    }

    /// Lets the reply go on in a pass with those of other requests. One of them runs it for
    /// all.
    fn write(&self, round: Round<M::State>) -> Result<Round<M::State>, ModelError> {
        self.come_back(Some(round));
        let gather = |requests: &mut Requests<Round<M::State>>, now| {
            let mut rounds = requests.gather(self.id, self.worker.window, now);
            for round in &mut rounds {
                let read = requests.text(round.request).tokens.len();
                let tiles = requests.table(round.request);
                self.worker.resume(&mut round.state, &tiles, read);
            }
            (!rounds.is_empty()).then_some(rounds)
        };
        while let Some(rounds) = self.wait(gather)? {
            self.pass(rounds)?;
        }
        let round = lock(&self.worker.requests).written(self.id);
        round.ok_or(ModelError::InvalidState)
    }

    fn pass(&self, mut rounds: Vec<Round<M::State>>) -> Result<(), ModelError> {
        let mut model = self.worker.lock_model()?;
        let started = Instant::now();
        let read = write_together(&mut *model, &mut rounds)?;
        for (round, read) in rounds.iter().zip(&read) {
            self.worker.save(&mut model, round.request, read)?;
        }
        drop(model);
        let rounds = rounds.into_iter().zip(read);
        let rounds = Vec::from_iter(rounds.map(|(round, read)| (round.request, round, read)));
        lock(&self.worker.requests).deliver(rounds, started.elapsed(), Instant::now());
        self.worker.changed.notify_all();
        Ok(())
    }

    /// Lets the model go on with these tokens of the text when it is the turn of this
    /// request. The call gets those that no other request has read.
    fn turn<T>(
        &mut self,
        state: &mut M::State,
        ids: &[u32],
        call: impl FnOnce(&mut M, &mut M::State, &[u32]) -> Result<T, ModelError>,
    ) -> Result<T, ModelError> {
        let end = state.cursor() + ids.len();
        let (tiles, read) = self.room(end)?;
        let read = read.min(end);
        self.cached += read - state.cursor();
        self.worker.resume(state, &tiles, read);
        let ids = &ids[ids.len() - (end - read)..];
        let mut model = self.worker.lock_model()?;
        let started = Instant::now();
        let result = call(&mut model, state, ids)?;
        let ids = &ids[..state.cursor() - read];
        self.worker.save(&mut model, self.id, ids)?;
        drop(model);
        self.record(ids, started);
        Ok(result)
    }

    /// Adds what the cache has got since the start of the turn.
    fn record(&self, tokens: &[u32], started: Instant) {
        lock(&self.worker.requests).advance(self.id, tokens, started.elapsed());
        self.worker.changed.notify_all();
    }

    /// The state starts after what the cache and the disk have of the text.
    fn start(&mut self) -> Result<M::State, ModelError> {
        let worker = self.worker;
        let mut state = worker.lock_model()?.start()?;
        let disk = worker.disk.as_ref();
        let mut files = disk.map_or(Vec::new(), |disk| disk.files(self.shared));
        let (tiles, read, started) = loop {
            self.wait(|_, _| Some(()))?;
            // No other request may go on with a tile before it has come from the disk.
            let mut model = worker.lock_model()?;
            let mut requests = lock(&worker.requests);
            let started = Instant::now();
            let stored = files.iter().take_while(|file| file.exists()).count() * TILES;
            let ready = requests.restore(self.id, self.shared, stored, |tiles, missing| {
                load(&mut *model, &mut files, tiles, missing)
            });
            if ready {
                let read = requests.text(self.id).tokens.len();
                break (requests.table(self.id), read, started);
            }
            worker.changed.notify_all();
        };
        if let Some(disk) = disk {
            disk.save(&self.shared[..read], Vec::new());
            self.record(&[], started);
        }
        worker.resume(&mut state, &tiles, read);
        Ok(state)
    }

    fn candidates(
        &mut self,
        state: &mut M::State,
        ids: &[u32],
    ) -> Result<Vec<Candidate>, ModelError> {
        self.turn(state, ids, M::candidates)
    }

    fn prefill(&mut self, state: &mut M::State, ids: &[u32]) -> Result<(), ModelError> {
        self.turn(state, ids, |model, state, ids| match ids {
            [] => Ok(()),
            ids => model.prefill(state, ids),
        })
    }

    /// How many tokens the text may have. This changes while the request runs.
    fn limit(&self) -> usize {
        lock(&self.worker.requests).limit(self.id)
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

#[test]
fn guesses_end_where_a_picture_begins() {
    let text = [1, 2, 3, FIRST_NUMBER, FIRST_NUMBER + 7, 4, 1, 2];
    assert_eq!(lookup(&text, 8), (2, vec![2, 3]));
}

#[test]
fn replies_share_a_pass_evenly() {
    let mut model = ScriptedModel::new(|_: &[u32], _| vec![0; 100]);
    for (drafts, shares) in [
        (vec![true], vec![8]),
        (vec![false, true, true], vec![3, 3, 2]),
        (vec![true; 8], vec![1; 8]),
    ] {
        let rounds = (0..).zip(drafts).map(|(tile, draft)| {
            let mut state = ScriptedState::default();
            state.resume(&[[tile; 2]], 0);
            model.candidates(&mut state, &[7]).unwrap();
            // Only the draft model has the right guesses if it may guess better.
            let guess = if draft { 9 } else { 0 };
            Round {
                request: 0,
                state,
                reply: Reply::new(&Sampling::GREEDY),
                ids: vec![0, guess, guess, guess, guess, guess, guess, guess],
                draft,
            }
        });
        let mut rounds = Vec::from_iter(rounds);
        let read = write_together(&mut model, &mut rounds).unwrap();
        for ((share, read), round) in shares.into_iter().zip(read).zip(rounds) {
            assert_eq!((&read, &round.ids), (&vec![0; share], &vec![0; share]));
        }
    }
}

/// A token that `ScriptedModel` refuses.
#[cfg(test)]
pub(crate) const INVALID: u32 = u32::MAX;

/// Stands for any of 64 tokens in the reply of `ScriptedModel`.
#[cfg(test)]
const ANY: u32 = u32::MAX - 1;

/// Stands for token 1 in the reply of `ScriptedModel`, or for 2 with a lower score.
#[cfg(test)]
const RATHER_1: u32 = u32::MAX - 2;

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
    /// Tiles like those of the KV cache on the GPU. The sliding layers hold the opposite of
    /// each token.
    slots: [Vec<u32>; 2],
    /// How many tokens the sliding layers see.
    window: usize,
    shares: bool,
    /// How many tokens it has read.
    read: usize,
    /// How many passes have written replies.
    passes: usize,
    /// How often it used its memory. Tests can read this after they gave the model away.
    pub(crate) touches: &'static AtomicUsize,
}

#[cfg(test)]
impl<F: FnMut(&[u32], usize) -> Vec<u32>> ScriptedModel<F> {
    pub(crate) fn new(script: F) -> Self {
        Self {
            script,
            context: 0,
            slots: Default::default(),
            window: 0,
            shares: true,
            read: 0,
            passes: 0,
            touches: Box::leak(Box::default()),
        }
        .with_context(8192)
    }

    pub(crate) fn with_context(self, context: usize) -> Self {
        let slots = [0, !0].map(|empty| vec![empty; context.next_multiple_of(PROMPT_TILE)]);
        Self {
            context,
            slots,
            window: context,
            ..self
        }
    }

    /// The sliding layers only have this many tiles, and see this many tokens.
    pub(crate) fn with_sliding(mut self, tiles: usize, window: usize) -> Self {
        self.slots[SLIDING] = vec![!0; tiles * PROMPT_TILE];
        self.window = window;
        self
    }

    fn slot(&self, state: &ScriptedState, layers: usize, position: usize) -> usize {
        let tile = state.tiles[position / PROMPT_TILE][layers] as usize;
        tile * PROMPT_TILE + position % PROMPT_TILE
    }

    /// What the KV cache has of a text. No request may change that of another.
    fn text(&self, state: &ScriptedState) -> Vec<u32> {
        let [text, sliding] = [FULL, SLIDING].map(|layers| {
            let mut text = Vec::new();
            for position in (0..state.position).step_by(PROMPT_TILE) {
                let slot = self.slot(state, layers, position);
                text.extend_from_slice(&self.slots[layers][slot..][..PROMPT_TILE]);
            }
            text.truncate(state.position);
            text
        });
        assert!(text.starts_with(&state.text));
        let seen = (state.position + 1).saturating_sub(self.window);
        let sliding = sliding[seen..].iter().map(|id| !id);
        assert!(sliding.eq(text[seen..].iter().copied()));
        text
    }

    fn next(&mut self, state: &mut ScriptedState) -> Vec<Candidate> {
        if state.reply.is_none() {
            let text = self.text(state);
            state.reply = Some((self.script)(&text, text.len() - state.read).into_iter());
        }
        match state.reply.as_mut().and_then(Iterator::next) {
            Some(ANY) => (0..64).map(|token| (0.0, token)).collect(),
            Some(RATHER_1) => vec![(1.0, 1), (0.0, 2)],
            token => vec![(0.0, token.unwrap_or(MUSE_EOT_ID))],
        }
    }
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct ScriptedState {
    tiles: Vec<Tile>,
    position: usize,
    /// How many tokens the model has read for this text.
    read: usize,
    text: Vec<u32>,
    reply: Option<std::vec::IntoIter<u32>>,
}

#[cfg(test)]
impl StateCursor for ScriptedState {
    fn cursor(&self) -> usize {
        self.position
    }

    fn resume(&mut self, tiles: &[Tile], position: usize) {
        self.tiles = Vec::from(tiles);
        self.position = position;
    }
}

#[cfg(test)]
impl<F: FnMut(&[u32], usize) -> Vec<u32>> Model for ScriptedModel<F> {
    type State = ScriptedState;

    fn start(&mut self) -> Result<ScriptedState, ModelError> {
        let tiles = 0..self.context.div_ceil(PROMPT_TILE) as u32;
        Ok(ScriptedState {
            tiles: tiles.map(|tile| [tile; 2]).collect(),
            ..Default::default()
        })
    }

    fn advance(&mut self, _: &mut ScriptedState, _: &[u32]) -> Result<Logits, ModelError> {
        Err(ModelError::Unsupported)
    }

    fn candidates(
        &mut self,
        state: &mut ScriptedState,
        ids: &[u32],
    ) -> Result<Vec<Candidate>, ModelError> {
        self.prefill(state, ids)?;
        Ok(self.next(state))
    }

    fn verify_window(&self) -> usize {
        8
    }

    fn verify(
        &mut self,
        texts: &mut [(&mut ScriptedState, &[u32])],
        pick: &mut dyn FnMut(usize, &[Candidate]) -> u32,
    ) -> Result<Vec<Vec<u32>>, ModelError> {
        assert!(texts.iter().map(|(_, ids)| ids.len()).sum::<usize>() <= self.verify_window());
        self.passes += 1;
        let mut all = Vec::new();
        for (index, (state, ids)) in texts.iter_mut().enumerate() {
            let start = state.position;
            self.prefill(state, ids)?;
            let mut chosen = Vec::new();
            for i in 1..=ids.len() {
                state.position = start + i;
                chosen.push(pick(index, &self.next(state)));
                if chosen.last() != ids.get(i) {
                    break;
                }
            }
            state.text.truncate(state.position);
            all.push(chosen);
        }
        Ok(all)
    }

    /// Guesses even tokens three times as often as odd ones.
    fn draft(
        &mut self,
        texts: &[(&ScriptedState, u32, usize)],
        pick: &mut dyn FnMut(usize, &[Candidate]) -> u32,
    ) -> Result<(), ModelError> {
        assert!(texts.iter().map(|(.., count)| count).sum::<usize>() <= self.verify_window());
        let score = |token| if token % 2 == 0 { 3_f32.ln() } else { 0.0 };
        let candidates: Vec<Candidate> = (0..64).map(|token| (score(token), token)).collect();
        for (index, (state, _, count)) in texts.iter().enumerate() {
            // A draft model writes to the slots after the text.
            assert!(state.position + count <= state.tiles.len() * PROMPT_TILE);
            assert!(*count > 1, "a pass without a guess");
            for _ in 1..*count {
                pick(index, &candidates);
            }
        }
        Ok(())
    }

    fn prefill(&mut self, state: &mut ScriptedState, ids: &[u32]) -> Result<(), ModelError> {
        if ids.is_empty() || ids.contains(&INVALID) {
            return Err(ModelError::InvalidInput);
        }
        state.text = self.text(state);
        for id in ids {
            for (layers, value) in [(FULL, *id), (SLIDING, !id)] {
                let slot = self.slot(state, layers, state.position);
                self.slots[layers][slot] = value;
            }
            state.position += 1;
        }
        state.text.extend_from_slice(ids);
        state.read += ids.len();
        self.read += ids.len();
        if let Some((end, cancel)) = LEAVES.get()
            && state.position >= end
        {
            cancel.store(true, Ordering::SeqCst);
        }
        Ok(())
    }

    fn shared_cache(&self) -> Option<SharedCache> {
        self.shares.then(|| SharedCache {
            tiles: self.slots.each_ref().map(|slots| slots.len() / PROMPT_TILE),
            window: self.window,
        })
    }

    fn tile_sizes(&self) -> [usize; 2] {
        [PROMPT_TILE * 4; 2]
    }

    fn export_tiles(&mut self, tiles: &[Tile]) -> Result<Vec<u8>, ModelError> {
        let mut saved = Vec::new();
        for (layers, slots) in self.slots.iter().enumerate() {
            for tile in tiles {
                let slots = &slots[tile[layers] as usize * PROMPT_TILE..][..PROMPT_TILE];
                saved.extend(slots.iter().flat_map(|value| value.to_le_bytes()));
            }
        }
        Ok(saved)
    }

    fn import_tiles(
        &mut self,
        layers: usize,
        tiles: &[u32],
        saved: &[u8],
    ) -> Result<(), ModelError> {
        if saved.len() != self.tile_sizes()[layers] * tiles.len() {
            return Err(ModelError::InvalidCheckpoint);
        }
        let values = saved.as_chunks::<4>().0.iter();
        let values = Vec::from_iter(values.map(|value| u32::from_le_bytes(*value)));
        for (tile, values) in tiles.iter().zip(values.chunks(PROMPT_TILE)) {
            let first = *tile as usize * PROMPT_TILE;
            self.slots[layers][first..][..PROMPT_TILE].copy_from_slice(values);
        }
        Ok(())
    }

    fn touch(&mut self) {
        self.touches.fetch_add(1, Ordering::SeqCst);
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
    pub(crate) fn cached(&self, prompt: &[u32], limit: usize) -> usize {
        let cancel = AtomicBool::new(false);
        let result = self.run_stream(prompt, limit, &[], &cancel, &mut |_| true);
        result.unwrap().1.cached_prompt_tokens
    }
}

#[test]
fn guesses_save_work_without_changing_what_is_likely() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![ANY; 8000]));
    let sampling = Sampling {
        temperature: 1.0,
        top_p: 1.0,
    };
    let cancel = AtomicBool::new(false);
    let reply = Reply::new(&sampling);
    let prompt = Prompt::text(&[7]);
    let result = worker.run_sampled(prompt, 8000, &[], reply, &cancel, &mut |_| true);
    let tokens = result.unwrap().0.tokens;
    let even = tokens.iter().filter(|token| **token % 2 == 0).count();
    assert!((3600..4400).contains(&even), "{even}");
    // Three of four guesses are right, which makes 3.6 tokens per batch of eight.
    let read = worker.lock_model().unwrap().read;
    assert!((16_000..20_000).contains(&read), "{read}");
}

#[test]
fn a_reply_does_not_repeat_itself_for_ever() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![RATHER_1; 92]));
    let reply = worker.run(&[1; 100], 92, &[], &AtomicBool::new(false));
    let ones = [1; 30];
    let expected = [&ones[..], &[2], &ones, &[2], &ones].concat();
    assert_eq!(reply.unwrap().tokens, expected);
}

#[test]
fn the_model_uses_its_memory_between_requests() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1; 5]));
    worker.touch();
    let mut during = |_| {
        worker.touch();
        true
    };
    let cancel = AtomicBool::new(false);
    let result = worker.run_stream(&[7; 10], 5, &[], &cancel, &mut during);
    assert_eq!(result.unwrap().0.tokens, [1; 5]);
    worker.touch();
    assert_eq!(lock(&worker.model).touches.load(Ordering::SeqCst), 2);
}

#[test]
fn a_cancelled_request_leaves_its_prompt_and_reply_in_the_cache() {
    let reply: Vec<u32> = (0..200).collect();
    let cancel = AtomicBool::new(false);
    let prompt = [7; 100];
    // The model has not read the last token when the client leaves.
    for (published, hit) in [(1, 100), (92, 191), (93, 192)] {
        let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| (0..200).collect()));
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
    for (end, hit) in [(300, 512), (5000, 4999)] {
        let cancel = Box::leak(Box::new(AtomicBool::new(false)));
        let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
        LEAVES.set(Some((end, cancel)));
        let result = worker.run(&prompt, 1, &[], cancel);
        assert_eq!(result.err(), Some(GenerateError::Cancelled));
        assert_eq!(worker.cached(&prompt, 1), hit);
    }
}

#[test]
fn a_request_that_cannot_start_leaves_the_cache_alone() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    assert_eq!(worker.cached(&[7; 100], 1), 0);
    for (left, limit, error) in [
        (true, 1, GenerateError::Cancelled),
        (false, 8100, GenerateError::ContextOverflow),
    ] {
        let result = worker.run(&[8; 100], limit, &[], &AtomicBool::new(left));
        assert_eq!(result.err(), Some(error));
        assert_eq!(worker.cached(&[7; 100], 1), 99);
    }
}

#[test]
fn nothing_is_reused_after_an_error() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    assert_eq!(worker.cached(&[7; 100], 1), 0);
    let result = worker.run(&[INVALID; 100], 1, &[], &AtomicBool::new(false));
    assert!(matches!(result, Err(GenerateError::Model(_))));
    assert_eq!(worker.cached(&[7; 100], 1), 0);
}

#[test]
fn reading_ahead_ends_where_the_context_does() {
    let model = ScriptedModel::new(|_: &[u32], _| vec![1]).with_context(200);
    let worker = Worker::new(model);
    worker.read_ahead(&[7; 500]).unwrap();
    assert_eq!(worker.cached(&[7; 199], 1), 198);
}

#[test]
fn a_short_request_leaves_the_instructions_of_an_agent_in_the_cache() {
    let instructions: Vec<u32> = (0..1000).collect();
    // The second short request begins like the instructions.
    for (short, sessions) in [
        (&[7; 600][..], [[0, 0], [576, 960], [576, 960]]),
        (&instructions[..400], [[0, 384], [384, 960], [384, 960]]),
    ] {
        let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1; 300]));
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
fn a_short_request_does_not_wait_for_the_end_of_a_long_reply() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1; 6000]));
    let [started, done] = [(); 2].map(|()| AtomicBool::new(false));
    std::thread::scope(|scope| {
        let long = scope.spawn(|| {
            worker.run_stream(&[7; 100], 6000, &[], &AtomicBool::new(false), &mut |_| {
                started.store(true, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(1));
                !done.load(Ordering::SeqCst)
            })
        });
        while !started.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        assert_eq!(worker.cached(&[8; 1000], 100), 0);
        assert_eq!(worker.cached(&[8; 1000], 100), 960);
        done.store(true, Ordering::SeqCst);
        assert_eq!(long.join().unwrap().err(), Some(GenerateError::Cancelled));
    });
}

#[test]
fn replies_to_several_clients_are_written_together() {
    let reply = |read: &[u32], _| (read[0]..).step_by(10).take(1000).collect();
    let worker = Worker::new(ScriptedModel::new(reply));
    let start = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for client in 1..=4 {
            let (worker, start, cancel) = (&worker, &start, AtomicBool::new(false));
            scope.spawn(move || {
                start.wait();
                let result = worker.run(&[client; 100], 1000, &[], &cancel);
                assert_eq!(result.unwrap().tokens, reply(&[client], 0));
            });
        }
    });
    // No guess is right, so each of them would need 1000 passes of its own.
    let passes = worker.model().passes;
    assert!(passes < 2000, "{passes}");
}

#[test]
fn a_client_that_does_not_read_its_reply_does_not_hold_up_others() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| (0..1000).collect()));
    let start = std::sync::Barrier::new(2);
    let (done, other) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let (worker, start) = (&worker, &start);
        scope.spawn(move || {
            let cancel = AtomicBool::new(false);
            let result = worker.run_stream(&[8; 100], 1000, &[], &cancel, &mut |token| {
                if token == 100 {
                    start.wait();
                }
                true
            });
            done.send(result.is_ok())
        });
        start.wait();
        // This request has written less, so it goes first and runs the passes of both.
        let cancel = AtomicBool::new(false);
        let result = worker.run_stream(&[7; 100], 500, &[], &cancel, &mut |token| {
            token != 250 || other.recv_timeout(Duration::from_secs(4)) == Ok(true)
        });
        assert_eq!(result.unwrap().0.tokens.len(), 500);
    });
}

#[test]
fn a_request_does_not_end_while_its_reply_is_in_a_pass() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| (0..500).collect()));
    // This one stays first after the turn that reads the prompt, so the reply waits for it.
    let leader = lock(&worker.requests).start(0, 0);
    let cancel = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let reply = scope.spawn(|| worker.run(&[7; 10], 500, &[], &cancel));
        let gather = || lock(&worker.requests).gather(leader, 8, Instant::now());
        while gather().is_empty() {
            std::thread::yield_now();
        }
        cancel.store(true, Ordering::SeqCst);
        worker.changed.notify_all();
        std::thread::sleep(Duration::from_millis(50));
        assert!(!reply.is_finished());
        lock(&worker.requests).finish(leader, false, Instant::now());
        worker.changed.notify_all();
        let result = reply.join().unwrap();
        assert_eq!(result.err(), Some(GenerateError::Cancelled));
    });
}

#[test]
fn a_pass_that_fails_ends_the_requests_in_it() {
    let mut failed = 0;
    for _ in 0..20 {
        let worker = Worker::new(ScriptedModel::new(|read: &[u32], _| {
            let reply = (0..500).map(|i| if i == read[0] { INVALID } else { i });
            reply.collect()
        }));
        let start = std::sync::Barrier::new(2);
        let results = std::thread::scope(|scope| {
            let clients = [250, 1000].map(|client| {
                let (worker, start, cancel) = (&worker, &start, AtomicBool::new(false));
                scope.spawn(move || {
                    start.wait();
                    worker.run(&[client; 100], 500, &[], &cancel)
                })
            });
            clients.map(|client| client.join().unwrap().err())
        });
        assert!(results[0].is_some());
        failed += i32::from(results[1].is_some());
    }
    assert!(failed > 0);
}

/// Adds a request that has read most of its prompt and does not go on.
#[cfg(test)]
fn occupy<M: Model>(worker: &Worker<M>, prompt: usize, reply: usize) -> u64 {
    let mut requests = lock(&worker.requests);
    let id = requests.start(prompt + reply, 0);
    assert!(requests.extend(id, &[], prompt));
    requests.advance(id, &vec![7; prompt], Duration::from_secs(60));
    id
}

#[test]
fn a_request_without_room_ends_when_its_client_leaves() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    occupy(&worker, 6000, 100);
    let cancel = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let waiting = scope.spawn(|| worker.run(&[8; 5000], 100, &[], &cancel));
        while lock(&worker.requests).paused() == 0 {
            std::thread::yield_now();
        }
        let requests = lock(&worker.requests);
        cancel.store(true, Ordering::SeqCst);
        worker.changed.notify_all();
        drop(requests);
        let result = waiting.join().unwrap();
        assert_eq!(result.err(), Some(GenerateError::Cancelled));
    });
}

#[test]
fn the_end_of_a_request_wakes_up_those_that_wait() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    std::thread::scope(|scope| {
        let mut other = None;
        let result = worker.run_stream(&[7; 100], 6000, &[], &AtomicBool::new(false), &mut |_| {
            // The replies of both may take more room than there is.
            let run = || worker.run(&[8; 4000], 4100, &[1], &AtomicBool::new(false));
            other = Some(scope.spawn(run));
            while lock(&worker.requests).paused() == 0 {
                std::thread::yield_now();
            }
            false
        });
        assert_eq!(result.err(), Some(GenerateError::Cancelled));
        let end = Instant::now();
        assert!(other.unwrap().join().unwrap().is_ok());
        assert!(end.elapsed() < Duration::from_secs(2));
    });
}

#[test]
fn an_agent_finds_its_text_although_another_waits_for_the_room() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    let agent = occupy(&worker, 5000, 100);
    std::thread::scope(|scope| {
        let other = scope.spawn(|| worker.cached(&[8; 5000], 1));
        while lock(&worker.requests).paused() == 0 {
            std::thread::yield_now();
        }
        lock(&worker.requests).finish(agent, true, Instant::now());
        worker.changed.notify_all();
        assert_eq!(worker.cached(&[7; 5100], 1), 5000);
        // The other one goes on when the agent does not come back.
        assert_eq!(other.join().unwrap(), 0);
    });
}

#[test]
fn a_request_goes_on_as_soon_as_a_text_has_rested() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    let agent = occupy(&worker, 5000, 100);
    std::thread::scope(|scope| {
        let other = scope.spawn(|| worker.cached(&[8; 5000], 1));
        while lock(&worker.requests).paused() == 0 {
            std::thread::yield_now();
        }
        let start = Instant::now();
        let mut requests = lock(&worker.requests);
        let earlier = start + Duration::from_millis(100) - requests.rest;
        requests.finish(agent, true, earlier);
        drop(requests);
        worker.changed.notify_all();
        assert_eq!(other.join().unwrap(), 0);
        assert!(start.elapsed() < Duration::from_secs(2));
    });
}

#[test]
fn a_request_skips_what_another_has_read_in_the_meantime() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1]));
    let cancel = AtomicBool::new(false);
    let prompt = [7; 3000];
    let mut seat = worker.seat(&prompt[1..], (3000, 1), &cancel);
    let state = seat.start().unwrap();
    // The other one goes first.
    lock(&worker.requests).advance(seat.id, &[], Duration::from_secs(60));
    assert_eq!(worker.cached(&[7; 2000], 1), 0);
    let input = Input {
        started: Instant::now(),
        prompt: &prompt,
        reply: Reply::new(&Sampling::GREEDY),
    };
    let result = generate_timed(&mut seat, state, input, 1, &[], &mut |_| true);
    assert_eq!(lock(&worker.model).read, 3000);
    assert_eq!(result.unwrap().1.cached_prompt_tokens, 2000);
}

#[test]
fn requests_that_start_together_read_their_instructions_once() {
    let worker = Worker::new(ScriptedModel::new(|_: &[u32], _| vec![1; 20]));
    let start = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for agent in 0..4 {
            let (worker, start) = (&worker, &start);
            scope.spawn(move || {
                let prompt = [&[7; 1500][..], &[agent; 100]].concat();
                start.wait();
                worker.cached(&prompt, 20);
            });
        }
    });
    // One that starts during the turn of another one may read the same batch.
    let read = worker.model().read;
    assert!(read < 1500 + 4 * 200 + 3 * PREFILL_BATCH, "{read}");
}

#[test]
fn a_long_reply_ends_early_if_another_needs_the_room() {
    let model = ScriptedModel::new(|_: &[u32], _| vec![1; 9000]).with_context(17_408);
    let worker = Worker::new(model);
    occupy(&worker, 9000, 6000);
    let reply = worker.run(&[8; 64], 9000, &[], &AtomicBool::new(false));
    assert_eq!(reply.unwrap().tokens.len(), 8192);
}

#[test]
fn a_panic_ends_the_other_requests_with_an_error() {
    let worker = Worker::new(ScriptedModel::new(|read: &[u32], _| {
        assert_eq!(read[0], 7);
        vec![1; 6000]
    }));
    let started = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let long = scope.spawn(|| {
            worker.run_stream(&[7; 100], 6000, &[], &AtomicBool::new(false), &mut |_| {
                started.store(true, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(1));
                true
            })
        });
        while !started.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        let other = scope.spawn(|| worker.run(&[8; 100], 1, &[], &AtomicBool::new(false)));
        assert!(other.join().is_err());
        let error = GenerateError::Model(ModelError::InvalidState);
        assert_eq!(long.join().unwrap().err(), Some(error));
    });
}

/// Compares random requests of several clients with a model that reads everything. They
/// share this many tiles in the full layers and in the sliding ones, or none at all.
/// Returns how many went on with an earlier conversation, and how many found their text on
/// disk after a restart.
#[cfg(test)]
pub(crate) fn random_conversations(
    clients: u32,
    [tiles, places]: [usize; 2],
    disk: &(dyn Fn() -> Option<DiskCache> + Sync),
) -> [u32; 2] {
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
    let run = |worker: &Worker<_>, seed: &mut u32, chats: &mut [Vec<u32>; 4]| {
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
    let rounds = 200 / clients;
    let mut clients: Vec<_> = (0..clients)
        .map(|seed| (seed, Default::default()))
        .collect();
    let mut found = [0; 2];
    for _ in 0..rounds {
        let model = ScriptedModel::new(|read: &[u32], _| reply(read));
        let mut model = model.with_context(tiles * PROMPT_TILE);
        if places > 0 {
            model = model.with_sliding(places, 5 * PROMPT_TILE);
        }
        model.shares = places > 0;
        let worker = Worker::new(model).with_disk_cache(disk());
        lock(&worker.requests).rest = Duration::from_millis(1);
        std::thread::scope(|scope| {
            let requests = clients.iter_mut().map(|(seed, chats)| {
                let (worker, run) = (&worker, &run);
                scope.spawn(move || run(worker, seed, chats))
            });
            for client in requests.collect::<Vec<_>>() {
                let [returns, restored] = client.join().unwrap();
                found = [found[0] + returns, found[1] + restored];
            }
        });
    }
    found
}

#[test]
fn random_conversations_match_a_model_without_a_cache() {
    let [returns, restored] = random_conversations(1, [47, 47], &|| None);
    assert!(returns > 200 && restored == 0, "{returns} {restored}");
}

#[test]
fn random_conversations_match_although_the_sliding_layers_forget() {
    let [returns, _] = random_conversations(1, [47, 15], &|| None);
    assert!(returns > 20, "{returns}");
}

#[test]
fn random_requests_of_several_clients_match_a_model_without_a_cache() {
    let [returns, _] = random_conversations(4, [47, 47], &|| None);
    assert!(returns > 200, "{returns}");
}

#[test]
fn requests_that_cannot_share_the_cache_run_one_after_another() {
    assert_eq!(random_conversations(3, [47, 0], &|| None), [0, 0]);
}
