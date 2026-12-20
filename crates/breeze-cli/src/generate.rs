//! Greedy generation and single-worker execution.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[cfg(feature = "structured")]
use crate::grammar::{Constraint, ConstraintError, TokenMask, forced_span_with_mask};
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

/// Why generation finished.
#[derive(Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

/// Measured phase timings for one generation request.
pub struct GenerationTimings {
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
    let values = logits.values();
    let permitted = valid_count.min(values.len());
    if permitted == 0 {
        return Err(GenerateError::InvalidInput);
    }
    let mut best: Option<(u32, f32)> = None;
    for (index, value) in values.iter().take(permitted).enumerate() {
        if !value.is_finite() {
            return Err(GenerateError::NonFinite);
        }
        match best {
            None => best = Some((index as u32, *value)),
            Some((_, best_value)) if *value > best_value => {
                best = Some((index as u32, *value));
            }
            _ => {}
        }
    }
    best.map(|(token, _)| token)
        .ok_or(GenerateError::InvalidInput)
}

/// Per-model generation state exposes its committed position.
pub trait StateCursor {
    fn cursor(&self) -> usize;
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
        prompt,
        max_tokens,
        stop_ids,
        cancel,
        &mut |_| true,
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
        prefill_ns: elapsed_ns(start, prefill_end),
        ttft_ns: first_token.map(|at| elapsed_ns(start, at)),
        decode_ns: first_token.map(|at| elapsed_ns(at, end)).unwrap_or(0),
        total_ns: elapsed_ns(start, end),
    }
}

fn generate_greedy_timed<M, S, F>(
    model: &mut M,
    state: &mut S,
    prompt: &[u32],
    max_tokens: usize,
    stop_ids: &[u32],
    cancel: &AtomicBool,
    on_token: &mut F,
) -> Result<(Generated, GenerationTimings), GenerateError>
where
    M: Model<State = S>,
    S: StateCursor,
    F: FnMut(u32) -> bool + ?Sized,
{
    let start = Instant::now();
    if prompt.is_empty() || max_tokens == 0 {
        return Err(GenerateError::InvalidInput);
    }
    let required = state
        .cursor()
        .checked_add(prompt.len())
        .and_then(|value| value.checked_add(max_tokens))
        .ok_or(GenerateError::ContextOverflow)?;
    if required > model.context_limit() {
        return Err(GenerateError::ContextOverflow);
    }
    let mut logits = None;
    for chunk in prompt.chunks(128) {
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        logits = Some(model.advance(state, chunk)?);
    }
    let prefill_end = Instant::now();
    let mut logits = logits.ok_or(GenerateError::InvalidInput)?;
    let valid_count = model.valid_token_count();
    let mut tokens = Vec::with_capacity(max_tokens);
    let mut first_token = None;
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        let next = greedy_token_masked(&logits, valid_count)?;
        if stop_ids.contains(&next) {
            if cancel.load(Ordering::SeqCst) {
                return Err(GenerateError::Cancelled);
            }
            let _ = model.advance(state, &[next])?;
            if cancel.load(Ordering::SeqCst) {
                return Err(GenerateError::Cancelled);
            }
            let completion_tokens = tokens.len() + 1;
            let end = Instant::now();
            let timings = build_timings(start, prefill_end, first_token, end);
            return Ok((
                Generated {
                    tokens,
                    stop_token: Some(next),
                    completion_tokens,
                    finish_reason: FinishReason::Stop,
                },
                timings,
            ));
        }
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        let next_logits = model.advance(state, &[next])?;
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        tokens.push(next);
        if first_token.is_none() {
            first_token = Some(Instant::now());
        }
        if !on_token(next) {
            return Err(GenerateError::Cancelled);
        }
        if tokens.len() == max_tokens {
            let completion_tokens = tokens.len();
            let end = Instant::now();
            let timings = build_timings(start, prefill_end, first_token, end);
            return Ok((
                Generated {
                    tokens,
                    stop_token: None,
                    completion_tokens,
                    finish_reason: FinishReason::Length,
                },
                timings,
            ));
        }
        logits = next_logits;
    }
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
    let mut logits = None;
    for chunk in prompt.chunks(128) {
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        logits = Some(model.advance(state, chunk)?);
    }
    let mut logits = logits.ok_or(GenerateError::InvalidInput)?;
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
}

impl<M: Model> Worker<M>
where
    M::State: StateCursor,
{
    pub fn new(model: M) -> Self {
        Self { model }
    }

    pub fn run(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        cancel: &AtomicBool,
    ) -> Result<Generated, GenerateError> {
        let mut session = match decide(&Session::new(), Command::Cold) {
            Ok(transition) => transition.into_next(),
            Err(_) => return Err(GenerateError::Model(ModelError::InvalidState)),
        };
        let result = (|| {
            let mut state = self.model.start()?;
            generate_greedy(
                &mut self.model,
                &mut state,
                prompt,
                max_tokens,
                stop_ids,
                cancel,
            )
        })();
        if let Ok(transition) = decide(&session, Command::Cancel) {
            session = transition.into_next();
            let _ = decide(&session, Command::Release);
        }
        result
    }

    pub fn run_stream(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop_ids: &[u32],
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Generated, GenerationTimings), GenerateError> {
        let mut session = match decide(&Session::new(), Command::Cold) {
            Ok(transition) => transition.into_next(),
            Err(_) => return Err(GenerateError::Model(ModelError::InvalidState)),
        };
        let result = (|| {
            let mut state = self.model.start()?;
            generate_greedy_timed(
                &mut self.model,
                &mut state,
                prompt,
                max_tokens,
                stop_ids,
                cancel,
                on_token,
            )
        })();
        if let Ok(transition) = decide(&session, Command::Cancel) {
            session = transition.into_next();
            let _ = decide(&session, Command::Release);
        }
        result
    }

    pub fn model(&mut self) -> &mut M {
        &mut self.model
    }
}
