//! Greedy generation and single-worker execution.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

use breeze_core::session::{Command, Session, decide};
use breeze_models::Logits;
use breeze_models::Model;
use breeze_models::ModelError;
use breeze_models::qwen4::forward::Qwen4State;

/// Why generation finished.
#[derive(Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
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
}

impl fmt::Display for GenerateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput => formatter.write_str("generation input is invalid"),
            Self::ContextOverflow => formatter.write_str("prompt and output exceed context"),
            Self::Model(error) => write!(formatter, "model failed: {error}"),
            Self::NonFinite => formatter.write_str("model produced non-finite logits"),
            Self::Cancelled => formatter.write_str("generation was cancelled"),
        }
    }
}

impl std::error::Error for GenerateError {}

impl From<ModelError> for GenerateError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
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

/// Choose the largest finite logit, breaking ties by smallest token ID.
pub fn greedy_token(logits: &Logits) -> Result<u32, GenerateError> {
    greedy_token_masked(logits, logits.len())
}

/// Generate greedily from token IDs using the pure transition API.
pub fn generate_greedy<M: Model<State = Qwen4State>>(
    model: &mut M,
    state: &mut Qwen4State,
    prompt: &[u32],
    max_tokens: usize,
    stop_ids: &[u32],
    cancel: &AtomicBool,
) -> Result<Generated, GenerateError> {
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
    let mut logits = logits.ok_or(GenerateError::InvalidInput)?;
    let valid_count = model.valid_token_count();
    let mut tokens = Vec::with_capacity(max_tokens);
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
            return Ok(Generated {
                tokens,
                stop_token: Some(next),
                completion_tokens,
                finish_reason: FinishReason::Stop,
            });
        }
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        let next_logits = model.advance(state, &[next])?;
        if cancel.load(Ordering::SeqCst) {
            return Err(GenerateError::Cancelled);
        }
        tokens.push(next);
        if tokens.len() == max_tokens {
            let completion_tokens = tokens.len();
            return Ok(Generated {
                tokens,
                stop_token: None,
                completion_tokens,
                finish_reason: FinishReason::Length,
            });
        }
        logits = next_logits;
    }
}

/// Single model-owning worker processing greedy requests sequentially.
pub struct Worker<M: Model<State = Qwen4State>> {
    model: M,
}

impl<M: Model<State = Qwen4State>> Worker<M> {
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

    pub fn model(&mut self) -> &mut M {
        &mut self.model
    }
}
