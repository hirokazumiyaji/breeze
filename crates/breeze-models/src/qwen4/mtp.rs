//! Native MTP proposal verification with exact target rollback.

use alloc::vec::Vec;

use crate::{Checkpoint, Logits, Model, ModelError};

/// One proposed draft token.
pub struct Candidate {
    pub token: u32,
}

impl Candidate {
    pub const fn new(token: u32) -> Self {
        Self { token }
    }
}

/// Result of verifying a consecutive candidate prefix against target choices.
pub struct VerifiedBatch {
    committed: Vec<u32>,
    pub accepted: usize,
    pub replacement: Option<u32>,
    pub replayed: usize,
    pub cancelled: bool,
    pub eos: bool,
}

impl VerifiedBatch {
    pub fn ids(&self) -> &[u32] {
        &self.committed
    }

    pub fn is_empty(&self) -> bool {
        self.committed.is_empty()
    }
}

/// Explicit MTP mode configuration.
#[derive(Debug, PartialEq, Eq)]
pub struct MtpConfig {
    pub depth: u8,
    pub draft_present: bool,
    pub draft_shape_matches: bool,
}

/// Validated MTP depth; speculation is disabled by default.
#[derive(Debug, PartialEq, Eq)]
pub enum MtpDepth {
    Disabled,
    One,
    Two,
}

impl MtpDepth {
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::One => "depth1",
            Self::Two => "depth2",
        }
    }
}

/// MTP configuration/weight refusal.
#[derive(Debug, PartialEq, Eq)]
pub enum MtpError {
    MissingWeights,
    IncompatibleWeights,
    InvalidDepth,
}

impl core::fmt::Display for MtpError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(match self {
            Self::MissingWeights => "MTP draft weights are missing",
            Self::IncompatibleWeights => "MTP draft weights are incompatible with the target",
            Self::InvalidDepth => "MTP depth must be 0, 1 or 2",
        })
    }
}

impl core::error::Error for MtpError {}

impl MtpConfig {
    pub fn validate(&self) -> Result<MtpDepth, MtpError> {
        match self.depth {
            0 => Ok(MtpDepth::Disabled),
            1 | 2 => {
                if !self.draft_present {
                    return Err(MtpError::MissingWeights);
                }
                if !self.draft_shape_matches {
                    return Err(MtpError::IncompatibleWeights);
                }
                Ok(if self.depth == 1 {
                    MtpDepth::One
                } else {
                    MtpDepth::Two
                })
            }
            _ => Err(MtpError::InvalidDepth),
        }
    }
}

/// Pure prefix verification: accepted proposed tokens plus the first target
/// replacement token, matching the verified batch commit rule.
pub fn verify_ids(proposed: &[u32], target: &[u32]) -> Vec<u32> {
    let mut committed = Vec::new();
    let limit = proposed.len().min(target.len());
    for index in 0..limit {
        if proposed[index] == target[index] {
            committed.push(proposed[index]);
        } else {
            committed.push(target[index]);
            return committed;
        }
    }
    committed
}

type VerifyOutcome = (Vec<u32>, Option<u32>, Option<Logits>, bool, Checkpoint);

fn greedy_token(logits: &Logits) -> Result<u32, ModelError> {
    if logits.is_empty() {
        return Err(ModelError::InvalidState);
    }
    let mut best = 0_u32;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in logits.values().iter().enumerate() {
        if !value.is_finite() {
            return Err(ModelError::NonFinite);
        }
        if *value > best_value {
            best_value = *value;
            best = u32::try_from(index).map_err(|_| ModelError::InvalidState)?;
        }
    }
    Ok(best)
}

/// Speculative verification state: committed target state, saved checkpoint
/// and previous target logits, with private draft history alignment.
pub struct SpeculativeState<M: Model> {
    model: M,
    state: M::State,
    checkpoint: Checkpoint,
    logits: Option<Logits>,
    eos_token: Option<u32>,
    cancelled: bool,
    finished: bool,
    committed: Vec<u32>,
    draft_cursor: usize,
}

impl<M: Model> SpeculativeState<M> {
    /// Start speculation over a target model with an optional EOS token.
    pub fn new(mut model: M, eos_token: Option<u32>) -> Result<Self, ModelError> {
        let state = model.start()?;
        let checkpoint = model.checkpoint(&state)?;
        Ok(Self {
            model,
            state,
            checkpoint,
            logits: None,
            eos_token,
            cancelled: false,
            finished: false,
            committed: Vec::new(),
            draft_cursor: 0,
        })
    }

    /// Prefill the target state and align draft history to the committed prefix.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<(), ModelError> {
        if self.finished {
            return Err(ModelError::InvalidState);
        }
        if prompt.is_empty() {
            return Err(ModelError::InvalidInput);
        }
        let logits = match self.model.advance(&mut self.state, prompt) {
            Ok(logits) => logits,
            Err(error) => return Err(self.rollback(error)),
        };
        let checkpoint = match self.model.checkpoint(&self.state) {
            Ok(checkpoint) => checkpoint,
            Err(error) => return Err(self.rollback(error)),
        };
        self.logits = Some(logits);
        self.checkpoint = checkpoint;
        self.committed.extend_from_slice(prompt);
        self.align_draft();
        Ok(())
    }

    pub fn committed(&self) -> &[u32] {
        &self.committed
    }

    /// Draft KV/index cursor aligned to the committed target history.
    pub fn draft_cursor(&self) -> usize {
        self.draft_cursor
    }

    pub fn logits(&self) -> Option<&Logits> {
        self.logits.as_ref()
    }

    pub fn state_checkpoint(&mut self) -> Result<Checkpoint, ModelError> {
        self.model.checkpoint(&self.state)
    }

    /// Request cancellation; the next verification publishes nothing.
    pub fn cancel(&mut self) {
        self.cancelled = true;
    }

    fn align_draft(&mut self) {
        self.draft_cursor = self.committed.len();
    }

    fn rollback(&mut self, error: ModelError) -> ModelError {
        match self.model.restore(&self.checkpoint) {
            Ok(restored) => {
                self.state = restored;
                error
            }
            Err(restore_error) => {
                self.finished = true;
                restore_error
            }
        }
    }

    /// Verify up to two candidates serially against preceding target logits.
    ///
    /// Rejected candidates are never applied, so rejection only consumes the
    /// target replacement; target state is committed at the end of the call and
    /// restored on an API error. EOS finishes speculation for later batches.
    pub fn verify(&mut self, candidates: &[Candidate]) -> Result<VerifiedBatch, ModelError> {
        if self.finished {
            return Err(ModelError::InvalidState);
        }
        if self.cancelled {
            self.cancelled = false;
            return Ok(VerifiedBatch {
                committed: Vec::new(),
                accepted: 0,
                replacement: None,
                replayed: 0,
                cancelled: true,
                eos: false,
            });
        }
        if candidates.len() > 2 {
            return Err(ModelError::InvalidInput);
        }
        let result = (|| -> Result<VerifyOutcome, ModelError> {
            let mut next_logits: Option<Logits> = None;
            let initial: &Logits = self.logits.as_ref().ok_or(ModelError::InvalidState)?;
            let mut current: &Logits = initial;
            let mut proposed = Vec::new();
            let mut replacement = None;
            let mut eos = false;
            for candidate in candidates {
                let target = greedy_token(current)?;
                if candidate.token == target {
                    proposed.push(target);
                    let next = self.model.advance(&mut self.state, &[target])?;
                    next_logits = Some(next);
                    current = next_logits.as_ref().ok_or(ModelError::InvalidState)?;
                    if Some(target) == self.eos_token {
                        eos = true;
                        break;
                    }
                } else {
                    replacement = Some(target);
                    if Some(target) == self.eos_token {
                        eos = true;
                    }
                    break;
                }
            }
            if let Some(target) = replacement {
                let next = self.model.advance(&mut self.state, &[target])?;
                next_logits = Some(next);
            }
            let checkpoint = self.model.checkpoint(&self.state)?;
            Ok((proposed, replacement, next_logits, eos, checkpoint))
        })();
        match result {
            Ok((mut proposed, replacement, next_logits, eos, checkpoint)) => {
                if let Some(target) = replacement {
                    proposed.push(target);
                }
                let accepted = if replacement.is_some() {
                    proposed.len().saturating_sub(1)
                } else {
                    proposed.len()
                };
                if let Some(logits) = next_logits {
                    self.logits = Some(logits);
                }
                self.committed.extend_from_slice(&proposed);
                self.align_draft();
                self.finished = eos;
                self.checkpoint = checkpoint;
                Ok(VerifiedBatch {
                    committed: proposed,
                    accepted,
                    replacement,
                    replayed: 0,
                    cancelled: false,
                    eos,
                })
            }
            Err(error) => Err(self.rollback(error)),
        }
    }
}
