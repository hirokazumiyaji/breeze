#![no_std]
#![forbid(unsafe_code)]

//! Model logic for Breeze.

extern crate alloc;

use alloc::vec::Vec;

use breeze_core::budget::MemoryPlan;
use qwen4::weights::{ValidatedIndex, ValidatedTensor};

pub mod muse_glimmer;
pub mod qwen4;
pub mod radix;

/// Model construction, state-transition and verification failures.
#[derive(Debug, PartialEq, Eq)]
pub enum ModelError {
    InvalidInput,
    ContextOverflow,
    InvalidState,
    InvalidCheckpoint,
    MissingTensor,
    InvalidTensor,
    InvalidWeights,
    InvalidActivations,
    NonFinite,
    Unsupported,
}

impl core::fmt::Display for ModelError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput => formatter.write_str("model input is invalid"),
            Self::ContextOverflow => formatter.write_str("model context is full"),
            Self::InvalidState => formatter.write_str("model state is invalid"),
            Self::InvalidCheckpoint => formatter.write_str("checkpoint is invalid"),
            Self::MissingTensor => formatter.write_str("checkpoint tensor is missing"),
            Self::InvalidTensor => formatter.write_str("checkpoint tensor is invalid"),
            Self::InvalidWeights => formatter.write_str("model weights are invalid"),
            Self::InvalidActivations => formatter.write_str("model activations are invalid"),
            Self::NonFinite => formatter.write_str("model values must be finite"),
            Self::Unsupported => formatter.write_str("unsupported model feature"),
        }
    }
}

impl core::error::Error for ModelError {}

const SCAN_BLOCK: usize = 256;

// Visits every value so that the compiler can vectorize the comparison.
fn needs_scan(block: &[f32], highest: f32) -> bool {
    block.iter().fold(false, |found, &value| {
        found | !((value > f32::NEG_INFINITY) & (value <= highest))
    })
}

/// Next-position logits for one token position.
pub struct Logits {
    values: Vec<f32>,
}

impl Logits {
    pub fn new(values: Vec<f32>) -> Self {
        Self { values }
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// A nondecreasing transform may create ties, so compare transformed records in ID order.
    pub fn greedy_monotonic(
        &self,
        valid_count: usize,
        transform: impl Fn(f32) -> f32,
    ) -> Result<u32, ModelError> {
        Self::greedy_scores(&self.values, valid_count, transform)
    }

    pub fn greedy_scores(
        values: &[f32],
        valid_count: usize,
        transform: impl Fn(f32) -> f32,
    ) -> Result<u32, ModelError> {
        let mut best = f32::NEG_INFINITY;
        let mut highest = f32::NEG_INFINITY;
        let mut token = None;
        let count = values.len().min(valid_count);
        for (block, chunk) in values[..count].chunks(SCAN_BLOCK).enumerate() {
            if !needs_scan(chunk, highest) {
                continue;
            }
            for (index, &raw) in chunk.iter().enumerate() {
                if !raw.is_finite() {
                    return Err(ModelError::NonFinite);
                }
                if raw > highest {
                    highest = raw;
                    let value = transform(raw);
                    if !value.is_finite() {
                        return Err(ModelError::NonFinite);
                    }
                    if value > best {
                        best = value;
                        token = Some((block * SCAN_BLOCK + index) as u32);
                    }
                }
            }
        }
        token.ok_or(ModelError::InvalidInput)
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// Opaque complete model checkpoint.
pub struct Checkpoint {
    bytes: Vec<u8>,
}

impl Checkpoint {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Host storage reader for one validated logical tensor.
pub trait WeightSource {
    fn read_tensor(&mut self, tensor: &ValidatedTensor) -> Result<Vec<u8>, ModelError>;
}

/// Architecture factory; the host supplies validated index, plan and storage.
pub trait Architecture {
    type Engine: Model;

    fn load(
        &mut self,
        index: ValidatedIndex,
        plan: MemoryPlan,
        source: &mut dyn WeightSource,
    ) -> Result<Self::Engine, ModelError>;
}

/// Pure model state-transition interface.
pub trait Model {
    type State;

    fn start(&mut self) -> Result<Self::State, ModelError>;

    fn advance(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<Logits, ModelError>;

    fn advance_greedy(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<u32, ModelError> {
        let logits = self.advance(state, ids)?;
        logits.greedy_monotonic(self.valid_token_count(), core::convert::identity)
    }

    fn greedy_window(&self) -> usize {
        0
    }

    /// Commit the known token and only the draft prefix that agrees with greedy decoding.
    fn verify_greedy(
        &mut self,
        _state: &mut Self::State,
        _ids: &[u32],
    ) -> Result<Vec<u32>, ModelError> {
        Err(ModelError::Unsupported)
    }

    /// Guess the tokens after `id`, which the next step commits. Without a draft
    /// model there is no result. Otherwise it starts with `id`.
    fn draft(&mut self, _state: &Self::State, _id: u32) -> Result<Option<Vec<u32>>, ModelError> {
        Ok(None)
    }

    /// Commit input positions whose predictions will be discarded.
    fn prefill(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<(), ModelError> {
        self.advance(state, ids).map(drop)
    }

    /// How many tiles the KV cache has that all states share. Zero if each state
    /// has a cache of its own.
    fn cache_tiles(&self) -> usize {
        0
    }

    /// Copy tiles of the KV cache out of the model.
    fn export_tiles(&mut self, _tiles: &[u32]) -> Result<Vec<u8>, ModelError> {
        Err(ModelError::Unsupported)
    }

    /// Put back what `export_tiles` returned for as many tiles of the same model.
    fn import_tiles(&mut self, _tiles: &[u32], _saved: &[u8]) -> Result<(), ModelError> {
        Err(ModelError::Unsupported)
    }

    fn checkpoint(&mut self, state: &Self::State) -> Result<Checkpoint, ModelError>;

    fn restore(&mut self, snapshot: &Checkpoint) -> Result<Self::State, ModelError>;

    fn context_limit(&self) -> usize;

    fn valid_token_count(&self) -> usize {
        usize::MAX
    }
}
