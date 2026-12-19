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

    fn checkpoint(&mut self, state: &Self::State) -> Result<Checkpoint, ModelError>;

    fn restore(&mut self, snapshot: &Checkpoint) -> Result<Self::State, ModelError>;

    fn context_limit(&self) -> usize;

    fn valid_token_count(&self) -> usize {
        usize::MAX
    }
}
