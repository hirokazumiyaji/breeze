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

const SCAN_BLOCK: usize = 32;

// Visits every value so that the compiler can vectorize the comparison.
fn needs_scan(block: &[f32], highest: f32) -> bool {
    block.iter().fold(false, |found, &value| {
        found | !((value > f32::NEG_INFINITY) & (value <= highest))
    })
}

/// The score of a token and the token.
pub type Candidate = (f32, u32);

/// Where the KV cache has a tile of a text: in the layers that see the whole text, and in
/// those that only see its end.
pub type Tile = [u32; 2];

/// The full layers in a `Tile`.
pub const FULL: usize = 0;

/// The layers with a sliding window in a `Tile`.
pub const SLIDING: usize = 1;

/// The KV cache that all states of a model share.
pub struct SharedCache {
    /// How many tiles the full layers have, and how many the sliding ones.
    pub tiles: [usize; 2],
    /// How many tokens the sliding layers see.
    pub window: usize,
}

/// How many candidates for the next token there are at most.
pub const CANDIDATES: usize = 64;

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

    /// The highest scores with their tokens, best first. Equal scores keep the order of
    /// their IDs.
    pub fn top(scores: &[f32], count: usize) -> Result<Vec<Candidate>, ModelError> {
        let mut top = Vec::with_capacity(count + 1);
        let mut lowest = f32::NEG_INFINITY;
        for (block, chunk) in scores.chunks(SCAN_BLOCK).enumerate() {
            if !needs_scan(chunk, lowest) {
                continue;
            }
            for (index, &score) in chunk.iter().enumerate() {
                if !score.is_finite() {
                    return Err(ModelError::NonFinite);
                }
                if score > lowest {
                    let place = top.partition_point(|&(other, _)| other >= score);
                    top.insert(place, (score, (block * SCAN_BLOCK + index) as u32));
                    top.truncate(count);
                    if top.len() == count {
                        lowest = top[count - 1].0;
                    }
                }
            }
        }
        Ok(top)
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

    /// The best candidates for the token after `ids`, best first.
    fn candidates(
        &mut self,
        state: &mut Self::State,
        ids: &[u32],
    ) -> Result<Vec<Candidate>, ModelError> {
        let logits = self.advance(state, ids)?;
        let count = logits.len().min(self.valid_token_count());
        Logits::top(&logits.values()[..count], CANDIDATES)
    }

    /// How many tokens one call of `verify` or `draft` takes at most, for all its texts
    /// together.
    fn verify_window(&self) -> usize {
        0
    }

    /// Commit the known token of each text and the guesses after it for as long as `pick`
    /// chooses the same ones from the candidates. It also gets the index of the text.
    /// Returns what it has chosen for each text.
    fn verify(
        &mut self,
        _texts: &mut [(&mut Self::State, &[u32])],
        _pick: &mut dyn FnMut(usize, &[Candidate]) -> u32,
    ) -> Result<Vec<Vec<u32>>, ModelError> {
        Err(ModelError::Unsupported)
    }

    /// Guess the tokens after the known one of each text, which the next step commits.
    /// The number says how many tokens of the window the text takes, one of them for the
    /// known token. `pick` gets the index of the text and chooses each guess from its
    /// candidates. Without a draft model there are none.
    fn draft(
        &mut self,
        _texts: &[(&Self::State, u32, usize)],
        _pick: &mut dyn FnMut(usize, &[Candidate]) -> u32,
    ) -> Result<(), ModelError> {
        Ok(())
    }

    /// Commit input positions whose predictions will be discarded.
    fn prefill(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<(), ModelError> {
        self.advance(state, ids).map(drop)
    }

    /// The KV cache that all states share, unless each state has one of its own.
    fn shared_cache(&self) -> Option<SharedCache> {
        None
    }

    /// How many bytes a tile has in the full layers and in the sliding ones.
    fn tile_sizes(&self) -> [usize; 2] {
        [0; 2]
    }

    /// Copy tiles of the KV cache out of the model. The full layers come first, with one
    /// tile after the other.
    fn export_tiles(&mut self, _tiles: &[Tile]) -> Result<Vec<u8>, ModelError> {
        Err(ModelError::Unsupported)
    }

    /// Put back what `export_tiles` of the same model returned for as many tiles of these
    /// layers.
    fn import_tiles(
        &mut self,
        _layers: usize,
        _tiles: &[u32],
        _saved: &[u8],
    ) -> Result<(), ModelError> {
        Err(ModelError::Unsupported)
    }

    /// Use all memory of the model for a moment. macOS takes it away from a GPU that has
    /// done nothing for a second, and the next call would have to wait for it.
    fn touch(&mut self) {}

    fn checkpoint(&mut self, state: &Self::State) -> Result<Checkpoint, ModelError>;

    fn restore(&mut self, snapshot: &Checkpoint) -> Result<Self::State, ModelError>;

    fn context_limit(&self) -> usize;

    fn valid_token_count(&self) -> usize {
        usize::MAX
    }
}
