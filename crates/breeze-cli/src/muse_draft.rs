//! Weights of a DFlash2 draft model for Muse Glimmer 1.5, and the choice of its guesses.

use breeze_models::ModelError;
use breeze_models::muse_glimmer::weights::MuseMatrix;

pub const DRAFT_KV_HEADS: usize = 8;
pub const SELECTOR_RANK: usize = 256;
const CANDIDATES: usize = 16;
const SCAN_BLOCK: usize = 64;

/// The model also uses the embeddings and the output head of its target.
pub struct DraftWeights {
    /// The model reads the hidden states that enter these layers of its target.
    pub target_layers: Vec<usize>,
    /// Stands for each token that a pass guesses.
    pub mask_token: u32,
    pub features: MuseMatrix,
    pub feature_norm: Vec<f32>,
    pub layers: Vec<DraftLayerWeights>,
    pub final_norm: Vec<f32>,
    pub selector: SelectorWeights,
}

pub struct DraftLayerWeights {
    pub attention_norm: Vec<f32>,
    pub attention_conv: Vec<f32>,
    pub attention_conv_offsets: MuseMatrix,
    /// Query weights, then key weights.
    pub qk_norm: Vec<f32>,
    pub q_proj: MuseMatrix,
    pub k_proj: MuseMatrix,
    pub v_proj: MuseMatrix,
    pub o_proj: MuseMatrix,
    pub mlp_norm: Vec<f32>,
    pub mlp_conv: Vec<f32>,
    pub mlp_conv_offsets: MuseMatrix,
    pub mlp_gate: MuseMatrix,
    pub mlp_up: MuseMatrix,
    pub mlp_down: MuseMatrix,
}

/// Scores how well a candidate token follows the one before it.
pub struct SelectorWeights {
    pub hidden: MuseMatrix,
    pub predecessors: MuseMatrix,
    pub successors: MuseMatrix,
}

impl SelectorWeights {
    /// Picks the guesses after `id` one by one, scoring each candidate together
    /// with the guess before it. The logits and the products of `hidden` start
    /// with the row of `id`, which is known already.
    pub fn select(&self, id: u32, logits: &[f32], gates: &[f32]) -> Result<Vec<u32>, ModelError> {
        let gates = gates.as_chunks::<SELECTOR_RANK>().0;
        let rows = logits.chunks_exact(logits.len() / gates.len());
        let mut last = id;
        let mut guesses = Vec::with_capacity(gates.len());
        guesses.push(id);
        for (scores, gate) in rows.zip(gates).skip(1) {
            let mut context = self.predecessors.row(last as usize, SELECTOR_RANK)?;
            for (value, gate) in context.iter_mut().zip(gate) {
                *value *= gate;
            }
            let mut best = f32::NEG_INFINITY;
            for (score, token) in top_candidates(scores) {
                let successor = self.successors.row(token as usize, SELECTOR_RANK)?;
                let follows: f32 = context.iter().zip(successor).map(|(a, b)| a * b).sum();
                if score + follows > best {
                    (best, last) = (score + follows, token);
                }
            }
            guesses.push(last);
        }
        Ok(guesses)
    }
}

/// The highest scores and their tokens, best first.
fn top_candidates(scores: &[f32]) -> [(f32, u32); CANDIDATES] {
    let mut top = [(f32::NEG_INFINITY, 0); CANDIDATES];
    for (block, chunk) in scores.chunks(SCAN_BLOCK).enumerate() {
        let lowest = top[CANDIDATES - 1].0;
        if !chunk
            .iter()
            .fold(false, |any, &score| any | (score > lowest))
        {
            continue;
        }
        for (i, &score) in chunk.iter().enumerate() {
            if score > top[CANDIDATES - 1].0 {
                let at = top.partition_point(|&(other, _)| other >= score);
                top[at..].rotate_right(1);
                top[at] = (score, (block * SCAN_BLOCK + i) as u32);
            }
        }
    }
    top
}

#[test]
fn selector_weighs_candidates_by_the_guess_before_them() {
    use breeze_models::muse_glimmer::weights::MuseGgufMatrix;

    let matrix = |first_column: [f32; 100]| {
        let mut values = vec![0.0; 100 * SELECTOR_RANK];
        for (row, value) in values
            .as_chunks_mut::<SELECTOR_RANK>()
            .0
            .iter_mut()
            .zip(first_column)
        {
            row[0] = value;
        }
        MuseMatrix::Gguf(MuseGgufMatrix::from_f32(100, SELECTOR_RANK, values).unwrap())
    };
    let mut predecessor = [0.0; 100];
    predecessor[3] = 1.0;
    let mut successor = [0.0; 100];
    successor[70] = 5.0;
    let selector = SelectorWeights {
        hidden: matrix([0.0; 100]),
        predecessors: matrix(predecessor),
        successors: matrix(successor),
    };
    let mut logits = [0.0; 400];
    for row in logits.as_chunks_mut::<100>().0 {
        (row[3], row[70]) = (4.0, 1.0);
    }
    let guesses = |gate| {
        let gates = [gate; 4 * SELECTOR_RANK];
        selector.select(3, &logits, &gates).unwrap()
    };
    assert_eq!(guesses(0.0), [3, 3, 3, 3]);
    assert_eq!(guesses(1.0), [3, 70, 3, 70]);
}
