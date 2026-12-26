//! Choosing the next token from the candidates of the model.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;

use breeze_models::Candidate;

pub struct Sampling {
    /// Zero always takes the best candidate.
    pub temperature: f32,
    /// Only the best candidates that have this share together are taken.
    pub top_p: f32,
}

impl Sampling {
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_p: 1.0,
    };

    pub fn pick(&self, candidates: &[Candidate]) -> u32 {
        draw(&self.shares(candidates), random())
    }

    /// The candidates that may be taken and how often, relative to the best one.
    fn shares(&self, candidates: &[Candidate]) -> Vec<Candidate> {
        let (best, first) = candidates[0];
        if self.temperature == 0.0 {
            return vec![(1.0, first)];
        }
        let share = |&(score, token): &_| (f32::exp((score - best) / self.temperature), token);
        let mut shares: Vec<Candidate> = candidates.iter().map(share).collect();
        let mut enough = self.top_p * total(&shares);
        let last = shares.iter().position(|(share, _)| {
            enough -= share;
            enough <= 0.0
        });
        shares.truncate(last.map_or(shares.len(), |last| last + 1));
        shares
    }
}

fn total(shares: &[Candidate]) -> f32 {
    shares.iter().map(|(share, _)| share).sum()
}

/// A number from 0 up to 1.
fn random() -> f32 {
    // Every state has other keys, which spares a dependency.
    (RandomState::new().hash_one(()) >> 40) as f32 / (1 << 24) as f32
}

fn draw(shares: &[Candidate], random: f32) -> u32 {
    let mut rest = random * total(shares);
    let drawn = shares.iter().find(|(share, _)| {
        rest -= share;
        rest < 0.0
    });
    // Rounding may leave a little.
    drawn.unwrap_or(&shares[0]).1
}

#[test]
fn tokens_are_drawn_as_often_as_their_scores_say() {
    let candidates = [(6_f32.ln(), 7), (3_f32.ln(), 2), (1_f32.ln(), 5)];
    for (temperature, top_p, ends) in [
        (1.0, 1.0, &[0.6, 0.9, 1.0][..]),
        (0.5, 1.0, &[36.0 / 46.0, 45.0 / 46.0, 1.0]),
        (1.0, 0.95, &[0.6, 0.9, 1.0]),
        (1.0, 0.8, &[6.0 / 9.0, 1.0]),
        (1.0, 0.5, &[1.0]),
        (1.0, 0.0, &[1.0]),
        (0.0, 1.0, &[1.0]),
        (0.001, 1.0, &[1.0]),
    ] {
        let sampling = Sampling { temperature, top_p };
        let shares = sampling.shares(&candidates);
        let mut start = 0.0;
        for ((_, token), end) in candidates.iter().zip(ends) {
            for random in [start + 1e-4, end - 1e-4] {
                assert_eq!(draw(&shares, random), *token, "{temperature} {top_p}");
            }
            start = *end;
        }
    }
    assert_eq!(draw(&[(1.0, 7), (1.0, 2)], 0.0), 7);
}
