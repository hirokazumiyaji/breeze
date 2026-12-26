//! Choosing the next token from the candidates of the model.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::vec::IntoIter;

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

    /// Picks a token. A guess for it is often right, but does not change how often each
    /// token is picked.
    fn pick(&self, candidates: &[Candidate], guess: Option<&Guess>) -> u32 {
        let shares = self.shares(candidates);
        match guess {
            Some(guess) => check(&shares, guess, [random(), random()]),
            None => draw(&shares, random()),
        }
    }

    /// The candidates that may be taken and how often.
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
        let total = total(&shares);
        for (share, _) in &mut shares {
            *share /= total;
        }
        shares
    }
}

/// A token and the shares that it was drawn from.
pub type Guess = (u32, Vec<Candidate>);

/// The tokens of a reply so far, and how to choose the next ones.
pub struct Reply {
    sampling: Sampling,
    tokens: Vec<u32>,
    /// How unlikely the model found each token, as the negative logarithm of its share.
    doubts: Vec<f32>,
    /// The header of each call that the reply may contain, and the tokens that follow it.
    calls: Vec<[Vec<u32>; 2]>,
    /// The tokens that come next, whatever the model wants.
    due: IntoIter<u32>,
}

impl Reply {
    pub fn new(&Sampling { temperature, top_p }: &Sampling) -> Self {
        Self {
            sampling: Sampling { temperature, top_p },
            tokens: Vec::new(),
            doubts: Vec::new(),
            calls: Vec::new(),
            due: Vec::new().into_iter(),
        }
    }

    pub fn with_calls(sampling: &Sampling, calls: Vec<[Vec<u32>; 2]>) -> Self {
        Self {
            calls,
            ..Self::new(sampling)
        }
    }

    /// Guesses the next token from the candidates of a draft model.
    pub fn guess(&self, candidates: &[Candidate]) -> Guess {
        let shares = self.sampling.shares(candidates);
        (draw(&shares, random()), shares)
    }

    /// Chooses the next token.
    pub fn choose(&mut self, candidates: &[Candidate], guess: Option<&Guess>) -> u32 {
        let plain = Sampling {
            temperature: 1.0,
            top_p: 1.0,
        };
        let shares = plain.shares(candidates);
        let mut candidates = Vec::from(candidates);
        // The model gets surer of a passage each time that it repeats it, so it may never
        // end by itself. A repetition that is wanted is likely from its beginning.
        if let Some((next, repeated)) = repetition(&self.tokens) {
            let doubt: f32 = self.doubts.iter().rev().take(repeated).sum();
            for (score, token) in &mut candidates {
                if *token == next {
                    *score -= doubt * repeated as f32 / PATIENCE;
                }
            }
            candidates.sort_by(|(a, _), (b, _)| b.total_cmp(a));
        }
        let pick = || self.sampling.pick(&candidates, guess);
        let token = self.due.next().unwrap_or_else(pick);
        self.doubts.push(-share_of(&shares, token).ln());
        self.tokens.push(token);
        // Muse sometimes gets the beginning of a call wrong, although its header names the
        // function. The agent would lose that call.
        let mut calls = self.calls.iter();
        if let Some([_, start]) = calls.find(|[header, _]| self.tokens.ends_with(header)) {
            self.due = Vec::from(&start[..]).into_iter();
        }
        token
    }
}

/// With this many repeated tokens, all doubt about them counts.
const PATIENCE: f32 = 256.0;

/// Finds a passage that the text has just repeated for the third time in a row or is
/// repeating since then. Returns the token that goes on with it, and how many tokens
/// are the same as one passage before.
fn repetition(text: &[u32]) -> Option<(u32, usize)> {
    let end = text.len();
    let length = (1..=end / 3).find(|n| text[end - 2 * n..] == text[end - 3 * n..end - n])?;
    let before = &text[..end - length];
    let pairs = text.iter().rev().zip(before.iter().rev());
    let repeated = pairs.take_while(|(a, b)| a == b).count();
    Some((text[end - length], repeated))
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

fn share_of(shares: &[Candidate], token: u32) -> f32 {
    let share = shares.iter().find(|(_, other)| *other == token);
    share.map_or(0.0, |(share, _)| *share)
}

/// Takes the guess as often as `shares` allows, or else a token that is guessed too
/// rarely.
fn check(shares: &[Candidate], (guess, offered): &Guess, random: [f32; 2]) -> u32 {
    if random[0] * share_of(offered, *guess) < share_of(shares, *guess) {
        return *guess;
    }
    let missing = |&(share, token): &_| (f32::max(share - share_of(offered, token), 0.0), token);
    let missing: Vec<Candidate> = shares.iter().map(missing).collect();
    draw(&missing, random[1])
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

#[test]
fn guesses_do_not_change_how_often_tokens_are_taken() {
    let shares = [(0.5, 7), (0.3, 2), (0.2, 5)];
    for (offered, expected) in [
        (vec![(1.0, 2)], 0.3),
        (vec![(1.0, 9)], 0.0),
        (vec![(0.6, 5), (0.3, 9), (0.1, 7)], 0.3),
        (vec![(0.5, 7), (0.3, 2), (0.2, 5)], 1.0),
    ] {
        let mut guess = (0, offered);
        let mut right = 0;
        let mut taken = [0; 10];
        for i in 0..100_000 {
            // These fractions fill a cube evenly.
            let random = [0.819_172_5, 0.671_043_6, 0.549_700_5]
                .map(|step| (i as f64 * step).fract() as f32);
            guess.0 = draw(&guess.1, random[0]);
            let token = check(&shares, &guess, [random[1], random[2]]);
            taken[token as usize] += 1;
            right += usize::from(token == guess.0);
        }
        let taken = shares.map(|(share, token)| (taken[token as usize], share));
        for (count, share) in [(right, expected)].into_iter().chain(taken) {
            let found = count as f32 / 100_000.0;
            assert!((found - share).abs() < 0.005, "{found} instead of {share}");
        }
    }
}

#[test]
fn a_call_begins_as_its_header_says() {
    let calls = vec![[vec![3, 4], vec![5, 6]], [vec![3, 7], vec![8]]];
    let mut reply = Reply::with_calls(&Sampling::GREEDY, calls);
    let mut choose = |token| reply.choose(&[(1.0, token), (0.0, 0)], None);
    let wanted = [3, 4, 1, 1, 1, 4, 3, 7, 1, 1];
    assert_eq!(wanted.map(&mut choose), [3, 4, 5, 6, 1, 4, 3, 7, 8, 1]);
}

#[test]
fn only_the_third_time_in_a_row_is_a_repetition() {
    for (text, expected) in [
        (&[][..], None),
        (&[4, 4], None),
        (&[4, 4, 4], Some((4, 2))),
        (&[9, 4, 4, 4, 4], Some((4, 3))),
        (&[1, 2, 3, 1, 2, 3, 1, 2], None),
        (&[1, 2, 3, 1, 2, 3, 1, 2, 3], Some((1, 6))),
        (&[8, 3, 1, 2, 3, 1, 2, 3, 1, 2], Some((3, 6))),
        (&[1, 2, 3, 1, 2, 3, 1, 2, 3, 5], None),
    ] {
        assert_eq!(repetition(text), expected, "{text:?}");
    }
}

#[test]
fn a_repetition_goes_on_if_the_model_was_sure_of_it() {
    for (lead, expected) in [(20.0, 5000), (2.0, 65), (1.0, 30)] {
        let mut reply = Reply::new(&Sampling::GREEDY);
        let mut choose = || reply.choose(&[(lead, 1), (0.0, 2)], None);
        let ones = (0..5000).take_while(|_| choose() == 1).count();
        assert_eq!(ones, expected);
    }
}
