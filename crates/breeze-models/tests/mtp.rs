use breeze_models::qwen4::mtp::{Candidate, MtpConfig, MtpError, SpeculativeState, verify_ids};
use breeze_models::{Checkpoint, Logits, Model, ModelError};

struct CursorState {
    cursor: usize,
    history: u64,
}

struct CursorModel {
    targets: Vec<u32>,
    calls: usize,
    fail_on_call: Option<usize>,
    fail_restore: bool,
    checkpoint_calls: usize,
    fail_checkpoint_on: Option<usize>,
}

impl Model for CursorModel {
    type State = CursorState;

    fn start(&mut self) -> Result<Self::State, ModelError> {
        Ok(CursorState {
            cursor: 0,
            history: 0,
        })
    }

    fn advance(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<Logits, ModelError> {
        self.calls += 1;
        for id in ids {
            state.cursor += 1;
            state.history = state
                .history
                .wrapping_mul(0x100_0000_01b3)
                .wrapping_add(u64::from(*id) + 1);
        }
        if self.fail_on_call == Some(self.calls) {
            return Err(ModelError::InvalidState);
        }
        let target = self.targets.get(state.cursor).copied().unwrap_or(0);
        let mut values = vec![0.0_f32; 4];
        if let Some(slot) = values.get_mut(target as usize) {
            *slot = 10.0;
        }
        Ok(Logits::new(values))
    }

    fn checkpoint(&mut self, state: &Self::State) -> Result<Checkpoint, ModelError> {
        self.checkpoint_calls += 1;
        if self.fail_checkpoint_on == Some(self.checkpoint_calls) {
            return Err(ModelError::InvalidState);
        }
        let mut bytes = Vec::with_capacity(20);
        bytes.extend_from_slice(b"MTP1");
        bytes.extend_from_slice(&(state.cursor as u64).to_le_bytes());
        bytes.extend_from_slice(&state.history.to_le_bytes());
        Ok(Checkpoint::new(bytes))
    }

    fn restore(&mut self, snapshot: &Checkpoint) -> Result<Self::State, ModelError> {
        if self.fail_restore {
            return Err(ModelError::InvalidState);
        }
        let bytes = snapshot.bytes();
        if bytes.len() != 20 || &bytes[..4] != b"MTP1" {
            return Err(ModelError::InvalidCheckpoint);
        }
        let mut cursor = [0_u8; 8];
        cursor.copy_from_slice(&bytes[4..12]);
        let mut history = [0_u8; 8];
        history.copy_from_slice(&bytes[12..20]);
        Ok(CursorState {
            cursor: usize::try_from(u64::from_le_bytes(cursor))
                .map_err(|_| ModelError::InvalidCheckpoint)?,
            history: u64::from_le_bytes(history),
        })
    }

    fn context_limit(&self) -> usize {
        4096
    }

    fn valid_token_count(&self) -> usize {
        4
    }
}

fn model(targets: Vec<u32>) -> CursorModel {
    CursorModel {
        targets,
        calls: 0,
        fail_on_call: None,
        fail_restore: false,
        checkpoint_calls: 0,
        fail_checkpoint_on: None,
    }
}

fn spec(targets: Vec<u32>, eos: Option<u32>) -> SpeculativeState<CursorModel> {
    SpeculativeState::new(model(targets), eos).expect("state")
}

#[test]
fn acceptance_verify_ids_commits_prefix_and_replacement() {
    assert_eq!(verify_ids(&[1, 1], &[1, 0]), [1, 0]);
    assert_eq!(verify_ids(&[1, 2], &[1, 2]), [1, 2]);
    assert_eq!(verify_ids(&[1, 2, 3], &[1]), [1]);
    assert_eq!(verify_ids(&[], &[1]), Vec::<u32>::new());
}

#[test]
fn acceptance_lengths_zero_through_two_match_cold_replay() {
    for candidates in [vec![], vec![1], vec![1, 2]] {
        let mut spec = spec(vec![0, 1, 2, 3, 0], None);
        spec.prefill(&[0]).expect("prefill");
        let before = spec.committed().len();
        let mut batch = Vec::new();
        for candidate in &candidates {
            batch.push(Candidate::new(*candidate));
        }
        let verified = spec.verify(&batch).expect("verify");
        let mut direct = model(vec![0, 1, 2, 3, 0]);
        let mut state = direct.start().expect("start");
        let mut direct_logits = direct.advance(&mut state, &[0]).expect("prefill direct");
        if !verified.ids().is_empty() {
            direct_logits = direct
                .advance(&mut state, verified.ids())
                .expect("direct accepted");
        }
        assert_eq!(spec.committed().len(), before + verified.ids().len());
        assert_eq!(spec.draft_cursor(), spec.committed().len());
        assert_eq!(
            spec.logits().expect("logits").values(),
            direct_logits.values()
        );
        assert_eq!(
            spec.state_checkpoint().expect("checkpoint").bytes(),
            direct
                .checkpoint(&state)
                .expect("direct checkpoint")
                .bytes()
        );
        assert_eq!(verified.accepted, verified.ids().len());
        assert!(verified.replacement.is_none());
        assert_eq!(verified.replayed, 0);
    }
}

#[test]
fn mismatch_replays_none_and_commits_accepted_then_replacement() {
    let mut spec = spec(vec![0, 1, 0, 3], Some(3));
    spec.prefill(&[0]).expect("prefill");
    let verified = spec
        .verify(&[Candidate::new(1), Candidate::new(1)])
        .expect("verify mismatch");
    assert_eq!(verified.ids(), &[1, 0]);
    assert_eq!(verified.accepted, 1);
    assert_eq!(verified.replacement, Some(0));
    assert_eq!(verified.replayed, 0);
    assert!(!verified.eos);
    assert_eq!(spec.committed(), &[0, 1, 0]);
    assert_eq!(spec.draft_cursor(), 3);
    let mut direct = model(vec![0, 1, 0, 3]);
    let mut state = direct.start().expect("start");
    direct.advance(&mut state, &[0, 1, 0]).expect("direct");
    assert_eq!(
        spec.state_checkpoint().expect("checkpoint").bytes(),
        direct
            .checkpoint(&state)
            .expect("direct checkpoint")
            .bytes()
    );
}

#[test]
fn acceptance_error_rolls_back_target_state_and_keeps_logits() {
    let model = CursorModel {
        targets: vec![0, 1, 0, 3],
        calls: 0,
        fail_on_call: Some(3),
        fail_restore: false,
        checkpoint_calls: 0,
        fail_checkpoint_on: None,
    };
    let mut spec = SpeculativeState::new(model, None).expect("state");
    spec.prefill(&[0]).expect("prefill");
    let before = spec.state_checkpoint().expect("checkpoint");
    let logits_before = {
        let mut values = Vec::new();
        values.extend_from_slice(spec.logits().expect("logits").values());
        values
    };
    assert!(
        spec.verify(&[Candidate::new(1), Candidate::new(1)])
            .is_err()
    );
    assert_eq!(spec.committed(), &[0]);
    assert_eq!(
        spec.state_checkpoint().expect("checkpoint").bytes(),
        before.bytes()
    );
    assert_eq!(spec.logits().expect("logits").values(), logits_before);
}

#[test]
fn eos_stops_at_replacement_and_matched_positions_and_finishes_state() {
    let mut first = spec(vec![0, 3, 0, 0], Some(3));
    first.prefill(&[0]).expect("prefill");
    let verified = first.verify(&[Candidate::new(1)]).expect("eos replacement");
    assert!(verified.eos);
    assert_eq!(verified.ids(), &[3]);
    assert_eq!(verified.replacement, Some(3));
    assert_eq!(verified.accepted, 0);
    assert!(first.verify(&[Candidate::new(1)]).is_err());

    let mut matched = spec(vec![0, 1, 3, 0], Some(3));
    matched.prefill(&[0]).expect("prefill");
    let verified = matched
        .verify(&[Candidate::new(1), Candidate::new(3)])
        .expect("eos matched");
    assert!(verified.eos);
    assert_eq!(verified.ids(), &[1, 3]);
    assert_eq!(verified.replacement, None);
    assert_eq!(verified.accepted, 2);

    let mut after = spec(vec![0, 1, 3, 0], Some(3));
    after.prefill(&[0]).expect("prefill");
    let verified = after
        .verify(&[Candidate::new(1), Candidate::new(2)])
        .expect("eos mismatch");
    assert!(verified.eos);
    assert_eq!(verified.ids(), &[1, 3]);
    assert_eq!(verified.replacement, Some(3));
    assert_eq!(verified.accepted, 1);
}

#[test]
fn cancellation_drains_without_publishing_or_moving_state() {
    let mut spec = spec(vec![0, 1, 0, 3], Some(3));
    spec.prefill(&[0]).expect("prefill");
    let before = spec.state_checkpoint().expect("checkpoint");
    let committed_before = spec.committed().len();
    spec.cancel();
    let verified = spec.verify(&[Candidate::new(1)]).expect("cancel");
    assert!(verified.cancelled);
    assert!(verified.ids().is_empty());
    assert_eq!(spec.committed().len(), committed_before);
    assert_eq!(
        spec.state_checkpoint().expect("checkpoint").bytes(),
        before.bytes()
    );
    let next = spec.verify(&[Candidate::new(1)]).expect("resume");
    assert!(!next.cancelled);
}

#[test]
fn position_boundary_mismatch_and_chunked_prefill_align() {
    let mut targets = vec![0_u32; 18];
    targets[16] = 1;
    targets[17] = 0;
    let mut whole = spec(targets, None);
    let prompt: Vec<u32> = (0..16).map(|index| (index % 4) as u32).collect();
    whole.prefill(&prompt).expect("whole prefill");
    let mut chunked_targets = vec![0_u32; 18];
    chunked_targets[16] = 1;
    chunked_targets[17] = 0;
    let mut chunked = spec(chunked_targets, None);
    chunked.prefill(&prompt[..8]).expect("first chunk");
    chunked.prefill(&prompt[8..]).expect("second chunk");
    assert_eq!(
        whole.state_checkpoint().expect("whole").bytes(),
        chunked.state_checkpoint().expect("chunked").bytes()
    );
    assert_eq!(whole.committed(), chunked.committed());
    assert_eq!(whole.draft_cursor(), 16);

    let verified = whole
        .verify(&[Candidate::new(1), Candidate::new(1)])
        .expect("boundary mismatch");
    assert_eq!(whole.committed()[..16], prompt[..]);
    assert_eq!(verified.ids(), &[1, 0]);
    assert_eq!(verified.replayed, 0);
    assert_eq!(whole.draft_cursor(), whole.committed().len());
}

#[test]
fn mtp_depth_and_draft_weights_are_validated() {
    assert!(matches!(
        MtpConfig {
            depth: 1,
            draft_present: false,
            draft_shape_matches: true,
        }
        .validate(),
        Err(MtpError::MissingWeights)
    ));
    assert!(matches!(
        MtpConfig {
            depth: 2,
            draft_present: true,
            draft_shape_matches: false,
        }
        .validate(),
        Err(MtpError::IncompatibleWeights)
    ));
    assert!(matches!(
        MtpConfig {
            depth: 3,
            draft_present: true,
            draft_shape_matches: true,
        }
        .validate(),
        Err(MtpError::InvalidDepth)
    ));
    assert_eq!(
        MtpConfig {
            depth: 0,
            draft_present: false,
            draft_shape_matches: false,
        }
        .validate()
        .expect("disabled")
        .name(),
        "disabled"
    );
    assert_eq!(
        MtpConfig {
            depth: 1,
            draft_present: true,
            draft_shape_matches: true,
        }
        .validate()
        .expect("depth1")
        .name(),
        "depth1"
    );
    assert_eq!(
        MtpConfig {
            depth: 2,
            draft_present: true,
            draft_shape_matches: true,
        }
        .validate()
        .expect("depth2")
        .name(),
        "depth2"
    );
}

#[test]
fn failed_restore_poisons_state_and_prefill_rolls_back() {
    let model = CursorModel {
        targets: vec![0, 1, 0, 3],
        calls: 0,
        fail_on_call: Some(3),
        fail_restore: true,
        checkpoint_calls: 0,
        fail_checkpoint_on: None,
    };
    let mut spec = SpeculativeState::new(model, None).expect("state");
    spec.prefill(&[0]).expect("prefill");
    assert!(
        spec.verify(&[Candidate::new(1), Candidate::new(1)])
            .is_err()
    );
    assert!(spec.verify(&[Candidate::new(1)]).is_err());

    let model = CursorModel {
        targets: vec![0, 1, 0, 3],
        calls: 0,
        fail_on_call: Some(1),
        fail_restore: false,
        checkpoint_calls: 0,
        fail_checkpoint_on: None,
    };
    let mut spec = SpeculativeState::new(model, None).expect("state");
    let before = spec.state_checkpoint().expect("checkpoint");
    assert!(spec.prefill(&[0]).is_err());
    assert!(spec.committed().is_empty());
    assert_eq!(
        spec.state_checkpoint().expect("checkpoint").bytes(),
        before.bytes()
    );
}

#[test]
fn prefill_checkpoint_failure_rolls_back_state_and_logits() {
    let model = CursorModel {
        targets: vec![0, 1, 0, 3],
        calls: 0,
        fail_on_call: None,
        fail_restore: false,
        checkpoint_calls: 0,
        fail_checkpoint_on: Some(2),
    };
    let mut spec = SpeculativeState::new(model, None).expect("state");
    assert!(spec.prefill(&[0]).is_err());
    assert!(spec.committed().is_empty());
    assert!(spec.logits().is_none());
    let checkpoint = spec.state_checkpoint().expect("checkpoint");
    let mut cursor = [0_u8; 8];
    cursor.copy_from_slice(&checkpoint.bytes()[4..12]);
    assert_eq!(u64::from_le_bytes(cursor), 0);
}
