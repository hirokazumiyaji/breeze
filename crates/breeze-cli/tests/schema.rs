#![cfg(feature = "structured")]

use std::sync::atomic::AtomicBool;

use breeze_cli::generate::{
    FinishReason, GenerateError, generate_constrained_greedy, generate_constrained_verified,
};
use breeze_cli::grammar::{Constraint, ConstraintError, TokenTable, forced_span};
use breeze_cli::speculate::apply_verified_tokens;
use breeze_models::qwen4::mtp::{Candidate, SpeculativeState};
use breeze_models::{Checkpoint, Logits, Model, ModelError};

const SCHEMA: &str = include_str!("../../../fixtures/quality/schema.json");

fn object_schema() -> &'static str {
    r#"{"type":"object","additionalProperties":false,"required":["ok"],"properties":{"ok":{"type":"boolean"}}}"#
}

fn object_table() -> TokenTable {
    let entries = vec![
        b"{".to_vec(),
        b"\"".to_vec(),
        b"o".to_vec(),
        b"k".to_vec(),
        b":".to_vec(),
        b"true".to_vec(),
        b"false".to_vec(),
        b"}".to_vec(),
        Vec::new(),
    ];
    TokenTable::from_bytes(entries)
}

fn object_eos() -> u32 {
    8
}

fn object_targets() -> Vec<u32> {
    vec![0, 0, 1, 2, 3, 1, 4, 5, 7, 8]
}

fn object_prompt() -> Vec<u32> {
    vec![0]
}

struct JsonModel {
    targets: Vec<u32>,
    vocab: usize,
}

struct JsonState {
    cursor: usize,
}

impl Model for JsonModel {
    type State = JsonState;

    fn start(&mut self) -> Result<Self::State, ModelError> {
        Ok(JsonState { cursor: 0 })
    }

    fn advance(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<Logits, ModelError> {
        state.cursor += ids.len();
        let target = self.targets.get(state.cursor).copied().unwrap_or(0);
        let mut values = vec![0.0_f32; self.vocab];
        if let Some(slot) = values.get_mut(target as usize) {
            *slot = 10.0;
        }
        Ok(Logits::new(values))
    }

    fn checkpoint(&mut self, state: &Self::State) -> Result<Checkpoint, ModelError> {
        let mut bytes = Vec::with_capacity(12);
        bytes.extend_from_slice(b"JSG1");
        bytes.extend_from_slice(&(state.cursor as u64).to_le_bytes());
        Ok(Checkpoint::new(bytes))
    }

    fn restore(&mut self, snapshot: &Checkpoint) -> Result<Self::State, ModelError> {
        let bytes = snapshot.bytes();
        if bytes.len() != 12 || &bytes[..4] != b"JSG1" {
            return Err(ModelError::InvalidCheckpoint);
        }
        let mut cursor = [0_u8; 8];
        cursor.copy_from_slice(&bytes[4..12]);
        Ok(JsonState {
            cursor: usize::try_from(u64::from_le_bytes(cursor))
                .map_err(|_| ModelError::InvalidCheckpoint)?,
        })
    }

    fn context_limit(&self) -> usize {
        4096
    }

    fn valid_token_count(&self) -> usize {
        self.vocab
    }
}

fn json_model() -> JsonModel {
    JsonModel {
        targets: object_targets(),
        vocab: 9,
    }
}

struct Run {
    tokens: Vec<u32>,
    stop_token: Option<u32>,
    completion_tokens: usize,
    finish_reason: FinishReason,
    forced_tokens: usize,
    evaluated_tokens: usize,
}

struct Case {
    max_tokens: usize,
}

fn run(case: &Case, force_limit: usize) -> Result<Run, GenerateError> {
    let mut model = json_model();
    let mut state = model.start()?;
    let mut constraint =
        Constraint::new(object_schema(), object_table(), object_eos()).expect("constraint");
    let cancel = AtomicBool::new(false);
    let generated = generate_constrained_greedy(
        &mut model,
        &mut state,
        &object_prompt(),
        case.max_tokens,
        &[object_eos()],
        &mut constraint,
        force_limit,
        &cancel,
    )?;
    Ok(Run {
        tokens: generated.generated.tokens,
        stop_token: generated.generated.stop_token,
        completion_tokens: generated.generated.completion_tokens,
        finish_reason: generated.generated.finish_reason,
        forced_tokens: generated.forced_tokens,
        evaluated_tokens: generated.evaluated_tokens,
    })
}

fn fast_forward(case: &Case) -> Result<Run, GenerateError> {
    run(case, 32)
}

fn serial_masked(case: &Case) -> Result<Run, GenerateError> {
    run(case, 0)
}

fn verified(force_limit: usize) -> Result<Run, GenerateError> {
    let mut spec = {
        let model = json_model();
        let mut spec = SpeculativeState::new(model, Some(object_eos())).expect("spec");
        spec.prefill(&object_prompt()).expect("prefill");
        spec
    };
    let mut constraint =
        Constraint::new(object_schema(), object_table(), object_eos()).expect("constraint");
    let cancel = AtomicBool::new(false);
    let generated = generate_constrained_verified(
        &mut spec,
        &mut constraint,
        64,
        &[object_eos()],
        &[99],
        force_limit,
        &cancel,
    )?;
    Ok(Run {
        tokens: generated.generated.tokens,
        stop_token: generated.generated.stop_token,
        completion_tokens: generated.generated.completion_tokens,
        finish_reason: generated.generated.finish_reason,
        forced_tokens: generated.forced_tokens,
        evaluated_tokens: generated.evaluated_tokens,
    })
}

#[test]
fn constrained_serial_and_verified_match_all_toggles() -> Result<(), GenerateError> {
    for force_limit in [0_usize, 32] {
        let serial = run(&Case { max_tokens: 64 }, force_limit)?;
        let verified_run = verified(force_limit)?;
        assert_eq!(serial.tokens, verified_run.tokens);
        assert_eq!(serial.stop_token, verified_run.stop_token);
        assert_eq!(serial.finish_reason, verified_run.finish_reason);
        assert_eq!(serial.completion_tokens, verified_run.completion_tokens);
        assert_eq!(serial.forced_tokens, verified_run.forced_tokens);
        assert_eq!(serial.evaluated_tokens, verified_run.evaluated_tokens);
        let serial_no_force = run(&Case { max_tokens: 64 }, 0)?;
        let verified_no_force = verified(0)?;
        assert_eq!(serial_no_force.tokens, verified_no_force.tokens);
        assert_eq!(serial.tokens, serial_no_force.tokens);
        assert_eq!(verified_run.tokens, verified_no_force.tokens);
    }
    Ok(())
}

#[test]
fn acceptance_fast_forward_matches_serial_masked() -> Result<(), GenerateError> {
    let case = Case { max_tokens: 64 };
    assert_eq!(fast_forward(&case)?.tokens, serial_masked(&case)?.tokens);
    let fast = fast_forward(&case)?;
    let serial = serial_masked(&case)?;
    assert_eq!(fast.tokens, [0, 1, 2, 3, 1, 4, 5, 7]);
    assert_eq!(fast.stop_token, Some(8));
    assert_eq!(fast.finish_reason, FinishReason::Stop);
    assert_eq!(fast.completion_tokens, 9);
    assert_eq!(fast.forced_tokens, 7);
    assert_eq!(fast.evaluated_tokens, 2);
    assert_eq!(serial.forced_tokens, 0);
    assert_eq!(serial.evaluated_tokens, 9);
    assert_eq!(fast.completion_tokens, serial.completion_tokens);
    assert_eq!(fast.finish_reason, serial.finish_reason);

    let short = Case { max_tokens: 3 };
    let fast_short = fast_forward(&short)?;
    let serial_short = serial_masked(&short)?;
    assert_eq!(fast_short.tokens, serial_short.tokens);
    assert_eq!(fast_short.tokens.len(), 3);
    assert_eq!(fast_short.finish_reason, FinishReason::Length);
    assert_eq!(fast_short.stop_token, None);
    assert_eq!(fast_short.completion_tokens, 3);
    Ok(())
}

fn byte_table_with_eos() -> TokenTable {
    let mut entries = Vec::new();
    for byte in 0..128_u8 {
        entries.push(vec![byte]);
    }
    entries.push(Vec::new());
    TokenTable::from_bytes(entries)
}

const BYTE_EOS: u32 = 128;

fn commit_bytes(constraint: &mut Constraint, value: &[u8]) -> Result<(), ConstraintError> {
    for byte in value {
        constraint.commit(u32::from(*byte))?;
    }
    Ok(())
}

#[test]
fn nested_schema_escaped_delimiters_and_validation() {
    let mut constraint = Constraint::new(SCHEMA, byte_table_with_eos(), BYTE_EOS).expect("schema");
    let value = b"{\"name\":\"a\\\"b\",\"mode\":\"fast\",\"count\":7,\"items\":[{\"ok\":true,\"value\":1.5,\"label\":\"x\"},{\"ok\":false}]}";
    let mut mask = constraint.allowed();
    assert!(!mask.allows(BYTE_EOS));
    commit_bytes(&mut constraint, b"{\"name\":").expect("partial");
    assert!(!constraint.allowed().allows(BYTE_EOS));
    commit_bytes(&mut constraint, &value[8..]).expect("rest");
    assert!(constraint.allowed().allows(BYTE_EOS));
    constraint
        .validate_value(value)
        .expect("independent validation");
    constraint.commit(BYTE_EOS).expect("eos");
    assert!(constraint.is_finished());
    assert!(constraint.allowed().is_empty());
    assert_eq!(constraint.commit(0), Err(ConstraintError::Finished));
    mask = constraint.allowed();
    assert!(mask.is_empty());

    let mut wrong = Constraint::new(SCHEMA, byte_table_with_eos(), BYTE_EOS).expect("schema");
    commit_bytes(&mut wrong, b"{\"name\":\"alpha\",\"mode\":\"fast\"").expect("prefix valid");
    assert_eq!(
        wrong.commit(b'}'.into()),
        Err(ConstraintError::TokenNotAllowed)
    );
    wrong
        .validate_value(b"{\"name\":\"alpha\",\"mode\":\"fast\",\"items\":[]}")
        .expect("valid");
    assert!(
        wrong
            .validate_value(b"{\"name\":\"alpha\",\"mode\":\"slow\",\"items\":[]}")
            .is_err()
    );
    assert!(
        wrong
            .validate_value(b"{\"name\":\"alpha\",\"mode\":\"fast\"}")
            .is_err()
    );
}

#[test]
fn duplicate_encodings_empty_mask_and_illegal_eos() {
    let table = TokenTable::from_bytes(vec![b"true".to_vec(), b"true".to_vec(), Vec::new()]);
    let mut constraint =
        Constraint::new(r#"{"type":"boolean","enum":[true]}"#, table, 2).expect("schema");
    let mask = constraint.allowed();
    assert!(mask.allows(0));
    assert!(mask.allows(1));
    assert!(!mask.allows(2));
    assert_eq!(mask.count(), 2);
    assert!(forced_span(&constraint, 32).expect("span").is_empty());
    constraint.commit(0).expect("commit true");
    assert!(constraint.allowed().allows(2));
    assert!(!mask.allows(2));

    let empty_table = TokenTable::from_bytes(vec![b"false".to_vec(), Vec::new()]);
    let empty =
        Constraint::new(r#"{"type":"boolean","enum":[true]}"#, empty_table, 1).expect("schema");
    assert!(empty.allowed().is_empty());
    assert_eq!(empty.allowed().singleton(), Err(ConstraintError::EmptyMask));
    let cancel = AtomicBool::new(false);
    let mut model = json_model();
    let mut state = model.start().expect("start");
    let mut empty_constraint = Constraint::new(
        r#"{"type":"boolean","enum":[true]}"#,
        TokenTable::from_bytes(vec![b"false".to_vec(), Vec::new()]),
        1,
    )
    .expect("schema");
    assert_eq!(
        generate_constrained_greedy(
            &mut model,
            &mut state,
            &[0],
            4,
            &[1],
            &mut empty_constraint,
            0,
            &cancel,
        )
        .err(),
        Some(GenerateError::EmptyMask)
    );
}

#[test]
fn forced_spans_are_partial_and_bounded_to_32() {
    let constraint =
        Constraint::new(object_schema(), object_table(), object_eos()).expect("schema");
    let partial = forced_span(&constraint, 3).expect("partial");
    assert_eq!(partial, [0, 1, 2]);
    let full = forced_span(&constraint, 32).expect("full");
    assert_eq!(full, [0, 1, 2, 3, 1, 4]);
    assert_eq!(
        forced_span(&constraint, 33),
        Err(ConstraintError::LimitTooLarge)
    );
    let mut constraint =
        Constraint::new(object_schema(), object_table(), object_eos()).expect("schema");
    for token in &full {
        constraint.commit(*token).expect("commit forced");
    }
    let mut tail = forced_span(&constraint, 32).expect("after colon");
    assert!(tail.is_empty());
    constraint.commit(5).expect("true");
    tail = forced_span(&constraint, 32).expect("close forced");
    assert_eq!(tail, [7]);
    constraint.commit(7).expect("close");
    assert!(forced_span(&constraint, 32).expect("eos only").is_empty());
}

#[test]
fn schema_rejects_unknown_unbounded_deep_and_oversized() {
    let table = || TokenTable::from_bytes(vec![Vec::new()]);
    assert_eq!(
        Constraint::new(r##"{"$ref":"#/x"}"##, table(), 0).err(),
        Some(ConstraintError::UnsupportedKeyword)
    );
    assert_eq!(
        Constraint::new(r#"{"type":"array","items":{"type":"string"}}"#, table(), 0).err(),
        Some(ConstraintError::UnboundedArray)
    );
    let mut deep = String::from(r#"{"type":"array","maxItems":1,"items":"#);
    for _ in 0..17 {
        deep.push_str(r#"{"type":"array","maxItems":1,"items":"#);
    }
    deep.push_str(r#"{"type":"string"}"#);
    for _ in 0..17 {
        deep.push('}');
    }
    deep.push('}');
    assert_eq!(
        Constraint::new(&deep, table(), 0).err(),
        Some(ConstraintError::SchemaTooDeep)
    );
    let huge = format!("{}{}", " ".repeat(64 * 1024 + 1), r#"{"type":"string"}"#);
    assert_eq!(
        Constraint::new(&huge, table(), 0).err(),
        Some(ConstraintError::SchemaTooLarge)
    );
}

#[test]
fn draft_rejected_mid_object_never_commits_grammar() {
    let mut model = json_model();
    model.targets = object_targets();
    let mut spec = SpeculativeState::new(model, Some(object_eos())).expect("spec");
    spec.prefill(&object_prompt()).expect("prefill");
    let mut constraint =
        Constraint::new(object_schema(), object_table(), object_eos()).expect("constraint");
    let checkpoint = constraint.checkpoint();

    let first = spec.verify(&[Candidate::new(0)]).expect("first token");
    apply_verified_tokens(&mut constraint, first.ids()).expect("commit first");
    assert_eq!(constraint.committed(), b"{");
    let second = spec.verify(&[Candidate::new(1)]).expect("second token");
    apply_verified_tokens(&mut constraint, second.ids()).expect("commit second");
    assert_eq!(constraint.committed(), b"{\"");

    let before_mismatch = constraint.checkpoint();
    let mismatch = spec
        .verify(&[Candidate::new(2), Candidate::new(99)])
        .expect("mismatch mid object");
    assert_eq!(mismatch.ids(), &[2, 3]);
    assert_eq!(mismatch.replacement, Some(3));
    assert!(constraint.commit(99).is_err());
    constraint
        .restore(&before_mismatch)
        .expect("restore grammar");
    apply_verified_tokens(&mut constraint, mismatch.ids()).expect("commit accepted");
    assert_eq!(constraint.committed(), b"{\"ok");
    assert_ne!(checkpoint, constraint.checkpoint());
}

#[test]
fn masks_reject_array_and_object_dead_end_tokens() {
    let entries = vec![
        b"[".to_vec(),
        b"1".to_vec(),
        b",".to_vec(),
        b"]".to_vec(),
        Vec::new(),
    ];
    let mut array = Constraint::new(
        r#"{"type":"array","minItems":0,"maxItems":1,"items":{"type":"integer"}}"#,
        TokenTable::from_bytes(entries),
        4,
    )
    .expect("array schema");
    array.commit(0).expect("open");
    array.commit(1).expect("item");
    let mask = array.allowed();
    assert!(!mask.allows(2), "comma must be rejected at maxItems");
    assert!(mask.allows(3), "closing bracket stays legal");

    let object_entries = vec![
        b"{".to_vec(),
        b"\"".to_vec(),
        b"o".to_vec(),
        b"k".to_vec(),
        b":".to_vec(),
        b"true".to_vec(),
        b",".to_vec(),
        b"}".to_vec(),
        Vec::new(),
    ];
    let mut object = Constraint::new(object_schema(), TokenTable::from_bytes(object_entries), 8)
        .expect("object schema");
    for token in [0_u32, 1, 2, 3, 1, 4, 5] {
        object.commit(token).expect("prefix");
    }
    let mask = object.allowed();
    assert!(
        !mask.allows(6),
        "comma must be rejected after all properties"
    );
    assert!(mask.allows(7), "closing brace stays legal");
    assert!(!mask.allows(8));
}

#[test]
fn utf8_and_unicode_escape_dead_ends_are_rejected() {
    let entries = vec![
        b"\"".to_vec(),
        vec![0xC3],
        vec![0xA9],
        vec![0xFF],
        Vec::new(),
    ];
    let mut string = Constraint::new(r#"{"type":"string"}"#, TokenTable::from_bytes(entries), 4)
        .expect("string schema");
    string.commit(0).expect("open");
    let mask = string.allowed();
    assert!(mask.allows(1));
    assert!(!mask.allows(3));
    string.commit(1).expect("lead");
    let mask = string.allowed();
    assert!(mask.allows(2));
    assert!(!mask.allows(1));
    string.commit(2).expect("continuation");
    string.commit(0).expect("close");
    let mask = string.allowed();
    assert!(mask.allows(4));

    let mut escape = Constraint::new(r#"{"type":"string"}"#, byte_table_with_eos(), BYTE_EOS)
        .expect("string schema");
    commit_bytes(&mut escape, b"\"\\u").expect("escape start");
    assert_eq!(
        escape.commit(u32::from(b'Z')),
        Err(ConstraintError::TokenNotAllowed)
    );
    let mut surrogate = Constraint::new(r#"{"type":"string"}"#, byte_table_with_eos(), BYTE_EOS)
        .expect("string schema");
    commit_bytes(&mut surrogate, b"\"\\uD800\\u").expect("high surrogate");
    assert_eq!(
        surrogate.commit(u32::from(b'0')),
        Err(ConstraintError::TokenNotAllowed)
    );
}

#[test]
fn integer_enum_prefixes_and_large_integer_validation() {
    let entries = vec![b"1".to_vec(), b"2".to_vec(), Vec::new()];
    let mut enum_constraint = Constraint::new(
        r#"{"type":"integer","enum":[12]}"#,
        TokenTable::from_bytes(entries),
        2,
    )
    .expect("enum schema");
    let mask = enum_constraint.allowed();
    assert!(mask.allows(0));
    assert!(!mask.allows(1));
    assert!(!mask.allows(2));
    enum_constraint.commit(0).expect("first digit");
    let mask = enum_constraint.allowed();
    assert!(mask.allows(1));
    assert!(!mask.allows(2));
    enum_constraint.commit(1).expect("second digit");
    assert!(enum_constraint.allowed().allows(2));

    let mut huge = Constraint::new(r#"{"type":"integer"}"#, byte_table_with_eos(), BYTE_EOS)
        .expect("integer schema");
    let value = b"999999999999999999999999";
    commit_bytes(&mut huge, value).expect("huge integer prefix");
    assert!(huge.allowed().allows(BYTE_EOS));
    huge.validate_value(value)
        .expect("integer syntax validation");
}

#[test]
fn negative_sign_is_rejected_for_positive_only_integer_enum() {
    let entries = vec![b"-".to_vec(), b"1".to_vec(), b"2".to_vec(), Vec::new()];
    let constraint = Constraint::new(
        r#"{"type":"integer","enum":[1,2]}"#,
        TokenTable::from_bytes(entries),
        3,
    )
    .expect("enum schema");
    let mask = constraint.allowed();
    assert!(!mask.allows(0));
    assert!(mask.allows(1));
    assert!(mask.allows(2));
    let entries = vec![b"-".to_vec(), b"1".to_vec(), b"2".to_vec(), Vec::new()];
    let mut negative = Constraint::new(
        r#"{"type":"integer","enum":[-1,2]}"#,
        TokenTable::from_bytes(entries),
        3,
    )
    .expect("negative enum schema");
    assert!(negative.allowed().allows(0));
    negative.commit(0).expect("minus prefix");
    let mask = negative.allowed();
    assert!(mask.allows(1));
    assert!(!mask.allows(2));
}
