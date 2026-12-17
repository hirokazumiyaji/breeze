use breeze_core::session::{
    Command, DomainError, Effect, Effects, LastAction, MAX_EFFECTS, Phase, Position, REFERENCE,
    REFERENCE_LEN, RequestGeneration, Session, SubmissionId, TokenId, Transition, decide,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const TRACE_ENV: &str = "BREEZE_SESSION_TRACES";
const REQUIRE_ENV: &str = "BREEZE_REQUIRE_SESSION_TRACES";

// ---------------------------------------------------------------------------
// Minimal JSON parser for the ITF trace format
// ---------------------------------------------------------------------------

enum Json {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

struct Parser<'a> {
    bytes: &'a [u8],
    index: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            index: 0,
        }
    }

    fn parse(mut self) -> Result<Json, String> {
        self.skip_whitespace();
        let value = self.parse_value()?;
        self.skip_whitespace();
        if self.index != self.bytes.len() {
            return Err(format!("trailing JSON at byte {}", self.index));
        }
        Ok(value)
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_whitespace();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(Json::String),
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(Json::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(format!("unexpected byte {other} at {}", self.index)),
            None => Err(String::from("unexpected end of JSON")),
        }
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.index += 1;
            return Ok(Json::Object(map));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect(b':')?;
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_whitespace();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => return Ok(Json::Object(map)),
                _ => return Err(String::from("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.index += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_whitespace();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(Json::Array(items)),
                _ => return Err(String::from("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut bytes = Vec::new();
        loop {
            let Some(byte) = self.next() else {
                return Err(String::from("unterminated string"));
            };
            match byte {
                b'"' => {
                    return String::from_utf8(bytes)
                        .map_err(|_| String::from("string is not valid UTF-8"));
                }
                b'\\' => {
                    let Some(escaped) = self.next() else {
                        return Err(String::from("unterminated escape"));
                    };
                    match escaped {
                        b'"' => bytes.push(b'"'),
                        b'\\' => bytes.push(b'\\'),
                        b'/' => bytes.push(b'/'),
                        b'b' => bytes.push(0x08),
                        b'f' => bytes.push(0x0c),
                        b'n' => bytes.push(b'\n'),
                        b'r' => bytes.push(b'\r'),
                        b't' => bytes.push(b'\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let Some(character) = char::from_u32(code) else {
                                return Err(String::from("invalid unicode escape"));
                            };
                            let mut encoded = [0_u8; 4];
                            bytes.extend_from_slice(character.encode_utf8(&mut encoded).as_bytes());
                        }
                        other => return Err(format!("invalid escape \\{}", other as char)),
                    }
                }
                other if other < 0x20 => {
                    return Err(String::from("control character in string"));
                }
                other => bytes.push(other),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut value = 0_u32;
        for _ in 0..4 {
            let Some(byte) = self.next() else {
                return Err(String::from("truncated unicode escape"));
            };
            let digit = match byte {
                b'0'..=b'9' => u32::from(byte - b'0'),
                b'a'..=b'f' => u32::from(byte - b'a') + 10,
                b'A'..=b'F' => u32::from(byte - b'A') + 10,
                _ => return Err(String::from("invalid hex digit")),
            };
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.index;
        while let Some(byte) = self.peek() {
            if byte.is_ascii_digit() || matches!(byte, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.index += 1;
            } else {
                break;
            }
        }
        let text = core::str::from_utf8(&self.bytes[start..self.index])
            .map_err(|_| String::from("number is not UTF-8"))?;
        Ok(Json::Number(String::from(text)))
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.index += 1;
        }
    }

    fn expect_literal(&mut self, literal: &[u8]) -> Result<(), String> {
        let end = self.index + literal.len();
        if self.bytes.get(self.index..end) == Some(literal) {
            self.index = end;
            Ok(())
        } else {
            Err(format!("expected literal at byte {}", self.index))
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), String> {
        match self.next() {
            Some(byte) if byte == expected => Ok(()),
            _ => Err(format!(
                "expected '{}' at byte {}",
                expected as char, self.index
            )),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.index).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.index += 1;
        Some(byte)
    }
}

struct ItfState {
    phase: Phase,
    cached: bool,
    borrowed: bool,
    owned: u8,
    in_flight: bool,
    output: Vec<u8>,
    cursor: u8,
    grammar: u8,
    draft: Option<u8>,
    last: LastAction,
    pending: bool,
}

fn take_object(fields: &mut BTreeMap<String, Json>, key: &str) -> BTreeMap<String, Json> {
    match fields.remove(key) {
        Some(Json::Object(object)) => object,
        _ => panic!("{key} is not an object"),
    }
}

fn take_string(fields: &mut BTreeMap<String, Json>, key: &str) -> String {
    match fields.remove(key) {
        Some(Json::String(value)) => value,
        _ => panic!("{key} is not a string"),
    }
}

fn take_bool(fields: &mut BTreeMap<String, Json>, key: &str) -> bool {
    match fields.remove(key) {
        Some(Json::Bool(value)) => value,
        _ => panic!("{key} is not a boolean"),
    }
}

fn json_integer(value: Json) -> i64 {
    match value {
        Json::Object(mut wrapped) => match wrapped.remove("#bigint") {
            Some(Json::String(text)) => text.parse().expect("bigint is an integer"),
            _ => panic!("integer wrapper has no #bigint"),
        },
        Json::Number(text) => text.parse().expect("number is an integer"),
        _ => panic!("value is not an integer"),
    }
}

fn take_int(fields: &mut BTreeMap<String, Json>, key: &str) -> i64 {
    match fields.remove(key) {
        Some(value) => json_integer(value),
        None => panic!("{key} is missing"),
    }
}

fn take_output(fields: &mut BTreeMap<String, Json>, key: &str) -> Vec<u8> {
    match fields.remove(key) {
        Some(Json::Array(values)) => values
            .into_iter()
            .map(|value| u8::try_from(json_integer(value)).expect("output token fits u8"))
            .collect(),
        _ => panic!("{key} is not an array"),
    }
}

fn parse_phase(text: String) -> Phase {
    match text.as_str() {
        "idle" => Phase::Idle,
        "ready" => Phase::Ready,
        "checking" => Phase::Checking,
        "draining" => Phase::Draining,
        other => panic!("unknown phase {other}"),
    }
}

fn parse_last(text: String) -> LastAction {
    match text.as_str() {
        "init" => LastAction::Init,
        "cold" => LastAction::Cold,
        "hit" => LastAction::Hit,
        "submit" => LastAction::Submit,
        "accept" => LastAction::Accept,
        "replace" => LastAction::Replace,
        "cancel" => LastAction::Cancel,
        "fence" => LastAction::Fence,
        "release" => LastAction::Release,
        "finish" => LastAction::Finish,
        "evict" => LastAction::Evict,
        other => panic!("unknown last action {other}"),
    }
}

fn parse_itf_state(value: Json) -> ItfState {
    let Json::Object(mut root) = value else {
        panic!("ITF state is not an object");
    };
    let pending = take_bool(&mut root, "pending");
    let mut state = take_object(&mut root, "s");
    let phase = parse_phase(take_string(&mut state, "phase"));
    let cached = take_bool(&mut state, "cached");
    let borrowed = take_bool(&mut state, "borrowed");
    let owned = u8::try_from(take_int(&mut state, "owned")).expect("owned fits u8");
    let in_flight = take_bool(&mut state, "inFlight");
    let output = take_output(&mut state, "output");
    let cursor = u8::try_from(take_int(&mut state, "cursor")).expect("cursor fits u8");
    let grammar = u8::try_from(take_int(&mut state, "grammar")).expect("grammar fits u8");
    let draft_value = take_int(&mut state, "draft");
    let draft = if draft_value < 0 {
        None
    } else {
        Some(u8::try_from(draft_value).expect("draft fits u8"))
    };
    let last = parse_last(take_string(&mut state, "last"));
    ItfState {
        phase,
        cached,
        borrowed,
        owned,
        in_flight,
        output,
        cursor,
        grammar,
        draft,
        last,
        pending,
    }
}

fn load_trace(path: &Path) -> Vec<ItfState> {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let json = Parser::new(&text)
        .parse()
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));
    let Json::Object(mut root) = json else {
        panic!("trace {} is not an object", path.display());
    };
    match root.remove("states") {
        Some(Json::Array(states)) => states.into_iter().map(parse_itf_state).collect(),
        _ => panic!("trace {} has no states", path.display()),
    }
}

fn trace_directory() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(TRACE_ENV) {
        let directory = PathBuf::from(path);
        assert!(
            directory.is_dir(),
            "BREEZE_SESSION_TRACES does not name a directory"
        );
        return Some(directory);
    }
    let default = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("target")
        .join("session-traces");
    if default.is_dir() {
        return Some(default);
    }
    let required = std::env::var_os(REQUIRE_ENV).is_some() || std::env::var_os("CI").is_some();
    assert!(
        !required,
        "session traces are missing; run tools/check-spec.sh"
    );
    None
}

fn trace_paths(directory: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(directory).expect("read trace directory") {
        let path = entry.expect("read trace entry").path();
        let matches = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("session_") && name.ends_with(".itf.json"));
        if matches {
            paths.push(path);
        }
    }
    paths.sort();
    paths
}

// ---------------------------------------------------------------------------
// Fake device and replay helpers
// ---------------------------------------------------------------------------

struct FakeDevice {
    pending: bool,
    dispatches: usize,
    completions: usize,
}

impl FakeDevice {
    fn new() -> Self {
        Self {
            pending: false,
            dispatches: 0,
            completions: 0,
        }
    }

    fn pending(&self) -> bool {
        self.pending
    }

    fn check(&self) -> Result<(), &'static str> {
        if self.dispatches != self.completions + usize::from(self.pending) {
            return Err("device dispatch and completion counters diverged");
        }
        Ok(())
    }

    fn complete(&mut self) -> Result<(), &'static str> {
        if !self.pending {
            return Err("completion requires outstanding device work");
        }
        self.pending = false;
        self.completions = self
            .completions
            .checked_add(1)
            .ok_or("completion counter overflow")?;
        self.check()
    }

    fn execute(&mut self, effects: &Effects) -> Result<(), &'static str> {
        if effects.len() > MAX_EFFECTS {
            return Err("a decision may emit at most four effects");
        }
        for effect in effects.iter() {
            match effect {
                Effect::DispatchVerification { .. } => {
                    if self.pending {
                        return Err("only one verification batch may be outstanding");
                    }
                    self.pending = true;
                    self.dispatches = self
                        .dispatches
                        .checked_add(1)
                        .ok_or("dispatch counter overflow")?;
                }
                Effect::AcknowledgeDeviceCompletion => {
                    if !self.pending {
                        return Err("fence requires pending device work");
                    }
                    self.pending = false;
                    self.completions = self
                        .completions
                        .checked_add(1)
                        .ok_or("completion counter overflow")?;
                }
                Effect::ReleaseLease => {
                    if self.pending {
                        return Err("release requires pending work to drain");
                    }
                }
                Effect::PublishCommitted { .. } if self.pending => {
                    return Err("commit cannot publish while work is pending");
                }
                _ => {}
            }
        }
        self.check()
    }
}

enum Step {
    Cold,
    Hit,
    Submit(TokenId),
    Complete,
    Cancel,
    Fence,
    Release,
    Finish,
    Evict,
}

fn submit(value: u8) -> Step {
    Step::Submit(TokenId::new(value).expect("binary token"))
}

fn command_for_step(step: Step, session: &Session) -> Command {
    match step {
        Step::Cold => Command::Cold,
        Step::Hit => Command::Hit,
        Step::Submit(token) => Command::Submit(token),
        Step::Complete => complete_command(session),
        Step::Cancel => Command::Cancel,
        Step::Fence => fence_command(session),
        Step::Release => Command::Release,
        Step::Finish => Command::Finish,
        Step::Evict => Command::Evict,
    }
}

fn complete_command(session: &Session) -> Command {
    Command::Complete {
        generation: session.generation(),
        submission: session.submission(),
    }
}

fn fence_command(session: &Session) -> Command {
    Command::Fence {
        generation: session.generation(),
        submission: session.submission(),
    }
}

fn apply_command(
    session: &mut Session,
    device: &mut FakeDevice,
    command: Command,
) -> Result<(), DomainError> {
    let completes = matches!(&command, Command::Complete { .. });
    let transition = decide(session, command)?;
    if completes {
        device.complete().expect("fake device completion");
    }
    device
        .execute(transition.effects())
        .expect("fake device effects");
    *session = transition.into_next();
    Ok(())
}

fn replay<I>(steps: I) -> Result<Session, DomainError>
where
    I: IntoIterator<Item = Step>,
{
    let mut session = Session::new();
    let mut device = FakeDevice::new();
    assert!(session.is_safe(device.pending()));
    for step in steps {
        let command = command_for_step(step, &session);
        apply_command(&mut session, &mut device, command)?;
        assert!(
            session.is_safe(device.pending()),
            "replay produced an unsafe state"
        );
    }
    Ok(session)
}

fn expect_error(session: &Session, command: Command, expected: DomainError) {
    match decide(session, command) {
        Err(error) => assert_eq!(error, expected),
        Ok(_) => panic!("expected {expected:?}"),
    }
}

fn full_finished_session() -> Session {
    replay([
        Step::Cold,
        submit(1),
        Step::Complete,
        submit(0),
        Step::Complete,
        submit(1),
        Step::Complete,
        Step::Finish,
    ])
    .expect("complete and finish the reference sequence")
}

fn command_for(state: &ItfState, session: &Session) -> Option<Command> {
    match &state.last {
        LastAction::Init => None,
        LastAction::Cold => Some(Command::Cold),
        LastAction::Hit => Some(Command::Hit),
        LastAction::Submit => {
            let draft = state.draft.expect("submit records its draft");
            Some(Command::Submit(TokenId::new(draft).expect("binary token")))
        }
        LastAction::Accept | LastAction::Replace => Some(complete_command(session)),
        LastAction::Cancel => Some(Command::Cancel),
        LastAction::Fence => Some(fence_command(session)),
        LastAction::Release => Some(Command::Release),
        LastAction::Finish => Some(Command::Finish),
        LastAction::Evict => Some(Command::Evict),
    }
}

fn assert_matches(session: &Session, state: &ItfState, pending: bool) {
    assert_eq!(session.phase(), &state.phase);
    assert_eq!(session.cached(), state.cached);
    assert_eq!(session.borrowed(), state.borrowed);
    assert_eq!(session.owned(), state.owned);
    assert_eq!(session.in_flight(), state.in_flight);
    let output: Vec<u8> = session.committed().map(|token| token.value()).collect();
    assert_eq!(output, state.output);
    assert_eq!(session.cursor(), state.cursor);
    assert_eq!(session.grammar(), state.grammar);
    assert_eq!(session.draft().map(|token| token.value()), state.draft);
    assert_eq!(session.last(), &state.last);
    assert_eq!(pending, state.pending);
}

fn action_bit(action: &LastAction) -> u32 {
    match action {
        LastAction::Init => 1 << 0,
        LastAction::Cold => 1 << 1,
        LastAction::Hit => 1 << 2,
        LastAction::Submit => 1 << 3,
        LastAction::Accept => 1 << 4,
        LastAction::Replace => 1 << 5,
        LastAction::Cancel => 1 << 6,
        LastAction::Fence => 1 << 7,
        LastAction::Release => 1 << 8,
        LastAction::Finish => 1 << 9,
        LastAction::Evict => 1 << 10,
    }
}

fn required_action_bits() -> u32 {
    (1 << 1)
        | (1 << 2)
        | (1 << 3)
        | (1 << 4)
        | (1 << 5)
        | (1 << 6)
        | (1 << 7)
        | (1 << 8)
        | (1 << 9)
        | (1 << 10)
}

// ---------------------------------------------------------------------------
// Acceptance and trace replay
// ---------------------------------------------------------------------------

#[test]
fn acceptance_example_replaces_a_rejected_candidate() {
    let session = replay([Step::Cold, submit(0), Step::Complete]).expect("replay the example");
    let output: Vec<u8> = session.committed().map(|token| token.value()).collect();
    assert_eq!(output, [1]);
    assert_eq!(session.last(), &LastAction::Replace);
}

#[test]
fn replays_all_exported_quint_traces() {
    let Some(directory) = trace_directory() else {
        println!("session trace replay skipped: run tools/check-spec.sh to export traces");
        return;
    };
    let paths = trace_paths(&directory);
    assert_eq!(
        paths.len(),
        64,
        "expected 64 exported ITF traces in {}",
        directory.display()
    );
    let mut seen = 0_u32;
    let mut total_steps = 0_usize;
    for path in &paths {
        let states = load_trace(path);
        assert!(
            states.len() >= 2,
            "trace {} has transitions",
            path.display()
        );
        let mut session = Session::new();
        let mut device = FakeDevice::new();
        assert_matches(&session, &states[0], device.pending());
        assert!(session.is_safe(device.pending()));
        for pair in states.windows(2) {
            let next_state = &pair[1];
            let command = command_for(next_state, &session)
                .unwrap_or_else(|| panic!("{} has a command for every state", path.display()));
            let completes = matches!(&command, Command::Complete { .. });
            let transition = decide(&session, command)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            if completes {
                device.complete().expect("trace completion is valid");
            }
            device
                .execute(transition.effects())
                .expect("trace effects are valid");
            session = transition.into_next();
            assert!(session.is_safe(device.pending()));
            assert_matches(&session, next_state, device.pending());
            seen |= action_bit(session.last());
            total_steps += 1;
        }
    }
    assert_eq!(
        seen & required_action_bits(),
        required_action_bits(),
        "every transition label must appear in the exported traces"
    );
    println!("replayed 64 Quint traces ({total_steps} steps)");
}

// ---------------------------------------------------------------------------
// Invalid transitions
// ---------------------------------------------------------------------------

#[test]
fn rejects_stale_completion() {
    let ready = replay([Step::Cold]).expect("cold admission");
    expect_error(
        &ready,
        complete_command(&ready),
        DomainError::StaleCompletion,
    );
    expect_error(
        &Session::new(),
        complete_command(&Session::new()),
        DomainError::StaleCompletion,
    );

    let complete = replay([
        Step::Cold,
        submit(1),
        Step::Complete,
        submit(0),
        Step::Complete,
        submit(1),
        Step::Complete,
    ])
    .expect("complete reference sequence");
    expect_error(
        &complete,
        complete_command(&complete),
        DomainError::StaleCompletion,
    );
}

#[test]
fn rejects_stale_generation_and_submission_events() {
    let checking = replay([Step::Cold, submit(1)]).expect("checking request");
    let active_generation = checking.generation().value();
    let active_submission = checking.submission().value();
    let stale_generation = RequestGeneration::new(
        active_generation
            .checked_sub(1)
            .expect("cold request has a prior generation"),
    );
    expect_error(
        &checking,
        Command::Complete {
            generation: stale_generation,
            submission: SubmissionId::new(active_submission),
        },
        DomainError::StaleCompletion,
    );
    expect_error(
        &checking,
        Command::Complete {
            generation: RequestGeneration::new(active_generation),
            submission: SubmissionId::new(active_submission + 1),
        },
        DomainError::StaleCompletion,
    );

    let draining = replay([Step::Cold, submit(1), Step::Cancel]).expect("draining request");
    assert!(draining.in_flight());
    expect_error(
        &draining,
        Command::Fence {
            generation: RequestGeneration::new(draining.generation().value()),
            submission: SubmissionId::new(draining.submission().value() + 1),
        },
        DomainError::StaleCompletion,
    );

    let mut session = Session::new();
    let mut device = FakeDevice::new();
    for step in [Step::Cold, submit(1)] {
        let command = command_for_step(step, &session);
        apply_command(&mut session, &mut device, command).expect("start old request");
    }
    let old_generation = session.generation().value();
    let old_submission = session.submission().value();
    apply_command(&mut session, &mut device, Command::Cancel).expect("cancel old request");
    let fence = fence_command(&session);
    apply_command(&mut session, &mut device, fence).expect("fence old request");
    apply_command(&mut session, &mut device, Command::Release).expect("release old request");
    for step in [Step::Cold, submit(1)] {
        let command = command_for_step(step, &session);
        apply_command(&mut session, &mut device, command).expect("start new request");
    }
    let new_checking = session;
    assert!(
        new_checking.generation().value() > old_generation,
        "a new request receives a fresh generation"
    );
    expect_error(
        &new_checking,
        Command::Complete {
            generation: RequestGeneration::new(old_generation),
            submission: SubmissionId::new(old_submission),
        },
        DomainError::StaleCompletion,
    );
    expect_error(
        &new_checking,
        Command::Fence {
            generation: RequestGeneration::new(old_generation),
            submission: SubmissionId::new(old_submission),
        },
        DomainError::StaleCompletion,
    );
    let accepted = decide(&new_checking, complete_command(&new_checking))
        .expect("current completion is accepted");
    assert!(!accepted.next().in_flight());
}

#[test]
fn rejects_premature_release() {
    let draining = replay([Step::Cold, submit(0), Step::Cancel]).expect("cancel while checking");
    assert_eq!(draining.phase(), &Phase::Draining);
    assert!(draining.in_flight());
    expect_error(&draining, Command::Release, DomainError::PrematureRelease);

    let drained = replay([
        Step::Cold,
        submit(0),
        Step::Cancel,
        Step::Fence,
        Step::Release,
    ])
    .expect("fence and release");
    assert_eq!(drained.phase(), &Phase::Idle);
}

#[test]
fn rejects_double_cancellation() {
    let draining = replay([Step::Cold, Step::Cancel]).expect("ready cancellation");
    expect_error(&draining, Command::Cancel, DomainError::AlreadyCancelled);
    expect_error(&Session::new(), Command::Cancel, DomainError::InvalidPhase);
}

#[test]
fn rejects_invalid_admission() {
    let idle = Session::new();
    expect_error(&idle, Command::Hit, DomainError::SnapshotUnavailable);

    let ready = replay([Step::Cold]).expect("cold admission");
    expect_error(&ready, Command::Cold, DomainError::NotIdle);

    let finished = full_finished_session();
    assert!(finished.cached());
    expect_error(&finished, Command::Cold, DomainError::InsufficientBudget);

    let hit = decide(&finished, Command::Hit)
        .expect("hit admission fits the budget")
        .into_next();
    assert_eq!(hit.phase(), &Phase::Ready);
    assert!(hit.borrowed());
    assert_eq!(hit.owned(), 1);
}

#[test]
fn rejects_invalid_fence_finish_evict_and_exhaustion() {
    let ready = replay([Step::Cold]).expect("cold admission");
    expect_error(&ready, fence_command(&ready), DomainError::InvalidPhase);
    expect_error(&ready, Command::Release, DomainError::InvalidPhase);
    expect_error(&ready, Command::Finish, DomainError::ContextNotComplete);
    expect_error(&ready, Command::Evict, DomainError::NoSnapshot);

    let draining = replay([Step::Cold, Step::Cancel]).expect("ready cancellation");
    expect_error(
        &draining,
        fence_command(&draining),
        DomainError::NoOutstandingWork,
    );

    let hit = replay([
        Step::Cold,
        submit(1),
        Step::Complete,
        submit(0),
        Step::Complete,
        submit(1),
        Step::Complete,
        Step::Finish,
        Step::Hit,
    ])
    .expect("cached hit");
    expect_error(&hit, Command::Evict, DomainError::SnapshotBorrowed);

    let evicted = replay([
        Step::Cold,
        submit(1),
        Step::Complete,
        submit(0),
        Step::Complete,
        submit(1),
        Step::Complete,
        Step::Finish,
        Step::Evict,
    ])
    .expect("evict unborrowed snapshot");
    assert!(!evicted.cached());

    let exhausted = replay([
        Step::Cold,
        submit(1),
        Step::Complete,
        submit(0),
        Step::Complete,
        submit(1),
        Step::Complete,
    ])
    .expect("complete reference sequence");
    expect_error(
        &exhausted,
        Command::Submit(TokenId::new(0).expect("binary token")),
        DomainError::ContextExhausted,
    );
}

#[test]
fn rejects_invalid_tokens_and_positions() {
    assert_eq!(TokenId::new(2).err(), Some(DomainError::InvalidToken(2)));
    assert_eq!(Position::new(4).err(), Some(DomainError::ContextExhausted));
}

#[test]
fn decisions_use_bounded_fixed_storage() {
    assert!(core::mem::size_of::<Session>() <= 64);
    assert!(core::mem::size_of::<Transition>() <= 256);
    let transition = decide(&Session::new(), Command::Cold).expect("cold admission");
    assert_eq!(transition.effects().len(), 1);
    let effects: Vec<&Effect> = transition.effects().iter().collect();
    assert_eq!(
        effects[0],
        &Effect::AcquireLease {
            units: 2,
            borrowed: false
        }
    );

    let finished = full_finished_session();
    let hit = decide(&finished, Command::Hit).expect("hit admission");
    assert_eq!(hit.effects().len(), 2);
    let effects: Vec<&Effect> = hit.effects().iter().collect();
    assert_eq!(
        effects[0],
        &Effect::AcquireLease {
            units: 1,
            borrowed: true
        }
    );
    assert_eq!(effects[1], &Effect::RestoreCheckpoint);

    let ready = replay([Step::Cold]).expect("cold admission");
    let transition = decide(
        &ready,
        Command::Submit(TokenId::new(1).expect("binary token")),
    )
    .expect("submit candidate");
    let effects: Vec<&Effect> = transition.effects().iter().collect();
    match effects[0] {
        Effect::DispatchVerification {
            position,
            generation,
            submission,
        } => {
            assert_eq!(position.value(), 0);
            assert_eq!(generation.value(), ready.generation().value());
            assert_eq!(submission.value(), ready.submission().value() + 1);
        }
        other => panic!("expected dispatch effect, got {other:?}"),
    }

    let checking = replay([Step::Cold, submit(1)]).expect("checking request");
    let transition = decide(&checking, complete_command(&checking)).expect("complete candidate");
    let effects: Vec<&Effect> = transition.effects().iter().collect();
    match effects[0] {
        Effect::PublishCommitted { position, token } => {
            assert_eq!(position.value(), 0);
            assert_eq!(token.value(), 1);
        }
        other => panic!("expected publish effect, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Generated histories, independent reference and shrinking
// ---------------------------------------------------------------------------

struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }

    fn below(&mut self, bound: u64) -> u64 {
        (self.next() >> 33) % bound
    }
}

#[derive(Debug)]
struct Oracle {
    phase: u8,
    cached: bool,
    borrowed: bool,
    owned: u8,
    in_flight: bool,
    output: [u8; REFERENCE_LEN],
    output_len: u8,
    cursor: u8,
    grammar: u8,
    draft: Option<u8>,
}

impl Oracle {
    fn new() -> Self {
        Self {
            phase: 0,
            cached: false,
            borrowed: false,
            owned: 0,
            in_flight: false,
            output: [0; REFERENCE_LEN],
            output_len: 0,
            cursor: 0,
            grammar: 0,
            draft: None,
        }
    }

    fn next(&self, action: u8) -> Option<Oracle> {
        let mut next = Oracle {
            phase: self.phase,
            cached: self.cached,
            borrowed: self.borrowed,
            owned: self.owned,
            in_flight: self.in_flight,
            output: self.output,
            output_len: self.output_len,
            cursor: self.cursor,
            grammar: self.grammar,
            draft: self.draft,
        };
        match action {
            0 | 1 => {
                if next.phase != 0 {
                    return None;
                }
                let hit = action == 1;
                if hit && !next.cached {
                    return None;
                }
                let need = if hit { 1 } else { 2 };
                let cost = next.owned.checked_add(u8::from(next.cached))?;
                if cost.checked_add(need)? > 2 {
                    return None;
                }
                next.phase = 1;
                next.borrowed = hit;
                next.owned = need;
                next.in_flight = false;
                next.output_len = 0;
                next.cursor = 0;
                next.grammar = 0;
                next.draft = None;
                Some(next)
            }
            2 | 3 => {
                if next.phase != 1 || next.cursor as usize >= REFERENCE_LEN {
                    return None;
                }
                let token = action - 2;
                next.phase = 2;
                next.in_flight = true;
                next.cursor += 1;
                next.grammar += 1;
                next.draft = Some(token);
                Some(next)
            }
            4 => {
                if next.phase != 2 {
                    return None;
                }
                let draft = next.draft?;
                if next.output_len as usize >= REFERENCE_LEN {
                    return None;
                }
                let truth = REFERENCE[next.output_len as usize];
                let accepted = draft == truth;
                next.output[next.output_len as usize] = if accepted { draft } else { truth };
                next.output_len += 1;
                next.phase = 1;
                next.in_flight = false;
                next.draft = None;
                if !accepted {
                    next.cursor = next.output_len;
                    next.grammar = next.output_len;
                }
                Some(next)
            }
            5 => {
                if next.phase != 1 && next.phase != 2 {
                    return None;
                }
                next.phase = 3;
                Some(next)
            }
            6 => {
                if next.phase != 3 || !next.in_flight {
                    return None;
                }
                next.in_flight = false;
                next.cursor = next.output_len;
                next.grammar = next.output_len;
                next.draft = None;
                Some(next)
            }
            7 => {
                if next.phase != 3 || next.in_flight {
                    return None;
                }
                next.phase = 0;
                next.borrowed = false;
                next.owned = 0;
                next.in_flight = false;
                next.output_len = 0;
                next.cursor = 0;
                next.grammar = 0;
                next.draft = None;
                Some(next)
            }
            8 => {
                if next.phase != 1 || next.cursor as usize != REFERENCE_LEN {
                    return None;
                }
                next.phase = 0;
                next.cached = true;
                next.borrowed = false;
                next.owned = 0;
                next.in_flight = false;
                next.output_len = 0;
                next.cursor = 0;
                next.grammar = 0;
                next.draft = None;
                Some(next)
            }
            9 => {
                if !next.cached || next.borrowed {
                    return None;
                }
                next.cached = false;
                Some(next)
            }
            _ => None,
        }
    }
}

fn command_from_action(action: u8, session: &Session) -> Command {
    match action {
        0 => Command::Cold,
        1 => Command::Hit,
        2 => Command::Submit(TokenId::new(0).expect("binary token")),
        3 => Command::Submit(TokenId::new(1).expect("binary token")),
        4 => complete_command(session),
        5 => Command::Cancel,
        6 => fence_command(session),
        7 => Command::Release,
        8 => Command::Finish,
        9 => Command::Evict,
        _ => panic!("unknown action code {action}"),
    }
}

fn phase_code(phase: &Phase) -> u8 {
    match phase {
        Phase::Idle => 0,
        Phase::Ready => 1,
        Phase::Checking => 2,
        Phase::Draining => 3,
    }
}

fn equivalent(session: &Session, oracle: &Oracle) -> bool {
    let output_matches = session
        .committed()
        .map(|token| token.value())
        .eq(oracle.output[..oracle.output_len as usize].iter().copied());
    phase_code(session.phase()) == oracle.phase
        && session.cached() == oracle.cached
        && session.borrowed() == oracle.borrowed
        && session.owned() == oracle.owned
        && session.in_flight() == oracle.in_flight
        && session.cursor() == oracle.cursor
        && session.grammar() == oracle.grammar
        && session.draft().map(|token| token.value()) == oracle.draft
        && output_matches
}

fn history_matches(actions: &[u8]) -> Result<(), String> {
    let mut oracle = Oracle::new();
    let mut session = Session::new();
    let mut device = FakeDevice::new();
    for (index, action) in actions.iter().enumerate() {
        let action = *action;
        let next_oracle = oracle.next(action);
        let accepted = next_oracle.is_some();
        let command = command_from_action(action, &session);
        let completes = matches!(&command, Command::Complete { .. });
        match decide(&session, command) {
            Ok(transition) => {
                if !accepted {
                    return Err(format!(
                        "step {index} action {action}: Rust accepted an oracle-rejected action; session {session:?}, oracle {oracle:?}"
                    ));
                }
                if let Some(next) = next_oracle {
                    oracle = next;
                }
                if completes {
                    device.complete().map_err(|error| {
                        format!("step {index} action {action}: {error}; session {session:?}")
                    })?;
                }
                device.execute(transition.effects()).map_err(|error| {
                    format!("step {index} action {action}: {error}; session {session:?}")
                })?;
                session = transition.into_next();
                if !equivalent(&session, &oracle) {
                    return Err(format!(
                        "step {index} action {action}: state mismatch; session {session:?}, oracle {oracle:?}"
                    ));
                }
                if !session.is_safe(device.pending()) {
                    return Err(format!(
                        "step {index} action {action}: unsafe state; session {session:?}, pending {}",
                        device.pending()
                    ));
                }
            }
            Err(error) => {
                if accepted {
                    return Err(format!(
                        "step {index} action {action}: Rust rejected ({error:?}) an oracle-accepted action; session {session:?}, oracle {oracle:?}"
                    ));
                }
                if !equivalent(&session, &oracle) {
                    return Err(format!(
                        "step {index} action {action}: rejected transition changed state; session {session:?}, oracle {oracle:?}"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn contains_subsequence(sequence: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    let mut index = 0_usize;
    for value in sequence {
        if *value == needle[index] {
            index += 1;
            if index == needle.len() {
                return true;
            }
        }
    }
    false
}

fn shrink_failure<F>(actions: &[u8], still_fails: &F) -> Vec<u8>
where
    F: Fn(&[u8]) -> bool,
{
    let mut current = Vec::with_capacity(actions.len());
    current.extend_from_slice(actions);
    let mut chunk = (current.len() / 2).max(1);
    loop {
        let mut index = 0_usize;
        while index + chunk <= current.len() {
            let mut candidate = Vec::with_capacity(current.len() - chunk);
            candidate.extend_from_slice(&current[..index]);
            candidate.extend_from_slice(&current[index + chunk..]);
            if still_fails(&candidate) {
                current = candidate;
            } else {
                index += 1;
            }
        }
        if chunk == 1 {
            break;
        }
        chunk /= 2;
    }
    current
}

fn resolve_property_cases(configured: Option<&str>, scheduled: bool) -> usize {
    let minimum = if scheduled { 4096 } else { 256 };
    match configured {
        Some(text) => text
            .parse::<usize>()
            .expect("property case count")
            .max(minimum),
        None => minimum,
    }
}

fn property_cases() -> usize {
    let scheduled = std::env::var("GITHUB_EVENT_NAME").is_ok_and(|event| event == "schedule");
    let configured = std::env::var("BREEZE_PROPERTY_CASES").ok();
    resolve_property_cases(configured.as_deref(), scheduled)
}

fn valid_actions(oracle: &Oracle) -> Vec<u8> {
    let mut actions = Vec::new();
    for action in 0..10_u8 {
        if oracle.next(action).is_some() {
            actions.push(action);
        }
    }
    actions
}

fn generate_valid_prefix(rng: &mut Lcg, max_length: usize) -> (Vec<u8>, Oracle) {
    let mut oracle = Oracle::new();
    let mut history = Vec::new();
    for _ in 0..max_length {
        let actions = valid_actions(&oracle);
        if actions.is_empty() {
            break;
        }
        let action = actions[rng.below(actions.len() as u64) as usize];
        let Some(next) = oracle.next(action) else {
            break;
        };
        oracle = next;
        history.push(action);
    }
    (history, oracle)
}

#[test]
fn shrinker_minimizes_a_failure() {
    let original = [0_u8, 9, 1, 6, 2];
    let minimized = shrink_failure(&original, &|candidate| {
        contains_subsequence(candidate, &[9, 6])
    });
    assert_eq!(minimized, Vec::from([9_u8, 6]));
}

#[test]
fn property_case_minimums_are_enforced() {
    assert_eq!(resolve_property_cases(None, false), 256);
    assert_eq!(resolve_property_cases(Some("1"), false), 256);
    assert_eq!(resolve_property_cases(Some("4096"), false), 4096);
    assert_eq!(resolve_property_cases(None, true), 4096);
    assert_eq!(resolve_property_cases(Some("100"), true), 4096);
}

#[test]
fn generated_valid_histories_match_independent_reference() {
    let cases = property_cases();
    let seed = 17_u64;
    let mut rng = Lcg::new(seed);
    let full_lifecycle = [0_u8, 2, 4, 2, 4, 3, 4, 8, 1, 5, 7, 9, 0, 2, 5, 6, 7];
    if let Err(detail) = history_matches(&full_lifecycle) {
        panic!("seed {seed} full lifecycle diverged: {detail}");
    }
    let mut coverage = 0_u16;
    for case in 0..cases {
        let max_length = 4 + rng.below(24) as usize;
        let (history, _oracle) = generate_valid_prefix(&mut rng, max_length);
        for action in &history {
            coverage |= 1_u16 << *action;
        }
        if let Err(detail) = history_matches(&history) {
            let minimized =
                shrink_failure(&history, &|candidate| history_matches(candidate).is_err());
            let minimized_detail = history_matches(&minimized)
                .err()
                .unwrap_or_else(|| String::from("minimized history unexpectedly passed"));
            panic!(
                "case {case} seed {seed} diverged: {detail}; minimized actions: {minimized:?}; first minimized difference: {minimized_detail}"
            );
        }
    }
    assert_eq!(
        coverage & 0x03ff,
        0x03ff,
        "valid generated histories must exercise every action code"
    );
}

#[test]
fn injected_invalid_actions_are_rejected_without_mutation() {
    let cases = property_cases();
    let seed = 53_u64;
    let mut rng = Lcg::new(seed);
    for case in 0..cases {
        let max_length = rng.below(16) as usize;
        let (mut history, oracle) = generate_valid_prefix(&mut rng, max_length);
        let enabled = valid_actions(&oracle);
        let mut invalid_actions = Vec::new();
        for action in 0..10_u8 {
            if !enabled.contains(&action) {
                invalid_actions.push(action);
            }
        }
        assert!(
            !invalid_actions.is_empty(),
            "case {case}: every reachable state has a rejected action"
        );
        let invalid = invalid_actions[rng.below(invalid_actions.len() as u64) as usize];
        history.push(invalid);
        if let Err(detail) = history_matches(&history) {
            let minimized =
                shrink_failure(&history, &|candidate| history_matches(candidate).is_err());
            let minimized_detail = history_matches(&minimized)
                .err()
                .unwrap_or_else(|| String::from("minimized history unexpectedly passed"));
            panic!(
                "case {case} seed {seed} injected invalid action {invalid} diverged: {detail}; minimized actions: {minimized:?}; first minimized difference: {minimized_detail}"
            );
        }
    }
}
