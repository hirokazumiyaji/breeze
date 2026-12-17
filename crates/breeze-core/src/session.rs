//! Pure session transitions mirroring the Quint model in `docs/specs/session.qnt`.

/// The finite target decision sequence used by the executable model.
pub const REFERENCE: [u8; 3] = [1, 0, 1];
/// Number of decisions in [`REFERENCE`].
pub const REFERENCE_LEN: usize = REFERENCE.len();
/// Fixed capacity for committed output tokens.
pub const MAX_OUTPUT_TOKENS: usize = REFERENCE_LEN;
/// Maximum number of ordered effects a decision may return.
pub const MAX_EFFECTS: usize = 4;
/// Maximum number of charged page units admitted by the model.
pub const MAX_BUDGET_UNITS: u8 = 2;

/// A typed rejection of an invalid session transition.
#[derive(Debug, PartialEq, Eq)]
pub enum DomainError {
    /// The token ID is outside the binary model domain.
    InvalidToken(u8),
    /// A start command arrived while a request was already admitted.
    NotIdle,
    /// A cached-start command arrived without a cached snapshot.
    SnapshotUnavailable,
    /// Admission would exceed the modelled page budget.
    InsufficientBudget,
    /// A submission arrived after the target decision sequence was exhausted.
    ContextExhausted,
    /// A completion arrived for a request that is not checking.
    StaleCompletion,
    /// The command is not valid in the current phase.
    InvalidPhase,
    /// A draining request was cancelled a second time.
    AlreadyCancelled,
    /// A fence arrived with no outstanding device work.
    NoOutstandingWork,
    /// A release arrived before the outstanding device work was fenced.
    PrematureRelease,
    /// The target decision sequence is complete only after three commitments.
    ContextNotComplete,
    /// Eviction arrived when no snapshot was cached.
    NoSnapshot,
    /// Eviction arrived while a cached snapshot was still borrowed.
    SnapshotBorrowed,
    /// A decision tried to return more than [`MAX_EFFECTS`] effects.
    EffectOverflow,
    /// A request generation or submission counter reached its limit.
    IdExhausted,
}

impl core::fmt::Display for DomainError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidToken(value) => {
                write!(
                    formatter,
                    "token id {value} is outside the binary model domain"
                )
            }
            Self::NotIdle => formatter.write_str("a request is already admitted"),
            Self::SnapshotUnavailable => formatter.write_str("no cached snapshot is available"),
            Self::InsufficientBudget => formatter.write_str("admission exceeds the page budget"),
            Self::ContextExhausted => formatter.write_str("the target decision sequence is full"),
            Self::StaleCompletion => formatter.write_str("no matching verification is in flight"),
            Self::InvalidPhase => formatter.write_str("command is invalid in this phase"),
            Self::AlreadyCancelled => formatter.write_str("the request is already draining"),
            Self::NoOutstandingWork => formatter.write_str("no device work is in flight"),
            Self::PrematureRelease => formatter.write_str("release requires a drained fence"),
            Self::ContextNotComplete => formatter.write_str("the request is not finished"),
            Self::NoSnapshot => formatter.write_str("no snapshot is cached"),
            Self::SnapshotBorrowed => formatter.write_str("the cached snapshot is borrowed"),
            Self::EffectOverflow => formatter.write_str("too many effects for one decision"),
            Self::IdExhausted => formatter.write_str("request identity counter exhausted"),
        }
    }
}

/// A token ID in the binary model domain.
#[derive(Debug, PartialEq, Eq)]
pub struct TokenId(u8);

impl TokenId {
    /// Build a token ID, rejecting values outside the model domain.
    pub fn new(value: u8) -> Result<Self, DomainError> {
        if value < 2 {
            Ok(Self(value))
        } else {
            Err(DomainError::InvalidToken(value))
        }
    }

    /// Return the numeric token value.
    pub const fn value(&self) -> u8 {
        self.0
    }

    const fn from_validated(value: u8) -> Self {
        Self(value)
    }
}

/// A checked cursor or token position inside the model.
#[derive(Debug, PartialEq, Eq)]
pub struct Position(u8);

impl Position {
    /// Build a position, rejecting positions beyond the model length.
    pub fn new(value: u8) -> Result<Self, DomainError> {
        if value as usize <= REFERENCE_LEN {
            Ok(Self(value))
        } else {
            Err(DomainError::ContextExhausted)
        }
    }

    /// Return the numeric position.
    pub const fn value(&self) -> u8 {
        self.0
    }
}

/// A monotonic request generation identifier.
#[derive(Debug, PartialEq, Eq)]
pub struct RequestGeneration(u64);

impl RequestGeneration {
    /// Build a request generation identifier.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the numeric generation.
    pub const fn value(&self) -> u64 {
        self.0
    }
}

/// A monotonic submission identifier within a request.
#[derive(Debug, PartialEq, Eq)]
pub struct SubmissionId(u64);

impl SubmissionId {
    /// Build a submission identifier.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the numeric submission identifier.
    pub const fn value(&self) -> u64 {
        self.0
    }
}

/// The mutually exclusive request phases.
#[derive(Debug, PartialEq, Eq)]
pub enum Phase {
    /// No request owns a lease.
    Idle,
    /// The request has been admitted and may submit a candidate.
    Ready,
    /// One verification batch is outstanding.
    Checking,
    /// Publication stopped; release waits for outstanding work.
    Draining,
}

/// The last transition applied to a session.
#[derive(Debug, PartialEq, Eq)]
pub enum LastAction {
    /// The initial state.
    Init,
    /// A cold request was admitted.
    Cold,
    /// A request restored a cached checkpoint.
    Hit,
    /// A candidate was staged.
    Submit,
    /// The candidate matched the target decision.
    Accept,
    /// The target decision replaced the candidate.
    Replace,
    /// Publication was stopped.
    Cancel,
    /// Outstanding device work was fenced.
    Fence,
    /// The lease was released.
    Release,
    /// The completed request kept a reusable snapshot.
    Finish,
    /// An unborrowed snapshot was removed.
    Evict,
}

/// A move-only lease projection with private constructors.
#[derive(Debug, PartialEq, Eq)]
pub struct Lease {
    owned: u8,
    borrowed: bool,
}

impl Lease {
    const fn empty() -> Self {
        Self {
            owned: 0,
            borrowed: false,
        }
    }

    const fn cold() -> Self {
        Self {
            owned: 2,
            borrowed: false,
        }
    }

    const fn hit() -> Self {
        Self {
            owned: 1,
            borrowed: true,
        }
    }

    fn carry(&self) -> Self {
        Self {
            owned: self.owned,
            borrowed: self.borrowed,
        }
    }

    /// Number of owned page units.
    pub const fn owned_units(&self) -> u8 {
        self.owned
    }

    /// Whether the lease borrows a cached page.
    pub const fn is_borrowed(&self) -> bool {
        self.borrowed
    }
}

/// A committed output token with a private constructor.
#[derive(Debug, PartialEq, Eq)]
pub struct CommittedToken(u8);

impl CommittedToken {
    const fn from_validated(value: u8) -> Self {
        Self(value)
    }

    /// Return the numeric token value.
    pub const fn value(&self) -> u8 {
        self.0
    }
}

/// One ordered effect for the shell to execute after installing the next state.
#[derive(Debug, PartialEq, Eq)]
pub enum Effect {
    /// Reserve page units for an admitted request.
    AcquireLease { units: u8, borrowed: bool },
    /// Restore the matching cached checkpoint.
    RestoreCheckpoint,
    /// Send one candidate verification batch to the device.
    DispatchVerification {
        position: Position,
        generation: RequestGeneration,
        submission: SubmissionId,
    },
    /// Publish a committed output token.
    PublishCommitted {
        position: Position,
        token: CommittedToken,
    },
    /// Stop publishing output for the active request.
    StopPublication,
    /// Acknowledge a completed device fence.
    AcknowledgeDeviceCompletion,
    /// Release the request lease.
    ReleaseLease,
    /// Keep the reusable prompt snapshot.
    KeepSnapshot,
    /// Remove an unborrowed cached snapshot.
    EvictSnapshot,
}

/// Fixed-capacity ordered effects.
#[derive(Debug, PartialEq, Eq)]
pub struct Effects {
    slots: [Option<Effect>; MAX_EFFECTS],
    len: u8,
}

impl Effects {
    fn new() -> Self {
        Self {
            slots: [None, None, None, None],
            len: 0,
        }
    }

    fn push(&mut self, effect: Effect) -> Result<(), DomainError> {
        let index = self.len as usize;
        if index >= MAX_EFFECTS {
            return Err(DomainError::EffectOverflow);
        }
        self.slots[index] = Some(effect);
        self.len = self.len.checked_add(1).ok_or(DomainError::EffectOverflow)?;
        Ok(())
    }

    /// Number of stored effects.
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether the decision emitted no effects.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterate over the stored effects in order.
    pub fn iter(&self) -> impl Iterator<Item = &Effect> {
        self.slots
            .iter()
            .take(self.len as usize)
            .filter_map(|slot| slot.as_ref())
    }
}

/// The pure control state of one request.
#[derive(Debug, PartialEq, Eq)]
pub struct Session {
    phase: Phase,
    cached: bool,
    lease: Lease,
    in_flight: bool,
    output: [u8; MAX_OUTPUT_TOKENS],
    output_len: u8,
    cursor: u8,
    grammar: u8,
    draft: Option<TokenId>,
    last: LastAction,
    generation: RequestGeneration,
    submission: SubmissionId,
}

impl Session {
    /// Create the empty idle session from the Quint model.
    pub fn new() -> Self {
        Self {
            phase: Phase::Idle,
            cached: false,
            lease: Lease::empty(),
            in_flight: false,
            output: [0; MAX_OUTPUT_TOKENS],
            output_len: 0,
            cursor: 0,
            grammar: 0,
            draft: None,
            last: LastAction::Init,
            generation: RequestGeneration::new(0),
            submission: SubmissionId::new(0),
        }
    }

    /// Return the current phase.
    pub const fn phase(&self) -> &Phase {
        &self.phase
    }

    /// Whether a reusable prompt snapshot is cached.
    pub const fn cached(&self) -> bool {
        self.cached
    }

    /// Return the current lease.
    pub const fn lease(&self) -> &Lease {
        &self.lease
    }

    /// Number of owned page units.
    pub const fn owned(&self) -> u8 {
        self.lease.owned_units()
    }

    /// Whether the lease borrows a cached page.
    pub const fn borrowed(&self) -> bool {
        self.lease.is_borrowed()
    }

    /// Whether one verification batch is in flight.
    pub const fn in_flight(&self) -> bool {
        self.in_flight
    }

    /// Iterate over committed output tokens.
    pub fn committed(&self) -> impl Iterator<Item = CommittedToken> + '_ {
        self.output[..self.output_len as usize]
            .iter()
            .map(|value| CommittedToken::from_validated(*value))
    }

    /// Number of committed output tokens.
    pub const fn output_len(&self) -> u8 {
        self.output_len
    }

    /// The verified or speculative model cursor.
    pub const fn cursor(&self) -> u8 {
        self.cursor
    }

    /// The grammar cursor aligned with [`Self::cursor`].
    pub const fn grammar(&self) -> u8 {
        self.grammar
    }

    /// The staged candidate token, if any.
    pub const fn draft(&self) -> Option<&TokenId> {
        self.draft.as_ref()
    }

    /// The last transition applied.
    pub const fn last(&self) -> &LastAction {
        &self.last
    }

    /// The generation of the active or most recent request.
    pub fn generation(&self) -> RequestGeneration {
        RequestGeneration::new(self.generation.value())
    }

    /// The most recent submission identifier.
    pub fn submission(&self) -> SubmissionId {
        SubmissionId::new(self.submission.value())
    }

    /// Check the three Quint safety invariants against a pending-work witness.
    pub fn is_safe(&self, pending: bool) -> bool {
        self.budget_ok() && self.holds_lease(pending) && self.committed_ok()
    }

    fn budget_ok(&self) -> bool {
        self.lease
            .owned_units()
            .checked_add(u8::from(self.cached))
            .is_some_and(|cost| cost <= MAX_BUDGET_UNITS)
    }

    fn holds_lease(&self, pending: bool) -> bool {
        let witness_matches = pending == self.in_flight;
        let borrowed_is_cached = !self.lease.is_borrowed() || self.cached;
        let in_flight_phase =
            !self.in_flight || matches!(&self.phase, Phase::Checking | Phase::Draining);
        let ownership_matches = match &self.phase {
            Phase::Idle => self.lease.owned_units() == 0 && !self.lease.is_borrowed(),
            _ => {
                let expected = if self.lease.is_borrowed() { 1 } else { 2 };
                self.lease.owned_units() == expected
            }
        };
        witness_matches && borrowed_is_cached && in_flight_phase && ownership_matches
    }

    fn committed_ok(&self) -> bool {
        let len = self.output_len as usize;
        if len > REFERENCE_LEN {
            return false;
        }
        for index in 0..len {
            if self.output[index] != REFERENCE[index] {
                return false;
            }
        }
        if self.cursor != self.output_len + u8::from(self.in_flight) {
            return false;
        }
        if self.cursor as usize > REFERENCE_LEN {
            return false;
        }
        if self.grammar != self.cursor {
            return false;
        }
        if self.in_flight != self.draft.is_some() {
            return false;
        }
        true
    }
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

/// A command submitted to the pure decision function.
#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    /// Admit a cold request.
    Cold,
    /// Restore a matching cached checkpoint.
    Hit,
    /// Stage a candidate for target verification.
    Submit(TokenId),
    /// Resolve the outstanding verification against the target decision.
    Complete {
        generation: RequestGeneration,
        submission: SubmissionId,
    },
    /// Stop publication for the active request.
    Cancel,
    /// Acknowledge the final device completion.
    Fence {
        generation: RequestGeneration,
        submission: SubmissionId,
    },
    /// Release the active lease.
    Release,
    /// Return to idle and keep a reusable snapshot.
    Finish,
    /// Remove an unborrowed cached snapshot.
    Evict,
}

/// The pure result of applying one command.
#[derive(Debug, PartialEq, Eq)]
pub struct Transition {
    next: Session,
    effects: Effects,
}

impl Transition {
    /// The next session to install.
    pub const fn next(&self) -> &Session {
        &self.next
    }

    /// Effects to execute in order after installing the next session.
    pub const fn effects(&self) -> &Effects {
        &self.effects
    }

    /// Consume the transition and return the next session.
    pub fn into_next(self) -> Session {
        self.next
    }

    /// Consume the transition and return both parts.
    pub fn into_parts(self) -> (Session, Effects) {
        (self.next, self.effects)
    }
}

/// Decide the next state and bounded effects for one command.
pub fn decide(session: &Session, command: Command) -> Result<Transition, DomainError> {
    match command {
        Command::Cold => admit(session, false),
        Command::Hit => admit(session, true),
        Command::Submit(token) => submit(session, token),
        Command::Complete {
            generation,
            submission,
        } => complete(session, generation, submission),
        Command::Cancel => cancel(session),
        Command::Fence {
            generation,
            submission,
        } => fence(session, generation, submission),
        Command::Release => release(session),
        Command::Finish => finish(session),
        Command::Evict => evict(session),
    }
}

fn admit(session: &Session, hit: bool) -> Result<Transition, DomainError> {
    if !matches!(session.phase(), Phase::Idle) {
        return Err(DomainError::NotIdle);
    }
    if hit && !session.cached() {
        return Err(DomainError::SnapshotUnavailable);
    }
    let need = if hit { 1 } else { 2 };
    let cost = session
        .lease()
        .owned_units()
        .checked_add(u8::from(session.cached()))
        .ok_or(DomainError::InsufficientBudget)?;
    let total = cost
        .checked_add(need)
        .ok_or(DomainError::InsufficientBudget)?;
    if total > MAX_BUDGET_UNITS {
        return Err(DomainError::InsufficientBudget);
    }
    let mut effects = Effects::new();
    effects.push(Effect::AcquireLease {
        units: need,
        borrowed: hit,
    })?;
    if hit {
        effects.push(Effect::RestoreCheckpoint)?;
    }
    let generation = RequestGeneration::new(
        session
            .generation
            .value()
            .checked_add(1)
            .ok_or(DomainError::IdExhausted)?,
    );
    let next = Session {
        phase: Phase::Ready,
        cached: session.cached(),
        lease: if hit { Lease::hit() } else { Lease::cold() },
        in_flight: false,
        output: [0; MAX_OUTPUT_TOKENS],
        output_len: 0,
        cursor: 0,
        grammar: 0,
        draft: None,
        last: if hit {
            LastAction::Hit
        } else {
            LastAction::Cold
        },
        generation,
        submission: SubmissionId::new(0),
    };
    Ok(Transition { next, effects })
}

fn submit(session: &Session, token: TokenId) -> Result<Transition, DomainError> {
    if !matches!(session.phase(), Phase::Ready) {
        return Err(DomainError::InvalidPhase);
    }
    if session.cursor() as usize >= REFERENCE_LEN {
        return Err(DomainError::ContextExhausted);
    }
    let next_cursor = session
        .cursor()
        .checked_add(1)
        .ok_or(DomainError::ContextExhausted)?;
    let next_grammar = session
        .grammar()
        .checked_add(1)
        .ok_or(DomainError::ContextExhausted)?;
    let position = Position::new(session.output_len())?;
    let generation_value = session.generation.value();
    let submission_value = session
        .submission
        .value()
        .checked_add(1)
        .ok_or(DomainError::IdExhausted)?;
    let mut effects = Effects::new();
    effects.push(Effect::DispatchVerification {
        position,
        generation: RequestGeneration::new(generation_value),
        submission: SubmissionId::new(submission_value),
    })?;
    let next = Session {
        phase: Phase::Checking,
        cached: session.cached(),
        lease: session.lease().carry(),
        in_flight: true,
        output: session.output,
        output_len: session.output_len(),
        cursor: next_cursor,
        grammar: next_grammar,
        draft: Some(token),
        last: LastAction::Submit,
        generation: RequestGeneration::new(generation_value),
        submission: SubmissionId::new(submission_value),
    };
    Ok(Transition { next, effects })
}

fn complete(
    session: &Session,
    generation: RequestGeneration,
    submission: SubmissionId,
) -> Result<Transition, DomainError> {
    if generation.value() != session.generation.value()
        || submission.value() != session.submission.value()
    {
        return Err(DomainError::StaleCompletion);
    }
    if !matches!(session.phase(), Phase::Checking) {
        return Err(DomainError::StaleCompletion);
    }
    let Some(draft) = session.draft() else {
        return Err(DomainError::StaleCompletion);
    };
    if session.output_len() as usize >= REFERENCE_LEN {
        return Err(DomainError::StaleCompletion);
    }
    let truth = REFERENCE[session.output_len() as usize];
    let accepted = draft.value() == truth;
    let committed_value = if accepted { draft.value() } else { truth };
    let next_output_len = session
        .output_len()
        .checked_add(1)
        .ok_or(DomainError::ContextExhausted)?;
    let mut output = session.output;
    output[session.output_len() as usize] = committed_value;
    let (cursor, grammar) = if accepted {
        (session.cursor(), session.grammar())
    } else {
        (next_output_len, next_output_len)
    };
    let position = Position::new(session.output_len())?;
    let mut effects = Effects::new();
    effects.push(Effect::PublishCommitted {
        position,
        token: CommittedToken::from_validated(committed_value),
    })?;
    let next = Session {
        phase: Phase::Ready,
        cached: session.cached(),
        lease: session.lease().carry(),
        in_flight: false,
        output,
        output_len: next_output_len,
        cursor,
        grammar,
        draft: None,
        last: if accepted {
            LastAction::Accept
        } else {
            LastAction::Replace
        },
        generation: RequestGeneration::new(session.generation.value()),
        submission: SubmissionId::new(session.submission.value()),
    };
    Ok(Transition { next, effects })
}

fn cancel(session: &Session) -> Result<Transition, DomainError> {
    match session.phase() {
        Phase::Ready | Phase::Checking => {}
        Phase::Draining => return Err(DomainError::AlreadyCancelled),
        Phase::Idle => return Err(DomainError::InvalidPhase),
    }
    let mut effects = Effects::new();
    effects.push(Effect::StopPublication)?;
    let next = Session {
        phase: Phase::Draining,
        cached: session.cached(),
        lease: session.lease().carry(),
        in_flight: session.in_flight(),
        output: session.output,
        output_len: session.output_len(),
        cursor: session.cursor(),
        grammar: session.grammar(),
        draft: carry_draft(&session.draft),
        last: LastAction::Cancel,
        generation: RequestGeneration::new(session.generation.value()),
        submission: SubmissionId::new(session.submission.value()),
    };
    Ok(Transition { next, effects })
}

fn fence(
    session: &Session,
    generation: RequestGeneration,
    submission: SubmissionId,
) -> Result<Transition, DomainError> {
    if generation.value() != session.generation.value()
        || submission.value() != session.submission.value()
    {
        return Err(DomainError::StaleCompletion);
    }
    if !matches!(session.phase(), Phase::Draining) {
        return Err(DomainError::InvalidPhase);
    }
    if !session.in_flight() {
        return Err(DomainError::NoOutstandingWork);
    }
    let mut effects = Effects::new();
    effects.push(Effect::AcknowledgeDeviceCompletion)?;
    let next = Session {
        phase: Phase::Draining,
        cached: session.cached(),
        lease: session.lease().carry(),
        in_flight: false,
        output: session.output,
        output_len: session.output_len(),
        cursor: session.output_len(),
        grammar: session.output_len(),
        draft: None,
        last: LastAction::Fence,
        generation: RequestGeneration::new(session.generation.value()),
        submission: SubmissionId::new(session.submission.value()),
    };
    Ok(Transition { next, effects })
}

fn release(session: &Session) -> Result<Transition, DomainError> {
    if !matches!(session.phase(), Phase::Draining) {
        return Err(DomainError::InvalidPhase);
    }
    if session.in_flight() {
        return Err(DomainError::PrematureRelease);
    }
    let mut effects = Effects::new();
    effects.push(Effect::ReleaseLease)?;
    let next = Session {
        phase: Phase::Idle,
        cached: session.cached(),
        lease: Lease::empty(),
        in_flight: false,
        output: [0; MAX_OUTPUT_TOKENS],
        output_len: 0,
        cursor: 0,
        grammar: 0,
        draft: None,
        last: LastAction::Release,
        generation: RequestGeneration::new(session.generation.value()),
        submission: SubmissionId::new(0),
    };
    Ok(Transition { next, effects })
}

fn finish(session: &Session) -> Result<Transition, DomainError> {
    if !matches!(session.phase(), Phase::Ready) {
        return Err(DomainError::InvalidPhase);
    }
    if session.cursor() as usize != REFERENCE_LEN {
        return Err(DomainError::ContextNotComplete);
    }
    let mut effects = Effects::new();
    effects.push(Effect::KeepSnapshot)?;
    let next = Session {
        phase: Phase::Idle,
        cached: true,
        lease: Lease::empty(),
        in_flight: false,
        output: [0; MAX_OUTPUT_TOKENS],
        output_len: 0,
        cursor: 0,
        grammar: 0,
        draft: None,
        last: LastAction::Finish,
        generation: RequestGeneration::new(session.generation.value()),
        submission: SubmissionId::new(0),
    };
    Ok(Transition { next, effects })
}

fn evict(session: &Session) -> Result<Transition, DomainError> {
    if !session.cached() {
        return Err(DomainError::NoSnapshot);
    }
    if session.borrowed() {
        return Err(DomainError::SnapshotBorrowed);
    }
    let mut effects = Effects::new();
    effects.push(Effect::EvictSnapshot)?;
    let next = Session {
        phase: carry_phase(session.phase()),
        cached: false,
        lease: session.lease().carry(),
        in_flight: session.in_flight(),
        output: session.output,
        output_len: session.output_len(),
        cursor: session.cursor(),
        grammar: session.grammar(),
        draft: carry_draft(&session.draft),
        last: LastAction::Evict,
        generation: RequestGeneration::new(session.generation.value()),
        submission: SubmissionId::new(session.submission.value()),
    };
    Ok(Transition { next, effects })
}

fn carry_phase(phase: &Phase) -> Phase {
    match phase {
        Phase::Idle => Phase::Idle,
        Phase::Ready => Phase::Ready,
        Phase::Checking => Phase::Checking,
        Phase::Draining => Phase::Draining,
    }
}

fn carry_draft(draft: &Option<TokenId>) -> Option<TokenId> {
    draft
        .as_ref()
        .map(|token| TokenId::from_validated(token.value()))
}

#[cfg(test)]
mod tests {
    use super::{DomainError, Effect, Effects};

    #[test]
    fn effects_are_bounded_to_four() {
        let mut effects = Effects::new();
        for _ in 0..4 {
            effects.push(Effect::StopPublication).expect("effect fits");
        }
        assert_eq!(effects.len(), 4);
        assert_eq!(
            effects.push(Effect::StopPublication),
            Err(DomainError::EffectOverflow)
        );
        assert_eq!(effects.len(), 4);
        assert_eq!(effects.iter().count(), 4);
    }
}
