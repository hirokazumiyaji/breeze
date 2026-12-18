//! Explicit MTP configuration and draft fixture validation.
//!
//! Draft weights are inventoried separately from the text oracle. This module
//! currently validates configuration/fixture availability; actual draft-layer
//! execution is blocked on compatible checkpoint draft weights.

use std::fs;

use breeze_models::qwen4::mtp::{MtpConfig, MtpDepth, MtpError};

use crate::json::OrderedJson;
#[cfg(feature = "structured")]
use breeze_models::qwen4::mtp::{Candidate, SpeculativeState, VerifiedBatch};
#[cfg(feature = "structured")]
use breeze_models::{Model, ModelError};

#[derive(Debug, PartialEq, Eq)]
pub enum SpeculateError {
    Io(String),
    Json(String),
    MissingDraft(String),
    Config(MtpError),
}

impl core::fmt::Display for SpeculateError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Io(detail) => write!(formatter, "draft fixture IO failed: {detail}"),
            Self::Json(detail) => write!(formatter, "draft fixture JSON is invalid: {detail}"),
            Self::MissingDraft(detail) => write!(formatter, "MTP draft unavailable: {detail}"),
            Self::Config(error) => write!(formatter, "MTP configuration rejected: {error}"),
        }
    }
}

impl std::error::Error for SpeculateError {}

pub struct DraftFixture {
    pub available: bool,
    pub reason: String,
    pub max_available_depth: u64,
    pub shape_matches: bool,
}

pub fn parse_draft_fixture(text: &str) -> Result<DraftFixture, SpeculateError> {
    let parsed =
        OrderedJson::parse(text).map_err(|error| SpeculateError::Json(error.to_string()))?;
    let ordered_pairs = match parsed {
        OrderedJson::Object(pairs) => pairs,
        _ => {
            return Err(SpeculateError::Json(String::from(
                "fixture must be an object",
            )));
        }
    };
    let field = |name: &str| -> Option<&OrderedJson> {
        ordered_pairs
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
    };
    let schema = match field("schema") {
        Some(OrderedJson::String(value)) => value,
        _ => {
            return Err(SpeculateError::Json(String::from("missing schema")));
        }
    };
    if schema.as_str() != "breeze-draft-v1" {
        return Err(SpeculateError::Json(String::from("unknown schema")));
    }
    let available = match field("available") {
        Some(OrderedJson::Bool(value)) => *value,
        _ => {
            return Err(SpeculateError::Json(String::from("missing available flag")));
        }
    };
    let reason = match field("reason") {
        Some(OrderedJson::String(value)) => String::from(value.as_str()),
        _ => String::from("no reason recorded"),
    };
    let shape_matches = match field("shape_matches") {
        Some(OrderedJson::Bool(value)) => *value,
        _ => false,
    };
    let max_available_depth = match field("max_available_depth") {
        Some(OrderedJson::Number(value)) => value
            .parse::<u64>()
            .map_err(|_| SpeculateError::Json(String::from("max_available_depth is not a u64")))?,
        _ => {
            return Err(SpeculateError::Json(String::from(
                "missing max_available_depth",
            )));
        }
    };
    Ok(DraftFixture {
        available,
        reason,
        max_available_depth,
        shape_matches,
    })
}

pub fn load_draft_fixture(path: &str) -> Result<DraftFixture, SpeculateError> {
    let text = fs::read_to_string(path).map_err(|error| SpeculateError::Io(error.to_string()))?;
    parse_draft_fixture(&text)
}

pub fn resolve_depth(depth: u8, fixture: &DraftFixture) -> Result<MtpDepth, SpeculateError> {
    let draft_present = fixture.available && u64::from(depth) <= fixture.max_available_depth;
    let config = MtpConfig {
        depth,
        draft_present,
        draft_shape_matches: fixture.available && fixture.shape_matches,
    };
    config.validate().map_err(|error| match error {
        MtpError::MissingWeights => {
            SpeculateError::MissingDraft(String::from(fixture.reason.as_str()))
        }
        other => SpeculateError::Config(other),
    })
}

/// Verify one candidate with the current grammar mask and commit the chosen
/// target ID into the grammar.
#[cfg(feature = "structured")]
pub fn verify_constrained_candidate<M: Model>(
    spec: &mut SpeculativeState<M>,
    constraint: &mut crate::grammar::Constraint,
    candidate: u32,
    mask: &crate::grammar::TokenMask,
) -> Result<VerifiedBatch, ModelError> {
    if mask.is_empty() {
        return Err(ModelError::InvalidState);
    }
    let batch = spec.verify_masked(&Candidate::new(candidate), |id| mask.allows(id))?;
    apply_verified_tokens(constraint, batch.ids()).map_err(|_| ModelError::InvalidState)?;
    Ok(batch)
}

/// Consume a grammar-forced token in target state and then in the grammar.
#[cfg(feature = "structured")]
pub fn consume_forced_token<M: Model>(
    spec: &mut SpeculativeState<M>,
    constraint: &mut crate::grammar::Constraint,
    token: u32,
) -> Result<(), ModelError> {
    spec.consume_committed_token(token)?;
    constraint
        .commit(token)
        .map_err(|_| ModelError::InvalidState)
}

/// Commit verified target IDs into a grammar constraint in order.
#[cfg(feature = "structured")]
pub fn apply_verified_tokens(
    constraint: &mut crate::grammar::Constraint,
    ids: &[u32],
) -> Result<(), crate::grammar::ConstraintError> {
    for id in ids {
        constraint.commit(*id)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{DraftFixture, SpeculateError, parse_draft_fixture, resolve_depth};
    use breeze_models::qwen4::mtp::MtpError;

    const DRAFT: &str = include_str!("../../../fixtures/tiny/draft.json");

    #[test]
    fn tiny_draft_fixture_rejects_explicit_mtp_depths_and_allows_disabled() {
        let fixture = parse_draft_fixture(DRAFT).expect("draft fixture");
        assert!(!fixture.available);
        assert!(!fixture.shape_matches);
        assert!(fixture.reason.contains("inventoried separately"));
        assert_eq!(
            resolve_depth(0, &fixture).expect("disabled").name(),
            "disabled"
        );
        assert!(matches!(
            resolve_depth(1, &fixture),
            Err(SpeculateError::MissingDraft(_))
        ));
        assert!(matches!(
            resolve_depth(2, &fixture),
            Err(SpeculateError::MissingDraft(_))
        ));
        assert!(matches!(
            resolve_depth(3, &fixture),
            Err(SpeculateError::Config(MtpError::InvalidDepth))
        ));
        let incompatible = DraftFixture {
            available: true,
            reason: String::from("shape mismatch"),
            max_available_depth: 1,
            shape_matches: false,
        };
        assert!(matches!(
            resolve_depth(1, &incompatible),
            Err(SpeculateError::Config(MtpError::IncompatibleWeights))
        ));
    }
}
