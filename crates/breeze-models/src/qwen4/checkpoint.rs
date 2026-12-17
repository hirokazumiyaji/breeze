//! Full hybrid prefix checkpoint capture, restore and exact-hit projection.

use alloc::vec::Vec;

use crate::radix::{Lease, PrefixCheckpoint, RadixCache};
use crate::{Logits, Model, ModelError};

/// Capture a complete checkpoint at a 512-token boundary with optional exact
/// logits projection and page-chain accounting.
pub fn capture_prefix<M: Model>(
    model: &mut M,
    state: &M::State,
    tokens: &[u32],
    projected_logits: Option<&Logits>,
    page_count: u32,
    page_bytes: u64,
) -> Result<PrefixCheckpoint, ModelError> {
    if tokens.is_empty() || tokens.len() % crate::radix::CHECKPOINT_BOUNDARY != 0 {
        return Err(ModelError::InvalidInput);
    }
    let checkpoint = model.checkpoint(state)?;
    let mut tokens_copy = Vec::with_capacity(tokens.len());
    tokens_copy.extend_from_slice(tokens);
    let mut prefix =
        PrefixCheckpoint::new(tokens_copy, checkpoint).with_pages(page_count, page_bytes);
    if let Some(logits) = projected_logits {
        let mut values = Vec::with_capacity(logits.values().len());
        values.extend_from_slice(logits.values());
        prefix = prefix.with_projected_logits(values);
    }
    Ok(prefix)
}

/// Restore the full hybrid state captured by a lease.
pub fn restore_prefix<M: Model>(
    model: &mut M,
    cache: &RadixCache,
    lease: &Lease,
) -> Result<M::State, ModelError> {
    let checkpoint = cache
        .lease_checkpoint(lease)
        .ok_or(ModelError::InvalidCheckpoint)?;
    model.restore(checkpoint)
}

/// Project stored logits on an exact hit without replaying the last token.
pub fn project_exact<'a>(cache: &'a RadixCache, lease: &Lease) -> Result<&'a [f32], ModelError> {
    if !lease.exact {
        return Err(ModelError::InvalidInput);
    }
    cache
        .lease_logits(lease)
        .ok_or(ModelError::InvalidCheckpoint)
}
