use breeze_models::qwen4::checkpoint::{capture_prefix, project_exact, restore_prefix};
use breeze_models::radix::{
    CHECKPOINT_BOUNDARY, CacheKey, Lease, MAX_SNAPSHOTS, PrefixCheckpoint, RadixCache, RadixError,
};
use breeze_models::{Checkpoint, Logits, Model, ModelError};

struct CursorState {
    cursor: usize,
}

struct CursorModel {
    calls: usize,
}

impl Model for CursorModel {
    type State = CursorState;

    fn start(&mut self) -> Result<Self::State, ModelError> {
        Ok(CursorState { cursor: 0 })
    }

    fn advance(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<Logits, ModelError> {
        self.calls += 1;
        state.cursor += ids.len();
        let values = vec![state.cursor as f32, ids.last().copied().unwrap_or(0) as f32];
        Ok(Logits::new(values))
    }

    fn checkpoint(&mut self, state: &Self::State) -> Result<Checkpoint, ModelError> {
        let mut bytes = Vec::with_capacity(20);
        bytes.extend_from_slice(b"CUR1");
        bytes.extend_from_slice(&(state.cursor as u64).to_le_bytes());
        bytes.extend_from_slice(&(state.cursor as u32).to_le_bytes());
        bytes.extend_from_slice(&(self.calls as u32).to_le_bytes());
        Ok(Checkpoint::new(bytes))
    }

    fn restore(&mut self, snapshot: &Checkpoint) -> Result<Self::State, ModelError> {
        let bytes = snapshot.bytes();
        if bytes.len() != 20 || &bytes[..4] != b"CUR1" {
            return Err(ModelError::InvalidCheckpoint);
        }
        let mut cursor = [0_u8; 8];
        cursor.copy_from_slice(&bytes[4..12]);
        let cursor = usize::try_from(u64::from_le_bytes(cursor))
            .map_err(|_| ModelError::InvalidCheckpoint)?;
        let mut calls = [0_u8; 4];
        calls.copy_from_slice(&bytes[16..20]);
        self.calls = u32::from_le_bytes(calls) as usize;
        Ok(CursorState { cursor })
    }

    fn context_limit(&self) -> usize {
        4096
    }
}

fn key(model: u64, tokenizer: u64) -> CacheKey {
    CacheKey {
        model_hash: model,
        tokenizer_hash: tokenizer,
        weights_hash: 2,
        kv_encoding: 0,
        numerical_policy: 3,
        positional_settings: 4,
        draft_mode: 0,
    }
}

fn tokens(prefix: u32, len: usize) -> Vec<u32> {
    let mut values = Vec::with_capacity(len);
    for index in 0..len {
        values.push(prefix + index as u32);
    }
    values
}

fn advance_prompt(model: &mut CursorModel, prompt: &[u32]) -> CursorState {
    let mut state = model.start().expect("start");
    for token in prompt {
        model.advance(&mut state, &[*token]).expect("advance");
    }
    state
}

struct WarmRun {
    tokens: usize,
    logits: Vec<f32>,
}

fn cold(model: &mut CursorModel, prompt: &[u32]) -> WarmRun {
    let mut state = model.start().expect("start");
    let mut logits = Vec::new();
    for token in prompt {
        logits = {
            let next = model.advance(&mut state, &[*token]).expect("advance");
            let mut values = Vec::with_capacity(next.values().len());
            values.extend_from_slice(next.values());
            values
        };
    }
    WarmRun {
        tokens: state.cursor,
        logits,
    }
}

fn warm(cache: &mut RadixCache, model: &mut CursorModel, prompt: &[u32]) -> Option<WarmRun> {
    let lease = cache.lookup(&key(7, 99), prompt)?;
    let state = match restore_prefix(model, cache, &lease) {
        Ok(state) => state,
        Err(_) => {
            cache.release(lease);
            return None;
        }
    };
    let projected = match project_exact(cache, &lease) {
        Ok(values) => {
            let mut out = Vec::new();
            out.extend_from_slice(values);
            out
        }
        Err(_) => Vec::new(),
    };
    let tokens = state.cursor;
    cache.release(lease);
    Some(WarmRun {
        tokens,
        logits: projected,
    })
}

fn projected(values: &[f32]) -> Logits {
    let mut copy = Vec::new();
    copy.extend_from_slice(values);
    Logits::new(copy)
}

#[test]
fn acceptance_warm_and_cold_tokens_match_on_exact_hit() {
    let mut model = CursorModel { calls: 0 };
    let prompt = tokens(0, CHECKPOINT_BOUNDARY);
    let cold_run = cold(&mut model, &prompt);
    let state = advance_prompt(&mut model, &prompt);
    let mut cache = RadixCache::new();
    let logits = projected(&cold_run.logits);
    let prefix =
        capture_prefix(&mut model, &state, &prompt, Some(&logits), 1, 128).expect("capture");
    cache.publish(key(7, 99), prefix).expect("publish");
    let warm_run = warm(&mut cache, &mut model, &prompt).expect("warm exact hit");
    assert_eq!(warm_run.tokens, cold_run.tokens);
    assert_eq!(warm_run.logits, cold_run.logits);
    let before = model.calls;
    let lease = cache.lookup(&key(7, 99), &prompt).expect("exact lease");
    let _ = project_exact(&cache, &lease).expect("exact projection");
    assert_eq!(model.calls, before);
    cache.release(lease);
}

#[test]
fn edges_split_around_511_512_513_and_shared_prefix_is_stored_once() {
    let mut cache = RadixCache::new();
    let mut model = CursorModel { calls: 0 };
    let shared = tokens(0, 512);
    let state_shared = advance_prompt(&mut model, &shared);
    let checkpoint =
        capture_prefix(&mut model, &state_shared, &shared, None, 2, 256).expect("capture shared");
    cache
        .publish(key(1, 1), checkpoint)
        .expect("publish shared");

    let mut longer = tokens(0, 1024);
    for (index, value) in longer.iter_mut().enumerate().skip(512) {
        *value = (1000 + index) as u32;
    }
    let state_longer = advance_prompt(&mut model, &longer);
    let checkpoint = capture_prefix(
        &mut model,
        &state_longer,
        &longer,
        Some(&projected(&[9.0, 8.0])),
        4,
        512,
    )
    .expect("capture longer");
    cache
        .publish(key(2, 2), checkpoint)
        .expect("publish longer");

    assert_eq!(cache.snapshot_count(), 2);
    assert_eq!(cache.snapshot_page_bytes(), 768);
    assert_eq!(cache.snapshot_page_count(), 6);
    assert_eq!(cache.node_count(), 2);

    assert!(cache.lookup(&key(1, 1), &tokens(0, 511)).is_none());
    let exact = cache.lookup(&key(1, 1), &shared).expect("512 exact");
    assert_eq!(exact.tokens, 512);
    assert!(exact.exact);
    let suffix = cache
        .lookup(&key(1, 1), &tokens(0, 513))
        .expect("513 suffix");
    assert_eq!(suffix.tokens, 512);
    assert!(!suffix.exact);
    assert!(project_exact(&cache, &suffix).is_err());
    cache.release(exact);
    cache.release(suffix);

    let longer_lease = cache.lookup(&key(2, 2), &longer).expect("1024 exact");
    assert_eq!(longer_lease.tokens, 1024);
    assert!(longer_lease.exact);
    assert_eq!(
        project_exact(&cache, &longer_lease).expect("projected logits"),
        &[9.0_f32, 8.0]
    );
    cache.release(longer_lease);

    let invalid = advance_prompt(&mut model, &tokens(0, 513));
    assert!(capture_prefix(&mut model, &invalid, &tokens(0, 513), None, 0, 0).is_err());
    let empty = model.start().expect("start");
    let empty_tokens: Vec<u32> = Vec::new();
    assert!(capture_prefix(&mut model, &empty, &empty_tokens, None, 0, 0).is_err());
    let invalid_short = advance_prompt(&mut model, &tokens(0, 511));
    assert!(capture_prefix(&mut model, &invalid_short, &tokens(0, 511), None, 0, 0).is_err());
}

#[test]
fn same_key_different_histories_and_mismatched_settings_do_not_match() {
    let mut cache = RadixCache::new();
    let mut model = CursorModel { calls: 0 };
    let tokens_a = tokens(0, 512);
    let state_a = advance_prompt(&mut model, &tokens_a);
    let p_a = capture_prefix(&mut model, &state_a, &tokens_a, None, 0, 0).expect("capture a");
    cache.publish(key(1, 0xabc), p_a).expect("publish a");

    let tokens_b = tokens(5000, 512);
    let state_b = advance_prompt(&mut model, &tokens_b);
    let p_b = capture_prefix(&mut model, &state_b, &tokens_b, None, 0, 0).expect("capture b");
    cache.publish(key(1, 0xabc), p_b).expect("publish b");
    assert_eq!(cache.snapshot_count(), 2);

    let mut collision = tokens(0, 512);
    collision[511] = 777;
    let lease_a = cache.lookup(&key(1, 0xabc), &tokens_a).expect("lease a");
    let lease_b = cache.lookup(&key(1, 0xabc), &tokens_b).expect("lease b");
    assert_eq!(lease_a.tokens, 512);
    assert_eq!(lease_b.tokens, 512);
    cache.release(lease_a);
    cache.release(lease_b);
    assert!(cache.lookup(&key(1, 0xabc), &collision).is_none());
    assert!(cache.lookup(&key(2, 0xabc), &tokens_a).is_none());
    assert!(cache.lookup(&key(1, 0x123), &tokens_a).is_none());
}

#[test]
fn four_snapshot_limit_evicts_lru_unpinned_and_rejects_all_pinned() {
    let mut cache = RadixCache::new();
    let mut model = CursorModel { calls: 0 };
    let mut tokens_list = Vec::new();
    let mut leases: Vec<Lease> = Vec::new();
    for index in 0..MAX_SNAPSHOTS {
        let prefix = tokens((index * 1024) as u32, 512);
        let state = advance_prompt(&mut model, &prefix);
        let checkpoint = capture_prefix(&mut model, &state, &prefix, None, 1, 64).expect("capture");
        cache
            .publish(key(10 + index as u64, index as u64), checkpoint)
            .expect("publish");
        let lease = cache
            .lookup(&key(10 + index as u64, index as u64), &prefix)
            .expect("lease");
        tokens_list.push(prefix);
        leases.push(lease);
    }
    assert_eq!(cache.snapshot_count(), MAX_SNAPSHOTS);
    let extra = tokens(99_999, 512);
    let state = advance_prompt(&mut model, &extra);
    let checkpoint = capture_prefix(&mut model, &state, &extra, None, 1, 64).expect("capture");
    assert!(matches!(
        cache.publish(key(99, 99), checkpoint),
        Err(RadixError::AllPinned)
    ));

    let first = leases.remove(0);
    cache.release(first);
    let state = advance_prompt(&mut model, &extra);
    let checkpoint = capture_prefix(&mut model, &state, &extra, None, 1, 64).expect("capture");
    cache
        .publish(key(99, 99), checkpoint)
        .expect("evicts LRU unpinned");
    assert_eq!(cache.snapshot_count(), MAX_SNAPSHOTS);
    assert!(cache.lookup(&key(10, 0), &tokens_list[0]).is_none());
    let extra_lease = cache.lookup(&key(99, 99), &extra).expect("extra lease");
    assert_eq!(extra_lease.tokens, 512);
    cache.release(extra_lease);
    for lease in leases {
        cache.release(lease);
    }
}

#[test]
fn released_and_evicted_snapshot_is_no_longer_available() {
    let mut cache = RadixCache::new();
    let mut model = CursorModel { calls: 0 };
    let prompt = tokens(0, 512);
    let state = advance_prompt(&mut model, &prompt);
    let checkpoint = capture_prefix(&mut model, &state, &prompt, Some(&projected(&[1.0])), 0, 0)
        .expect("capture");
    cache.publish(key(5, 5), checkpoint).expect("publish");
    let lease = cache.lookup(&key(5, 5), &prompt).expect("lease");
    assert!(cache.lease_checkpoint(&lease).is_some());
    cache.release(lease);
    assert!(cache.evict_one());
    assert!(cache.lookup(&key(5, 5), &prompt).is_none());
}

#[test]
fn rejected_invalid_publish_keeps_checkpoint_count() {
    let mut cache = RadixCache::new();
    let mut model = CursorModel { calls: 0 };
    let prompt = tokens(0, 512);
    let state = advance_prompt(&mut model, &prompt);
    let checkpoint: PrefixCheckpoint =
        capture_prefix(&mut model, &state, &prompt, None, 0, 0).expect("capture");
    cache.publish(key(1, 1), checkpoint).expect("publish");
    let bad = PrefixCheckpoint::new(tokens(0, 511), Checkpoint::new(Vec::new()));
    assert!(cache.publish(key(1, 1), bad).is_err());
    assert_eq!(cache.snapshot_count(), 1);
}

#[test]
fn republish_and_pruned_parent_eviction_keep_new_snapshot_reachable() {
    let mut cache = RadixCache::new();
    let mut model = CursorModel { calls: 0 };
    let prompt = tokens(0, 512);
    let state = advance_prompt(&mut model, &prompt);
    let first = capture_prefix(&mut model, &state, &prompt, None, 0, 0).expect("capture");
    cache.publish(key(1, 1), first).expect("publish");
    let state = advance_prompt(&mut model, &prompt);
    let second = capture_prefix(&mut model, &state, &prompt, None, 0, 0).expect("capture");
    cache.publish(key(1, 1), second).expect("republish");
    assert_eq!(cache.snapshot_count(), 1);
    let lease = cache.lookup(&key(1, 1), &prompt).expect("republished");
    assert_eq!(lease.tokens, 512);
    cache.release(lease);

    let mut cache = RadixCache::new();
    let a = tokens(0, 1024);
    let b = tokens(5000, 1024);
    let c = tokens(10_000, 512);
    let d = tokens(15_000, 512);
    for (prefix, cache_key) in [
        (&a, key(10, 1)),
        (&b, key(11, 1)),
        (&c, key(12, 1)),
        (&d, key(13, 1)),
    ] {
        let state = advance_prompt(&mut model, prefix);
        let checkpoint = capture_prefix(&mut model, &state, prefix, None, 0, 0).expect("capture");
        cache.publish(cache_key, checkpoint).expect("publish");
    }
    assert_eq!(cache.snapshot_count(), 4);
    // Touch A first, then B/C/D, so A is least recently used. Release every
    // lease so only A's unpinned snapshot can be evicted by the next publish.
    let lease_a = cache.lookup(&key(10, 1), &a).expect("lease a");
    cache.release(lease_a);
    for (prefix, cache_key) in [(&b, key(11, 1)), (&c, key(12, 1)), (&d, key(13, 1))] {
        let lease = cache.lookup(&cache_key, prefix).expect("touch lease");
        cache.release(lease);
    }
    // Publish at the 512 boundary under A's path. This guards against inserting
    // before eviction: with that old order, evicting A's 1024 snapshot would
    // prune the freshly inserted 512 parent and orphan the new snapshot. With
    // eviction first, the path is recreated after pruning.
    let parent = tokens(0, 512);
    let state = advance_prompt(&mut model, &parent);
    let checkpoint = capture_prefix(&mut model, &state, &parent, None, 0, 0).expect("capture");
    cache
        .publish(key(20, 1), checkpoint)
        .expect("publish at pruned parent boundary");
    assert_eq!(cache.snapshot_count(), 4);
    assert!(cache.lookup(&key(10, 1), &a).is_none());
    let lease = cache
        .lookup(&key(20, 1), &parent)
        .expect("new parent snapshot reachable");
    assert_eq!(lease.tokens, 512);
    cache.release(lease);
    for (prefix, cache_key) in [(&b, key(11, 1)), (&c, key(12, 1)), (&d, key(13, 1))] {
        let lease = cache
            .lookup(&cache_key, prefix)
            .expect("remaining snapshot");
        cache.release(lease);
    }
    assert_eq!(cache.node_count(), 4);
}

#[test]
fn failed_publish_does_not_grow_nodes_and_eviction_frees_payload() {
    let mut cache = RadixCache::new();
    let mut model = CursorModel { calls: 0 };
    let mut leases = Vec::new();
    for index in 0..MAX_SNAPSHOTS {
        let prompt = tokens((index * 1000) as u32, 512);
        let state = advance_prompt(&mut model, &prompt);
        let checkpoint = capture_prefix(&mut model, &state, &prompt, None, 0, 0).expect("capture");
        cache
            .publish(key(10 + index as u64, 0), checkpoint)
            .expect("publish");
        let lease = cache
            .lookup(&key(10 + index as u64, 0), &prompt)
            .expect("lease");
        leases.push(lease);
    }
    let before_nodes = cache.node_count();
    let extra = tokens(9000, 512);
    let state = advance_prompt(&mut model, &extra);
    let extra_checkpoint =
        capture_prefix(&mut model, &state, &extra, Some(&projected(&[1.0])), 0, 0)
            .expect("capture");
    assert!(matches!(
        cache.publish(key(99, 0), extra_checkpoint),
        Err(RadixError::AllPinned)
    ));
    assert_eq!(cache.node_count(), before_nodes);
    let first = leases.remove(0);
    cache.release(first);
    let state = advance_prompt(&mut model, &extra);
    let extra_checkpoint =
        capture_prefix(&mut model, &state, &extra, Some(&projected(&[1.0])), 0, 0)
            .expect("capture");
    cache
        .publish(key(99, 0), extra_checkpoint)
        .expect("evict publish");
    assert_eq!(cache.snapshot_count(), MAX_SNAPSHOTS);
    assert_eq!(cache.snapshot_bytes_total(), MAX_SNAPSHOTS * 20);
    for lease in leases {
        cache.release(lease);
    }
}

#[test]
fn evicting_checkpoint_merges_single_child_chain() {
    let mut cache = RadixCache::new();
    let mut model = CursorModel { calls: 0 };
    let prefix = tokens(0, 512);
    let longer = tokens(0, 1024);
    let state = advance_prompt(&mut model, &prefix);
    let short_checkpoint =
        capture_prefix(&mut model, &state, &prefix, None, 0, 0).expect("capture short");
    cache
        .publish(key(1, 1), short_checkpoint)
        .expect("publish short");
    let state = advance_prompt(&mut model, &longer);
    let long_checkpoint =
        capture_prefix(&mut model, &state, &longer, None, 0, 0).expect("capture long");
    cache
        .publish(key(2, 1), long_checkpoint)
        .expect("publish long");
    assert_eq!(cache.node_count(), 2);
    let lease = cache.lookup(&key(1, 1), &prefix).expect("short lease");
    cache.release(lease);
    let lease = cache.lookup(&key(2, 1), &longer).expect("long lease");
    cache.release(lease);
    assert!(cache.evict_one());
    assert_eq!(cache.snapshot_count(), 1);
    assert_eq!(cache.node_count(), 1);
    let lease = cache
        .lookup(&key(2, 1), &longer)
        .expect("long still reachable");
    assert_eq!(lease.tokens, 1024);
    cache.release(lease);
}
