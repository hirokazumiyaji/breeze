//! Shared hybrid prefix checkpoints in a token radix tree.

use alloc::vec::Vec;

use crate::Checkpoint;

/// Token identifier used by the radix tree.
pub type TokenId = u32;
/// Checkpoints are published only at complete 512-token boundaries.
pub const CHECKPOINT_BOUNDARY: usize = 512;
/// Initially keep at most four complete snapshots.
pub const MAX_SNAPSHOTS: usize = 4;

/// Identity and policy key for a prompt cache entry. Prefix sharing compares
/// the stored token IDs after matching this key; no prompt hash is included.
#[derive(Debug, PartialEq, Eq)]
pub struct CacheKey {
    pub model_hash: u64,
    pub tokenizer_hash: u64,
    pub weights_hash: u64,
    pub kv_encoding: u8,
    pub numerical_policy: u64,
    pub positional_settings: u64,
    pub draft_mode: u8,
}

/// Complete snapshot being published with its exact token prefix.
pub struct PrefixCheckpoint {
    pub tokens: Vec<TokenId>,
    pub checkpoint: Checkpoint,
    pub projected_logits: Option<Vec<f32>>,
    pub page_count: u32,
    pub page_bytes: u64,
}

impl PrefixCheckpoint {
    pub fn new(tokens: Vec<TokenId>, checkpoint: Checkpoint) -> Self {
        Self {
            tokens,
            checkpoint,
            projected_logits: None,
            page_count: 0,
            page_bytes: 0,
        }
    }

    pub fn with_pages(mut self, page_count: u32, page_bytes: u64) -> Self {
        self.page_count = page_count;
        self.page_bytes = page_bytes;
        self
    }

    pub fn with_projected_logits(mut self, logits: Vec<f32>) -> Self {
        self.projected_logits = Some(logits);
        self
    }
}

/// A pinned lease to the longest complete matching checkpoint.
#[must_use = "release the lease to unpin its snapshot"]
pub struct Lease {
    pub tokens: usize,
    pub exact: bool,
    snapshot: usize,
    generation: u64,
}

/// Cache failure.
#[derive(Debug, PartialEq, Eq)]
pub enum RadixError {
    InvalidTokens,
    AllPinned,
    AlreadyPinned,
}

impl core::fmt::Display for RadixError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(match self {
            Self::InvalidTokens => "checkpoint tokens must end on a complete 512-token boundary",
            Self::AllPinned => "all cached snapshots are pinned",
            Self::AlreadyPinned => "snapshot is still pinned",
        })
    }
}

impl core::error::Error for RadixError {}

struct Node {
    edge: Vec<TokenId>,
    parent: Option<usize>,
    children: Vec<usize>,
    checkpoints: Vec<usize>,
    depth: usize,
}

struct Snapshot {
    key: CacheKey,
    checkpoint: Checkpoint,
    projected_logits: Option<Vec<f32>>,
    node: usize,
    generation: u64,
    page_count: u32,
    page_bytes: u64,
    pins: u32,
    last_used: u64,
}

/// Token radix tree holding at most four shared full snapshots.
pub struct RadixCache {
    nodes: Vec<Option<Node>>,
    snapshots: Vec<Option<Snapshot>>,
    free_nodes: Vec<usize>,
    free_snapshots: Vec<usize>,
    live_snapshots: usize,
    next_generation: u64,
    clock: u64,
}

impl RadixCache {
    pub fn new() -> Self {
        Self {
            nodes: Vec::from([Some(Node {
                edge: Vec::new(),
                parent: None,
                children: Vec::new(),
                checkpoints: Vec::new(),
                depth: 0,
            })]),
            snapshots: Vec::new(),
            free_nodes: Vec::new(),
            free_snapshots: Vec::new(),
            live_snapshots: 0,
            next_generation: 1,
            clock: 0,
        }
    }

    fn allocate_node(&mut self, node: Node) -> usize {
        if let Some(index) = self.free_nodes.pop() {
            self.nodes[index] = Some(node);
            index
        } else {
            let index = self.nodes.len();
            self.nodes.push(Some(node));
            index
        }
    }

    fn allocate_snapshot(&mut self, snapshot: Snapshot) -> usize {
        if let Some(index) = self.free_snapshots.pop() {
            self.snapshots[index] = Some(snapshot);
            self.live_snapshots += 1;
            index
        } else {
            let index = self.snapshots.len();
            self.snapshots.push(Some(snapshot));
            self.live_snapshots += 1;
            index
        }
    }

    fn node(&self, index: usize) -> Option<&Node> {
        self.nodes.get(index).and_then(|node| node.as_ref())
    }

    fn node_mut(&mut self, index: usize) -> Option<&mut Node> {
        self.nodes.get_mut(index).and_then(|node| node.as_mut())
    }

    fn snapshot(&self, index: usize) -> Option<&Snapshot> {
        self.snapshots
            .get(index)
            .and_then(|snapshot| snapshot.as_ref())
    }

    fn snapshot_mut(&mut self, index: usize) -> Option<&mut Snapshot> {
        self.snapshots
            .get_mut(index)
            .and_then(|snapshot| snapshot.as_mut())
    }

    fn active_snapshots(&self) -> usize {
        self.live_snapshots
    }

    pub fn snapshot_count(&self) -> usize {
        self.active_snapshots()
    }

    /// Number of token nodes, excluding the empty root.
    pub fn node_count(&self) -> usize {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(index, slot)| *index != 0 && slot.is_some())
            .count()
    }

    pub fn snapshot_bytes_total(&self) -> usize {
        let mut total = 0;
        for snapshot in self.snapshots.iter().flatten() {
            total += snapshot.checkpoint.bytes().len();
        }
        total
    }

    /// Page-chain metadata recorded by publishers for active snapshots.
    pub fn snapshot_page_bytes(&self) -> u64 {
        let mut total = 0_u64;
        for snapshot in self.snapshots.iter().flatten() {
            total = total.saturating_add(snapshot.page_bytes);
        }
        total
    }

    pub fn snapshot_page_count(&self) -> u64 {
        let mut total = 0_u64;
        for snapshot in self.snapshots.iter().flatten() {
            total = total.saturating_add(u64::from(snapshot.page_count));
        }
        total
    }

    fn find_path_node(&self, tokens: &[TokenId]) -> Option<usize> {
        let mut current = 0;
        let mut offset = 0;
        loop {
            if offset == tokens.len() {
                return Some(current);
            }
            let node = self.node(current)?;
            let mut next = None;
            for &child in &node.children {
                if let Some(child_node) = self.node(child) {
                    if child_node.edge.first() == Some(&tokens[offset]) {
                        next = Some(child);
                        break;
                    }
                }
            }
            let child = next?;
            let child_node = self.node(child)?;
            if offset + child_node.edge.len() > tokens.len() {
                return None;
            }
            for index in 0..child_node.edge.len() {
                if child_node.edge[index] != tokens[offset + index] {
                    return None;
                }
            }
            offset += child_node.edge.len();
            current = child;
        }
    }

    fn insert_path(&mut self, tokens: &[TokenId]) -> usize {
        let mut current = 0;
        let mut offset = 0;
        loop {
            if offset == tokens.len() {
                return current;
            }
            let mut found = None;
            if let Some(node) = self.node(current) {
                for &child in &node.children {
                    if let Some(child_node) = self.node(child) {
                        if child_node.edge.first() == Some(&tokens[offset]) {
                            found = Some(child);
                            break;
                        }
                    }
                }
            }
            let Some(child) = found else {
                let mut edge = Vec::with_capacity(tokens.len() - offset);
                edge.extend_from_slice(&tokens[offset..]);
                let depth = self.node(current).map(|node| node.depth).unwrap_or(0) + edge.len();
                let index = self.allocate_node(Node {
                    edge,
                    parent: Some(current),
                    children: Vec::new(),
                    checkpoints: Vec::new(),
                    depth,
                });
                if let Some(node) = self.node_mut(current) {
                    node.children.push(index);
                }
                return index;
            };
            let child_edge_len = self.node(child).map(|node| node.edge.len()).unwrap_or(0);
            let mut common = 0;
            while common < child_edge_len
                && offset + common < tokens.len()
                && self
                    .node(child)
                    .and_then(|node| node.edge.get(common).copied())
                    == Some(tokens[offset + common])
            {
                common += 1;
            }
            if common == child_edge_len {
                offset += common;
                current = child;
                continue;
            }
            let parent_depth = self.node(current).map(|node| node.depth).unwrap_or(0);
            let mid_depth = parent_depth + common;
            let prefix = match self.node_mut(child) {
                Some(node) => {
                    let mut prefix = core::mem::take(&mut node.edge);
                    let suffix = prefix.split_off(common);
                    node.edge = suffix;
                    node.parent = None;
                    prefix
                }
                None => return current,
            };
            let suffix_len = self.node(child).map(|node| node.edge.len()).unwrap_or(0);
            let mid_index = self.allocate_node(Node {
                edge: prefix,
                parent: Some(current),
                children: Vec::from([child]),
                checkpoints: Vec::new(),
                depth: mid_depth,
            });
            if let Some(node) = self.node_mut(child) {
                node.parent = Some(mid_index);
                node.depth = mid_depth + suffix_len;
            }
            if let Some(node) = self.node_mut(current) {
                for slot in &mut node.children {
                    if *slot == child {
                        *slot = mid_index;
                        break;
                    }
                }
            }
            offset += common;
            current = mid_index;
        }
    }

    /// Look up the longest complete matching checkpoint and pin its snapshot.
    pub fn lookup(&mut self, key: &CacheKey, tokens: &[TokenId]) -> Option<Lease> {
        if tokens.is_empty() {
            return None;
        }
        self.clock = self.clock.saturating_add(1);
        let mut current = 0;
        let mut offset = 0;
        let mut best: Option<(usize, usize)> = None;
        loop {
            let node = self.node(current)?;
            for &snapshot_index in &node.checkpoints {
                if let Some(snapshot) = self.snapshot(snapshot_index) {
                    if snapshot.key == *key {
                        best = Some((snapshot_index, node.depth));
                        break;
                    }
                }
            }
            if offset == tokens.len() {
                break;
            }
            let mut next = None;
            for &child in &node.children {
                if let Some(child_node) = self.node(child) {
                    if child_node.edge.first() == Some(&tokens[offset]) {
                        next = Some(child);
                        break;
                    }
                }
            }
            let Some(child) = next else {
                break;
            };
            let Some(child_node) = self.node(child) else {
                break;
            };
            let edge_len = child_node.edge.len();
            if offset + edge_len > tokens.len() {
                break;
            }
            let mut matches = true;
            for index in 0..edge_len {
                if child_node.edge[index] != tokens[offset + index] {
                    matches = false;
                    break;
                }
            }
            if !matches {
                break;
            }
            offset += edge_len;
            current = child;
        }
        let (snapshot_index, depth) = best?;
        let clock = self.clock;
        let snapshot = self.snapshot_mut(snapshot_index)?;
        snapshot.pins = snapshot.pins.checked_add(1)?;
        snapshot.last_used = clock;
        let generation = snapshot.generation;
        Some(Lease {
            tokens: depth,
            exact: depth == tokens.len(),
            snapshot: snapshot_index,
            generation,
        })
    }

    /// Publish one complete checkpoint; evicts LRU unpinned snapshots first.
    pub fn publish(
        &mut self,
        key: CacheKey,
        checkpoint: PrefixCheckpoint,
    ) -> Result<(), RadixError> {
        if checkpoint.tokens.is_empty()
            || checkpoint.tokens.len() % CHECKPOINT_BOUNDARY != 0
            || checkpoint.checkpoint.bytes().is_empty()
        {
            return Err(RadixError::InvalidTokens);
        }
        self.clock = self.clock.saturating_add(1);
        let existing = self
            .find_path_node(&checkpoint.tokens)
            .and_then(|node| self.node(node))
            .into_iter()
            .flat_map(|node| node.checkpoints.iter().copied())
            .find(|index| {
                self.snapshot(*index)
                    .is_some_and(|snapshot| snapshot.key == key)
            });
        if let Some(index) = existing {
            if self
                .snapshot(index)
                .is_some_and(|snapshot| snapshot.pins > 0)
            {
                return Err(RadixError::AlreadyPinned);
            }
            self.remove_snapshot(index);
        }
        while self.active_snapshots() >= MAX_SNAPSHOTS {
            if !self.evict_one() {
                return Err(RadixError::AllPinned);
            }
        }
        let node = self.insert_path(&checkpoint.tokens);
        let generation = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1);
        let index = self.allocate_snapshot(Snapshot {
            key,
            checkpoint: checkpoint.checkpoint,
            projected_logits: checkpoint.projected_logits,
            node,
            generation,
            page_count: checkpoint.page_count,
            page_bytes: checkpoint.page_bytes,
            pins: 0,
            last_used: self.clock,
        });
        if let Some(node) = self.node_mut(node) {
            node.checkpoints.push(index);
        }
        Ok(())
    }

    /// Borrow the pinned model checkpoint for a lease.
    pub fn lease_checkpoint(&self, lease: &Lease) -> Option<&Checkpoint> {
        let snapshot = self.snapshot(lease.snapshot)?;
        if snapshot.generation != lease.generation {
            return None;
        }
        Some(&snapshot.checkpoint)
    }

    /// Projected logits for an exact hit, without replaying the last token.
    pub fn lease_logits(&self, lease: &Lease) -> Option<&[f32]> {
        if !lease.exact {
            return None;
        }
        let snapshot = self.snapshot(lease.snapshot)?;
        if snapshot.generation != lease.generation {
            return None;
        }
        snapshot.projected_logits.as_deref()
    }

    pub fn release(&mut self, lease: Lease) {
        if let Some(snapshot) = self.snapshot_mut(lease.snapshot) {
            if snapshot.generation == lease.generation && snapshot.pins > 0 {
                snapshot.pins -= 1;
            }
        }
    }

    fn merge_single_child(&mut self, mut node: usize) {
        loop {
            if node == 0 {
                break;
            }
            let (parent, child) = match self.node(node) {
                Some(node_ref) => {
                    if !node_ref.checkpoints.is_empty() || node_ref.children.len() != 1 {
                        break;
                    }
                    (node_ref.parent, node_ref.children[0])
                }
                None => break,
            };
            let node_edge = match self.node_mut(node) {
                Some(node_ref) => core::mem::take(&mut node_ref.edge),
                None => break,
            };
            if let Some(child_node) = self.node_mut(child) {
                let previous = core::mem::take(&mut child_node.edge);
                let mut merged = Vec::with_capacity(node_edge.len() + previous.len());
                merged.extend_from_slice(&node_edge);
                merged.extend_from_slice(&previous);
                child_node.edge = merged;
                child_node.parent = parent;
            }
            if let Some(parent_index) = parent {
                if let Some(parent_node) = self.node_mut(parent_index) {
                    for slot in &mut parent_node.children {
                        if *slot == node {
                            *slot = child;
                            break;
                        }
                    }
                }
            }
            self.nodes[node] = None;
            self.free_nodes.push(node);
            node = parent.unwrap_or(0);
        }
    }

    fn remove_snapshot(&mut self, index: usize) {
        let owner = match self.snapshots.get_mut(index) {
            Some(slot) => slot.take().map(|snapshot| snapshot.node),
            None => None,
        };
        let Some(mut node) = owner else {
            return;
        };
        self.live_snapshots = self.live_snapshots.saturating_sub(1);
        self.free_snapshots.push(index);
        if let Some(node_ref) = self.node_mut(node) {
            node_ref
                .checkpoints
                .retain(|checkpoint| *checkpoint != index);
        }
        loop {
            if node == 0 {
                break;
            }
            let (parent, empty) = match self.node(node) {
                Some(node_ref) => (
                    node_ref.parent,
                    node_ref.checkpoints.is_empty() && node_ref.children.is_empty(),
                ),
                None => break,
            };
            if !empty {
                break;
            }
            self.nodes[node] = None;
            self.free_nodes.push(node);
            if let Some(parent_index) = parent {
                if let Some(parent_node) = self.node_mut(parent_index) {
                    parent_node.children.retain(|child| *child != node);
                }
                node = parent_index;
            } else {
                break;
            }
        }
        if node != 0 {
            self.merge_single_child(node);
        }
    }

    /// Evict the least recently used unpinned snapshot.
    pub fn evict_one(&mut self) -> bool {
        let mut candidate: Option<(usize, u64)> = None;
        for (index, snapshot) in self.snapshots.iter().enumerate() {
            let Some(snapshot) = snapshot else {
                continue;
            };
            if snapshot.pins > 0 {
                continue;
            }
            if candidate.is_none_or(|(_, best)| snapshot.last_used < best) {
                candidate = Some((index, snapshot.last_used));
            }
        }
        let Some((index, _)) = candidate else {
            return false;
        };
        self.remove_snapshot(index);
        true
    }
}

impl Default for RadixCache {
    fn default() -> Self {
        Self::new()
    }
}
