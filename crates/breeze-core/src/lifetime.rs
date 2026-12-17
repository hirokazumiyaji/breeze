//! Scratch-buffer lifetime planning with stable first-fit arena placement.

use core::error::Error;
use core::fmt;

use crate::budget::Bytes;

/// Maximum number of intervals one plan can hold without allocation.
pub const MAX_INTERVALS: usize = 128;

/// Failure from interval validation or arena planning.
#[derive(Debug, PartialEq, Eq)]
pub enum ArenaError {
    InvalidInterval,
    InvalidAlignment,
    DuplicateId,
    TooManyIntervals,
    CapacityExceeded,
    Overflow,
}

impl fmt::Display for ArenaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidInterval => "interval must have size > 0 and first_use <= last_use",
            Self::InvalidAlignment => "interval alignment must be positive",
            Self::DuplicateId => "interval IDs must be unique",
            Self::TooManyIntervals => "too many intervals for a bounded arena plan",
            Self::CapacityExceeded => "arena layout exceeds the requested capacity",
            Self::Overflow => "arena layout arithmetic overflowed",
        })
    }
}

impl Error for ArenaError {}

/// One scratch buffer lifetime. Uses are inclusive positions in an encoder use
/// sequence; two intervals are live together when their inclusive ranges overlap.
#[derive(Debug, PartialEq, Eq)]
pub struct Interval {
    id: u64,
    first_use: u64,
    last_use: u64,
    size: u64,
    alignment: u64,
}

impl Interval {
    /// Validate and construct an interval with non-zero size and alignment.
    pub fn new(
        id: u64,
        first_use: u64,
        last_use: u64,
        size: Bytes,
        alignment: Bytes,
    ) -> Result<Self, ArenaError> {
        if size.as_u64() == 0 || first_use > last_use {
            return Err(ArenaError::InvalidInterval);
        }
        if alignment.as_u64() == 0 {
            return Err(ArenaError::InvalidAlignment);
        }
        Ok(Self {
            id,
            first_use,
            last_use,
            size: size.as_u64(),
            alignment: alignment.as_u64(),
        })
    }

    pub const fn id(&self) -> u64 {
        self.id
    }

    pub const fn first_use(&self) -> u64 {
        self.first_use
    }

    pub const fn last_use(&self) -> u64 {
        self.last_use
    }

    pub const fn size(&self) -> Bytes {
        Bytes::new(self.size)
    }

    pub const fn alignment(&self) -> Bytes {
        Bytes::new(self.alignment)
    }

    fn live_with(&self, other: &Self) -> bool {
        self.first_use <= other.last_use && other.first_use <= self.last_use
    }
}

/// One planned placement, returned by value for inspection.
#[derive(Debug, PartialEq, Eq)]
pub struct Placement {
    id: u64,
    first_use: u64,
    last_use: u64,
    offset: u64,
    size: u64,
    alignment: u64,
}

impl Placement {
    pub const fn id(&self) -> u64 {
        self.id
    }

    pub const fn first_use(&self) -> u64 {
        self.first_use
    }

    pub const fn last_use(&self) -> u64 {
        self.last_use
    }

    pub const fn offset(&self) -> Bytes {
        Bytes::new(self.offset)
    }

    pub const fn size(&self) -> Bytes {
        Bytes::new(self.size)
    }

    pub const fn alignment(&self) -> Bytes {
        Bytes::new(self.alignment)
    }

    pub fn end(&self) -> Option<Bytes> {
        self.offset.checked_add(self.size).map(Bytes::new)
    }

    fn overlaps(&self, other: &Self) -> bool {
        if self.size == 0 || other.size == 0 {
            return false;
        }
        let Some(self_end) = self.offset.checked_add(self.size) else {
            return true;
        };
        let Some(other_end) = other.offset.checked_add(other.size) else {
            return true;
        };
        self.offset < other_end && other.offset < self_end
    }
}

/// Fixed-capacity arena plan produced by [`layout`].
#[derive(Debug, PartialEq, Eq)]
pub struct ArenaPlan {
    len: usize,
    total: u64,
    ids: [u64; MAX_INTERVALS],
    first_uses: [u64; MAX_INTERVALS],
    last_uses: [u64; MAX_INTERVALS],
    offsets: [u64; MAX_INTERVALS],
    sizes: [u64; MAX_INTERVALS],
    alignments: [u64; MAX_INTERVALS],
}

impl ArenaPlan {
    /// Number of placed intervals.
    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Highest placed end offset, including alignment padding.
    pub const fn total_bytes(&self) -> Bytes {
        Bytes::new(self.total)
    }

    /// Interval ID at sorted placement index (sorted by first use then ID).
    pub fn id(&self, index: usize) -> Option<u64> {
        if index < self.len {
            Some(self.ids[index])
        } else {
            None
        }
    }

    /// Placement index for an interval ID.
    pub fn index_of(&self, id: u64) -> Option<usize> {
        let mut index = 0;
        while index < self.len {
            if self.ids[index] == id {
                return Some(index);
            }
            index += 1;
        }
        None
    }

    fn placement_at(&self, index: usize) -> Option<Placement> {
        if index >= self.len {
            return None;
        }
        Some(Placement {
            id: self.ids[index],
            first_use: self.first_uses[index],
            last_use: self.last_uses[index],
            offset: self.offsets[index],
            size: self.sizes[index],
            alignment: self.alignments[index],
        })
    }

    /// Return one placement by interval ID.
    pub fn placement(&self, id: u64) -> Option<Placement> {
        let index = self.index_of(id)?;
        self.placement_at(index)
    }

    pub fn offset(&self, id: u64) -> Option<Bytes> {
        self.placement(id).map(|placement| placement.offset())
    }

    pub fn size(&self, id: u64) -> Option<Bytes> {
        self.placement(id).map(|placement| placement.size())
    }

    pub fn alignment(&self, id: u64) -> Option<Bytes> {
        self.placement(id).map(|placement| placement.alignment())
    }

    pub fn first_use(&self, id: u64) -> Option<u64> {
        self.placement(id).map(|placement| placement.first_use())
    }

    pub fn last_use(&self, id: u64) -> Option<u64> {
        self.placement(id).map(|placement| placement.last_use())
    }

    pub fn range(&self, id: u64) -> Option<(Bytes, Bytes)> {
        self.placement(id)
            .map(|placement| (placement.offset(), placement.size()))
    }
}

fn round_up(offset: u64, alignment: u64) -> Result<u64, ArenaError> {
    if alignment == 0 {
        return Err(ArenaError::InvalidAlignment);
    }
    let remainder = offset % alignment;
    if remainder == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - remainder)
            .ok_or(ArenaError::Overflow)
    }
}

/// Plan stable first-fit placements for all intervals within `capacity`.
///
/// Intervals are ordered by `(first_use, id)`. A placement starts at the lowest
/// aligned offset that does not overlap any already placed interval whose
/// inclusive lifetime overlaps it. Intervals with disjoint lifetimes may alias.
pub fn layout(intervals: &[Interval], capacity: Bytes) -> Result<ArenaPlan, ArenaError> {
    if intervals.len() > MAX_INTERVALS {
        return Err(ArenaError::TooManyIntervals);
    }
    let mut order = [0_usize; MAX_INTERVALS];
    let mut index = 0;
    while index < intervals.len() {
        order[index] = index;
        index += 1;
    }
    // Stable insertion sort by first use then stable ID.
    let mut cursor = 1;
    while cursor < intervals.len() {
        let mut position = cursor;
        while position > 0 {
            let left = &intervals[order[position - 1]];
            let right = &intervals[order[position]];
            if (right.first_use, right.id) < (left.first_use, left.id) {
                order.swap(position - 1, position);
                position -= 1;
            } else {
                break;
            }
        }
        cursor += 1;
    }
    let mut plan = ArenaPlan {
        len: 0,
        total: 0,
        ids: [0; MAX_INTERVALS],
        first_uses: [0; MAX_INTERVALS],
        last_uses: [0; MAX_INTERVALS],
        offsets: [0; MAX_INTERVALS],
        sizes: [0; MAX_INTERVALS],
        alignments: [0; MAX_INTERVALS],
    };
    let mut placed = 0;
    while placed < intervals.len() {
        let interval = &intervals[order[placed]];
        // Validate unique IDs across already placed intervals.
        let mut seen = 0;
        while seen < placed {
            if plan.ids[seen] == interval.id {
                return Err(ArenaError::DuplicateId);
            }
            seen += 1;
        }
        let mut offset = 0_u64;
        loop {
            offset
                .checked_add(interval.size)
                .ok_or(ArenaError::Overflow)?;
            let mut conflict_end: Option<u64> = None;
            let candidate = Placement {
                id: interval.id,
                first_use: interval.first_use,
                last_use: interval.last_use,
                offset,
                size: interval.size,
                alignment: interval.alignment,
            };
            let mut other = 0;
            while other < placed {
                let existing = plan.placement_at(other).ok_or(ArenaError::Overflow)?;
                let live = interval.first_use <= existing.last_use
                    && existing.first_use <= interval.last_use;
                if live && candidate.overlaps(&existing) {
                    let existing_end = existing
                        .offset
                        .checked_add(existing.size)
                        .ok_or(ArenaError::Overflow)?;
                    conflict_end = Some(match conflict_end {
                        Some(current) => current.max(existing_end),
                        None => existing_end,
                    });
                }
                other += 1;
            }
            match conflict_end {
                Some(next_offset) => {
                    offset = round_up(next_offset, interval.alignment)?;
                }
                None => {
                    let end = offset
                        .checked_add(interval.size)
                        .ok_or(ArenaError::Overflow)?;
                    if end > capacity.as_u64() {
                        return Err(ArenaError::CapacityExceeded);
                    }
                    plan.ids[placed] = interval.id;
                    plan.first_uses[placed] = interval.first_use;
                    plan.last_uses[placed] = interval.last_use;
                    plan.offsets[placed] = offset;
                    plan.sizes[placed] = interval.size;
                    plan.alignments[placed] = interval.alignment;
                    plan.len = placed + 1;
                    plan.total = plan.total.max(end);
                    break;
                }
            }
        }
        placed += 1;
    }
    Ok(plan)
}

/// Verify that every pair of intervals with overlapping lifetimes is disjoint
/// in the plan. Each pair is checked independently; missing placements or
/// mismatched plan metadata fail the check.
pub fn disjoint_while_live(intervals: &[Interval], plan: &ArenaPlan) -> bool {
    if intervals.len() != plan.len() || intervals.len() > MAX_INTERVALS {
        return false;
    }
    let mut left = 0;
    while left < intervals.len() {
        let first = &intervals[left];
        let Some(first_placement) = plan.placement(first.id) else {
            return false;
        };
        if first_placement.first_use != first.first_use
            || first_placement.last_use != first.last_use
            || first_placement.size != first.size
            || first_placement.alignment != first.alignment
        {
            return false;
        }
        if first_placement
            .offset
            .checked_add(first_placement.size)
            .is_none()
        {
            return false;
        }
        let mut right = left + 1;
        while right < intervals.len() {
            let second = &intervals[right];
            if !first.live_with(second) {
                right += 1;
                continue;
            }
            let Some(second_placement) = plan.placement(second.id) else {
                return false;
            };
            if second_placement.first_use != second.first_use
                || second_placement.last_use != second.last_use
                || second_placement.size != second.size
                || second_placement.alignment != second.alignment
            {
                return false;
            }
            let Some(second_end) = second_placement.offset.checked_add(second_placement.size)
            else {
                return false;
            };
            let Some(first_end) = first_placement.offset.checked_add(first_placement.size) else {
                return false;
            };
            if first_placement.offset < second_end && second_placement.offset < first_end {
                return false;
            }
            right += 1;
        }
        left += 1;
    }
    true
}
