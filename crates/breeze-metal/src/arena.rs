//! Reusable Metal scratch arena backed by one storage buffer.

use std::fmt;

use breeze_core::budget::Bytes;
use breeze_core::lifetime::{ArenaError as PlanError, ArenaPlan};

use crate::MetalError;
use crate::device::{Device, MetalBuffer};

/// Failure from allocating, binding or accessing an arena slice.
#[derive(Debug, PartialEq, Eq)]
pub enum ArenaError {
    Plan(PlanError),
    Metal(MetalError),
    EmptyPlan,
    Misaligned,
    FenceRegression {
        fenced_use: u64,
        completed_fence: u64,
    },
    PassNotFenced {
        required: u64,
        completed_fence: u64,
    },
    PassNotStarted {
        first_use: u64,
        bound: u64,
    },
    SliceOutOfRange,
    InvalidWrite,
    AliasedBindings,
    AliasedPlan,
    AliasNotFenced {
        id: u64,
        last_use: u64,
    },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plan(error) => write!(formatter, "arena plan failed: {error}"),
            Self::Metal(error) => write!(formatter, "arena allocation failed: {error}"),
            Self::EmptyPlan => formatter.write_str("arena plan is empty"),
            Self::Misaligned => {
                formatter.write_str("arena plan offsets do not meet the storage binding alignment")
            }
            Self::FenceRegression {
                fenced_use,
                completed_fence,
            } => write!(
                formatter,
                "completed fence {completed_fence} regressed behind {fenced_use}"
            ),
            Self::PassNotFenced {
                required,
                completed_fence,
            } => write!(
                formatter,
                "previous pass requires completed fence {required}, got {completed_fence}"
            ),
            Self::PassNotStarted { first_use, bound } => write!(
                formatter,
                "first use {first_use} is behind already bound first use {bound}; start a new pass"
            ),
            Self::SliceOutOfRange => formatter.write_str("arena slice ID is not in the plan"),
            Self::InvalidWrite => {
                formatter.write_str("arena write must be word aligned and within its slice")
            }
            Self::AliasedBindings => {
                formatter.write_str("writable arena bindings overlap in one dispatch")
            }
            Self::AliasedPlan => formatter.write_str("arena plan aliases live intervals"),
            Self::AliasNotFenced { id, last_use } => write!(
                formatter,
                "arena slice aliases interval {id} whose last consumer {last_use} is not fenced"
            ),
        }
    }
}

impl std::error::Error for ArenaError {}

impl From<PlanError> for ArenaError {
    fn from(error: PlanError) -> Self {
        Self::Plan(error)
    }
}

impl From<MetalError> for ArenaError {
    fn from(error: MetalError) -> Self {
        Self::Metal(error)
    }
}

/// One validated byte range inside the arena.
#[derive(Debug, PartialEq, Eq)]
pub struct ArenaSlice {
    id: u64,
    offset: u64,
    size: u64,
    first_use: u64,
    last_use: u64,
}

impl ArenaSlice {
    pub const fn id(&self) -> u64 {
        self.id
    }

    pub const fn offset(&self) -> Bytes {
        Bytes::new(self.offset)
    }

    pub const fn size(&self) -> Bytes {
        Bytes::new(self.size)
    }

    pub const fn first_use(&self) -> u64 {
        self.first_use
    }

    pub const fn last_use(&self) -> u64 {
        self.last_use
    }

    pub fn end(&self) -> Option<Bytes> {
        self.offset.checked_add(self.size).map(Bytes::new)
    }

    fn overlaps(&self, other: &Self) -> bool {
        let Some(self_end) = self.offset.checked_add(self.size) else {
            return true;
        };
        let Some(other_end) = other.offset.checked_add(other.size) else {
            return true;
        };
        self.offset < other_end && other.offset < self_end
    }
}

/// One preallocated scratch buffer with lifetime-planned slices.
pub struct Arena<'a> {
    buffer: MetalBuffer,
    plan: &'a ArenaPlan,
    buffer_bytes: u64,
    fenced_use: u64,
    last_bound: Option<(u64, u64)>,
}

impl<'a> Arena<'a> {
    /// Allocate one storage buffer for the plan, zero-initialized.
    pub fn allocate(device: &Device, plan: &'a ArenaPlan) -> Result<Self, ArenaError> {
        Self::allocate_initialized(device, plan, &[])
    }

    /// Allocate one buffer with an initial sentinel pattern, zero-padded.
    pub fn allocate_initialized(
        device: &Device,
        plan: &'a ArenaPlan,
        initial: &[u8],
    ) -> Result<Self, ArenaError> {
        let binding_alignment = device.min_storage_buffer_offset_alignment();
        let mut placement_index = 0;
        while placement_index < plan.len() {
            let id = plan
                .id(placement_index)
                .ok_or(ArenaError::SliceOutOfRange)?;
            let placement = plan.placement(id).ok_or(ArenaError::SliceOutOfRange)?;
            if placement.offset().as_u64() % binding_alignment != 0 {
                return Err(ArenaError::Misaligned);
            }
            placement_index += 1;
        }
        let total = plan.total_bytes().as_u64();
        if total == 0 {
            return Err(ArenaError::EmptyPlan);
        }
        let buffer_bytes = total
            .checked_add(3)
            .ok_or(ArenaError::Plan(PlanError::Overflow))?
            / 4
            * 4;
        if initial.len() as u64 > buffer_bytes {
            return Err(ArenaError::InvalidWrite);
        }
        let buffer = device.create_buffer(buffer_bytes, initial)?;
        Ok(Self {
            buffer,
            plan,
            buffer_bytes,
            fenced_use: 0,
            last_bound: None,
        })
    }

    /// Crate-internal buffer access for dispatch bind-group creation.
    pub(crate) fn buffer(&self) -> &MetalBuffer {
        &self.buffer
    }

    /// Backing buffer size, including final word padding.
    pub const fn buffer_size(&self) -> u64 {
        self.buffer_bytes
    }

    /// Borrow the immutable lifetime plan.
    pub const fn plan(&self) -> &ArenaPlan {
        self.plan
    }

    /// Metadata for one planned slice.
    pub fn slice(&self, id: u64) -> Option<ArenaSlice> {
        let placement = self.plan.placement(id)?;
        Some(ArenaSlice {
            id: placement.id(),
            offset: placement.offset().as_u64(),
            size: placement.size().as_u64(),
            first_use: placement.first_use(),
            last_use: placement.last_use(),
        })
    }

    /// Certify that the previous pass fenced every plan use and reset the
    /// per-pass completed-fence position before rebinding slices for a new pass.
    pub fn start_pass(&mut self, completed_fence: u64) -> Result<(), ArenaError> {
        let mut required = 0_u64;
        let mut index = 0;
        while index < self.plan.len() {
            let id = self.plan.id(index).ok_or(ArenaError::SliceOutOfRange)?;
            let placement = self.plan.placement(id).ok_or(ArenaError::SliceOutOfRange)?;
            required = required.max(placement.last_use());
            index += 1;
        }
        if completed_fence < required {
            return Err(ArenaError::PassNotFenced {
                required,
                completed_fence,
            });
        }
        self.fenced_use = 0;
        self.last_bound = None;
        Ok(())
    }

    /// Bind one slice for its planned first use at the per-pass completed fence.
    ///
    /// Fence positions and interval lifetimes are within one pass. Call
    /// [`Self::start_pass`] with a fence covering the previous pass's final use
    /// before rebinding slices for the next pass.
    ///
    /// Any interval that aliases this slice's storage must have its last
    /// consumer fenced before the new slice is bound.
    pub fn bind(&mut self, id: u64, completed_fence: u64) -> Result<ArenaSlice, ArenaError> {
        if completed_fence < self.fenced_use {
            return Err(ArenaError::FenceRegression {
                fenced_use: self.fenced_use,
                completed_fence,
            });
        }
        let placement = self.plan.placement(id).ok_or(ArenaError::SliceOutOfRange)?;
        let slice = ArenaSlice {
            id: placement.id(),
            offset: placement.offset().as_u64(),
            size: placement.size().as_u64(),
            first_use: placement.first_use(),
            last_use: placement.last_use(),
        };
        if let Some((bound_first_use, bound_id)) = self.last_bound {
            if (slice.first_use, slice.id) <= (bound_first_use, bound_id) {
                return Err(ArenaError::PassNotStarted {
                    first_use: slice.first_use,
                    bound: bound_first_use,
                });
            }
        }
        let mut index = 0;
        while index < self.plan.len() {
            let other_id = self.plan.id(index).ok_or(ArenaError::SliceOutOfRange)?;
            if other_id != id {
                let other_placement = self
                    .plan
                    .placement(other_id)
                    .ok_or(ArenaError::SliceOutOfRange)?;
                let other = ArenaSlice {
                    id: other_id,
                    offset: other_placement.offset().as_u64(),
                    size: other_placement.size().as_u64(),
                    first_use: other_placement.first_use(),
                    last_use: other_placement.last_use(),
                };
                if slice.overlaps(&other) {
                    let live_overlap =
                        slice.first_use <= other.last_use && other.first_use <= slice.last_use;
                    if live_overlap {
                        return Err(ArenaError::AliasedPlan);
                    }
                    if other.last_use < slice.first_use && completed_fence < other.last_use {
                        return Err(ArenaError::AliasNotFenced {
                            id: other.id,
                            last_use: other.last_use,
                        });
                    }
                }
            }
            index += 1;
        }
        self.fenced_use = completed_fence;
        self.last_bound = Some((slice.first_use, slice.id));
        Ok(slice)
    }

    /// Validate that a set of writable bindings is pairwise disjoint.
    pub fn validate_writable_ranges(&self, ids: &[u64]) -> Result<(), ArenaError> {
        let mut first = 0;
        while first < ids.len() {
            let left = self.slice(ids[first]).ok_or(ArenaError::SliceOutOfRange)?;
            let mut second = first + 1;
            while second < ids.len() {
                let right = self.slice(ids[second]).ok_or(ArenaError::SliceOutOfRange)?;
                if left.overlaps(&right) {
                    return Err(ArenaError::AliasedBindings);
                }
                second += 1;
            }
            first += 1;
        }
        Ok(())
    }

    /// Write word-aligned bytes into a planned slice without allocating.
    pub fn write_slice(&self, device: &Device, id: u64, data: &[u8]) -> Result<(), ArenaError> {
        let slice = self.slice(id).ok_or(ArenaError::SliceOutOfRange)?;
        if slice.offset % 4 != 0 || data.len() % 4 != 0 || data.len() as u64 > slice.size {
            return Err(ArenaError::InvalidWrite);
        }
        let end = slice
            .offset
            .checked_add(data.len() as u64)
            .ok_or(ArenaError::InvalidWrite)?;
        if end > self.buffer_bytes {
            return Err(ArenaError::InvalidWrite);
        }
        device.write_buffer(self.buffer(), slice.offset, data)?;
        Ok(())
    }

    /// Copy one slice out of the device for inspection or parity tests.
    pub fn read_slice(&self, device: &Device, id: u64) -> Result<Vec<u8>, ArenaError> {
        let slice = self.slice(id).ok_or(ArenaError::SliceOutOfRange)?;
        let end = slice
            .offset
            .checked_add(slice.size)
            .ok_or(ArenaError::SliceOutOfRange)?;
        if end > self.buffer_bytes {
            return Err(ArenaError::SliceOutOfRange);
        }
        Ok(device.read_buffer_range(self.buffer(), slice.offset, slice.size)?)
    }

    /// Copy the complete backing buffer for sentinel checks.
    pub fn read_buffer(&self, device: &Device) -> Result<Vec<u8>, ArenaError> {
        Ok(device.read_buffer(self.buffer())?)
    }
}

#[cfg(test)]
mod tests {
    use super::{Arena, ArenaError};
    use crate::Device;
    use breeze_core::budget::Bytes;
    use breeze_core::lifetime::{ArenaPlan, Interval, disjoint_while_live, layout};

    fn interval(id: u64, first: u64, last: u64, size: u64, alignment: u64) -> Interval {
        Interval::new(id, first, last, Bytes::new(size), Bytes::new(alignment)).expect("interval")
    }

    fn misaligned_plan() -> ArenaPlan {
        let intervals = [interval(1, 0, 0, 16, 4), interval(2, 0, 0, 16, 4)];
        layout(&intervals, Bytes::new(64)).expect("misaligned plan")
    }

    #[test]
    fn repeated_prefill_decode_binds_reuse_one_buffer_with_sentinels() {
        let intervals = [
            interval(1, 0, 1, 256, 256),
            interval(2, 0, 1, 256, 256),
            interval(3, 2, 3, 256, 256),
            interval(4, 2, 3, 256, 256),
            interval(5, 0, 3, 256, 256),
        ];
        let plan = layout(&intervals, Bytes::new(768)).expect("plan");
        assert!(disjoint_while_live(&intervals, &plan));
        let device = Device::open().expect("Metal device");
        let before = device.buffer_allocations();
        let sentinel = vec![0xa5_u8; plan.total_bytes().as_u64() as usize];
        let mut arena = Arena::allocate_initialized(&device, &plan, &sentinel).expect("arena");
        assert_eq!(device.buffer_allocations(), before + 1);
        assert_eq!(arena.buffer_size(), 768);
        assert_eq!(arena.buffer().size(), 768);
        assert!(
            arena
                .read_buffer(&device)
                .expect("read")
                .iter()
                .all(|byte| *byte == 0xa5)
        );
        assert_eq!(
            arena.slice(5).expect("persistent").offset(),
            Bytes::new(512)
        );

        let input_a = [1_u8; 256];
        let input_b = [9_u8; 256];
        for round in 0..32_u64 {
            if round > 0 {
                assert!(matches!(
                    arena.start_pass(2),
                    Err(ArenaError::PassNotFenced {
                        required: 3,
                        completed_fence: 2
                    })
                ));
                arena.start_pass(3).expect("previous pass fenced");
            }
            let prefill_fence = 0;
            let a = arena.bind(1, prefill_fence).expect("bind prefill input");
            let b = arena.bind(2, prefill_fence).expect("bind prefill output");
            assert_eq!(a.offset(), Bytes::new(0));
            assert_eq!(b.offset(), Bytes::new(256));
            arena
                .validate_writable_ranges(&[1, 2, 5])
                .expect("disjoint");
            assert!(matches!(
                arena.validate_writable_ranges(&[1, 3]),
                Err(ArenaError::AliasedBindings)
            ));
            arena
                .write_slice(&device, 1, &input_a)
                .expect("write input a");
            arena
                .write_slice(&device, 2, &input_b)
                .expect("write input b");
            assert_eq!(arena.read_slice(&device, 1).expect("read a"), input_a);

            assert!(matches!(
                arena.bind(3, 0),
                Err(ArenaError::AliasNotFenced { id: 1, last_use: 1 })
            ));
            let decode_fence = prefill_fence + 1;
            let c = arena.bind(3, decode_fence).expect("bind decode input");
            let d = arena.bind(4, decode_fence).expect("bind decode output");
            assert_eq!(c.offset(), Bytes::new(0));
            assert_eq!(d.offset(), Bytes::new(256));
            arena
                .write_slice(&device, 3, &input_b)
                .expect("write decode a");
            arena
                .write_slice(&device, 4, &input_a)
                .expect("write decode b");
            assert_eq!(arena.read_slice(&device, 3).expect("read c"), input_b);
            assert_eq!(arena.read_slice(&device, 4).expect("read d"), input_a);
            assert_eq!(
                arena.read_slice(&device, 5).expect("read sentinel"),
                vec![0xa5; 256]
            );
            assert_eq!(device.buffer_allocations(), before + 1);
            assert_eq!(arena.buffer_size(), 768);
        }
        assert!(matches!(
            arena.bind(1, 0),
            Err(ArenaError::FenceRegression { .. })
        ));
        assert!(matches!(
            arena.bind(1, 1),
            Err(ArenaError::PassNotStarted {
                first_use: 0,
                bound: 2
            })
        ));
        assert!(matches!(
            arena.bind(4, 1),
            Err(ArenaError::PassNotStarted {
                first_use: 2,
                bound: 2
            })
        ));
        let misaligned = misaligned_plan();
        assert!(matches!(
            Arena::allocate(&device, &misaligned),
            Err(ArenaError::Misaligned)
        ));
    }
}
