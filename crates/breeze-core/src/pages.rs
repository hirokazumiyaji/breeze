//! Generation-tagged KV page allocation and ownership tracking.

use core::error::Error;
use core::fmt;

/// Positions stored in one KV page.
pub const PAGE_POSITIONS: usize = 16;
/// Bounded page slots tracked without allocation.
pub const MAX_PAGES: usize = 1024;

/// KV storage encoding used behind explicit opt-in.
#[derive(Debug, PartialEq, Eq)]
pub enum KvEncoding {
    Bf16,
    Q8,
}

impl KvEncoding {
    pub const fn is_q8(&self) -> bool {
        matches!(self, Self::Q8)
    }

    pub const fn name(&self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
        }
    }
}

/// Page pool failures.
#[derive(Debug, PartialEq, Eq)]
pub enum PageError {
    InvalidConfiguration,
    InvalidPageId,
    Stale,
    Retired,
    AlreadyRetired,
    OutOfPins,
    InvalidWrite,
    AlreadyWritten,
    OutOfPages,
    GenerationExhausted,
    Overflow,
}

impl fmt::Display for PageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidConfiguration => "page pool configuration is invalid",
            Self::InvalidPageId => "page ID is outside the pool",
            Self::Stale => "page ID generation is stale",
            Self::Retired => "page is retired and cannot be pinned",
            Self::AlreadyRetired => "page has no remaining owners to retire",
            Self::OutOfPins => "page has no pins to release",
            Self::InvalidWrite => "page position range is invalid",
            Self::AlreadyWritten => "page positions were already written",
            Self::OutOfPages => "page pool has no free slots",
            Self::GenerationExhausted => "page slot generation exhausted",
            Self::Overflow => "page byte accounting overflowed",
        })
    }
}

impl Error for PageError {}

/// Handle identifying one page slot at a specific generation.
#[derive(Debug, PartialEq, Eq)]
pub struct PageId {
    slot: u32,
    generation: u64,
}

impl PageId {
    /// Construct a handle, primarily for stale-handle tests.
    pub const fn new(slot: u32, generation: u64) -> Self {
        Self { slot, generation }
    }

    pub const fn slot(&self) -> u32 {
        self.slot
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

impl From<&PageId> for PageId {
    fn from(value: &PageId) -> Self {
        Self {
            slot: value.slot,
            generation: value.generation,
        }
    }
}

/// Fixed-capacity page allocator with reference, pin and write tracking.
pub struct PagePool {
    slot_count: usize,
    generations: [u64; MAX_PAGES],
    active: [bool; MAX_PAGES],
    retired: [bool; MAX_PAGES],
    references: [u32; MAX_PAGES],
    pins: [u32; MAX_PAGES],
    written: [u16; MAX_PAGES],
    live: u32,
    encoding: KvEncoding,
    bytes_per_position: u64,
    page_bytes: u64,
}

fn checked_mul(left: u64, right: u64) -> Result<u64, PageError> {
    left.checked_mul(right).ok_or(PageError::Overflow)
}

/// Encoded KV bytes for one token position for one layer.
pub fn kv_bytes_per_position(
    kv_heads: usize,
    head_dim: usize,
    encoding: &KvEncoding,
) -> Result<u64, PageError> {
    let values = u64::try_from(kv_heads)
        .map_err(|_| PageError::Overflow)?
        .checked_mul(u64::try_from(head_dim).map_err(|_| PageError::Overflow)?)
        .and_then(|value| value.checked_mul(2))
        .ok_or(PageError::Overflow)?;
    if values == 0 {
        return Err(PageError::InvalidConfiguration);
    }
    match encoding {
        KvEncoding::Bf16 => values.checked_mul(2).ok_or(PageError::Overflow),
        KvEncoding::Q8 => {
            let groups = values.checked_add(31).ok_or(PageError::Overflow)? / 32;
            groups.checked_mul(34).ok_or(PageError::Overflow)
        }
    }
}

/// Encoded KV payload bytes for all layers, positions and tokens.
pub fn kv_payload_bytes(
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    tokens: usize,
    encoding: &KvEncoding,
) -> Result<u64, PageError> {
    let per_position = kv_bytes_per_position(kv_heads, head_dim, encoding)?;
    let layers = u64::try_from(layers).map_err(|_| PageError::Overflow)?;
    let tokens = u64::try_from(tokens).map_err(|_| PageError::Overflow)?;
    checked_mul(checked_mul(layers, tokens)?, per_position)
}

impl PagePool {
    /// Create a bounded pool; encoding and per-position byte width are fixed.
    pub fn new(
        slots: usize,
        encoding: KvEncoding,
        bytes_per_position: u64,
    ) -> Result<Self, PageError> {
        if slots == 0 || slots > MAX_PAGES || bytes_per_position == 0 {
            return Err(PageError::InvalidConfiguration);
        }
        let page_bytes = checked_mul(bytes_per_position, PAGE_POSITIONS as u64)?;
        Ok(Self {
            slot_count: slots,
            generations: [0; MAX_PAGES],
            active: [false; MAX_PAGES],
            retired: [false; MAX_PAGES],
            references: [0; MAX_PAGES],
            pins: [0; MAX_PAGES],
            written: [0; MAX_PAGES],
            live: 0,
            encoding,
            bytes_per_position,
            page_bytes,
        })
    }

    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    pub fn live_pages(&self) -> u32 {
        self.live
    }

    pub fn encoding(&self) -> &KvEncoding {
        &self.encoding
    }

    pub fn bytes_per_position(&self) -> u64 {
        self.bytes_per_position
    }

    pub fn page_bytes(&self) -> u64 {
        self.page_bytes
    }

    /// Fixed slot metadata arrays plus scalar fields owned by the pool.
    pub fn metadata_bytes(&self) -> usize {
        MAX_PAGES
            * (core::mem::size_of::<u64>()
                + core::mem::size_of::<bool>() * 2
                + core::mem::size_of::<u32>() * 2
                + core::mem::size_of::<u16>())
            + core::mem::size_of::<usize>()
            + core::mem::size_of::<u32>()
            + core::mem::size_of::<KvEncoding>()
            + core::mem::size_of::<u64>() * 2
    }

    /// Size of one page-table `Option<PageId>` entry.
    pub fn page_table_entry_bytes() -> usize {
        core::mem::size_of::<Option<PageId>>()
    }

    fn resolve(&self, id: PageId) -> Result<usize, PageError> {
        let slot = usize::try_from(id.slot).map_err(|_| PageError::InvalidPageId)?;
        if slot >= self.slot_count {
            return Err(PageError::InvalidPageId);
        }
        if !self.active[slot] {
            return Err(PageError::Stale);
        }
        if self.generations[slot] != id.generation {
            return Err(PageError::Stale);
        }
        Ok(slot)
    }

    /// Allocate a free slot at the next generation with one owner reference.
    pub fn reserve(&mut self) -> Result<PageId, PageError> {
        let mut slot = 0;
        while slot < self.slot_count {
            if !self.active[slot] {
                let generation = self.generations[slot]
                    .checked_add(1)
                    .ok_or(PageError::GenerationExhausted)?;
                self.generations[slot] = generation;
                self.active[slot] = true;
                self.retired[slot] = false;
                self.references[slot] = 1;
                self.pins[slot] = 0;
                self.written[slot] = 0;
                self.live = self.live.checked_add(1).ok_or(PageError::Overflow)?;
                return Ok(PageId {
                    slot: u32::try_from(slot).map_err(|_| PageError::InvalidPageId)?,
                    generation,
                });
            }
            slot += 1;
        }
        Err(PageError::OutOfPages)
    }

    /// Add one in-flight pin to a live, non-retired page.
    pub fn pin(&mut self, id: impl Into<PageId>) -> Result<(), PageError> {
        let id = id.into();
        let slot = self.resolve(id)?;
        if self.retired[slot] {
            return Err(PageError::Retired);
        }
        self.pins[slot] = self.pins[slot].checked_add(1).ok_or(PageError::Overflow)?;
        Ok(())
    }

    /// Add one owner reference to a live, non-retired page.
    pub fn retain(&mut self, id: impl Into<PageId>) -> Result<(), PageError> {
        let id = id.into();
        let slot = self.resolve(id)?;
        if self.retired[slot] {
            return Err(PageError::Retired);
        }
        self.references[slot] = self.references[slot]
            .checked_add(1)
            .ok_or(PageError::Overflow)?;
        Ok(())
    }

    /// Release one owner reference; free the slot at zero owners and pins.
    pub fn retire(&mut self, id: impl Into<PageId>) -> Result<(), PageError> {
        let id = id.into();
        let slot = self.resolve(id)?;
        if self.references[slot] == 0 {
            return Err(PageError::AlreadyRetired);
        }
        self.references[slot] -= 1;
        if self.references[slot] == 0 {
            self.retired[slot] = true;
            if self.pins[slot] == 0 {
                self.free(slot);
            }
        }
        Ok(())
    }

    /// Release one in-flight pin; delayed retirement frees the slot at zero.
    pub fn unpin(&mut self, id: impl Into<PageId>) -> Result<(), PageError> {
        let id = id.into();
        let slot = self.resolve(id)?;
        if self.pins[slot] == 0 {
            return Err(PageError::OutOfPins);
        }
        self.pins[slot] -= 1;
        if self.pins[slot] == 0 && self.retired[slot] && self.references[slot] == 0 {
            self.free(slot);
        }
        Ok(())
    }

    /// Mark a page retired at its last owner and free when unpinned.
    fn free(&mut self, slot: usize) {
        self.active[slot] = false;
        self.retired[slot] = false;
        self.references[slot] = 0;
        self.pins[slot] = 0;
        self.written[slot] = 0;
        self.live = self.live.saturating_sub(1);
    }

    /// Write a non-empty range of positions once per page generation.
    pub fn write(
        &mut self,
        id: impl Into<PageId>,
        start: usize,
        count: usize,
    ) -> Result<(), PageError> {
        let id = id.into();
        let slot = self.resolve(id)?;
        if self.retired[slot] || count == 0 {
            return Err(PageError::InvalidWrite);
        }
        let end = start.checked_add(count).ok_or(PageError::InvalidWrite)?;
        if start >= PAGE_POSITIONS || end > PAGE_POSITIONS {
            return Err(PageError::InvalidWrite);
        }
        let mask = ((1_u32 << count) - 1) << start;
        let mask = u16::try_from(mask).map_err(|_| PageError::InvalidWrite)?;
        if self.written[slot] & mask != 0 {
            return Err(PageError::AlreadyWritten);
        }
        self.written[slot] |= mask;
        Ok(())
    }

    pub fn written_positions(&self, id: impl Into<PageId>) -> Result<u16, PageError> {
        let id = id.into();
        let slot = self.resolve(id)?;
        Ok(self.written[slot])
    }

    /// Reset all live metadata while keeping generations monotonic.
    pub fn reset(&mut self) {
        self.active = [false; MAX_PAGES];
        self.retired = [false; MAX_PAGES];
        self.references = [0; MAX_PAGES];
        self.pins = [0; MAX_PAGES];
        self.written = [0; MAX_PAGES];
        self.live = 0;
    }

    pub fn is_live(&self, id: impl Into<PageId>) -> bool {
        self.resolve(id.into()).is_ok()
    }

    pub fn page_id(&self, slot: usize) -> Option<PageId> {
        if slot >= self.slot_count || !self.active[slot] {
            return None;
        }
        Some(PageId {
            slot: u32::try_from(slot).ok()?,
            generation: self.generations[slot],
        })
    }
}
