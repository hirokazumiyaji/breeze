//! Bounded PLE page windows, deduplicated row gathering and lookahead slots.

use std::fmt;

use breeze_core::budget::Profile;
use breeze_models::qwen4::ple::{PleError, PleRowSource, decode_bf16_row};

/// Bounded lookahead and window budget for one scheduling profile.
#[derive(Debug, PartialEq, Eq)]
pub struct WindowProfile {
    pub max_window_bytes: usize,
    pub lookahead_pages: usize,
}

impl WindowProfile {
    pub fn for_profile(profile: &Profile) -> Self {
        match profile {
            Profile::EcoStream => Self {
                max_window_bytes: 32 * 1024 * 1024,
                lookahead_pages: 1,
            },
            Profile::BalancedFast => Self {
                max_window_bytes: 256 * 1024 * 1024,
                lookahead_pages: 2,
            },
        }
    }
}

/// Page source backing one PLE window pool.
pub trait PageReader: Send {
    fn read_page(&mut self, page: u64, destination: &mut [u8]) -> Result<usize, WindowError>;
}

/// PLE window and gather failures.
#[derive(Debug, PartialEq, Eq)]
pub enum WindowError {
    InvalidConfiguration,
    LookaheadLimit,
    NoGatherSlot,
    InvalidTicket,
    RowOutOfRange,
    BufferTooSmall,
    Reader,
}

impl fmt::Display for WindowError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration => formatter.write_str("PLE window profile is invalid"),
            Self::LookaheadLimit => formatter.write_str("PLE lookahead limit reached"),
            Self::NoGatherSlot => formatter.write_str("no PLE gather slot is available"),
            Self::InvalidTicket => formatter.write_str("PLE prefetch ticket is invalid"),
            Self::RowOutOfRange => formatter.write_str("PLE row is outside the window source"),
            Self::BufferTooSmall => formatter.write_str("PLE gather buffer is too small"),
            Self::Reader => formatter.write_str("PLE page read failed"),
        }
    }
}

impl std::error::Error for WindowError {}

struct PageCacheEntry {
    page: u64,
    valid_len: usize,
    data: Vec<u8>,
    stamp: u64,
}

struct PrefetchEntry {
    id: u64,
    slot: usize,
    needed: usize,
    buffer: Vec<u8>,
}

/// Completion handle for a prefetched PLE row batch.
#[derive(Debug, PartialEq, Eq)]
pub struct PrefetchTicket {
    id: u64,
}

/// Page cache with two bounded gather slots and profile-limited lookahead.
pub struct PleWindowPool {
    reader: Box<dyn PageReader>,
    row_bytes: usize,
    page_bytes: usize,
    rows_per_page: u64,
    max_rows: usize,
    profile: WindowProfile,
    max_pages: usize,
    pages: Vec<PageCacheEntry>,
    clock: u64,
    slots: Vec<Option<Vec<u8>>>,
    pending: Vec<PrefetchEntry>,
    next_ticket: u64,
}

impl PleWindowPool {
    pub fn new(
        reader: Box<dyn PageReader>,
        row_bytes: usize,
        max_rows: usize,
        profile: WindowProfile,
    ) -> Result<Self, WindowError> {
        if row_bytes == 0 || max_rows == 0 || profile.lookahead_pages == 0 {
            return Err(WindowError::InvalidConfiguration);
        }
        let minimum = row_bytes.max(64 * 1024);
        let page_bytes = align_up(minimum, row_bytes).ok_or(WindowError::InvalidConfiguration)?;
        Self::with_page_bytes(reader, row_bytes, max_rows, profile, page_bytes)
    }

    pub fn with_page_bytes(
        reader: Box<dyn PageReader>,
        row_bytes: usize,
        max_rows: usize,
        profile: WindowProfile,
        page_bytes: usize,
    ) -> Result<Self, WindowError> {
        if row_bytes == 0
            || max_rows == 0
            || page_bytes == 0
            || !page_bytes.is_multiple_of(row_bytes)
            || profile.lookahead_pages == 0
            || profile.max_window_bytes < page_bytes
        {
            return Err(WindowError::InvalidConfiguration);
        }
        let total_pages = profile.max_window_bytes / page_bytes;
        if total_pages == 0 {
            return Err(WindowError::InvalidConfiguration);
        }
        let max_pages = if total_pages > 1 { total_pages - 1 } else { 1 };
        let rows_per_page = page_bytes / row_bytes;
        let buffer_bytes = max_rows
            .checked_mul(row_bytes)
            .ok_or(WindowError::InvalidConfiguration)?;
        let mut slots = Vec::with_capacity(2);
        for _ in 0..2 {
            slots.push(Some(vec![0_u8; buffer_bytes]));
        }
        Ok(Self {
            reader,
            row_bytes,
            page_bytes,
            rows_per_page: rows_per_page as u64,
            max_rows,
            profile,
            max_pages,
            pages: Vec::new(),
            clock: 0,
            slots,
            pending: Vec::new(),
            next_ticket: 1,
        })
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub fn max_window_bytes(&self) -> usize {
        self.profile.max_window_bytes
    }

    pub fn lookahead_pages(&self) -> usize {
        self.profile.lookahead_pages
    }

    pub fn cached_pages(&self) -> usize {
        self.pages.len()
    }

    pub fn available_gather_slots(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }

    pub fn pinned_gather_slots(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_none()).count()
    }

    pub fn pending_prefetch(&self) -> usize {
        self.pending.len()
    }

    fn acquire_slot(&mut self) -> Result<(usize, Vec<u8>), WindowError> {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if let Some(buffer) = slot.take() {
                return Ok((index, buffer));
            }
        }
        Err(WindowError::NoGatherSlot)
    }

    fn release_slot(&mut self, index: usize, buffer: Vec<u8>) -> Result<(), WindowError> {
        let Some(slot) = self.slots.get_mut(index) else {
            return Err(WindowError::InvalidTicket);
        };
        if slot.is_some() {
            return Err(WindowError::InvalidTicket);
        }
        *slot = Some(buffer);
        Ok(())
    }

    fn ensure_page(&mut self, page: u64) -> Result<(), WindowError> {
        self.clock = self.clock.wrapping_add(1);
        if let Some(entry) = self.pages.iter_mut().find(|entry| entry.page == page) {
            entry.stamp = self.clock;
            return Ok(());
        }
        let single_page_budget = self.profile.max_window_bytes / self.page_bytes == 1;
        let mut data = if single_page_budget && !self.pages.is_empty() {
            let evicted = self.pages.swap_remove(0);
            let mut data = evicted.data;
            data.clear();
            data.resize(self.page_bytes, 0);
            data
        } else {
            vec![0_u8; self.page_bytes]
        };
        let valid_len = self.reader.read_page(page, &mut data)?;
        if valid_len == 0 || valid_len > self.page_bytes {
            return Err(WindowError::Reader);
        }
        if self.pages.len() >= self.max_pages
            && let Some((index, _)) = self
                .pages
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.stamp)
        {
            self.pages.swap_remove(index);
        }
        data.truncate(valid_len);
        self.pages.push(PageCacheEntry {
            page,
            valid_len,
            data,
            stamp: self.clock,
        });
        Ok(())
    }

    fn gather_from_cache(&mut self, rows: &[u64], output: &mut [u8]) -> Result<(), WindowError> {
        if rows.len() > self.max_rows {
            return Err(WindowError::BufferTooSmall);
        }
        let needed = rows
            .len()
            .checked_mul(self.row_bytes)
            .ok_or(WindowError::BufferTooSmall)?;
        if output.len() < needed {
            return Err(WindowError::BufferTooSmall);
        }
        let mut unique_pages = Vec::new();
        for row in rows {
            let page = row / self.rows_per_page;
            if !unique_pages.contains(&page) {
                unique_pages.push(page);
            }
        }
        for page in unique_pages {
            self.ensure_page(page)?;
            for (row_index, row) in rows.iter().enumerate() {
                if row / self.rows_per_page != page {
                    continue;
                }
                let offset = usize::try_from((row % self.rows_per_page) * self.row_bytes as u64)
                    .map_err(|_| WindowError::RowOutOfRange)?;
                let entry = self
                    .pages
                    .iter()
                    .find(|entry| entry.page == page)
                    .ok_or(WindowError::RowOutOfRange)?;
                let end = offset
                    .checked_add(self.row_bytes)
                    .ok_or(WindowError::RowOutOfRange)?;
                if end > entry.valid_len {
                    return Err(WindowError::RowOutOfRange);
                }
                let destination = row_index
                    .checked_mul(self.row_bytes)
                    .ok_or(WindowError::BufferTooSmall)?;
                output[destination..destination + self.row_bytes]
                    .copy_from_slice(&entry.data[offset..end]);
            }
        }
        Ok(())
    }

    /// Gather whole rows in head order into a caller buffer.
    pub fn gather_rows(&mut self, rows: &[u64], output: &mut [u8]) -> Result<(), WindowError> {
        if rows.len() > self.max_rows {
            return Err(WindowError::BufferTooSmall);
        }
        let needed = rows
            .len()
            .checked_mul(self.row_bytes)
            .ok_or(WindowError::BufferTooSmall)?;
        if output.len() < needed {
            return Err(WindowError::BufferTooSmall);
        }
        let (slot, mut buffer) = self.acquire_slot()?;
        let result = if needed > buffer.len() {
            Err(WindowError::BufferTooSmall)
        } else {
            self.gather_from_cache(rows, &mut buffer[..needed])
        };
        if result.is_ok() {
            output[..needed].copy_from_slice(&buffer[..needed]);
        }
        self.release_slot(slot, buffer)?;
        result
    }

    /// Mark a bounded row batch as prefetched and pin one gather slot.
    pub fn prefetch_rows(&mut self, rows: &[u64]) -> Result<PrefetchTicket, WindowError> {
        if rows.len() > self.max_rows {
            return Err(WindowError::BufferTooSmall);
        }
        if self.pending.len() >= self.profile.lookahead_pages {
            return Err(WindowError::LookaheadLimit);
        }
        let needed = rows
            .len()
            .checked_mul(self.row_bytes)
            .ok_or(WindowError::BufferTooSmall)?;
        let (slot, mut buffer) = self.acquire_slot()?;
        if needed > buffer.len() {
            let _ = self.release_slot(slot, buffer);
            return Err(WindowError::BufferTooSmall);
        }
        if let Err(error) = self.gather_from_cache(rows, &mut buffer[..needed]) {
            let _ = self.release_slot(slot, buffer);
            return Err(error);
        }
        let id = self.next_ticket;
        self.next_ticket = self.next_ticket.wrapping_add(1);
        self.pending.push(PrefetchEntry {
            id,
            slot,
            needed,
            buffer,
        });
        Ok(PrefetchTicket { id })
    }

    /// Complete one prefetch, gathering its rows into `output` and releasing
    /// the pinned gather slot.
    pub fn complete_prefetch(
        &mut self,
        ticket: PrefetchTicket,
        output: &mut [u8],
    ) -> Result<(), WindowError> {
        let Some(position) = self.pending.iter().position(|entry| entry.id == ticket.id) else {
            return Err(WindowError::InvalidTicket);
        };
        let entry = self.pending.swap_remove(position);
        let PrefetchEntry {
            id: _,
            slot,
            needed,
            buffer,
        } = entry;
        if needed > buffer.len() || output.len() < needed {
            let _ = self.release_slot(slot, buffer);
            return Err(WindowError::BufferTooSmall);
        }
        output[..needed].copy_from_slice(&buffer[..needed]);
        self.release_slot(slot, buffer)?;
        Ok(())
    }

    /// Cancel one prefetch and release its pinned gather slot.
    pub fn cancel_prefetch(&mut self, ticket: PrefetchTicket) -> Result<(), WindowError> {
        let Some(position) = self.pending.iter().position(|entry| entry.id == ticket.id) else {
            return Err(WindowError::InvalidTicket);
        };
        let entry = self.pending.swap_remove(position);
        self.release_slot(entry.slot, entry.buffer)
    }
}

fn align_up(value: usize, alignment: usize) -> Option<usize> {
    let remainder = value % alignment;
    if remainder == 0 {
        Some(value)
    } else {
        value.checked_add(alignment - remainder)
    }
}

/// Row-source adapter that gathers BF16 PLE rows through the bounded window
/// pool and decodes them for the model.
pub struct WindowPleRows<'a> {
    pool: &'a mut PleWindowPool,
    scratch: Vec<u8>,
    head_dim: usize,
}

impl<'a> WindowPleRows<'a> {
    pub fn new(pool: &'a mut PleWindowPool, head_dim: usize) -> Result<Self, WindowError> {
        let row_bytes = head_dim
            .checked_mul(2)
            .ok_or(WindowError::InvalidConfiguration)?;
        if row_bytes != pool.row_bytes() {
            return Err(WindowError::InvalidConfiguration);
        }
        Ok(Self {
            pool,
            scratch: vec![0_u8; row_bytes],
            head_dim,
        })
    }
}

impl PleRowSource for WindowPleRows<'_> {
    fn read_row(&mut self, row: u64, destination: &mut [f32]) -> Result<(), PleError> {
        if destination.len() != self.head_dim {
            return Err(PleError::RowOutOfRange);
        }
        self.pool
            .gather_rows(&[row], &mut self.scratch)
            .map_err(|error| match error {
                WindowError::RowOutOfRange => PleError::RowOutOfRange,
                _ => PleError::RowSource,
            })?;
        decode_bf16_row(&self.scratch, destination)
    }
}
