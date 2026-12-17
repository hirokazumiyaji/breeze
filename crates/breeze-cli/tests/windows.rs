use std::sync::atomic::{AtomicUsize, Ordering};

use breeze_cli::windows::{PageReader, PleWindowPool, WindowError, WindowPleRows, WindowProfile};
use breeze_core::budget::Profile;
use breeze_core::quant::f32_to_bf16;
use breeze_models::qwen4::ple::{PleError, PleRowSource};

static SPLIT_READS: AtomicUsize = AtomicUsize::new(0);
static PREFETCH_READS: AtomicUsize = AtomicUsize::new(0);
static SMALL_READS: AtomicUsize = AtomicUsize::new(0);
static CACHE_READS: AtomicUsize = AtomicUsize::new(0);

struct SplitReader {
    shard_a: Vec<u8>,
    shard_b: Vec<u8>,
    page_bytes: usize,
    reads: &'static AtomicUsize,
}

impl PageReader for SplitReader {
    fn read_page(&mut self, page: u64, destination: &mut [u8]) -> Result<usize, WindowError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        let offset = usize::try_from(page)
            .ok()
            .and_then(|page| page.checked_mul(self.page_bytes))
            .ok_or(WindowError::RowOutOfRange)?;
        if destination.len() < self.page_bytes {
            return Err(WindowError::BufferTooSmall);
        }
        if offset < self.shard_a.len() {
            let end = (offset + self.page_bytes).min(self.shard_a.len());
            let len = end - offset;
            destination[..len].copy_from_slice(&self.shard_a[offset..end]);
            if len < self.page_bytes {
                let remaining = self.page_bytes - len;
                if remaining > self.shard_b.len() {
                    return Err(WindowError::Reader);
                }
                destination[len..len + remaining].copy_from_slice(&self.shard_b[..remaining]);
                return Ok(self.page_bytes);
            }
            return Ok(len);
        }
        let shard_offset = offset - self.shard_a.len();
        if shard_offset >= self.shard_b.len() {
            return Err(WindowError::RowOutOfRange);
        }
        let end = (shard_offset + self.page_bytes).min(self.shard_b.len());
        let len = end - shard_offset;
        destination[..len].copy_from_slice(&self.shard_b[shard_offset..end]);
        Ok(len)
    }
}

struct SmallReader {
    pages: Vec<Vec<u8>>,
    reads: &'static AtomicUsize,
}

impl PageReader for SmallReader {
    fn read_page(&mut self, page: u64, destination: &mut [u8]) -> Result<usize, WindowError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        let page = usize::try_from(page).map_err(|_| WindowError::RowOutOfRange)?;
        let Some(data) = self.pages.get(page) else {
            return Err(WindowError::RowOutOfRange);
        };
        if destination.len() < data.len() {
            return Err(WindowError::BufferTooSmall);
        }
        destination[..data.len()].copy_from_slice(data);
        Ok(data.len())
    }
}

fn row_data(row: usize, row_bytes: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(row_bytes);
    for index in 0..row_bytes {
        data.push((row * 31 + index * 7 + 3) as u8);
    }
    data
}

fn split_reader(row_bytes: usize, reads: &'static AtomicUsize) -> SplitReader {
    let row0 = row_data(0, row_bytes);
    let row1 = row_data(1, row_bytes);
    let row2 = row_data(2, row_bytes);
    let row3 = row_data(3, row_bytes);
    let mut shard_a = Vec::new();
    shard_a.extend_from_slice(&row0);
    shard_a.extend_from_slice(&row1);
    let mut shard_b = Vec::new();
    shard_b.extend_from_slice(&row2);
    shard_b.extend_from_slice(&row3);
    SplitReader {
        shard_a,
        shard_b,
        page_bytes: row_bytes,
        reads,
    }
}

fn prefetch_reader(row_bytes: usize, reads: &'static AtomicUsize) -> SplitReader {
    let row0 = row_data(0, row_bytes);
    let row1 = row_data(1, row_bytes);
    let row2 = row_data(2, row_bytes);
    let mut shard_a = Vec::new();
    shard_a.extend_from_slice(&row0);
    let mut shard_b = Vec::new();
    shard_b.extend_from_slice(&row1);
    shard_b.extend_from_slice(&row2);
    SplitReader {
        shard_a,
        shard_b,
        page_bytes: row_bytes,
        reads,
    }
}

#[test]
fn profile_budgets_split_shards_and_repeated_page_reads() {
    let eco = WindowProfile::for_profile(&Profile::EcoStream);
    assert_eq!(eco.max_window_bytes, 32 * 1024 * 1024);
    assert_eq!(eco.lookahead_pages, 1);
    let balanced = WindowProfile::for_profile(&Profile::BalancedFast);
    assert_eq!(balanced.max_window_bytes, 256 * 1024 * 1024);
    assert_eq!(balanced.lookahead_pages, 2);

    SPLIT_READS.store(0, Ordering::SeqCst);
    let row_bytes = 64 * 1024;
    let mut pool = PleWindowPool::with_page_bytes(
        Box::new(split_reader(row_bytes, &SPLIT_READS)),
        row_bytes,
        5,
        WindowProfile::for_profile(&Profile::EcoStream),
        row_bytes,
    )
    .expect("window pool");
    let mut output = vec![0_u8; 5 * row_bytes];
    pool.gather_rows(&[0, 3, 1, 2, 0], &mut output)
        .expect("split shard gather");
    assert_eq!(SPLIT_READS.load(Ordering::SeqCst), 4);
    assert_eq!(pool.cached_pages(), 4);
    assert_eq!(pool.available_gather_slots(), 2);
    let expected_rows = [0_usize, 3, 1, 2, 0];
    for (index, row) in expected_rows.iter().enumerate() {
        let expected = row_data(*row, row_bytes);
        assert_eq!(
            &output[index * row_bytes..(index + 1) * row_bytes],
            expected.as_slice()
        );
    }
}

#[test]
fn prefetch_matches_cold_reads_and_cancellation_releases_slots() {
    PREFETCH_READS.store(0, Ordering::SeqCst);
    let row_bytes = 64 * 1024;
    let profile = WindowProfile {
        max_window_bytes: 256 * 1024 * 1024,
        lookahead_pages: 4,
    };
    let mut cold_pool = PleWindowPool::with_page_bytes(
        Box::new(prefetch_reader(row_bytes, &PREFETCH_READS)),
        row_bytes,
        3,
        WindowProfile {
            max_window_bytes: profile.max_window_bytes,
            lookahead_pages: profile.lookahead_pages,
        },
        row_bytes,
    )
    .expect("cold pool");
    let mut cold = vec![0_u8; 3 * row_bytes];
    cold_pool
        .gather_rows(&[0, 1, 2], &mut cold)
        .expect("cold gather");
    assert_eq!(PREFETCH_READS.load(Ordering::SeqCst), 3);
    PREFETCH_READS.store(0, Ordering::SeqCst);

    let mut pool = PleWindowPool::with_page_bytes(
        Box::new(prefetch_reader(row_bytes, &PREFETCH_READS)),
        row_bytes,
        3,
        profile,
        row_bytes,
    )
    .expect("prefetch pool");
    let first = pool.prefetch_rows(&[0, 1]).expect("first prefetch");
    assert_eq!(pool.pinned_gather_slots(), 1);
    assert_eq!(pool.available_gather_slots(), 1);
    let second = pool.prefetch_rows(&[1, 2]).expect("second prefetch");
    assert_eq!(pool.pinned_gather_slots(), 2);
    assert_eq!(pool.available_gather_slots(), 0);
    assert_eq!(pool.pending_prefetch(), 2);
    assert_eq!(
        pool.prefetch_rows(&[0]).err(),
        Some(WindowError::NoGatherSlot)
    );
    pool.cancel_prefetch(first).expect("cancel first");
    assert_eq!(pool.pinned_gather_slots(), 1);
    assert_eq!(pool.available_gather_slots(), 1);
    assert_eq!(pool.pending_prefetch(), 1);
    let mut prefetched = vec![0_u8; 2 * row_bytes];
    pool.complete_prefetch(second, &mut prefetched)
        .expect("complete second");
    assert_eq!(pool.pinned_gather_slots(), 0);
    assert_eq!(pool.available_gather_slots(), 2);
    assert_eq!(pool.pending_prefetch(), 0);
    assert_eq!(&prefetched[..row_bytes], row_data(1, row_bytes).as_slice());
    assert_eq!(&prefetched[row_bytes..], row_data(2, row_bytes).as_slice());
    assert_eq!(pool.cached_pages(), 3);
    assert_eq!(PREFETCH_READS.load(Ordering::SeqCst), 3);

    let mut after = vec![0_u8; 3 * row_bytes];
    pool.gather_rows(&[0, 1, 2], &mut after)
        .expect("post-prefetch cold gather");
    assert_eq!(after, cold);
    assert_eq!(PREFETCH_READS.load(Ordering::SeqCst), 3);
}

#[test]
fn small_cache_dedups_unique_pages_and_propagates_reader_errors() {
    CACHE_READS.store(0, Ordering::SeqCst);
    let row_bytes = 64 * 1024;
    let profile = WindowProfile {
        max_window_bytes: 2 * row_bytes,
        lookahead_pages: 2,
    };
    let mut pool = PleWindowPool::with_page_bytes(
        Box::new(prefetch_reader(row_bytes, &CACHE_READS)),
        row_bytes,
        4,
        profile,
        row_bytes,
    )
    .expect("small cache pool");
    let mut output = vec![0_u8; 4 * row_bytes];
    pool.gather_rows(&[0, 1, 2, 0], &mut output)
        .expect("deduplicated gather");
    assert_eq!(CACHE_READS.load(Ordering::SeqCst), 3);
    assert_eq!(pool.cached_pages(), 1);
    assert_eq!(pool.available_gather_slots(), 2);
    for (index, row) in [0_usize, 1, 2, 0].iter().enumerate() {
        assert_eq!(
            &output[index * row_bytes..(index + 1) * row_bytes],
            row_data(*row, row_bytes).as_slice()
        );
    }
    assert_eq!(
        pool.gather_rows(&[99], &mut output),
        Err(WindowError::RowOutOfRange)
    );
    assert_eq!(pool.cached_pages(), 1);
    assert_eq!(pool.available_gather_slots(), 2);

    CACHE_READS.store(0, Ordering::SeqCst);
    let mut single_page_pool = PleWindowPool::with_page_bytes(
        Box::new(prefetch_reader(row_bytes, &CACHE_READS)),
        row_bytes,
        2,
        WindowProfile {
            max_window_bytes: row_bytes,
            lookahead_pages: 1,
        },
        row_bytes,
    )
    .expect("single page pool");
    let mut single_output = vec![0_u8; 2 * row_bytes];
    single_page_pool
        .gather_rows(&[0, 1], &mut single_output)
        .expect("single page budget gather");
    assert_eq!(CACHE_READS.load(Ordering::SeqCst), 2);
    assert_eq!(single_page_pool.cached_pages(), 1);
    assert_eq!(
        &single_output[..row_bytes],
        row_data(0, row_bytes).as_slice()
    );
    assert_eq!(
        &single_output[row_bytes..],
        row_data(1, row_bytes).as_slice()
    );

    CACHE_READS.store(0, Ordering::SeqCst);
    let mut pool = PleWindowPool::with_page_bytes(
        Box::new(prefetch_reader(row_bytes, &CACHE_READS)),
        row_bytes,
        2,
        WindowProfile {
            max_window_bytes: 2 * row_bytes,
            lookahead_pages: 2,
        },
        row_bytes,
    )
    .expect("small prefetch pool");
    let first = pool.prefetch_rows(&[0, 1]).expect("first pinned prefetch");
    let second = pool.prefetch_rows(&[2]).expect("second pinned prefetch");
    let mut first_output = vec![0_u8; 2 * row_bytes];
    let mut second_output = vec![0_u8; row_bytes];
    pool.complete_prefetch(first, &mut first_output)
        .expect("first completion after eviction");
    pool.complete_prefetch(second, &mut second_output)
        .expect("second completion");
    assert_eq!(
        &first_output[..row_bytes],
        row_data(0, row_bytes).as_slice()
    );
    assert_eq!(
        &first_output[row_bytes..],
        row_data(1, row_bytes).as_slice()
    );
    assert_eq!(&second_output[..], row_data(2, row_bytes).as_slice());
    assert_eq!(CACHE_READS.load(Ordering::SeqCst), 3);
    assert_eq!(pool.available_gather_slots(), 2);
}

#[test]
fn eco_profile_limits_lookahead_and_bf16_row_source_decodes() {
    SMALL_READS.store(0, Ordering::SeqCst);
    let row_bytes = 64 * 1024;
    let mut shard_a = Vec::new();
    shard_a.extend_from_slice(&row_data(0, row_bytes));
    let reader = SplitReader {
        shard_a,
        shard_b: Vec::new(),
        page_bytes: row_bytes,
        reads: &SMALL_READS,
    };
    let mut pool = PleWindowPool::with_page_bytes(
        Box::new(reader),
        row_bytes,
        1,
        WindowProfile::for_profile(&Profile::EcoStream),
        row_bytes,
    )
    .expect("eco pool");
    let ticket = pool.prefetch_rows(&[0]).expect("eco prefetch");
    assert_eq!(
        pool.prefetch_rows(&[0]).err(),
        Some(WindowError::LookaheadLimit)
    );
    pool.cancel_prefetch(ticket).expect("eco cancel");
    assert_eq!(pool.available_gather_slots(), 2);

    let small_row_bytes = 8;
    let mut page = Vec::new();
    for row in 0..3_usize {
        for index in 0..4_usize {
            let value = (row * 10 + index) as f32 * 0.25;
            page.extend_from_slice(&f32_to_bf16(value).to_le_bytes());
        }
    }
    let reader = SmallReader {
        pages: vec![page],
        reads: &SMALL_READS,
    };
    let mut pool = PleWindowPool::with_page_bytes(
        Box::new(reader),
        small_row_bytes,
        4,
        WindowProfile::for_profile(&Profile::EcoStream),
        64 * 1024,
    )
    .expect("small pool");
    let mut rows = WindowPleRows::new(&mut pool, 4).expect("row adapter");
    let mut decoded = vec![0.0_f32; 4];
    for row in 0..3_u64 {
        rows.read_row(row, &mut decoded).expect("decoded row");
        for (index, value) in decoded.iter().enumerate() {
            assert_eq!(*value, (row as usize * 10 + index) as f32 * 0.25);
        }
    }
    assert_eq!(
        rows.read_row(99, &mut decoded),
        Err(PleError::RowOutOfRange)
    );
    assert_eq!(pool.cached_pages(), 1);
}
