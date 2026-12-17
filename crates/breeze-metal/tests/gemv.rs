#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use breeze_metal::{Backend, GemvBatch, GemvDispatch, GemvEncoding, MetalError, Queue};

struct FakeBuffer {
    drops: &'static AtomicUsize,
}

impl Drop for FakeBuffer {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

struct FakeBackend {
    complete: AtomicBool,
}

impl Backend for FakeBackend {
    type Buffer = FakeBuffer;
    type Completion = u64;

    fn submit_copy(
        &self,
        _input: &Self::Buffer,
        _output: &Self::Buffer,
        _elements: u32,
    ) -> Result<Self::Completion, MetalError> {
        Ok(1)
    }

    fn wait(&self, _completion: &Self::Completion) -> Result<(), MetalError> {
        Ok(())
    }

    fn try_complete(&self, _completion: &Self::Completion) -> bool {
        self.complete.load(Ordering::SeqCst)
    }

    fn submit_gemv(
        &self,
        _weights: &Self::Buffer,
        _input: &Self::Buffer,
        _output: &Self::Buffer,
        _params: &Self::Buffer,
        _dispatch: &GemvDispatch,
    ) -> Result<Self::Completion, MetalError> {
        Ok(1)
    }
}

static QUEUE_WEIGHTS_DROPS: AtomicUsize = AtomicUsize::new(0);
static QUEUE_INPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static QUEUE_OUTPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static QUEUE_PARAMS_DROPS: AtomicUsize = AtomicUsize::new(0);
static WAIT_WEIGHTS_DROPS: AtomicUsize = AtomicUsize::new(0);
static WAIT_INPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static WAIT_OUTPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static WAIT_PARAMS_DROPS: AtomicUsize = AtomicUsize::new(0);

fn fake_gemv_batch(
    weights: &'static AtomicUsize,
    input: &'static AtomicUsize,
    output: &'static AtomicUsize,
    params: &'static AtomicUsize,
) -> GemvBatch<FakeBackend> {
    GemvBatch {
        weights: FakeBuffer { drops: weights },
        input: FakeBuffer { drops: input },
        output: FakeBuffer { drops: output },
        params: FakeBuffer { drops: params },
        dispatch: GemvDispatch {
            rows: 1,
            columns: 3,
            row_stride: 6,
            group: 0,
            encoding: GemvEncoding::Bf16,
        },
    }
}

#[test]
fn gemv_queue_retains_four_leases_until_completion() {
    QUEUE_WEIGHTS_DROPS.store(0, Ordering::SeqCst);
    QUEUE_INPUT_DROPS.store(0, Ordering::SeqCst);
    QUEUE_OUTPUT_DROPS.store(0, Ordering::SeqCst);
    QUEUE_PARAMS_DROPS.store(0, Ordering::SeqCst);
    let queue = Queue::new(FakeBackend {
        complete: AtomicBool::new(false),
    });
    let ticket = queue
        .submit_gemv(fake_gemv_batch(
            &QUEUE_WEIGHTS_DROPS,
            &QUEUE_INPUT_DROPS,
            &QUEUE_OUTPUT_DROPS,
            &QUEUE_PARAMS_DROPS,
        ))
        .expect("submit GEMV");
    assert_eq!(QUEUE_WEIGHTS_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(QUEUE_INPUT_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(QUEUE_OUTPUT_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(QUEUE_PARAMS_DROPS.load(Ordering::SeqCst), 0);
    drop(ticket);
    assert_eq!(QUEUE_WEIGHTS_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(QUEUE_OUTPUT_DROPS.load(Ordering::SeqCst), 0);
    queue.collect_completed().expect("collect pending");
    assert_eq!(QUEUE_WEIGHTS_DROPS.load(Ordering::SeqCst), 0);
    queue.backend().complete.store(true, Ordering::SeqCst);
    queue.collect_completed().expect("collect completed");
    assert_eq!(QUEUE_WEIGHTS_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(QUEUE_INPUT_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(QUEUE_OUTPUT_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(QUEUE_PARAMS_DROPS.load(Ordering::SeqCst), 1);
}

#[test]
fn gemv_ticket_returns_all_four_leases() {
    WAIT_WEIGHTS_DROPS.store(0, Ordering::SeqCst);
    WAIT_INPUT_DROPS.store(0, Ordering::SeqCst);
    WAIT_OUTPUT_DROPS.store(0, Ordering::SeqCst);
    WAIT_PARAMS_DROPS.store(0, Ordering::SeqCst);
    let queue = Queue::new(FakeBackend {
        complete: AtomicBool::new(false),
    });
    let ticket = queue
        .submit_gemv(fake_gemv_batch(
            &WAIT_WEIGHTS_DROPS,
            &WAIT_INPUT_DROPS,
            &WAIT_OUTPUT_DROPS,
            &WAIT_PARAMS_DROPS,
        ))
        .expect("submit GEMV");
    let leases = ticket.wait().expect("wait GEMV");
    assert_eq!(WAIT_WEIGHTS_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(WAIT_INPUT_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(WAIT_OUTPUT_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(WAIT_PARAMS_DROPS.load(Ordering::SeqCst), 0);
    drop(leases.weights);
    drop(leases.input);
    drop(leases.output);
    drop(leases.params);
    assert_eq!(WAIT_WEIGHTS_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(WAIT_INPUT_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(WAIT_OUTPUT_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(WAIT_PARAMS_DROPS.load(Ordering::SeqCst), 1);
}

#[test]
fn gemv_queue_rejects_invalid_dispatch() {
    static INVALID_WEIGHTS_DROPS: AtomicUsize = AtomicUsize::new(0);
    static INVALID_INPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
    static INVALID_OUTPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
    static INVALID_PARAMS_DROPS: AtomicUsize = AtomicUsize::new(0);
    let queue = Queue::new(FakeBackend {
        complete: AtomicBool::new(false),
    });
    let mut batch = fake_gemv_batch(
        &INVALID_WEIGHTS_DROPS,
        &INVALID_INPUT_DROPS,
        &INVALID_OUTPUT_DROPS,
        &INVALID_PARAMS_DROPS,
    );
    batch.dispatch.row_stride = 5;
    assert_eq!(
        queue.submit_gemv(batch).err(),
        Some(MetalError::InvalidDispatch)
    );
    let mut batch = fake_gemv_batch(
        &INVALID_WEIGHTS_DROPS,
        &INVALID_INPUT_DROPS,
        &INVALID_OUTPUT_DROPS,
        &INVALID_PARAMS_DROPS,
    );
    batch.dispatch.encoding = GemvEncoding::Affine4;
    batch.dispatch.group = 16;
    assert_eq!(
        queue.submit_gemv(batch).err(),
        Some(MetalError::InvalidDispatch)
    );
}

#[cfg(target_os = "macos")]
mod macos {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use breeze_core::budget::{Bytes, Chip, Hardware, Options, Profile, Requirements, plan};
    use breeze_core::quant::{Encoding, pack_row, unpack_row};
    use breeze_metal::GemvError;
    use breeze_metal::gemv::GemvExecutor;
    use breeze_models::qwen4::linear::{Activations, LinearError, Matrix, MatrixSource, linear};

    const SLOT_BYTES: usize = 256;
    const OUTPUT_GUARD_BITS: u32 = 0x7fc0_dead;

    struct SliceSource {
        rows: usize,
        columns: usize,
        packed: Vec<u8>,
        calls: AtomicUsize,
        max_read: AtomicUsize,
    }

    impl MatrixSource for SliceSource {
        fn read_rows(
            &self,
            matrix: &Matrix,
            first_row: usize,
            destination: &mut [u8],
        ) -> Result<(), LinearError> {
            if matrix.rows() != self.rows || matrix.columns() != self.columns {
                return Err(LinearError::InvalidSource);
            }
            let stride = matrix.row_stride();
            if destination.is_empty() || destination.len() % stride != 0 {
                return Err(LinearError::InvalidSource);
            }
            let rows = destination.len() / stride;
            let end_row = first_row
                .checked_add(rows)
                .ok_or(LinearError::InvalidSource)?;
            if end_row > self.rows {
                return Err(LinearError::InvalidSource);
            }
            let start = first_row
                .checked_mul(stride)
                .ok_or(LinearError::InvalidSource)?;
            let end = end_row
                .checked_mul(stride)
                .ok_or(LinearError::InvalidSource)?;
            if end > self.packed.len() {
                return Err(LinearError::InvalidSource);
            }
            destination.copy_from_slice(&self.packed[start..end]);
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.max_read
                .fetch_max(destination.len(), Ordering::Relaxed);
            Ok(())
        }
    }

    #[derive(Debug)]
    enum CaseEncoding {
        Bf16,
        Affine { bits: u8, group: u16 },
    }

    fn encoding_for(case: &CaseEncoding) -> Encoding {
        match case {
            CaseEncoding::Bf16 => Encoding::Bf16,
            CaseEncoding::Affine { bits, group } => Encoding::Affine {
                bits: *bits,
                group: *group,
            },
        }
    }

    fn weight_value(row: usize, column: usize) -> f32 {
        let mixed = (row * 7 + column * 3 + 5) % 19;
        (mixed as f32 - 9.0) * 0.5
    }

    fn input_value(column: usize) -> f32 {
        (((column * 5) % 13) as f32 - 6.0) * 0.25
    }

    fn build_packed(rows: usize, columns: usize, case: &CaseEncoding) -> Vec<u8> {
        let encoding = encoding_for(case);
        let row_bytes = encoding.row_bytes(columns).expect("row bytes");
        let mut packed = Vec::with_capacity(rows * row_bytes);
        for row in 0..rows {
            let values: Vec<f32> = (0..columns)
                .map(|column| weight_value(row, column))
                .collect();
            let mut row_bytes_buffer = vec![0_u8; row_bytes];
            let row_encoding = encoding_for(case);
            pack_row(&values, row_encoding, &mut row_bytes_buffer).expect("pack row");
            packed.extend_from_slice(&row_bytes_buffer);
        }
        packed
    }

    fn run_case(executor: &mut GemvExecutor, columns: usize, case: CaseEncoding) {
        let row_bytes = encoding_for(&case).row_bytes(columns).expect("row bytes");
        assert!(row_bytes <= SLOT_BYTES, "case row must fit the slot");
        let rows = (SLOT_BYTES / row_bytes) + 2;
        let packed = build_packed(rows, columns, &case);
        let total_bytes = packed.len();
        assert!(
            total_bytes > SLOT_BYTES,
            "matrix must cross a slot boundary"
        );
        let source = SliceSource {
            rows,
            columns,
            packed,
            calls: AtomicUsize::new(0),
            max_read: AtomicUsize::new(0),
        };
        let encoding = encoding_for(&case);
        let matrix = Matrix::new(rows, columns, encoding).expect("matrix");
        let plan = matrix.tile_plan(SLOT_BYTES).expect("tile plan");
        assert!(plan.tiles() >= 2, "matrix must split across slots");
        assert_eq!(plan.total_transfer_bytes(), total_bytes);
        let mut input_values: Vec<f32> = (0..columns).map(input_value).collect();
        let guard = f32::from_bits(OUTPUT_GUARD_BITS);
        let mut output_storage = vec![guard; rows + 2];
        let (tiles, transfer_bytes, slot_waits, max_in_flight) = {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_storage[..rows]);
            let ticket =
                linear(executor, &matrix, &source, &input, &mut output).expect("linear operation");
            let stats = (
                ticket.tiles(),
                ticket.transfer_bytes(),
                ticket.slot_waits(),
                ticket.max_in_flight(),
            );
            ticket.wait().expect("ticket wait");
            stats
        };
        assert_eq!(tiles, plan.tiles());
        assert_eq!(transfer_bytes, total_bytes);
        assert_eq!(slot_waits, plan.tiles());
        assert_eq!(max_in_flight, 2);
        assert_eq!(source.calls.load(Ordering::Relaxed), plan.tiles());
        assert!(source.max_read.load(Ordering::Relaxed) <= SLOT_BYTES);
        assert!(total_bytes > SLOT_BYTES);
        assert_eq!(executor.available_slots(), 2);
        assert_eq!(executor.pinned_slots(), 0);
        assert_eq!(output_storage[rows].to_bits(), OUTPUT_GUARD_BITS);
        assert_eq!(output_storage[rows + 1].to_bits(), OUTPUT_GUARD_BITS);
        let mut decoded_row = vec![0.0_f32; columns];
        for (row, actual_cell) in output_storage.iter().enumerate().take(rows) {
            let row_start = row * row_bytes;
            let row_encoding = encoding_for(&case);
            unpack_row(
                &source.packed[row_start..row_start + row_bytes],
                columns,
                row_encoding,
                &mut decoded_row,
            )
            .expect("decode oracle row");
            let expected: f32 = decoded_row
                .iter()
                .enumerate()
                .map(|(column, value)| *value * input_value(column))
                .sum();
            let actual = *actual_cell;
            let tolerance = 1e-3 * (1.0 + expected.abs());
            assert!(
                (actual - expected).abs() <= tolerance,
                "case={case:?} columns={columns} row={row} actual={actual} expected={expected}"
            );
        }
    }

    fn dot_fixture(weights: &[f32], input_values: &[f32]) -> f32 {
        let encoding = Encoding::Bf16;
        let row_bytes = encoding
            .row_bytes(weights.len())
            .expect("fixture row bytes");
        let mut packed = vec![0_u8; row_bytes];
        pack_row(weights, encoding, &mut packed).expect("pack fixture row");
        let source = SliceSource {
            rows: 1,
            columns: weights.len(),
            packed,
            calls: AtomicUsize::new(0),
            max_read: AtomicUsize::new(0),
        };
        let matrix = Matrix::new(1, weights.len(), Encoding::Bf16).expect("fixture matrix");
        let mut executor = GemvExecutor::open(64).expect("open executor");
        let mut input_storage = vec![0.0_f32; input_values.len()];
        input_storage.copy_from_slice(input_values);
        let mut output_storage = [f32::from_bits(OUTPUT_GUARD_BITS); 3];
        {
            let input = Activations::new(&mut input_storage);
            let mut output = Activations::new(&mut output_storage[..1]);
            let ticket =
                linear(&mut executor, &matrix, &source, &input, &mut output).expect("dot fixture");
            ticket.wait().expect("dot wait");
        }
        assert_eq!(output_storage[1].to_bits(), OUTPUT_GUARD_BITS);
        assert_eq!(output_storage[2].to_bits(), OUTPUT_GUARD_BITS);
        output_storage[0]
    }

    #[test]
    fn dot_fixture_matches_acceptance() {
        assert_eq!(dot_fixture(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
    }

    #[test]
    fn bf16_and_q4_matrices_match_fp32_oracle_across_column_counts_and_slots() {
        let mut requirements = Requirements::new();
        requirements.transfer_slots = Bytes::new(((SLOT_BYTES + 4) * 2) as u64);
        let hardware = Hardware {
            physical_ram: Bytes::gib(32),
            chip: Chip::M2Pro,
            gpu_cores: None,
            unified_memory: true,
            metal_device: true,
            working_set_limit: None,
            max_buffer_bytes: None,
            max_binding_bytes: None,
        };
        let options = Options {
            profile: Some(Profile::EcoStream),
            cap: None,
            measured_empty_process_peak: None,
        };
        let memory = plan(&hardware, &requirements, &options).expect("memory plan");
        assert_eq!(
            memory.components.transfer_slots,
            Bytes::new(((SLOT_BYTES + 4) * 2) as u64)
        );
        let mut executor = GemvExecutor::open_with_plan(&memory).expect("open executor");
        assert_eq!(executor.slot_bytes(), SLOT_BYTES);
        for columns in [1_usize, 31, 32, 63, 64, 65] {
            run_case(&mut executor, columns, CaseEncoding::Bf16);
            run_case(
                &mut executor,
                columns,
                CaseEncoding::Affine { bits: 4, group: 64 },
            );
            run_case(
                &mut executor,
                columns,
                CaseEncoding::Affine { bits: 4, group: 32 },
            );
        }
    }

    #[test]
    fn reads_two_three_and_six_bit_affine_weights() {
        let mut executor = GemvExecutor::open(SLOT_BYTES).expect("open executor");
        for bits in [2_u8, 3, 6] {
            for group in [32_u16, 64] {
                for columns in [1_usize, 31, 64, 65, 96] {
                    run_case(&mut executor, columns, CaseEncoding::Affine { bits, group });
                }
            }
        }
    }

    #[test]
    fn rejects_oversized_rows_nonfinite_inputs_and_bad_activations() {
        let mut executor = GemvExecutor::open(SLOT_BYTES).expect("open executor");
        let columns = 200_usize;
        let row_bytes = Encoding::Bf16.row_bytes(columns).expect("row bytes");
        let source = SliceSource {
            rows: 1,
            columns,
            packed: vec![0_u8; row_bytes],
            calls: AtomicUsize::new(0),
            max_read: AtomicUsize::new(0),
        };
        let matrix = Matrix::new(1, columns, Encoding::Bf16).expect("matrix");
        let mut input_values = vec![0.0_f32; columns];
        let mut output_values = vec![0.0_f32; 1];
        {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_values);
            let error = linear(&mut executor, &matrix, &source, &input, &mut output)
                .expect_err("oversized row must fail");
            assert_eq!(
                error,
                GemvError::Linear(LinearError::RowTooLarge {
                    row_bytes,
                    slot_bytes: SLOT_BYTES,
                })
            );
        }
        assert_eq!(source.calls.load(Ordering::Relaxed), 0);

        let columns = 3_usize;
        let row_bytes = Encoding::Bf16.row_bytes(columns).expect("row bytes");
        let matrix = Matrix::new(1, columns, Encoding::Bf16).expect("matrix");
        let packed = build_packed(1, columns, &CaseEncoding::Bf16);
        let source = SliceSource {
            rows: 1,
            columns,
            packed,
            calls: AtomicUsize::new(0),
            max_read: AtomicUsize::new(0),
        };
        let mut input_values = vec![1.0, f32::NAN, 3.0];
        let mut output_values = vec![0.0_f32; 1];
        {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_values);
            let error = linear(&mut executor, &matrix, &source, &input, &mut output)
                .expect_err("non-finite input must fail");
            assert_eq!(error, GemvError::Linear(LinearError::NonFiniteInput));
        }
        assert_eq!(source.calls.load(Ordering::Relaxed), 0);
        let mut input_values = vec![1.0, 2.0, 3.0];
        let mut output_values = vec![0.0_f32; 2];
        {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_values);
            let error = linear(&mut executor, &matrix, &source, &input, &mut output)
                .expect_err("bad output length must fail");
            assert!(matches!(
                error,
                GemvError::Linear(LinearError::InvalidActivations { .. })
            ));
        }
        assert_eq!(source.calls.load(Ordering::Relaxed), 0);
        assert_eq!(row_bytes, 6);
    }

    struct FailSecondSource {
        inner: SliceSource,
        failed: AtomicBool,
    }

    impl MatrixSource for FailSecondSource {
        fn read_rows(
            &self,
            matrix: &Matrix,
            first_row: usize,
            destination: &mut [u8],
        ) -> Result<(), LinearError> {
            if self.inner.calls.load(Ordering::Relaxed) == 1
                && !self.failed.swap(true, Ordering::SeqCst)
            {
                return Err(LinearError::InvalidSource);
            }
            self.inner.read_rows(matrix, first_row, destination)
        }
    }

    #[test]
    fn source_error_after_first_tile_releases_both_slots() {
        let columns = 4_usize;
        let row_bytes = Encoding::Bf16.row_bytes(columns).expect("row bytes");
        let rows = (SLOT_BYTES / row_bytes) + 2;
        let packed = build_packed(rows, columns, &CaseEncoding::Bf16);
        let source = FailSecondSource {
            inner: SliceSource {
                rows,
                columns,
                packed,
                calls: AtomicUsize::new(0),
                max_read: AtomicUsize::new(0),
            },
            failed: AtomicBool::new(false),
        };
        let matrix = Matrix::new(rows, columns, Encoding::Bf16).expect("matrix");
        let mut input_values: Vec<f32> = (0..columns).map(input_value).collect();
        let guard = f32::from_bits(OUTPUT_GUARD_BITS);
        let mut output_storage = vec![guard; rows + 2];
        let mut executor = GemvExecutor::open(SLOT_BYTES).expect("open executor");
        {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_storage[..rows]);
            let error = linear(&mut executor, &matrix, &source, &input, &mut output)
                .expect_err("second tile read fails");
            assert_eq!(error, GemvError::Linear(LinearError::InvalidSource));
        }
        assert_eq!(executor.available_slots(), 2);
        assert_eq!(executor.pinned_slots(), 0);
        let ticket = {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_storage[..rows]);
            linear(&mut executor, &matrix, &source, &input, &mut output).expect("retry succeeds")
        };
        assert_eq!(ticket.tiles(), 2);
        ticket.wait().expect("retry wait");
        assert_eq!(executor.available_slots(), 2);
        assert_eq!(executor.pinned_slots(), 0);
        assert_eq!(output_storage[rows].to_bits(), OUTPUT_GUARD_BITS);
    }

    #[test]
    fn rejects_nonfinite_bf16_weights_and_q4_metadata() {
        let mut executor = GemvExecutor::open(SLOT_BYTES).expect("open executor");
        let columns = 3_usize;
        let mut packed = vec![0_u8; columns * 2];
        pack_row(&[1.0, 2.0, 3.0], Encoding::Bf16, &mut packed).expect("pack bf16");
        packed[2..4].copy_from_slice(&0x7fc0_u16.to_le_bytes());
        let source = SliceSource {
            rows: 1,
            columns,
            packed,
            calls: AtomicUsize::new(0),
            max_read: AtomicUsize::new(0),
        };
        let matrix = Matrix::new(1, columns, Encoding::Bf16).expect("matrix");
        let mut input_values = vec![1.0_f32; columns];
        let mut output_values = vec![0.0_f32; 1];
        {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_values);
            let error = linear(&mut executor, &matrix, &source, &input, &mut output)
                .expect_err("nonfinite bf16 weight must fail");
            assert_eq!(error, GemvError::Linear(LinearError::NonFiniteWeights));
        }
        assert_eq!(executor.available_slots(), 2);

        let columns = 32_usize;
        let mut packed = build_packed(1, columns, &CaseEncoding::Affine { bits: 4, group: 64 });
        packed[0..2].copy_from_slice(&0x7c00_u16.to_le_bytes());
        let source = SliceSource {
            rows: 1,
            columns,
            packed,
            calls: AtomicUsize::new(0),
            max_read: AtomicUsize::new(0),
        };
        let matrix =
            Matrix::new(1, columns, Encoding::Affine { bits: 4, group: 64 }).expect("matrix");
        let mut input_values = vec![1.0_f32; columns];
        let mut output_values = vec![0.0_f32; 1];
        {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_values);
            let error = linear(&mut executor, &matrix, &source, &input, &mut output)
                .expect_err("nonfinite q4 scale must fail");
            assert_eq!(error, GemvError::Linear(LinearError::NonFiniteWeights));
        }
        assert_eq!(executor.available_slots(), 2);

        let mut packed = build_packed(1, 32, &CaseEncoding::Affine { bits: 4, group: 64 });
        packed[0..2].copy_from_slice(&0x8000_u16.to_le_bytes());
        let source = SliceSource {
            rows: 1,
            columns: 32,
            packed,
            calls: AtomicUsize::new(0),
            max_read: AtomicUsize::new(0),
        };
        let matrix = Matrix::new(1, 32, Encoding::Affine { bits: 4, group: 64 }).expect("matrix");
        let mut input_values = vec![1.0_f32; 32];
        let mut output_values = vec![0.0_f32; 1];
        {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_values);
            let error = linear(&mut executor, &matrix, &source, &input, &mut output)
                .expect_err("negative q4 scale must fail");
            assert_eq!(error, GemvError::Linear(LinearError::NonFiniteWeights));
        }
        assert_eq!(executor.available_slots(), 2);
    }

    #[test]
    fn caps_tile_rows_at_device_workgroup_limit() {
        let columns = 1_usize;
        let rows = 70_000_usize;
        let packed = build_packed(rows, columns, &CaseEncoding::Bf16);
        let source = SliceSource {
            rows,
            columns,
            packed,
            calls: AtomicUsize::new(0),
            max_read: AtomicUsize::new(0),
        };
        let matrix = Matrix::new(rows, columns, Encoding::Bf16).expect("matrix");
        let mut executor = GemvExecutor::open(300_000).expect("open executor");
        let mut input_values = vec![input_value(0)];
        let guard = f32::from_bits(OUTPUT_GUARD_BITS);
        let mut output_storage = vec![guard; rows + 2];
        let stats = {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_storage[..rows]);
            let ticket = linear(&mut executor, &matrix, &source, &input, &mut output)
                .expect("large row count succeeds");
            let stats = (
                ticket.tiles(),
                ticket.transfer_bytes(),
                ticket.max_in_flight(),
            );
            ticket.wait().expect("wait");
            stats
        };
        assert_eq!(stats.0, 2);
        assert_eq!(stats.1, rows * 2);
        assert_eq!(stats.2, 2);
        assert_eq!(source.max_read.load(Ordering::Relaxed), 65_535 * 2);
        assert_eq!(output_storage[rows].to_bits(), OUTPUT_GUARD_BITS);
        let mut decoded = vec![0.0_f32; 1];
        let last_row = rows - 1;
        let row_bytes = 2_usize;
        unpack_row(
            &source.packed[last_row * row_bytes..(last_row + 1) * row_bytes],
            columns,
            Encoding::Bf16,
            &mut decoded,
        )
        .expect("decode last weight");
        let expected = decoded[0] * input_value(0);
        assert!((output_storage[last_row] - expected).abs() <= 1e-4);
    }

    #[test]
    fn rejects_nonzero_padding_for_three_and_six_bit_affine_rows() {
        let mut executor = GemvExecutor::open(SLOT_BYTES).expect("open executor");
        for (bits, code_bytes) in [(3_u8, 24_usize), (6_u8, 48_usize)] {
            let columns = 3_usize;
            let row_bytes = 4 + code_bytes;
            let mut packed = vec![0_u8; row_bytes];
            packed[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
            packed[2..4].copy_from_slice(&0_u16.to_le_bytes());
            let padding_bit = 3 * usize::from(bits);
            let padding_byte = 4 + padding_bit / 8;
            packed[padding_byte] |= 1 << (padding_bit % 8);
            let source = SliceSource {
                rows: 1,
                columns,
                packed,
                calls: AtomicUsize::new(0),
                max_read: AtomicUsize::new(0),
            };
            let matrix =
                Matrix::new(1, columns, Encoding::Affine { bits, group: 64 }).expect("matrix");
            let mut input_values = vec![1.0_f32; columns];
            let mut output_values = vec![0.0_f32; 1];
            {
                let input = Activations::new(&mut input_values);
                let mut output = Activations::new(&mut output_values);
                let error = linear(&mut executor, &matrix, &source, &input, &mut output)
                    .expect_err("nonzero affine padding must fail");
                assert_eq!(error, GemvError::Linear(LinearError::InvalidSource));
            }
            assert_eq!(executor.available_slots(), 2);
        }
    }

    #[test]
    fn q4_subnormal_scale_decodes_exactly_against_oracle() {
        let columns = 8_usize;
        let values = [0.0_f32, 1e-5, -2e-5, 3e-5, -4e-5, 5e-5, -1e-5, 2e-5];
        let encoding = Encoding::Affine { bits: 4, group: 64 };
        let row_bytes = encoding.row_bytes(columns).expect("row bytes");
        let mut packed = vec![0_u8; row_bytes];
        pack_row(&values, encoding, &mut packed).expect("pack subnormal affine");
        let scale_bits = u16::from_le_bytes([packed[0], packed[1]]);
        assert_eq!((scale_bits >> 10) & 0x1f, 0, "test needs subnormal scale");
        assert_ne!(scale_bits & 0x7fff, 0);
        let source = SliceSource {
            rows: 1,
            columns,
            packed,
            calls: AtomicUsize::new(0),
            max_read: AtomicUsize::new(0),
        };
        let matrix =
            Matrix::new(1, columns, Encoding::Affine { bits: 4, group: 64 }).expect("matrix");
        let mut input_values = vec![1.0_f32; columns];
        let mut output_values = [f32::from_bits(OUTPUT_GUARD_BITS); 3];
        let mut executor = GemvExecutor::open(64).expect("open executor");
        {
            let input = Activations::new(&mut input_values);
            let mut output = Activations::new(&mut output_values[..1]);
            let ticket = linear(&mut executor, &matrix, &source, &input, &mut output)
                .expect("subnormal affine linear");
            ticket.wait().expect("wait");
        }
        let mut decoded = vec![0.0_f32; columns];
        unpack_row(
            &source.packed,
            columns,
            Encoding::Affine { bits: 4, group: 64 },
            &mut decoded,
        )
        .expect("decode oracle");
        let expected: f32 = decoded.iter().sum();
        assert!(
            (output_values[0] - expected).abs() <= 1e-7,
            "subnormal decode mismatch: actual={} expected={expected}",
            output_values[0]
        );
        assert_eq!(output_values[1].to_bits(), OUTPUT_GUARD_BITS);
        assert_eq!(output_values[2].to_bits(), OUTPUT_GUARD_BITS);
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn gemv_requires_macos() {
    assert_eq!(
        breeze_metal::Device::open().err(),
        Some(breeze_metal::MetalError::UnsupportedPlatform)
    );
}
