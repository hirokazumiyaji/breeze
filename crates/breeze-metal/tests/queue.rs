use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use breeze_metal::{Backend, Batch, Device, MetalError, Queue};

static PORTABLE_INPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static PORTABLE_OUTPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static FAILED_INPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static FAILED_OUTPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static MISSING_INPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static MISSING_OUTPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static REUSE_INPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static REUSE_OUTPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static WAIT_INPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
static WAIT_OUTPUT_DROPS: AtomicUsize = AtomicUsize::new(0);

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
    fail: AtomicBool,
    soft_fail: AtomicBool,
}

impl FakeBackend {
    fn finish(&self) {
        self.complete.store(true, Ordering::SeqCst);
    }

    fn fail_next(&self) {
        self.fail.store(true, Ordering::SeqCst);
    }

    fn soft_fail_next(&self) {
        self.soft_fail.store(true, Ordering::SeqCst);
    }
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
        if self.fail.load(Ordering::SeqCst) {
            return Err(MetalError::CompletionFailed);
        }
        if self.soft_fail.load(Ordering::SeqCst) {
            return Err(MetalError::Backend(String::from("transient poll error")));
        }
        Ok(())
    }

    fn try_complete(&self, _completion: &Self::Completion) -> bool {
        self.complete.load(Ordering::SeqCst)
    }
}

fn fake_batch(
    input_counter: &'static AtomicUsize,
    output_counter: &'static AtomicUsize,
) -> Batch<FakeBackend> {
    Batch::new(
        "copy",
        FakeBuffer {
            drops: input_counter,
        },
        FakeBuffer {
            drops: output_counter,
        },
        3,
    )
}

#[test]
fn pending_batch_retains_input_after_client_cancellation() {
    PORTABLE_INPUT_DROPS.store(0, Ordering::SeqCst);
    PORTABLE_OUTPUT_DROPS.store(0, Ordering::SeqCst);
    let queue = Queue::new(FakeBackend {
        complete: AtomicBool::new(false),
        fail: AtomicBool::new(false),
        soft_fail: AtomicBool::new(false),
    });
    let ticket = queue
        .submit(fake_batch(&PORTABLE_INPUT_DROPS, &PORTABLE_OUTPUT_DROPS))
        .expect("submit");
    drop(ticket);
    assert_eq!(PORTABLE_INPUT_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(PORTABLE_OUTPUT_DROPS.load(Ordering::SeqCst), 0);
    queue.collect_completed().expect("collect while pending");
    assert_eq!(PORTABLE_INPUT_DROPS.load(Ordering::SeqCst), 0);
    queue.backend().finish();
    queue.collect_completed().expect("collect after completion");
    assert_eq!(PORTABLE_INPUT_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(PORTABLE_OUTPUT_DROPS.load(Ordering::SeqCst), 1);
}

#[test]
fn simulated_failed_completion_returns_error_and_releases_leases() {
    FAILED_INPUT_DROPS.store(0, Ordering::SeqCst);
    FAILED_OUTPUT_DROPS.store(0, Ordering::SeqCst);
    let queue = Queue::new(FakeBackend {
        complete: AtomicBool::new(false),
        fail: AtomicBool::new(false),
        soft_fail: AtomicBool::new(false),
    });
    queue.backend().fail_next();
    let ticket = queue
        .submit(fake_batch(&FAILED_INPUT_DROPS, &FAILED_OUTPUT_DROPS))
        .expect("submit");
    assert_eq!(ticket.wait(), Err(MetalError::CompletionFailed));
    assert_eq!(FAILED_INPUT_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(FAILED_OUTPUT_DROPS.load(Ordering::SeqCst), 1);
}

#[test]
fn ticket_success_paths_release_or_reuse_leases() {
    REUSE_INPUT_DROPS.store(0, Ordering::SeqCst);
    REUSE_OUTPUT_DROPS.store(0, Ordering::SeqCst);
    let queue = Queue::new(FakeBackend {
        complete: AtomicBool::new(false),
        fail: AtomicBool::new(false),
        soft_fail: AtomicBool::new(false),
    });
    let ticket = queue
        .submit(fake_batch(&REUSE_INPUT_DROPS, &REUSE_OUTPUT_DROPS))
        .expect("submit");
    let (input, output) = ticket.wait_buffers().expect("wait buffers");
    assert_eq!(REUSE_INPUT_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(REUSE_OUTPUT_DROPS.load(Ordering::SeqCst), 0);
    drop(input);
    drop(output);
    assert_eq!(REUSE_INPUT_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(REUSE_OUTPUT_DROPS.load(Ordering::SeqCst), 1);

    WAIT_INPUT_DROPS.store(0, Ordering::SeqCst);
    WAIT_OUTPUT_DROPS.store(0, Ordering::SeqCst);
    let ticket = queue
        .submit(fake_batch(&WAIT_INPUT_DROPS, &WAIT_OUTPUT_DROPS))
        .expect("submit");
    ticket.wait().expect("wait");
    assert_eq!(WAIT_INPUT_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(WAIT_OUTPUT_DROPS.load(Ordering::SeqCst), 1);
}

#[test]
fn nonterminal_wait_error_keeps_leases_until_completion() {
    static SOFT_INPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
    static SOFT_OUTPUT_DROPS: AtomicUsize = AtomicUsize::new(0);
    SOFT_INPUT_DROPS.store(0, Ordering::SeqCst);
    SOFT_OUTPUT_DROPS.store(0, Ordering::SeqCst);
    let queue = Queue::new(FakeBackend {
        complete: AtomicBool::new(false),
        fail: AtomicBool::new(false),
        soft_fail: AtomicBool::new(false),
    });
    queue.backend().soft_fail_next();
    let ticket = queue
        .submit(fake_batch(&SOFT_INPUT_DROPS, &SOFT_OUTPUT_DROPS))
        .expect("submit");
    assert_eq!(
        ticket.wait(),
        Err(MetalError::Backend(String::from("transient poll error")))
    );
    assert_eq!(SOFT_INPUT_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(SOFT_OUTPUT_DROPS.load(Ordering::SeqCst), 0);
    assert_eq!(queue.pending_count().expect("pending"), 1);
    queue.collect_completed().expect("collect before finish");
    assert_eq!(SOFT_INPUT_DROPS.load(Ordering::SeqCst), 0);
    queue.backend().finish();
    queue.collect_completed().expect("collect after finish");
    assert_eq!(SOFT_INPUT_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(SOFT_OUTPUT_DROPS.load(Ordering::SeqCst), 1);
    assert_eq!(queue.pending_count().expect("pending"), 0);
}

#[test]
fn missing_pipeline_name_is_rejected() {
    let queue = Queue::new(FakeBackend {
        complete: AtomicBool::new(false),
        fail: AtomicBool::new(false),
        soft_fail: AtomicBool::new(false),
    });
    let batch = Batch::new(
        "",
        FakeBuffer {
            drops: &MISSING_INPUT_DROPS,
        },
        FakeBuffer {
            drops: &MISSING_OUTPUT_DROPS,
        },
        3,
    );
    assert_eq!(queue.submit(batch).err(), Some(MetalError::MissingPipeline));
    let unknown = Batch::new(
        "unknown",
        FakeBuffer {
            drops: &MISSING_INPUT_DROPS,
        },
        FakeBuffer {
            drops: &MISSING_OUTPUT_DROPS,
        },
        3,
    );
    assert_eq!(
        queue.submit(unknown).err(),
        Some(MetalError::UnknownPipeline)
    );
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use breeze_metal::Ticket;
    use breeze_metal::device::MetalBackend;

    fn read_after_wait(
        device: &Device,
        ticket: Ticket<'_, MetalBackend>,
    ) -> Result<Vec<u32>, MetalError> {
        let output = ticket.wait_output()?;
        let bytes = device.read_buffer(&output)?;
        let mut values = Vec::new();
        for chunk in bytes.chunks_exact(4) {
            values.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(values)
    }

    #[test]
    fn copies_three_elements_with_guard_bytes() {
        let device = Device::open().expect("open Metal device");
        let input = device
            .create_buffer(16, &[3, 0, 0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 9, 0, 0, 0])
            .expect("input buffer");
        let output = device
            .create_buffer(16, &[7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0])
            .expect("output buffer");
        let ticket = device
            .queue()
            .submit(Batch::new("copy", input, output, 3))
            .expect("submit copy");
        let values = read_after_wait(&device, ticket).expect("read output");
        assert_eq!(&values[..3], &[3, 1, 4]);
        assert_eq!(values[3], 7);
    }

    #[test]
    fn metal_rejects_missing_pipeline_name() {
        let device = Device::open().expect("open Metal device");
        let input = device
            .create_buffer(4, &[1, 0, 0, 0])
            .expect("input buffer");
        let output = device
            .create_buffer(4, &[0, 0, 0, 0])
            .expect("output buffer");
        let error = device
            .queue()
            .submit(Batch::new("", input, output, 1))
            .err()
            .expect("missing pipeline must fail");
        assert_eq!(error, MetalError::MissingPipeline);
    }

    #[test]
    fn metal_cancelled_ticket_retires_after_completion() {
        let device = Device::open().expect("open Metal device");
        let input = device
            .create_buffer(16, &[3, 0, 0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 9, 0, 0, 0])
            .expect("input buffer");
        let output = device
            .create_buffer(16, &[7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0])
            .expect("output buffer");
        let ticket = device
            .queue()
            .submit(Batch::new("copy", input, output, 3))
            .expect("submit copy");
        assert_eq!(device.queue().pending_count().expect("pending"), 1);
        drop(ticket);
        assert_eq!(device.queue().pending_count().expect("pending"), 1);
        let mut retired = false;
        for _ in 0..1000 {
            device
                .queue()
                .collect_completed()
                .expect("collect completed");
            if device.queue().pending_count().expect("pending") == 0 {
                retired = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(retired, "cancelled batch should retire after completion");
    }

    #[test]
    fn metal_buffer_validation_padding_and_dispatch_limits() {
        let device = Device::open().expect("open Metal device");
        let padded = device
            .create_buffer(8, &[1, 2, 3])
            .expect("unaligned initial bytes");
        let bytes = device.read_buffer(&padded).expect("read padded");
        assert_eq!(bytes, [1, 2, 3, 0, 0, 0, 0, 0]);
        assert!(matches!(
            device.create_buffer(0, &[]),
            Err(MetalError::InvalidBuffer(_))
        ));
        assert!(matches!(
            device.create_buffer(6, &[]),
            Err(MetalError::InvalidBuffer(_))
        ));
        assert!(matches!(
            device.create_buffer(4, &[1, 2, 3, 4, 5]),
            Err(MetalError::InvalidBuffer(_))
        ));
        assert!(matches!(
            device.create_buffer(1_u64 << 40, &[]),
            Err(MetalError::InvalidBuffer(_))
        ));
        let input = device
            .create_buffer(4, &[1, 0, 0, 0])
            .expect("input buffer");
        let output = device
            .create_buffer(4, &[0, 0, 0, 0])
            .expect("output buffer");
        assert_eq!(
            device
                .queue()
                .submit(Batch::new("copy", input, output, 0))
                .err(),
            Some(MetalError::InvalidDispatch)
        );
        let input = device
            .create_buffer(4, &[1, 0, 0, 0])
            .expect("input buffer");
        let output = device
            .create_buffer(4, &[0, 0, 0, 0])
            .expect("output buffer");
        assert_eq!(
            device
                .queue()
                .submit(Batch::new("copy", input, output, 2))
                .err(),
            Some(MetalError::InvalidDispatch)
        );
    }

    #[test]
    fn metal_reuses_buffers_after_wait_buffers() {
        let device = Device::open().expect("open Metal device");
        let input = device
            .create_buffer(16, &[3, 0, 0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 9, 0, 0, 0])
            .expect("input buffer");
        let output = device
            .create_buffer(16, &[7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0])
            .expect("output buffer");
        let ticket = device
            .queue()
            .submit(Batch::new("copy", input, output, 3))
            .expect("submit copy");
        let (input, output) = ticket.wait_buffers().expect("wait buffers");
        let ticket = device
            .queue()
            .submit(Batch::new("copy", input, output, 3))
            .expect("second submit");
        let values = read_after_wait(&device, ticket).expect("read output");
        assert_eq!(&values[..3], &[3, 1, 4]);
        assert_eq!(values[3], 7);
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn metal_open_reports_unsupported_platform() {
    assert_eq!(Device::open().err(), Some(MetalError::UnsupportedPlatform));
}
