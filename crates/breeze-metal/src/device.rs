//! Safe Metal device and embedded compute pipeline.

use crate::MetalError;
#[cfg(target_os = "macos")]
use crate::queue::{Backend, Queue};

#[cfg(target_os = "macos")]
use std::future::Future;
#[cfg(target_os = "macos")]
use std::pin::pin;
#[cfg(target_os = "macos")]
use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(target_os = "macos")]
use std::sync::mpsc;
#[cfg(target_os = "macos")]
use std::task::{Context, Poll, Wake, Waker};

#[cfg(target_os = "macos")]
struct ThreadWake {
    thread: std::thread::Thread,
}

#[cfg(target_os = "macos")]
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.thread.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.thread.unpark();
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake {
        thread: std::thread::current(),
    }));
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::park(),
        }
    }
}

/// Safe lease around one GPU buffer.
#[cfg(target_os = "macos")]
pub struct MetalBuffer {
    raw: wgpu::Buffer,
    size: u64,
}

#[cfg(target_os = "macos")]
impl MetalBuffer {
    /// Buffer size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    pub(crate) fn raw(&self) -> &wgpu::Buffer {
        &self.raw
    }
}

#[cfg(target_os = "macos")]
/// Per-submission completion callback for the Metal backend.
pub struct MetalCompletion {
    receiver: mpsc::Receiver<()>,
}

#[cfg(target_os = "macos")]
impl MetalCompletion {
    pub(crate) fn from_receiver(receiver: mpsc::Receiver<()>) -> Self {
        Self { receiver }
    }
}

#[cfg(target_os = "macos")]
pub struct MetalBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    max_workgroups: u32,
    gemv: crate::gemv::GemvPipelines,
    _ple: crate::ple::PlePipelines,
    _gdn: crate::gdn::GdnPipelines,
    _qsa: crate::qsa::QsaPipelines,
    _routing: crate::routing::RoutingPipelines,
}

#[cfg(target_os = "macos")]
impl MetalBackend {
    fn open() -> Result<Self, MetalError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..Default::default()
        });
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .map_err(|error| MetalError::NoAdapter(format!("{error}")))?;
        if adapter.get_info().backend != wgpu::Backend::Metal {
            return Err(MetalError::NoAdapter(String::from("adapter is not Metal")));
        }
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("breeze-metal"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|error| MetalError::DeviceRequest(format!("{error}")))?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-copy"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/copy.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-copy"),
            layout: None,
            module: &shader,
            entry_point: Some("copy"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = block_on(device.pop_error_scope()) {
            return Err(MetalError::Shader(format!("{error}")));
        }
        let gemv = crate::gemv::GemvPipelines::new(&device)?;
        let ple = crate::ple::PlePipelines::new(&device)?;
        let gdn = crate::gdn::GdnPipelines::new(&device)?;
        let qsa = crate::qsa::QsaPipelines::new(&device)?;
        let routing = crate::routing::RoutingPipelines::new(&device)?;
        let bind_group_layout = pipeline.get_bind_group_layout(0);
        let max_workgroups = device.limits().max_compute_workgroups_per_dimension;
        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            max_workgroups,
            gemv,
            _ple: ple,
            _gdn: gdn,
            _qsa: qsa,
            _routing: routing,
        })
    }
}

#[cfg(target_os = "macos")]
impl Backend for MetalBackend {
    type Buffer = MetalBuffer;
    type Completion = MetalCompletion;

    fn submit_copy(
        &self,
        input: &Self::Buffer,
        output: &Self::Buffer,
        elements: u32,
    ) -> Result<Self::Completion, MetalError> {
        if elements == 0 || elements > self.max_workgroups {
            return Err(MetalError::InvalidDispatch);
        }
        let element_bytes = u64::from(elements)
            .checked_mul(4)
            .ok_or(MetalError::InvalidDispatch)?;
        if element_bytes > input.size || element_bytes > output.size {
            return Err(MetalError::InvalidDispatch);
        }
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("breeze-copy"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.raw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.raw.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("breeze-copy"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("breeze-copy"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(elements, 1, 1);
        }
        let _submission = self.queue.submit(Some(encoder.finish()));
        let (sender, receiver) = mpsc::channel();
        self.queue.on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        Ok(MetalCompletion { receiver })
    }

    fn wait(&self, completion: &Self::Completion) -> Result<(), MetalError> {
        loop {
            match completion.receiver.try_recv() {
                Ok(()) => return Ok(()),
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err(MetalError::Backend(String::from(
                        "completion callback dropped",
                    )));
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
            self.device
                .poll(wgpu::PollType::Wait)
                .map_err(|error| MetalError::Backend(format!("{error}")))?;
        }
    }

    fn try_complete(&self, completion: &Self::Completion) -> bool {
        let _ = self.device.poll(wgpu::PollType::Poll);
        matches!(completion.receiver.try_recv(), Ok(()))
    }

    fn submit_gemv(
        &self,
        weights: &Self::Buffer,
        input: &Self::Buffer,
        output: &Self::Buffer,
        params: &Self::Buffer,
        dispatch: &crate::queue::GemvDispatch,
    ) -> Result<Self::Completion, MetalError> {
        self.gemv.submit(&crate::gemv::GemvSubmission {
            device: &self.device,
            queue: &self.queue,
            weights,
            input,
            output,
            params,
            dispatch,
            max_workgroups: self.max_workgroups,
        })
    }
}

/// Safe Metal device and its single ordered queue.
#[cfg(target_os = "macos")]
pub struct Device {
    queue: Queue<MetalBackend>,
    buffer_allocations: AtomicU64,
}

#[cfg(target_os = "macos")]
impl Device {
    /// Open the default Metal adapter and validate the embedded shader.
    pub fn open() -> Result<Self, MetalError> {
        Ok(Self {
            queue: Queue::new(MetalBackend::open()?),
            buffer_allocations: AtomicU64::new(0),
        })
    }

    /// Number of caller-created storage buffers allocated through this device.
    pub fn buffer_allocations(&self) -> u64 {
        self.buffer_allocations.load(Ordering::Relaxed)
    }

    /// Adapter-required offset alignment for storage buffer bindings.
    pub fn min_storage_buffer_offset_alignment(&self) -> u64 {
        u64::from(
            self.queue
                .backend()
                .device
                .limits()
                .min_storage_buffer_offset_alignment,
        )
    }

    /// Borrow the ordered queue.
    pub fn queue(&self) -> &Queue<MetalBackend> {
        &self.queue
    }

    /// Maximum storage-buffer binding size reported by the adapter.
    pub fn max_buffer_binding_size(&self) -> u64 {
        u64::from(
            self.queue
                .backend()
                .device
                .limits()
                .max_storage_buffer_binding_size,
        )
    }

    /// Maximum compute workgroups in one dispatch dimension.
    pub fn max_workgroups(&self) -> u32 {
        self.queue.backend().max_workgroups
    }

    /// Allocate a storage buffer initialized with `initial` and zero padding.
    pub fn create_buffer(&self, size: u64, initial: &[u8]) -> Result<MetalBuffer, MetalError> {
        if size == 0 || size % 4 != 0 {
            return Err(MetalError::InvalidBuffer(String::from(
                "size must be a positive multiple of 4",
            )));
        }
        if initial.len() as u64 > size {
            return Err(MetalError::InvalidBuffer(String::from(
                "initial bytes exceed buffer size",
            )));
        }
        let backend = self.queue.backend();
        if size > backend.device.limits().max_buffer_size
            || size > u64::from(backend.device.limits().max_storage_buffer_binding_size)
        {
            return Err(MetalError::InvalidBuffer(String::from(
                "size exceeds device buffer or binding limit",
            )));
        }
        let raw = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("breeze-buffer"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        if !initial.is_empty() {
            let remainder = initial.len() % 4;
            if remainder == 0 {
                backend.queue.write_buffer(&raw, 0, initial);
            } else {
                let padded_len = initial.len() + (4 - remainder);
                let mut padded = vec![0_u8; padded_len];
                padded[..initial.len()].copy_from_slice(initial);
                backend.queue.write_buffer(&raw, 0, &padded);
            }
        }
        self.buffer_allocations.fetch_add(1, Ordering::Relaxed);
        Ok(MetalBuffer { raw, size })
    }

    /// Copy a buffer range to the host with a bounded readback transfer.
    pub(crate) fn read_buffer_range(
        &self,
        buffer: &MetalBuffer,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, MetalError> {
        let end = offset
            .checked_add(size)
            .ok_or_else(|| MetalError::Readback(String::from("read range overflow")))?;
        if end > buffer.size {
            return Err(MetalError::Readback(String::from(
                "read range exceeds buffer size",
            )));
        }
        if size == 0 {
            return Ok(Vec::new());
        }
        let aligned_offset = offset - (offset % 4);
        let prefix = usize::try_from(offset - aligned_offset)
            .map_err(|_| MetalError::Readback(String::from("alignment does not fit host")))?;
        let aligned_size = (offset - aligned_offset)
            .checked_add(size)
            .and_then(|value| value.checked_add(3))
            .map(|value| value / 4 * 4)
            .ok_or_else(|| MetalError::Readback(String::from("read range overflow")))?;
        if aligned_offset
            .checked_add(aligned_size)
            .is_none_or(|value| value > buffer.size)
        {
            return Err(MetalError::Readback(String::from(
                "aligned read range exceeds buffer size",
            )));
        }
        let backend = self.queue.backend();
        let staging = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("breeze-readback"),
            size: aligned_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("breeze-readback"),
            });
        encoder.copy_buffer_to_buffer(&buffer.raw, aligned_offset, &staging, 0, aligned_size);
        backend.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        backend
            .device
            .poll(wgpu::PollType::Wait)
            .map_err(|error| MetalError::Readback(format!("device poll failed: {error:?}")))?;
        receiver
            .recv()
            .map_err(|_| MetalError::Readback(String::from("map callback dropped")))?
            .map_err(|error| MetalError::Readback(format!("map failed: {error:?}")))?;
        let view = slice.get_mapped_range();
        let requested = usize::try_from(size)
            .map_err(|_| MetalError::Readback(String::from("read size does not fit host")))?;
        if prefix + requested > view.len() {
            return Err(MetalError::Readback(String::from(
                "read slice exceeds aligned backing",
            )));
        }
        let mut output = Vec::with_capacity(requested);
        output.extend_from_slice(&view[prefix..prefix + requested]);
        drop(view);
        staging.unmap();
        Ok(output)
    }

    /// Copy a buffer to the host with a bounded readback transfer.
    pub fn read_buffer(&self, buffer: &MetalBuffer) -> Result<Vec<u8>, MetalError> {
        let backend = self.queue.backend();
        let size = usize::try_from(buffer.size)
            .map_err(|_| MetalError::Readback(String::from("buffer size does not fit host")))?;
        let staging = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("breeze-readback"),
            size: buffer.size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("breeze-readback"),
            });
        encoder.copy_buffer_to_buffer(&buffer.raw, 0, &staging, 0, buffer.size);
        backend.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        backend
            .device
            .poll(wgpu::PollType::Wait)
            .map_err(|error| MetalError::Readback(format!("{error}")))?;
        receiver
            .recv()
            .map_err(|_| MetalError::Readback(String::from("map callback dropped")))?
            .map_err(|error| MetalError::Readback(format!("{error}")))?;
        let view = slice.get_mapped_range();
        let mut output = vec![0_u8; size];
        output.copy_from_slice(&view[..]);
        drop(view);
        staging.unmap();
        Ok(output)
    }

    pub(crate) fn write_buffer(
        &self,
        buffer: &MetalBuffer,
        offset: u64,
        data: &[u8],
    ) -> Result<(), MetalError> {
        if offset % 4 != 0 || data.len() % 4 != 0 {
            return Err(MetalError::InvalidBuffer(String::from(
                "write offset and length must be word aligned",
            )));
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| MetalError::InvalidBuffer(String::from("write range overflow")))?;
        if end > buffer.size {
            return Err(MetalError::InvalidBuffer(String::from(
                "write exceeds buffer size",
            )));
        }
        self.queue
            .backend()
            .queue
            .write_buffer(&buffer.raw, offset, data);
        Ok(())
    }
}

/// Non-Metal platforms cannot open the Metal adapter.
#[cfg(not(target_os = "macos"))]
pub struct Device;

#[cfg(not(target_os = "macos"))]
impl Device {
    /// Opening Metal is unsupported on this platform.
    pub fn open() -> Result<Self, MetalError> {
        Err(MetalError::UnsupportedPlatform)
    }
}
