//! GPU-resident Muse Glimmer 1.5 forward used by the Metal execution path.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::Arc;
use std::sync::mpsc::TryRecvError;
use std::task::{Context, Poll, Wake, Waker};
use std::time::Duration;

use breeze_models::muse_glimmer::config::{LayerType, MuseGlimmerConfig};
use breeze_models::muse_glimmer::weights::{MuseLayerWeights, MuseMatrix};
use breeze_models::{
    CANDIDATES, Candidate, Checkpoint, FULL, Logits, Model, ModelError, SLIDING, SharedCache, Tile,
};

use crate::backend::BackendError;
use crate::generate::{PREFILL_BATCH, PROMPT_TILE, next_batch};
use crate::muse_backend::{load_config, load_weights_for_directory, with_tokenizer};
use crate::muse_draft::SELECTOR_RANK;
use crate::muse_gguf::{
    GGML_TYPE_Q4_K, GgufFile, StoredMatrix, find_file, find_gguf, load_draft, read_weights,
    read_word,
};
use crate::muse_metal::AffineMatrix;
use crate::muse_tokenizer::MuseTokenizer;
use crate::pictures::Picture;
use breeze_msl::AttentionLayout;
use draft::DraftGpu;
use vision::Vision;

mod draft;
mod vision;

// PollType::Wait checks once per millisecond, which delays every token.
const POLL_INTERVAL: Duration = Duration::from_micros(20);
// Checking one token takes almost as long as checking a tile of eight.
const VERIFY_BATCH: usize = 8;
const ATTENTION_TILE: u32 = 8;
const ATTENTION_HEAD_DIM: usize = 128;
// Attention sums exp(score) in FP32, which overflows near exp(88).
const MAX_ATTENTION_SCORE: f32 = 64.0;
const AFFINE_TILE: u32 = 8;
const Q4K_TILE_ROWS: usize = 64;
/// Whole heads, because their rows change places on the way.
const UPLOAD_ROWS: usize = ATTENTION_HEAD_DIM;
const Q4K_VEC4S_PER_BLOCK: usize = 576;
const Q4K_BATCH_ROWS: u32 = 16;
const Q4K_BATCH_TOKENS: u32 = 8;
// Decode slows down when one dispatch launches more warps than the GPU can hold.
const Q4K_CHUNK_ROWS: usize = 19_968;
// Each row takes one of the 65,535 workgroups that a dispatch allows. Multiples
// of 64 rows keep the binding offsets aligned.
const AFFINE_CHUNK_ROWS: usize = 65_472;
const LANES_SOURCE: &str = include_str!("../shaders/lanes.wgsl");
const Q4K_DECODE_SOURCE: &str = include_str!("../shaders/q4k_decode.wgsl");
const PACK_SOURCE: &str = include_str!("../shaders/pack.wgsl");
const AFFINE_SOURCE: &str = include_str!("../shaders/affine4.wgsl");
const RMS_NORM_SOURCE: &str = concat!(
    include_str!("../shaders/batch.wgsl"),
    include_str!("../shaders/rms_norm.wgsl")
);
const RMS_NORM_PAIR_SOURCE: &str = include_str!("../shaders/rms_norm_pair.wgsl");
const QK_ROPE_KV_SOURCE: &str = concat!(
    include_str!("../shaders/batch.wgsl"),
    include_str!("../shaders/qk_rope_kv.wgsl")
);
const ATTENTION_SOURCE: &str = concat!(
    include_str!("../shaders/batch.wgsl"),
    include_str!("../shaders/attention.wgsl")
);
const SILU_MUL_SOURCE: &str = include_str!("../shaders/silu_mul.wgsl");

struct ThreadWake {
    thread: std::thread::Thread,
}

impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.thread.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.thread.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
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

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn open_gpu(f16: bool) -> Result<Gpu, BackendError> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL,
        ..Default::default()
    });
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .map_err(|error| BackendError::Budget(format!("Metal adapter failed: {error}")))?;
    if adapter.get_info().backend != wgpu::Backend::Metal {
        return Err(BackendError::Budget(String::from(
            "Metal adapter is unavailable",
        )));
    }
    let mut required_features = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS
        | wgpu::Features::SUBGROUP
        | wgpu::Features::MSL_SHADER_PASSTHROUGH;
    required_features.set(wgpu::Features::SHADER_F16, f16);
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("breeze-muse-gpu"),
        required_features,
        required_limits: wgpu::Limits {
            max_compute_workgroup_storage_size: 20 * 1024,
            max_compute_invocations_per_workgroup: 512,
            max_compute_workgroup_size_x: 512,
            max_buffer_size: adapter.limits().max_buffer_size,
            max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
            ..wgpu::Limits::default()
        },
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|error| BackendError::Budget(format!("Metal device failed: {error}")))?;
    Ok(Gpu { device, queue })
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: if read_only {
                wgpu::BufferBindingType::Storage { read_only: true }
            } else {
                wgpu::BufferBindingType::Storage { read_only: false }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn compute_layout(
    device: &wgpu::Device,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("breeze-muse-gpu-layout"),
        entries,
    })
}

fn compute_pipeline(
    device: &wgpu::Device,
    source: &str,
    entry: &str,
    layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline, BackendError> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    Ok(module_pipeline(device, &shader, entry, layout))
}

fn module_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    entry: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::ComputePipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&pipeline_layout),
        module: shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn create_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: usize,
    usage: wgpu::BufferUsages,
    data: &[u8],
) -> wgpu::Buffer {
    let size = size.max(4).div_ceil(4) * 4;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("breeze-muse-gpu-buffer"),
        size: size as u64,
        usage,
        mapped_at_creation: false,
    });
    if !data.is_empty() {
        queue.write_buffer(&buffer, 0, data);
    }
    buffer
}

fn binding<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn make_bind_group<'a>(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    entries: &[wgpu::BindGroupEntry<'a>],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("breeze-muse-gpu-bind"),
        layout,
        entries,
    })
}

/// Binds the buffers in the order of their binding numbers.
fn bind_buffers(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let numbered = (0..)
        .zip(buffers)
        .map(|(number, buffer)| binding(number, buffer));
    make_bind_group(device, layout, &numbered.collect::<Vec<_>>())
}

/// Puts each two neighboring columns of the four 8-column groups side by side.
fn column_pairs(codes: &[u8; 32]) -> [[[u8; 2]; 8]; 2] {
    let pairs = codes.as_chunks::<2>().0;
    std::array::from_fn(|word| std::array::from_fn(|i| pairs[i % 4 * 4 + word * 2 + i / 4]))
}

/// Puts the rows of a tile where the Q4_K kernels look for them.
fn arrange_rows(rows: &[u8], blocks: usize, tile: &mut [u8]) {
    for (index, row) in rows.chunks_exact(blocks * 144).enumerate() {
        let (group, within) = (index / 8, index % 8);
        let (pair, parity) = (within / 2, within % 2);
        let vectors = tile.as_chunks_mut::<16>().0;
        let targets = vectors.as_chunks_mut::<Q4K_VEC4S_PER_BLOCK>().0;
        for (block, target) in row.as_chunks::<144>().0.iter().zip(targets) {
            target[group * 8 + parity * 4 + pair].copy_from_slice(&block[..16]);
            for (half, codes) in block[16..].as_chunks::<32>().0.iter().enumerate() {
                for (i, word) in column_pairs(codes).iter().enumerate() {
                    let plane = half * 2 + i;
                    let slot = 64 + group * 64 + parity * 32 + plane * 4 + pair;
                    target[slot].copy_from_slice(word.as_flattened());
                }
            }
        }
    }
}

/// A matrix on its way to the GPU.
trait GpuMatrix: Send + Sync {
    /// Whether the kernels for Q4_K run it, or those for affine groups.
    const NATIVE: bool;

    /// Puts the rows of all matrices into one buffer. Returns their number, too.
    fn upload(
        device: &wgpu::Device,
        matrices: &[&Self],
        columns: usize,
    ) -> Result<(wgpu::Buffer, usize), BackendError>;
}

impl GpuMatrix for MuseMatrix {
    const NATIVE: bool = false;

    fn upload(
        device: &wgpu::Device,
        matrices: &[&Self],
        columns: usize,
    ) -> Result<(wgpu::Buffer, usize), BackendError> {
        let matrices = matrices
            .iter()
            .map(|m| AffineMatrix::from_muse(m, m.rows(columns)?, columns))
            .collect::<Result<Vec<_>, BackendError>>()?;
        let rows = matrices.iter().map(AffineMatrix::rows).sum();
        let bytes: usize = matrices.iter().map(AffineMatrix::byte_len).sum();
        let weights = upload_rows(device, rows, bytes / rows, |mut target| {
            for matrix in &matrices {
                let rows;
                (rows, target) = target.split_at_mut(matrix.byte_len());
                rows.copy_from_slice(matrix.bytes());
            }
            Ok(())
        })?;
        Ok((weights, rows))
    }
}

/// Q4_K matrices go from the file to the GPU in small parts.
impl GpuMatrix for StoredMatrix<'_> {
    const NATIVE: bool = true;

    fn upload(
        device: &wgpu::Device,
        matrices: &[&Self],
        columns: usize,
    ) -> Result<(wgpu::Buffer, usize), BackendError> {
        let rows = matrices.iter().map(|matrix| matrix.rows).sum();
        let stride = columns / 256 * 144;
        let weights = upload_rows(device, rows, stride, |target| {
            let mut tile = vec![0; Q4K_TILE_ROWS * stride];
            let mut targets = target.chunks_exact_mut(tile.len());
            for matrix in matrices {
                for start in (0..matrix.rows).step_by(UPLOAD_ROWS) {
                    let end = matrix.rows.min(start + UPLOAD_ROWS);
                    let blocks = matrix.part(start..end)?.into_q4k()?;
                    for (rows, target) in blocks.chunks(tile.len()).zip(&mut targets) {
                        arrange_rows(rows, columns / 256, &mut tile);
                        target.copy_from_slice(&tile);
                    }
                }
            }
            Ok(())
        })?;
        Ok((weights, rows))
    }
}

/// Creates a buffer with room for whole tiles of these rows and lets `fill` write it.
fn upload_rows(
    device: &wgpu::Device,
    rows: usize,
    stride: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<(), BackendError>,
) -> Result<wgpu::Buffer, BackendError> {
    let size = (rows.next_multiple_of(Q4K_TILE_ROWS) * stride) as u64;
    if size > u64::from(device.limits().max_storage_buffer_binding_size) {
        return Err(BackendError::Budget(String::from(
            "projection exceeds the Metal binding limit",
        )));
    }
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("breeze-projection-weights"),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::MAP_WRITE
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    fill(&mut buffer.slice(..).get_mapped_range_mut())?;
    buffer.unmap();
    Ok(buffer)
}

struct Projection {
    wide: bool,
    columns: u32,
    rows: u32,
    pack: wgpu::BindGroup,
    packed: wgpu::BindGroup,
    whole: wgpu::BindGroup,
    // Single tokens run in chunks. Each has a first row and a row count.
    chunks: Vec<(wgpu::BindGroup, u32, u32)>,
    weights: wgpu::Buffer,
}

impl Projection {
    fn new<M: GpuMatrix>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &Pipelines,
        matrices: &[&M],
        columns: usize,
        [input, packed, output]: [&wgpu::Buffer; 3],
    ) -> Result<Self, BackendError> {
        let (weights, rows) = M::upload(device, matrices, columns)?;
        let stride = weights.size() as usize / rows.next_multiple_of(Q4K_TILE_ROWS);
        let bind = |input, first: usize, count: usize| {
            let params = create_buffer(
                device,
                queue,
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                &uniform_bytes(&[columns as u32, rows as u32, first as u32, count as u32]),
            );
            let slice = wgpu::BufferBinding {
                buffer: &weights,
                offset: (first * stride) as u64,
                size: std::num::NonZeroU64::new(
                    (count.next_multiple_of(Q4K_TILE_ROWS) * stride) as u64,
                ),
            };
            make_bind_group(
                device,
                &pipelines.projection_layout,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(slice),
                    },
                    binding(1, input),
                    binding(2, output),
                    binding(3, &params),
                ],
            )
        };
        let max_rows = if M::NATIVE {
            Q4K_CHUNK_ROWS
        } else {
            AFFINE_CHUNK_ROWS
        };
        let chunks = (0..rows)
            .step_by(max_rows)
            .map(|first| {
                let count = max_rows.min(rows - first);
                (bind(input, first, count), first as u32, count as u32)
            })
            .collect();
        let params = create_buffer(
            device,
            queue,
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            &uniform_bytes(&[columns as u32]),
        );
        let pack = make_bind_group(
            device,
            &pipelines.pack_layout,
            &[binding(0, input), binding(1, packed), binding(2, &params)],
        );
        Ok(Self {
            wide: columns > rows,
            columns: columns as u32,
            rows: rows as u32,
            pack,
            packed: bind(packed, 0, rows),
            whole: bind(input, 0, rows),
            chunks,
            weights,
        })
    }
}

struct Q4kDecode {
    tall: wgpu::ComputePipeline,
    square: wgpu::ComputePipeline,
    wide: wgpu::ComputePipeline,
}

struct Q4kPrompt {
    // Converts the activations to the packed FP16 that the tile reads.
    pack: wgpu::ComputePipeline,
    tile: wgpu::ComputePipeline,
}

/// The rows of one pass, see batch.wgsl.
struct Batch {
    tokens: u32,
    /// The most tokens of a run.
    length: u32,
    /// Position, first row, number of tokens and start of the tile table.
    runs: Vec<[u32; 4]>,
}

impl Batch {
    /// Each text goes on with a number of tokens.
    fn new(texts: &[(&MuseGpuState, usize)], length: u32) -> Self {
        let mut runs = Vec::new();
        let (mut tokens, mut tiles) = (0, 0);
        for (state, count) in texts {
            for start in (0..*count).step_by(length as usize) {
                let count = (count - start).min(length as usize);
                let run = [state.position + start, tokens + start, count, tiles];
                runs.push(run.map(|value| value as u32));
            }
            tokens += count;
            tiles += state.tiles.len();
        }
        Self {
            tokens: tokens as u32,
            length,
            runs,
        }
    }

    /// The rows of a dispatch that finds its tokens with batch.wgsl.
    fn rows(&self) -> u32 {
        self.runs.len() as u32 * self.length
    }

    /// Partial results of attention that keep all cores busy. Whole prompt tiles do so
    /// without splitting, and their results must not depend on the batch size.
    fn splits(&self) -> u32 {
        if self.tokens < PROMPT_TILE as u32 {
            160_u32.div_ceil(self.rows()).min(40)
        } else {
            1
        }
    }
}

struct Attention {
    score: wgpu::ComputePipeline,
    /// Adds up the partial results of attention.metal.
    merge: Option<wgpu::ComputePipeline>,
}

impl Attention {
    fn record(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bind: &wgpu::BindGroup,
        heads: u32,
        batch: &Batch,
    ) {
        pass.set_bind_group(0, bind, &[]);
        pass.set_pipeline(&self.score);
        let Some(merge) = &self.merge else {
            pass.dispatch_workgroups(heads, batch.rows(), 1);
            return;
        };
        // A tile holds eight tokens of one head, or eight heads of one token.
        let columns = if batch.length == 1 {
            heads / ATTENTION_TILE
        } else {
            heads
        };
        let runs = batch.runs.len() as u32;
        pass.dispatch_workgroups(columns, runs, batch.splits());
        pass.set_pipeline(merge);
        pass.dispatch_workgroups(columns, runs, 1);
    }
}

struct Pipelines {
    decode: wgpu::ComputePipeline,
    prefill: wgpu::ComputePipeline,
    q4k_decode: Q4kDecode,
    q4k_batch: wgpu::ComputePipeline,
    q4k_prompt: Option<Q4kPrompt>,
    /// All projections are Q4_K, whose kernels read inputs in the order of
    /// lanes.wgsl.
    native: bool,
    projection_layout: wgpu::BindGroupLayout,
    pack_layout: wgpu::BindGroupLayout,
    norm: wgpu::ComputePipeline,
    norm_layout: wgpu::BindGroupLayout,
    norm_pair: wgpu::ComputePipeline,
    norm_pair_layout: wgpu::BindGroupLayout,
    qk: wgpu::ComputePipeline,
    qk_layout: wgpu::BindGroupLayout,
    attention: Attention,
    /// The KV cache holds FP16 instead of FP32.
    f16_cache: bool,
    attn_layout: wgpu::BindGroupLayout,
    silu: wgpu::ComputePipeline,
    silu_layout: wgpu::BindGroupLayout,
}

/// Compiles a kernel that writes projection inputs.
fn lane_pipeline(
    device: &wgpu::Device,
    lanes: bool,
    source: &str,
    entry: &str,
    layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline, BackendError> {
    let source = format!("{LANES_SOURCE}\nconst LANES: bool = {lanes};\n{source}");
    compute_pipeline(device, &source, entry, layout)
}

fn tiled_attention(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    options: &AttentionLayout,
) -> Attention {
    let pipeline = |entry| {
        let shader = breeze_msl::attention(device, entry, options);
        module_pipeline(device, &shader, entry, layout)
    };
    Attention {
        score: pipeline("attention"),
        merge: Some(pipeline("merge_attention")),
    }
}

fn create_pipelines(
    device: &wgpu::Device,
    native: bool,
    tiled: bool,
) -> Result<Pipelines, BackendError> {
    let f16 = device.features().contains(wgpu::Features::SHADER_F16);
    let writer = |source: &str, entry: &str, layout: &wgpu::BindGroupLayout| {
        lane_pipeline(device, native, source, entry, layout)
    };
    let projection_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            uniform_entry(3),
        ],
    );
    let affine = |tile: u32| {
        let source = format!("{AFFINE_SOURCE}\nconst TILE: u32 = {tile}u;");
        compute_pipeline(device, &source, "project", &projection_layout)
    };
    let decode = affine(1)?;
    let prefill = affine(AFFINE_TILE)?;
    let q4k_decode = |rows: u32, warps: u32| {
        let source = format!(
            "{Q4K_DECODE_SOURCE}\nconst DECODE_ROWS: u32 = {rows}u;\nconst DECODE_WARPS: u32 = {warps}u;"
        );
        compute_pipeline(device, &source, "decode", &projection_layout)
    };
    let q4k_decode = Q4kDecode {
        tall: q4k_decode(64, 2)?,
        square: q4k_decode(32, 2)?,
        wide: q4k_decode(32, 3)?,
    };
    let q4k_batch = module_pipeline(
        device,
        &breeze_msl::q4k_batch(device),
        "project_batch",
        &projection_layout,
    );
    let pack_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ],
    );
    let q4k_prompt = if f16 && native {
        let shader = breeze_msl::q4k_prefill(device);
        Some(Q4kPrompt {
            pack: compute_pipeline(device, PACK_SOURCE, "pack", &pack_layout)?,
            tile: module_pipeline(device, &shader, "prefill", &projection_layout),
        })
    } else {
        None
    };
    let norm_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, false),
            uniform_entry(4),
            uniform_entry(5),
        ],
    );
    let norm = writer(RMS_NORM_SOURCE, "rms_norm", &norm_layout)?;
    let norm_pair_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, false),
            storage_entry(5, false),
            uniform_entry(6),
        ],
    );
    let norm_pair = writer(RMS_NORM_PAIR_SOURCE, "rms_norm_pair", &norm_pair_layout)?;
    let qk_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, false),
            storage_entry(2, false),
            storage_entry(3, false),
            uniform_entry(4),
            uniform_entry(5),
            storage_entry(6, true),
            storage_entry(7, true),
        ],
    );
    let f16_cache = f16 && tiled;
    let (enable, cached) = if f16_cache {
        ("enable f16;", "f16")
    } else {
        ("", "f32")
    };
    let qk = format!(
        "{enable}\nalias Cached = {cached};\nconst TILED: bool = {tiled};\n{QK_ROPE_KV_SOURCE}"
    );
    let qk = compute_pipeline(device, &qk, "qk_rope_kv", &qk_layout)?;
    let attn_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, false),
            uniform_entry(5),
            uniform_entry(6),
            storage_entry(7, true),
        ],
    );
    let attention = if tiled {
        let options = AttentionLayout {
            f16_cache,
            lanes: native,
            draft: false,
        };
        tiled_attention(device, &attn_layout, &options)
    } else {
        Attention {
            score: compute_pipeline(device, ATTENTION_SOURCE, "attention", &attn_layout)?,
            merge: None,
        }
    };
    let silu_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ],
    );
    let silu = writer(SILU_MUL_SOURCE, "silu_mul", &silu_layout)?;
    Ok(Pipelines {
        q4k_decode,
        q4k_batch,
        q4k_prompt,
        native,
        decode,
        prefill,
        projection_layout,
        pack_layout,
        norm,
        norm_layout,
        norm_pair,
        norm_pair_layout,
        qk,
        qk_layout,
        attention,
        f16_cache,
        attn_layout,
        silu,
        silu_layout,
    })
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    bytes
}

fn uniform_bytes(values: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn uniform_buffer(device: &wgpu::Device, queue: &wgpu::Queue, values: &[u32]) -> wgpu::Buffer {
    create_buffer(
        device,
        queue,
        values.len() * 4,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        &uniform_bytes(values),
    )
}

struct Shared {
    hidden0: wgpu::Buffer,
    hidden1: wgpu::Buffer,
    normed: wgpu::Buffer,
    packed: wgpu::Buffer,
    qkv: wgpu::Buffer,
    q_out: wgpu::Buffer,
    attention: wgpu::Buffer,
    projected: wgpu::Buffer,
    pre_mlp: wgpu::Buffer,
    gate_up: wgpu::Buffer,
    activated: wgpu::Buffer,
    down: wgpu::Buffer,
    logits: wgpu::Buffer,
    batch: wgpu::Buffer,
    /// Where the full layers and the sliding ones have each tile of the texts.
    tiles: [wgpu::Buffer; 2],
    input_norm_params: wgpu::Buffer,
    post_norm_params: wgpu::Buffer,
    final_norm_params: wgpu::Buffer,
    silu_params: wgpu::Buffer,
}

struct LayerGpu {
    /// Whether it is a full layer or a sliding one.
    kind: usize,
    attn_norms: wgpu::BindGroup,
    // Pairs with the next layer's input norm, except in the last layer.
    ffn_norms: wgpu::BindGroup,
    cache: KvCache,
    qk: wgpu::BindGroup,
    attention: wgpu::BindGroup,
    qkv: Projection,
    o_proj: Projection,
    mlp_gate_up: Projection,
    mlp_down: Projection,
}

struct GpuRunner {
    gpu: Gpu,
    pipelines: Pipelines,
    shared: Shared,
    first_norm: wgpu::BindGroup,
    layers: Vec<LayerGpu>,
    final_norm: wgpu::BindGroup,
    lm_head: Projection,
    draft: Option<DraftGpu>,
    silu_bind: wgpu::BindGroup,
    num_heads: usize,
    num_kv_heads: usize,
    /// Leading rows of each `qkv` projection that hold keys and values.
    kv_rows: u32,
    intermediate: usize,
}

fn storage_usage() -> wgpu::BufferUsages {
    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
}

fn norm_params(n: usize, centered: bool, residual: bool, eps: f32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(16);
    for value in [
        n as u32,
        u32::from(centered),
        u32::from(residual),
        eps.to_bits(),
    ] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn upload_f32(device: &wgpu::Device, queue: &wgpu::Queue, values: &[f32]) -> wgpu::Buffer {
    create_buffer(
        device,
        queue,
        values.len() * 4,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        &f32_bytes(values),
    )
}

impl GpuRunner {
    fn new<M: GpuMatrix>(
        config: &MuseGlimmerConfig,
        layers: Vec<MuseLayerWeights<M>>,
        lm_head: &M,
        final_norm: &[f32],
        capacity: usize,
        slots: [usize; 2],
    ) -> Result<Self, BackendError> {
        let hidden = config.hidden_size();
        let intermediate = config.intermediate_size();
        let vocab = config.vocab_size();
        let head_dim = config.head_dim();
        let num_heads = config.num_attention_heads();
        let num_kv_heads = config.num_key_value_heads();
        let heads_per_kv = num_heads / num_kv_heads;
        let tiled =
            head_dim == ATTENTION_HEAD_DIM && heads_per_kv.is_multiple_of(ATTENTION_TILE as usize);
        let whole_tiles = [hidden, intermediate, num_kv_heads * head_dim]
            .iter()
            .all(|rows| rows.is_multiple_of(Q4K_TILE_ROWS));
        if M::NATIVE && !(tiled && whole_tiles) {
            return Err(BackendError::Budget(String::from(
                "Q4_K Muse weights on Metal require 128-channel heads, KV heads that serve \
                 multiples of 8 query heads, and matrices with multiples of 64 rows",
            )));
        }
        let f16 = std::env::var("BREEZE_MUSE_F16_PREFILL").as_deref() != Ok("0");
        let Gpu { device, queue } = open_gpu(f16)?;
        let pipelines = create_pipelines(&device, M::NATIVE, tiled)?;
        if head_dim > 128 || !head_dim.is_multiple_of(4) {
            return Err(BackendError::Budget(String::from(
                "Muse Metal requires a head width up to 128 that is a multiple of 4",
            )));
        }
        if config.qk_scale_factor() * (head_dim as f32).sqrt() > MAX_ATTENTION_SCORE {
            return Err(BackendError::Budget(String::from(
                "Muse attention scores exceed the Metal softmax range",
            )));
        }
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let qkv_len = q_dim * 2 + kv_dim * 2;

        let max_elements = device.limits().max_storage_buffer_binding_size as usize / 4;
        if capacity > max_elements / kv_dim
            || vocab > max_elements / VERIFY_BATCH
            || hidden.max(intermediate * 2).max(qkv_len) > max_elements / PREFILL_BATCH
        {
            return Err(BackendError::Budget(String::from(
                "Muse activation or KV cache exceeds the Metal binding limit",
            )));
        }
        let hidden_buf = |size: usize| {
            create_buffer(
                &device,
                &queue,
                size * PREFILL_BATCH * 4,
                storage_usage(),
                &[],
            )
        };
        let shared = Shared {
            hidden0: hidden_buf(hidden),
            hidden1: hidden_buf(hidden),
            normed: hidden_buf(hidden),
            packed: hidden_buf(intermediate.max(hidden).max(q_dim).div_ceil(2)),
            qkv: hidden_buf(qkv_len),
            q_out: hidden_buf(q_dim),
            // Partial results follow the outputs of the tiled kernel.
            attention: hidden_buf(q_dim + num_heads * 130),
            projected: hidden_buf(hidden),
            pre_mlp: hidden_buf(hidden),
            gate_up: hidden_buf(intermediate * 2),
            activated: hidden_buf(intermediate),
            down: hidden_buf(hidden),
            logits: create_buffer(
                &device,
                &queue,
                vocab * 4 * VERIFY_BATCH,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_READ,
                &[],
            ),
            batch: create_buffer(
                &device,
                &queue,
                16 + PREFILL_BATCH / ATTENTION_TILE as usize * 16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                &[],
            ),
            tiles: [FULL, SLIDING].map(|_| {
                let size = capacity.div_ceil(PROMPT_TILE) * VERIFY_BATCH * 4;
                create_buffer(&device, &queue, size, storage_usage(), &[])
            }),
            input_norm_params: create_buffer(
                &device,
                &queue,
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                &norm_params(hidden, true, false, config.rms_norm_eps()),
            ),
            post_norm_params: create_buffer(
                &device,
                &queue,
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                &norm_params(hidden, true, true, config.post_norm_eps()),
            ),
            final_norm_params: create_buffer(
                &device,
                &queue,
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                &norm_params(hidden, false, false, config.rms_norm_eps()),
            ),
            silu_params: create_buffer(
                &device,
                &queue,
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                &uniform_bytes(&[intermediate as u32, 0, 0, 0]),
            ),
        };
        let norm = |input: &wgpu::Buffer,
                    weight: &wgpu::Buffer,
                    residual: &wgpu::Buffer,
                    output: &wgpu::Buffer,
                    params: &wgpu::Buffer| {
            make_bind_group(
                &device,
                &pipelines.norm_layout,
                &[
                    binding(0, input),
                    binding(1, weight),
                    binding(2, residual),
                    binding(3, output),
                    binding(4, params),
                    binding(5, &shared.batch),
                ],
            )
        };
        let norm_pair_params = create_buffer(
            &device,
            &queue,
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            &uniform_bytes(&[
                hidden as u32,
                config.post_norm_eps().to_bits(),
                config.rms_norm_eps().to_bits(),
                0,
            ]),
        );
        let norm_pair = |buffers: [&wgpu::Buffer; 6]| {
            let [input, post_weight, residual, pre_weight, sum, output] = buffers;
            make_bind_group(
                &device,
                &pipelines.norm_pair_layout,
                &[
                    binding(0, input),
                    binding(1, post_weight),
                    binding(2, residual),
                    binding(3, pre_weight),
                    binding(4, sum),
                    binding(5, output),
                    binding(6, &norm_pair_params),
                ],
            )
        };
        let input_norm_weights: Vec<_> = layers
            .iter()
            .map(|layer| upload_f32(&device, &queue, &layer.input_layernorm))
            .collect();
        let first_norm = norm(
            &shared.hidden0,
            &input_norm_weights[0],
            &shared.hidden0,
            &shared.normed,
            &shared.input_norm_params,
        );
        let mut qk_weights = vec![config.qk_scale_factor(); head_dim];
        qk_weights.resize(2 * head_dim, 1.0);
        let qk_weights = upload_f32(&device, &queue, &qk_weights);
        let project = |matrices: &[&M], columns, input: &wgpu::Buffer, output: &wgpu::Buffer| {
            Projection::new(
                &device,
                &queue,
                &pipelines,
                matrices,
                columns,
                [input, &shared.packed, output],
            )
        };
        let gpu_layers =
            crate::muse_backend::map_layers(layers.into_iter().enumerate(), |(index, layer)| {
                let MuseLayerWeights {
                    input_layernorm: _,
                    post_attention_layernorm,
                    pre_feedforward_layernorm,
                    post_feedforward_layernorm,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    attention_gate,
                    mlp_gate,
                    mlp_up,
                    mlp_down,
                } = layer;
                let post_attn_weight = upload_f32(&device, &queue, &post_attention_layernorm);
                let pre_ffn_weight = upload_f32(&device, &queue, &pre_feedforward_layernorm);
                let post_ffn_weight = upload_f32(&device, &queue, &post_feedforward_layernorm);
                let attn_norms = norm_pair([
                    &shared.projected,
                    &post_attn_weight,
                    &shared.hidden0,
                    &pre_ffn_weight,
                    &shared.hidden1,
                    &shared.pre_mlp,
                ]);
                let ffn_norms = match input_norm_weights.get(index + 1) {
                    Some(next_weight) => norm_pair([
                        &shared.down,
                        &post_ffn_weight,
                        &shared.hidden1,
                        next_weight,
                        &shared.hidden0,
                        &shared.normed,
                    ]),
                    None => norm(
                        &shared.down,
                        &post_ffn_weight,
                        &shared.hidden1,
                        &shared.hidden0,
                        &shared.post_norm_params,
                    ),
                };
                let qkv_op = project(
                    &[&k_proj, &v_proj, &q_proj, &attention_gate],
                    hidden,
                    &shared.normed,
                    &shared.qkv,
                )?;
                let o_proj_op = project(&[&o_proj], q_dim, &shared.attention, &shared.projected)?;
                let gate_up_op = project(
                    &[&mlp_gate, &mlp_up],
                    hidden,
                    &shared.pre_mlp,
                    &shared.gate_up,
                )?;
                let down_op = project(&[&mlp_down], intermediate, &shared.activated, &shared.down)?;
                let (kind, window) = match config.layer_types()[index] {
                    LayerType::Full => (FULL, capacity),
                    LayerType::Sliding => (SLIDING, config.sliding_window().min(capacity)),
                };
                let heads = HeadLayout {
                    qkv: &shared.qkv,
                    stride: qkv_len,
                    qk_weights: &qk_weights,
                    kv_heads: num_kv_heads,
                    window,
                    slots: slots[kind],
                    tiles: &shared.tiles[kind],
                    theta: config.layer_rope_theta()[index],
                };
                let (cache, [qk, attention]) =
                    bind_heads(&device, &queue, &pipelines, &shared, config, &heads);
                Ok(LayerGpu {
                    kind,
                    attn_norms,
                    ffn_norms,
                    cache,
                    qk,
                    attention,
                    qkv: qkv_op,
                    o_proj: o_proj_op,
                    mlp_gate_up: gate_up_op,
                    mlp_down: down_op,
                })
            })?;
        let final_norm_weight = upload_f32(&device, &queue, final_norm);
        let final_norm = norm(
            &shared.hidden0,
            &final_norm_weight,
            &shared.hidden0,
            &shared.normed,
            &shared.final_norm_params,
        );
        let lm_head = project(&[lm_head], hidden, &shared.normed, &shared.logits)?;
        let silu_entries = [
            binding(0, &shared.gate_up),
            binding(1, &shared.activated),
            binding(2, &shared.silu_params),
        ];
        let silu_bind = make_bind_group(&device, &pipelines.silu_layout, &silu_entries);
        Ok(Self {
            gpu: Gpu { device, queue },
            pipelines,
            shared,
            first_norm,
            layers: gpu_layers,
            final_norm,
            lm_head,
            draft: None,
            silu_bind,
            num_heads,
            num_kv_heads,
            kv_rows: 2 * kv_dim as u32,
            intermediate,
        })
    }
}

/// Where one layer finds its projected heads and how it caches them.
struct HeadLayout<'a> {
    qkv: &'a wgpu::Buffer,
    /// Floats per token in `qkv`.
    stride: usize,
    qk_weights: &'a wgpu::Buffer,
    kv_heads: usize,
    window: usize,
    slots: usize,
    /// Where its cache has each tile of the texts.
    tiles: &'a wgpu::Buffer,
    theta: f32,
}

/// The keys and the values of one layer. Each token fills one slot in both.
type KvCache = [wgpu::Buffer; 2];

/// Creates the KV cache of one layer. Binds it to the kernels that write and read it.
fn bind_heads(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipelines: &Pipelines,
    shared: &Shared,
    config: &MuseGlimmerConfig,
    heads: &HeadLayout<'_>,
) -> (KvCache, [wgpu::BindGroup; 2]) {
    let head_dim = config.head_dim();
    let q_dim = config.num_attention_heads() * head_dim;
    let kv_dim = heads.kv_heads * head_dim;
    let bytes = heads.slots * kv_dim * if pipelines.f16_cache { 2 } else { 4 };
    let keys = create_buffer(device, queue, bytes, storage_usage(), &[]);
    let values = create_buffer(device, queue, bytes, storage_usage(), &[]);
    let qk_params = uniform_buffer(
        device,
        queue,
        &[
            head_dim as u32,
            heads.slots as u32,
            q_dim as u32,
            kv_dim as u32,
            heads.stride as u32,
            heads.theta.to_bits(),
            config.rms_norm_eps().to_bits(),
        ],
    );
    let attention_params = uniform_buffer(
        device,
        queue,
        &[
            head_dim as u32,
            config.num_attention_heads() as u32,
            heads.kv_heads as u32,
            heads.window as u32,
            heads.slots as u32,
            kv_dim as u32,
            q_dim as u32,
            (head_dim as f32).sqrt().recip().to_bits(),
        ],
    );
    let qk = [
        heads.qkv,
        &shared.q_out,
        &keys,
        &values,
        &qk_params,
        &shared.batch,
        heads.qk_weights,
        heads.tiles,
    ];
    let attention = [
        &shared.q_out,
        &keys,
        &values,
        heads.qkv,
        &shared.attention,
        &attention_params,
        &shared.batch,
        heads.tiles,
    ];
    let binds = [
        bind_buffers(device, &pipelines.qk_layout, &qk),
        bind_buffers(device, &pipelines.attn_layout, &attention),
    ];
    ([keys, values], binds)
}

fn record_pass(
    pass: &mut wgpu::ComputePass<'_>,
    pipeline: &wgpu::ComputePipeline,
    bind: &wgpu::BindGroup,
    workgroups: u32,
    batch: u32,
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind, &[]);
    pass.dispatch_workgroups(workgroups, batch, 1);
}

fn record_op(pass: &mut wgpu::ComputePass<'_>, pipelines: &Pipelines, op: &Projection, batch: u32) {
    record_rows(pass, pipelines, op, op.rows, batch);
}

/// Computes only the first `rows` outputs of a projection.
fn record_rows(
    pass: &mut wgpu::ComputePass<'_>,
    pipelines: &Pipelines,
    op: &Projection,
    rows: u32,
    batch: u32,
) {
    let chunks = op.chunks.iter().filter_map(|(bind, first, count)| {
        let count = rows.saturating_sub(*first).min(*count);
        (count > 0).then_some((bind, count))
    });
    if !pipelines.native {
        let (pipeline, tile) = if batch < 4 {
            (&pipelines.decode, 1)
        } else {
            (&pipelines.prefill, AFFINE_TILE)
        };
        for (bind, count) in chunks {
            record_pass(pass, pipeline, bind, count, batch.div_ceil(tile));
        }
        return;
    }
    let tile_rows = Q4K_TILE_ROWS as u32;
    if let Some(prompt) = pipelines
        .q4k_prompt
        .as_ref()
        .filter(|_| batch >= PROMPT_TILE as u32)
    {
        let tiles = batch.div_ceil(PROMPT_TILE as u32);
        let groups = tiles * PROMPT_TILE as u32 / 8;
        record_pass(pass, &prompt.pack, &op.pack, op.columns / 256, groups);
        record_pass(pass, &prompt.tile, &op.packed, rows / tile_rows, tiles);
        return;
    }
    if batch > 1 {
        let groups = rows.div_ceil(Q4K_BATCH_ROWS);
        let tiles = batch.div_ceil(Q4K_BATCH_TOKENS);
        record_pass(pass, &pipelines.q4k_batch, &op.whole, groups, tiles);
        return;
    }
    let decode = &pipelines.q4k_decode;
    for (bind, count) in chunks {
        let (pipeline, rows_per_group) = if count > Q4K_CHUNK_ROWS as u32 / 2 {
            (&decode.tall, tile_rows)
        } else if op.wide {
            (&decode.wide, 32)
        } else {
            (&decode.square, 32)
        };
        record_pass(pass, pipeline, bind, count.div_ceil(rows_per_group), 1);
    }
}

impl Gpu {
    fn poll(&self) -> Result<wgpu::PollStatus, BackendError> {
        self.device
            .poll(wgpu::PollType::Poll)
            .map_err(|error| BackendError::Io(format!("Metal poll failed: {error}")))
    }

    fn wait(&self) -> Result<(), BackendError> {
        while !self.poll()?.is_queue_empty() {
            std::thread::sleep(POLL_INTERVAL);
        }
        Ok(())
    }

    fn submit(&self, record: impl FnOnce(&mut wgpu::ComputePass<'_>)) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        record(&mut pass);
        drop(pass);
        self.queue.submit(Some(encoder.finish()));
    }

    fn read(&self, buffer: &wgpu::Buffer, size: u64) -> Result<Vec<f32>, BackendError> {
        self.read_bytes(buffer, size, |bytes| {
            let floats = bytes.as_chunks::<4>().0.iter();
            floats.map(|bytes| f32::from_le_bytes(*bytes)).collect()
        })
    }

    fn read_bytes<T>(
        &self,
        buffer: &wgpu::Buffer,
        size: u64,
        convert: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, BackendError> {
        let slice = buffer.slice(..size);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let result = loop {
            self.poll()?;
            match receiver.try_recv() {
                Ok(result) => break result,
                Err(TryRecvError::Empty) => std::thread::sleep(POLL_INTERVAL),
                Err(TryRecvError::Disconnected) => {
                    return Err(BackendError::Io(String::from(
                        "Metal readback callback dropped",
                    )));
                }
            }
        };
        result.map_err(|error| BackendError::Io(format!("Metal map failed: {error}")))?;
        let data = slice.get_mapped_range();
        let values = convert(&data);
        drop(data);
        buffer.unmap();
        Ok(values)
    }
}

impl GpuRunner {
    fn write_batch(&self, hidden: &[u8], texts: &[(&MuseGpuState, usize)], length: u32) -> Batch {
        let batch = Batch::new(texts, length);
        let head = [batch.tokens, batch.splits(), length, 0];
        let values = uniform_bytes(&[&head[..], batch.runs.as_flattened()].concat());
        let queue = &self.gpu.queue;
        queue.write_buffer(&self.shared.hidden0, 0, hidden);
        queue.write_buffer(&self.shared.batch, 0, &values);
        for (layers, buffer) in self.shared.tiles.iter().enumerate() {
            let tiles = texts.iter().flat_map(|(state, _)| &state.tiles);
            let tiles = Vec::from_iter(tiles.map(|tile| tile[layers]));
            queue.write_buffer(buffer, 0, &uniform_bytes(&tiles));
        }
        batch
    }

    /// Goes on with one text, or with several that take a few tokens each.
    fn advance_hidden(
        &mut self,
        hidden: &[u8],
        texts: &[(&MuseGpuState, usize)],
        outputs: u32,
    ) -> Result<Vec<f32>, BackendError> {
        // Tokens of different texts have no keys in common, but heads of one token do.
        let length = match texts {
            [(_, 2..)] => ATTENTION_TILE,
            _ => 1,
        };
        let rows = &self.write_batch(hidden, texts, length);
        let batch = rows.tokens;
        let heads = self.num_heads as u32;
        let kv_heads = self.num_kv_heads as u32;
        let silu_groups = (self.intermediate as u32).div_ceil(256);
        let p = &self.pipelines;
        let layer_count = self.layers.len();
        // The GPU starts on the first layer while the CPU records the others.
        for part in [0..1, 1..layer_count] {
            let is_tail = part.start == 1;
            self.gpu.submit(|pass| {
                if !is_tail {
                    record_pass(pass, &p.norm, &self.first_norm, 1, batch);
                }
                for index in part {
                    if let Some(draft) = &self.draft {
                        draft.record_capture(pass, index, batch);
                    }
                    let layer = &self.layers[index];
                    let is_last = index + 1 == layer_count;
                    // Later positions only need the last layer's cached keys and values.
                    if outputs == 0 && is_last {
                        record_rows(pass, p, &layer.qkv, self.kv_rows, batch);
                        record_pass(pass, &p.qk, &layer.qk, kv_heads, rows.rows());
                        return;
                    }
                    record_op(pass, p, &layer.qkv, batch);
                    record_pass(pass, &p.qk, &layer.qk, heads + kv_heads, rows.rows());
                    p.attention.record(pass, &layer.attention, heads, rows);
                    record_op(pass, p, &layer.o_proj, batch);
                    record_pass(pass, &p.norm_pair, &layer.attn_norms, 1, batch);
                    record_op(pass, p, &layer.mlp_gate_up, batch);
                    record_pass(pass, &p.silu, &self.silu_bind, silu_groups, batch);
                    record_op(pass, p, &layer.mlp_down, batch);
                    let norms = if is_last { &p.norm } else { &p.norm_pair };
                    record_pass(pass, norms, &layer.ffn_norms, 1, batch);
                }
                if is_tail && outputs != 0 {
                    record_pass(pass, &p.norm, &self.final_norm, 1, outputs);
                    record_op(pass, p, &self.lm_head, outputs);
                }
            });
        }
        // The CPU reads the logits while the GPU prepares the next draft.
        if let Some(draft) = &self.draft {
            self.gpu.submit(|pass| draft.record_context(pass, p, rows));
        }
        if outputs == 0 {
            return Ok(Vec::new());
        }
        self.read_logits(outputs)
    }

    /// Runs the draft model on the embeddings of one block for each text. Returns the
    /// logits and the selector's gates.
    fn run_draft(
        &self,
        draft: &DraftGpu,
        hidden: &[u8],
        texts: &[(&MuseGpuState, usize)],
    ) -> Result<(Vec<f32>, Vec<f32>), BackendError> {
        let batch = self.write_batch(hidden, texts, ATTENTION_TILE);
        let silu_groups = (self.intermediate as u32).div_ceil(256);
        self.gpu.submit(|pass| {
            let silu = (&self.silu_bind, silu_groups);
            draft.record_blocks(pass, &self.pipelines, silu, &batch);
            record_op(pass, &self.pipelines, &self.lm_head, batch.tokens);
        });
        let logits = self.read_logits(batch.tokens)?;
        Ok((logits, self.gpu.read(&draft.gates, draft.gates.size())?))
    }

    fn read_logits(&self, rows: u32) -> Result<Vec<f32>, BackendError> {
        let logits = &self.shared.logits;
        let row = logits.size() / VERIFY_BATCH as u64;
        self.gpu.read(logits, row * u64::from(rows))
    }

    fn projections(&self) -> impl Iterator<Item = &Projection> {
        let layers = self.layers.iter().flat_map(|layer| {
            [
                &layer.qkv,
                &layer.o_proj,
                &layer.mlp_gate_up,
                &layer.mlp_down,
            ]
        });
        let draft = self.draft.iter().flat_map(DraftGpu::projections);
        layers.chain([&self.lm_head]).chain(draft)
    }

    /// Reads from the weights and the KV cache, which take almost all memory.
    fn touch(&self) {
        let Gpu { device, queue } = &self.gpu;
        let mut encoder = device.create_command_encoder(&Default::default());
        let weights = self.projections().map(|projection| &projection.weights);
        let caches = [FULL, SLIDING].map(|layers| self.caches(layers));
        for buffer in weights.chain(caches.into_iter().flatten()) {
            // The next pass overwrites what this one writes.
            encoder.copy_buffer_to_buffer(buffer, 0, &self.shared.hidden0, 0, 4);
        }
        queue.submit(Some(encoder.finish()));
    }

    /// The KV cache of the full layers or of the sliding ones.
    fn caches(&self, layers: usize) -> impl Iterator<Item = &wgpu::Buffer> {
        let target = self.layers.iter().filter(move |layer| layer.kind == layers);
        let draft = self.draft.iter().filter(move |_| layers == SLIDING);
        let target = target.map(|layer| &layer.cache);
        target.chain(draft.flat_map(DraftGpu::caches)).flatten()
    }
}

/// The embeddings of the words.
enum Words {
    Memory(MuseMatrix),
    /// All of them would take 0.7 GiB, and a pass needs only a few.
    File(GgufFile),
}

impl Words {
    fn row(&self, id: u32, config: &MuseGlimmerConfig) -> Result<Vec<f32>, ModelError> {
        match self {
            Self::Memory(words) => words.row(id as usize, config.hidden_size()),
            Self::File(file) => {
                read_word(file, config, id as usize).map_err(|_| ModelError::InvalidState)
            }
        }
    }
}

/// GPU-resident Muse Glimmer 1.5 model.
pub struct MuseGpuModel {
    config: MuseGlimmerConfig,
    words: Words,
    runner: GpuRunner,
    capacity: usize,
    /// How many tokens the full and the sliding layers have room for.
    slots: [usize; 2],
    prefix_cache: bool,
    vision: Option<Vision>,
}

/// A picture in the text of a state.
struct PlacedPicture {
    start: usize,
    picture: Picture,
    /// One for each of its tokens. They only exist while the model reads these.
    embeddings: Vec<f32>,
}

/// Recurrent state for the GPU runner (KV caches live on the GPU).
pub struct MuseGpuState {
    tiles: Vec<Tile>,
    position: usize,
    pictures: Vec<PlacedPicture>,
}

impl MuseGpuState {
    pub(crate) fn set_pictures(&mut self, pictures: Vec<(usize, Picture)>) {
        let placed = pictures.into_iter().map(|(start, picture)| PlacedPicture {
            start,
            picture,
            embeddings: Vec::new(),
        });
        self.pictures = placed.collect();
    }

    /// The picture with a token at this position, and which of its tokens it is.
    fn picture(&self, position: usize) -> Option<(&PlacedPicture, usize)> {
        self.pictures.iter().find_map(|placed| {
            let index = position.checked_sub(placed.start)?;
            (index < placed.picture.numbers().len()).then_some((placed, index))
        })
    }

    pub(crate) fn resume_at(&mut self, tiles: &[Tile], position: usize) {
        self.tiles[..tiles.len()].copy_from_slice(tiles);
        self.position = position;
    }

    pub fn position(&self) -> usize {
        self.position
    }
}

/// Loaded GPU Muse model and tokenizer.
pub struct LoadedMuseGpu {
    pub model: MuseGpuModel,
    pub tokenizer: MuseTokenizer,
}

fn tanh_f32(value: f32) -> f32 {
    let magnitude = if value < 0.0 { -value } else { value };
    let exponential = (-2.0 * magnitude).exp();
    let result = (1.0 - exponential) / (1.0 + exponential);
    if value < 0.0 { -result } else { result }
}

impl MuseGpuModel {
    /// Loads the encoder for pictures that lies next to the model file. Returns whether there
    /// is one.
    pub fn load_vision(&mut self, directory: &Path) -> Result<bool, BackendError> {
        let path = find_file(directory, |name| name.starts_with("mmproj"))?;
        let load = |path: PathBuf| Vision::load(&path, self.config.hidden_size());
        self.vision = path.map(load).transpose()?;
        Ok(self.vision.is_some())
    }

    fn softcap(&self, raw: f32) -> f32 {
        let cap = self.config.final_logit_softcapping();
        cap * tanh_f32(raw * self.config.output_multiplier() / cap)
    }

    fn best(&self, row: &[f32]) -> Result<Vec<Candidate>, ModelError> {
        let mut best = Logits::top(row, CANDIDATES)?;
        for (score, _) in &mut best {
            *score = self.softcap(*score);
        }
        Ok(best)
    }

    /// Checks whether a text can go on with these tokens.
    fn check(&self, state: &MuseGpuState, ids: &[u32]) -> Result<(), ModelError> {
        if ids.is_empty() {
            return Err(ModelError::InvalidInput);
        }
        let end = state
            .position
            .checked_add(ids.len())
            .ok_or(ModelError::ContextOverflow)?;
        if end > self.capacity {
            return Err(ModelError::ContextOverflow);
        }
        let mut tokens = (state.position..).zip(ids);
        let known = tokens.all(|(position, &id)| match state.picture(position) {
            Some((placed, index)) => placed.picture.numbers()[index] == id,
            None => (id as usize) < self.config.vocab_size(),
        });
        if !known {
            return Err(ModelError::InvalidInput);
        }
        Ok(())
    }

    /// Turns the pictures among the next `count` tokens into embeddings.
    fn look(&self, state: &mut MuseGpuState, count: usize) -> Result<(), ModelError> {
        let next = state.position..state.position + count;
        for placed in &mut state.pictures {
            let picture = &placed.picture;
            let end = placed.start + picture.numbers().len();
            if placed.start >= next.end || end <= next.start {
                placed.embeddings = Vec::new();
            } else if placed.embeddings.is_empty() {
                let vision = self.vision.as_ref().ok_or(ModelError::Unsupported)?;
                let embeddings = vision.encode(&picture.pixels(), picture.grid());
                placed.embeddings = embeddings.map_err(|_| ModelError::InvalidState)?;
            }
        }
        Ok(())
    }

    /// Reads the next tokens of each text. Returns the logits after the last `outputs`
    /// rows.
    fn pass(
        &mut self,
        texts: &[(&MuseGpuState, &[u32])],
        outputs: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let width = self.config.hidden_size();
        let mut hidden = Vec::new();
        for (state, ids) in texts {
            for (position, &id) in (state.position..).zip(*ids) {
                let embed = match state.picture(position) {
                    Some((placed, index)) => {
                        Vec::from(&placed.embeddings[index * width..][..width])
                    }
                    None => self.words.row(id, &self.config)?,
                };
                let total = embed.iter().map(|v| v * v).sum::<f32>();
                let inv = (total / embed.len() as f32 + self.config.rms_norm_eps())
                    .sqrt()
                    .recip();
                for value in embed {
                    hidden.extend_from_slice(&(value * inv).to_le_bytes());
                }
            }
        }
        let texts = Vec::from_iter(texts.iter().map(|(state, ids)| (*state, ids.len())));
        self.runner
            .advance_hidden(&hidden, &texts, outputs as u32)
            .map_err(|_| ModelError::InvalidState)
    }

    /// Reads a text of any length. Returns the logits after its last `outputs` tokens.
    fn forward(
        &mut self,
        state: &mut MuseGpuState,
        ids: &[u32],
        outputs: usize,
    ) -> Result<Vec<f32>, ModelError> {
        self.check(state, ids)?;
        let mut raw = Vec::new();
        let mut rest = ids;
        while !rest.is_empty() {
            let tokens;
            (tokens, rest) = rest.split_at(next_batch(rest.len()));
            let outputs = if rest.is_empty() { outputs } else { 0 };
            self.look(state, tokens.len())?;
            raw = self.pass(&[(state, tokens)], outputs)?;
            state.position += tokens.len();
        }
        Ok(raw)
    }

    /// The parts of the KV cache that hold these tiles, and their sizes.
    fn parts(
        &self,
        layers: usize,
        tiles: impl Iterator<Item = u32>,
    ) -> impl Iterator<Item = (&wgpu::Buffer, u64, u64)> {
        let count = (self.slots[layers] / PROMPT_TILE) as u64;
        tiles.flat_map(move |tile| {
            let caches = self.runner.caches(layers);
            caches.map(move |cache| {
                let size = cache.size() / count;
                (cache, u64::from(tile) * size, size)
            })
        })
    }

    /// Compile all Metal pipelines and prime the resident command path.
    pub fn warmup(&mut self) -> Result<(), ModelError> {
        let hidden = vec![0; self.config.hidden_size() * 4];
        let state = self.start()?;
        self.runner
            .advance_hidden(&hidden, &[(&state, 1)], 1)
            .map(|_| ())
            .map_err(|_| ModelError::InvalidState)
    }
}

impl Model for MuseGpuModel {
    type State = MuseGpuState;

    fn start(&mut self) -> Result<Self::State, ModelError> {
        let tiles = 0..self.capacity.div_ceil(PROMPT_TILE) as u32;
        Ok(MuseGpuState {
            tiles: tiles.map(|tile| [tile; 2]).collect(),
            position: 0,
            pictures: Vec::new(),
        })
    }

    fn prefill(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<(), ModelError> {
        self.forward(state, ids, 0)?;
        self.runner.gpu.wait().map_err(|_| ModelError::InvalidState)
    }

    fn advance(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<Logits, ModelError> {
        let mut raw = self.forward(state, ids, 1)?;
        for value in &mut raw {
            *value = self.softcap(*value);
        }
        Ok(Logits::new(raw))
    }

    fn candidates(
        &mut self,
        state: &mut Self::State,
        ids: &[u32],
    ) -> Result<Vec<Candidate>, ModelError> {
        let raw = self.forward(state, ids, 1)?;
        self.best(&raw)
    }

    fn verify_window(&self) -> usize {
        VERIFY_BATCH
    }

    fn verify(
        &mut self,
        texts: &mut [(&mut Self::State, &[u32])],
        pick: &mut dyn FnMut(usize, &[Candidate]) -> u32,
    ) -> Result<Vec<Vec<u32>>, ModelError> {
        let rows = texts.iter().map(|(_, ids)| ids.len()).sum();
        if rows > VERIFY_BATCH {
            return Err(ModelError::InvalidInput);
        }
        let parts = texts.iter().map(|(state, ids)| (&**state, *ids));
        let parts: Vec<(&MuseGpuState, &[u32])> = parts.collect();
        for (state, ids) in &parts {
            self.check(state, ids)?;
        }
        let raw = self.pass(&parts, rows)?;
        let mut rest = &raw[..];
        let mut all = Vec::with_capacity(texts.len());
        for (index, (state, ids)) in texts.iter_mut().enumerate() {
            let logits;
            (logits, rest) = rest.split_at(ids.len() * self.config.vocab_size());
            let mut chosen = Vec::with_capacity(ids.len());
            for row in logits.chunks_exact(self.config.vocab_size()) {
                let next = pick(index, &self.best(row)?);
                chosen.push(next);
                if ids.get(chosen.len()) != Some(&next) {
                    break;
                }
            }
            // Rejected writes are beyond the cursor. The sliding ring reserves one batch of headroom.
            state.position += chosen.len();
            all.push(chosen);
        }
        Ok(all)
    }

    fn draft(
        &mut self,
        texts: &[(&Self::State, u32, usize)],
        pick: &mut dyn FnMut(usize, &[Candidate]) -> u32,
    ) -> Result<(), ModelError> {
        let Some(draft) = &self.runner.draft else {
            return Ok(());
        };
        if texts.iter().map(|(.., count)| count).sum::<usize>() > VERIFY_BATCH {
            return Err(ModelError::InvalidInput);
        }
        let mut hidden = Vec::new();
        for (_, id, count) in texts {
            let masks = std::iter::repeat_n(&draft.mask_token, count - 1);
            for token in std::iter::once(id).chain(masks) {
                let embed = self.words.row(*token, &self.config)?;
                hidden.extend(embed.into_iter().flat_map(f32::to_le_bytes));
            }
        }
        let blocks = Vec::from_iter(texts.iter().map(|(state, _, count)| (*state, *count)));
        let (logits, gates) = self
            .runner
            .run_draft(draft, &hidden, &blocks)
            .map_err(|_| ModelError::InvalidState)?;
        let (mut logits, mut gates) = (&logits[..], &gates[..]);
        for (index, (_, id, count)) in texts.iter().enumerate() {
            let (block, gate);
            (block, logits) = logits.split_at(count * self.config.vocab_size());
            (gate, gates) = gates.split_at(count * SELECTOR_RANK);
            let mut pick = |candidates: &[Candidate]| pick(index, candidates);
            let selector = &draft.selector_weights;
            selector.select(*id, block, gate, &mut pick)?;
        }
        Ok(())
    }

    fn shared_cache(&self) -> Option<SharedCache> {
        self.prefix_cache.then(|| SharedCache {
            tiles: self.slots.map(|slots| slots / PROMPT_TILE),
            window: self.config.sliding_window(),
        })
    }

    fn tile_sizes(&self) -> [usize; 2] {
        [FULL, SLIDING].map(|layers| {
            let parts = self.parts(layers, [0].into_iter());
            parts.map(|(.., size)| size as usize).sum()
        })
    }

    fn export_tiles(&mut self, tiles: &[Tile]) -> Result<Vec<u8>, ModelError> {
        let Gpu { device, queue } = &self.runner.gpu;
        let size = self.tile_sizes().iter().sum::<usize>() * tiles.len();
        let usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
        let saved = create_buffer(device, queue, size, usage, &[]);
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut offset = 0;
        for layers in [FULL, SLIDING] {
            let tiles = tiles.iter().map(|tile| tile[layers]);
            for (cache, place, size) in self.parts(layers, tiles) {
                encoder.copy_buffer_to_buffer(cache, place, &saved, offset, size);
                offset += size;
            }
        }
        queue.submit(Some(encoder.finish()));
        self.runner
            .gpu
            .read_bytes(&saved, size as u64, |bytes| Vec::from(bytes))
            .map_err(|_| ModelError::InvalidState)
    }

    fn import_tiles(
        &mut self,
        layers: usize,
        tiles: &[u32],
        saved: &[u8],
    ) -> Result<(), ModelError> {
        if saved.len() != self.tile_sizes()[layers] * tiles.len() {
            return Err(ModelError::InvalidCheckpoint);
        }
        let Gpu { device, queue } = &self.runner.gpu;
        let usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let saved = create_buffer(device, queue, saved.len(), usage, saved);
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut offset = 0;
        for (cache, place, size) in self.parts(layers, tiles.iter().copied()) {
            encoder.copy_buffer_to_buffer(&saved, offset, cache, place, size);
            offset += size;
        }
        queue.submit(Some(encoder.finish()));
        self.runner.gpu.wait().map_err(|_| ModelError::InvalidState)
    }

    fn touch(&mut self) {
        self.runner.touch();
    }

    fn checkpoint(&mut self, _state: &Self::State) -> Result<Checkpoint, ModelError> {
        Err(ModelError::InvalidCheckpoint)
    }

    fn restore(&mut self, _snapshot: &Checkpoint) -> Result<Self::State, ModelError> {
        Err(ModelError::InvalidCheckpoint)
    }

    fn context_limit(&self) -> usize {
        self.capacity
    }

    fn valid_token_count(&self) -> usize {
        self.config.vocab_size()
    }
}

/// Load and warm the GPU-resident Muse model.
pub fn load_muse_gpu(
    directory: &std::path::Path,
    context: usize,
) -> Result<LoadedMuseGpu, BackendError> {
    load_muse_gpu_with_cache(directory, context, None)
}

/// Lets all texts share the KV cache, whose sliding layers have room for this many tokens.
pub fn load_muse_gpu_with_cache(
    directory: &std::path::Path,
    context: usize,
    sliding: Option<usize>,
) -> Result<LoadedMuseGpu, BackendError> {
    let config = load_config(directory)?;
    let (model, tokenizer) = with_tokenizer(directory, || {
        let mut model = load_model(directory, config, context, sliding)?;
        model.warmup()?;
        Ok(model)
    })?;
    Ok(LoadedMuseGpu { model, tokenizer })
}

fn load_model(
    directory: &Path,
    config: MuseGlimmerConfig,
    context: usize,
    sliding: Option<usize>,
) -> Result<MuseGpuModel, BackendError> {
    let capacity = context.max(1).min(config.max_position_embeddings());
    // The last KV write of a batch must leave the first query's window intact.
    let ring = config.sliding_window() + PREFILL_BATCH - 1;
    let slots = [capacity, sliding.unwrap_or(ring).min(capacity)];
    let slots = slots.map(|slots| slots.next_multiple_of(PROMPT_TILE));
    let (mut runner, words) = load_target(directory, &config, capacity, slots)?;
    if let Some(path) = find_file(directory, |name| name.starts_with("dflash"))? {
        let file = GgufFile::open(&path)?;
        let weights = load_draft(&file, &config)?;
        let draft = DraftGpu::new(&runner, &config, weights, slots[SLIDING])?;
        runner.draft = Some(draft);
    }
    Ok(MuseGpuModel {
        config,
        words,
        runner,
        capacity,
        slots,
        prefix_cache: sliding.is_some(),
        vision: None,
    })
}

/// Puts the layers and the output head on the GPU.
fn load_target(
    directory: &Path,
    config: &MuseGlimmerConfig,
    capacity: usize,
    slots: [usize; 2],
) -> Result<(GpuRunner, Words), BackendError> {
    if let Some(path) = find_gguf(directory)? {
        let file = GgufFile::open(&path)?;
        let weights = read_weights(&file, config, Ok)?;
        let matrices = weights.layers.iter().flat_map(MuseLayerWeights::matrices);
        let is_q4k = |matrix: &StoredMatrix| matrix.kind == GGML_TYPE_Q4_K;
        if matrices.chain([&weights.lm_head]).all(is_q4k) {
            let (layers, norm) = (weights.layers, &weights.final_norm);
            let runner = GpuRunner::new(config, layers, &weights.lm_head, norm, capacity, slots)?;
            return Ok((runner, Words::File(file)));
        }
    }
    let weights = load_weights_for_directory(directory, config)?;
    weights.validate(config)?;
    let (layers, norm) = (weights.layers, &weights.final_norm);
    let runner = GpuRunner::new(config, layers, &weights.lm_head, norm, capacity, slots)?;
    Ok((runner, Words::Memory(weights.embed_tokens)))
}
