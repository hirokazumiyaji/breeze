//! GPU-resident Muse Glimmer 1.5 forward used by the Metal execution path.
//!
//! All layer operations (RMS norms, GEMV, QK norm/RoPE, attention/gating,
//! SwiGLU and residuals) are recorded into one command encoder per token, so
//! the host only reads back logits at the end of a token.

use std::future::Future;
use std::num::NonZeroU64;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use breeze_core::quant::Encoding;
use breeze_models::muse_glimmer::config::{LayerType, MuseGlimmerConfig};
use breeze_models::{Checkpoint, Logits, Model, ModelError};

use crate::backend::BackendError;
use crate::muse_backend::{LoadedMuseParts, load_muse_parts};
use crate::muse_metal::{AffineMatrix, AffineMuseWeights};
use crate::muse_tokenizer::MuseTokenizer;

const GEMV_PIPELINE_SOURCE: &str = include_str!("../../breeze-metal/shaders/dequant_gemv.wgsl");
const RMS_NORM_SOURCE: &str = include_str!("../shaders/rms_norm.wgsl");
const QK_ROPE_KV_SOURCE: &str = include_str!("../shaders/qk_rope_kv.wgsl");
const ATTENTION_SOURCE: &str = include_str!("../shaders/attention.wgsl");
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

fn open_device() -> Result<(wgpu::Device, wgpu::Queue), BackendError> {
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
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("breeze-muse-gpu"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|error| BackendError::Budget(format!("Metal device failed: {error}")))?;
    Ok((device, queue))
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
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    Ok(
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        }),
    )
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

fn bg_read<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn bg_read_offset<'a>(
    binding: u32,
    buffer: &'a wgpu::Buffer,
    offset: u64,
    size: u64,
) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset,
            size: NonZeroU64::new(size),
        }),
    }
}

fn bg_uniform<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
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

struct GpuChunk {
    weight: wgpu::Buffer,
    params: wgpu::Buffer,
    first_row: usize,
    rows: usize,
}

struct GpuMatrix {
    chunks: Vec<GpuChunk>,
    columns: usize,
}

fn upload_matrix(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    matrix: &AffineMatrix,
) -> Result<GpuMatrix, BackendError> {
    let rows = matrix.rows();
    let columns = matrix.columns();
    let row_stride = Encoding::affine4()
        .row_bytes(columns)
        .map_err(|error| BackendError::Io(format!("affine row stride failed: {error}")))?;
    let binding_limit = usize::try_from(device.limits().max_storage_buffer_binding_size)
        .unwrap_or(64 * 1024 * 1024)
        .min(256 * 1024 * 1024);
    let max_rows = (binding_limit / row_stride).max(1);
    let chunk_rows = if rows <= max_rows {
        rows
    } else {
        let aligned = max_rows - (max_rows % 64);
        if aligned == 0 {
            return Err(BackendError::Io(String::from(
                "affine row is too large for the Metal binding limit",
            )));
        }
        aligned
    };
    let mut chunks = Vec::new();
    let mut first_row = 0_usize;
    while first_row < rows {
        let chunk_rows = chunk_rows.min(rows - first_row);
        let start = first_row * row_stride;
        let end = (first_row + chunk_rows) * row_stride;
        let weight = create_buffer(
            device,
            queue,
            chunk_rows * row_stride,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            &matrix.bytes()[start..end],
        );
        let mut params = Vec::with_capacity(20);
        for value in [
            chunk_rows as u32,
            columns as u32,
            row_stride as u32,
            64_u32,
            4_u32,
        ] {
            params.extend_from_slice(&value.to_le_bytes());
        }
        let params = create_buffer(
            device,
            queue,
            20,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            &params,
        );
        chunks.push(GpuChunk {
            weight,
            params,
            first_row,
            rows: chunk_rows,
        });
        first_row += chunk_rows;
    }
    Ok(GpuMatrix { chunks, columns })
}

struct GemvOp {
    binds: Vec<wgpu::BindGroup>,
    workgroups: Vec<u32>,
    specialized: bool,
}

fn gemv_op(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    matrix: &GpuMatrix,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
) -> GemvOp {
    let specialized = matrix.columns.is_multiple_of(64);
    let mut binds = Vec::new();
    let mut workgroups = Vec::new();
    for chunk in &matrix.chunks {
        let offset = (chunk.first_row * 4) as u64;
        let size = (chunk.rows * 4) as u64;
        let entries = [
            bg_read(0, &chunk.weight),
            bg_read(1, input),
            bg_read_offset(2, output, offset, size),
            bg_uniform(3, &chunk.params),
        ];
        binds.push(make_bind_group(device, layout, &entries));
        workgroups.push(if specialized {
            (chunk.rows as u32).div_ceil(32)
        } else {
            chunk.rows as u32
        });
    }
    GemvOp {
        binds,
        workgroups,
        specialized,
    }
}

struct Pipelines {
    gemv: wgpu::ComputePipeline,
    gemv_generic: wgpu::ComputePipeline,
    gemv_layout: wgpu::BindGroupLayout,
    norm: wgpu::ComputePipeline,
    norm_layout: wgpu::BindGroupLayout,
    qk: wgpu::ComputePipeline,
    qk_layout: wgpu::BindGroupLayout,
    attn: wgpu::ComputePipeline,
    attn_layout: wgpu::BindGroupLayout,
    silu: wgpu::ComputePipeline,
    silu_layout: wgpu::BindGroupLayout,
}

fn create_pipelines(device: &wgpu::Device) -> Result<Pipelines, BackendError> {
    let gemv_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, false),
            uniform_entry(3),
        ],
    );
    let gemv = compute_pipeline(
        device,
        GEMV_PIPELINE_SOURCE,
        "gemv_affine4_group64",
        &gemv_layout,
    )?;
    let gemv_generic = compute_pipeline(device, GEMV_PIPELINE_SOURCE, "gemv_affine", &gemv_layout)?;
    let norm_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, false),
            uniform_entry(4),
        ],
    );
    let norm = compute_pipeline(device, RMS_NORM_SOURCE, "rms_norm", &norm_layout)?;
    let qk_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, false),
            storage_entry(2, false),
            storage_entry(3, false),
            uniform_entry(4),
            uniform_entry(5),
        ],
    );
    let qk = compute_pipeline(device, QK_ROPE_KV_SOURCE, "qk_rope_kv", &qk_layout)?;
    let attn_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, false),
            storage_entry(5, false),
            uniform_entry(6),
            uniform_entry(7),
        ],
    );
    let attn = compute_pipeline(device, ATTENTION_SOURCE, "attention", &attn_layout)?;
    let silu_layout = compute_layout(
        device,
        &[
            storage_entry(0, true),
            storage_entry(1, false),
            uniform_entry(2),
        ],
    );
    let silu = compute_pipeline(device, SILU_MUL_SOURCE, "silu_mul", &silu_layout)?;
    Ok(Pipelines {
        gemv,
        gemv_generic,
        gemv_layout,
        norm,
        norm_layout,
        qk,
        qk_layout,
        attn,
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

struct Shared {
    hidden0: wgpu::Buffer,
    hidden1: wgpu::Buffer,
    normed: wgpu::Buffer,
    qkv: wgpu::Buffer,
    q_out: wgpu::Buffer,
    attention: wgpu::Buffer,
    projected: wgpu::Buffer,
    pre_mlp: wgpu::Buffer,
    gate_up: wgpu::Buffer,
    activated: wgpu::Buffer,
    down: wgpu::Buffer,
    final_buf: wgpu::Buffer,
    logits: wgpu::Buffer,
    scores: wgpu::Buffer,
    position: wgpu::Buffer,
    input_norm_params: wgpu::Buffer,
    post_norm_params: wgpu::Buffer,
    final_norm_params: wgpu::Buffer,
    silu_params: wgpu::Buffer,
}

struct LayerGpu {
    input_norm: wgpu::BindGroup,
    pre_ffn_norm: wgpu::BindGroup,
    post_attn_norm: wgpu::BindGroup,
    post_ffn_norm: wgpu::BindGroup,
    qk: wgpu::BindGroup,
    attention: wgpu::BindGroup,
    qkv: GemvOp,
    o_proj: GemvOp,
    mlp_gate_up: GemvOp,
    mlp_down: GemvOp,
}

struct GpuRunner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Pipelines,
    shared: Shared,
    layers: Vec<LayerGpu>,
    final_norm: wgpu::BindGroup,
    lm_head: GemvOp,
    logits_staging: wgpu::Buffer,
    silu_bind: wgpu::BindGroup,
    num_heads: usize,
    num_kv_heads: usize,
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

fn make_norm_bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    input: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    residual: &wgpu::Buffer,
    output: &wgpu::Buffer,
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let entries = [
        bg_read(0, input),
        bg_read(1, weight),
        bg_read(2, residual),
        bg_read_offset(3, output, 0, output.size()),
        bg_uniform(4, params),
    ];
    make_bind_group(device, layout, &entries)
}

impl GpuRunner {
    fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: &MuseGlimmerConfig,
        layers: Vec<crate::muse_metal::AffineMuseLayerWeights>,
        lm_head: &AffineMatrix,
        final_norm: &[f32],
        capacity: usize,
    ) -> Result<Self, BackendError> {
        let pipelines = create_pipelines(&device)?;
        let hidden = config.hidden_size();
        let intermediate = config.intermediate_size();
        let vocab = config.vocab_size();
        let head_dim = config.head_dim();
        let num_heads = config.num_attention_heads();
        let num_kv_heads = config.num_key_value_heads();
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let qkv_len = q_dim * 2 + kv_dim * 2;

        let hidden_buf =
            |name_size: usize| create_buffer(&device, &queue, name_size * 4, storage_usage(), &[]);
        let shared = Shared {
            hidden0: hidden_buf(hidden),
            hidden1: hidden_buf(hidden),
            normed: hidden_buf(hidden),
            qkv: hidden_buf(qkv_len),
            q_out: hidden_buf(q_dim),
            attention: hidden_buf(q_dim),
            projected: hidden_buf(hidden),
            pre_mlp: hidden_buf(hidden),
            gate_up: hidden_buf(intermediate * 2),
            activated: hidden_buf(intermediate),
            down: hidden_buf(hidden),
            final_buf: hidden_buf(hidden),
            logits: create_buffer(
                &device,
                &queue,
                vocab * 4,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                &[],
            ),
            scores: create_buffer(
                &device,
                &queue,
                num_heads * capacity * 4,
                storage_usage(),
                &[],
            ),
            position: create_buffer(
                &device,
                &queue,
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                &uniform_bytes(&[0]),
            ),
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
        let gate_offset = q_dim + 2 * kv_dim;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let mut gpu_layers = Vec::with_capacity(layers.len());
        for (index, layer) in layers.into_iter().enumerate() {
            let crate::muse_metal::AffineMuseLayerWeights {
                input_layernorm,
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
            let qkv_gate_host =
                AffineMatrix::concat_rows(&[&q_proj, &k_proj, &v_proj, &attention_gate])?;
            let mlp_gate_up_host = AffineMatrix::concat_rows(&[&mlp_gate, &mlp_up])?;
            let input_norm_weight = upload_f32(&device, &queue, &input_layernorm);
            let post_attn_weight = upload_f32(&device, &queue, &post_attention_layernorm);
            let pre_ffn_weight = upload_f32(&device, &queue, &pre_feedforward_layernorm);
            let post_ffn_weight = upload_f32(&device, &queue, &post_feedforward_layernorm);
            let input_norm = make_norm_bind(
                &device,
                &pipelines.norm_layout,
                &shared.hidden0,
                &input_norm_weight,
                &shared.hidden0,
                &shared.normed,
                &shared.input_norm_params,
            );
            let pre_ffn_norm = make_norm_bind(
                &device,
                &pipelines.norm_layout,
                &shared.hidden1,
                &pre_ffn_weight,
                &shared.hidden1,
                &shared.pre_mlp,
                &shared.input_norm_params,
            );
            let post_attn_norm = make_norm_bind(
                &device,
                &pipelines.norm_layout,
                &shared.projected,
                &post_attn_weight,
                &shared.hidden0,
                &shared.hidden1,
                &shared.post_norm_params,
            );
            let post_ffn_norm = make_norm_bind(
                &device,
                &pipelines.norm_layout,
                &shared.down,
                &post_ffn_weight,
                &shared.hidden1,
                &shared.hidden0,
                &shared.post_norm_params,
            );
            let qkv = upload_matrix(&device, &queue, &qkv_gate_host)?;
            let o = upload_matrix(&device, &queue, &o_proj)?;
            let gate_up = upload_matrix(&device, &queue, &mlp_gate_up_host)?;
            let down = upload_matrix(&device, &queue, &mlp_down)?;
            let qkv_op = gemv_op(
                &device,
                &pipelines.gemv_layout,
                &qkv,
                &shared.normed,
                &shared.qkv,
            );
            let o_proj_op = gemv_op(
                &device,
                &pipelines.gemv_layout,
                &o,
                &shared.attention,
                &shared.projected,
            );
            let gate_up_op = gemv_op(
                &device,
                &pipelines.gemv_layout,
                &gate_up,
                &shared.pre_mlp,
                &shared.gate_up,
            );
            let down_op = gemv_op(
                &device,
                &pipelines.gemv_layout,
                &down,
                &shared.activated,
                &shared.down,
            );
            let keys = create_buffer(&device, &queue, capacity * kv_dim * 4, storage_usage(), &[]);
            let values =
                create_buffer(&device, &queue, capacity * kv_dim * 4, storage_usage(), &[]);
            let mut qk_params = Vec::with_capacity(32);
            for value in [
                head_dim as u32,
                num_heads as u32,
                num_kv_heads as u32,
                q_dim as u32,
                kv_dim as u32,
                config.qk_scale_factor().to_bits(),
                config.layer_rope_theta()[index].to_bits(),
                config.rms_norm_eps().to_bits(),
            ] {
                qk_params.extend_from_slice(&value.to_le_bytes());
            }
            let qk_params = create_buffer(
                &device,
                &queue,
                32,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                &qk_params,
            );
            let sliding = config.layer_types()[index] == LayerType::Sliding;
            let mut attn_params = Vec::with_capacity(48);
            for value in [
                head_dim as u32,
                num_heads as u32,
                num_kv_heads as u32,
                config.sliding_window() as u32,
                u32::from(sliding),
                capacity as u32,
                kv_dim as u32,
                q_dim as u32,
                gate_offset as u32,
                scale.to_bits(),
                0_u32,
                0_u32,
            ] {
                attn_params.extend_from_slice(&value.to_le_bytes());
            }
            let attn_params = create_buffer(
                &device,
                &queue,
                48,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                &attn_params,
            );
            let qk_entries = [
                bg_read(0, &shared.qkv),
                bg_read(1, &shared.q_out),
                bg_read(2, &keys),
                bg_read(3, &values),
                bg_uniform(4, &qk_params),
                bg_uniform(5, &shared.position),
            ];
            let qk_bind = make_bind_group(&device, &pipelines.qk_layout, &qk_entries);
            let attn_entries = [
                bg_read(0, &shared.q_out),
                bg_read(1, &keys),
                bg_read(2, &values),
                bg_read(3, &shared.qkv),
                bg_read(4, &shared.scores),
                bg_read(5, &shared.attention),
                bg_uniform(6, &attn_params),
                bg_uniform(7, &shared.position),
            ];
            let attention_bind = make_bind_group(&device, &pipelines.attn_layout, &attn_entries);
            gpu_layers.push(LayerGpu {
                input_norm,
                pre_ffn_norm,
                post_attn_norm,
                post_ffn_norm,
                qk: qk_bind,
                attention: attention_bind,
                qkv: qkv_op,
                o_proj: o_proj_op,
                mlp_gate_up: gate_up_op,
                mlp_down: down_op,
            });
        }
        let final_norm_weight = upload_f32(&device, &queue, final_norm);
        let final_norm = make_norm_bind(
            &device,
            &pipelines.norm_layout,
            &shared.hidden0,
            &final_norm_weight,
            &shared.hidden0,
            &shared.final_buf,
            &shared.final_norm_params,
        );
        let lm_head_matrix = upload_matrix(&device, &queue, lm_head)?;
        let lm_head = gemv_op(
            &device,
            &pipelines.gemv_layout,
            &lm_head_matrix,
            &shared.final_buf,
            &shared.logits,
        );
        let logits_staging = create_buffer(
            &device,
            &queue,
            vocab * 4,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &[],
        );
        let silu_entries = [
            bg_read(0, &shared.gate_up),
            bg_read_offset(1, &shared.activated, 0, shared.activated.size()),
            bg_uniform(2, &shared.silu_params),
        ];
        let silu_bind = make_bind_group(&device, &pipelines.silu_layout, &silu_entries);
        Ok(Self {
            device,
            queue,
            pipelines,
            shared,
            layers: gpu_layers,
            final_norm,
            lm_head,
            logits_staging,
            silu_bind,
            num_heads,
            num_kv_heads,
            intermediate,
        })
    }
}

fn record_pass(
    pass: &mut wgpu::ComputePass<'_>,
    pipeline: &wgpu::ComputePipeline,
    bind: &wgpu::BindGroup,
    workgroups: u32,
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind, &[]);
    pass.dispatch_workgroups(workgroups.max(1), 1, 1);
}

fn record_op(pass: &mut wgpu::ComputePass<'_>, pipelines: &Pipelines, op: &GemvOp) {
    let pipeline = if op.specialized {
        &pipelines.gemv
    } else {
        &pipelines.gemv_generic
    };
    for (bind, workgroups) in op.binds.iter().zip(op.workgroups.iter()) {
        record_pass(pass, pipeline, bind, *workgroups);
    }
}

impl GpuRunner {
    fn advance_hidden(
        &mut self,
        hidden: &[f32],
        position: usize,
        want_logits: bool,
    ) -> Result<Vec<f32>, BackendError> {
        if hidden.len() != self.shared.hidden0.size() as usize / 4 {
            return Err(BackendError::Io(String::from("hidden size mismatch")));
        }
        self.queue
            .write_buffer(&self.shared.hidden0, 0, &f32_bytes(hidden));
        let mut position_bytes = Vec::with_capacity(16);
        position_bytes.extend_from_slice(&(position as u32).to_le_bytes());
        position_bytes.extend_from_slice(&[0_u8; 12]);
        self.queue
            .write_buffer(&self.shared.position, 0, &position_bytes);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("breeze-muse-gpu-token"),
            });
        let qk_groups = self.pipelines_qk_workgroups();
        let attn_groups = self.num_heads as u32;
        let silu_groups = self.pipelines_silu_workgroups();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("breeze-muse-gpu-token"),
                timestamp_writes: None,
            });
            for layer in &self.layers {
                record_pass(&mut pass, &self.pipelines.norm, &layer.input_norm, 1);
                record_op(&mut pass, &self.pipelines, &layer.qkv);
                record_pass(&mut pass, &self.pipelines.qk, &layer.qk, qk_groups);
                record_pass(
                    &mut pass,
                    &self.pipelines.attn,
                    &layer.attention,
                    attn_groups,
                );
                record_op(&mut pass, &self.pipelines, &layer.o_proj);
                record_pass(&mut pass, &self.pipelines.norm, &layer.post_attn_norm, 1);
                record_pass(&mut pass, &self.pipelines.norm, &layer.pre_ffn_norm, 1);
                record_op(&mut pass, &self.pipelines, &layer.mlp_gate_up);
                record_pass(
                    &mut pass,
                    &self.pipelines.silu,
                    self.silu_bind_group(),
                    silu_groups,
                );
                record_op(&mut pass, &self.pipelines, &layer.mlp_down);
                record_pass(&mut pass, &self.pipelines.norm, &layer.post_ffn_norm, 1);
            }
            record_pass(&mut pass, &self.pipelines.norm, &self.final_norm, 1);
            record_op(&mut pass, &self.pipelines, &self.lm_head);
        }
        if want_logits {
            let size = self.shared.logits.size();
            encoder.copy_buffer_to_buffer(&self.shared.logits, 0, &self.logits_staging, 0, size);
        }
        self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|error| BackendError::Io(format!("Metal poll failed: {error}")))?;
        if !want_logits {
            return Ok(Vec::new());
        }
        let slice = self.logits_staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|error| BackendError::Io(format!("Metal poll failed: {error}")))?;
        let result = receiver
            .recv()
            .map_err(|_| BackendError::Io(String::from("Metal readback callback dropped")))?;
        result.map_err(|error| BackendError::Io(format!("Metal map failed: {error}")))?;
        let data = slice.get_mapped_range();
        let mut logits = Vec::with_capacity(self.shared.logits.size() as usize / 4);
        for index in (0..data.len()).step_by(4) {
            logits.push(f32::from_le_bytes([
                data[index],
                data[index + 1],
                data[index + 2],
                data[index + 3],
            ]));
        }
        drop(data);
        self.logits_staging.unmap();
        Ok(logits)
    }

    fn pipelines_qk_workgroups(&self) -> u32 {
        (self.num_heads + self.num_kv_heads) as u32
    }

    fn pipelines_silu_workgroups(&self) -> u32 {
        (self.intermediate as u32).div_ceil(256)
    }

    fn silu_bind_group(&self) -> &wgpu::BindGroup {
        &self.silu_bind
    }
}

/// GPU-resident Muse Glimmer 1.5 model.
pub struct MuseGpuModel {
    config: MuseGlimmerConfig,
    embed: AffineMatrix,
    runner: GpuRunner,
    capacity: usize,
}

/// Recurrent state for the GPU runner (KV caches live on the GPU).
pub struct MuseGpuState {
    position: usize,
}

impl MuseGpuState {
    pub fn position(&self) -> usize {
        self.position
    }
}

/// Loaded GPU Muse model and tokenizer.
pub struct LoadedMuseGpu {
    pub model: MuseGpuModel,
    pub tokenizer: MuseTokenizer,
}

fn rms_norm_no_scale(input: &[f32], eps: f32) -> Vec<f32> {
    let mut total = 0.0_f32;
    for value in input {
        total += *value * *value;
    }
    let inv = 1.0_f32 / (total / input.len() as f32 + eps).sqrt();
    let mut output = Vec::with_capacity(input.len());
    for value in input {
        output.push(*value * inv);
    }
    output
}

fn tanh_f32(value: f32) -> f32 {
    let magnitude = if value < 0.0 { -value } else { value };
    let exponential = (-2.0 * magnitude).exp();
    let result = (1.0 - exponential) / (1.0 + exponential);
    if value < 0.0 { -result } else { result }
}

impl MuseGpuModel {
    pub fn new(
        config: MuseGlimmerConfig,
        affine: AffineMuseWeights,
        context: usize,
    ) -> Result<Self, BackendError> {
        let capacity = context.max(1).min(config.max_position_embeddings());
        let AffineMuseWeights {
            embed_tokens,
            lm_head,
            final_norm,
            layers,
        } = affine;
        let (device, queue) = open_device()?;
        let runner = GpuRunner::new(
            device,
            queue,
            &config,
            layers,
            &lm_head,
            &final_norm,
            capacity,
        )?;
        Ok(Self {
            config,
            embed: embed_tokens,
            runner,
            capacity,
        })
    }

    /// Compile all Metal pipelines and prime the resident command path.
    pub fn warmup(&mut self) -> Result<(), ModelError> {
        let hidden = vec![0.0_f32; self.config.hidden_size()];
        self.runner
            .advance_hidden(&hidden, 0, true)
            .map(|_| ())
            .map_err(|_| ModelError::InvalidState)
    }

    fn hidden_for_token(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        let token_index = token as usize;
        if token_index >= self.config.vocab_size() {
            return Err(ModelError::InvalidInput);
        }
        let embed = self
            .embed
            .row_values(token_index)
            .map_err(|_| ModelError::InvalidInput)?;
        Ok(rms_norm_no_scale(&embed, self.config.rms_norm_eps()))
    }
}

impl Model for MuseGpuModel {
    type State = MuseGpuState;

    fn start(&mut self) -> Result<Self::State, ModelError> {
        Ok(MuseGpuState { position: 0 })
    }

    fn advance(&mut self, state: &mut Self::State, ids: &[u32]) -> Result<Logits, ModelError> {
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
        let mut raw = Vec::new();
        for (index, id) in ids.iter().enumerate() {
            let hidden = self.hidden_for_token(*id)?;
            let last = index + 1 == ids.len();
            let logits = self
                .runner
                .advance_hidden(&hidden, state.position, last)
                .map_err(|_| ModelError::InvalidState)?;
            if last {
                raw = logits;
            }
            state.position += 1;
        }
        let softcap = self.config.final_logit_softcapping();
        let multiplier = self.config.output_multiplier();
        for value in &mut raw {
            *value = softcap * tanh_f32(*value * multiplier / softcap);
        }
        Ok(Logits::new(raw))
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

/// Load and warm the GPU-resident Muse model, using the affine4 disk cache.
pub fn load_muse_gpu(
    directory: &std::path::Path,
    context: usize,
) -> Result<LoadedMuseGpu, BackendError> {
    let loaded_config = crate::muse_backend::load_config(directory)?;
    let gguf_path = crate::muse_gguf::find_gguf(directory)?;
    let cache = gguf_path
        .as_ref()
        .filter(|path| {
            std::fs::metadata(path)
                .map(|metadata| metadata.len() >= 1024 * 1024 * 1024)
                .unwrap_or(false)
        })
        .and_then(|path| {
            let key = crate::muse_cache::cache_key(path, &loaded_config);
            crate::muse_cache::cache_file(key).map(|file| (file, key))
        });
    let cached = cache
        .as_ref()
        .and_then(|(file, key)| crate::muse_cache::load(file, *key, &loaded_config));
    let (config, tokenizer, affine) = if let Some(affine) = cached {
        let tokenizer = MuseTokenizer::from_file(&directory.join("tokenizer.json"))
            .map_err(|error| BackendError::Io(error.to_string()))?;
        (loaded_config, tokenizer, affine)
    } else {
        let LoadedMuseParts {
            config,
            weights,
            tokenizer,
        } = load_muse_parts(directory)?;
        let affine = AffineMuseWeights::from_muse(&config, &weights)?;
        drop(weights);
        if let Some((file, key)) = cache.as_ref() {
            let _ = crate::muse_cache::save(file, *key, &config, &affine);
        }
        (config, tokenizer, affine)
    };
    let mut model = MuseGpuModel::new(config, affine, context)?;
    model.warmup()?;
    Ok(LoadedMuseGpu { model, tokenizer })
}
