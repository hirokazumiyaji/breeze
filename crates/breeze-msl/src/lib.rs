//! Metal Shading Language kernels that WGSL cannot express.
#![cfg(target_os = "macos")]

/// Q4_K prompt tile of 64 rows by 64 tokens built on `simdgroup_matrix`.
///
/// The pipeline must use the Q4_K projection bind group layout with packed FP16
/// activations. Matrices must have multiples of 64 rows and 256 columns, and
/// buffers must hold a multiple of 64 tokens.
pub fn q4k_prefill(device: &wgpu::Device) -> wgpu::ShaderModule {
    prefill_tile(device, "Q4_K")
}

/// How `prefill` finds the weights of a matrix, in tiles of 64 rows and 32 columns.
pub enum Weights {
    /// FP16 values: the first eight columns of all rows, then the next eight.
    Half,
    /// GGML blocks: the scales and minimums of all rows, then their codes.
    Q4_1,
    /// GGML blocks: the scales of all rows, then their codes.
    Q8_0,
}

/// The tile of `q4k_prefill` for other weights.
///
/// Matrices must have multiples of 64 rows and 32 columns. Each element of the
/// activations holds eight columns of a token, and eight tokens take turns.
pub fn prefill(device: &wgpu::Device, weights: &Weights) -> wgpu::ShaderModule {
    let weights = match weights {
        Weights::Half => "HALF",
        Weights::Q4_1 => "Q4_1",
        Weights::Q8_0 => "Q8_0",
    };
    prefill_tile(device, weights)
}

fn prefill_tile(device: &wgpu::Device, weights: &str) -> wgpu::ShaderModule {
    let shader = include_str!("../shaders/prefill.metal");
    let source = format!("#define WEIGHTS {weights}\n{shader}");
    module(device, "prefill", 128, &source)
}

/// Q4_K tile of 16 rows by 8 tokens for batches too small for `q4k_prefill`.
///
/// The pipeline must use the Q4_K projection bind group layout. Matrices must have
/// a multiple of 256 columns and be padded to a multiple of 64 rows. Buffers must
/// hold a multiple of 8 tokens.
pub fn q4k_batch(device: &wgpu::Device) -> wgpu::ShaderModule {
    module(
        device,
        "project_batch",
        416,
        include_str!("../shaders/q4k_batch.metal"),
    )
}

const MATRIX: &str = include_str!("../shaders/matrix.metal");

/// How `attention` reads and writes the buffers it shares with other kernels.
pub struct AttentionLayout {
    /// Keys and values are cached in FP16.
    pub f16_cache: bool,
    /// Outputs follow the order of Q4_K projection inputs.
    pub lanes: bool,
    /// All tokens of a run see each other, and outputs are not gated.
    pub draft: bool,
}

/// Attention of eight queries per threadgroup built on `simdgroup_matrix`. The
/// entry `attention` leaves partial sums for the entry `merge_attention`.
///
/// The pipelines must use the attention bind group layout. Heads must have 128
/// channels, and each KV head must serve a multiple of 8 query heads unless the runs
/// of every batch have several tokens. The KV cache must consist of tiles of 64 slots,
/// and buffers must hold a multiple of 8 tokens. The output buffer also needs room for
/// 1,040 floats per eight queries and split. There must be at least one split.
pub fn attention(
    device: &wgpu::Device,
    entry: &str,
    layout: &AttentionLayout,
) -> wgpu::ShaderModule {
    let threads = if entry == "attention" { 32 } else { 128 };
    let source = format!(
        "{MATRIX}\ntypedef {} Cached;\nconstant bool LANES = {};\nconstant bool DRAFT = {};\n{}",
        if layout.f16_cache { "half" } else { "float" },
        layout.lanes,
        layout.draft,
        include_str!("../shaders/attention.metal"),
    );
    module(device, entry, threads, &source)
}

/// Attention between the patches of a picture, 16 heads of 96 channels, built on
/// `simdgroup_matrix`. The number of patches must be a multiple of 64.
///
/// The bindings are the queries, keys and values, the windows, the output and a
/// uniform that starts with the number of patches. Queries, keys and values are FP16
/// in the order head, patch, channel. For each 64 patches the windows hold four
/// integers: the first and the end of the groups of 64 patches that they see, and how
/// many patches of their own group are real. Outputs follow the order of `prefill`
/// activations.
pub fn window_attention(device: &wgpu::Device) -> wgpu::ShaderModule {
    let shader = include_str!("../shaders/window_attention.metal");
    let source = format!("{MATRIX}\n{shader}");
    module(device, "window_attention", 128, &source)
}

#[allow(unsafe_code)]
fn module(device: &wgpu::Device, entry: &str, threads: u32, source: &str) -> wgpu::ShaderModule {
    // SAFETY: Only the fixed sources above reach this call. Their loops are bounded
    // by the shape parameters, and they stay in bounds for buffers that meet the
    // documented requirements.
    unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough::Msl(
            wgpu::ShaderModuleDescriptorMsl {
                entry_point: String::from(entry),
                label: Some(entry),
                num_workgroups: (threads, 1, 1),
                source: source.into(),
            },
        ))
    }
}
