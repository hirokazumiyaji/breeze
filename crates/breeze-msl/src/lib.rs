//! Metal Shading Language kernels that WGSL cannot express.
#![cfg(target_os = "macos")]

/// Q4_K prompt tile of 64 rows by 64 tokens built on `simdgroup_matrix`.
///
/// The pipeline must use the Q4_K projection bind group layout with packed FP16
/// activations. Matrices must have multiples of 64 rows and 256 columns, and
/// buffers must hold a multiple of 64 tokens.
pub fn q4k_prefill(device: &wgpu::Device) -> wgpu::ShaderModule {
    module(
        device,
        "prefill",
        128,
        include_str!("../shaders/q4k_prefill.metal"),
    )
}

/// Attention of eight queries per threadgroup built on `simdgroup_matrix`. The
/// entry `attention` leaves partial sums for the entry `merge_attention`. The KV cache
/// holds FP16 or FP32.
///
/// The pipelines must use the attention bind group layout. Heads must have 128
/// channels, and each KV head must serve a multiple of 8 query heads unless every
/// batch has several tokens. The KV cache must have a multiple of 8 slots, and
/// buffers must hold a multiple of 8 tokens. The output buffer also needs room for
/// 1,040 floats per eight queries and split. There must be at least one split.
pub fn attention(device: &wgpu::Device, entry: &str, f16_cache: bool) -> wgpu::ShaderModule {
    let threads = if entry == "attention" { 32 } else { 128 };
    let source = format!(
        "typedef {} Cached;\n{}",
        if f16_cache { "half" } else { "float" },
        include_str!("../shaders/attention.metal"),
    );
    module(device, entry, threads, &source)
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
