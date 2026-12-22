//! Metal Shading Language kernels that WGSL cannot express.
#![cfg(target_os = "macos")]

/// Q4_K prompt tile of 64 rows by 64 tokens built on `simdgroup_matrix`.
///
/// The pipeline must use the Q4_K projection bind group layout with packed FP16
/// activations. Row counts must be multiples of 64, and buffers must hold a
/// multiple of 64 tokens.
#[allow(unsafe_code)]
pub fn q4k_prefill(device: &wgpu::Device) -> wgpu::ShaderModule {
    // SAFETY: The source is fixed, its loops are bounded by the column count, and
    // it stays in bounds for buffers that meet the shape requirements above.
    unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough::Msl(
            wgpu::ShaderModuleDescriptorMsl {
                entry_point: String::from("prefill"),
                label: Some("breeze-q4k-prefill"),
                num_workgroups: (128, 1, 1),
                source: include_str!("../shaders/q4k_prefill.metal").into(),
            },
        ))
    }
}
