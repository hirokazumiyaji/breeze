//! Embedded GDN recurrence pipeline validation.

use crate::MetalError;
use crate::device::block_on;

pub(crate) struct GdnPipelines {
    _pipeline: wgpu::ComputePipeline,
    _fused_pipeline: wgpu::ComputePipeline,
}

impl GdnPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self, MetalError> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-gdn"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/gdn_state.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-gdn"),
            layout: None,
            module: &shader,
            entry_point: Some("gdn_state_update"),
            compilation_options: Default::default(),
            cache: None,
        });
        let fused_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-gdn-fused"),
            layout: None,
            module: &shader,
            entry_point: Some("gdn_state_update_fused"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = block_on(device.pop_error_scope()) {
            return Err(MetalError::Shader(format!("{error}")));
        }
        Ok(Self {
            _pipeline: pipeline,
            _fused_pipeline: fused_pipeline,
        })
    }
}
