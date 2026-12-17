//! Embedded PLE compute pipeline validation.

use crate::MetalError;
use crate::device::block_on;

pub(crate) struct PlePipelines {
    _pipeline: wgpu::ComputePipeline,
}

impl PlePipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self, MetalError> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-ple"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/ple.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-ple"),
            layout: None,
            module: &shader,
            entry_point: Some("ple_gate_conv"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = block_on(device.pop_error_scope()) {
            return Err(MetalError::Shader(format!("{error}")));
        }
        Ok(Self {
            _pipeline: pipeline,
        })
    }
}
