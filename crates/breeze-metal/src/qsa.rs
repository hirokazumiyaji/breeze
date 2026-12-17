//! Embedded QSA attention pipeline validation.

use crate::MetalError;
use crate::device::block_on;

pub(crate) struct QsaPipelines {
    _pipeline: wgpu::ComputePipeline,
    _paged_pipeline: wgpu::ComputePipeline,
}

impl QsaPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self, MetalError> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-qsa"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/qsa_attention.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-qsa"),
            layout: None,
            module: &shader,
            entry_point: Some("qsa_attention"),
            compilation_options: Default::default(),
            cache: None,
        });
        let paged_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-qsa-paged"),
            layout: None,
            module: &shader,
            entry_point: Some("qsa_attention_paged"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = block_on(device.pop_error_scope()) {
            return Err(MetalError::Shader(format!("{error}")));
        }
        Ok(Self {
            _pipeline: pipeline,
            _paged_pipeline: paged_pipeline,
        })
    }
}
