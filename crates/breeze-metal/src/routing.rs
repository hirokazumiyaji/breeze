//! Embedded gated residual and MoE routing pipeline validation.

use crate::MetalError;
use crate::device::block_on;

pub(crate) struct RoutingPipelines {
    _streams: wgpu::ComputePipeline,
    _streams_injection: wgpu::ComputePipeline,
    _moe: wgpu::ComputePipeline,
}

impl RoutingPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self, MetalError> {
        let streams = pipeline(
            device,
            "breeze-streams",
            include_str!("../shaders/streams.wgsl"),
            "streams_mix",
        )?;
        let streams_injection = pipeline(
            device,
            "breeze-streams-injection",
            include_str!("../shaders/streams.wgsl"),
            "streams_gated_injection",
        )?;
        let moe = pipeline(
            device,
            "breeze-moe",
            include_str!("../shaders/moe_routing.wgsl"),
            "moe_topk",
        )?;
        Ok(Self {
            _streams: streams,
            _streams_injection: streams_injection,
            _moe: moe,
        })
    }
}

fn pipeline(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    entry: &str,
) -> Result<wgpu::ComputePipeline, MetalError> {
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(error) = block_on(device.pop_error_scope()) {
        return Err(MetalError::Shader(format!("{error}")));
    }
    Ok(pipeline)
}
