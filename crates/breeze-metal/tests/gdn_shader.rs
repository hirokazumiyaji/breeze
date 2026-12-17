#![forbid(unsafe_code)]

#[cfg(target_os = "macos")]
mod macos {
    use std::future::Future;
    use std::pin::pin;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};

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

    fn round_bf16(value: f32) -> f32 {
        let bits = value.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb);
        f32::from_bits(rounded & 0xffff_0000)
    }

    fn exp_f32(value: f32) -> f32 {
        (value as f64).exp() as f32
    }

    fn sigmoid(value: f32) -> f32 {
        if value >= 0.0 {
            let z = exp_f32(-value);
            1.0 / (1.0 + z)
        } else {
            let z = exp_f32(value);
            z / (1.0 + z)
        }
    }

    fn softplus(value: f32) -> f32 {
        let z = if value > 0.0 {
            exp_f32(-value)
        } else {
            exp_f32(value)
        };
        if value > 0.0 {
            value + (f64::ln_1p(z as f64)) as f32
        } else {
            (f64::ln_1p(z as f64)) as f32
        }
    }

    fn storage_buffer(device: &wgpu::Device, queue: &wgpu::Queue, data: &[f32]) -> wgpu::Buffer {
        let bytes: Vec<u8> = data.iter().flat_map(|value| value.to_le_bytes()).collect();
        let size = bytes.len().max(4) as u64;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gdn-test"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, &bytes);
        buffer
    }

    fn read_buffer(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u8> {
        let size = buffer.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gdn-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gdn-readback"),
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
        queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device.poll(wgpu::PollType::Wait).expect("poll");
        receiver.recv().expect("map").expect("map result");
        let view = slice.get_mapped_range();
        let mut output = Vec::with_capacity(view.len());
        output.extend_from_slice(&view);
        drop(view);
        staging.unmap();
        output
    }

    #[test]
    fn gdn_state_shader_updates_all_heads_with_planar_gates() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..Default::default()
        });
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("adapter");
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gdn-shader-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("device");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-gdn-test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/gdn_state.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-gdn-test"),
            layout: None,
            module: &shader,
            entry_point: Some("gdn_state_update"),
            compilation_options: Default::default(),
            cache: None,
        });
        let key_heads = 1_u32;
        let key_head_dim = 2_u32;
        let value_heads = 2_u32;
        let value_head_dim = 2_u32;
        let keys = [0.5_f32, -0.25];
        let queries = [1.0_f32, 0.5];
        let values = [0.75_f32, -0.5, 0.25, 1.0];
        let gates = [-9.78_f32, -0.1, 0.4, 0.3, 0.6, -0.2, 9.0, 0.1];
        let initial_state = [0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let key_buffer = storage_buffer(&device, &queue, &keys);
        let query_buffer = storage_buffer(&device, &queue, &queries);
        let value_buffer = storage_buffer(&device, &queue, &values);
        let gate_buffer = storage_buffer(&device, &queue, &gates);
        let state_buffer = storage_buffer(&device, &queue, &initial_state);
        let output_buffer = storage_buffer(&device, &queue, &[0.0; 4]);
        let params_bytes: Vec<u8> = [key_heads, key_head_dim, value_heads, value_head_dim]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gdn-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buffer, 0, &params_bytes);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("breeze-gdn-test"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: query_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: key_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: value_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: gate_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: state_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gdn-test"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gdn-test"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(value_heads, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::Wait).expect("poll");
        let state_bytes = read_buffer(&device, &queue, &state_buffer);
        let output_bytes = read_buffer(&device, &queue, &output_buffer);
        let mut actual_state = Vec::new();
        for chunk in state_bytes.chunks_exact(4) {
            actual_state.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let mut actual_output = Vec::new();
        for chunk in output_bytes.chunks_exact(4) {
            actual_output.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let mut expected_state = [0.0_f32; 8];
        let mut expected_output = [0.0_f32; 4];
        let group_ratio = value_heads / key_heads;
        for head in 0..value_heads as usize {
            let group = head / group_ratio as usize;
            let key_base = group * key_head_dim as usize;
            let value_base = head * value_head_dim as usize;
            let state_base = head * key_head_dim as usize * value_head_dim as usize;
            let a = gates[head] + gates[head + value_heads as usize * 2];
            let b = gates[head + value_heads as usize];
            let a_log = gates[head + value_heads as usize * 3];
            let decay = exp_f32(-(exp_f32(a_log) * softplus(a)));
            let beta = round_bf16(sigmoid(b));
            for column in 0..value_head_dim as usize {
                let mut memory = 0.0_f32;
                for row in 0..key_head_dim as usize {
                    let index = state_base + row * value_head_dim as usize + column;
                    memory += keys[key_base + row] * (initial_state[index] * decay);
                }
                let delta = (values[value_base + column] - memory) * beta;
                let mut output = 0.0_f32;
                for row in 0..key_head_dim as usize {
                    let index = state_base + row * value_head_dim as usize + column;
                    let new_state = initial_state[index] * decay + keys[key_base + row] * delta;
                    expected_state[index] = new_state;
                    output += queries[key_base + row] * new_state;
                }
                expected_output[value_base + column] = round_bf16(output);
            }
        }
        for (index, (actual, expected)) in
            actual_state.iter().zip(expected_state.iter()).enumerate()
        {
            assert!(
                (*actual - *expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                "state {index}: {actual} vs {expected}"
            );
        }
        for (index, (actual, expected)) in
            actual_output.iter().zip(expected_output.iter()).enumerate()
        {
            assert_eq!(*actual, *expected, "output {index}");
        }
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn gdn_shader_requires_macos_for_validation() {
    assert_eq!(
        breeze_metal::Device::open().err(),
        Some(breeze_metal::MetalError::UnsupportedPlatform)
    );
}
