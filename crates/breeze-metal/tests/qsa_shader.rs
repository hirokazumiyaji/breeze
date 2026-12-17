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

    fn storage_buffer(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> wgpu::Buffer {
        let size = (bytes.len().max(4) + 3) as u64 & !3;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("qsa-test"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytes);
        buffer
    }

    fn uniform_buffer(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> wgpu::Buffer {
        let size = (bytes.len().max(4) + 3) as u64 & !3;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("qsa-params"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytes);
        buffer
    }

    fn read_bytes(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u8> {
        let size = buffer.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("qsa-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("qsa-readback"),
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

    fn pack_bf16(values: &[f32]) -> Vec<u8> {
        let mut words = Vec::with_capacity(values.len().div_ceil(2));
        let mut index = 0;
        while index < values.len() {
            let low = u32::from(breeze_core::quant::f32_to_bf16(values[index]));
            let high = if index + 1 < values.len() {
                u32::from(breeze_core::quant::f32_to_bf16(values[index + 1]))
            } else {
                0
            };
            words.push(low | (high << 16));
            index += 2;
        }
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn dispatch(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &wgpu::ComputePipeline,
        bindings: &[&wgpu::Buffer],
        workgroups: u32,
    ) {
        let entries: Vec<wgpu::BindGroupEntry<'_>> = bindings
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("qsa-test"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("qsa-test"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("qsa-test"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::Wait).expect("poll");
    }

    #[test]
    fn qsa_attention_shader_matches_reference_and_skips_invalid_positions() {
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
            label: Some("qsa-shader-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("device");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-qsa-test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/qsa_attention.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-qsa-test"),
            layout: None,
            module: &shader,
            entry_point: Some("qsa_attention"),
            compilation_options: Default::default(),
            cache: None,
        });
        let num_heads = 4_u32;
        let num_kv_heads = 2_u32;
        let head_dim = 128_u32;
        let num_tokens = 5_u32;
        let query_scale = (1.0_f64 / (head_dim as f64).sqrt()) as f32;
        let queries: Vec<f32> = (0..num_heads * head_dim)
            .map(|index| round_bf16((index as f32 - 7.0) * 0.125))
            .collect();
        let keys: Vec<f32> = (0..num_tokens * num_kv_heads * head_dim)
            .map(|index| round_bf16((index as f32 * 0.0625).sin() * 0.5))
            .collect();
        let values: Vec<f32> = (0..num_tokens * num_kv_heads * head_dim)
            .map(|index| round_bf16((index as f32 * 0.09375).cos() * 0.75))
            .collect();
        let selected = [4_u32, 0, 1, 9, 2];
        let mut positions_bytes = Vec::new();
        for position in selected {
            positions_bytes.extend_from_slice(&position.to_le_bytes());
        }
        let mut params_bytes = Vec::new();
        for value in [
            num_heads,
            num_kv_heads,
            head_dim,
            selected.len() as u32,
            num_tokens,
        ] {
            params_bytes.extend_from_slice(&value.to_le_bytes());
        }
        params_bytes.extend_from_slice(&query_scale.to_le_bytes());
        params_bytes.extend_from_slice(&[0_u8; 8]);
        let query_buffer = storage_buffer(&device, &queue, &f32_bytes(&queries));
        let key_buffer = storage_buffer(&device, &queue, &pack_bf16(&keys));
        let value_buffer = storage_buffer(&device, &queue, &pack_bf16(&values));
        let positions_buffer = storage_buffer(&device, &queue, &positions_bytes);
        let zero_output = vec![0.0_f32; (num_heads * head_dim) as usize];
        let output_buffer = storage_buffer(&device, &queue, &f32_bytes(&zero_output));
        let params_buffer = uniform_buffer(&device, &queue, &params_bytes);
        dispatch(
            &device,
            &queue,
            &pipeline,
            &[
                &query_buffer,
                &key_buffer,
                &value_buffer,
                &positions_buffer,
                &output_buffer,
                &params_buffer,
            ],
            num_heads,
        );
        let output_bytes = read_bytes(&device, &queue, &output_buffer);
        let mut actual = Vec::new();
        for chunk in output_bytes.chunks_exact(4) {
            actual.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let valid: Vec<u32> = selected
            .iter()
            .copied()
            .filter(|position| *position < num_tokens)
            .collect();
        let mut expected = vec![0.0_f32; (num_heads * head_dim) as usize];
        for head in 0..num_heads {
            let kv_head = head / (num_heads / num_kv_heads);
            let mut logits = Vec::new();
            for position in &valid {
                let mut sum = 0.0_f32;
                for dimension in 0..head_dim {
                    let query = queries[(head * head_dim + dimension) as usize];
                    let key =
                        keys[((position * num_kv_heads + kv_head) * head_dim + dimension) as usize];
                    sum += query * key;
                }
                logits.push(round_bf16(round_bf16(sum) * query_scale));
            }
            let mut maximum = f32::NEG_INFINITY;
            for logit in &logits {
                if *logit > maximum {
                    maximum = *logit;
                }
            }
            let mut total = 0.0_f32;
            let mut probabilities = Vec::new();
            for logit in &logits {
                let exponential = ((*logit - maximum) as f64).exp() as f32;
                probabilities.push(exponential);
                total += exponential;
            }
            for dimension in 0..head_dim {
                let mut output = 0.0_f32;
                for (index, position) in valid.iter().enumerate() {
                    let probability = round_bf16(probabilities[index] / total);
                    let value = values
                        [((position * num_kv_heads + kv_head) * head_dim + dimension) as usize];
                    output += probability * value;
                }
                expected[(head * head_dim + dimension) as usize] = round_bf16(output);
            }
        }
        for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(*actual, *expected, "output {index}");
        }

        let mut invalid_positions_bytes = Vec::new();
        for position in [9_u32, 10] {
            invalid_positions_bytes.extend_from_slice(&position.to_le_bytes());
        }
        let invalid_positions_buffer = storage_buffer(&device, &queue, &invalid_positions_bytes);
        let mut all_invalid_params = Vec::new();
        for value in [num_heads, num_kv_heads, head_dim, 2_u32, num_tokens] {
            all_invalid_params.extend_from_slice(&value.to_le_bytes());
        }
        all_invalid_params.extend_from_slice(&query_scale.to_le_bytes());
        all_invalid_params.extend_from_slice(&[0_u8; 8]);
        let all_invalid_params_buffer = uniform_buffer(&device, &queue, &all_invalid_params);
        let nonzero_output = vec![7.0_f32; (num_heads * head_dim) as usize];
        let nonzero_buffer = storage_buffer(&device, &queue, &f32_bytes(&nonzero_output));
        dispatch(
            &device,
            &queue,
            &pipeline,
            &[
                &query_buffer,
                &key_buffer,
                &value_buffer,
                &invalid_positions_buffer,
                &nonzero_buffer,
                &all_invalid_params_buffer,
            ],
            num_heads,
        );
        for value in read_bytes(&device, &queue, &nonzero_buffer)
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        {
            assert_eq!(value, 0.0);
        }
        let mut invalid_params = Vec::new();
        for value in [
            0_u32,
            num_kv_heads,
            head_dim,
            selected.len() as u32,
            num_tokens,
        ] {
            invalid_params.extend_from_slice(&value.to_le_bytes());
        }
        invalid_params.extend_from_slice(&query_scale.to_le_bytes());
        invalid_params.extend_from_slice(&[0_u8; 8]);
        let invalid_params_buffer = uniform_buffer(&device, &queue, &invalid_params);
        let invalid_values = vec![7.0_f32; (num_heads * head_dim) as usize];
        let invalid_output = storage_buffer(&device, &queue, &f32_bytes(&invalid_values));
        dispatch(
            &device,
            &queue,
            &pipeline,
            &[
                &query_buffer,
                &key_buffer,
                &value_buffer,
                &positions_buffer,
                &invalid_output,
                &invalid_params_buffer,
            ],
            1,
        );
        let invalid_bytes = read_bytes(&device, &queue, &invalid_output);
        for chunk in invalid_bytes.chunks_exact(4) {
            let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            assert_eq!(value, 0.0);
        }
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn qsa_shader_requires_macos_for_validation() {
    assert_eq!(
        breeze_metal::Device::open().err(),
        Some(breeze_metal::MetalError::UnsupportedPlatform)
    );
}
