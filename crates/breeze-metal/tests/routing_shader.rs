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

    fn sigmoid(value: f32) -> f32 {
        if value >= 0.0 {
            let z = ((-value) as f64).exp() as f32;
            1.0 / (1.0 + z)
        } else {
            let z = (value as f64).exp() as f32;
            z / (1.0 + z)
        }
    }

    fn silu(value: f32) -> f32 {
        value * sigmoid(value)
    }

    fn linear(weight: &[f32], out_features: usize, in_features: usize, input: &[f32]) -> Vec<f32> {
        let mut output = Vec::with_capacity(out_features);
        for row in 0..out_features {
            let mut total = 0.0_f32;
            let base = row * in_features;
            for index in 0..in_features {
                total += weight[base + index] * input[index];
            }
            output.push(round_bf16(total));
        }
        output
    }

    fn rms(input: &[f32], weight: &[f32], epsilon: f32, groups: usize) -> Vec<f32> {
        let group_size = input.len() / groups;
        let mut output = vec![0.0_f32; input.len()];
        for group in 0..groups {
            let start = group * group_size;
            let mut variance = 0.0_f32;
            for index in 0..group_size {
                let value = input[start + index];
                variance += value * value;
            }
            variance /= group_size as f32;
            let inverse = (1.0_f64 / ((variance + epsilon) as f64).sqrt()) as f32;
            for index in 0..group_size {
                let position = start + index;
                output[position] =
                    round_bf16((input[position] * inverse) * (1.0 + weight[position]));
            }
        }
        output
    }

    fn storage_buffer(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> wgpu::Buffer {
        let size = (bytes.len().max(4) + 3) as u64 & !3;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("routing-test"),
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
            label: Some("routing-params"),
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
            label: Some("routing-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("routing-readback"),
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

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn f32_output(bytes: &[u8]) -> Vec<f32> {
        let mut values = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        values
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
            label: Some("routing-test"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("routing-test"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("routing-test"),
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
    fn streams_and_moe_shaders_match_reference() {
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
            label: Some("routing-shader-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("device");
        let streams_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-streams-test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/streams.wgsl").into()),
        });
        let streams_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-streams-test"),
            layout: None,
            module: &streams_shader,
            entry_point: Some("streams_mix"),
            compilation_options: Default::default(),
            cache: None,
        });
        let moe_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-moe-test"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/moe_routing.wgsl").into()),
        });
        let moe_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-moe-test"),
            layout: None,
            module: &moe_shader,
            entry_point: Some("moe_topk"),
            compilation_options: Default::default(),
            cache: None,
        });

        let tokens = 2_u32;
        let streams = 4_u32;
        let hidden = 4_u32;
        let lowrank = 2_u32;
        let hc_hidden = (streams * hidden) as usize;
        let input_values: Vec<f32> = (0..(tokens as usize * hc_hidden))
            .map(|index| round_bf16((index as f32 * 0.125) - 0.5))
            .collect();
        let norm_weight: Vec<f32> = (0..hc_hidden)
            .map(|index| round_bf16((index as f32 * 0.0625) - 0.25))
            .collect();
        let down_weight: Vec<f32> = (0..(lowrank as usize * hc_hidden))
            .map(|index| round_bf16((index as f32 * 0.09375) - 0.375))
            .collect();
        let up_weight: Vec<f32> = (0..(hc_hidden * lowrank as usize))
            .map(|index| round_bf16((index as f32 * 0.078125) - 0.3125))
            .collect();
        let inject_weight: Vec<f32> = (0..(streams as usize * hc_hidden))
            .map(|index| round_bf16((index as f32 * 0.109375) - 0.4375))
            .collect();
        let input_buffer = storage_buffer(&device, &queue, &f32_bytes(&input_values));
        let norm_buffer = storage_buffer(&device, &queue, &f32_bytes(&norm_weight));
        let down_buffer = storage_buffer(&device, &queue, &f32_bytes(&down_weight));
        let up_buffer = storage_buffer(&device, &queue, &f32_bytes(&up_weight));
        let inject_buffer = storage_buffer(&device, &queue, &f32_bytes(&inject_weight));
        let mixed_buffer = storage_buffer(
            &device,
            &queue,
            &f32_bytes(&vec![0.0_f32; (tokens * hidden) as usize]),
        );
        let injections_buffer = storage_buffer(
            &device,
            &queue,
            &f32_bytes(&vec![0.0_f32; (tokens * streams) as usize]),
        );
        let mut params = Vec::new();
        for value in [tokens, streams, hidden, lowrank, 1_u32] {
            params.extend_from_slice(&value.to_le_bytes());
        }
        params.extend_from_slice(&1e-6_f32.to_le_bytes());
        let params_buffer = uniform_buffer(&device, &queue, &params);
        dispatch(
            &device,
            &queue,
            &streams_pipeline,
            &[
                &input_buffer,
                &norm_buffer,
                &down_buffer,
                &up_buffer,
                &inject_buffer,
                &mixed_buffer,
                &injections_buffer,
                &params_buffer,
            ],
            tokens,
        );
        let mixed = f32_output(&read_bytes(&device, &queue, &mixed_buffer));
        let injections = f32_output(&read_bytes(&device, &queue, &injections_buffer));
        for token in 0..tokens as usize {
            let row = &input_values[token * hc_hidden..(token + 1) * hc_hidden];
            let normed = rms(row, &norm_weight, 1e-6, streams as usize);
            let down = linear(&down_weight, lowrank as usize, hc_hidden, &normed);
            let mut activated = Vec::with_capacity(lowrank as usize);
            for value in down {
                activated.push(round_bf16(silu(round_bf16(value / streams as f32))));
            }
            let up = linear(&up_weight, hc_hidden, lowrank as usize, &activated);
            let mut mean = [0.0_f32; 4];
            for stream in 0..streams as usize {
                for (index, mean_value) in mean.iter_mut().enumerate() {
                    let position = stream * hidden as usize + index;
                    let weight = round_bf16(sigmoid(up[position]));
                    *mean_value += round_bf16(weight * normed[position]);
                }
            }
            for index in 0..hidden as usize {
                assert_eq!(
                    mixed[token * hidden as usize + index],
                    round_bf16(mean[index] / streams as f32)
                );
            }
            let raw = linear(&inject_weight, streams as usize, hc_hidden, &normed);
            for stream in 0..streams as usize {
                let scaled = round_bf16(raw[stream] / streams as f32);
                let gated = round_bf16(sigmoid(scaled));
                assert_eq!(
                    injections[token * streams as usize + stream],
                    round_bf16(2.0 * gated)
                );
            }
        }

        let mut invalid_params = Vec::new();
        for value in [0_u32, streams, hidden, lowrank, 0_u32] {
            invalid_params.extend_from_slice(&value.to_le_bytes());
        }
        invalid_params.extend_from_slice(&1e-6_f32.to_le_bytes());
        let invalid_params_buffer = uniform_buffer(&device, &queue, &invalid_params);
        let invalid_mixed = storage_buffer(
            &device,
            &queue,
            &f32_bytes(&vec![4.0_f32; (tokens * hidden) as usize]),
        );
        let invalid_injections = storage_buffer(
            &device,
            &queue,
            &f32_bytes(&vec![4.0_f32; (tokens * streams) as usize]),
        );
        dispatch(
            &device,
            &queue,
            &streams_pipeline,
            &[
                &input_buffer,
                &norm_buffer,
                &down_buffer,
                &up_buffer,
                &inject_buffer,
                &invalid_mixed,
                &invalid_injections,
                &invalid_params_buffer,
            ],
            1,
        );
        for value in f32_output(&read_bytes(&device, &queue, &invalid_mixed)) {
            assert_eq!(value, 0.0);
        }
        for value in f32_output(&read_bytes(&device, &queue, &invalid_injections)) {
            assert_eq!(value, 0.0);
        }

        let experts = 5_u32;
        let top_k = 2_u32;
        let logits: Vec<f32> = (0..(tokens * experts) as usize)
            .map(|index| round_bf16((index as f32 * 0.375).sin() * 2.0))
            .collect();
        let logits_buffer = storage_buffer(&device, &queue, &f32_bytes(&logits));
        let mut index_bytes = Vec::new();
        for _ in 0..(tokens * top_k) {
            index_bytes.extend_from_slice(&0_u32.to_le_bytes());
        }
        let indices_buffer = storage_buffer(&device, &queue, &index_bytes);
        let weight_buffer = storage_buffer(
            &device,
            &queue,
            &f32_bytes(&vec![0.0_f32; (tokens * top_k) as usize]),
        );
        let mut moe_params = Vec::new();
        for value in [tokens, experts, top_k, 1_u32] {
            moe_params.extend_from_slice(&value.to_le_bytes());
        }
        let moe_params_buffer = uniform_buffer(&device, &queue, &moe_params);
        dispatch(
            &device,
            &queue,
            &moe_pipeline,
            &[
                &logits_buffer,
                &indices_buffer,
                &weight_buffer,
                &moe_params_buffer,
            ],
            tokens,
        );
        let index_bytes = read_bytes(&device, &queue, &indices_buffer);
        let mut selected_indices = Vec::new();
        for chunk in index_bytes.chunks_exact(4) {
            selected_indices.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let selected_weights = f32_output(&read_bytes(&device, &queue, &weight_buffer));
        for token in 0..tokens as usize {
            let row = &logits[token * experts as usize..(token + 1) * experts as usize];
            let mut maximum = f32::NEG_INFINITY;
            for value in row {
                if *value > maximum {
                    maximum = *value;
                }
            }
            let mut exponentials = Vec::new();
            let mut total = 0.0_f32;
            for value in row {
                let exponential = ((*value - maximum) as f64).exp() as f32;
                exponentials.push(exponential);
                total += exponential;
            }
            let mut probabilities = Vec::new();
            for exponential in &exponentials {
                probabilities.push(*exponential / total);
            }
            let mut order: Vec<usize> = (0..experts as usize).collect();
            order.sort_by(|left, right| {
                probabilities[*right]
                    .total_cmp(&probabilities[*left])
                    .then_with(|| left.cmp(right))
            });
            order.truncate(top_k as usize);
            let mut sum = 0.0_f64;
            for expert in &order {
                sum += probabilities[*expert] as f64;
            }
            for (rank, expert) in order.iter().enumerate() {
                assert_eq!(
                    selected_indices[token * top_k as usize + rank],
                    *expert as u32
                );
                let expected = round_bf16((probabilities[*expert] as f64 / sum) as f32);
                assert_eq!(selected_weights[token * top_k as usize + rank], expected);
            }
        }
        let mut invalid_moe_params = Vec::new();
        for value in [0_u32, 0_u32, 0_u32, 0_u32] {
            invalid_moe_params.extend_from_slice(&value.to_le_bytes());
        }
        let invalid_moe_params_buffer = uniform_buffer(&device, &queue, &invalid_moe_params);
        let mut invalid_index_bytes = Vec::new();
        for _ in 0..(tokens * top_k) {
            invalid_index_bytes.extend_from_slice(&9_u32.to_le_bytes());
        }
        let invalid_indices = storage_buffer(&device, &queue, &invalid_index_bytes);
        let invalid_weights = storage_buffer(
            &device,
            &queue,
            &f32_bytes(&vec![9.0_f32; (tokens * top_k) as usize]),
        );
        dispatch(
            &device,
            &queue,
            &moe_pipeline,
            &[
                &logits_buffer,
                &invalid_indices,
                &invalid_weights,
                &invalid_moe_params_buffer,
            ],
            1,
        );
        for value in f32_output(&read_bytes(&device, &queue, &invalid_weights)) {
            assert_eq!(value, 0.0);
        }
        let invalid_index_bytes = read_bytes(&device, &queue, &invalid_indices);
        for chunk in invalid_index_bytes.chunks_exact(4) {
            assert_eq!(
                u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                0
            );
        }
    }

    #[test]
    fn routing_shader_edge_cases_cover_wide_streams_and_moe_ties() {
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
            label: Some("routing-edge-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("device");
        let streams_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-streams-edge"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/streams.wgsl").into()),
        });
        let streams_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-streams-edge"),
            layout: None,
            module: &streams_shader,
            entry_point: Some("streams_mix"),
            compilation_options: Default::default(),
            cache: None,
        });
        let moe_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("breeze-moe-edge"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/moe_routing.wgsl").into()),
        });
        let moe_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("breeze-moe-edge"),
            layout: None,
            module: &moe_shader,
            entry_point: Some("moe_topk"),
            compilation_options: Default::default(),
            cache: None,
        });

        let tokens = 1_u32;
        let streams = 2_u32;
        let hidden = 70_u32;
        let lowrank = 3_u32;
        let hc_hidden = (streams * hidden) as usize;
        let input_values: Vec<f32> = (0..(tokens as usize * hc_hidden))
            .map(|index| round_bf16((index as f32 * 0.03125).sin() * 0.5))
            .collect();
        let norm_weight: Vec<f32> = (0..hc_hidden)
            .map(|index| round_bf16((index as f32 * 0.01).cos() * 0.2))
            .collect();
        let down_weight: Vec<f32> = (0..(lowrank as usize * hc_hidden))
            .map(|index| round_bf16((index as f32 * 0.0078125).sin() * 0.3))
            .collect();
        let up_weight: Vec<f32> = (0..(hc_hidden * lowrank as usize))
            .map(|index| round_bf16((index as f32 * 0.015625).cos() * 0.3))
            .collect();
        let inject_weight = vec![0.0_f32; streams as usize * hc_hidden];
        let input_buffer = storage_buffer(&device, &queue, &f32_bytes(&input_values));
        let norm_buffer = storage_buffer(&device, &queue, &f32_bytes(&norm_weight));
        let down_buffer = storage_buffer(&device, &queue, &f32_bytes(&down_weight));
        let up_buffer = storage_buffer(&device, &queue, &f32_bytes(&up_weight));
        let inject_buffer = storage_buffer(&device, &queue, &f32_bytes(&inject_weight));
        let mixed_buffer = storage_buffer(
            &device,
            &queue,
            &f32_bytes(&vec![0.0_f32; (tokens * hidden) as usize]),
        );
        let injections_buffer = storage_buffer(
            &device,
            &queue,
            &f32_bytes(&vec![0.0_f32; (tokens * streams) as usize]),
        );
        let mut params = Vec::new();
        for value in [tokens, streams, hidden, lowrank, 0_u32] {
            params.extend_from_slice(&value.to_le_bytes());
        }
        params.extend_from_slice(&1e-6_f32.to_le_bytes());
        let params_buffer = uniform_buffer(&device, &queue, &params);
        dispatch(
            &device,
            &queue,
            &streams_pipeline,
            &[
                &input_buffer,
                &norm_buffer,
                &down_buffer,
                &up_buffer,
                &inject_buffer,
                &mixed_buffer,
                &injections_buffer,
                &params_buffer,
            ],
            tokens,
        );
        let mixed = f32_output(&read_bytes(&device, &queue, &mixed_buffer));
        let injections = f32_output(&read_bytes(&device, &queue, &injections_buffer));
        assert!(injections.iter().all(|value| *value == 0.0));
        let row = &input_values[..hc_hidden];
        let normed = rms(row, &norm_weight, 1e-6, streams as usize);
        let down = linear(&down_weight, lowrank as usize, hc_hidden, &normed);
        let mut activated = Vec::with_capacity(lowrank as usize);
        for value in down {
            activated.push(round_bf16(silu(round_bf16(value / streams as f32))));
        }
        let up = linear(&up_weight, hc_hidden, lowrank as usize, &activated);
        for (hidden_index, actual) in mixed.iter().enumerate() {
            let mut mean = 0.0_f32;
            for stream in 0..streams as usize {
                let position = stream * hidden as usize + hidden_index;
                let weight = round_bf16(sigmoid(up[position]));
                mean += round_bf16(weight * normed[position]);
            }
            assert_eq!(*actual, round_bf16(mean / streams as f32));
        }

        let experts = 5_u32;
        let top_k = 2_u32;
        let logits = [1.0_f32, 1.0, 0.0, -f32::MAX, 1.0];
        let logits_buffer = storage_buffer(&device, &queue, &f32_bytes(&logits));
        let mut index_bytes = Vec::new();
        for _ in 0..top_k {
            index_bytes.extend_from_slice(&0_u32.to_le_bytes());
        }
        let indices_buffer = storage_buffer(&device, &queue, &index_bytes);
        let weight_buffer = storage_buffer(&device, &queue, &f32_bytes(&[0.0_f32; 2]));
        let mut moe_params = Vec::new();
        for value in [1_u32, experts, top_k, 0_u32] {
            moe_params.extend_from_slice(&value.to_le_bytes());
        }
        let moe_params_buffer = uniform_buffer(&device, &queue, &moe_params);
        dispatch(
            &device,
            &queue,
            &moe_pipeline,
            &[
                &logits_buffer,
                &indices_buffer,
                &weight_buffer,
                &moe_params_buffer,
            ],
            1,
        );
        let index_bytes = read_bytes(&device, &queue, &indices_buffer);
        let indices: Vec<u32> = index_bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        assert_eq!(indices, vec![0, 1]);
        let selected_weights = f32_output(&read_bytes(&device, &queue, &weight_buffer));
        let maximum = 1.0_f32;
        let mut exponentials = Vec::new();
        let mut total = 0.0_f32;
        for logit in &logits {
            let exponential = ((*logit - maximum) as f64).exp() as f32;
            exponentials.push(exponential);
            total += exponential;
        }
        assert_eq!(selected_weights[0], round_bf16(exponentials[0] / total));
        assert_eq!(selected_weights[1], round_bf16(exponentials[1] / total));
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn routing_shaders_require_macos_for_validation() {
    assert_eq!(
        breeze_metal::Device::open().err(),
        Some(breeze_metal::MetalError::UnsupportedPlatform)
    );
}
