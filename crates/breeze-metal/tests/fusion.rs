use breeze_metal::pipeline::{
    DeviceCaps, PipelineError, PipelineId, Policy, Shape, select_pipeline,
};

fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 {
        if (bits & 0x007f_ffff) != 0 {
            return f32::from_bits((bits & 0x8000_0000) | 0x7fc0_0000);
        }
        return value;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    f32::from_bits(rounded & 0xffff_0000)
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let z = value.exp();
        z / (1.0 + z)
    }
}

fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        (1.0 + value.exp()).ln()
    }
}

fn data(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((state >> 40) as f32) / ((1_u64 << 24) as f32);
        values.push(round_bf16((unit * 2.0 - 1.0) * scale));
    }
    values
}

struct GreedyRun {
    greedy_ids: Vec<u32>,
    outputs: Vec<f32>,
}

fn greedy_ids(values: &[f32], rows: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    for token in 0..(values.len() / rows) {
        let mut best = 0_u32;
        let mut best_value = f32::NEG_INFINITY;
        for row in 0..rows {
            let value = values[token * rows + row];
            if value > best_value {
                best_value = value;
                best = row as u32;
            }
        }
        ids.push(best);
    }
    ids
}

fn normalize_unfused(input: &[f32], weight: &[f32], epsilon: f32) -> Vec<f32> {
    let columns = input.len();
    let variance = input.iter().map(|value| value * value).sum::<f32>() / columns as f32;
    let inverse = 1.0 / (variance + epsilon).sqrt();
    input
        .iter()
        .zip(weight)
        .map(|(value, offset)| round_bf16((value * inverse) * (1.0 + offset)))
        .collect()
}

fn projection_unfused(
    input: &[f32],
    weight: &[f32],
    norm: &[f32],
    rows: usize,
    columns: usize,
    epsilon: f32,
) -> Vec<f32> {
    let normalized = normalize_unfused(input, norm, epsilon);
    let mut outputs = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut sum = 0.0_f32;
        for column in 0..columns {
            let weight = round_bf16(weight[row * columns + column]);
            sum += weight * normalized[column];
        }
        outputs.push(sum);
    }
    outputs
}

fn projection_fused(
    input: &[f32],
    weight: &[f32],
    norm: &[f32],
    rows: usize,
    columns: usize,
    epsilon: f32,
) -> Vec<f32> {
    let mut variance = 0.0_f32;
    for value in input {
        variance += value * value;
    }
    let inverse = 1.0 / (variance / columns as f32 + epsilon).sqrt();
    let mut outputs = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut sum = 0.0_f32;
        for column in 0..columns {
            let normalized = round_bf16((input[column] * inverse) * (1.0 + norm[column]));
            let weight = round_bf16(weight[row * columns + column]);
            sum += weight * normalized;
        }
        outputs.push(sum);
    }
    outputs
}

fn injections_unfused(
    streams: &[f32],
    norm: &[f32],
    inject: &[f32],
    tokens: usize,
    stream_count: usize,
    hidden: usize,
    epsilon: f32,
) -> Vec<f32> {
    let inv_rms: Vec<f32> = (0..stream_count)
        .map(|stream| {
            let start = stream * hidden;
            let variance = streams[start..start + hidden]
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                / hidden as f32;
            1.0 / (variance + epsilon).sqrt()
        })
        .collect();
    let normalized: Vec<Vec<f32>> = (0..stream_count)
        .map(|stream| {
            let start = stream * hidden;
            streams[start..start + hidden]
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    round_bf16((value * inv_rms[stream]) * (1.0 + norm[start + index]))
                })
                .collect()
        })
        .collect();
    let mut output = Vec::with_capacity(tokens * stream_count);
    for _token in 0..tokens {
        for stream in 0..stream_count {
            let mut raw = 0.0_f32;
            for input_stream in 0..stream_count {
                for index in 0..hidden {
                    raw += inject[(stream * stream_count + input_stream) * hidden + index]
                        * normalized[input_stream][index];
                }
            }
            let raw = round_bf16(raw);
            let scaled = round_bf16(raw / stream_count as f32);
            let gated = round_bf16(sigmoid(scaled));
            output.push(round_bf16(2.0 * gated));
        }
    }
    output
}

fn injections_fused(
    streams: &[f32],
    norm: &[f32],
    inject: &[f32],
    tokens: usize,
    stream_count: usize,
    hidden: usize,
    epsilon: f32,
) -> Vec<f32> {
    let mut inverse = [0.0_f32; 8];
    for (stream, slot) in inverse.iter_mut().enumerate().take(stream_count) {
        let start = stream * hidden;
        let mut variance = 0.0_f32;
        for value in &streams[start..start + hidden] {
            variance += value * value;
        }
        *slot = 1.0 / (variance / hidden as f32 + epsilon).sqrt();
    }
    let mut output = Vec::with_capacity(tokens * stream_count);
    for _token in 0..tokens {
        for stream in 0..stream_count {
            let mut raw_sum = 0.0_f32;
            for input_stream in 0..stream_count {
                for index in 0..hidden {
                    let position = input_stream * hidden + index;
                    let normalized = round_bf16(
                        (streams[position] * inverse[input_stream]) * (1.0 + norm[position]),
                    );
                    raw_sum += inject[(stream * stream_count + input_stream) * hidden + index]
                        * normalized;
                }
            }
            let raw = round_bf16(raw_sum);
            let scaled = round_bf16(raw / stream_count as f32);
            let gated = round_bf16(sigmoid(scaled));
            output.push(round_bf16(2.0 * gated));
        }
    }
    output
}

#[allow(clippy::too_many_arguments)]
fn gdn_unfused(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    state: &mut [f32],
    outputs: &mut [f32],
    heads: usize,
    key_heads: usize,
    key_dim: usize,
    value_dim: usize,
) {
    let ratio = heads / key_heads;
    for head in 0..heads {
        let group = head / ratio;
        let key_base = group * key_dim;
        let value_base = head * value_dim;
        for column in 0..value_dim {
            let a = gates[head] + gates[head + heads * 2];
            let b = gates[head + heads];
            let decay = (-(gates[head + heads * 3]).exp() * softplus(a)).exp();
            let beta = round_bf16(sigmoid(b));
            let state_base = head * key_dim * value_dim;
            let mut memory = 0.0_f32;
            for row in 0..key_dim {
                memory +=
                    keys[key_base + row] * (state[state_base + row * value_dim + column] * decay);
            }
            let delta = (values[value_base + column] - memory) * beta;
            let mut head_output = 0.0_f32;
            for row in 0..key_dim {
                let index = state_base + row * value_dim + column;
                let new_state = state[index] * decay + keys[key_base + row] * delta;
                state[index] = new_state;
                head_output += queries[key_base + row] * new_state;
            }
            outputs[value_base + column] = round_bf16(head_output);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gdn_fused(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    state: &mut [f32],
    outputs: &mut [f32],
    heads: usize,
    key_heads: usize,
    key_dim: usize,
    value_dim: usize,
) {
    let ratio = heads / key_heads;
    for head in 0..heads {
        let a = gates[head] + gates[head + heads * 2];
        let b = gates[head + heads];
        let decay = (-(gates[head + heads * 3]).exp() * softplus(a)).exp();
        let beta = round_bf16(sigmoid(b));
        let group = head / ratio;
        let key_base = group * key_dim;
        let value_base = head * value_dim;
        let state_base = head * key_dim * value_dim;
        for column in 0..value_dim {
            let mut memory = 0.0_f32;
            for row in 0..key_dim {
                memory +=
                    keys[key_base + row] * (state[state_base + row * value_dim + column] * decay);
            }
            let delta = (values[value_base + column] - memory) * beta;
            let mut head_output = 0.0_f32;
            for row in 0..key_dim {
                let index = state_base + row * value_dim + column;
                let new_state = state[index] * decay + keys[key_base + row] * delta;
                state[index] = new_state;
                head_output += queries[key_base + row] * new_state;
            }
            outputs[value_base + column] = round_bf16(head_output);
        }
    }
}

#[test]
fn reference_policy_retains_reference_pipeline() {
    assert_eq!(
        select_pipeline(
            &DeviceCaps::reference(),
            &Shape::small(),
            &Policy::reference()
        )
        .expect("selection"),
        PipelineId::Reference
    );
}

#[test]
fn selection_respects_caps_policy_tails_batches_and_combined_fallback() {
    let caps = DeviceCaps::reference();
    let small = Shape::small();
    let large = Shape::large();
    assert_eq!(
        select_pipeline(&caps, &small, &Policy::trial_norm_projection()).expect("norm"),
        PipelineId::NormProjection
    );
    assert_eq!(
        select_pipeline(&caps, &small, &Policy::trial_gated_injection()).expect("inject"),
        PipelineId::GatedInjection
    );
    assert_eq!(
        select_pipeline(&caps, &small, &Policy::trial_gdn_update()).expect("gdn"),
        PipelineId::GdnUpdate
    );
    assert_eq!(
        select_pipeline(&caps, &large, &Policy::trial_combined()).expect("combined"),
        PipelineId::Combined
    );
    let tiny_threadgroup = DeviceCaps {
        max_workgroup_size: caps.max_workgroup_size,
        max_threadgroup_bytes: 128,
        max_storage_binding_bytes: caps.max_storage_binding_bytes,
        supports_subgroups: caps.supports_subgroups,
        supports_f16: caps.supports_f16,
    };
    assert_eq!(
        select_pipeline(&tiny_threadgroup, &small, &Policy::trial_norm_projection())
            .expect("fallback"),
        PipelineId::Reference
    );
    let tiny_gdn_threadgroup = DeviceCaps {
        max_workgroup_size: caps.max_workgroup_size,
        max_threadgroup_bytes: 7,
        max_storage_binding_bytes: caps.max_storage_binding_bytes,
        supports_subgroups: caps.supports_subgroups,
        supports_f16: caps.supports_f16,
    };
    assert_eq!(
        select_pipeline(&tiny_gdn_threadgroup, &small, &Policy::trial_gdn_update())
            .expect("gdn threadgroup fallback"),
        PipelineId::Reference
    );
    let tiny_storage = DeviceCaps {
        max_workgroup_size: caps.max_workgroup_size,
        max_threadgroup_bytes: caps.max_threadgroup_bytes,
        max_storage_binding_bytes: 1024 * 1024,
        supports_subgroups: caps.supports_subgroups,
        supports_f16: caps.supports_f16,
    };
    let mut large_streams = Shape::small();
    large_streams.streams = 8;
    large_streams.hidden = 16_384;
    assert_eq!(
        select_pipeline(
            &tiny_storage,
            &large_streams,
            &Policy::trial_gated_injection()
        )
        .expect("oversized injection fallback"),
        PipelineId::Reference
    );
    let mut bad_shape = Shape::small();
    bad_shape.value_heads = 3;
    assert_eq!(
        select_pipeline(&caps, &bad_shape, &Policy::trial_gdn_update()).expect("gdn fallback"),
        PipelineId::Reference
    );
    assert_eq!(
        select_pipeline(
            &DeviceCaps {
                max_workgroup_size: 32,
                max_threadgroup_bytes: caps.max_threadgroup_bytes,
                max_storage_binding_bytes: caps.max_storage_binding_bytes,
                supports_subgroups: caps.supports_subgroups,
                supports_f16: caps.supports_f16,
            },
            &small,
            &Policy::reference()
        ),
        Err(PipelineError::InvalidDeviceCaps)
    );
    let mut zero_rows = Shape::small();
    zero_rows.rows = 0;
    assert_eq!(
        select_pipeline(&caps, &zero_rows, &Policy::reference()),
        Err(PipelineError::InvalidShape)
    );
    let mut multiple = Policy::trial_norm_projection();
    multiple.gated_injection = true;
    assert_eq!(
        select_pipeline(&caps, &small, &multiple),
        Err(PipelineError::MultipleTrials)
    );
}

#[test]
fn fused_norm_projection_matches_unfused_for_tails_and_batches() {
    for (rows, columns, batch) in [(4_usize, 63_usize, 1_usize), (7, 64, 5), (16, 65, 33)] {
        let weight = data(rows as u64 * 17 + columns as u64, rows * columns, 0.4);
        let norm = data(rows as u64 + 3, columns, 0.2);
        let mut unfused = Vec::new();
        let mut fused = Vec::new();
        for token in 0..batch {
            let input = data(1000 + token as u64, columns, 0.8);
            unfused.extend(projection_unfused(
                &input, &weight, &norm, rows, columns, 1e-6,
            ));
            fused.extend(projection_fused(
                &input, &weight, &norm, rows, columns, 1e-6,
            ));
        }
        assert_eq!(unfused, fused);
        let unfused_run = GreedyRun {
            greedy_ids: greedy_ids(&unfused, rows),
            outputs: unfused,
        };
        let fused_run = GreedyRun {
            greedy_ids: greedy_ids(&fused, rows),
            outputs: fused,
        };
        assert_eq!(fused_run.greedy_ids, unfused_run.greedy_ids);
        assert_eq!(fused_run.outputs, unfused_run.outputs);
    }
}

#[test]
fn fused_gated_injection_matches_unfused_four_stream_tails() {
    for (streams, hidden, batch) in [(4_usize, 7_usize, 1_usize), (4, 16, 5), (2, 33, 11)] {
        let norm = data(streams as u64 + 31, streams * hidden, 0.2);
        let inject = data(71, streams * streams * hidden, 0.25);
        let input = data(501, streams * hidden, 0.8);
        let unfused = injections_unfused(&input, &norm, &inject, batch, streams, hidden, 1e-6);
        let fused = injections_fused(&input, &norm, &inject, batch, streams, hidden, 1e-6);
        assert_eq!(unfused, fused);
        assert_eq!(unfused.len(), batch * streams);
        let unfused_run = GreedyRun {
            greedy_ids: greedy_ids(&unfused, streams),
            outputs: unfused,
        };
        let fused_run = GreedyRun {
            greedy_ids: greedy_ids(&fused, streams),
            outputs: fused,
        };
        assert_eq!(fused_run.greedy_ids, unfused_run.greedy_ids);
        assert_eq!(fused_run.outputs, unfused_run.outputs);
    }
}

#[test]
fn fused_gdn_recurrence_matches_unfused_for_tails_and_multi_token_updates() {
    for (key_heads, value_heads, key_dim, value_dim, steps) in [
        (1_usize, 2_usize, 3_usize, 5_usize, 4_usize),
        (2, 4, 7, 8, 6),
        (1, 3, 16, 17, 5),
    ] {
        let mut state_unfused = data(91, value_heads * key_dim * value_dim, 0.3);
        let mut state_fused = data(91, value_heads * key_dim * value_dim, 0.3);
        for step in 0..steps {
            let queries = data(200 + step as u64, key_heads * key_dim, 0.5);
            let keys = data(300 + step as u64, key_heads * key_dim, 0.5);
            let values = data(400 + step as u64, value_heads * value_dim, 0.5);
            let gates = data(500 + step as u64, value_heads * 4, 0.4);
            let mut out_unfused = vec![0.0_f32; value_heads * value_dim];
            let mut out_fused = vec![0.0_f32; value_heads * value_dim];
            gdn_unfused(
                &queries,
                &keys,
                &values,
                &gates,
                &mut state_unfused,
                &mut out_unfused,
                value_heads,
                key_heads,
                key_dim,
                value_dim,
            );
            gdn_fused(
                &queries,
                &keys,
                &values,
                &gates,
                &mut state_fused,
                &mut out_fused,
                value_heads,
                key_heads,
                key_dim,
                value_dim,
            );
            assert_eq!(out_fused, out_unfused);
            let unfused_run = GreedyRun {
                greedy_ids: greedy_ids(&out_unfused, value_heads),
                outputs: out_unfused,
            };
            let fused_run = GreedyRun {
                greedy_ids: greedy_ids(&out_fused, value_heads),
                outputs: out_fused,
            };
            assert_eq!(fused_run.greedy_ids, unfused_run.greedy_ids);
        }
        assert_eq!(state_fused, state_unfused);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn fused_shader_pipelines_validate_on_metal_device() {
    breeze_metal::Device::open().expect("Metal device validates fused shader entry points");
}
