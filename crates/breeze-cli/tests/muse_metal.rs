#![cfg(target_os = "macos")]

use breeze_cli::muse_metal::{AffineMatrix, AffineMuseWeights};
use breeze_core::linear::Activations;
use breeze_core::quant::{Encoding, unpack_row};
use breeze_metal::GemvExecutor;
use breeze_models::muse_glimmer::weights::MuseMatrix;

#[test]
fn affine4_conversion_runs_metal_gemv() {
    let rows = 64_usize;
    let columns = 256_usize;
    let mut values = Vec::with_capacity(rows * columns);
    for index in 0..rows * columns {
        values.push((((index * 37) % 101) as f32 - 50.0) / 100.0);
    }
    let source = MuseMatrix::dense(values);
    let affine = AffineMatrix::from_muse(&source, rows, columns).expect("affine conversion");
    assert_eq!(
        affine.byte_len(),
        rows * affine.matrix().expect("matrix").row_stride()
    );
    let mut input = vec![0.0_f32; columns];
    for (index, value) in input.iter_mut().enumerate() {
        *value = ((index % 17) as f32 - 8.0) / 16.0;
    }
    let mut expected = vec![0.0_f32; rows];
    let encoding = Encoding::affine4();
    let row_stride = encoding.row_bytes(columns).expect("row stride");
    let mut row_values = vec![0.0_f32; columns];
    for (row, target) in expected.iter_mut().enumerate() {
        let start = row * row_stride;
        unpack_row(
            &affine.bytes()[start..start + row_stride],
            columns,
            Encoding::affine4(),
            &mut row_values,
        )
        .expect("unpack affine row");
        *target = row_values
            .iter()
            .zip(input.iter())
            .map(|(w, x)| w * x)
            .sum();
    }
    let mut input_host = input;
    let mut output = vec![0.0_f32; rows];
    let mut executor = GemvExecutor::open(256 * 1024).expect("open Metal executor");
    let matrix = affine.matrix().expect("matrix");
    executor
        .linear(
            &matrix,
            &affine.source(),
            &Activations::new(&mut input_host),
            &mut Activations::new(&mut output),
        )
        .expect("metal linear");
    for (got, want) in output.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-3, "{got} vs {want}");
    }
    let mut resident = executor
        .load_resident(&matrix, &affine.source())
        .expect("resident upload");
    let mut resident_output = vec![0.0_f32; rows];
    executor
        .linear_resident(&mut resident, &input_host, &mut resident_output)
        .expect("resident metal linear");
    for (got, want) in resident_output.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-3, "{got} vs {want}");
    }
}

#[test]
fn affine4_cache_round_trips_tiny_muse_weights() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let parts = breeze_cli::muse_backend::load_muse_parts(&fixture).expect("load parts");
    let affine = AffineMuseWeights::from_muse(&parts.config, &parts.weights).expect("affine");
    let directory =
        std::env::temp_dir().join(format!("breeze-muse-cache-test-{}", std::process::id()));
    let path = directory.join("cache.bin");
    let key = 0x0123_4567_89ab_cdef;
    breeze_cli::muse_cache::save(&path, key, &parts.config, &affine).expect("save cache");
    let loaded = breeze_cli::muse_cache::load(&path, key, &parts.config).expect("load cache");
    assert_eq!(loaded.embed_tokens.bytes(), affine.embed_tokens.bytes());
    assert_eq!(loaded.lm_head.bytes(), affine.lm_head.bytes());
    assert_eq!(loaded.final_norm, affine.final_norm);
    assert_eq!(loaded.layers.len(), affine.layers.len());
    for (got, want) in loaded.layers.iter().zip(affine.layers.iter()) {
        assert_eq!(got.q_proj.bytes(), want.q_proj.bytes());
        assert_eq!(got.mlp_down.bytes(), want.mlp_down.bytes());
        assert_eq!(got.input_layernorm, want.input_layernorm);
    }
    let _ = std::fs::remove_dir_all(directory);
}

#[test]
fn batched_muse_preserves_causal_history_and_decode() {
    use breeze_cli::muse_gpu::load_muse_gpu;
    use breeze_models::{Model, ModelError};

    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let mut model = load_muse_gpu(&fixture, 137).unwrap().model;
    let prompt: Vec<_> = (0..136).map(|i| (i * 7 + i / 5) % 14).collect();
    let mut serial = model.start().unwrap();
    let mut expected = Vec::new();
    for &token in &prompt {
        expected.push(model.advance(&mut serial, &[token]).unwrap());
    }
    let mut batched = model.start().unwrap();
    for end in [3, 132, 135, 136] {
        let start = batched.position();
        let got = model.advance(&mut batched, &prompt[start..end]).unwrap();
        assert_eq!(batched.position(), end);
        for (a, b) in got.values().iter().zip(expected[end - 1].values()) {
            assert!((a - b).abs() < 1e-5, "position {end}: {a} vs {b}");
        }
    }
    assert!(matches!(
        model.advance(&mut batched, &[0, 1]),
        Err(ModelError::ContextOverflow)
    ));
    assert!(matches!(
        model.advance(&mut batched, &[14]),
        Err(ModelError::InvalidInput)
    ));
    assert_eq!(batched.position(), 136);
}

#[test]
fn decode_matches_prefill_at_context_limit() {
    use breeze_cli::muse_gpu::load_muse_gpu;
    use breeze_models::Model;

    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let mut model = load_muse_gpu(&fixture, 4096).unwrap().model;
    let ids: Vec<_> = (0..4096).map(|i| (i * 3 + i / 11) % 14).collect();
    let mut batched = model.start().unwrap();
    let expected = model.advance(&mut batched, &ids).unwrap();

    let mut decoded = model.start().unwrap();
    model.advance(&mut decoded, &ids[..4095]).unwrap();
    let actual = model.advance(&mut decoded, &ids[4095..]).unwrap();
    assert_eq!(decoded.position(), batched.position());
    for (a, b) in actual.values().iter().zip(expected.values()) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn native_q4k_matches_cpu_for_batched_prompt_and_decode() {
    use breeze_cli::muse_gpu::MuseGpuModel;
    use breeze_models::muse_glimmer::config::{MuseGlimmerConfig, RawMuseGlimmerConfig};
    use breeze_models::muse_glimmer::forward::MuseModel;
    use breeze_models::muse_glimmer::weights::{MuseGgufMatrix, MuseLayerWeights, MuseWeights};
    use breeze_models::{Candidate, Logits, Model};

    fn config() -> MuseGlimmerConfig {
        MuseGlimmerConfig::new(RawMuseGlimmerConfig {
            architectures: vec!["MuseGlimmerForCausalLM".into()],
            outer_model_type: "muse_glimmer".into(),
            text_model_type: "muse_glimmer_text".into(),
            dtype: "bfloat16".into(),
            tie_word_embeddings: false,
            vocab_size: 17,
            hidden_size: 256,
            // More column blocks than a small-batch workgroup has simdgroups.
            intermediate_size: 14 * 256,
            num_hidden_layers: 2,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            hidden_activation: "silu".into(),
            max_position_embeddings: 640,
            rms_norm_eps: 1e-5,
            post_norm_eps: 1e-8,
            sliding_window: 3,
            attention_bias: false,
            layer_types: vec!["sliding_attention".into(), "full_attention".into()],
            layer_rope_theta: vec![10000.0, 0.0],
            rope_theta: 10000.0,
            final_logit_softcapping: 20.0,
            qk_scale_factor: 3.87,
            output_multiplier: 0.19611613513818404,
        })
        .unwrap()
    }

    fn weights() -> MuseWeights {
        let mut seed = 17_u32;
        let mut matrix = |rows, columns| {
            let mut packed = vec![0; rows * columns / 256 * 144];
            for block in packed.as_chunks_mut::<144>().0 {
                // Powers of two can hide rounding in the prefill tiles.
                block[..4].copy_from_slice(&[157, 8, 11, 20]);
                for b in &mut block[4..] {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *b = (seed >> 24) as u8;
                }
            }
            MuseMatrix::Gguf(MuseGgufMatrix::from_q4k(rows, columns, packed).unwrap())
        };
        MuseWeights {
            embed_tokens: matrix(17, 256),
            lm_head: matrix(17, 256),
            final_norm: vec![1.0; 256],
            layers: (0..2)
                .map(|_| MuseLayerWeights {
                    input_layernorm: vec![0.1; 256],
                    post_attention_layernorm: vec![0.2; 256],
                    pre_feedforward_layernorm: vec![0.3; 256],
                    post_feedforward_layernorm: vec![0.4; 256],
                    q_proj: matrix(2048, 256),
                    k_proj: matrix(256, 256),
                    v_proj: matrix(256, 256),
                    attention_gate: matrix(2048, 256),
                    o_proj: matrix(256, 2048),
                    mlp_gate: matrix(14 * 256, 256),
                    mlp_up: matrix(14 * 256, 256),
                    mlp_down: matrix(256, 14 * 256),
                })
                .collect(),
        }
    }

    // The KV cache and large batches round to FP16 unless this is off.
    let f32_only = std::env::var("BREEZE_MUSE_F16_PREFILL").as_deref() == Ok("0");
    let tolerance = if f32_only { 1e-5 } else { 4e-4 };
    let assert_close = |a: &[f32], b: &[f32], label: &str| {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < tolerance, "{label}: {a} vs {b}");
        }
    };
    let mut gpu = MuseGpuModel::new(config(), weights(), 640).unwrap();
    let mut cpu = MuseModel::new(config(), weights()).unwrap();
    let mut device_state = gpu.start().unwrap();
    let mut reference = cpu.start().unwrap();
    let ids: Vec<_> = (0..251).map(|i| (i * 3 + i / 7) % 17).collect();
    for end in [4, 12, 21, 37, 54, 86, 119, 247, 250, 251] {
        let tokens = &ids[device_state.position()..end];
        let actual = gpu.advance(&mut device_state, tokens).unwrap();
        let expected = cpu.advance(&mut reference, tokens).unwrap();
        let label = format!("position {end}");
        assert_close(actual.values(), expected.values(), &label);
    }
    // The sliding layer keeps 520 positions, so this prompt wraps around its ring.
    let wrapped: Vec<_> = (0..600).map(|i| (i * 11 + i / 5) % 17).collect();
    let mut whole = gpu.start().unwrap();
    let expected = gpu.advance(&mut whole, &wrapped).unwrap();
    device_state = gpu.start().unwrap();
    let (others, last) = wrapped.split_last_chunk::<24>().unwrap();
    for tokens in others.chunks(32) {
        gpu.prefill(&mut device_state, tokens).unwrap();
    }
    let actual = gpu.advance(&mut device_state, last).unwrap();
    assert_close(actual.values(), expected.values(), "wrapped ring");
    let mut whole = gpu.start().unwrap();
    let full = gpu.advance(&mut whole, &ids[..128]).unwrap();
    for split in [33, 40, 41, 48, 49, 64, 65, 72, 73, 80, 81] {
        let mut state = gpu.start().unwrap();
        gpu.prefill(&mut state, &ids[..split]).unwrap();
        let tail = gpu.advance(&mut state, &ids[split..128]).unwrap();
        // Rounding depends on the position in a 64-token tile and on the batch size.
        let label = format!("split at {split}");
        assert_close(tail.values(), full.values(), &label);
    }
    let long: Vec<_> = (0..320).map(|i| (i * 5 + i / 11) % 17).collect();
    for length in [257, 300, 320] {
        let mut state = gpu.start().unwrap();
        let cold = gpu.advance(&mut state, &long[..length]).unwrap();
        for cached in [128, 256] {
            let mut state = gpu.start().unwrap();
            gpu.prefill(&mut state, &long[..cached]).unwrap();
            let warm = gpu.advance(&mut state, &long[cached..length]).unwrap();
            assert_eq!(cold.values(), warm.values(), "{length} after {cached}");
        }
    }
    let mut state = gpu.start().unwrap();
    let mut expected = vec![gpu.candidates(&mut state, &ids).unwrap()[0].1];
    for i in 0..9 {
        let next = gpu.candidates(&mut state, &expected[i..]).unwrap()[0].1;
        expected.push(next);
    }
    for (length, wrong) in [(2, 1), (2, 2), (8, 1), (8, 4), (8, 7), (8, 8)] {
        let mut state = gpu.start().unwrap();
        gpu.prefill(&mut state, &ids).unwrap();
        let mut draft = [0; 8];
        draft.copy_from_slice(&expected[..8]);
        if wrong < length {
            draft[wrong] = (draft[wrong] + 1) % 17;
        }
        let verified = gpu
            .verify(&mut state, &draft[..length], &mut |candidates| {
                candidates[0].1
            })
            .unwrap();
        assert_eq!(verified, expected[1..=wrong]);
        assert_eq!(state.position(), ids.len() + wrong);
        let next = gpu.candidates(&mut state, &expected[wrong..=wrong]);
        assert_eq!(next.unwrap()[0].1, expected[wrong + 1]);
    }
    let mut state = gpu.start().unwrap();
    let logits = gpu.advance(&mut state, &ids).unwrap();
    let mut state = gpu.start().unwrap();
    gpu.prefill(&mut state, &ids[..250]).unwrap();
    let mut offered = Vec::new();
    let draft = [&ids[250..], &expected[..4]].concat();
    let chosen = gpu
        .verify(&mut state, &draft, &mut |candidates| {
            offered.push(Vec::from(candidates));
            candidates[usize::from(offered.len() == 3)].1
        })
        .unwrap();
    assert_eq!(chosen[..2], expected[..2]);
    assert_eq!(chosen[2..], [offered[2][1].1]);
    assert_eq!(state.position(), ids.len() + 2);
    let scores = |candidates: &[Candidate]| Vec::from_iter(candidates.iter().map(|best| best.0));
    let best = Logits::top(logits.values(), 64).unwrap();
    assert_close(&scores(&offered[0]), &scores(&best), "verified");
}

fn fixture_worker(
    prefix_cache: bool,
) -> breeze_cli::generate::Worker<breeze_cli::muse_gpu::MuseGpuModel> {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let loaded =
        breeze_cli::muse_gpu::load_muse_gpu_with_cache(&fixture, 384, prefix_cache).unwrap();
    breeze_cli::generate::Worker::new(loaded.model)
}

#[test]
fn follow_ups_reuse_the_reply_that_they_repeat() {
    use std::sync::atomic::AtomicBool;

    let cached = fixture_worker(true);
    let cold = fixture_worker(false);
    let cancel = AtomicBool::new(false);
    let ids: Vec<_> = (0..128).map(|i| (i * 3 + i / 4) % 14).collect();
    // The model never reads the last token of a reply that reaches its limit.
    // The token 5 stops the last reply after five others.
    for (prompt, limit, stops, edit, hit) in [
        (&ids[..100], 92, &[][..], 192, 128),
        (&ids[..100], 93, &[], 193, 192),
        (&ids[..100], 93, &[], 191, 128),
        (&ids[..100], 93, &[], 127, 64),
        (&ids[..123], 14, &[5], 128, 128),
    ] {
        let reply = cached.run(prompt, limit, stops, &cancel).unwrap().tokens;
        let mut chat = [prompt, &reply, &[1, 2, 3]].concat();
        chat[edit] = (chat[edit] + 1) % 14;
        let (out, timing) = cached
            .run_stream(&chat, 5, &[], &cancel, &mut |_| true)
            .unwrap();
        assert_eq!(timing.cached_prompt_tokens, hit);
        assert_eq!(out.tokens, cold.run(&chat, 5, &[], &cancel).unwrap().tokens);
    }
}

#[test]
fn a_follow_up_to_a_cancelled_reply_matches_a_cold_run() {
    use breeze_cli::generate::GenerateError;
    use std::sync::atomic::AtomicBool;

    let cached = fixture_worker(true);
    let cold = fixture_worker(false);
    let cancel = AtomicBool::new(false);
    let ids: Vec<_> = (0..100).map(|i| (i * 3 + i / 4) % 14).collect();
    for (published, hit) in [(1, 64), (60, 128), (120, 192)] {
        let mut chat = [&ids[..]].concat();
        let result = cached.run_stream(&ids, 200, &[], &cancel, &mut |token| {
            chat.push(token);
            chat.len() < ids.len() + published
        });
        assert_eq!(result.err(), Some(GenerateError::Cancelled));
        chat.extend([1, 2, 3]);
        let (out, timing) = cached
            .run_stream(&chat, 5, &[], &cancel, &mut |_| true)
            .unwrap();
        assert_eq!(timing.cached_prompt_tokens, hit);
        assert_eq!(out.tokens, cold.run(&chat, 5, &[], &cancel).unwrap().tokens);
    }
}

#[test]
fn a_prompt_goes_on_after_the_tiles_that_were_read_ahead() {
    use std::sync::atomic::AtomicBool;

    let cancel = AtomicBool::new(false);
    let ids: Vec<_> = (0..256).map(|i| (i * 7 + i / 3) % 14).collect();
    let expected = fixture_worker(false).run(&ids, 5, &[], &cancel).unwrap();
    for (prefix_cache, hit) in [(false, 0), (true, 192)] {
        let worker = fixture_worker(prefix_cache);
        for end in [250, ids.len()] {
            worker.run(&ids[..100], 100, &[], &cancel).unwrap();
            worker.read_ahead(&ids[..end]).unwrap();
            let (out, timing) = worker
                .run_stream(&ids, 5, &[], &cancel, &mut |_| true)
                .unwrap();
            assert_eq!(timing.cached_prompt_tokens, hit);
            assert_eq!(out.tokens, expected.tokens);
        }
    }
}

#[test]
fn cached_prompts_match_cold_runs() {
    use breeze_cli::generate::GenerateError;
    use std::sync::atomic::AtomicBool;

    let cached = fixture_worker(true);
    let cold = fixture_worker(false);
    let cancel = AtomicBool::new(false);
    let mut ids: Vec<_> = (0..320).map(|i| (i * 7 + i / 3) % 14).collect();
    for (length, edit, hit) in [
        (256, 0, 0),
        (256, 256, 192),
        (288, 256, 256),
        (295, 145, 128),
        (257, 192, 192),
        (257, 64, 64),
        (257, 63, 0),
        (128, 128, 64),
        (191, 128, 128),
        (191, 191, 128),
    ] {
        ids[edit] = (ids[edit] + 1) % 14;
        let prompt = &ids[..length];
        let (out, timing) = cached
            .run_stream(prompt, 5, &[], &cancel, &mut |_| true)
            .unwrap();
        assert_eq!(timing.cached_prompt_tokens, hit);
        assert_eq!(
            out.tokens,
            cold.run(prompt, 5, &[], &cancel).unwrap().tokens
        );
    }
    let prompt = &ids[..191];
    let first = cold.run(prompt, 1, &[], &cancel).unwrap().tokens[0];
    let (stopped, timing) = cached
        .run_stream(prompt, 1, &[first], &cancel, &mut |_| {
            panic!("stop published")
        })
        .unwrap();
    assert_eq!(timing.cached_prompt_tokens, 128);
    assert_eq!(stopped.stop_token, Some(first));
    assert_eq!(cached.run(prompt, 1, &[], &cancel).unwrap().tokens, [first]);
    assert!(matches!(
        cached.run_stream(&ids, 5, &[], &cancel, &mut |_| false),
        Err(GenerateError::Cancelled)
    ));
    let (out, timing) = cached
        .run_stream(&ids, 5, &[], &cancel, &mut |_| true)
        .unwrap();
    assert_eq!(timing.cached_prompt_tokens, 256);
    assert_eq!(out.tokens, cold.run(&ids, 5, &[], &cancel).unwrap().tokens);
    drop(cached.model());
    let (_, timing) = cached
        .run_stream(&ids, 5, &[], &cancel, &mut |_| true)
        .unwrap();
    assert_eq!(timing.cached_prompt_tokens, 0);
    assert!(matches!(
        cached.run(&ids, 65, &[], &cancel),
        Err(GenerateError::ContextOverflow)
    ));
}

#[test]
fn intermediate_prefill_preserves_logits_and_terminal_commits() {
    use breeze_cli::generate::{generate_greedy, greedy_token};
    use breeze_cli::muse_gpu::load_muse_gpu;
    use breeze_models::{Logits, Model};
    use std::sync::atomic::AtomicBool;

    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let mut model = load_muse_gpu(&fixture, 384).unwrap().model;
    let ids: Vec<_> = (0..257).map(|i| (i * 3 + i / 11) % 14).collect();
    let mut state = model.start().unwrap();
    model.advance(&mut state, &ids[..128]).unwrap();
    model.advance(&mut state, &ids[128..256]).unwrap();
    let expected = model.advance(&mut state, &ids[256..]).unwrap();
    let mut state = model.start().unwrap();
    model.prefill(&mut state, &ids[..128]).unwrap();
    model.prefill(&mut state, &ids[128..256]).unwrap();
    let actual = model.advance(&mut state, &ids[256..]).unwrap();
    assert_eq!(actual.values(), expected.values());
    let first = greedy_token(&expected).unwrap();
    let mut state = model.start().unwrap();
    let candidates = model.candidates(&mut state, &ids).unwrap();
    assert_eq!(candidates, Logits::top(expected.values(), 64).unwrap());
    for stops in [&[][..], &[first][..]] {
        let mut state = model.start().unwrap();
        let out = generate_greedy(
            &mut model,
            &mut state,
            &ids,
            1,
            stops,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(state.position(), ids.len() + 1);
        assert_eq!(out.completion_tokens, 1);
        assert_eq!(out.stop_token, stops.first().copied());
        assert_eq!(out.tokens.len(), usize::from(stops.is_empty()));
    }
}
