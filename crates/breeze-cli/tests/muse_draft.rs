#![cfg(target_os = "macos")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use breeze_cli::generate::{StateCursor, Worker};
use breeze_cli::muse_backend::load_muse_parts;
use breeze_cli::muse_gguf::load_draft;
use breeze_cli::muse_gpu::{MuseGpuModel, MuseGpuState, load_muse_gpu, load_muse_gpu_with_cache};
use breeze_models::{Candidate, Model};

const F32: u32 = 0;
const Q4_K: u32 = 12;
const BF16: u32 = 30;

/// Writes tensors given as name, type, columns and rows. Matrices are random.
fn write_gguf(path: &Path, numbers: &[(&str, u32)], tensors: &[(String, u32, usize, usize)]) {
    let text = |file: &mut Vec<u8>, value: &str| {
        file.extend((value.len() as u64).to_le_bytes());
        file.extend(value.as_bytes());
    };
    let words = |file: &mut Vec<u8>, values: &[u32]| {
        file.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    };
    let mut file = Vec::from(b"GGUF");
    words(&mut file, &[3, tensors.len() as u32, 0]);
    words(&mut file, &[numbers.len() as u32 + 1, 0]);
    text(&mut file, "dflash.target_layers");
    words(&mut file, &[9, 5, 2, 0, 0, 1]);
    for (key, value) in numbers {
        text(&mut file, key);
        words(&mut file, &[4, *value]);
    }
    let mut data = Vec::new();
    let mut seed = 17_u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for (name, kind, columns, rows) in tensors {
        text(&mut file, name);
        words(&mut file, &[2, *columns as u32, 0, *rows as u32, 0]);
        words(&mut file, &[*kind, data.len() as u32, 0]);
        let count = columns * rows;
        match *kind {
            F32 => data.extend((0..count).flat_map(|_| 1.0_f32.to_le_bytes())),
            BF16 => data.extend((0..count).flat_map(|_| {
                let value = (f32::from(random()) - 128.0) / 65536.0;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })),
            _ => {
                for _ in 0..count / 256 {
                    data.extend([157, 8, 11, 20]);
                    data.extend((4..144).map(|_| random()));
                }
            }
        }
    }
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(data);
    fs::write(path, file).unwrap();
}

fn layer(index: usize, tensors: &[(&str, u32, usize, usize)]) -> Vec<(String, u32, usize, usize)> {
    let named = |&(name, kind, columns, rows): &(&str, u32, usize, usize)| {
        (format!("blk.{index}.{name}"), kind, columns, rows)
    };
    tensors.iter().map(named).collect()
}

fn write_target(directory: &Path, output_kind: u32) {
    let mut tensors = vec![
        ("token_embd.weight".into(), Q4_K, 256, 14),
        ("output.weight".into(), output_kind, 256, 14),
        ("output_norm.weight".into(), F32, 256, 1),
    ];
    for index in 0..2 {
        tensors.extend(layer(
            index,
            &[
                ("attn_norm.weight", F32, 256, 1),
                ("post_attention_norm.weight", F32, 256, 1),
                ("ffn_norm.weight", F32, 256, 1),
                ("post_ffw_norm.weight", F32, 256, 1),
                ("attn_q.weight", Q4_K, 256, 2048),
                ("attn_k.weight", Q4_K, 256, 256),
                ("attn_v.weight", Q4_K, 256, 256),
                ("attn_gate.weight", Q4_K, 256, 2048),
                ("attn_output.weight", Q4_K, 2048, 256),
                ("ffn_gate.weight", Q4_K, 256, 512),
                ("ffn_up.weight", Q4_K, 256, 512),
                ("ffn_down.weight", Q4_K, 512, 256),
            ],
        ));
    }
    write_gguf(&directory.join("model.gguf"), &[], &tensors);
}

fn write_draft(directory: &Path, mask_token: u32) {
    let mut tensors = vec![
        ("fc.weight".into(), Q4_K, 512, 256),
        ("enc.output_norm.weight".into(), F32, 256, 1),
        ("output_norm.weight".into(), F32, 256, 1),
        ("selector_hidden.weight".into(), BF16, 256, 256),
        ("selector_predecessor.weight".into(), BF16, 256, 14),
        ("selector_successor.weight".into(), BF16, 256, 14),
    ];
    tensors.extend(layer(
        0,
        &[
            ("attn_norm.weight", F32, 256, 1),
            ("attn_conv_base", F32, 256, 4),
            ("attn_conv_proj.weight", BF16, 256, 64),
            ("attn_q_norm.weight", F32, 128, 1),
            ("attn_k_norm.weight", F32, 128, 1),
            ("attn_q.weight", Q4_K, 256, 2048),
            ("attn_k.weight", Q4_K, 256, 1024),
            ("attn_v.weight", Q4_K, 256, 1024),
            ("attn_output.weight", Q4_K, 2048, 256),
            ("ffn_norm.weight", F32, 256, 1),
            ("ffn_conv_base", F32, 256, 4),
            ("ffn_conv_proj.weight", BF16, 256, 64),
            ("ffn_gate.weight", Q4_K, 256, 512),
            ("ffn_up.weight", Q4_K, 256, 512),
            ("ffn_down.weight", Q4_K, 512, 256),
        ],
    ));
    let numbers = [
        ("dflash.block_count", 1),
        ("tokenizer.ggml.mask_token_id", mask_token),
    ];
    write_gguf(&directory.join("dflash-tiny.gguf"), &numbers, &tensors);
}

fn tiny_model(test: &str) -> PathBuf {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse_gguf");
    let name = format!("breeze-muse-draft-{test}-{}", std::process::id());
    let directory = std::env::temp_dir().join(name);
    fs::create_dir_all(&directory).unwrap();
    let mut config = fs::read_to_string(fixture.join("config.json")).unwrap();
    for (key, old, new) in [
        ("hidden_size", 8, 256),
        ("intermediate_size", 8, 512),
        ("num_attention_heads", 2, 16),
        ("num_key_value_heads", 1, 2),
        ("head_dim", 4, 128),
        ("sliding_window", 4, 64),
    ] {
        config = config.replace(&format!("\"{key}\": {old},"), &format!("\"{key}\": {new},"));
    }
    fs::write(directory.join("config.json"), config).unwrap();
    let tokenizer = "tokenizer.json";
    fs::copy(fixture.join(tokenizer), directory.join(tokenizer)).unwrap();
    write_target(&directory, Q4_K);
    directory
}

#[test]
fn draft_file_loads_with_its_target() {
    let directory = tiny_model("load");
    let config = load_muse_parts(&directory).unwrap().config;
    assert!(load_draft(&directory, &config).unwrap().is_none());
    write_draft(&directory, 14);
    assert!(load_draft(&directory, &config).is_err());
    write_draft(&directory, 13);
    let draft = load_draft(&directory, &config).unwrap().unwrap();
    assert_eq!((draft.target_layers, draft.mask_token), (vec![0, 1], 13));
    let converted = &draft.layers[0].attention_conv_offsets;
    assert!(converted.q4k_bytes().is_some());
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn draft_model_follows_the_context_and_keeps_the_output() {
    let directory = tiny_model("run");
    let cancel = AtomicBool::new(false);
    let prompt: Vec<u32> = (0..100).map(|i| (i * 7 + i / 5) % 13).collect();
    let generate = |model| {
        let worker = Worker::new(model);
        let (output, _) = worker
            .run_stream(&prompt, 60, &[], &cancel, &mut |_| true)
            .unwrap();
        output.tokens
    };
    let expected = generate(load_muse_gpu(&directory, 640).unwrap().model);

    write_draft(&directory, 13);
    write_target(&directory, F32);
    assert!(load_muse_gpu(&directory, 640).is_err());
    write_target(&directory, Q4_K);
    let mut model = load_muse_gpu(&directory, 640).unwrap().model;
    let mut guess = |prompt: &[u32], size| {
        let mut state = model.start().unwrap();
        for batch in prompt.chunks(size) {
            model.prefill(&mut state, batch).unwrap();
        }
        draft(&mut model, &state)
    };
    let guesses = guess(&prompt, 100);
    assert_eq!(guesses.len(), 7);
    assert_ne!(guess(&[1; 100], 100), guesses);
    for size in [8, 1] {
        assert_eq!(guess(&prompt, size), guesses);
    }
    assert_eq!(generate(model), expected);
    fs::remove_dir_all(&directory).unwrap();
}

/// The best guesses of the draft model for the tokens after token 3.
fn draft(model: &mut MuseGpuModel, state: &MuseGpuState) -> Vec<u32> {
    let mut guesses = Vec::new();
    let mut pick = |candidates: &[Candidate]| {
        guesses.push(candidates[0].1);
        candidates[0].1
    };
    model.draft(state, 3, &mut pick).unwrap();
    guesses
}

/// Reads a text whose first `cached` tokens are in the KV cache. Returns the scores
/// of the next token and the guesses of the draft model.
fn read(
    model: &mut MuseGpuModel,
    (tiles, cached): (&[u32], usize),
    text: &[u32],
) -> (Vec<f32>, Vec<u32>) {
    let mut state = model.start().unwrap();
    state.resume(tiles, cached);
    let (last, others) = text[cached..].split_last().unwrap();
    model.prefill(&mut state, others).unwrap();
    let logits = model.advance(&mut state, &[*last]).unwrap();
    (Vec::from(logits.values()), draft(model, &state))
}

/// Two texts have the same first two tiles. Together they fill the KV cache.
#[test]
fn conversations_in_scattered_tiles_match_cold_runs() {
    let portable = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let native = tiny_model("slots");
    write_draft(&native, 13);
    let texts: [Vec<u32>; 2] = [7, 5].map(|step| {
        let token = |i: u32| (i * if i < 128 { 3 } else { step } + i / 5) % 13;
        (0..256).map(token).collect()
    });
    for directory in [&portable, &native] {
        let mut model = load_muse_gpu_with_cache(directory, 500, true)
            .unwrap()
            .model;
        let ordered = [0, 1, 2, 3, 4];
        let cold = texts.each_ref().map(|text| {
            read(&mut model, (&ordered, 0), &text[..192]);
            read(&mut model, (&ordered, 192), text)
        });
        for tiles in [
            [[0, 1, 2, 3, 4], [0, 1, 5, 6, 7]],
            [[7, 3, 0, 5, 2], [7, 3, 6, 1, 4]],
        ] {
            read(&mut model, (&tiles[0], 0), &texts[0][..192]);
            read(&mut model, (&tiles[1], 128), &texts[1][..192]);
            for ((tiles, text), expected) in tiles.iter().zip(&texts).zip(&cold) {
                assert_eq!(read(&mut model, (tiles, 192), text), *expected, "{tiles:?}");
            }
        }
    }
    fs::remove_dir_all(&native).unwrap();
}

/// The KV cache has eight tiles. Some layers only look back 64 tokens.
#[test]
fn copied_tiles_match_cold_runs() {
    let directory = tiny_model("copy");
    write_draft(&directory, 13);
    let [mut source, mut target] = [(); 2].map(|()| {
        let loaded = load_muse_gpu_with_cache(&directory, 500, true);
        loaded.unwrap().model
    });
    let text: Vec<u32> = (0..200).map(|i| (i * 7 + i / 5) % 13).collect();
    read(&mut source, (&[0, 1, 2, 3], 0), &text[..192]);
    let saved = source.export_tiles(&[0, 1, 2]).unwrap();
    let cold = read(&mut source, (&[0, 1, 2, 3], 192), &text);
    for tiles in [[0, 1, 2, 3], [7, 2, 5, 0]] {
        read(&mut target, (&tiles, 0), &[1; 192]);
        assert!(target.import_tiles(&tiles[..2], &saved).is_err());
        target.import_tiles(&tiles[..3], &saved).unwrap();
        assert!(target.export_tiles(&tiles[..3]).unwrap() == saved);
        assert_eq!(read(&mut target, (&tiles, 192), &text), cold, "{tiles:?}");
    }
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn turns_of_several_conversations_match_cold_runs() {
    let directory = tiny_model("turns");
    write_draft(&directory, 13);
    let cancel = AtomicBool::new(false);
    let [cached, cold] = [true, false].map(|prefix_cache| {
        let loaded = load_muse_gpu_with_cache(&directory, 1000, prefix_cache);
        Worker::new(loaded.unwrap().model)
    });
    let mut chats: [Vec<u32>; 3] =
        [7, 5, 3].map(|step| (0..90).map(|i| (i * step + i / 5) % 13).collect());
    for turn in 0..9 {
        let chat = &mut chats[turn % 3];
        chat.extend([1, 2, turn as u32]);
        let (out, timings) = cached
            .run_stream(chat, 40, &[], &cancel, &mut |_| true)
            .unwrap();
        assert_eq!(timings.cached_prompt_tokens > 0, turn >= 3);
        assert_eq!(out.tokens, cold.run(chat, 40, &[], &cancel).unwrap().tokens);
        chat.extend(out.tokens);
    }
    fs::remove_dir_all(&directory).unwrap();
}

/// Four agents share their instructions. The KV cache is too small for all chats.
#[test]
fn requests_at_the_same_time_match_cold_runs() {
    let directory = tiny_model("together");
    write_draft(&directory, 13);
    let cancel = AtomicBool::new(false);
    let [shared, cold] = [true, false].map(|prefix_cache| {
        let loaded = load_muse_gpu_with_cache(&directory, 1500, prefix_cache);
        Worker::new(loaded.unwrap().model)
    });
    std::thread::scope(|scope| {
        for agent in 1..5 {
            let (shared, cold, cancel) = (&shared, &cold, &cancel);
            scope.spawn(move || {
                let mut chat: Vec<u32> = (0..300).map(|i| (i * 7 + i / 5) % 13).collect();
                for turn in 0..3 {
                    chat.extend((0..50).map(|i| (i * agent + turn) % 13));
                    let out = shared.run(&chat, 40, &[], cancel).unwrap();
                    let expected = cold.run(&chat, 40, &[], cancel).unwrap();
                    assert_eq!(out.tokens, expected.tokens);
                    chat.extend(out.tokens);
                }
            });
        }
    });
    fs::remove_dir_all(&directory).unwrap();
}
