#![cfg(target_os = "macos")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use breeze_cli::disk_cache::DiskCache;
use breeze_cli::generate::{StateCursor, Worker};
use breeze_cli::muse_backend::{load_muse, load_muse_parts};
use breeze_cli::muse_gguf::{GgufFile, load_draft};
use breeze_cli::muse_gpu::{MuseGpuModel, MuseGpuState, load_muse_gpu, load_muse_gpu_with_cache};
use breeze_models::{Candidate, FULL, Logits, Model, SLIDING, Tile};

const F32: u32 = 0;
const Q4_K: u32 = 12;
const BF16: u32 = 30;

/// More column blocks than a small-batch workgroup has simdgroups.
const INTERMEDIATE: usize = 14 * 256;

/// Writes tensors given as name, type, columns, rows and contents.
fn write_file(path: &Path, numbers: &[(&str, u32)], tensors: &[(&str, u32, [usize; 2], Vec<u8>)]) {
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
    let mut data: Vec<u8> = Vec::new();
    for (name, kind, [columns, rows], contents) in tensors {
        text(&mut file, name);
        words(&mut file, &[2, *columns as u32, 0, *rows as u32, 0]);
        words(&mut file, &[*kind, data.len() as u32, 0]);
        data.extend(contents);
    }
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(data);
    fs::write(path, file).unwrap();
}

/// Writes tensors given as name, type, columns and rows. All values are random.
fn write_gguf(path: &Path, numbers: &[(&str, u32)], tensors: &[(String, u32, usize, usize)]) {
    let mut seed = 17_u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let filled = tensors.iter().map(|(name, kind, columns, rows)| {
        let count = columns * rows;
        let mut data = Vec::new();
        match *kind {
            F32 => data.extend((0..count).flat_map(|_| {
                let value = 1.0 + f32::from(random()) / 640.0;
                value.to_le_bytes()
            })),
            BF16 => data.extend((0..count).flat_map(|_| {
                let value = (f32::from(random()) - 128.0) / 65536.0;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })),
            _ => {
                for _ in 0..count / 256 {
                    // Powers of two can hide rounding in the prefill tiles.
                    data.extend([157, 8, 11, 20]);
                    data.extend((4..144).map(|_| random()));
                }
            }
        }
        (&name[..], *kind, [*columns, *rows], data)
    });
    write_file(path, numbers, &Vec::from_iter(filled));
}

fn layer(index: usize, tensors: &[(&str, u32, usize, usize)]) -> Vec<(String, u32, usize, usize)> {
    let named = |&(name, kind, columns, rows): &(&str, u32, usize, usize)| {
        (format!("blk.{index}.{name}"), kind, columns, rows)
    };
    tensors.iter().map(named).collect()
}

fn write_target(directory: &Path, [embedding_kind, output_kind]: [u32; 2]) {
    let mut tensors = vec![
        ("token_embd.weight".into(), embedding_kind, 256, 14),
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
                ("ffn_gate.weight", Q4_K, 256, INTERMEDIATE),
                ("ffn_up.weight", Q4_K, 256, INTERMEDIATE),
                ("ffn_down.weight", Q4_K, INTERMEDIATE, 256),
            ],
        ));
    }
    // Nothing comes after these rows, and they do not fill a tile.
    tensors.push(("output.weight".into(), output_kind, 256, 14));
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
            ("ffn_gate.weight", Q4_K, 256, INTERMEDIATE),
            ("ffn_up.weight", Q4_K, 256, INTERMEDIATE),
            ("ffn_down.weight", Q4_K, INTERMEDIATE, 256),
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
        ("intermediate_size", 8, INTERMEDIATE),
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
    write_target(&directory, [Q4_K, Q4_K]);
    directory
}

#[test]
fn native_q4k_matches_cpu_for_batched_prompt_and_decode() {
    // The KV cache and large batches round to FP16 unless this is off.
    let f32_only = std::env::var("BREEZE_MUSE_F16_PREFILL").as_deref() == Ok("0");
    let tolerance = if f32_only { 1e-5 } else { 4e-4 };
    let assert_close = |a: &[f32], b: &[f32], label: &str| {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < tolerance, "{label}: {a} vs {b}");
        }
    };
    let directory = tiny_model("native");
    let mut gpu = load_muse_gpu(&directory, 640).unwrap().model;
    let mut cpu = load_muse(&directory).unwrap().model;
    let mut device_state = gpu.start().unwrap();
    let mut reference = cpu.start().unwrap();
    let ids: Vec<_> = (0..251).map(|i| (i * 3 + i / 7) % 14).collect();
    for end in [4, 12, 21, 37, 54, 86, 119, 247, 250, 251] {
        let tokens = &ids[device_state.position()..end];
        let actual = gpu.advance(&mut device_state, tokens).unwrap();
        let expected = cpu.advance(&mut reference, tokens).unwrap();
        let label = format!("position {end}");
        assert_close(actual.values(), expected.values(), &label);
    }
    // The sliding layer keeps 576 positions, so this prompt wraps around its ring.
    let wrapped: Vec<_> = (0..600).map(|i| (i * 11 + i / 5) % 14).collect();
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
    let long: Vec<_> = (0..320).map(|i| (i * 5 + i / 11) % 14).collect();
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
            draft[wrong] = (draft[wrong] + 1) % 14;
        }
        let texts = &mut [(&mut state, &draft[..length])];
        let verified = gpu.verify(texts, &mut |_, candidates| candidates[0].1);
        assert_eq!(verified.unwrap(), [&expected[1..=wrong]]);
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
        .verify(&mut [(&mut state, &draft)], &mut |_, candidates| {
            offered.push(Vec::from(candidates));
            candidates[usize::from(offered.len() == 3)].1
        })
        .unwrap()
        .concat();
    assert_eq!(chosen[..2], expected[..2]);
    assert_eq!(chosen[2..], [offered[2][1].1]);
    assert_eq!(state.position(), ids.len() + 2);
    let scores = |candidates: &[Candidate]| Vec::from_iter(candidates.iter().map(|best| best.0));
    let best = Logits::top(logits.values(), 64).unwrap();
    assert_close(&scores(&offered[0]), &scores(&best), "verified");
    fs::remove_dir_all(&directory).unwrap();
}

/// The table of all words would take 0.7 GiB.
#[test]
fn words_stay_in_the_file() {
    let directory = tiny_model("words");
    let mut model = load_muse_gpu(&directory, 64).unwrap().model;
    let mut state = model.start().unwrap();
    assert!(model.prefill(&mut state, &[3]).is_ok());
    fs::write(directory.join("model.gguf"), []).unwrap();
    assert!(model.prefill(&mut state, &[3]).is_err());
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn draft_file_loads_with_its_target() {
    let directory = tiny_model("load");
    let config = load_muse_parts(&directory).unwrap().config;
    let open = |mask_token| {
        write_draft(&directory, mask_token);
        GgufFile::open(&directory.join("dflash-tiny.gguf")).unwrap()
    };
    assert!(load_draft(&open(14), &config).is_err());
    let file = open(13);
    let draft = load_draft(&file, &config).unwrap();
    assert_eq!((draft.target_layers, draft.mask_token), (vec![0, 1], 13));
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
    write_target(&directory, [Q4_K, F32]);
    assert!(load_muse_gpu(&directory, 640).is_err());
    write_target(&directory, [Q4_K, Q4_K]);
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
    let mut pick = |_, candidates: &[Candidate]| {
        guesses.push(candidates[0].1);
        candidates[0].1
    };
    model.draft(&[(state, 3, 8)], &mut pick).unwrap();
    guesses
}

/// Scores in the order of the vocabulary.
fn scores(candidates: &[Candidate]) -> impl Iterator<Item = f32> {
    let mut candidates = Vec::from(candidates);
    candidates.sort_by_key(|(_, token)| *token);
    candidates.into_iter().map(|(score, _)| score)
}

/// The scores after each token of each text. All guesses count as right.
fn read_together(
    model: &mut MuseGpuModel,
    texts: &mut [(&mut MuseGpuState, &[u32])],
) -> Vec<Vec<f32>> {
    let ids = Vec::from_iter(texts.iter().map(|(_, ids)| *ids));
    let mut read = vec![0; texts.len()];
    let mut all = vec![Vec::new(); texts.len()];
    let mut pick = |text: usize, candidates: &[Candidate]| {
        read[text] += 1;
        all[text].extend(scores(candidates));
        ids[text].get(read[text]).copied().unwrap_or_default()
    };
    model.verify(texts, &mut pick).unwrap();
    all
}

/// The scores for each guess of the draft model, which always takes the best one.
fn draft_together(
    model: &mut MuseGpuModel,
    texts: &[(&MuseGpuState, u32, usize)],
) -> Vec<Vec<f32>> {
    let mut all = vec![Vec::new(); texts.len()];
    let mut pick = |text: usize, candidates: &[Candidate]| {
        all[text].extend(scores(candidates));
        candidates[0].1
    };
    model.draft(texts, &mut pick).unwrap();
    all
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 4e-4, "{actual} {expected}");
    }
}

/// Gives the sliding layers other tiles than the rest.
fn scattered(tiles: &[u32]) -> Vec<Tile> {
    tiles.iter().map(|tile| [*tile, tile ^ 1]).collect()
}

/// Reads a text whose first `cached` tokens are in the KV cache. Returns the scores
/// of the next token and the guesses of the draft model.
fn read(
    model: &mut MuseGpuModel,
    (tiles, cached): (&[u32], usize),
    text: &[u32],
) -> (Vec<f32>, Vec<u32>) {
    let mut state = model.start().unwrap();
    state.resume(&scattered(tiles), cached);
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
        let mut model = load_muse_gpu_with_cache(directory, 500, Some(500))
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

/// Some layers only look back 64 tokens.
#[test]
fn a_text_goes_on_inside_a_tile() {
    let portable = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let native = tiny_model("inside");
    write_draft(&native, 13);
    let text: Vec<u32> = (0..400).map(|i| (i * 7 + i / 5) % 13).collect();
    let tiles = [6, 2, 0, 5, 1, 4, 3];
    for directory in [&portable, &native] {
        let loaded = load_muse_gpu_with_cache(directory, 500, Some(500));
        let mut model = loaded.unwrap().model;
        let cold = read(&mut model, (&tiles, 0), &text);
        for cached in [1, 37, 63, 65, 100, 191, 330] {
            // Another text has overwritten what follows in the last tile.
            read(
                &mut model,
                (&tiles, 0),
                &[&text[..cached], &[9; 40]].concat(),
            );
            let (scores, guesses) = read(&mut model, (&tiles, cached), &text);
            assert_close(&scores, &cold.0);
            assert_eq!(guesses, cold.1, "{cached}");
        }
    }
    fs::remove_dir_all(&native).unwrap();
}

#[test]
fn a_model_that_was_kept_ready_goes_on_as_before() {
    let portable = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let native = tiny_model("ready");
    write_draft(&native, 13);
    let text: Vec<u32> = (0..200).map(|i| (i * 7 + i / 5) % 13).collect();
    let tiles = [0, 1, 2, 3];
    for directory in [&portable, &native] {
        let loaded = load_muse_gpu_with_cache(directory, 500, Some(500));
        let mut model = loaded.unwrap().model;
        let [expected, actual] = [false, true].map(|touch| {
            read(&mut model, (&tiles, 0), &text[..128]);
            if touch {
                model.touch();
            }
            read(&mut model, (&tiles, 128), &text)
        });
        assert_eq!(actual, expected);
    }
    fs::remove_dir_all(&native).unwrap();
}

/// The sliding layers look back 64 tokens. They have seven tiles, but only three places.
#[test]
fn sliding_layers_use_their_places_again() {
    let directory = tiny_model("places");
    write_draft(&directory, 13);
    let text: Vec<u32> = (0..400).map(|i| (i * 7 + i / 5) % 13).collect();
    let [expected, actual] = [(500, 8), (192, 3)].map(|(sliding, places)| {
        let loaded = load_muse_gpu_with_cache(&directory, 500, Some(sliding));
        let mut model = loaded.unwrap().model;
        assert_eq!(model.shared_cache().unwrap().tiles, [8, places as usize]);
        let mut state = model.start().unwrap();
        state.resume(&Vec::from_iter((0..7).map(|tile| [tile, tile % places])), 0);
        for batch in text.chunks(128) {
            model.prefill(&mut state, batch).unwrap();
        }
        let logits = model.advance(&mut state, &[7]).unwrap();
        (Vec::from(logits.values()), draft(&mut model, &state))
    });
    assert_eq!(actual, expected);
    fs::remove_dir_all(&directory).unwrap();
}

/// The full layers have eight tiles, and those of the target that only look back 64 tokens
/// have seven.
#[test]
fn copied_tiles_match_cold_runs() {
    let directory = tiny_model("copy");
    write_draft(&directory, 13);
    let [mut source, mut target] = [500, 448].map(|sliding| {
        let loaded = load_muse_gpu_with_cache(&directory, 500, Some(sliding));
        loaded.unwrap().model
    });
    let text: Vec<u32> = (0..200).map(|i| (i * 7 + i / 5) % 13).collect();
    read(&mut source, (&[0, 1, 2, 3], 0), &text[..192]);
    let saved = source.export_tiles(&scattered(&[0, 1, 2])).unwrap();
    let cold = read(&mut source, (&[0, 1, 2, 3], 192), &text);
    let (full, sliding) = saved.split_at(3 * source.tile_sizes()[FULL]);
    for tiles in [[0, 1, 2, 3], [7, 2, 5, 0]] {
        read(&mut target, (&tiles, 0), &[1; 192]);
        let copied = scattered(&tiles[..3]);
        for (layers, saved) in [(FULL, full), (SLIDING, sliding)] {
            assert_ne!(read(&mut target, (&tiles, 192), &text), cold, "{tiles:?}");
            let tiles = Vec::from_iter(copied.iter().map(|tile| tile[layers]));
            assert!(target.import_tiles(layers, &tiles[..2], saved).is_err());
            target.import_tiles(layers, &tiles, saved).unwrap();
        }
        assert!(target.export_tiles(&copied).unwrap() == saved);
        assert_eq!(read(&mut target, (&tiles, 192), &text), cold, "{tiles:?}");
    }
    fs::remove_dir_all(&directory).unwrap();
}

/// Some layers only look back 64 tokens.
#[test]
fn texts_in_one_pass_match_passes_of_their_own() {
    let portable = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let native = tiny_model("joint");
    write_draft(&native, 13);
    let texts = [7, 5, 3, 11].map(|step| Vec::from_iter((0..150).map(|i| (i * step + i / 5) % 13)));
    // How long each text is, where it is in the cache, and how much a pass reads of it.
    let shapes = [
        (62, [5, 1, 9], 3),
        (3, [0, 7, 2], 2),
        (130, [8, 3, 6], 2),
        (61, [4, 10, 11], 1),
    ];
    for directory in [&portable, &native] {
        let [(mut together, mut states), (mut alone, mut expected_states)] = [(); 2].map(|()| {
            let loaded = load_muse_gpu_with_cache(directory, 768, Some(768));
            let mut model = loaded.unwrap().model;
            let texts = texts.iter().zip(&shapes);
            let states = texts.map(|(text, (length, tiles, _))| {
                let mut state = model.start().unwrap();
                state.resume(&scattered(tiles), 0);
                model.prefill(&mut state, &text[..*length]).unwrap();
                state
            });
            let states = Vec::from_iter(states);
            (model, states)
        });
        for pass in 0..3 {
            let parts = texts.iter().zip(&shapes).map(|(text, (length, _, count))| {
                let start = length + pass * count;
                &text[start..start + count]
            });
            let parts = Vec::from_iter(parts);
            let mut joint = Vec::from_iter(states.iter_mut().zip(parts.iter().copied()));
            let joint = read_together(&mut together, &mut joint);
            for ((state, ids), joint) in expected_states.iter_mut().zip(parts).zip(joint) {
                let expected = read_together(&mut alone, &mut [(state, ids)]).concat();
                assert_close(&joint, &expected);
            }
            for (state, expected) in states.iter().zip(&expected_states) {
                assert_eq!(state.position(), expected.position());
            }
        }
        // A block must not see what a longer one has left in the cache.
        for state in &expected_states {
            draft(&mut alone, state);
        }
        for counts in [&[2, 4, 2][..], &[3, 3], &[2, 2, 2, 2], &[8]] {
            let blocks = states
                .iter()
                .zip(counts)
                .map(|(state, count)| (state, 3, *count));
            let joint = draft_together(&mut together, &Vec::from_iter(blocks));
            for ((state, count), joint) in expected_states.iter().zip(counts).zip(joint) {
                let expected = draft_together(&mut alone, &[(state, 3, *count)]).concat();
                assert_close(&joint, &expected);
            }
        }
    }
    fs::remove_dir_all(&native).unwrap();
}

#[test]
fn turns_of_several_conversations_match_cold_runs() {
    let directory = tiny_model("turns");
    write_draft(&directory, 13);
    let cancel = AtomicBool::new(false);
    // The sliding layers of the second one only have room for the end of each chat.
    let [complete, forgetful, cold] = [Some(2000), Some(1152), None].map(|sliding| {
        let loaded = load_muse_gpu_with_cache(&directory, 2000, sliding);
        Worker::new(loaded.unwrap().model)
    });
    let mut chats: [Vec<u32>; 3] =
        [7, 5, 3].map(|step| (0..400).map(|i| (i * step + i / 5) % 13).collect());
    for turn in 0..9 {
        let chat = &mut chats[turn % 3];
        chat.extend([1, 2, turn as u32]);
        let expected = cold.run(chat, 40, &[], &cancel).unwrap().tokens;
        for worker in [&complete, &forgetful] {
            let (out, timings) = worker
                .run_stream(chat, 40, &[], &cancel, &mut |_| true)
                .unwrap();
            assert_eq!(timings.cached_prompt_tokens > 0, turn >= 3);
            assert_eq!(out.tokens, expected);
        }
        chat.extend(expected);
    }
    fs::remove_dir_all(&directory).unwrap();
}

/// The sliding layers only have room for the last 12 of 20 tiles.
#[test]
fn what_the_layers_have_lost_comes_back_from_the_disk() {
    let directory = tiny_model("disk");
    write_draft(&directory, 13);
    let cancel = AtomicBool::new(false);
    let start = |sliding| {
        let loaded = load_muse_gpu_with_cache(&directory, 2000, sliding);
        // A hidden folder does not count as a part of the model.
        let disk = DiskCache::new(directory.join(".cache"), &directory, 1 << 30);
        Worker::new(loaded.unwrap().model).with_disk_cache(sliding.map(|_| disk.unwrap()))
    };
    let cold = start(None);
    let text: Vec<u32> = (0..1200).map(|i| (i * 7 + i / 5) % 13).collect();
    for cached in [0, 1024] {
        let worker = start(Some(768));
        for (tokens, cached) in [(1200, cached), (300, 256), (700, 512)] {
            let prompt = [&text[..tokens], &[1, 2, 3]].concat();
            let expected = cold.run(&prompt, 40, &[], &cancel).unwrap().tokens;
            let result = worker.run_stream(&prompt, 40, &[], &cancel, &mut |_| true);
            let (out, timings) = result.unwrap();
            assert_eq!(timings.cached_prompt_tokens, cached, "{tokens}");
            assert_eq!(out.tokens, expected, "{tokens}");
        }
    }
    fs::remove_dir_all(&directory).unwrap();
}

/// Four agents share their instructions. The KV cache is too small for all chats.
#[test]
fn requests_at_the_same_time_match_cold_runs() {
    let directory = tiny_model("together");
    write_draft(&directory, 13);
    let cancel = AtomicBool::new(false);
    let [shared, cold] = [Some(1500), None].map(|sliding| {
        let loaded = load_muse_gpu_with_cache(&directory, 1500, sliding);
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

#[cfg(feature = "serve")]
mod pictures {
    use std::io::{self, BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::process::{ChildStdout, Command, Stdio};

    use breeze_cli::generate::Prompt;
    use breeze_cli::pictures::Picture;
    use breeze_cli::sampling::{Reply, Sampling};
    use breeze_models::ModelError;

    use super::*;

    /// Writes an encoder that turns a white square into the first word and a black one into the
    /// second.
    fn write_vision(directory: &Path, words: [Vec<f32>; 2]) {
        type Contents<'a> = &'a dyn Fn(usize, usize) -> f32;
        let tensor = |name, kind, [columns, rows]: [usize; 2], value: Contents| {
            let skipped = if kind == BF16 { 2 } else { 0 };
            let values = (0..rows * columns).map(|i| value(i / columns, i % columns));
            let bytes = values.flat_map(|value| value.to_le_bytes().into_iter().skip(skipped));
            (name, kind, [columns, rows], bytes.collect())
        };
        let tensors = [
            // White makes the first channel of a patch high, and black the second.
            tensor("v.patch_embd.weight", F32, [588, 1536], &|row, _| {
                f32::from(row == 0) - f32::from(row == 1)
            }),
            tensor("v.patch_embd.weight.1", F32, [588, 1536], &|_, _| 0.0),
            tensor("v.position_embd.weight", F32, [1536, 1024], &|_, _| 0.0),
            tensor("v.pre_ln.weight", F32, [1536, 1], &|_, _| 1.0),
            tensor("v.pre_ln.bias", F32, [1536, 1], &|_, _| 0.0),
            // The norm alone would make them as high as the root of 768.
            tensor("v.post_ln.weight", F32, [1536, 1], &|_, _| {
                768_f32.sqrt().recip()
            }),
            tensor("v.post_ln.bias", F32, [1536, 1], &|_, _| 0.0),
            // Each of the four patches of a token brings 2. GELU keeps an 8 and drops a -8.
            tensor("mm.0.weight", BF16, [6144, 64], &|row, column| {
                2.0 * f32::from(column / 4 == row)
            }),
            tensor("mm.1.weight", BF16, [64, 64], &|row, column| {
                f32::from(column == row)
            }),
            tensor("mm.2.weight", BF16, [64, 256], &|row, column| {
                words.get(column).map_or(0.0, |word| word[row] / 8.0)
            }),
        ];
        let numbers = [
            ("clip.vision.block_count", 0),
            ("clip.vision.feed_forward_length", 64),
        ];
        write_file(&directory.join("mmproj-tiny.gguf"), &numbers, &tensors);
    }

    /// A model that must see the words 5 and 9 where a picture is white or black.
    fn seeing_model(test: &str) -> (PathBuf, MuseGpuModel) {
        let directory = tiny_model(test);
        // The encoder can only hold these words exactly.
        write_target(&directory, [BF16, Q4_K]);
        let words = load_muse_parts(&directory).unwrap().weights.embed_tokens;
        write_vision(&directory, [5, 9].map(|id| words.row(id, 256).unwrap()));
        let loaded = load_muse_gpu_with_cache(&directory, 1000, Some(1000));
        let mut model = loaded.unwrap().model;
        assert!(model.load_vision(&directory).unwrap());
        (directory, model)
    }

    fn pictures() -> [Picture; 2] {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pictures");
        ["board.png", "post.png"].map(|name| {
            let file = fs::read(folder.join(name)).unwrap();
            Picture::read(file).unwrap()
        })
    }

    /// A text with both pictures after `start` words, and the same with words in their place.
    fn chats(start: usize) -> [Vec<u32>; 2] {
        let filler: Vec<u32> = (0..600).map(|i| (i * 7 + i / 5) % 13).collect();
        let chat = |board: &[u32], post: &[u32]| {
            [&filler[..start], board, &[3], post, &filler[..100]].concat()
        };
        let [board, post] = pictures();
        [
            chat(board.numbers(), post.numbers()),
            chat(&[9, 5, 5, 5, 9, 9], &[5, 9, 5]),
        ]
    }

    #[test]
    fn pictures_stand_between_the_words() {
        let (directory, mut model) = seeing_model("pictures");
        // The end of a tile, or that of a batch, may lie inside a picture. So may the end of
        // the text that the KV cache has.
        for start in [1, 60, 510] {
            let [shown, words] = chats(start);
            for cached in [0, start + 2, start + 8] {
                let mut read = |text: &[u32], pictures: Vec<Picture>| {
                    let mut state = model.start().unwrap();
                    state.show([start, start + 7].into_iter().zip(pictures).collect());
                    state.resume(&scattered(&Vec::from_iter(0..16)), cached);
                    let (last, others) = text[cached..].split_last().unwrap();
                    model.prefill(&mut state, others)?;
                    let logits = model.advance(&mut state, &[*last])?;
                    Ok::<_, ModelError>(Vec::from(logits.values()))
                };
                let expected = read(&words, Vec::new());
                assert!(expected.is_ok());
                let seen = read(&shown, Vec::from(pictures()));
                assert_eq!(seen, expected, "{cached} of {start}");
                let [board, post] = pictures();
                for wrong in [vec![], vec![post, board]] {
                    assert_eq!(read(&shown, wrong), Err(ModelError::InvalidInput));
                }
            }
        }
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn the_cache_knows_pictures_again() {
        let (directory, model) = seeing_model("again");
        let worker = Worker::new(model);
        let run = |ids: &[u32], pictures: Vec<Picture>| {
            let (prompt, reply) = (Prompt { ids, pictures }, Reply::new(&Sampling::GREEDY));
            let cancel = AtomicBool::new(false);
            let result = worker.run_sampled(prompt, 40, &[], reply, &cancel, &mut |_| true);
            let (out, timings) = result.unwrap();
            (timings.cached_prompt_tokens, out.tokens)
        };
        let [shown, words] = chats(100);
        let (_, expected) = run(&words, Vec::new());
        for cached in [64, shown.len() - 1] {
            let (hit, reply) = run(&shown, Vec::from(pictures()));
            assert_eq!((hit, &reply), (cached, &expected));
        }
        fs::remove_dir_all(&directory).unwrap();
    }

    /// Asks a server about both pictures as soon as it says where it listens.
    fn ask(output: ChildStdout, model: &str) -> io::Result<String> {
        let picture = |data: &str| {
            let address = format!(r#"{{"url":"data:image/png;base64,{data}"}}"#);
            format!(r#"{{"type":"image_url","image_url":{address}}}"#)
        };
        let board = picture(include_str!("../../../fixtures/pictures/board.png.base64"));
        let post = picture(include_str!("../../../fixtures/pictures/post.png.base64"));
        let message = format!(r#"{{"role":"user","content":[{board},{post}]}}"#);
        let body = format!(r#"{{"model":"{model}","max_tokens":1,"messages":[{message}]}}"#);
        let mut line = String::new();
        BufReader::new(output).read_line(&mut line)?;
        let mut stream = TcpStream::connect(line.trim_end().rsplit('/').next().unwrap())?;
        let head = "POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json";
        let length = body.len();
        write!(stream, "{head}\r\nContent-Length: {length}\r\n\r\n{body}")?;
        let mut reply = String::new();
        stream.read_to_string(&mut reply)?;
        Ok(reply)
    }

    #[test]
    fn serve_loads_the_encoder_in_the_folder_of_the_model() {
        let directory = tiny_model("serve");
        let serve = || {
            let mut command = Command::new(env!("CARGO_BIN_EXE_breeze"));
            command.arg("serve").arg(&directory);
            command.args(["--listen", "127.0.0.1:0", "--context", "1000"]);
            command.env("BREEZE_MUSE_BACKEND", "metal");
            command.stdout(Stdio::piped()).stderr(Stdio::piped());
            let mut server = command.spawn().unwrap();
            let model = directory.file_name().unwrap().to_str().unwrap();
            let reply = ask(server.stdout.take().unwrap(), model);
            server.kill().unwrap();
            let output = server.wait_with_output().unwrap();
            (reply, String::from_utf8(output.stderr).unwrap())
        };
        fs::write(directory.join("mmproj-tiny.gguf"), "GGUF").unwrap();
        let (reply, error) = serve();
        assert!(reply.is_err());
        assert!(
            error.starts_with("cannot load the file for pictures: "),
            "{error}"
        );
        write_vision(&directory, [vec![0.5; 256], vec![-0.5; 256]]);
        let reply = serve().0.unwrap();
        assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn only_a_folder_with_an_encoder_makes_a_model_see() {
        let directory = tiny_model("blind");
        let mut model = load_muse_gpu(&directory, 100).unwrap().model;
        assert!(!model.load_vision(&directory).unwrap());
        fs::write(directory.join("mmproj-tiny.gguf"), "GGUF").unwrap();
        assert!(model.load_vision(&directory).is_err());
        fs::remove_dir_all(&directory).unwrap();
    }
}
