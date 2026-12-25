use std::io::Cursor;
use std::path::Path;

use breeze_cli::muse_gguf::recommended_sampling;
use breeze_cli::run::run_command;
use breeze_cli::sampling::Sampling;

#[test]
fn breeze_run_loads_tiny_muse_model_and_generates() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let model = fixture.to_str().expect("fixture path");
    let arguments = vec![
        model.to_string(),
        String::from("--prompt"),
        String::from("hello"),
        String::from("--max-tokens"),
        String::from("1"),
    ];
    let mut stdin = Cursor::new(Vec::new());
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = run_command(&arguments, &mut stdin, &mut stdout, &mut stderr);
    assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&stderr));
    assert!(String::from_utf8_lossy(&stderr).contains("--max-tokens 1 ended the reply"));
}

#[test]
fn breeze_run_rejects_invalid_muse_prompt() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let model = fixture.to_str().expect("fixture path");
    let arguments = vec![
        model.to_string(),
        String::from("--prompt"),
        String::from(""),
    ];
    let mut stdin = Cursor::new(Vec::new());
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = run_command(&arguments, &mut stdin, &mut stdout, &mut stderr);
    assert_eq!(code, 2);
    assert!(String::from_utf8_lossy(&stderr).contains("prompt must not be empty"));
}

#[test]
fn breeze_run_loads_tiny_int4_muse_model() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse_int4");
    let model = fixture.to_str().expect("fixture path");
    let arguments = vec![
        model.to_string(),
        String::from("--prompt"),
        String::from("hello"),
        String::from("--max-tokens"),
        String::from("1"),
    ];
    let mut stdin = Cursor::new(Vec::new());
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = run_command(&arguments, &mut stdin, &mut stdout, &mut stderr);
    assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&stderr));
    assert!(String::from_utf8_lossy(&stderr).contains("--max-tokens 1 ended the reply"));
}

#[test]
fn breeze_run_loads_tiny_gguf_muse_model() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse_gguf");
    let model = fixture.to_str().expect("fixture path");
    let arguments = vec![
        model.to_string(),
        String::from("--prompt"),
        String::from("hello"),
        String::from("--max-tokens"),
        String::from("1"),
    ];
    let mut stdin = Cursor::new(Vec::new());
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = run_command(&arguments, &mut stdin, &mut stdout, &mut stderr);
    assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&stderr));
    assert!(String::from_utf8_lossy(&stderr).contains("--max-tokens 1 ended the reply"));
}

#[test]
fn gguf_restores_unit_offsets_and_rotary_pairs() {
    use breeze_cli::muse_backend::load_muse_parts;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let gguf = load_muse_parts(&fixtures.join("muse_gguf")).unwrap();
    let dense = load_muse_parts(&fixtures.join("muse")).unwrap();
    let hidden = dense.config.hidden_size();
    for (got, want) in gguf.weights.layers.iter().zip(&dense.weights.layers) {
        for (a, b) in [
            (&got.input_layernorm, &want.input_layernorm),
            (
                &got.post_attention_layernorm,
                &want.post_attention_layernorm,
            ),
            (
                &got.pre_feedforward_layernorm,
                &want.pre_feedforward_layernorm,
            ),
            (
                &got.post_feedforward_layernorm,
                &want.post_feedforward_layernorm,
            ),
        ] {
            for (v, w) in a.iter().zip(b) {
                assert!((v - w).abs() < 0.0005, "{v} vs {w}");
            }
        }
        for (a, b) in [(&got.q_proj, &want.q_proj), (&got.k_proj, &want.k_proj)] {
            for i in 0..a.rows(hidden).unwrap() {
                let actual = a.row(i, hidden).unwrap();
                let expected = b.row(i, hidden).unwrap();
                for (v, w) in actual.iter().zip(expected) {
                    assert!((v - w).abs() < 0.0005, "{v} vs {w}");
                }
            }
        }
    }
}

#[test]
fn reasoning_effort_is_checked_before_a_model_loads() {
    use breeze_cli::muse_tokenizer::ReasoningEffort;
    use breeze_cli::run::{RunParse, parse_run_arguments};
    let parse = |options: &[&str]| {
        let mut args = vec![String::from("model")];
        args.extend(options.iter().map(|option| String::from(*option)));
        parse_run_arguments(&args)
    };
    assert!(matches!(parse(&[]), RunParse::Run(run) if run.reasoning_effort.is_none()));
    assert!(matches!(
        parse(&["--reasoning-effort", "low"]),
        RunParse::Run(run) if run.reasoning_effort == Some(ReasoningEffort::Low)
    ));
    for options in [
        &["--reasoning-effort"][..],
        &["--reasoning-effort", "max"],
        &["--reasoning-effort", "low", "--reasoning-effort", "low"],
    ] {
        assert!(matches!(parse(options), RunParse::Error(_)), "{options:?}");
    }
}

#[test]
fn prompt_cache_requires_an_explicit_flag() {
    use breeze_cli::run::{RunParse, parse_run_arguments};
    let mut args = vec![String::from("model")];
    assert!(matches!(parse_run_arguments(&args), RunParse::Run(run) if !run.prefix_cache));
    args.push(String::from("--prefix-cache"));
    assert!(matches!(parse_run_arguments(&args), RunParse::Run(run) if run.prefix_cache));
    args.push(String::from("--prefix-cache"));
    assert!(matches!(parse_run_arguments(&args), RunParse::Error(_)));
}

#[test]
fn a_model_file_recommends_how_to_choose_tokens() {
    let directory = std::env::temp_dir().join(format!("breeze-sampling-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let recommended = || {
        let Sampling { temperature, top_p } = recommended_sampling(&directory).unwrap();
        (temperature, top_p)
    };
    let write = |settings: &[(&str, f32)]| {
        let mut file = Vec::from(b"GGUF\x03\0\0\0");
        file.extend(
            [0, settings.len() as u64]
                .iter()
                .flat_map(|n| n.to_le_bytes()),
        );
        for (key, value) in settings {
            file.extend((key.len() as u64).to_le_bytes());
            file.extend(key.as_bytes());
            file.extend(6_u32.to_le_bytes());
            file.extend(value.to_le_bytes());
        }
        file.resize(file.len().next_multiple_of(32), 0);
        std::fs::write(directory.join("model.gguf"), file).unwrap();
    };
    assert_eq!(recommended(), (0.0, 1.0));
    write(&[]);
    assert_eq!(recommended(), (0.0, 1.0));
    write(&[
        ("general.sampling.temp", 0.7),
        ("general.sampling.top_p", 0.9),
    ]);
    assert_eq!(recommended(), (0.7, 0.9));
    std::fs::remove_dir_all(&directory).unwrap();
}
