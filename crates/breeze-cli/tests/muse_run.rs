use std::io::Cursor;
use std::path::Path;

use breeze_cli::run::run_command;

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
    assert!(!stdout.is_empty());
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
    assert!(!stdout.is_empty());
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
    assert!(!stdout.is_empty());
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
fn muse_run_flushes_content_before_the_final_newline() {
    #[derive(Default)]
    struct Output {
        bytes: Vec<u8>,
        flushes: Vec<usize>,
    }
    impl std::io::Write for Output {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes.push(self.bytes.len());
            Ok(())
        }
    }
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let arguments = [
        fixture.display().to_string(),
        String::from("--prompt"),
        String::from("hello"),
        String::from("--max-tokens"),
        String::from("4"),
    ];
    let mut stdout = Output::default();
    let mut stderr = Vec::new();
    let code = run_command(&arguments, &mut Cursor::new(b""), &mut stdout, &mut stderr);
    assert_eq!(code, 0, "{}", String::from_utf8_lossy(&stderr));
    assert_eq!(stdout.bytes.last(), Some(&b'\n'));
    assert!(
        stdout
            .flushes
            .iter()
            .any(|&n| n > 0 && n + 1 < stdout.bytes.len())
    );
}
