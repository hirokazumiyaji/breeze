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
