#![cfg(all(feature = "serve", feature = "structured"))]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::process::Command;

use breeze_cli::muse_backend::load_muse;
use breeze_cli::serve::{MuseBackend, ServerConfig, start};

#[test]
fn breeze_serve_streams_and_diagnoses_tiny_muse_model() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let loaded = load_muse(&fixture).expect("load Muse fixture");
    let server = start(
        Box::new(MuseBackend::new(loaded, String::from("muse-tiny"))),
        ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0))),
    )
    .expect("start server");
    let address = server.tcp_addr().expect("tcp address");
    let body = "{\"model\":\"muse-tiny\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":1,\"stream\":true,\"breeze_diagnostics\":true}";
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let mut stream = TcpStream::connect(address).expect("connect");
    stream.write_all(request.as_bytes()).expect("write");
    let mut response = Vec::new();
    stream.read_to_end(&mut response).expect("read");
    let text = String::from_utf8(response).expect("utf8 response");
    assert!(text.starts_with("HTTP/1.1 200 OK"), "{text}");
    assert!(text.contains("\"breeze_diagnostics\""), "{text}");
    assert!(text.contains("\"prompt_ids\""), "{text}");
    assert!(text.contains("\"cached_prompt_tokens\":0"), "{text}");
    assert!(text.contains("\"output_ids\""), "{text}");
    assert!(text.contains("\"finish_reason\":\"length\""), "{text}");
    assert!(text.contains("data: [DONE]"), "{text}");
    server.shutdown();
}

#[cfg(target_os = "macos")]
#[test]
fn cached_muse_reports_reuse_and_repeats_the_reply() {
    use breeze_cli::api::{ChatRequest, RequestMessage};
    use breeze_cli::muse_gpu::load_muse_gpu_with_cache;
    use breeze_cli::serve::ChatBackend;
    use std::sync::atomic::AtomicBool;

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let loaded = load_muse_gpu_with_cache(&fixture, 1024, true).unwrap();
    let mut backend = MuseBackend::new_loaded(loaded.model, loaded.tokenizer, String::from("tiny"));
    let request = ChatRequest {
        model: String::from("tiny"),
        messages: vec![RequestMessage {
            role: String::from("user"),
            content: "hello".repeat(40),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }],
        max_tokens: Some(12),
        stream: true,
        token_limit_field: "max_tokens",
        reasoning_effort: None,
        tools: Vec::new(),
        tool_choice: None,
        parallel_tool_calls: true,
        diagnostics: true,
    };
    let mut first = None;
    for i in 0..2 {
        let completion = backend
            .generate(&request, &AtomicBool::new(false), &mut |_| true)
            .unwrap();
        let diag = completion.diagnostics.unwrap();
        assert_eq!(completion.usage.prompt_tokens, diag.prompt_ids.len());
        if i == 0 {
            assert_eq!(diag.cached_prompt_tokens, 0);
            first = Some(diag.output_ids);
        } else {
            assert!(diag.prompt_ids.len() - diag.cached_prompt_tokens <= 64);
            assert_eq!(first.as_ref(), Some(&diag.output_ids));
        }
    }
}

#[test]
fn the_disk_cache_needs_a_size_and_the_prefix_cache() {
    for options in [
        &["--disk-cache"][..],
        &["--disk-cache", "much"],
        &["--disk-cache", "4G"],
        &["--disk-cache", "4G", "--disk-cache", "4G", "--prefix-cache"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_breeze"))
            .args(["serve", "model"])
            .args(options)
            .output()
            .unwrap();
        let error = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(2), "{error}");
        assert!(error.starts_with("--disk-cache"), "{error}");
    }
}
