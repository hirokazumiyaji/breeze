#![cfg(all(feature = "serve", feature = "structured"))]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;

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
fn cached_muse_reports_reuse_and_preserves_streamed_content() {
    use breeze_cli::api::ChatRequest;
    use breeze_cli::muse_gpu::load_muse_gpu_with_cache;
    use breeze_cli::muse_tokenizer::MuseTokenizer;
    use breeze_cli::serve::{ChatBackend, OutputEvent};
    use breeze_cli::tokenizer::TokenId;
    use std::sync::atomic::AtomicBool;

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse");
    let loaded = load_muse_gpu_with_cache(&fixture, 1024, true).unwrap();
    let tokenizer = MuseTokenizer::from_file(&fixture.join("tokenizer.json")).unwrap();
    let mut backend = MuseBackend::new_loaded(loaded.model, loaded.tokenizer, String::from("tiny"));
    let request = ChatRequest {
        model: String::from("tiny"),
        messages: vec![(String::from("user"), "hello".repeat(40))],
        max_tokens: 12,
        stream: true,
        token_limit_field: "max_tokens",
        diagnostics: true,
    };
    let mut first = None;
    for i in 0..2 {
        let mut text = String::new();
        let completion = backend
            .generate(&request, &AtomicBool::new(false), &mut |event| {
                if let OutputEvent::Content(delta) = event {
                    text.push_str(&delta);
                }
                true
            })
            .unwrap();
        let diag = completion.diagnostics.unwrap();
        assert_eq!(completion.usage.prompt_tokens, diag.prompt_ids.len());
        let ids: Vec<_> = diag.output_ids.iter().map(|&id| TokenId::new(id)).collect();
        assert_eq!(text, tokenizer.decode(&ids).unwrap());
        if i == 0 {
            assert_eq!(diag.cached_prompt_tokens, 0);
            first = Some(diag.output_ids);
        } else {
            assert_eq!(diag.cached_prompt_tokens, diag.prompt_ids.len());
            assert_eq!(first.as_ref(), Some(&diag.output_ids));
        }
    }
}
