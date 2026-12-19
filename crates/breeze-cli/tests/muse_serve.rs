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
    assert!(text.contains("\"output_ids\""), "{text}");
    assert!(text.contains("\"finish_reason\":\"length\""), "{text}");
    assert!(text.contains("data: [DONE]"), "{text}");
    server.shutdown();
}
