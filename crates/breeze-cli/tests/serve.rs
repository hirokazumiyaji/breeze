#![cfg(all(feature = "serve", feature = "structured"))]

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use breeze_cli::api::{ApiError, parse_chat_request, parse_request};
use breeze_cli::api::{ChatRequest, CompletionDiagnostics, ResponseToolCall, Usage};
use breeze_cli::json::OrderedJson;
use breeze_cli::muse_tools::Function;
use breeze_cli::serve::{
    ChatBackend, Completion, OutputEvent, RunningServer, ServeError, ServeWorker, ServerConfig,
    start,
};
use breeze_cli::sse::collect_sse;

struct MockBackend {
    content: String,
    tool: Option<ResponseToolCall>,
    block: Option<&'static (Mutex<bool>, Condvar)>,
    cancel_observed: Option<&'static AtomicBool>,
    loop_until_cancel: bool,
}

impl MockBackend {
    fn new(content: &str) -> Self {
        Self {
            content: content.to_string(),
            tool: None,
            block: None,
            cancel_observed: None,
            loop_until_cancel: false,
        }
    }
}

impl ChatBackend for MockBackend {
    fn model_id(&self) -> String {
        String::from("test-model")
    }

    fn generate(
        &self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(OutputEvent) -> bool,
    ) -> Result<Completion, ApiError> {
        if let Some(block) = self.block {
            let (lock, condvar) = block;
            let mut released = lock.lock().expect("block lock");
            while !*released && !cancel.load(Ordering::SeqCst) {
                let timeout = condvar
                    .wait_timeout(released, Duration::from_millis(20))
                    .expect("wait");
                released = timeout.0;
            }
            if cancel.load(Ordering::SeqCst) {
                return Err(ApiError::new(499, "cancelled", "cancelled while queued"));
            }
        }
        let last = request
            .messages
            .last()
            .map(|message| message.content.as_str())
            .unwrap_or("");
        if last == "fail500" {
            return Err(ApiError::new(500, "internal_error", "backend failed"));
        }
        if last == "fail503" {
            return Err(ApiError::new(503, "service_unavailable", "pressure"));
        }
        if last == "streamfail" {
            let _ = emit(OutputEvent::Content(String::from("partial")));
            return Err(ApiError::new(500, "internal_error", "mid-stream failure"));
        }
        if last == "reason" {
            assert!(emit(OutputEvent::Reasoning(String::from("plan"))));
        }
        if self.loop_until_cancel {
            for index in 0..1000 {
                if cancel.load(Ordering::SeqCst) {
                    if let Some(flag) = &self.cancel_observed {
                        flag.store(true, Ordering::SeqCst);
                    }
                    return Err(ApiError::new(499, "cancelled", "sink closed"));
                }
                if !emit(OutputEvent::Content(format!("chunk-{index};"))) {
                    if let Some(flag) = &self.cancel_observed {
                        flag.store(true, Ordering::SeqCst);
                    }
                    return Err(ApiError::new(499, "cancelled", "sink closed"));
                }
            }
        } else {
            for character in self.content.chars() {
                if cancel.load(Ordering::SeqCst) {
                    return Err(ApiError::new(499, "cancelled", "sink closed"));
                }
                if !emit(OutputEvent::Content(character.to_string())) {
                    return Err(ApiError::new(499, "cancelled", "sink closed"));
                }
            }
            if let Some(tool) = &self.tool
                && !emit(OutputEvent::ToolCall(ResponseToolCall {
                    id: String::from(tool.id.as_str()),
                    name: String::from(tool.name.as_str()),
                    arguments: String::from(tool.arguments.as_str()),
                }))
            {
                return Err(ApiError::new(499, "cancelled", "sink closed"));
            }
        }
        let completion_tokens = self.content.chars().count() + usize::from(self.tool.is_some());
        let prompt_tokens = request.messages.len();
        Ok(Completion {
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
            finish_reason: if self.tool.is_some() {
                String::from("tool_calls")
            } else if last == "length" {
                String::from("length")
            } else {
                String::from("stop")
            },
            diagnostics: Some(CompletionDiagnostics {
                cached_prompt_tokens: 0,
                prompt_ids: vec![1, 2],
                output_ids: vec![3, 4],
                prefill_ns: 10,
                ttft_ns: Some(20),
                decode_ns: 30,
                total_ns: 60,
            }),
        })
    }
}

fn chat_request(stream: bool, message: &str) -> String {
    let body = format!(
        "{{\"model\":\"test-model\",\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}],\"max_tokens\":32,\"stream\":{}}}",
        message, stream
    );
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    )
}

fn read_response_tcp(address: SocketAddr, request: &str) -> Vec<u8> {
    let mut stream = TcpStream::connect(address).expect("connect tcp");
    stream.write_all(request.as_bytes()).expect("write request");
    let mut response = Vec::new();
    stream.read_to_end(&mut response).expect("read response");
    response
}

fn read_response_uds(path: &PathBuf, request: &str) -> Vec<u8> {
    let mut stream = UnixStream::connect(path).expect("connect uds");
    stream.write_all(request.as_bytes()).expect("write request");
    let mut response = Vec::new();
    stream.read_to_end(&mut response).expect("read response");
    response
}

fn split_response(response: &[u8]) -> (String, Vec<u8>) {
    let text = String::from_utf8(response.to_vec()).expect("response utf8");
    let index = text.find("\r\n\r\n").expect("header end");
    (text[..index].to_string(), response[index + 4..].to_vec())
}

fn status(headers: &str) -> u16 {
    headers
        .split_whitespace()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .expect("status")
}

fn socket_path(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!(
        "breeze-serve-{}-{}-{}.sock",
        std::process::id(),
        name,
        id
    ))
}

#[test]
fn breeze_diagnostics_capture_token_ids_and_phase_timings() {
    let server = start(
        Box::new(MockBackend::new("ok")),
        ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0))),
    )
    .expect("server");
    let address = server.tcp_addr().expect("addr");
    for stream in [false, true] {
        let body = format!(
            "{{\"model\":\"test-model\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"max_tokens\":8,\"stream\":{stream},\"breeze_diagnostics\":true}}"
        );
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let response = read_response_tcp(address, &request);
        let (headers, response_body) = split_response(&response);
        assert_eq!(status(&headers), 200);
        let text = String::from_utf8(response_body).expect("response utf8");
        assert!(
            text.contains("\"breeze_diagnostics\""),
            "stream={stream}: {text}"
        );
        assert!(
            text.contains("\"prompt_ids\":[1,2]"),
            "stream={stream}: {text}"
        );
        assert!(
            text.contains("\"output_ids\":[3,4]"),
            "stream={stream}: {text}"
        );
        assert!(
            text.contains("\"prefill_ns\":10"),
            "stream={stream}: {text}"
        );
        assert!(text.contains("\"ttft_ns\":20"), "stream={stream}: {text}");
        assert!(text.contains("\"decode_ns\":30"), "stream={stream}: {text}");
        assert!(text.contains("\"total_ns\":60"), "stream={stream}: {text}");
    }
    let error = parse_chat_request(
        br#"{"model":"test-model","messages":[{"role":"user","content":"hi"}],"breeze_diagnostics":"yes"}"#,
        "test-model",
    )
    .expect_err("non-boolean diagnostics must fail");
    assert_eq!(error.code, "invalid_request_error");
    assert_eq!(error.param.as_deref(), Some("breeze_diagnostics"));
    server.shutdown();
}

#[test]
fn acceptance_sse_reply_has_one_done_marker() {
    let server = start(
        Box::new(MockBackend::new("hello world")),
        ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0))),
    )
    .expect("server");
    let response = read_response_tcp(server.tcp_addr().expect("addr"), &chat_request(true, "hi"));
    let (headers, body) = split_response(&response);
    assert_eq!(status(&headers), 200);
    let reply = String::from_utf8(body).expect("sse utf8");
    let summary = collect_sse(&reply).expect("sse");
    assert_eq!(summary.done_count, 1);
    assert_eq!(summary.content, "hello world");
    assert_eq!(summary.finish_reason.as_deref(), Some("stop"));
    assert_eq!(summary.usage, Some((1, 11, 12)));
    assert_eq!(summary.errors, 0);
    assert_eq!(server.worker().active(), 0);
    server.shutdown();
}

#[test]
fn reasoning_is_reported_apart_from_the_content() {
    let server = start(
        Box::new(MockBackend::new("ok")),
        ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0))),
    )
    .expect("server");
    let address = server.tcp_addr().expect("addr");
    let reply = |stream, message| {
        let response = read_response_tcp(address, &chat_request(stream, message));
        String::from_utf8(split_response(&response).1).expect("reply utf8")
    };
    let whole = reply(false, "reason");
    assert!(
        whole.contains(r#"{"role":"assistant","content":"ok","reasoning_content":"plan"}"#),
        "{whole}"
    );
    let chunks = reply(true, "reason");
    for delta in [
        r#""delta":{"role":"assistant","reasoning_content":"plan"},"finish_reason":null"#,
        r#""delta":{"content":"o"},"finish_reason":null"#,
    ] {
        assert!(chunks.contains(delta), "{chunks}");
    }
    assert!(!reply(false, "hi").contains("reasoning_content"));
    server.shutdown();
}

#[test]
fn the_responses_api_has_its_own_replies_and_errors() {
    let server = start(
        Box::new(MockBackend::new("ok")),
        ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0))),
    )
    .expect("server");
    let address = server.tcp_addr().expect("addr");
    let reply = |stream: bool, input: &str| {
        let body = format!(r#"{{"model":"any","stream":{stream},"input":{input}}}"#);
        let request = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let (headers, body) = split_response(&read_response_tcp(address, &request));
        (status(&headers), String::from_utf8(body).expect("utf8"))
    };
    let (code, whole) = reply(false, r#""reason""#);
    let output = r#""output":[{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"plan"}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]"#;
    assert!(code == 200 && whole.contains(output), "{code} {whole}");
    let (code, events) = reply(true, r#""reason""#);
    assert_eq!(code, 200);
    assert!(
        events.starts_with("event: response.output_item.added\n"),
        "{events}"
    );
    let (_, end) = events
        .split_once("event: response.completed\n")
        .expect("end");
    assert!(end.contains(output), "{events}");
    let pressure = ApiError::new(503, "service_unavailable", "pressure").render();
    for stream in [false, true] {
        let (code, error) = reply(stream, r#""fail503""#);
        assert_eq!((code, &error), (503, &pressure));
    }
    let (code, error) = reply(true, "[]");
    assert!(
        code == 400 && error.contains(r#""param":"input""#),
        "{error}"
    );
    let (code, events) = reply(true, r#""streamfail""#);
    let (_, end) = events
        .split_once("event: response.failed\n")
        .expect("failure");
    assert!(
        code == 200 && end.contains("mid-stream failure"),
        "{events}"
    );
    server.shutdown();
}

#[test]
fn the_messages_api_has_its_own_replies_and_errors() {
    let server = start(
        Box::new(MockBackend::new("ok")),
        ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0))),
    )
    .expect("server");
    let address = server.tcp_addr().expect("addr");
    let reply = |stream: bool, message: &str| {
        let body = format!(
            r#"{{"model":"any","max_tokens":9,"stream":{stream},"messages":[{{"role":"user","content":"{message}"}}]}}"#
        );
        let request = format!(
            "POST /v1/messages?beta=true HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let (headers, body) = split_response(&read_response_tcp(address, &request));
        (status(&headers), String::from_utf8(body).expect("utf8"))
    };
    let (code, whole) = reply(false, "reason");
    let content = r#""content":[{"type":"thinking","thinking":"plan","signature":""},{"type":"text","text":"ok"}],"stop_reason":"end_turn""#;
    assert!(code == 200 && whole.contains(content), "{code} {whole}");
    let (code, events) = reply(true, "hi");
    assert_eq!(code, 200);
    assert!(events.starts_with("event: message_start\n"), "{events}");
    let end = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    assert!(events.ends_with(end), "{events}");
    let pressure = r#"{"type":"error","error":{"type":"overloaded_error","message":"pressure"}}"#;
    for stream in [false, true] {
        assert_eq!(reply(stream, "fail503"), (503, String::from(pressure)));
    }
    let (code, error) = reply(true, r#""},{"role":"other","content":""#);
    assert!(
        code == 400 && error.contains("messages: role must be"),
        "{error}"
    );
    let (code, events) = reply(true, "streamfail");
    let end = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"mid-stream failure\"}}\n\n";
    assert!(code == 200 && events.ends_with(end), "{code} {events}");
    // Agents send pictures as text.
    assert_eq!(reply(false, &"x".repeat(2 << 20)).0, 200);
    server.shutdown();
}

#[test]
fn clients_may_send_the_reasoning_of_earlier_replies_back() {
    let parse = |message: &str| {
        let body = format!(
            r#"{{"model":"test-model","messages":[{{"role":"user","content":"x"}},{message}]}}"#
        );
        parse_chat_request(body.as_bytes(), "test-model")
    };
    let request = parse(r#"{"role":"assistant","content":"y","reasoning_content":"plan"}"#)
        .expect("assistant reasoning");
    assert_eq!(request.messages[0].reasoning_content, None);
    assert_eq!(
        request.messages[1].reasoning_content.as_deref(),
        Some("plan")
    );
    for message in [
        r#"{"role":"user","content":"y","reasoning_content":"plan"}"#,
        r#"{"role":"assistant","content":"y","reasoning_content":1}"#,
    ] {
        let error = parse(message).expect_err("reject");
        assert_eq!(error.status, 400, "{message}");
        assert_eq!(error.param.as_deref(), Some("messages"), "{message}");
    }
}

#[test]
fn agents_send_text_parts_a_second_system_message_and_hints() {
    let parse = |content: &str| {
        let body = format!(
            r#"{{"model":"test-model","stream":true,"stream_options":{{"include_usage":true}},"prompt_cache_key":"a","messages":[
                {{"role":"system","content":{content}}},
                {{"role":"system","content":"summary"}},
                {{"role":"user","content":"x"}},
                {{"role":"assistant","content":null}}
            ]}}"#
        );
        parse_chat_request(body.as_bytes(), "test-model")
    };
    let request = parse(
        r#"[{"type":"text","text":"be ","cache_control":{"type":"ephemeral"}},{"type":"text","text":"brief"}]"#,
    )
    .expect("agent request");
    let contents: Vec<&str> = request
        .messages
        .iter()
        .map(|message| message.content.as_str())
        .collect();
    assert_eq!(contents, ["be brief", "summary", "x", ""]);
}

#[test]
fn a_question_may_have_pictures_between_its_texts() {
    let parse = |content: &str| {
        let message = format!(r#"{{"role":"user","content":{content}}}"#);
        let body = format!(r#"{{"model":"test-model","messages":[{message}]}}"#);
        parse_chat_request(body.as_bytes(), "test-model")
    };
    let request = parse(
        r#"[
            {"type":"text","text":"a"},
            {"type":"image_url","image_url":{"url":"b","detail":"high"}},
            {"type":"text","text":"c"},
            {"type":"text","text":"d"},
            {"type":"image_url","image_url":{"url":"e"}}
        ]"#,
    );
    let message = request.unwrap().messages.remove(0);
    let pictures = [("b", "cd"), ("e", "")];
    let pictures = pictures.map(|(data, text)| (String::from(data), String::from(text)));
    assert_eq!(
        (message.content.as_str(), message.pictures),
        ("a", Vec::from(pictures))
    );
    assert!(parse(r#"[{"type":"image_url","image_url":{"url":"a"}}]"#).is_ok());
    for part in [r#""image_url","image_url":{}"#, r#""input_audio""#] {
        let content = format!(r#"[{{"type":"text","text":"a"}},{{"type":{part}}}]"#);
        let error = parse(&content).unwrap_err();
        assert_eq!(error.param.as_deref(), Some("messages"));
    }
}

#[test]
fn requests_with_tools_keep_calls_and_results_together() {
    let parse = |fields: &str| {
        let body = format!(
            r#"{{"model":"test-model",{fields},"messages":[
                {{"role":"user","content":"x"}},
                {{"role":"assistant","content":null,"tool_calls":[{{"id":"call_1","type":"function","function":{{"name":"read","arguments":"{{\"path\":\"a\"}}"}}}}]}},
                {{"role":"tool","tool_call_id":"call_1","name":"read","content":""}}
            ]}}"#
        );
        parse_chat_request(body.as_bytes(), "test-model")
    };
    const TOOLS: &str = r#""tools":[
        {"type":"function","function":{"name":"read","description":"Read","parameters":{"type":"object","properties":{"path":{"type":"string"},"a":{}}}}},
        {"type":"function","function":{"name":"now","description":null}}
    ]"#;
    let request = parse(TOOLS).expect("tools");
    let parameters = vec![
        (
            String::from("type"),
            OrderedJson::String(String::from("object")),
        ),
        (
            String::from("properties"),
            OrderedJson::parse(r#"{"path":{"type":"string"},"a":{}}"#).unwrap(),
        ),
    ];
    assert_eq!(
        request.tools,
        [
            Function::new("read", "Read", parameters),
            Function::new("now", "", Vec::new())
        ]
    );
    assert_eq!(request.tool_choice, None);
    assert_eq!(
        request.messages[1].tool_calls,
        [ResponseToolCall {
            id: String::from("call_1"),
            name: String::from("read"),
            arguments: String::from(r#"{"path":"a"}"#),
        }]
    );
    assert_eq!(request.messages[2].tool_call_id.as_deref(), Some("call_1"));

    let choose = |choice: &str| parse(&format!(r#"{TOOLS},"tool_choice":{choice}"#));
    assert_eq!(choose(r#""auto""#).unwrap().tools.len(), 2);
    assert_eq!(choose(r#""none""#).unwrap().tools, []);
    let named = choose(r#"{"type":"function","function":{"name":"now"}}"#).unwrap();
    assert_eq!(named.tool_choice.as_deref(), Some("now"));
    for choice in [
        r#""required""#,
        r#"{"type":"function","function":{"name":"other"}}"#,
    ] {
        let error = choose(choice).expect_err(choice);
        assert_eq!(error.param.as_deref(), Some("tool_choice"), "{choice}");
    }
    let error = parse(r#""tools":[{"type":"function"}]"#).expect_err("reject");
    assert_eq!(error.param.as_deref(), Some("tools"));
}

#[test]
fn tcp_and_uds_share_transcript_and_private_socket() {
    let path = socket_path("parity");
    let server = start(
        Box::new(MockBackend {
            content: String::from("日本語🎉"),
            tool: Some(ResponseToolCall {
                id: String::from("call-1"),
                name: String::from("read"),
                arguments: String::from("{\"zip\":\"007\"}"),
            }),
            block: None,
            cancel_observed: None,
            loop_until_cancel: false,
        }),
        ServerConfig::both(SocketAddr::from(([127, 0, 0, 1], 0)), path.to_path_buf()),
    )
    .expect("server");
    let mode = fs::symlink_metadata(&path)
        .expect("socket metadata")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);
    let address = server.tcp_addr().expect("addr");

    for request in [chat_request(false, "hi"), chat_request(true, "hi")] {
        let tcp = read_response_tcp(address, &request);
        let uds = read_response_uds(&path, &request);
        let (tcp_headers, tcp_body) = split_response(&tcp);
        let (uds_headers, uds_body) = split_response(&uds);
        assert_eq!(status(&tcp_headers), 200);
        assert_eq!(status(&uds_headers), 200);
        if request.contains("\"stream\":true") {
            let tcp_reply = String::from_utf8(tcp_body).expect("tcp sse");
            let uds_reply = String::from_utf8(uds_body).expect("uds sse");
            let tcp_summary = collect_sse(&tcp_reply).expect("tcp sse parse");
            let uds_summary = collect_sse(&uds_reply).expect("uds sse parse");
            assert_eq!(tcp_summary.done_count, 1);
            assert_eq!(uds_summary.done_count, 1);
            assert_eq!(tcp_summary.content, "日本語🎉");
            assert_eq!(uds_summary.content, "日本語🎉");
            assert_eq!(tcp_summary.tool_calls.len(), 1);
            assert_eq!(uds_summary.tool_calls.len(), 1);
            assert!(tcp_summary.tool_calls[0].2.contains("007"));
            assert_eq!(tcp_summary.tool_calls, uds_summary.tool_calls);
            assert_eq!(tcp_summary.finish_reason, uds_summary.finish_reason);
            assert_eq!(tcp_summary.usage, uds_summary.usage);
            assert_eq!(tcp_reply.matches("\"role\":\"assistant\"").count(), 1);
            assert!(
                tcp_reply
                    .split("\n\n")
                    .next()
                    .expect("first frame")
                    .contains("\"role\":\"assistant\"")
            );
        } else {
            let tcp_text = String::from_utf8(tcp_body).expect("tcp json");
            let uds_text = String::from_utf8(uds_body).expect("uds json");
            let tcp_parsed = breeze_cli::json::JsonValue::parse(&tcp_text).expect("tcp json");
            let uds_parsed = breeze_cli::json::JsonValue::parse(&uds_text).expect("uds json");
            let mut tcp_fields = tcp_parsed.into_object().expect("tcp object");
            let mut uds_fields = uds_parsed.into_object().expect("uds object");
            tcp_fields.remove("id");
            tcp_fields.remove("created");
            uds_fields.remove("id");
            uds_fields.remove("created");
            assert_eq!(tcp_fields, uds_fields);
            assert!(tcp_text.contains("日本語🎉"));
            assert!(tcp_text.contains("\"name\":\"read\""));
            assert!(tcp_text.contains("\"arguments\":\"{\\\"zip\\\":\\\"007\\\"}\""));
            assert!(tcp_text.contains("\"finish_reason\":\"tool_calls\""));
            assert!(tcp_text.contains("\"total_tokens\":"));
        }
    }
    assert_eq!(server.worker().active(), 0);
    server.shutdown();
    assert!(!path.exists());

    let preexisting = socket_path("preexisting");
    fs::write(&preexisting, b"occupied").expect("create preexisting");
    let error = start(
        Box::new(MockBackend::new("x")),
        ServerConfig::uds(preexisting.to_path_buf()),
    );
    assert!(matches!(error, Err(ServeError::SocketExists(_))));
    fs::remove_file(&preexisting).expect("cleanup preexisting");

    let owned = socket_path("owned");
    let server = start(
        Box::new(MockBackend::new("x")),
        ServerConfig::uds(owned.to_path_buf()),
    )
    .expect("uds server");
    fs::remove_file(&owned).expect("unlink socket");
    fs::write(&owned, b"replacement").expect("replacement file");
    server.shutdown();
    assert_eq!(fs::read(&owned).expect("other file kept"), b"replacement");
    fs::remove_file(&owned).expect("cleanup owned");
}

#[test]
fn split_utf8_request_and_response_are_preserved() {
    let server = start(
        Box::new(MockBackend::new("あいう")),
        ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0))),
    )
    .expect("server");
    let request = chat_request(true, "日本語");
    let bytes = request.as_bytes();
    let split = request.find("日本語").expect("utf8 in request") + 1;
    let mut stream = TcpStream::connect(server.tcp_addr().expect("addr")).expect("connect");
    stream.write_all(&bytes[..split]).expect("first half");
    thread::sleep(Duration::from_millis(20));
    stream.write_all(&bytes[split..]).expect("second half");
    let mut response = Vec::new();
    stream.read_to_end(&mut response).expect("read");
    let (headers, body) = split_response(&response);
    assert_eq!(status(&headers), 200);
    let summary = collect_sse(&String::from_utf8(body).expect("body")).expect("sse");
    assert_eq!(summary.content, "あいう");
    assert_eq!(summary.done_count, 1);
    server.shutdown();
}

#[test]
fn http_parser_rejects_ambiguous_framing_and_limits() {
    let conflicting = b"POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nx";
    assert_eq!(
        parse_request(conflicting).err().map(|e| e.status),
        Some(400)
    );
    let chunked = b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
    assert_eq!(parse_request(chunked).err().map(|e| e.status), Some(400));
    let ambiguous = b"POST / HTTP/1.1\r\nContent-Length: 1\r\nTransfer-Encoding: identity\r\n\r\nx";
    assert_eq!(parse_request(ambiguous).err().map(|e| e.status), Some(400));
    let too_large = b"POST / HTTP/1.1\r\nContent-Length: 33554433\r\n\r\n";
    assert_eq!(parse_request(too_large).err().map(|e| e.status), Some(413));
    let signed = b"POST / HTTP/1.1\r\nContent-Length: +5\r\n\r\nhello";
    assert_eq!(parse_request(signed).err().map(|e| e.status), Some(400));
    let spaced_name = b"POST / HTTP/1.1\r\nContent-Length : 5\r\n\r\nhello";
    assert_eq!(
        parse_request(spaced_name).err().map(|e| e.status),
        Some(400)
    );
    let server = start(
        Box::new(MockBackend::new("ok")),
        ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0))),
    )
    .expect("server");
    let origin_addr = || server.tcp_addr().expect("addr");
    let origin = "POST /v1/chat/completions HTTP/1.1\r\nOrigin: http://evil\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}";
    assert_eq!(
        status(&split_response(&read_response_tcp(origin_addr(), origin)).0),
        400
    );
    let bad_host = "GET /health HTTP/1.1\r\nHost: evil.example\r\n\r\n";
    assert_eq!(
        status(&split_response(&read_response_tcp(origin_addr(), bad_host)).0),
        400
    );
    let good_host = "GET /health HTTP/1.1\r\nHost: [::1]:8080\r\n\r\n";
    assert_eq!(
        status(&split_response(&read_response_tcp(origin_addr(), good_host)).0),
        200
    );
    let wrong_type = "POST /v1/chat/completions HTTP/1.1\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}";
    assert_eq!(
        status(&split_response(&read_response_tcp(origin_addr(), wrong_type)).0),
        400
    );
    let huge_header = vec![b'a'; 20 * 1024];
    assert_eq!(
        parse_request(&huge_header).err().map(|e| e.status),
        Some(413)
    );
    server.shutdown();
}

#[test]
fn error_status_mapping_and_post_header_failure() {
    let server = start(
        Box::new(MockBackend::new("ok")),
        ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0))),
    )
    .expect("server");
    let address = server.tcp_addr().expect("addr");

    let bad_json = "POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 1\r\n\r\n{";
    let bad_response = split_response(&read_response_tcp(address, bad_json));
    assert_eq!(status(&bad_response.0), 400);
    assert!(String::from_utf8_lossy(&bad_response.1).contains("invalid JSON"));
    let body = "{\"model\":\"other\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}";
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    assert_eq!(
        status(&split_response(&read_response_tcp(address, &request)).0),
        404
    );
    let too_large = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 33554433\r\n\r\n";
    assert_eq!(
        status(&split_response(&read_response_tcp(address, too_large)).0),
        413
    );
    let missing = "GET /missing HTTP/1.1\r\n\r\n";
    assert_eq!(
        status(&split_response(&read_response_tcp(address, missing)).0),
        404
    );
    let length_response = read_response_tcp(address, &chat_request(false, "length"));
    let (_, length_body) = split_response(&length_response);
    assert!(
        String::from_utf8(length_body)
            .expect("length")
            .contains("\"finish_reason\":\"length\"")
    );
    let health = "GET /health HTTP/1.1\r\n\r\n";
    let (headers, body) = split_response(&read_response_tcp(address, health));
    assert_eq!(status(&headers), 200);
    assert_eq!(
        String::from_utf8(body).expect("health"),
        "{\"status\":\"ok\"}"
    );
    let models = "GET /v1/models HTTP/1.1\r\n\r\n";
    let (_, body) = split_response(&read_response_tcp(address, models));
    assert!(
        String::from_utf8(body)
            .expect("models")
            .contains("\"id\":\"test-model\"")
    );

    for (stream, question, code) in [
        (false, "fail500", 500),
        (false, "fail503", 503),
        (true, "fail503", 503),
    ] {
        let response = read_response_tcp(address, &chat_request(stream, question));
        assert_eq!(status(&split_response(&response).0), code);
    }
    let response = read_response_tcp(address, &chat_request(true, "streamfail"));
    let (headers, body) = split_response(&response);
    assert_eq!(status(&headers), 200);
    let reply = String::from_utf8(body).expect("stream error body");
    let summary = collect_sse(&reply).expect("sse error");
    assert_eq!(summary.errors, 1);
    assert_eq!(summary.done_count, 0);
    assert!(summary.finish_reason.is_none());
    assert_eq!(summary.content, "partial");
    server.shutdown();
}

#[test]
fn full_queue_returns_429_and_cancel_releases_worker() {
    let gate: &'static (Mutex<bool>, Condvar) =
        Box::leak(Box::new((Mutex::new(false), Condvar::new())));
    let server = start(
        Box::new(MockBackend {
            content: String::from("ok"),
            tool: None,
            block: Some(gate),
            cancel_observed: None,
            loop_until_cancel: false,
        }),
        ServerConfig {
            bind: Some(SocketAddr::from(([127, 0, 0, 1], 0))),
            uds: None,
            max_queue: 0,
        },
    )
    .expect("server");
    let address = server.tcp_addr().expect("addr");
    let request = chat_request(false, "hi");
    let first = thread::spawn(move || read_response_tcp(address, &request));
    let deadline = Instant::now() + Duration::from_secs(5);
    while server.worker().active() == 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(server.worker().active(), 1);
    let busy = read_response_tcp(address, &chat_request(false, "hi"));
    assert_eq!(status(&split_response(&busy).0), 429);
    let busy_stream = read_response_tcp(address, &chat_request(true, "hi"));
    assert_eq!(status(&split_response(&busy_stream).0), 429);
    assert!(
        String::from_utf8_lossy(&split_response(&busy_stream).1).contains("rate_limit_exceeded")
    );
    {
        let (lock, condvar) = gate;
        let mut released = lock.lock().expect("gate");
        *released = true;
        condvar.notify_all();
    }
    let response = first.join().expect("first client");
    assert_eq!(status(&split_response(&response).0), 200);
    assert_eq!(server.worker().active(), 0);

    let cancel_observed: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
    let worker = ServeWorker::with_queue(
        Box::new(MockBackend {
            content: String::from("x"),
            tool: None,
            block: None,
            cancel_observed: Some(cancel_observed),
            loop_until_cancel: true,
        }),
        2,
    );
    let cancel = AtomicBool::new(false);
    let request = ChatRequest {
        model: String::from("test-model"),
        messages: Vec::new(),
        max_tokens: Some(8),
        stream: true,
        token_limit_field: "max_tokens",
        may_fill_context: false,
        may_miss_pictures: false,
        temperature: None,
        top_p: None,
        reasoning_effort: None,
        tools: Vec::new(),
        later_tools: Vec::new(),
        tool_choice: None,
        summary: false,
        parallel_tool_calls: true,
        diagnostics: false,
    };
    let result = worker.run(&request, &cancel, &mut |_event| {
        cancel.store(true, Ordering::SeqCst);
        false
    });
    assert!(result.is_err());
    assert!(cancel_observed.load(Ordering::SeqCst));
    assert_eq!(worker.active(), 0);
    server.shutdown();
}

fn blocked_server(gate: &'static (Mutex<bool>, Condvar), config: ServerConfig) -> RunningServer {
    let backend = MockBackend {
        block: Some(gate),
        ..MockBackend::new("ok")
    };
    start(Box::new(backend), config).expect("server")
}

fn wait_for_active(server: &RunningServer, wanted: usize) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while server.worker().active() != wanted && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(server.worker().active(), wanted);
}

#[test]
fn a_client_that_leaves_ends_a_request_that_has_nothing_to_send() {
    let gate = Box::leak(Box::new((Mutex::new(false), Condvar::new())));
    let path = socket_path("leave");
    let address = SocketAddr::from(([127, 0, 0, 1], 0));
    let server = blocked_server(gate, ServerConfig::both(address, path.to_path_buf()));
    let leave = |mut client: Box<dyn Write>, stream| {
        let request = chat_request(stream, "hi");
        client.write_all(request.as_bytes()).expect("write request");
        wait_for_active(&server, 1);
        drop(client);
        wait_for_active(&server, 0);
    };
    let address = server.tcp_addr().expect("addr");
    for stream in [true, false] {
        leave(Box::new(TcpStream::connect(address).expect("tcp")), stream);
        leave(Box::new(UnixStream::connect(&path).expect("uds")), stream);
    }
    server.shutdown();
}

#[test]
fn a_client_may_send_more_than_its_request() {
    let gate = Box::leak(Box::new((Mutex::new(false), Condvar::new())));
    let address = SocketAddr::from(([127, 0, 0, 1], 0));
    let server = blocked_server(gate, ServerConfig::tcp(address));
    let mut client = TcpStream::connect(server.tcp_addr().expect("addr")).expect("connect");
    let request = chat_request(false, "hi");
    client.write_all(request.as_bytes()).expect("write request");
    wait_for_active(&server, 1);
    client.write_all(b"\r\n").expect("write more");
    thread::sleep(Duration::from_millis(50));
    *gate.0.lock().expect("gate") = true;
    let mut response = Vec::new();
    client.read_to_end(&mut response).expect("read response");
    assert_eq!(status(&split_response(&response).0), 200);
    server.shutdown();
}

/// Answers a request only while another one is there.
struct PairingBackend(Mutex<usize>, Condvar);

impl ChatBackend for PairingBackend {
    fn model_id(&self) -> String {
        String::from("test-model")
    }

    fn generate(
        &self,
        request: &ChatRequest,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(OutputEvent) -> bool,
    ) -> Result<Completion, ApiError> {
        let mut requests = self.0.lock().expect("requests");
        *requests += 1;
        self.1.notify_all();
        let limit = Duration::from_secs(5);
        let (requests, waited) = self
            .1
            .wait_timeout_while(requests, limit, |requests| *requests < 2)
            .expect("requests");
        drop(requests);
        if waited.timed_out() {
            return Err(ApiError::new(500, "internal_error", "still alone"));
        }
        MockBackend::new("ok").generate(request, cancel, emit)
    }
}

#[test]
fn requests_run_at_the_same_time() {
    let config = ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0)));
    let backend = PairingBackend(Mutex::new(0), Condvar::new());
    let server = start(Box::new(backend), config).expect("server");
    let address = server.tcp_addr().expect("addr");
    let clients = [true, false].map(|stream| {
        thread::spawn(move || read_response_tcp(address, &chat_request(stream, "hi")))
    });
    for client in clients {
        let response = client.join().expect("client");
        assert_eq!(status(&split_response(&response).0), 200);
    }
    server.shutdown();
}

/// Counts how often the server uses its memory.
struct RestingBackend(&'static AtomicUsize);

impl ChatBackend for RestingBackend {
    fn model_id(&self) -> String {
        String::from("test-model")
    }

    fn touch(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }

    fn generate(
        &self,
        _: &ChatRequest,
        _: &AtomicBool,
        _: &mut dyn FnMut(OutputEvent) -> bool,
    ) -> Result<Completion, ApiError> {
        unreachable!()
    }
}

#[test]
fn a_server_without_requests_keeps_its_model_ready() {
    let touches = Box::leak(Box::new(AtomicUsize::new(0)));
    let config = ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0)));
    let server = start(Box::new(RestingBackend(touches)), config).expect("server");
    let worker = server.worker();
    thread::spawn(|| worker.keep_ready());
    let started = Instant::now();
    while touches.load(Ordering::SeqCst) < 2 {
        // macOS takes the memory away after a second.
        assert!(started.elapsed() < Duration::from_secs(1));
        thread::sleep(Duration::from_millis(5));
    }
    server.shutdown();
}

struct PanickingBackend;

impl ChatBackend for PanickingBackend {
    fn model_id(&self) -> String {
        String::from("test-model")
    }

    fn generate(
        &self,
        _: &ChatRequest,
        _: &AtomicBool,
        _: &mut dyn FnMut(OutputEvent) -> bool,
    ) -> Result<Completion, ApiError> {
        panic!("backend panicked")
    }
}

#[test]
fn a_panic_of_the_backend_closes_the_connection() {
    let config = ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0)));
    let server = start(Box::new(PanickingBackend), config).expect("server");
    let mut client = TcpStream::connect(server.tcp_addr().expect("addr")).expect("connect");
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("timeout");
    let request = chat_request(false, "hi");
    client.write_all(request.as_bytes()).expect("write request");
    let mut response = Vec::new();
    client.read_to_end(&mut response).expect("end of stream");
    assert!(response.is_empty());
    // Nobody knows in which state the model is.
    let health = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
    for (request, code) in [(health, 503), (&request, 500)] {
        let response = read_response_tcp(server.tcp_addr().expect("addr"), request);
        assert_eq!(status(&split_response(&response).0), code);
    }
    server.shutdown();
}

#[test]
fn shutdown_drains_active_and_rejects_new_admission() {
    let gate: &'static (Mutex<bool>, Condvar) =
        Box::leak(Box::new((Mutex::new(false), Condvar::new())));
    let server = start(
        Box::new(MockBackend {
            content: String::from("ok"),
            tool: None,
            block: Some(gate),
            cancel_observed: None,
            loop_until_cancel: false,
        }),
        ServerConfig::tcp(SocketAddr::from(([127, 0, 0, 1], 0))),
    )
    .expect("server");
    let address = server.tcp_addr().expect("addr");
    let worker = server.worker();
    let request = chat_request(false, "hi");
    let client = thread::spawn(move || read_response_tcp(address, &request));
    let deadline = Instant::now() + Duration::from_secs(5);
    while worker.active() == 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(worker.active(), 1);
    let shutdown = thread::spawn(move || server.shutdown());
    thread::sleep(Duration::from_millis(50));
    assert!(!shutdown.is_finished());
    {
        let (lock, condvar) = gate;
        let mut released = lock.lock().expect("gate");
        *released = true;
        condvar.notify_all();
    }
    let response = client.join().expect("client");
    assert_eq!(status(&split_response(&response).0), 200);
    shutdown.join().expect("shutdown thread");
    assert_eq!(worker.active(), 0);
    let error = worker.admit().err().expect("shutdown rejects admission");
    assert_eq!(error.status, 503);
}

#[test]
fn stale_socket_is_reused_and_live_socket_is_refused() {
    let path = socket_path("stale");
    drop(std::os::unix::net::UnixListener::bind(&path).expect("bind stale"));
    // A process that another test starts can hold the listener for a moment.
    while UnixStream::connect(&path).is_ok() {
        thread::sleep(Duration::from_millis(1));
    }
    let target = path.with_extension("target");
    fs::write(&target, b"x").expect("target file");
    let link = path.with_extension("link");
    std::os::unix::fs::symlink(&target, &link).expect("symlink");
    assert!(matches!(
        start(
            Box::new(MockBackend::new("ok")),
            ServerConfig::uds(link.to_path_buf())
        ),
        Err(ServeError::SocketExists(_))
    ));
    fs::remove_file(&link).expect("remove symlink");
    fs::remove_file(&target).expect("remove target");
    let server = start(
        Box::new(MockBackend::new("ok")),
        ServerConfig::uds(path.to_path_buf()),
    )
    .expect("stale socket reused");
    let error = start(
        Box::new(MockBackend::new("ok")),
        ServerConfig::uds(path.to_path_buf()),
    );
    assert!(matches!(error, Err(ServeError::SocketExists(_))));
    server.shutdown();
    assert!(!path.exists());
}

#[test]
fn validation_edges_and_overlong_socket_path() {
    let valid = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}";
    assert!(parse_chat_request(valid.as_bytes(), "test-model").is_ok());
    for body in [
        "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":null}]}",
        "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"system\",\"content\":\"y\"}]}",
        "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"\"}]}",
        "{\"model\":\"test-model\",\"messages\":[{\"role\":\"system\",\"content\":\"s\"}]}",
    ] {
        let error = parse_chat_request(body.as_bytes(), "test-model").expect_err("reject");
        assert_eq!(error.status, 400, "{body}");
        assert_eq!(error.param.as_deref(), Some("messages"), "{body}");
    }
    for (body, param) in [
        (
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":2.1}",
            "temperature",
        ),
        (
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":\"1\"}",
            "temperature",
        ),
        (
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"top_p\":-0.1}",
            "top_p",
        ),
        (
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"n\":2}",
            "n",
        ),
        (
            "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":1}",
            "reasoning_effort",
        ),
    ] {
        let error = parse_chat_request(body.as_bytes(), "test-model").expect_err("reject");
        assert_eq!(error.status, 400, "{body}");
        assert_eq!(error.param.as_deref(), Some(param), "{body}");
    }
    let limit = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_completion_tokens\":0}";
    let error = parse_chat_request(limit.as_bytes(), "test-model").expect_err("limit");
    assert_eq!(error.param.as_deref(), Some("max_completion_tokens"));
    let trailing = b"GET /health HTTP/1.1 junk\r\n\r\n";
    assert_eq!(
        parse_request(trailing).err().map(|error| error.status),
        Some(400)
    );
    let binary = env!("CARGO_BIN_EXE_breeze");
    let bad = Command::new(binary)
        .args(["serve", "model", "--uds", "/tmp/"])
        .output()
        .expect("run bad uds");
    assert_eq!(bad.status.code(), Some(2));
    let busy = std::net::TcpListener::bind("127.0.0.1:0").expect("busy port");
    let busy_address = busy.local_addr().expect("busy addr").to_string();
    let bad_after_bind = Command::new(binary)
        .args([
            "serve",
            "model",
            "--listen",
            &busy_address,
            "--uds",
            "/tmp/",
        ])
        .output()
        .expect("run bad uds with busy port");
    assert_eq!(bad_after_bind.status.code(), Some(2));
    let existing = std::env::temp_dir().join(format!("bz-serve-existing-{}", std::process::id()));
    fs::write(&existing, b"x").expect("existing file");
    let occupied = Command::new(binary)
        .args([
            "serve",
            "model",
            "--uds",
            existing.to_string_lossy().as_ref(),
        ])
        .output()
        .expect("run occupied uds");
    assert_eq!(occupied.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&occupied.stderr).contains("socket path exists"));
    assert_eq!(fs::read(&existing).expect("existing kept"), b"x");
    let _ = fs::remove_file(&existing);
    let overlong = std::env::temp_dir().join("x".repeat(200));
    let result = start(
        Box::new(MockBackend::new("ok")),
        ServerConfig::uds(overlong),
    );
    assert!(matches!(result, Err(ServeError::InvalidConfiguration(_))));
    let long_parent = std::path::Path::new("/tmp").join("p".repeat(96)).join("s");
    let parent_error = start(
        Box::new(MockBackend::new("ok")),
        ServerConfig::uds(long_parent),
    );
    match parent_error {
        Err(ServeError::InvalidConfiguration(message)) => {
            assert!(
                message.contains("parent directory is too long"),
                "{message}"
            );
        }
        _ => panic!("expected parent directory error"),
    }
    for bad in ["/tmp/", "/tmp/x/", "/tmp/x/.", "/tmp/x/.."] {
        let error = start(
            Box::new(MockBackend::new("ok")),
            ServerConfig::uds(PathBuf::from(bad)),
        );
        assert!(
            matches!(error, Err(ServeError::InvalidConfiguration(_))),
            "{bad}"
        );
    }
    let default_call = parse_chat_request(
        br#"{"model":"test-model","messages":[{"role":"user","content":"x"}]}"#,
        "test-model",
    )
    .expect("default");
    assert_eq!(default_call.token_limit_field, "max_tokens");
    let completion_call = parse_chat_request(
        br#"{"model":"test-model","messages":[{"role":"user","content":"x"}],"max_completion_tokens":4}"#,
        "test-model",
    )
    .expect("completion");
    assert_eq!(completion_call.token_limit_field, "max_completion_tokens");
    let direct = parse_chat_request(
        br#"{"model":"test-model","messages":[{"role":"user","content":"x"}],"max_tokens":4}"#,
        "test-model",
    )
    .expect("direct");
    assert_eq!(direct.token_limit_field, "max_tokens");
    let both = parse_chat_request(
        br#"{"model":"test-model","messages":[{"role":"user","content":"x"}],"max_tokens":4,"max_completion_tokens":4}"#,
        "test-model",
    );
    assert!(both.is_err());
    let dir = std::env::temp_dir().join(format!("bz-model-{}", std::process::id()));
    fs::create_dir_all(&dir).expect("model dir");
    let link = std::env::temp_dir().join(format!("bz-model-link-{}", std::process::id()));
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&dir, &link).expect("model link");
    assert_eq!(
        breeze_cli::serve::model_id_for_path(&link),
        link.file_name().expect("link name").to_string_lossy()
    );
    assert_eq!(
        breeze_cli::serve::model_id_for_path(std::path::Path::new(".")),
        fs::canonicalize(".")
            .expect("cwd")
            .file_name()
            .expect("cwd name")
            .to_string_lossy()
    );
    let _ = std::fs::remove_file(&link);
    let _ = fs::remove_dir(&dir);
    let idle = breeze_cli::run::parse_run_arguments(&[String::from("--idle-evict")]);
    assert!(matches!(idle, breeze_cli::run::RunParse::Error(_)));
}
