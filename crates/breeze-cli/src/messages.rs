//! The Messages API, which Claude Code uses.

use crate::api::{
    ApiError, ChatRequest, RequestMessage, ResponseToolCall, fields_of, flag, invalid, number,
    positive, read_body, take,
};
use crate::json::{JsonValue, OrderedJson};
use crate::muse_tools::Function;

/// Claude Code knows these words and then sends the texts before the question. There, the
/// cache has them for the next conversations.
const LATER_INSTRUCTIONS: &str = "Unexpected role \"system\". The Messages API accepts a top-level `system` parameter, not \"system\" as an input message role.";

const PARAGRAPH: &str = "\n\n";

/// A part of a message.
enum Block {
    Text(String),
    Thinking(String),
    Call(ResponseToolCall),
    Result { call: String, text: String },
}

fn take_text(object: &mut OrderedJson, name: &str) -> Option<String> {
    match take(object, name) {
        Some(OrderedJson::String(text)) => Some(text),
        _ => None,
    }
}

fn read_block(mut block: OrderedJson) -> Option<Block> {
    let kind = take_text(&mut block, "type")?;
    Some(match kind.as_str() {
        "text" => Block::Text(take_text(&mut block, "text")?),
        "thinking" => Block::Thinking(take_text(&mut block, "thinking")?),
        "tool_use" => {
            let mut arguments = String::new();
            take(&mut block, "input")?.render_json(&mut arguments);
            Block::Call(ResponseToolCall {
                id: take_text(&mut block, "id")?,
                name: take_text(&mut block, "name")?,
                arguments,
            })
        }
        "tool_result" => Block::Result {
            text: match take(&mut block, "content") {
                Some(content) => read_texts(content)?.join(PARAGRAPH),
                None => String::new(),
            },
            call: take_text(&mut block, "tool_use_id")?,
        },
        _ => Block::Text(format!("[{kind} left out: the model reads text only]")),
    })
}

fn read_blocks(content: OrderedJson) -> Option<Vec<Block>> {
    match content {
        OrderedJson::String(text) => Some(vec![Block::Text(text)]),
        OrderedJson::Array(blocks) => blocks.into_iter().map(read_block).collect(),
        _ => None,
    }
}

fn read_texts(content: OrderedJson) -> Option<Vec<String>> {
    let text = |block| match block {
        Block::Text(text) => Some(text),
        _ => None,
    };
    read_blocks(content)?.into_iter().map(text).collect()
}

fn read_message(
    mut message: OrderedJson,
    messages: &mut Vec<RequestMessage>,
) -> Result<(), ApiError> {
    let role = match take_text(&mut message, "role") {
        Some(role) if matches!(role.as_str(), "user" | "assistant") => role,
        Some(role) if role == "system" => return Err(invalid("messages", LATER_INSTRUCTIONS)),
        _ => return Err(invalid("messages", "role must be user or assistant")),
    };
    let blocks = take(&mut message, "content").and_then(read_blocks);
    let blocks = blocks.ok_or_else(|| invalid("messages", "content must be text or blocks"))?;
    let (mut texts, mut thoughts, mut tool_calls) = (Vec::new(), Vec::new(), Vec::new());
    for block in blocks {
        match block {
            Block::Text(text) => texts.push(text),
            Block::Thinking(text) => thoughts.push(text),
            Block::Call(call) => tool_calls.push(call),
            Block::Result { call, text } => messages.push(RequestMessage {
                tool_call_id: Some(call),
                ..RequestMessage::new("tool", text)
            }),
        }
    }
    if role == "assistant" || !texts.is_empty() {
        messages.push(RequestMessage {
            reasoning_content: (!thoughts.is_empty()).then(|| thoughts.join(PARAGRAPH)),
            tool_calls,
            ..RequestMessage::new(role, texts.join(PARAGRAPH))
        });
    }
    Ok(())
}

fn read_tool(mut tool: OrderedJson) -> Option<Function> {
    let Some(OrderedJson::Object(schema)) = take(&mut tool, "input_schema") else {
        return None;
    };
    let name = take_text(&mut tool, "name")?;
    let description = take_text(&mut tool, "description").unwrap_or_default();
    Some(Function::new(name, description, schema))
}

/// Clients also send fields that only concern the original service, and each version of them
/// has others. So unknown fields are no mistake here.
pub fn parse_messages_request(body: &[u8]) -> Result<ChatRequest, ApiError> {
    let mut parsed = read_body(body)?;
    let mut messages = Vec::new();
    if let Some(system) = take(&mut parsed, "system") {
        let texts = read_texts(system);
        let mut texts = texts.ok_or_else(|| invalid("system", "system must be text"))?;
        // Claude Code begins with a header that differs in each conversation. The cache only
        // helps texts that begin in the same way.
        texts.retain(|text| !text.starts_with("x-anthropic-billing-header:"));
        messages.push(RequestMessage::new("system", texts.join(PARAGRAPH)));
    }
    match take(&mut parsed, "messages") {
        Some(OrderedJson::Array(items)) if !items.is_empty() => {
            for item in items {
                read_message(item, &mut messages)?;
            }
        }
        _ => return Err(invalid("messages", "messages are required")),
    }
    let tools = match take(&mut parsed, "tools") {
        None => Some(Vec::new()),
        Some(OrderedJson::Array(tools)) => tools.into_iter().map(read_tool).collect(),
        Some(_) => None,
    };
    let mut tools =
        tools.ok_or_else(|| invalid("tools", "a tool needs a name and an input_schema"))?;
    let fields = fields_of(parsed)?;
    let member = |field: &str, name: &str| fields.get(field)?.as_object()?.get(name);
    let text = |field, name| member(field, name).and_then(JsonValue::as_str);
    let tool_choice = match (text("tool_choice", "type"), text("tool_choice", "name")) {
        (None | Some("auto"), _) => None,
        (Some("none"), _) => {
            tools.clear();
            None
        }
        (Some("tool"), Some(name)) if tools.iter().any(|tool| tool.name() == name) => {
            Some(String::from(name))
        }
        _ => {
            let message = "tool_choice must be auto, none or one of the tools";
            return Err(invalid("tool_choice", message));
        }
    };
    let single = member("tool_choice", "disable_parallel_tool_use");
    // Muse cannot answer without reasoning.
    let effort = match (text("thinking", "type"), text("output_config", "effort")) {
        (Some("adaptive" | "enabled"), Some("max")) => Some("xhigh"),
        (Some("adaptive" | "enabled"), effort) => effort,
        _ => Some("low"),
    };
    let stops = fields.get("stop_sequences").and_then(JsonValue::as_array);
    if stops.is_some_and(|stops| !stops.is_empty()) {
        return Err(invalid("stop_sequences", "stop_sequences are unsupported"));
    }
    let model = fields.get("model").and_then(JsonValue::as_str);
    Ok(ChatRequest {
        model: String::from(model.ok_or_else(|| invalid("model", "missing model"))?),
        messages,
        max_tokens: positive(&fields, "max_tokens")?,
        stream: flag(&fields, "stream", false)?,
        token_limit_field: "max_tokens",
        temperature: number(&fields, "temperature", 1.0)?,
        top_p: number(&fields, "top_p", 1.0)?,
        reasoning_effort: effort.map(String::from),
        tools,
        tool_choice,
        parallel_tool_calls: single != Some(&JsonValue::Bool(true)),
        diagnostics: false,
    })
}

#[cfg(test)]
fn read(messages: &str, fields: &str) -> Result<ChatRequest, ApiError> {
    let body = format!(r#"{{"model":"any","messages":[{messages}]{fields}}}"#);
    parse_messages_request(body.as_bytes())
}

#[cfg(test)]
const QUESTION: &str = r#"{"role":"user","content":"a"}"#;

#[test]
fn calls_and_their_results_are_messages_like_those_of_the_model() {
    let request = read(
        r#"{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":"c","signature":""},
            {"type":"text","text":"d"},
            {"type":"tool_use","id":"1","name":"now","input":{"z":1,"a":["e"]}},
            {"type":"tool_use","id":"2","name":"now","input":{}}
        ]},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"1","content":"f"},
            {"type":"tool_result","tool_use_id":"2","content":[
                {"type":"text","text":"g"},
                {"type":"image","source":{"type":"base64","data":""}}
            ]},
            {"type":"tool_result","tool_use_id":"2"},
            {"type":"text","text":"h"}
        ]}"#,
        "",
    )
    .unwrap();
    let call = |id: &str, arguments: &str| ResponseToolCall {
        id: String::from(id),
        name: String::from("now"),
        arguments: String::from(arguments),
    };
    let result = |id: &str, content: &str| RequestMessage {
        tool_call_id: Some(String::from(id)),
        ..RequestMessage::new("tool", content)
    };
    let expected = [
        RequestMessage::new("user", "a\n\nb"),
        RequestMessage {
            reasoning_content: Some(String::from("c")),
            tool_calls: vec![call("1", r#"{"z": 1, "a": ["e"]}"#), call("2", "{}")],
            ..RequestMessage::new("assistant", "d")
        },
        result("1", "f"),
        result("2", "g\n\n[image left out: the model reads text only]"),
        result("2", ""),
        RequestMessage::new("user", "h"),
    ];
    assert_eq!(request.messages, expected);
}

#[test]
fn a_header_that_changes_does_not_hide_the_instructions_from_the_cache() {
    let blocks = r#","system":[
        {"type":"text","text":"x-anthropic-billing-header: cc_version=1; cch=2;"},
        {"type":"text","text":"b"},
        {"type":"text","text":"c","cache_control":{"type":"ephemeral"}}
    ]"#;
    for (system, expected) in [(blocks, "b\n\nc"), (r#","system":"d""#, "d")] {
        let messages = read(QUESTION, system).unwrap().messages;
        assert_eq!(
            messages,
            [
                RequestMessage::new("system", expected),
                RequestMessage::new("user", "a")
            ]
        );
    }
}

#[test]
fn instructions_after_the_first_message_are_refused_in_words_that_claude_code_knows() {
    let instructions = r#"{"role":"system","content":"b"}"#;
    let error = read(&format!("{QUESTION},{instructions}"), "").unwrap_err();
    assert_eq!(
        (error.status, error.param.as_deref()),
        (400, Some("messages"))
    );
    assert_eq!(
        error.message,
        "Unexpected role \"system\". The Messages API accepts a top-level `system` parameter, not \"system\" as an input message role."
    );
}

#[test]
fn muse_reasons_as_long_as_the_request_wants() {
    for (fields, expected) in [
        ("", Some("low")),
        (r#","output_config":{"effort":"high"}"#, Some("low")),
        (r#","thinking":{"type":"disabled"}"#, Some("low")),
        (r#","thinking":{"type":"adaptive"}"#, None),
        (
            r#","thinking":{"type":"adaptive"},"output_config":{"effort":"high"}"#,
            Some("high"),
        ),
        (
            r#","thinking":{"type":"enabled"},"output_config":{"effort":"max"}"#,
            Some("xhigh"),
        ),
    ] {
        let effort = read(QUESTION, fields).unwrap().reasoning_effort;
        assert_eq!(effort.as_deref(), expected, "{fields}");
    }
}

#[test]
fn tools_and_the_choice_among_them_are_read() {
    let schema = r#"{"type":"object","properties":{"z":{},"a":{}}}"#;
    let tool = format!(r#"{{"name":"now","description":"b","input_schema":{schema}}}"#);
    for (choice, count, chosen, parallel) in [
        ("null", 1, None, true),
        (r#"{"type":"auto"}"#, 1, None, true),
        (
            r#"{"type":"auto","disable_parallel_tool_use":true}"#,
            1,
            None,
            false,
        ),
        (r#"{"type":"none"}"#, 0, None, true),
        (r#"{"type":"tool","name":"now"}"#, 1, Some("now"), true),
    ] {
        let fields = format!(r#","tools":[{tool}],"tool_choice":{choice}"#);
        let request = read(QUESTION, &fields).unwrap();
        let Ok(OrderedJson::Object(schema)) = OrderedJson::parse(schema) else {
            unreachable!();
        };
        let tools = [Function::new("now", "b", schema)];
        assert_eq!(request.tools, tools[..count], "{choice}");
        assert_eq!(request.tool_choice.as_deref(), chosen, "{choice}");
        assert_eq!(request.parallel_tool_calls, parallel, "{choice}");
    }
}

#[test]
fn fields_that_only_concern_the_original_service_are_ignored() {
    let fields = r#","max_tokens":9,"stream":true,"temperature":0.5,"top_p":0.25,
        "metadata":{"user_id":"b"},"context_management":{"edits":[]},"stop_sequences":[]"#;
    let request = read(QUESTION, fields).unwrap();
    assert_eq!(
        (request.model.as_str(), request.max_tokens),
        ("any", Some(9))
    );
    assert!(request.stream && !read(QUESTION, "").unwrap().stream);
    assert_eq!(
        (request.temperature, request.top_p),
        (Some(0.5), Some(0.25))
    );
}

#[test]
fn requests_that_the_model_cannot_follow_are_refused() {
    for (messages, fields, param) in [
        ("", "", "messages"),
        (r#"{"role":"other","content":"a"}"#, "", "messages"),
        (r#"{"role":"user","content":1}"#, "", "messages"),
        (
            r#"{"role":"user","content":[{"text":"a"}]}"#,
            "",
            "messages",
        ),
        (QUESTION, r#","system":1"#, "system"),
        (QUESTION, r#","max_tokens":0"#, "max_tokens"),
        (QUESTION, r#","stream":1"#, "stream"),
        (QUESTION, r#","temperature":2"#, "temperature"),
        (QUESTION, r#","stop_sequences":["b"]"#, "stop_sequences"),
        (
            QUESTION,
            r#","tools":[{"type":"web_search_20250305","name":"web_search"}]"#,
            "tools",
        ),
        (QUESTION, r#","tool_choice":{"type":"any"}"#, "tool_choice"),
        (
            QUESTION,
            r#","tool_choice":{"type":"tool","name":"now"}"#,
            "tool_choice",
        ),
    ] {
        let error = read(messages, fields).unwrap_err();
        assert_eq!(error.status, 400);
        assert_eq!(error.param.as_deref(), Some(param), "{}", error.message);
    }
    assert_eq!(parse_messages_request(b"{").unwrap_err().status, 400);
    assert_eq!(parse_messages_request(b"[]").unwrap_err().status, 400);
}
