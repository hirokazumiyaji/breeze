//! The Responses API, which Codex uses.

use std::mem;

use crate::api::{
    ApiError, ChatRequest, PARAGRAPH, RequestMessage, ResponseToolCall, fields_of, flag, invalid,
    left_out, number, positive, read_body, take, take_text,
};
use crate::json::{JsonValue, OrderedJson};
use crate::muse_tools::Function;

fn read_text(content: OrderedJson) -> Option<String> {
    let parts = match content {
        OrderedJson::String(text) => return Some(text),
        OrderedJson::Array(parts) => parts,
        _ => return None,
    };
    let read = |mut part| {
        let kind = take_text(&mut part, "type")?;
        Some(take_text(&mut part, "text").unwrap_or_else(|| left_out(&kind)))
    };
    let texts: Option<Vec<String>> = parts.into_iter().map(read).collect();
    Some(texts?.join(PARAGRAPH))
}

/// The reply that the next item belongs to. Muse writes all items of a reply as one message.
fn reply(messages: &mut Vec<RequestMessage>) -> &mut RequestMessage {
    let goes_on = messages.last().is_some_and(|last| last.role == "assistant");
    if !goes_on {
        messages.push(RequestMessage::new("assistant", ""));
    }
    let last = messages.len() - 1;
    &mut messages[last]
}

fn append(text: &mut String, more: &str) {
    if !text.is_empty() {
        text.push_str(PARAGRAPH);
    }
    text.push_str(more);
}

fn read_item(mut item: OrderedJson, messages: &mut Vec<RequestMessage>) -> Option<()> {
    let kind = take_text(&mut item, "type");
    match kind.as_deref() {
        None | Some("message") => {
            let role = take_text(&mut item, "role")?;
            let text = read_text(take(&mut item, "content")?)?;
            // The disk keeps the system messages before the question.
            let begins = messages.iter().all(|message| message.role == "system");
            match role.as_str() {
                "assistant" => append(&mut reply(messages).content, &text),
                "developer" if begins => messages.push(RequestMessage::new("system", text)),
                "system" | "developer" | "user" => messages.push(RequestMessage::new(role, text)),
                _ => return None,
            }
        }
        Some("reasoning") => {
            if let Some(text) = take(&mut item, "content").and_then(read_text) {
                let reasoning = &mut reply(messages).reasoning_content;
                append(reasoning.get_or_insert_default(), &text);
            }
        }
        Some("function_call") => {
            let name = take_text(&mut item, "name")?;
            let call = ResponseToolCall {
                id: take_text(&mut item, "call_id")?,
                name: match take_text(&mut item, "namespace") {
                    Some(namespace) => format!("{namespace}.{name}"),
                    None => name,
                },
                arguments: take_text(&mut item, "arguments")?,
            };
            reply(messages).tool_calls.push(call);
        }
        Some("function_call_output") => messages.push(RequestMessage {
            tool_call_id: Some(take_text(&mut item, "call_id")?),
            ..RequestMessage::new("tool", read_text(take(&mut item, "output")?)?)
        }),
        // What the server of another model did, such as a web search.
        _ => {}
    }
    Some(())
}

/// Muse has one list of functions. So the name of a namespace goes before each name in it,
/// and what is said about all of them before the first description.
fn read_tools(
    list: OrderedJson,
    namespace: &str,
    mut about: String,
    tools: &mut Vec<Function>,
) -> Option<()> {
    let OrderedJson::Array(list) = list else {
        return None;
    };
    for mut tool in list {
        let kind = take_text(&mut tool, "type")?;
        let description = take_text(&mut tool, "description").unwrap_or_default();
        match kind.as_str() {
            "function" => {
                append(&mut about, &description);
                let name = format!("{namespace}{}", take_text(&mut tool, "name")?);
                let Some(OrderedJson::Object(schema)) = take(&mut tool, "parameters") else {
                    return None;
                };
                tools.push(Function::new(name, mem::take(&mut about), schema));
            }
            "namespace" => {
                let namespace = take_text(&mut tool, "name")? + ".";
                read_tools(take(&mut tool, "tools")?, &namespace, description, tools)?;
            }
            // The original service runs these itself, such as a web search.
            _ => {}
        }
    }
    Some(())
}

/// Each version of Codex sends other fields. So unknown ones are no mistake here.
pub fn parse_responses_request(body: &[u8]) -> Result<ChatRequest, ApiError> {
    let mut parsed = read_body(body)?;
    let mut messages = Vec::new();
    if let Some(instructions) = take_text(&mut parsed, "instructions") {
        messages.push(RequestMessage::new("system", instructions));
    }
    let incomplete = || invalid("tools", "a tool needs a name and parameters");
    let mut tools = Vec::new();
    if let Some(list) = take(&mut parsed, "tools") {
        read_tools(list, "", String::new(), &mut tools).ok_or_else(incomplete)?;
    }
    let unreadable = || invalid("input", "input must be text or a list of messages");
    match take(&mut parsed, "input") {
        Some(OrderedJson::String(text)) => messages.push(RequestMessage::new("user", text)),
        Some(OrderedJson::Array(items)) if !items.is_empty() => {
            for item in items {
                read_item(item, &mut messages).ok_or_else(unreadable)?;
            }
        }
        _ => return Err(unreadable()),
    }
    let fields = fields_of(parsed)?;
    let member = |field: &str, name: &str| fields.get(field)?.as_object()?.get(name);
    if fields
        .get("previous_response_id")
        .is_some_and(|id| id.as_str().is_some())
    {
        let message = "the server keeps no replies, so send the whole conversation";
        return Err(invalid("previous_response_id", message));
    }
    let format = member("text", "format").and_then(|format| format.as_object()?.get("type"));
    if format.is_some_and(|kind| kind.as_str() != Some("text")) {
        return Err(invalid("text", "text.format must be text"));
    }
    let choice = fields.get("tool_choice");
    if choice.is_some_and(|choice| choice.as_str() != Some("auto")) {
        return Err(invalid("tool_choice", "tool_choice must be auto"));
    }
    let effort = member("reasoning", "effort").and_then(JsonValue::as_str);
    let effort = effort.map(|effort| match effort {
        "none" | "minimal" => "low",
        "max" | "ultra" => "xhigh",
        effort => effort,
    });
    let model = fields.get("model").and_then(JsonValue::as_str);
    Ok(ChatRequest {
        model: String::from(model.ok_or_else(|| invalid("model", "missing model"))?),
        messages,
        max_tokens: positive(&fields, "max_output_tokens")?,
        stream: flag(&fields, "stream", false)?,
        token_limit_field: "max_output_tokens",
        may_fill_context: true,
        temperature: number(&fields, "temperature", 2.0)?,
        top_p: number(&fields, "top_p", 1.0)?,
        reasoning_effort: effort.map(String::from),
        tools,
        later_tools: Vec::new(),
        tool_choice: None,
        parallel_tool_calls: flag(&fields, "parallel_tool_calls", true)?,
        diagnostics: false,
    })
}

#[cfg(test)]
fn read(input: &str, fields: &str) -> Result<ChatRequest, ApiError> {
    let body = format!(r#"{{"model":"any","input":{input}{fields}}}"#);
    parse_responses_request(body.as_bytes())
}

/// The disk only keeps system messages. Codex sends the lists of skills and permissions as
/// the second message of the developer.
#[test]
fn instructions_before_the_question_are_system_messages() {
    let input = r#"[
        {"type":"message","id":"1","role":"developer","content":[{"type":"input_text","text":"b"}]},
        {"type":"message","role":"developer","content":[
            {"type":"input_text","text":"c"},
            {"type":"input_text","text":"d"}
        ]},
        {"type":"message","role":"user","content":[{"type":"input_text","text":"e"}]},
        {"type":"message","role":"developer","content":"f"},
        {"role":"user","content":"g"}
    ]"#;
    let message = |role: &str, text: &str| RequestMessage::new(role, text);
    let expected = [
        message("system", "a"),
        message("system", "b"),
        message("system", "c\n\nd"),
        message("user", "e"),
        message("developer", "f"),
        message("user", "g"),
    ];
    let request = read(input, r#","instructions":"a""#).unwrap();
    assert_eq!(request.messages, expected);
    assert_eq!(read(input, "").unwrap().messages, expected[1..]);
    assert_eq!(read(r#""e""#, "").unwrap().messages, expected[3..4]);
}

/// Only the same text matches the reply in the cache.
#[test]
fn what_the_model_wrote_is_one_message_again() {
    let input = r#"[
        {"type":"message","role":"user","content":[
            {"type":"input_text","text":"a"},
            {"type":"input_image","image_url":"data:"}
        ]},
        {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":null,
            "content":[{"type":"reasoning_text","text":"b\n"}]},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"c\n"}]},
        {"type":"message","role":"user","content":"d"},
        {"type":"reasoning","summary":[],"content":null,"encrypted_content":"e"},
        {"type":"web_search_call","status":"completed"},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"f"}]}
    ]"#;
    let expected = [
        RequestMessage::new(
            "user",
            "a\n\n[input_image left out: the model reads text only]",
        ),
        RequestMessage {
            reasoning_content: Some(String::from("b\n")),
            ..RequestMessage::new("assistant", "c\n")
        },
        RequestMessage::new("user", "d"),
        RequestMessage::new("assistant", "f"),
    ];
    assert_eq!(read(input, "").unwrap().messages, expected);
}

#[test]
fn calls_and_their_results_are_messages_like_those_of_the_model() {
    let input = r#"[
        {"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"b"}]},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"c"}]},
        {"type":"function_call","call_id":"1","name":"now","arguments":"{\"z\": 1}"},
        {"type":"function_call","call_id":"2","name":"add","namespace":"d","arguments":"{}"},
        {"type":"function_call_output","call_id":"1","output":"e"},
        {"type":"function_call_output","call_id":"2","output":[
            {"type":"input_text","text":"f"},
            {"type":"input_image","image_url":"data:"}
        ]},
        {"type":"function_call","call_id":"3","name":"now","arguments":"{}"}
    ]"#;
    let call = |id: &str, name: &str, arguments: &str| ResponseToolCall {
        id: String::from(id),
        name: String::from(name),
        arguments: String::from(arguments),
    };
    let result = |id: &str, content: &str| RequestMessage {
        tool_call_id: Some(String::from(id)),
        ..RequestMessage::new("tool", content)
    };
    let expected = [
        RequestMessage {
            reasoning_content: Some(String::from("b")),
            tool_calls: vec![call("1", "now", r#"{"z": 1}"#), call("2", "d.add", "{}")],
            ..RequestMessage::new("assistant", "c")
        },
        result("1", "e"),
        result(
            "2",
            "f\n\n[input_image left out: the model reads text only]",
        ),
        RequestMessage {
            tool_calls: vec![call("3", "now", "{}")],
            ..RequestMessage::new("assistant", "")
        },
    ];
    assert_eq!(read(input, "").unwrap().messages, expected);
}

/// Codex offers a web search, too, which the original service runs. The instructions of a
/// tool server are the description of a namespace.
#[test]
fn muse_has_one_list_with_the_tools_of_all_namespaces() {
    let schema = r#"{"type":"object","properties":{"z":{},"a":{}}}"#;
    let tool = |name| {
        format!(r#"{{"type":"function","name":"{name}","description":"b","parameters":{schema}}}"#)
    };
    let tools = [
        &tool("now"),
        r#"{"type":"web_search","external_web_access":true}"#,
        &format!(
            r#"{{"type":"namespace","name":"d","description":"c","tools":[{},{}]}}"#,
            tool("add"),
            tool("sum")
        ),
    ];
    let expected = [("now", "b"), ("d.add", "c\n\nb"), ("d.sum", "b")];
    let expected = expected.map(|(name, description)| {
        let Ok(OrderedJson::Object(schema)) = OrderedJson::parse(schema) else {
            unreachable!();
        };
        Function::new(name, description, schema)
    });
    for (parallel, single) in [("", false), (r#","parallel_tool_calls":false"#, true)] {
        let tools = tools.join(",");
        let fields = format!(r#","tools":[{tools}],"tool_choice":"auto"{parallel}"#);
        let request = read(r#""a""#, &fields).unwrap();
        assert_eq!(request.tools, expected);
        assert_eq!(request.parallel_tool_calls, !single);
    }
}

#[test]
fn muse_knows_fewer_efforts_than_codex() {
    for (effort, expected) in [
        ("none", "low"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "xhigh"),
        ("ultra", "xhigh"),
    ] {
        let fields = format!(r#","reasoning":{{"effort":"{effort}","summary":"auto"}}"#);
        let request = read(r#""a""#, &fields).unwrap();
        assert_eq!(request.reasoning_effort.as_deref(), Some(expected));
    }
    assert_eq!(read(r#""a""#, "").unwrap().reasoning_effort, None);
}

#[test]
fn fields_that_only_concern_the_original_service_are_ignored() {
    let fields = r#","max_output_tokens":9,"stream":true,"temperature":1.5,"top_p":0.25,
        "store":false,"include":["reasoning.encrypted_content"],"prompt_cache_key":"b",
        "client_metadata":{},"text":{"verbosity":"low","format":{"type":"text"}}"#;
    let request = read(r#""a""#, fields).unwrap();
    assert_eq!(
        (request.model.as_str(), request.max_tokens),
        ("any", Some(9))
    );
    assert!(request.stream && !read(r#""a""#, "").unwrap().stream);
    assert_eq!(
        (request.temperature, request.top_p),
        (Some(1.5), Some(0.25))
    );
}

#[test]
fn requests_that_the_model_cannot_follow_are_refused() {
    for (input, fields, param) in [
        ("[]", "", "input"),
        ("1", "", "input"),
        (r#"[{"role":"other","content":"a"}]"#, "", "input"),
        (r#"[{"role":"user","content":1}]"#, "", "input"),
        (r#"[{"role":"user"}]"#, "", "input"),
        (
            r#"[{"type":"function_call_output","output":"a"}]"#,
            "",
            "input",
        ),
        (r#""a""#, r#","tools":{}"#, "tools"),
        (r#""a""#, r#","tools":[{"type":"function"}]"#, "tools"),
        (r#""a""#, r#","tool_choice":"required""#, "tool_choice"),
        (r#""a""#, r#","max_output_tokens":0"#, "max_output_tokens"),
        (r#""a""#, r#","stream":1"#, "stream"),
        (r#""a""#, r#","temperature":3"#, "temperature"),
        (
            r#""a""#,
            r#","previous_response_id":"resp_1""#,
            "previous_response_id",
        ),
        (
            r#""a""#,
            r#","text":{"format":{"type":"json_schema","schema":{}}}"#,
            "text",
        ),
    ] {
        let error = read(input, fields).unwrap_err();
        assert_eq!(error.status, 400);
        assert_eq!(error.param.as_deref(), Some(param), "{}", error.message);
    }
    for body in ["{", "[]", r#"{"input":"a"}"#] {
        let error = parse_responses_request(body.as_bytes()).unwrap_err();
        assert_eq!(error.status, 400);
    }
}
