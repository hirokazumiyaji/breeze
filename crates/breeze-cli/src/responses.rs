//! The Responses API, which Codex uses.

use std::mem;

use crate::api::{
    ApiError, ChatRequest, Part, RequestMessage, ResponseToolCall, Usage, append, fields_of, flag,
    invalid, number, positive, quoted, read_body, take, take_any, take_text, unknown,
};
use crate::json::{JsonValue, OrderedJson};
use crate::muse_tools::Function;
use crate::serve::{Completion, OutputEvent, Protocol};
use crate::sse::event;
#[cfg(test)]
use crate::sse::{assert_events, completion};

fn read_parts(content: OrderedJson) -> Option<Vec<Part>> {
    let parts = match content {
        OrderedJson::String(text) => return Some(vec![Part::Text(text)]),
        OrderedJson::Array(parts) => parts,
        _ => return None,
    };
    let read = |mut part| {
        let kind = take_text(&mut part, "type")?;
        if kind == "input_image" {
            return take_any(&mut part, &["image_url", "file_id"]).map(Part::Picture);
        }
        Some(take_text(&mut part, "text").map_or_else(|| unknown(&kind), Part::Text))
    };
    parts.into_iter().map(read).collect()
}

const RULES: &str = "# AGENTS.md instructions";

/// The rules of the project and the environment are a message of the user.
fn is_context(text: &str) -> bool {
    let starts = [RULES, "<environment_context>"];
    let ends = ["</INSTRUCTIONS>", "</environment_context>"];
    starts.iter().any(|start| text.starts_with(start)) && ends.iter().any(|end| text.ends_with(end))
}

/// The next conversation has these instructions, too, but may be in another folder. The cache
/// only has what comes before the first difference. So what names the folder comes last.
fn share(text: String, messages: &mut Vec<RequestMessage>) {
    let last = ["<permissions instructions>", "<environment_context>"];
    let place = |text: &str| last.iter().position(|start| text.starts_with(start));
    let at = messages.partition_point(|message| place(&message.content) <= place(&text));
    let rules = text.strip_prefix(RULES);
    let text = match rules.and_then(|rules| rules.split_once('\n')) {
        Some((_folder, rules)) => format!("{RULES}\n{rules}"),
        None => text,
    };
    messages.insert(at, RequestMessage::new("system", text));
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

fn read_item(mut item: OrderedJson, messages: &mut Vec<RequestMessage>) -> Option<()> {
    let kind = take_text(&mut item, "type");
    match kind.as_deref() {
        None | Some("message") => {
            let role = take_text(&mut item, "role")?;
            let parts = read_parts(take(&mut item, "content")?)?;
            let begins = messages.iter().all(|message| message.role == "system");
            let is_instruction = |part: &Part| match part {
                Part::Text(text) => role == "developer" || is_context(text),
                Part::Picture(_) => false,
            };
            if begins && parts.iter().all(is_instruction) {
                for part in parts {
                    if let Part::Text(text) = part {
                        share(text, messages);
                    }
                }
                return Some(());
            }
            match role.as_str() {
                "assistant" => reply(messages).extend(parts),
                "system" | "developer" | "user" => {
                    messages.push(RequestMessage::with_parts(role, parts));
                }
                _ => return None,
            }
        }
        Some("reasoning") => {
            if let Some(parts) = take(&mut item, "content").and_then(read_parts) {
                let text = RequestMessage::with_parts("assistant", parts).content;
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
            ..RequestMessage::with_parts("tool", read_parts(take(&mut item, "output")?)?)
        }),
        Some("compaction_trigger") => messages.push(RequestMessage::new("user", SUM_UP)),
        Some("compaction") => {
            let summary = take_text(&mut item, "encrypted_content")?;
            messages.push(RequestMessage::new("user", format!("{SUMMARY}{summary}")));
        }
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
    let summary = messages.last().is_some_and(|last| last.content == SUM_UP);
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
        may_miss_pictures: true,
        temperature: number(&fields, "temperature", 2.0)?,
        top_p: number(&fields, "top_p", 1.0)?,
        reasoning_effort: effort.map(String::from),
        tools,
        later_tools: Vec::new(),
        tool_choice: None,
        summary,
        parallel_tool_calls: flag(&fields, "parallel_tool_calls", true)?,
        diagnostics: false,
    })
}

/// Codex wants the conversation to be summed up when the context is nearly full.
const SUM_UP: &str = "The context is nearly full. Write a summary that replaces this conversation. Whoever goes on with the work will only know the summary and the messages of the user. Include what the user wants, with all rules and limits, what is done, with the files and functions that changed, what you found out, such as commands, names, places in the code and errors, and what is left to do. Answer with the summary only.";

const SUMMARY: &str =
    "The conversation was too long. This summary of it replaces what is missing:\n\n";

/// The route `/v1/responses`.
pub struct Responses {
    id: u64,
    model: String,
    /// The kind of text that answers the request.
    answer: &'static str,
    /// The items that are complete.
    items: Vec<String>,
    /// The kind and the text of the item that goes on.
    open: Option<(&'static str, String)>,
}

fn text_item(kind: &str, text: &str) -> String {
    let text = quoted(text);
    let item = match kind {
        "compaction" => return format!(r#"{{"type":"compaction","encrypted_content":{text}}}"#),
        "reasoning_text" => r#""reasoning","summary":[]"#,
        _ => r#""message","role":"assistant""#,
    };
    format!(r#"{{"type":{item},"content":[{{"type":"{kind}","text":{text}}}]}}"#)
}

fn call_item(call: &ResponseToolCall) -> String {
    let (namespace, name) = match call.name.rsplit_once('.') {
        Some((namespace, name)) => (format!(r#""namespace":{},"#, quoted(namespace)), name),
        None => (String::new(), call.name.as_str()),
    };
    let (id, name, arguments) = (quoted(&call.id), quoted(name), quoted(&call.arguments));
    format!(
        r#"{{"type":"function_call","call_id":{id},{namespace}"name":{name},"arguments":{arguments}}}"#
    )
}

impl Responses {
    fn item_event(&self, kind: &str, item: &str) -> String {
        let index = self.items.len();
        event(kind, &format!(r#","output_index":{index},"item":{item}"#))
    }

    fn finish(&mut self, item: String) -> String {
        let done = self.item_event("response.output_item.done", &item);
        self.items.push(item);
        done
    }

    fn close(&mut self) -> String {
        match self.open.take() {
            Some((kind, text)) => self.finish(text_item(kind, &text)),
            None => String::new(),
        }
    }

    /// Goes on with an item of this kind, or else begins one.
    fn write(&mut self, kind: &'static str, text: &str) -> String {
        let mut output = String::new();
        if self.open.as_ref().is_none_or(|(open, _)| *open != kind) {
            output += &self.close();
            output += &self.item_event("response.output_item.added", &text_item(kind, ""));
            self.open = Some((kind, String::new()));
        }
        if let Some((_, written)) = &mut self.open {
            written.push_str(text);
        }
        let (index, text) = (self.items.len(), quoted(text));
        let fields = format!(r#","output_index":{index},"content_index":0,"delta":{text}"#);
        output + &event(&format!("response.{kind}.delta"), &fields)
    }

    /// Returns the status and all of the reply.
    fn response(&self, completion: &Completion) -> (&'static str, String) {
        let (status, details) = match completion.finish_reason.as_str() {
            // Codex would drop an incomplete summary and ask for the same one again.
            "length" if self.answer != "compaction" => {
                ("incomplete", r#"{"reason":"max_output_tokens"}"#)
            }
            _ => ("completed", "null"),
        };
        let (id, model, items) = (self.id, quoted(&self.model), self.items.join(","));
        let diagnostics = completion.diagnostics.as_ref();
        let cached = diagnostics.map_or(0, |diagnostics| diagnostics.cached_prompt_tokens);
        let Usage {
            prompt_tokens: read,
            completion_tokens: written,
            total_tokens: total,
        } = completion.usage;
        let response = format!(
            r#"{{"id":"resp_{id}","object":"response","status":"{status}","incomplete_details":{details},"model":{model},"output":[{items}],"usage":{{"input_tokens":{read},"input_tokens_details":{{"cached_tokens":{cached}}},"output_tokens":{written},"total_tokens":{total}}}}}"#
        );
        (status, response)
    }
}

impl Protocol for Responses {
    /// Codex gives up after five minutes without an event, and comments do not count.
    const WAITING: &'static str =
        "event: response.in_progress\ndata: {\"type\":\"response.in_progress\"}\n\n";

    fn parse(body: &[u8], _: &str) -> Result<ChatRequest, ApiError> {
        parse_responses_request(body)
    }

    fn new(id: u64, request: &ChatRequest) -> Self {
        Self {
            id,
            model: String::from(&request.model),
            answer: if request.summary {
                "compaction"
            } else {
                "output_text"
            },
            items: Vec::new(),
            open: None,
        }
    }

    fn next(&mut self, part: &OutputEvent) -> String {
        match part {
            OutputEvent::Reasoning(text) => self.write("reasoning_text", text),
            OutputEvent::Content(text) => self.write(self.answer, text),
            OutputEvent::ToolCall(call) => self.close() + &self.finish(call_item(call)),
        }
    }

    fn end(&mut self, completion: &Completion) -> String {
        let close = self.close();
        let (status, response) = self.response(completion);
        let end = format!(r#","response":{response}"#);
        close + &event(&format!("response.{status}"), &end)
    }

    fn error(error: &ApiError) -> String {
        error.render()
    }

    fn failure(error: &ApiError) -> String {
        let (code, message) = (quoted(error.code), quoted(&error.message));
        let error = format!(r#"{{"code":{code},"message":{message}}}"#);
        let response = format!(r#","response":{{"status":"failed","error":{error}}}"#);
        event("response.failed", &response)
    }

    fn whole(mut self, parts: Vec<OutputEvent>, completion: Completion) -> String {
        for part in &parts {
            self.next(part);
        }
        self.close();
        self.response(&completion).1
    }
}

#[cfg(test)]
fn read(input: &str, fields: &str) -> Result<ChatRequest, ApiError> {
    let body = format!(r#"{{"model":"any","input":{input}{fields}}}"#);
    parse_responses_request(body.as_bytes())
}

/// Codex sends the lists of skills and permissions as the second message of the developer.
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
        message("system", "c"),
        message("system", "d"),
        message("user", "e"),
        message("developer", "f"),
        message("user", "g"),
    ];
    let request = read(input, r#","instructions":"a""#).unwrap();
    assert_eq!(request.messages, expected);
    assert_eq!(read(input, "").unwrap().messages, expected[1..]);
    assert_eq!(read(r#""e""#, "").unwrap().messages, expected[4..5]);
}

/// The next conversation has the rules, too, but may be in another folder. The cache only
/// has what comes before the first difference.
#[test]
fn what_names_the_folder_comes_after_the_rules() {
    let rules = r##"{"type":"input_text","text":"# AGENTS.md instructions for /a\n\n<INSTRUCTIONS>\nb\n</INSTRUCTIONS>"}"##;
    let environment =
        r#"{"type":"input_text","text":"<environment_context>\n/a\n</environment_context>"}"#;
    let input = format!(
        r#"[
            {{"role":"developer","content":[
                {{"type":"input_text","text":"<permissions instructions>/a"}},
                {{"type":"input_text","text":"c"}}
            ]}},
            {{"role":"user","content":[{rules},{environment}]}},
            {{"role":"user","content":"d"}},
            {{"role":"user","content":[{environment}]}}
        ]"#
    );
    let message = |role: &str, text: &str| RequestMessage::new(role, text);
    let place = "<environment_context>\n/a\n</environment_context>";
    let expected = [
        message("system", "c"),
        message(
            "system",
            "# AGENTS.md instructions\n\n<INSTRUCTIONS>\nb\n</INSTRUCTIONS>",
        ),
        message("system", "<permissions instructions>/a"),
        message("system", place),
        message("user", "d"),
        message("user", place),
    ];
    assert_eq!(read(&input, "").unwrap().messages, expected);
    let quoted = format!(
        r#"[{{"role":"user","content":[{environment},{{"type":"input_text","text":"d"}}]}}]"#
    );
    assert_eq!(read(&quoted, "").unwrap().messages[0].role, "user");
    let picture = r#"[{"role":"user","content":[{"type":"input_image","image_url":"a"}]}]"#;
    assert_eq!(read(picture, "").unwrap().messages[0].role, "user");
}

/// Only the same text matches the reply in the cache.
#[test]
fn what_the_model_wrote_is_one_message_again() {
    let input = r#"[
        {"type":"message","role":"user","content":[
            {"type":"input_text","text":"a"},
            {"type":"input_image","image_url":"data:g","detail":"high"},
            {"type":"input_text","text":"h"},
            {"type":"input_file","file_id":"i"}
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
        RequestMessage {
            pictures: vec![(
                String::from("data:g"),
                String::from("h\n\n[input_file left out: the model cannot read it]"),
            )],
            ..RequestMessage::new("user", "a")
        },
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
            {"type":"input_image","image_url":"data:g"}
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
        RequestMessage {
            pictures: vec![(String::from("data:g"), String::new())],
            ..result("2", "f")
        },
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

#[cfg(test)]
fn parts() -> Vec<OutputEvent> {
    let text = String::from;
    let call = |id, name| ResponseToolCall {
        id: text(id),
        name: text(name),
        arguments: text(r#"{"f": 1}"#),
    };
    vec![
        OutputEvent::Reasoning(text("b")),
        OutputEvent::Reasoning(text("c")),
        OutputEvent::Content(text("d\n")),
        OutputEvent::Content(text("\"")),
        OutputEvent::ToolCall(call("1", "now")),
        OutputEvent::ToolCall(call("2", "e.add")),
    ]
}

#[cfg(test)]
const REASONING: &str =
    r#"{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"bc"}]}"#;

#[cfg(test)]
const MESSAGE: &str =
    r#"{"type":"message","role":"assistant","content":[{"type":"output_text","text":"d\n\""}]}"#;

#[cfg(test)]
const CALLS: [&str; 2] = [
    r#"{"type":"function_call","call_id":"1","name":"now","arguments":"{\"f\": 1}"}"#,
    r#"{"type":"function_call","call_id":"2","namespace":"e","name":"add","arguments":"{\"f\": 1}"}"#,
];

#[cfg(test)]
fn items() -> String {
    [REASONING, MESSAGE, CALLS[0], CALLS[1]].join(",")
}

#[cfg(test)]
fn done(index: usize, item: &str) -> String {
    format!(r#"{{"type":"response.output_item.done","output_index":{index},"item":{item}}}"#)
}

#[cfg(test)]
fn response(status: &str, details: &str, items: &str) -> String {
    let usage = r#"{"input_tokens":100,"input_tokens_details":{"cached_tokens":64},"output_tokens":9,"total_tokens":109}"#;
    format!(
        r#"{{"id":"resp_7","object":"response","status":"{status}","incomplete_details":{details},"model":"any","output":[{items}],"usage":{usage}}}"#
    )
}

#[test]
fn each_text_and_each_call_is_an_item_of_the_stream() {
    let mut reply = Responses::new(7, &read(r#""a""#, "").unwrap());
    let mut stream: String = parts().iter().map(|part| reply.next(part)).collect();
    stream.push_str(&reply.end(&completion("tool_calls")));
    let expected = [
        r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":""}]}}"#,
        r#"{"type":"response.reasoning_text.delta","output_index":0,"content_index":0,"delta":"b"}"#,
        r#"{"type":"response.reasoning_text.delta","output_index":0,"content_index":0,"delta":"c"}"#,
        &done(0, REASONING),
        r#"{"type":"response.output_item.added","output_index":1,"item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":""}]}}"#,
        r#"{"type":"response.output_text.delta","output_index":1,"content_index":0,"delta":"d\n"}"#,
        r#"{"type":"response.output_text.delta","output_index":1,"content_index":0,"delta":"\""}"#,
        &done(1, MESSAGE),
        &done(2, CALLS[0]),
        &done(3, CALLS[1]),
        &format!(
            r#"{{"type":"response.completed","response":{}}}"#,
            response("completed", "null", &items())
        ),
    ];
    assert_events(&stream, &expected);
}

/// Codex keeps this item without looking into it.
#[test]
fn a_summary_takes_the_place_of_the_conversation() {
    let item = |text: &str| format!(r#"{{"type":"compaction","encrypted_content":"{text}"}}"#);
    let ask = |last: &str| {
        let input = format!(r#"[{{"role":"user","content":"a"}},{last}]"#);
        read(&input, "").unwrap()
    };
    let message = |text: &str| RequestMessage::new("user", text);
    let request = ask(r#"{"type":"compaction_trigger"}"#);
    assert_eq!(request.messages, [message("a"), message(SUM_UP)]);
    assert!(request.summary);
    let mut reply = Responses::new(7, &request);
    let text = |text| OutputEvent::Content(String::from(text));
    let parts = [text("b"), text("c")];
    let mut stream: String = parts.iter().map(|part| reply.next(part)).collect();
    stream.push_str(&reply.end(&completion("stop")));
    let expected = [
        &format!(
            r#"{{"type":"response.output_item.added","output_index":0,"item":{}}}"#,
            item("")
        ),
        r#"{"type":"response.compaction.delta","output_index":0,"content_index":0,"delta":"b"}"#,
        r#"{"type":"response.compaction.delta","output_index":0,"content_index":0,"delta":"c"}"#,
        &done(0, &item("bc")),
        &format!(
            r#"{{"type":"response.completed","response":{}}}"#,
            response("completed", "null", &item("bc"))
        ),
    ];
    assert_events(&stream, &expected);
    let request = ask(&item("bc"));
    let summary = format!("{SUMMARY}bc");
    assert_eq!(request.messages, [message("a"), message(&summary)]);
    assert!(!request.summary);
}

#[test]
fn a_summary_that_reaches_its_limit_is_complete() {
    let request = read(r#"[{"type":"compaction_trigger"}]"#, "").unwrap();
    let parts = vec![OutputEvent::Content(String::from("b"))];
    let whole = Responses::new(7, &request).whole(parts, completion("length"));
    let item = r#"{"type":"compaction","encrypted_content":"b"}"#;
    assert_eq!(whole, response("completed", "null", item));
}

#[test]
fn a_reply_that_is_not_streamed_has_the_same_items() {
    let limit = r#"{"reason":"max_output_tokens"}"#;
    for (finish, status, details) in [
        ("stop", "completed", "null"),
        ("length", "incomplete", limit),
    ] {
        let request = read(r#""a""#, "").unwrap();
        let whole = Responses::new(7, &request).whole(parts(), completion(finish));
        assert_eq!(whole, response(status, details, &items()));
        let mut reply = Responses::new(7, &request);
        parts().iter().for_each(|part| drop(reply.next(part)));
        let end = reply.end(&completion(finish));
        let expected = format!(r#"{{"type":"response.{status}","response":{whole}}}"#);
        assert!(end.ends_with(&format!("event: response.{status}\ndata: {expected}\n\n")));
    }
}

#[test]
fn a_reply_that_fails_tells_codex_why() {
    let error = ApiError::new(500, "internal_error", "b").with_param("a");
    assert_eq!(Responses::error(&error), error.render());
    assert_eq!(
        Responses::failure(&error),
        "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"code\":\"internal_error\",\"message\":\"b\"}}}\n\n"
    );
}
