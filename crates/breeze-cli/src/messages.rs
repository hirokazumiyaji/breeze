//! The Messages API, which Claude Code uses.

use std::mem;

use crate::api::{
    ApiError, ChatRequest, PARAGRAPH, Part, RequestMessage, ResponseToolCall, fields_of, flag,
    invalid, number, positive, quoted, read_body, take, take_any, take_text, unknown,
};
use crate::json::{JsonValue, OrderedJson};
use crate::muse_tools::Function;
use crate::serve::{Completion, OutputEvent, Protocol};
use crate::sse::event;
#[cfg(test)]
use crate::sse::{assert_events, completion};

/// Claude Code knows these words and then sends the texts before the question. There, the
/// cache has them for the next conversations.
const LATER_INSTRUCTIONS: &str = "Unexpected role \"system\". The Messages API accepts a top-level `system` parameter, not \"system\" as an input message role.";

/// How the text begins that Claude Code puts in the place of a conversation that got too long.
const SUMMARY: &str = "This session is being continued from a previous conversation";

const REMINDER: [&str; 2] = ["<system-reminder>\n", "\n</system-reminder>"];

/// Claude Code sends this reminder together with its lists.
const ENVIRONMENT: &str = "# Environment";

/// How those reminders of Claude Code begin that the next conversation in a folder has, too.
/// What changes more often comes later.
const SHARED: [&str; 11] = [
    "You are powered by the model",
    "Available agent types",
    "The following skills are available",
    "The following deferred tools are now available",
    "# MCP Server Instructions",
    "Codebase and user instructions",
    "# Memory",
    ENVIRONMENT,
    "Attribution for git commits",
    "Auto-memory is shown below",
    "SessionStart hook additional context",
];

/// A part of a message.
enum Block {
    Part(Part),
    Thinking(String),
    Call(ResponseToolCall),
    Result { call: String, parts: Vec<Part> },
}

fn read_block(mut block: OrderedJson, tools: &[&Function]) -> Option<Block> {
    let kind = take_text(&mut block, "type")?;
    Some(match kind.as_str() {
        "text" => Block::Part(Part::Text(take_text(&mut block, "text")?)),
        "image" => {
            let mut source = take(&mut block, "source")?;
            let data = take_any(&mut source, &["data", "url", "file_id"])?;
            Block::Part(Part::Picture(data))
        }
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
            parts: match take(&mut block, "content") {
                Some(content) => read_parts(content, tools)?,
                None => Vec::new(),
            },
            call: take_text(&mut block, "tool_use_id")?,
        },
        "tool_reference" => {
            let name = take_text(&mut block, "tool_name")?;
            let tool = tools.iter().find(|tool| tool.name() == name)?;
            let text = format!("<function>{}</function>", tool.render());
            Block::Part(Part::Text(text))
        }
        _ => Block::Part(unknown(&kind)),
    })
}

fn read_blocks(content: OrderedJson, tools: &[&Function]) -> Option<Vec<Block>> {
    match content {
        OrderedJson::String(text) => Some(vec![Block::Part(Part::Text(text))]),
        OrderedJson::Array(blocks) => {
            let read = |block| read_block(block, tools);
            blocks.into_iter().map(read).collect()
        }
        _ => None,
    }
}

fn read_parts(content: OrderedJson, tools: &[&Function]) -> Option<Vec<Part>> {
    let part = |block| match block {
        Block::Part(part) => Some(part),
        _ => None,
    };
    let blocks = read_blocks(content, tools)?;
    blocks.into_iter().map(part).collect()
}

/// Takes out the section that names the folder for notes on the project, as a reminder.
fn take_notes(instructions: &mut String) -> Option<String> {
    let start = instructions.find("\n# Memory\n")?;
    let next = instructions[start + 1..].find("\n# ");
    let end = next.map_or(instructions.len(), |next| start + 1 + next);
    let notes: String = instructions.drain(start..end).collect();
    Some([REMINDER[0], notes.trim(), REMINDER[1]].concat())
}

/// The words of a reminder, if the text has nothing else.
fn read_reminder(text: &str) -> Option<&str> {
    let (words, behind) = text.strip_prefix(REMINDER[0])?.split_once(REMINDER[1])?;
    behind.trim().is_empty().then_some(words)
}

/// The place among the instructions for a reminder that the next conversation has, too.
fn place(text: &str) -> Option<usize> {
    let words = read_reminder(text)?;
    SHARED.iter().position(|start| words.starts_with(start))
}

/// The result of a tool and the reminders that Claude Code has put behind it.
fn split_reminders(mut text: &str) -> Vec<Part> {
    let next = [PARAGRAPH, REMINDER[0]].concat();
    let mut parts = Vec::new();
    while let Some(end) = text.rfind(&next) {
        let last = &text[end + PARAGRAPH.len()..];
        if read_reminder(last).is_none() {
            break;
        }
        parts.insert(0, Part::Text(String::from(last)));
        text = &text[..end];
    }
    parts.insert(0, Part::Text(String::from(text)));
    parts
}

/// The cache only has what comes before the first difference to another conversation. So
/// what the next one has, too, moves from the question to the instructions.
fn share_reminders(parts: &mut Vec<Part>, shared: &mut Vec<String>) {
    // From the end and each kind once, because a file that a tool shows may have some, too.
    for index in (0..parts.len()).rev() {
        let Part::Text(text) = &mut parts[index] else {
            continue;
        };
        let kind = place(text);
        if kind.is_some() && shared.iter().all(|text| place(text) != kind) {
            shared.push(mem::take(text));
            parts.remove(index);
        }
    }
}

/// Later messages must not change the beginning of a conversation. But after a summary in the
/// middle of the work, the lists only come with the next message.
fn is_beginning(messages: &[RequestMessage], shared: &[String]) -> bool {
    let mut reminders = shared.iter().filter_map(|text| read_reminder(text));
    match messages {
        [] => false,
        [only] => only.role == "system",
        [_, first, ..] => {
            let has_lists = reminders.any(|words| words.starts_with(ENVIRONMENT));
            first.content.contains(SUMMARY) && !has_lists
        }
    }
}

fn read_message(
    mut message: OrderedJson,
    tools: &[&Function],
    messages: &mut Vec<RequestMessage>,
    shared: &mut Vec<String>,
) -> Result<(), ApiError> {
    let role = match take_text(&mut message, "role") {
        Some(role) if matches!(role.as_str(), "user" | "assistant") => role,
        Some(role) if role == "system" => return Err(invalid("messages", LATER_INSTRUCTIONS)),
        _ => return Err(invalid("messages", "role must be user or assistant")),
    };
    let content = take(&mut message, "content");
    let blocks = content.and_then(|content| read_blocks(content, tools));
    let blocks = blocks.ok_or_else(|| invalid("messages", "content must be text or blocks"))?;
    let (mut parts, mut thoughts, mut tool_calls) = (Vec::new(), Vec::new(), Vec::new());
    for block in blocks {
        match block {
            Block::Part(part) => parts.push(part),
            Block::Thinking(text) => thoughts.push(text),
            Block::Call(call) => tool_calls.push(call),
            Block::Result { call, parts } => messages.push(RequestMessage {
                tool_call_id: Some(call),
                ..RequestMessage::with_parts("tool", parts)
            }),
        }
    }
    if role == "user" && is_beginning(messages, shared) {
        if let Some(result) = messages.last_mut().filter(|last| last.role == "tool") {
            let mut parts = split_reminders(&mem::take(result.last_text()));
            share_reminders(&mut parts, shared);
            result.extend(parts);
        }
        share_reminders(&mut parts, shared);
    }
    if role == "assistant" || !parts.is_empty() {
        messages.push(RequestMessage {
            reasoning_content: (!thoughts.is_empty()).then(|| thoughts.join(PARAGRAPH)),
            tool_calls,
            ..RequestMessage::with_parts(role, parts)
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
    let incomplete = || invalid("tools", "a tool needs a name and an input_schema");
    let (mut tools, mut later_tools) = (Vec::new(), Vec::new());
    match take(&mut parsed, "tools") {
        None => {}
        Some(OrderedJson::Array(items)) => {
            for mut tool in items {
                let later = take(&mut tool, "defer_loading") == Some(OrderedJson::Bool(true));
                let list = if later { &mut later_tools } else { &mut tools };
                list.push(read_tool(tool).ok_or_else(incomplete)?);
            }
        }
        Some(_) => return Err(incomplete()),
    }
    let (mut messages, mut shared) = (Vec::new(), Vec::new());
    if let Some(system) = take(&mut parsed, "system") {
        let parts = read_parts(system, &[]);
        let mut parts = parts.ok_or_else(|| invalid("system", "system must be text"))?;
        // Claude Code begins with a header that differs in each conversation. The cache only
        // helps texts that begin in the same way.
        let header = "x-anthropic-billing-header:";
        parts.retain(|part| !matches!(part, Part::Text(text) if text.starts_with(header)));
        messages.push(RequestMessage::with_parts("system", parts));
    }
    match take(&mut parsed, "messages") {
        Some(OrderedJson::Array(items)) if !items.is_empty() => {
            let known = Vec::from_iter(tools.iter().chain(&later_tools));
            for item in items {
                read_message(item, &known, &mut messages, &mut shared)?;
            }
        }
        _ => return Err(invalid("messages", "messages are required")),
    }
    if !shared.is_empty() {
        shared.extend(take_notes(&mut messages[0].content));
        shared.sort_by_key(|text| place(text));
        messages.insert(1, RequestMessage::new("system", shared.join(PARAGRAPH)));
    }
    let fields = fields_of(parsed)?;
    let member = |field: &str, name: &str| fields.get(field)?.as_object()?.get(name);
    let text = |field, name| member(field, name).and_then(JsonValue::as_str);
    let tool_choice = match (text("tool_choice", "type"), text("tool_choice", "name")) {
        (None | Some("auto"), _) => None,
        (Some("none"), _) => {
            tools.clear();
            later_tools.clear();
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
        may_fill_context: true,
        may_miss_pictures: true,
        temperature: number(&fields, "temperature", 1.0)?,
        top_p: number(&fields, "top_p", 1.0)?,
        reasoning_effort: effort.map(String::from),
        tools,
        later_tools,
        tool_choice,
        summary: false,
        parallel_tool_calls: single != Some(&JsonValue::Bool(true)),
        diagnostics: false,
    })
}

/// The route `/v1/messages`.
pub struct Messages {
    id: u64,
    model: String,
    begun: bool,
    /// The kind of the block that goes on.
    open: Option<&'static str>,
    index: usize,
}

fn stop_reason(completion: &Completion) -> &'static str {
    match completion.finish_reason.as_str() {
        "tool_calls" => r#""tool_use""#,
        "length" => r#""max_tokens""#,
        _ => r#""end_turn""#,
    }
}

fn usage(completion: &Completion) -> String {
    let diagnostics = completion.diagnostics.as_ref();
    let cached = diagnostics.map_or(0, |diagnostics| diagnostics.cached_prompt_tokens);
    let new = completion.usage.prompt_tokens - cached;
    let written = completion.usage.completion_tokens;
    format!(
        r#"{{"input_tokens":{new},"cache_creation_input_tokens":0,"cache_read_input_tokens":{cached},"output_tokens":{written}}}"#
    )
}

impl Messages {
    fn message(&self, content: &str, stop_reason: &str, usage: &str) -> String {
        format!(
            r#"{{"id":"msg_{}","type":"message","role":"assistant","model":{},"content":[{content}],"stop_reason":{stop_reason},"stop_sequence":null,"usage":{usage}}}"#,
            self.id,
            quoted(&self.model)
        )
    }

    fn begin(&mut self) -> String {
        if self.begun {
            return String::new();
        }
        self.begun = true;
        let message = self.message("", "null", r#"{"input_tokens":0,"output_tokens":0}"#);
        event("message_start", &format!(r#","message":{message}"#))
    }

    fn close(&mut self) -> String {
        if self.open.take().is_none() {
            return String::new();
        }
        let index = self.index;
        self.index += 1;
        event("content_block_stop", &format!(r#","index":{index}"#))
    }

    /// Goes on with a block of this kind, or else begins one with the fields.
    fn block(&mut self, kind: &'static str, fields: &str) -> String {
        if self.open == Some(kind) {
            return String::new();
        }
        let closed = self.close();
        self.open = Some(kind);
        let index = self.index;
        let block = format!(r#","index":{index},"content_block":{{"type":"{kind}"{fields}}}"#);
        closed + &event("content_block_start", &block)
    }

    fn delta(&self, kind: &str, field: &str, text: &str) -> String {
        let (index, text) = (self.index, quoted(text));
        let delta = format!(r#","index":{index},"delta":{{"type":"{kind}","{field}":{text}}}"#);
        event("content_block_delta", &delta)
    }
}

impl Protocol for Messages {
    fn parse(body: &[u8], _: &str) -> Result<ChatRequest, ApiError> {
        parse_messages_request(body)
    }

    fn new(id: u64, request: &ChatRequest) -> Self {
        Self {
            id,
            model: String::from(&request.model),
            begun: false,
            open: None,
            index: 0,
        }
    }

    fn next(&mut self, part: &OutputEvent) -> String {
        let mut output = self.begin();
        match part {
            OutputEvent::Reasoning(text) => {
                output += &self.block("thinking", r#","thinking":"","signature":"""#);
                output += &self.delta("thinking_delta", "thinking", text);
            }
            OutputEvent::Content(text) => {
                output += &self.block("text", r#","text":"""#);
                output += &self.delta("text_delta", "text", text);
            }
            OutputEvent::ToolCall(call) => {
                let (id, name) = (quoted(&call.id), quoted(&call.name));
                let fields = format!(r#","id":{id},"name":{name},"input":{{}}"#);
                output += &self.block("tool_use", &fields);
                output += &self.delta("input_json_delta", "partial_json", &call.arguments);
                // The client may run this call while the model writes the next one.
                output += &self.close();
            }
        }
        output
    }

    fn end(&mut self, completion: &Completion) -> String {
        let (stop_reason, usage) = (stop_reason(completion), usage(completion));
        let delta = format!(
            r#","delta":{{"stop_reason":{stop_reason},"stop_sequence":null}},"usage":{usage}"#
        );
        let events = [event("message_delta", &delta), event("message_stop", "")];
        self.begin() + &self.close() + &events.concat()
    }

    fn error(error: &ApiError) -> String {
        let kind = match error.status {
            400 => "invalid_request_error",
            429 => "rate_limit_error",
            503 => "overloaded_error",
            _ => "api_error",
        };
        let field = error.param.as_ref().map(|param| format!("{param}: "));
        let message = quoted(&(field.unwrap_or_default() + &error.message));
        format!(r#"{{"type":"error","error":{{"type":"{kind}","message":{message}}}}}"#)
    }

    fn failure(error: &ApiError) -> String {
        format!("event: error\ndata: {}\n\n", Self::error(error))
    }

    fn whole(self, parts: Vec<OutputEvent>, completion: Completion) -> String {
        let mut blocks = Vec::new();
        for part in parts {
            match (blocks.last_mut(), part) {
                (Some(OutputEvent::Reasoning(text)), OutputEvent::Reasoning(more))
                | (Some(OutputEvent::Content(text)), OutputEvent::Content(more)) => {
                    text.push_str(&more);
                }
                (_, part) => blocks.push(part),
            }
        }
        let render = |block: &OutputEvent| match block {
            OutputEvent::Reasoning(text) => format!(
                r#"{{"type":"thinking","thinking":{},"signature":""}}"#,
                quoted(text)
            ),
            OutputEvent::Content(text) => {
                format!(r#"{{"type":"text","text":{}}}"#, quoted(text))
            }
            OutputEvent::ToolCall(call) => format!(
                r#"{{"type":"tool_use","id":{},"name":{},"input":{}}}"#,
                quoted(&call.id),
                quoted(&call.name),
                call.arguments
            ),
        };
        let content: Vec<String> = blocks.iter().map(render).collect();
        self.message(
            &content.join(","),
            stop_reason(&completion),
            &usage(&completion),
        )
    }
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
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"i"}}
            ]},
            {"type":"tool_result","tool_use_id":"2"},
            {"type":"image","source":{"type":"url","url":"j"}},
            {"type":"text","text":"h"},
            {"type":"document","source":{}}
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
    let picture = |data: &str, text: &str| vec![(String::from(data), String::from(text))];
    let expected = [
        RequestMessage::new("user", "a\n\nb"),
        RequestMessage {
            reasoning_content: Some(String::from("c")),
            tool_calls: vec![call("1", r#"{"z": 1, "a": ["e"]}"#), call("2", "{}")],
            ..RequestMessage::new("assistant", "d")
        },
        result("1", "f"),
        RequestMessage {
            pictures: picture("i", ""),
            ..result("2", "g")
        },
        result("2", ""),
        RequestMessage {
            pictures: picture("j", "h\n\n[document left out: the model cannot read it]"),
            ..RequestMessage::new("user", "")
        },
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

#[cfg(test)]
const ANSWER: &str = r#"{"role":"assistant","content":"d"}"#;

/// What Claude Code goes on with when a conversation gets too long.
#[cfg(test)]
const AFTER_SUMMARY: &str =
    "This session is being continued from a previous conversation that ran out of context.";

#[cfg(test)]
fn reminder(text: &str) -> String {
    format!("<system-reminder>\n{text}\n</system-reminder>")
}

#[cfg(test)]
fn user(texts: &[&str]) -> String {
    let block = |text: &&str| format!(r#"{{"type":"text","text":{}}}"#, quoted(text));
    let blocks = Vec::from_iter(texts.iter().map(block)).join(",");
    format!(r#"{{"role":"user","content":[{blocks}]}}"#)
}

#[cfg(test)]
fn result(text: &str) -> String {
    let text = quoted(text);
    let block = format!(r#"{{"type":"tool_result","tool_use_id":"1","content":{text}}}"#);
    format!(r#"{{"role":"user","content":[{block}]}}"#)
}

#[test]
fn reminders_that_the_next_conversation_has_too_join_the_instructions() {
    let mut shared = [
        "You are powered by the model muse.",
        "Available agent types for the Agent tool",
        "The following skills are available",
        "The following deferred tools are now available",
        "# MCP Server Instructions",
        "Codebase and user instructions are shown below",
        "# Memory\n\n/project/memory/",
        "# Environment\n/project",
        "Attribution for git commits",
        "Auto-memory is shown below",
        "SessionStart hook additional context: Use skills.",
    ]
    .map(reminder);
    // Claude Code ends this one with a line break.
    shared[8].push('\n');
    let own = [
        "SessionStart:startup hook success: 10:01",
        "Result of calling the Read tool",
        "As you answer the user's questions, you can use\n# gitStatus",
        "Today's date is 2026-12-27.",
    ]
    .map(reminder);
    // Claude Code has another order, and the notes in its instructions.
    let sent = [&own[..2], &shared[7..], &shared[..6], &own[2..]];
    let sent = Vec::from_iter(sent.into_iter().flatten().map(String::as_str).chain(["a"]));
    let message = user(&sent);
    let system = r##","system":"b\n\n# Memory\n\n/project/memory/\n\n# Context\n\nc""##;
    let parsed = read(&[&message, ANSWER, &message].join(","), system).unwrap();
    assert_eq!(
        parsed.messages,
        [
            RequestMessage::new("system", "b\n\n# Context\n\nc"),
            RequestMessage::new("system", shared.join("\n\n")),
            RequestMessage::new("user", [&own.join("\n\n"), "a"].join("\n\n")),
            RequestMessage::new("assistant", "d"),
            RequestMessage::new("user", sent.join("\n\n")),
        ]
    );
}

#[test]
fn lists_before_the_question_after_a_summary_join_the_instructions() {
    let [rules, environment] =
        ["Codebase and user instructions", "# Environment\n/project"].map(reminder);
    let summary = user(&[&rules, AFTER_SUMMARY]);
    let question = user(&[&environment, "b"]);
    let parsed = read(&[&summary, ANSWER, &question].join(","), r#","system":"a""#);
    assert_eq!(
        parsed.unwrap().messages,
        [
            RequestMessage::new("system", "a"),
            RequestMessage::new("system", [rules, environment].join("\n\n")),
            RequestMessage::new("user", AFTER_SUMMARY),
            RequestMessage::new("assistant", "d"),
            RequestMessage::new("user", "b"),
        ]
    );
}

#[test]
fn lists_behind_a_result_after_a_summary_join_the_instructions() {
    let [rules, skills, environment, hook] = [
        "Codebase and user instructions",
        "The following skills are available",
        "# Environment\n/project",
        "SessionStart:compact hook success: 10:01",
    ]
    .map(reminder);
    // The tool shows a file that has such reminders, too.
    let [tools, old_skills] = [
        "The following deferred tools are now available",
        "The following skills are available: b",
    ]
    .map(reminder);
    let found = [&*tools, &hook, "c", &old_skills].join("\n\n");
    let sent = [&*found, &environment, &hook, &skills].join("\n\n");
    let summary = user(&[&rules, AFTER_SUMMARY]);
    let work = [&summary, ANSWER, &result(&sent), ANSWER, &result(&sent)].join(",");
    let result = |text: &str| RequestMessage {
        tool_call_id: Some(String::from("1")),
        ..RequestMessage::new("tool", text)
    };
    assert_eq!(
        read(&work, r#","system":"a""#).unwrap().messages,
        [
            RequestMessage::new("system", "a"),
            RequestMessage::new("system", [skills, rules, environment].join("\n\n")),
            RequestMessage::new("user", AFTER_SUMMARY),
            RequestMessage::new("assistant", "d"),
            result(&[found, hook].join("\n\n")),
            RequestMessage::new("assistant", "d"),
            result(&sent),
        ]
    );
}

#[test]
fn lists_join_the_instructions_from_around_a_picture() {
    let [rules, environment] =
        ["Codebase and user instructions", "# Environment\n/project"].map(reminder);
    let picture = r#"{"type":"image","source":{"type":"base64","data":"p"}}"#;
    let text = |text: &str| format!(r#"{{"type":"text","text":{}}}"#, quoted(text));
    let message = |blocks: &[&str]| {
        let blocks = blocks.join(",");
        format!(r#"{{"role":"user","content":[{blocks}]}}"#)
    };
    let shown = |role: &str, text: &str| RequestMessage {
        pictures: vec![(String::from("p"), String::from(text))],
        ..RequestMessage::new(role, "")
    };
    let first = message(&[&text(&rules), picture, &text(&environment), &text("b")]);
    let shared = [&*rules, &environment].join("\n\n");
    assert_eq!(
        read(&first, r#","system":"a""#).unwrap().messages,
        [
            RequestMessage::new("system", "a"),
            RequestMessage::new("system", &*shared),
            shown("user", "b"),
        ]
    );

    let summary = user(&[AFTER_SUMMARY]);
    let content = [picture, &text(&environment)].join(",");
    let result = format!(r#"{{"type":"tool_result","tool_use_id":"1","content":[{content}]}}"#);
    let work = [&*summary, ANSWER, &message(&[&result, &text(&rules)])].join(",");
    let messages = read(&work, r#","system":"a""#).unwrap().messages;
    assert_eq!(messages[1].content, shared);
    let result = RequestMessage {
        tool_call_id: Some(String::from("1")),
        ..shown("tool", "")
    };
    assert_eq!(messages[4..], [result]);
}

#[test]
fn lists_that_come_later_do_not_change_the_beginning() {
    let [rules, environment, tools] = [
        "Codebase and user instructions",
        "# Environment\n/project",
        "The following deferred tools are now available",
    ]
    .map(reminder);
    let sent = ["b", &tools].join("\n\n");
    // A conversation without a summary, and one whose summary came with the lists.
    for (shared, question) in [(rules, "c"), (environment, AFTER_SUMMARY)] {
        let work = [&user(&[&shared, question]), ANSWER, &result(&sent)].join(",");
        let messages = read(&work, r#","system":"a""#).unwrap().messages;
        assert_eq!(messages[1].content, shared);
        assert_eq!(messages[2].content, question);
        assert_eq!(messages[4].content, sent);
    }
    // Without instructions, there is nothing that they could join.
    let message = user(&[&tools, "c"]);
    let messages = read(&[&*message, &message].join(","), "").unwrap().messages;
    let expected = [&tools, "c"].join("\n\n");
    assert_eq!(messages.len(), 2);
    assert!(messages.iter().all(|message| message.content == expected));
}

#[test]
fn a_question_stays_a_question_next_to_reminders_in_the_same_text() {
    let before = "<system-reminder>\n# Environment\n</system-reminder>\n\nb";
    let around = format!("{before}\n<system-reminder>\nc\n</system-reminder>");
    for text in [before, &around] {
        let message = format!(r#"{{"role":"user","content":{}}}"#, quoted(text));
        assert_eq!(
            read(&message, r#","system":"a""#).unwrap().messages,
            [
                RequestMessage::new("system", "a"),
                RequestMessage::new("user", text)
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
fn a_request_without_tools_does_not_load_them_later() {
    let fields = r#","tool_choice":{"type":"none"},"tools":[
        {"name":"now","input_schema":{},"defer_loading":true}
    ]"#;
    assert_eq!(read(QUESTION, fields).unwrap().callable().count(), 0);
}

#[test]
fn a_tool_that_loads_later_is_described_where_the_client_loads_it() {
    let tools = r#","tools":[
        {"name":"find","input_schema":{}},
        {"name":"now","description":"b","input_schema":{"type":"object"},"defer_loading":true},
        {"name":"other","input_schema":{},"defer_loading":true}
    ]"#;
    let load = |name: &str| {
        let result = format!(r#"[{{"type":"tool_reference","tool_name":"{name}"}}]"#);
        let block = format!(r#"{{"type":"tool_result","tool_use_id":"1","content":{result}}}"#);
        read(&format!(r#"{{"role":"user","content":[{block}]}}"#), tools)
    };
    let request = load("now").unwrap();
    let names = |tools: &[Function]| -> Vec<String> {
        tools.iter().map(|tool| String::from(tool.name())).collect()
    };
    assert_eq!(names(&request.tools), ["find"]);
    assert_eq!(names(&request.later_tools), ["now", "other"]);
    assert_eq!(
        request.messages[0].content,
        r#"<function>{"name": "now", "description": "b", "parameters": {"type": "object", "additionalProperties": false}}</function>"#
    );
    // The model may also search for a tool that it has already.
    let known = &load("find").unwrap().messages[0].content;
    assert!(known.starts_with(r#"<function>{"name": "find""#));
    assert_eq!(load("none").unwrap_err().param.as_deref(), Some("messages"));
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

#[cfg(test)]
fn parts() -> Vec<OutputEvent> {
    let text = String::from;
    let call = |id| ResponseToolCall {
        id: text(id),
        name: text("now"),
        arguments: text(r#"{"b": "\""}"#),
    };
    vec![
        OutputEvent::Reasoning(text("c")),
        OutputEvent::Reasoning(text("d")),
        OutputEvent::Content(text("e\n")),
        OutputEvent::ToolCall(call("1")),
        OutputEvent::ToolCall(call("2")),
    ]
}

#[test]
fn each_text_and_each_call_is_a_block_of_the_stream() {
    let mut reply = Messages::new(7, &read(QUESTION, "").unwrap());
    let mut stream: String = parts().iter().map(|part| reply.next(part)).collect();
    stream.push_str(&reply.end(&completion("tool_calls")));
    let usage = r#""usage":{"input_tokens":36,"cache_creation_input_tokens":0,"cache_read_input_tokens":64,"output_tokens":9}"#;
    let end = format!(
        r#"{{"type":"message_delta","delta":{{"stop_reason":"tool_use","stop_sequence":null}},{usage}}}"#
    );
    let expected = [
        r#"{"type":"message_start","message":{"id":"msg_7","type":"message","role":"assistant","model":"any","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}}"#,
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"c"}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"d"}}"#,
        r#"{"type":"content_block_stop","index":0}"#,
        r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
        r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"e\n"}}"#,
        r#"{"type":"content_block_stop","index":1}"#,
        r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"1","name":"now","input":{}}}"#,
        r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"b\": \"\\\"\"}"}}"#,
        r#"{"type":"content_block_stop","index":2}"#,
        r#"{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"2","name":"now","input":{}}}"#,
        r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"b\": \"\\\"\"}"}}"#,
        r#"{"type":"content_block_stop","index":3}"#,
        &end,
        r#"{"type":"message_stop"}"#,
    ];
    assert_events(&stream, &expected);
}

#[test]
fn a_reply_that_is_not_streamed_has_the_same_blocks() {
    for (finish, stop) in [
        ("tool_calls", "tool_use"),
        ("length", "max_tokens"),
        ("stop", "end_turn"),
    ] {
        let reply = Messages::new(7, &read(QUESTION, "").unwrap());
        let expected = [
            r#"{"id":"msg_7","type":"message","role":"assistant","model":"any","content":["#,
            r#"{"type":"thinking","thinking":"cd","signature":""},"#,
            r#"{"type":"text","text":"e\n"},"#,
            r#"{"type":"tool_use","id":"1","name":"now","input":{"b": "\""}},"#,
            r#"{"type":"tool_use","id":"2","name":"now","input":{"b": "\""}}],"#,
            &format!(r#""stop_reason":"{stop}","stop_sequence":null,"#),
            r#""usage":{"input_tokens":36,"cache_creation_input_tokens":0,"cache_read_input_tokens":64,"output_tokens":9}}"#,
        ];
        assert_eq!(reply.whole(parts(), completion(finish)), expected.concat());
    }
}

#[test]
fn errors_have_the_names_that_clients_of_the_messages_api_know() {
    for (status, kind) in [
        (400, "invalid_request_error"),
        (429, "rate_limit_error"),
        (500, "api_error"),
        (503, "overloaded_error"),
    ] {
        let error = ApiError::new(status, "", "b").with_param("a");
        let expected =
            format!(r#"{{"type":"error","error":{{"type":"{kind}","message":"a: b"}}}}"#);
        assert_eq!(Messages::error(&error), expected);
    }
}
