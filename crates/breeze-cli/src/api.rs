//! HTTP/JSON API envelopes for local serving behind the `serve` feature.

use std::collections::BTreeMap;
use std::fmt;

use crate::json::{JsonValue, OrderedJson};
use crate::muse_tools::Function;
use crate::sampling::Sampling;

/// Agents send pictures and whole files. The original Messages API has the same limit.
pub const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_QUEUE: usize = 8;

#[derive(Debug, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
    pub param: Option<String>,
}

impl ApiError {
    pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            param: None,
        }
    }

    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    pub fn render(&self) -> String {
        let kind = match self.status {
            400 | 404 | 413 => "invalid_request_error",
            429 => "rate_limit_error",
            _ => "server_error",
        };
        let mut output = String::from("{\"error\":{\"type\":");
        push_json_string(kind, &mut output);
        output.push_str(",\"code\":");
        push_json_string(self.code, &mut output);
        output.push_str(",\"message\":");
        push_json_string(&self.message, &mut output);
        if let Some(param) = &self.param {
            output.push_str(",\"param\":");
            push_json_string(param, &mut output);
        }
        output.push_str("}}");
        output
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {}: {}", self.status, self.code, self.message)
    }
}

impl std::error::Error for ApiError {}

pub fn push_json_string(value: &str, output: &mut String) {
    crate::json::render_string(value, output);
}

pub(crate) fn quoted(text: &str) -> String {
    let mut output = String::new();
    push_json_string(text, &mut output);
    output
}

#[derive(Debug, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ResponseToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, PartialEq, Eq)]
pub struct CompletionDiagnostics {
    pub cached_prompt_tokens: usize,
    pub prompt_ids: Vec<u32>,
    pub output_ids: Vec<u32>,
    pub prefill_ns: u64,
    pub ttft_ns: Option<u64>,
    pub decode_ns: u64,
    pub total_ns: u64,
}

impl CompletionDiagnostics {
    pub fn render(&self) -> String {
        let mut output = String::from("{\"prompt_ids\":[");
        for (index, token) in self.prompt_ids.iter().enumerate() {
            if index > 0 {
                output.push(',');
            }
            output.push_str(&token.to_string());
        }
        output.push_str("],\"output_ids\":[");
        for (index, token) in self.output_ids.iter().enumerate() {
            if index > 0 {
                output.push(',');
            }
            output.push_str(&token.to_string());
        }
        output.push_str("],\"cached_prompt_tokens\":");
        output.push_str(&self.cached_prompt_tokens.to_string());
        output.push_str(",\"prefill_ns\":");
        output.push_str(&self.prefill_ns.to_string());
        output.push_str(",\"ttft_ns\":");
        match self.ttft_ns {
            Some(value) => output.push_str(&value.to_string()),
            None => output.push_str("null"),
        }
        output.push_str(",\"decode_ns\":");
        output.push_str(&self.decode_ns.to_string());
        output.push_str(",\"total_ns\":");
        output.push_str(&self.total_ns.to_string());
        output.push('}');
        output
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct ChatResponse {
    pub id: String,
    pub created: u64,
    pub model: String,
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ResponseToolCall>,
    pub finish_reason: String,
    pub usage: Usage,
    pub diagnostics: Option<CompletionDiagnostics>,
}

impl ChatResponse {
    pub fn render(&self) -> String {
        let mut output = String::from("{\"id\":");
        push_json_string(&self.id, &mut output);
        output.push_str(",\"object\":\"chat.completion\",\"created\":");
        output.push_str(&self.created.to_string());
        output.push_str(",\"model\":");
        push_json_string(&self.model, &mut output);
        output.push_str(
            ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
        );
        if self.content.is_empty() && !self.tool_calls.is_empty() {
            output.push_str("null");
        } else {
            push_json_string(&self.content, &mut output);
        }
        if !self.reasoning_content.is_empty() {
            output.push_str(",\"reasoning_content\":");
            push_json_string(&self.reasoning_content, &mut output);
        }
        if !self.tool_calls.is_empty() {
            output.push_str(",\"tool_calls\":[");
            for (index, call) in self.tool_calls.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                output.push_str("{\"id\":");
                push_json_string(&call.id, &mut output);
                output.push_str(",\"type\":\"function\",\"function\":{\"name\":");
                push_json_string(&call.name, &mut output);
                output.push_str(",\"arguments\":");
                push_json_string(&call.arguments, &mut output);
                output.push_str("}}");
            }
            output.push(']');
        }
        output.push_str("},\"finish_reason\":");
        push_json_string(&self.finish_reason, &mut output);
        output.push_str("}],\"usage\":{\"prompt_tokens\":");
        output.push_str(&self.usage.prompt_tokens.to_string());
        output.push_str(",\"completion_tokens\":");
        output.push_str(&self.usage.completion_tokens.to_string());
        output.push_str(",\"total_tokens\":");
        output.push_str(&self.usage.total_tokens.to_string());
        output.push('}');
        if let Some(diagnostics) = &self.diagnostics {
            output.push_str(",\"breeze_diagnostics\":");
            output.push_str(&diagnostics.render());
        }
        output.push('}');
        output
    }
}

/// A part of a message.
pub(crate) enum Part {
    Text(String),
    /// A file in base64.
    Picture(String),
}

#[derive(Debug, PartialEq, Eq)]
pub struct RequestMessage {
    pub role: String,
    /// The text up to the first picture.
    pub content: String,
    /// Each picture as a file in base64, and the text behind it.
    pub pictures: Vec<(String, String)>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ResponseToolCall>,
    pub tool_call_id: Option<String>,
}

impl RequestMessage {
    pub(crate) fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            pictures: Vec::new(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub(crate) fn with_parts(role: impl Into<String>, parts: Vec<Part>) -> Self {
        let mut message = Self::new(role, "");
        message.extend(parts);
        message
    }

    /// Goes on with the texts as paragraphs and the pictures between them.
    pub(crate) fn extend(&mut self, parts: Vec<Part>) {
        for part in parts {
            match part {
                Part::Text(text) => append(self.last_text(), &text),
                Part::Picture(data) => self.pictures.push((data, String::new())),
            }
        }
    }

    /// The text that goes on.
    pub(crate) fn last_text(&mut self) -> &mut String {
        match self.pictures.last_mut() {
            Some((_, text)) => text,
            None => &mut self.content,
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<RequestMessage>,
    pub max_tokens: Option<usize>,
    pub stream: bool,
    pub token_limit_field: &'static str,
    /// Whether the reply may end before `max_tokens` because the context is full.
    pub may_fill_context: bool,
    /// Whether a note may stand for a picture that cannot be used.
    pub may_miss_pictures: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub reasoning_effort: Option<String>,
    pub tools: Vec<Function>,
    /// Tools that the prompt does not list, because the client may load them later.
    pub later_tools: Vec<Function>,
    /// The function that the reply must call.
    pub tool_choice: Option<String>,
    /// The reply replaces the conversation, so it has to be a text and nothing else.
    /// The newest results of tools make room for it.
    pub summary: bool,
    pub parallel_tool_calls: bool,
    pub diagnostics: bool,
}

impl ChatRequest {
    /// The server decides what the request leaves open.
    pub fn sampling(&self, default: &Sampling) -> Sampling {
        Sampling {
            temperature: self.temperature.unwrap_or(default.temperature),
            top_p: self.top_p.unwrap_or(default.top_p),
        }
    }

    /// The tools that the model may call.
    pub(crate) fn callable(&self) -> impl Iterator<Item = &Function> {
        self.tools.iter().chain(&self.later_tools)
    }
}

pub fn parse_request(bytes: &[u8]) -> Result<(Request, usize), ApiError> {
    let header_end = match bytes.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(position) => position,
        None if bytes.len() > MAX_HEADER_BYTES => {
            return Err(ApiError::new(
                413,
                "invalid_request_error",
                "headers exceed limit",
            ));
        }
        None => {
            return Err(ApiError::new(
                400,
                "incomplete_request",
                "incomplete headers",
            ));
        }
    };
    if header_end > MAX_HEADER_BYTES {
        return Err(ApiError::new(
            413,
            "invalid_request_error",
            "headers exceed limit",
        ));
    }
    let head = std::str::from_utf8(&bytes[..header_end])
        .map_err(|_| ApiError::new(400, "invalid_request_error", "headers are not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| ApiError::new(400, "invalid_request_error", "missing request line"))?;
    let mut parts = request_line.split(' ');
    let method = parts
        .next()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| ApiError::new(400, "invalid_request_error", "missing method"))?;
    let path = parts
        .next()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| ApiError::new(400, "invalid_request_error", "missing path"))?;
    let version = parts.next().unwrap_or("");
    if parts.next().is_some() {
        return Err(ApiError::new(
            400,
            "invalid_request_error",
            "malformed request line",
        ));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(ApiError::new(
            400,
            "invalid_request_error",
            "unsupported HTTP version",
        ));
    }
    let mut content_length: Option<usize> = None;
    let mut transfer_encoding: Option<String> = None;
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                "malformed header",
            ));
        };
        if name.is_empty() || name.bytes().any(|byte| byte.is_ascii_whitespace()) {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                "malformed header name",
            ));
        }
        let name = name.to_ascii_lowercase();
        let value = value.trim();
        if name == "content-length" {
            if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(ApiError::new(
                    400,
                    "invalid_request_error",
                    "invalid content length",
                ));
            }
            let parsed = value.parse::<usize>().map_err(|_| {
                ApiError::new(400, "invalid_request_error", "invalid content length")
            })?;
            if let Some(existing) = content_length
                && existing != parsed
            {
                return Err(ApiError::new(
                    400,
                    "invalid_request_error",
                    "conflicting content lengths",
                ));
            }
            content_length = Some(parsed);
        } else if name == "transfer-encoding" {
            if let Some(existing) = &transfer_encoding
                && !existing.eq_ignore_ascii_case(value)
            {
                return Err(ApiError::new(
                    400,
                    "invalid_request_error",
                    "conflicting transfer encodings",
                ));
            }
            transfer_encoding = Some(value.to_ascii_lowercase());
        }
        headers.push((name, value.to_string()));
    }
    if transfer_encoding.is_some() {
        if transfer_encoding.as_deref() != Some("identity") {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                "unsupported transfer encoding",
            ));
        }
        if content_length.is_some() {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                "ambiguous message framing",
            ));
        }
    }
    let length = content_length.unwrap_or(0);
    if length > MAX_BODY_BYTES {
        return Err(
            ApiError::new(413, "invalid_request_error", "body exceeds limit").with_param("body"),
        );
    }
    if bytes.len() < header_end + 4 + length {
        return Err(ApiError::new(400, "incomplete_request", "incomplete body"));
    }
    let body = bytes[header_end + 4..header_end + 4 + length].to_vec();
    let request = Request {
        method: method.to_string(),
        path: path.to_string(),
        headers,
        body,
    };
    Ok((request, header_end + 4 + length))
}

#[derive(Debug)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

pub(crate) fn invalid(param: &str, message: &str) -> ApiError {
    ApiError::new(400, "invalid_request_error", message).with_param(param)
}

pub(crate) fn positive(
    fields: &BTreeMap<String, JsonValue>,
    name: &str,
) -> Result<Option<usize>, ApiError> {
    let Some(value) = fields.get(name) else {
        return Ok(None);
    };
    match value.as_u64() {
        Some(number) if number > 0 => Ok(Some(number as usize)),
        _ => Err(invalid(name, &format!("{name} must be a positive integer"))),
    }
}

pub(crate) fn flag(
    fields: &BTreeMap<String, JsonValue>,
    name: &str,
    default: bool,
) -> Result<bool, ApiError> {
    fields.get(name).map_or(Ok(default), |value| {
        let message = format!("{name} must be boolean");
        value.as_bool().ok_or_else(|| invalid(name, &message))
    })
}

pub(crate) fn number(
    fields: &BTreeMap<String, JsonValue>,
    name: &str,
    highest: f32,
) -> Result<Option<f32>, ApiError> {
    let Some(value) = fields.get(name) else {
        return Ok(None);
    };
    let number = match value {
        JsonValue::Number(text) => text.parse().ok(),
        _ => None,
    };
    match number {
        Some(number) if (0.0..=highest).contains(&number) => Ok(Some(number)),
        _ => {
            let message = format!("{name} must be a number from 0 to {highest}");
            Err(invalid(name, &message))
        }
    }
}

/// Remove a member of an object.
pub(crate) fn take(object: &mut OrderedJson, name: &str) -> Option<OrderedJson> {
    let OrderedJson::Object(pairs) = object else {
        return None;
    };
    let index = pairs.iter().position(|(key, _)| key == name)?;
    Some(pairs.remove(index).1)
}

pub(crate) fn take_text(object: &mut OrderedJson, name: &str) -> Option<String> {
    match take(object, name) {
        Some(OrderedJson::String(text)) => Some(text),
        _ => None,
    }
}

/// Goes between the parts of a message.
pub(crate) const PARAGRAPH: &str = "\n\n";

/// Goes on with another paragraph.
pub(crate) fn append(text: &mut String, more: &str) {
    if !text.is_empty() && !more.is_empty() {
        text.push_str(PARAGRAPH);
    }
    text.push_str(more);
}

/// Stands for a part of a message that the model does not get.
pub(crate) fn left_out(kind: &str, reason: &str) -> String {
    format!("[{kind} left out: {reason}]")
}

/// Stands for a part of a kind that Breeze does not know.
pub(crate) fn unknown(kind: &str) -> Part {
    Part::Text(left_out(kind, "the model cannot read it"))
}

/// Takes the first of these members that is a text.
pub(crate) fn take_any(object: &mut OrderedJson, names: &[&str]) -> Option<String> {
    names.iter().find_map(|name| take_text(object, name))
}

fn read_function(mut tool: OrderedJson) -> Option<Function> {
    let mut function = take(&mut tool, "function")?;
    let Some(OrderedJson::String(name)) = take(&mut function, "name") else {
        return None;
    };
    let description = match take(&mut function, "description") {
        Some(OrderedJson::String(text)) => text,
        None | Some(OrderedJson::Null) => String::new(),
        Some(_) => return None,
    };
    let parameters = match take(&mut function, "parameters") {
        Some(OrderedJson::Object(schema)) => schema,
        None | Some(OrderedJson::Null) => Vec::new(),
        Some(_) => return None,
    };
    Some(Function::new(name, description, parameters))
}

fn chosen_function(choice: &JsonValue) -> Option<&str> {
    let function = choice.as_object()?.get("function")?.as_object()?;
    function.get("name")?.as_str()
}

fn read_tool_calls(calls: &JsonValue) -> Option<Vec<ResponseToolCall>> {
    let read = |call: &JsonValue| {
        let call = call.as_object()?;
        let function = call.get("function")?.as_object()?;
        Some(ResponseToolCall {
            id: call.get("id")?.as_str()?.to_string(),
            name: function.get("name")?.as_str()?.to_string(),
            arguments: function.get("arguments")?.as_str()?.to_string(),
        })
    };
    calls.as_array()?.iter().map(read).collect()
}

/// Decodes a file that may be part of an address, such as `data:image/png;base64,Zm9v`.
pub(crate) fn from_base64(text: &str) -> Option<Vec<u8>> {
    let data = text.rsplit(',').next()?.trim_end_matches('=');
    let mut file = Vec::with_capacity(data.len() / 4 * 3 + 2);
    let (mut bits, mut count) = (0_u32, 0);
    for letter in data.bytes() {
        let value = match letter {
            b'A'..=b'Z' => letter - b'A',
            b'a'..=b'z' => letter - b'a' + 26,
            b'0'..=b'9' => letter - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        bits = bits << 6 | u32::from(value);
        count += 6;
        if count >= 8 {
            count -= 8;
            file.push((bits >> count) as u8);
        }
    }
    Some(file)
}

fn read_content(role: &str, content: Option<&JsonValue>) -> Option<RequestMessage> {
    let mut message = RequestMessage::new(role, "");
    let parts = match content {
        None | Some(JsonValue::Null) => return Some(message),
        Some(JsonValue::String(text)) => return Some(RequestMessage::new(role, text.as_str())),
        Some(content) => content.as_array()?,
    };
    for part in parts {
        let part = part.as_object()?;
        match part.get("type")?.as_str()? {
            "text" => message.last_text().push_str(part.get("text")?.as_str()?),
            "image_url" => {
                let address = part.get("image_url")?.as_object()?.get("url")?.as_str()?;
                message
                    .pictures
                    .push((String::from(address), String::new()));
            }
            _ => return None,
        }
    }
    Some(message)
}

pub(crate) fn read_body(body: &[u8]) -> Result<OrderedJson, ApiError> {
    let text = std::str::from_utf8(body)
        .map_err(|_| ApiError::new(400, "invalid_request_error", "body is not UTF-8"))?;
    OrderedJson::parse(text)
        .map_err(|_| ApiError::new(400, "invalid_request_error", "invalid JSON"))
}

pub(crate) fn fields_of(body: OrderedJson) -> Result<BTreeMap<String, JsonValue>, ApiError> {
    body.into_value()
        .into_object()
        .ok_or_else(|| ApiError::new(400, "invalid_request_error", "body must be an object"))
}

pub fn parse_chat_request(body: &[u8], loaded_model: &str) -> Result<ChatRequest, ApiError> {
    let mut parsed = read_body(body)?;
    // The model sees the members of a schema in the order of the client.
    let mut tools = match take(&mut parsed, "tools") {
        None | Some(OrderedJson::Null) => Vec::new(),
        Some(OrderedJson::Array(tools)) => tools
            .into_iter()
            .map(read_function)
            .collect::<Option<Vec<Function>>>()
            .ok_or_else(|| invalid("tools", "tools must be functions"))?,
        Some(_) => return Err(invalid("tools", "tools must be a list")),
    };
    let fields = fields_of(parsed)?;
    for key in fields.keys() {
        if !matches!(
            key.as_str(),
            "model"
                | "messages"
                | "max_tokens"
                | "max_completion_tokens"
                | "temperature"
                | "top_p"
                | "n"
                | "stream"
                | "stream_options"
                | "prompt_cache_key"
                | "reasoning_effort"
                | "tool_choice"
                | "parallel_tool_calls"
                | "breeze_diagnostics"
        ) {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                format!("unsupported field {key}"),
            )
            .with_param(key.as_str()));
        }
    }
    let model = match fields.get("model") {
        Some(JsonValue::String(model)) => model.as_str(),
        _ => {
            return Err(
                ApiError::new(400, "invalid_request_error", "missing model").with_param("model")
            );
        }
    };
    if model != loaded_model {
        return Err(
            ApiError::new(404, "model_not_found", "requested model is not loaded")
                .with_param("model"),
        );
    }
    let temperature = number(&fields, "temperature", 2.0)?;
    let top_p = number(&fields, "top_p", 1.0)?;
    if let Some(n) = fields.get("n")
        && !matches!(n, JsonValue::Number(value) if value == "1")
    {
        return Err(
            ApiError::new(400, "invalid_request_error", "only n=1 is supported").with_param("n"),
        );
    }
    if fields.contains_key("max_tokens") && fields.contains_key("max_completion_tokens") {
        return Err(
            ApiError::new(400, "invalid_request_error", "conflicting token limits")
                .with_param("max_tokens"),
        );
    }
    let token_limit_field = if fields.contains_key("max_completion_tokens") {
        "max_completion_tokens"
    } else {
        "max_tokens"
    };
    let max_tokens = positive(&fields, token_limit_field)?;
    let reasoning_effort = match fields.get("reasoning_effort") {
        Some(JsonValue::String(effort)) => Some(effort.to_string()),
        Some(_) => {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                "reasoning_effort must be text",
            )
            .with_param("reasoning_effort"));
        }
        None => None,
    };
    let tool_choice = match fields.get("tool_choice") {
        None => None,
        Some(JsonValue::String(mode)) if mode == "auto" => None,
        Some(JsonValue::String(mode)) if mode == "none" => {
            tools.clear();
            None
        }
        Some(choice) => {
            let name = chosen_function(choice)
                .filter(|name| tools.iter().any(|tool| tool.name() == *name))
                .ok_or_else(|| {
                    invalid(
                        "tool_choice",
                        "tool_choice must be auto, none or one of the tools",
                    )
                })?;
            Some(name.to_string())
        }
    };
    let parallel_tool_calls = flag(&fields, "parallel_tool_calls", true)?;
    let stream = flag(&fields, "stream", false)?;
    let diagnostics = flag(&fields, "breeze_diagnostics", false)?;
    let messages = match fields.get("messages") {
        Some(JsonValue::Array(items)) if !items.is_empty() => items,
        _ => {
            return Err(
                ApiError::new(400, "invalid_request_error", "messages are required")
                    .with_param("messages"),
            );
        }
    };
    let mut parsed_messages = Vec::new();
    let mut has_turn = false;
    for message in messages {
        let message_fields = message.as_object().ok_or_else(|| {
            ApiError::new(400, "invalid_request_error", "message must be an object")
                .with_param("messages")
        })?;
        for key in message_fields.keys() {
            if !matches!(
                key.as_str(),
                "role" | "content" | "reasoning_content" | "tool_calls" | "tool_call_id" | "name"
            ) {
                return Err(ApiError::new(
                    400,
                    "invalid_request_error",
                    format!("unsupported message field {key}"),
                )
                .with_param(key.as_str()));
            }
        }
        let role = match message_fields.get("role") {
            Some(JsonValue::String(role))
                if matches!(
                    role.as_str(),
                    "system" | "developer" | "user" | "assistant" | "tool"
                ) =>
            {
                role.as_str()
            }
            _ => {
                return Err(
                    ApiError::new(400, "invalid_request_error", "invalid message role")
                        .with_param("messages"),
                );
            }
        };
        if matches!(role, "system" | "developer") && has_turn {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                "system/developer messages must be first",
            )
            .with_param("messages"));
        }
        let read = read_content(role, message_fields.get("content"))
            .ok_or_else(|| invalid("messages", "message content must be text or pictures"))?;
        if matches!(role, "user" | "assistant") {
            has_turn = true;
        }
        if role == "user" && read.content.is_empty() && read.pictures.is_empty() {
            return Err(
                ApiError::new(400, "invalid_request_error", "empty user content")
                    .with_param("messages"),
            );
        }
        let reasoning_content = match message_fields.get("reasoning_content") {
            None => None,
            Some(JsonValue::String(text)) if role == "assistant" => Some(text.to_string()),
            Some(_) => {
                return Err(ApiError::new(
                    400,
                    "invalid_request_error",
                    "reasoning_content must be text in an assistant message",
                )
                .with_param("messages"));
            }
        };
        let tool_calls = match message_fields.get("tool_calls") {
            None | Some(JsonValue::Null) => Vec::new(),
            Some(calls) => read_tool_calls(calls)
                .ok_or_else(|| invalid("messages", "tool_calls must be function calls"))?,
        };
        let tool_call_id = message_fields
            .get("tool_call_id")
            .and_then(JsonValue::as_str)
            .map(String::from);
        if role == "tool" && tool_call_id.is_none() {
            return Err(invalid("messages", "a tool message needs a tool_call_id"));
        }
        parsed_messages.push(RequestMessage {
            reasoning_content,
            tool_calls,
            tool_call_id,
            ..read
        });
    }
    if !has_turn {
        return Err(ApiError::new(
            400,
            "invalid_request_error",
            "at least one user or assistant turn is required",
        )
        .with_param("messages"));
    }
    Ok(ChatRequest {
        model: model.to_string(),
        messages: parsed_messages,
        max_tokens,
        stream,
        token_limit_field,
        may_fill_context: false,
        may_miss_pictures: false,
        temperature,
        top_p,
        reasoning_effort,
        tools,
        later_tools: Vec::new(),
        tool_choice,
        summary: false,
        parallel_tool_calls,
        diagnostics,
    })
}

pub fn response_ok(body: &str, content_type: &str) -> Vec<u8> {
    let mut output = String::new();
    output.push_str("HTTP/1.1 200 OK\r\nContent-Type: ");
    output.push_str(content_type);
    output.push_str("\r\nContent-Length: ");
    output.push_str(&body.len().to_string());
    output.push_str("\r\nConnection: close\r\n\r\n");
    output.push_str(body);
    output.into_bytes()
}

pub fn response_error(error: &ApiError) -> Vec<u8> {
    response_failed(error.status, &error.render())
}

pub(crate) fn response_failed(status: u16, body: &str) -> Vec<u8> {
    let mut output = String::new();
    output.push_str("HTTP/1.1 ");
    output.push_str(&status.to_string());
    output.push_str(" Error\r\nContent-Type: application/json\r\nContent-Length: ");
    output.push_str(&body.len().to_string());
    output.push_str("\r\nConnection: close\r\n\r\n");
    output.push_str(body);
    output.into_bytes()
}

pub fn response_stream_headers() -> Vec<u8> {
    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n".to_vec()
}

#[test]
fn a_file_in_base64_may_be_part_of_an_address() {
    for (text, file) in [
        ("", &b""[..]),
        ("Zg==", b"f"),
        ("Zm8=", b"fo"),
        ("Zm9vYmFy", b"foobar"),
        ("+/8", &[0xfb, 0xff]),
        ("data:image/png;base64,Zm9v", b"foo"),
    ] {
        assert_eq!(from_base64(text).as_deref(), Some(file), "{text}");
    }
    for text in ["Zm9v\n", "Zm=v", "https://example.com/a.png"] {
        assert_eq!(from_base64(text), None, "{text}");
    }
}
