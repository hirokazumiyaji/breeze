//! HTTP/JSON API envelopes for local serving behind the `serve` feature.

use std::fmt;

use crate::json::JsonValue;

pub const MAX_BODY_BYTES: usize = 1024 * 1024;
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

#[derive(Debug, PartialEq, Eq)]
pub struct RequestMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<RequestMessage>,
    pub max_tokens: Option<usize>,
    pub stream: bool,
    pub token_limit_field: &'static str,
    pub reasoning_effort: Option<String>,
    pub diagnostics: bool,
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

fn content_text(content: Option<&JsonValue>) -> Option<String> {
    match content {
        None | Some(JsonValue::Null) => Some(String::new()),
        Some(JsonValue::String(text)) => Some(text.to_string()),
        Some(JsonValue::Array(parts)) => parts
            .iter()
            .map(|part| {
                let part = part.as_object()?;
                match part.get("type")?.as_str()? {
                    "text" => part.get("text")?.as_str(),
                    _ => None,
                }
            })
            .collect(),
        Some(_) => None,
    }
}

pub fn parse_chat_request(body: &[u8], loaded_model: &str) -> Result<ChatRequest, ApiError> {
    let text = std::str::from_utf8(body)
        .map_err(|_| ApiError::new(400, "invalid_request_error", "body is not UTF-8"))?;
    let parsed = JsonValue::parse(text)
        .map_err(|_| ApiError::new(400, "invalid_request_error", "invalid JSON"))?;
    let fields = parsed
        .into_object()
        .ok_or_else(|| ApiError::new(400, "invalid_request_error", "body must be an object"))?;
    for key in fields.keys() {
        if !matches!(
            key.as_str(),
            "model"
                | "messages"
                | "max_tokens"
                | "max_completion_tokens"
                | "temperature"
                | "n"
                | "stream"
                | "stream_options"
                | "prompt_cache_key"
                | "reasoning_effort"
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
    if let Some(temperature) = fields.get("temperature")
        && !matches!(temperature, JsonValue::Number(value) if value == "0" || value == "0.0")
    {
        return Err(ApiError::new(
            400,
            "invalid_request_error",
            "only temperature 0 is supported",
        )
        .with_param("temperature"));
    }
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
    let max_tokens = match fields
        .get("max_tokens")
        .or_else(|| fields.get("max_completion_tokens"))
    {
        Some(JsonValue::Number(value)) => {
            let limit = value.parse::<usize>().ok().filter(|value| *value > 0);
            Some(limit.ok_or_else(|| {
                ApiError::new(
                    400,
                    "invalid_request_error",
                    format!("{token_limit_field} must be a positive integer"),
                )
                .with_param(token_limit_field)
            })?)
        }
        Some(_) => {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                format!("{token_limit_field} must be a number"),
            )
            .with_param(token_limit_field));
        }
        None => None,
    };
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
    let stream = match fields.get("stream") {
        Some(JsonValue::Bool(value)) => *value,
        Some(_) => {
            return Err(
                ApiError::new(400, "invalid_request_error", "stream must be boolean")
                    .with_param("stream"),
            );
        }
        None => false,
    };
    let diagnostics = match fields.get("breeze_diagnostics") {
        Some(JsonValue::Bool(value)) => *value,
        Some(_) => {
            return Err(ApiError::new(
                400,
                "invalid_request_error",
                "breeze_diagnostics must be boolean",
            )
            .with_param("breeze_diagnostics"));
        }
        None => false,
    };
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
            if !matches!(key.as_str(), "role" | "content" | "reasoning_content") {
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
                if matches!(role.as_str(), "system" | "developer" | "user" | "assistant") =>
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
        let content = content_text(message_fields.get("content")).ok_or_else(|| {
            ApiError::new(400, "invalid_request_error", "message content must be text")
                .with_param("messages")
        })?;
        if matches!(role, "user" | "assistant") {
            has_turn = true;
        }
        if role == "user" && content.is_empty() {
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
        parsed_messages.push(RequestMessage {
            role: role.to_string(),
            content,
            reasoning_content,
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
        reasoning_effort,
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
    let body = error.render();
    let mut output = String::new();
    output.push_str("HTTP/1.1 ");
    output.push_str(&error.status.to_string());
    output.push_str(" Error\r\nContent-Type: application/json\r\nContent-Length: ");
    output.push_str(&body.len().to_string());
    output.push_str("\r\nConnection: close\r\n\r\n");
    output.push_str(&body);
    output.into_bytes()
}

pub fn response_stream_headers() -> Vec<u8> {
    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n".to_vec()
}
