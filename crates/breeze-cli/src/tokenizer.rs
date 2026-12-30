//! Qwen4 text and chat token identity.
//!
//! Ordinary text uses the host Qwen 3.5 byte-level BPE vocabulary with added
//! token recognition disabled. Protocol scaffolding recognizes added tokens.
//! A single non-thinking chat mode is supported so the prompt suffix is frozen.

use std::sync::OnceLock;

use crate::json::OrderedJson;

pub const VOCAB_SIZE: u32 = 248_320;
pub const VALID_TOKEN_COUNT: u32 = 248_077;
pub const ENDOFTEXT_ID: u32 = 248_044;
pub const IM_START_ID: u32 = 248_045;
pub const IM_END_ID: u32 = 248_046;
pub const TOOL_CALL_OPEN_ID: u32 = 248_058;
pub const TOOL_CALL_CLOSE_ID: u32 = 248_059;
pub const TOOL_RESPONSE_OPEN_ID: u32 = 248_066;
pub const TOOL_RESPONSE_CLOSE_ID: u32 = 248_067;
pub const THINK_OPEN_ID: u32 = 248_068;
pub const THINK_CLOSE_ID: u32 = 248_069;

const IM_END: &str = "<|im_end|>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "\u{003C}think\u{003E}";
const THINK_CLOSE: &str = "</think>";
const EFFORT_OFF_INSTRUCTION: &str = "Reasoning effort is set to off.";
const TOOLS_PROSE_1: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_PROSE_2: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOLS_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

/// A token ID in the pinned Qwen4 vocabulary.
#[derive(Debug, PartialEq, Eq)]
pub struct TokenId(u32);

impl TokenId {
    /// Construct a raw token ID. Validity is checked when token bytes or
    /// decoding are requested.
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Raw token ID value.
    pub const fn value(&self) -> u32 {
        self.0
    }
}

/// Tokenizer and chat encoding failures.
#[derive(Debug, PartialEq, Eq)]
pub enum TokenizerError {
    UnknownToken(u32),
    UnsupportedMode,
    UnsupportedContent,
    InvalidToolSpec,
    InvalidArguments,
    InvalidUtf8,
    IncompleteUtf8,
}

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownToken(value) => {
                write!(formatter, "unknown or padded token id: {value}")
            }
            Self::UnsupportedMode => {
                write!(formatter, "unsupported reasoning mode")
            }
            Self::UnsupportedContent => {
                write!(formatter, "unsupported multimodal content part")
            }
            Self::InvalidToolSpec => {
                write!(formatter, "tool definition is not a JSON object")
            }
            Self::InvalidArguments => {
                write!(formatter, "tool arguments are not a JSON object")
            }
            Self::InvalidUtf8 => write!(formatter, "decoded bytes are not valid UTF-8"),
            Self::IncompleteUtf8 => {
                write!(
                    formatter,
                    "decoded bytes end in an incomplete UTF-8 sequence"
                )
            }
        }
    }
}

impl std::error::Error for TokenizerError {}

fn encoder() -> &'static tiktoken::CoreBpe {
    tiktoken::get_encoding("qwen3_5").expect("qwen3_5 encoding is compiled in")
}

/// Encode ordinary text without recognizing added tokens.
pub fn encode_ordinary(text: &str) -> Vec<TokenId> {
    encoder()
        .encode(text)
        .into_iter()
        .map(TokenId::new)
        .collect()
}

/// Encode protocol scaffolding, recognizing the pinned added tokens.
pub fn encode_protocol(text: &str) -> Vec<TokenId> {
    encoder()
        .encode_with_special_tokens(text)
        .into_iter()
        .map(TokenId::new)
        .collect()
}

/// Borrow the raw bytes of a valid token. Padded and unknown IDs are rejected.
pub fn token_bytes(token: TokenId) -> Result<&'static [u8], TokenizerError> {
    encoder()
        .token_bytes(token.value())
        .ok_or(TokenizerError::UnknownToken(token.value()))
}

/// Decode token IDs to raw bytes, rejecting every padded or unknown ID.
pub fn decode_tokens(tokens: &[TokenId]) -> Result<Vec<u8>, TokenizerError> {
    let mut bytes = Vec::new();
    for token in tokens {
        bytes.extend_from_slice(token_bytes(TokenId::new(token.value()))?);
    }
    Ok(bytes)
}

/// Chat and end-of-text stop IDs from the pinned generation settings.
pub fn stop_token_ids() -> [TokenId; 2] {
    [TokenId::new(IM_END_ID), TokenId::new(ENDOFTEXT_ID)]
}

/// Whether an ID terminates chat generation.
pub fn is_stop_token(token: &TokenId) -> bool {
    token.value() == IM_END_ID || token.value() == ENDOFTEXT_ID
}

/// Whether an ID selects a valid vocabulary row rather than a padded row.
pub fn is_valid_token(token: &TokenId) -> bool {
    token.value() < VALID_TOKEN_COUNT
}

fn raw_byte_table() -> &'static [u32; 256] {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [u32::MAX; 256];
        let encoding = encoder();
        for id in 0..encoding.vocab_size() as u32 {
            if let Some(bytes) = encoding.token_bytes(id)
                && bytes.len() == 1
            {
                let index = bytes[0] as usize;
                if table[index] == u32::MAX {
                    table[index] = id;
                }
            }
        }
        table
    })
}

/// The BPE token that contains exactly one raw byte.
pub fn raw_byte_token(byte: u8) -> Result<TokenId, TokenizerError> {
    let id = raw_byte_table()[byte as usize];
    if id == u32::MAX {
        Err(TokenizerError::UnknownToken(u32::from(byte)))
    } else {
        Ok(TokenId::new(id))
    }
}

pub(crate) fn render_as_text(value: &OrderedJson, output: &mut String) {
    match value {
        OrderedJson::String(text) => output.push_str(text),
        other => other.render_json(output),
    }
}

fn parse_arguments(arguments_json: &str) -> Result<Vec<(String, OrderedJson)>, TokenizerError> {
    let trimmed = trim_python(arguments_json);
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let value = OrderedJson::parse(trimmed).map_err(|_| TokenizerError::InvalidArguments)?;
    match value {
        OrderedJson::Object(pairs) => Ok(pairs),
        OrderedJson::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                match item {
                    OrderedJson::Object(inner) => pairs.extend(inner),
                    _ => return Err(TokenizerError::InvalidArguments),
                }
            }
            Ok(pairs)
        }
        _ => Err(TokenizerError::InvalidArguments),
    }
}

/// One assistant tool call in a history message.
#[derive(Debug, PartialEq, Eq)]
pub struct ToolCall {
    id: Option<String>,
    name: String,
    arguments: Vec<(String, OrderedJson)>,
}

impl ToolCall {
    /// Opaque call ID, if attached.
    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    /// Tool function name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Ordered typed JSON arguments.
    pub fn arguments(&self) -> &[(String, OrderedJson)] {
        &self.arguments
    }

    /// Parse JSON arguments while preserving object key order.
    pub fn new(name: impl Into<String>, arguments_json: &str) -> Result<Self, TokenizerError> {
        Ok(Self {
            id: None,
            name: name.into(),
            arguments: parse_arguments(arguments_json)?,
        })
    }

    /// Attach the opaque call ID used to match tool results.
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }
}

/// A normalized function tool definition rendered as Python-style JSON.
#[derive(Debug)]
pub struct Tool {
    rendered: String,
}

impl Tool {
    /// Normalized rendered JSON (wrapped as a function tool).
    pub fn rendered(&self) -> &str {
        &self.rendered
    }

    /// Normalize a bare function schema or wrapped function tool and render it
    /// with the spacing and key order used by the pinned chat encoder.
    pub fn from_json(json: &str) -> Result<Self, TokenizerError> {
        let value = OrderedJson::parse(json.trim()).map_err(|_| TokenizerError::InvalidToolSpec)?;
        let mut pairs = match value {
            OrderedJson::Object(pairs) => pairs,
            _ => return Err(TokenizerError::InvalidToolSpec),
        };
        let has_type_function = pairs.iter().any(|(key, value)| {
            key == "type" && matches!(value, OrderedJson::String(text) if text == "function")
        });
        let function_index = pairs.iter().position(|(key, _)| key == "function");
        let normalized = if has_type_function && function_index.is_some() {
            pairs
        } else if let Some(index) = function_index {
            let (_, function) = pairs.remove(index);
            vec![
                (
                    String::from("type"),
                    OrderedJson::String(String::from("function")),
                ),
                (String::from("function"), function),
            ]
        } else {
            vec![
                (
                    String::from("type"),
                    OrderedJson::String(String::from("function")),
                ),
                (String::from("function"), OrderedJson::Object(pairs)),
            ]
        };
        let mut rendered = String::new();
        OrderedJson::Object(normalized).render_json(&mut rendered);
        Ok(Self { rendered })
    }
}

/// Message roles supported by the Qwen4 chat protocol.
#[derive(Debug, PartialEq, Eq)]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

/// One content part. Qwen only supports text parts, and Muse also images.
pub enum ContentPart {
    Text(String),
    /// The numbers that stand for its tokens.
    Image(Vec<u32>),
    Video,
    Audio,
}

/// Message content: one string or an ordered list of parts.
pub enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

/// One chat message.
pub struct Message {
    role: Role,
    content: Option<Content>,
    reasoning_content: Option<String>,
    tool_calls: Vec<ToolCall>,
    tool_call_id: Option<String>,
}

impl Message {
    /// Construct a message with explicit content.
    pub fn new(role: Role, content: Option<Content>) -> Self {
        Self {
            role,
            content,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// System message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, Some(Content::Text(content.into())))
    }

    /// Developer message, rendered as a system turn.
    pub fn developer(content: impl Into<String>) -> Self {
        Self::new(Role::Developer, Some(Content::Text(content.into())))
    }

    /// User message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, Some(Content::Text(content.into())))
    }

    /// Assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, Some(Content::Text(content.into())))
    }

    /// Tool result message with its association ID.
    pub fn tool(content: impl Into<String>, tool_call_id: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(Content::Text(content.into())),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    /// Attach reasoning content.
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning_content = Some(reasoning.into());
        self
    }

    /// Attach assistant tool calls.
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        self.tool_calls = tool_calls;
        self
    }

    /// Attach a tool result association ID.
    pub fn with_tool_call_id(mut self, tool_call_id: impl Into<String>) -> Self {
        self.tool_call_id = Some(tool_call_id.into());
        self
    }

    pub(crate) fn role_ref(&self) -> &Role {
        &self.role
    }

    pub(crate) fn content(&self) -> Option<&Content> {
        self.content.as_ref()
    }

    pub(crate) fn content_text(&self) -> Result<Vec<&str>, TokenizerError> {
        collect_text_parts(self.content.as_ref())
    }

    pub(crate) fn reasoning_text(&self) -> Option<&str> {
        self.reasoning_content.as_deref()
    }

    pub(crate) fn tool_calls(&self) -> &[ToolCall] {
        &self.tool_calls
    }

    pub(crate) fn tool_call_id(&self) -> Option<&str> {
        self.tool_call_id.as_deref()
    }
}

/// One supported reasoning mode. Only `NonThinking` is implemented.
#[derive(Debug, PartialEq, Eq)]
pub enum ReasoningMode {
    NonThinking,
    Low,
    High,
    XHigh,
}

fn collect_text_parts(content: Option<&Content>) -> Result<Vec<&str>, TokenizerError> {
    let mut parts = Vec::new();
    if let Some(content) = content {
        match content {
            Content::Text(text) => {
                if !text.is_empty() {
                    parts.push(text.as_str());
                }
            }
            Content::Parts(items) => {
                for item in items {
                    match item {
                        ContentPart::Text(text) => {
                            if !text.is_empty() {
                                parts.push(text.as_str());
                            }
                        }
                        ContentPart::Image(_) | ContentPart::Video | ContentPart::Audio => {
                            return Err(TokenizerError::UnsupportedContent);
                        }
                    }
                }
            }
        }
    }
    Ok(parts)
}

fn push_protocol(tokens: &mut Vec<TokenId>, text: &str) {
    if !text.is_empty() {
        tokens.extend(encode_protocol(text));
    }
}

fn push_data(tokens: &mut Vec<TokenId>, text: &str) {
    if !text.is_empty() {
        tokens.extend(encode_ordinary(text));
    }
}

fn is_python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001C}'..='\u{001F}')
}

fn trim_python_start(text: &str) -> &str {
    text.trim_start_matches(is_python_whitespace)
}

fn trim_python_end(text: &str) -> &str {
    text.trim_end_matches(is_python_whitespace)
}

fn trim_python(text: &str) -> &str {
    trim_python_end(trim_python_start(text))
}

fn render_content(
    tokens: &mut Vec<TokenId>,
    content: Option<&Content>,
) -> Result<(), TokenizerError> {
    let parts = collect_text_parts(content)?;
    for part in &parts {
        push_data(tokens, part);
    }
    Ok(())
}

fn render_tools_block(tokens: &mut Vec<TokenId>, tools: &[Tool]) {
    push_protocol(tokens, TOOLS_PROSE_1);
    for tool in tools {
        push_data(tokens, &tool.rendered);
        push_protocol(tokens, "\n");
    }
    push_protocol(tokens, TOOLS_PROSE_2);
    push_protocol(tokens, "<tool_call>\n");
    push_data(tokens, TOOLS_EXAMPLE);
    push_protocol(tokens, "</tool_call>");
}

fn render_instruction_system(tokens: &mut Vec<TokenId>, tools: &[Tool]) {
    push_protocol(tokens, "<|im_start|>system\n");
    push_data(tokens, EFFORT_OFF_INSTRUCTION);
    if !tools.is_empty() {
        push_protocol(tokens, "\n\n");
        render_tools_block(tokens, tools);
    }
    push_protocol(tokens, "<|im_end|>\n");
}

fn render_system(tokens: &mut Vec<TokenId>, message: &Message) -> Result<(), TokenizerError> {
    push_protocol(tokens, "<|im_start|>system\n");
    render_content(tokens, message.content.as_ref())?;
    push_protocol(tokens, "<|im_end|>\n");
    Ok(())
}

fn render_user(tokens: &mut Vec<TokenId>, message: &Message) -> Result<(), TokenizerError> {
    push_protocol(tokens, "<|im_start|>user\n");
    render_content(tokens, message.content.as_ref())?;
    push_protocol(tokens, "<|im_end|>\n");
    Ok(())
}

fn render_tool(tokens: &mut Vec<TokenId>, message: &Message) -> Result<(), TokenizerError> {
    push_protocol(tokens, "<|im_start|>tool\n");
    render_content(tokens, message.content.as_ref())?;
    push_protocol(tokens, "\n<|im_end|>\n");
    Ok(())
}

fn assistant_content_parts(content: Option<&Content>) -> Result<Vec<&str>, TokenizerError> {
    let mut parts = collect_text_parts(content)?;
    let mut drop_count = 0_usize;
    for (index, part) in parts.iter_mut().enumerate() {
        let value = *part;
        let trimmed = trim_python_start(value);
        if trimmed.is_empty() {
            drop_count = index + 1;
        } else {
            *part = trimmed;
            break;
        }
    }
    if drop_count > 0 {
        parts.drain(..drop_count);
    }
    while let Some(last) = parts.last() {
        let value = *last;
        let trimmed = trim_python_end(value);
        if trimmed.is_empty() {
            parts.pop();
        } else {
            let index = parts.len() - 1;
            parts[index] = trimmed;
            break;
        }
    }
    Ok(parts)
}

fn render_assistant(tokens: &mut Vec<TokenId>, message: &Message) -> Result<(), TokenizerError> {
    push_protocol(tokens, "<|im_start|>assistant\n");
    let reasoning = trim_python(message.reasoning_content.as_deref().unwrap_or(""));
    push_protocol(tokens, THINK_OPEN);
    push_data(tokens, reasoning);
    push_protocol(tokens, THINK_CLOSE);
    let content_parts = assistant_content_parts(message.content.as_ref())?;
    for part in content_parts {
        push_data(tokens, part);
    }
    for call in &message.tool_calls {
        push_protocol(tokens, "<tool_call>\n");
        let mut body = String::from("<function=");
        body.push_str(&call.name);
        body.push_str(">\n");
        for (key, value) in &call.arguments {
            body.push_str("<parameter=");
            body.push_str(key);
            body.push_str(">\n");
            render_as_text(value, &mut body);
            body.push_str("\n</parameter>\n");
        }
        body.push_str("</function>\n");
        push_data(tokens, &body);
        push_protocol(tokens, TOOL_CALL_CLOSE);
    }
    push_protocol(tokens, IM_END);
    push_protocol(tokens, "\n");
    Ok(())
}

fn ordered_messages(messages: &[Message]) -> Vec<&Message> {
    let mut ordered = Vec::with_capacity(messages.len());
    let mut id_index: Vec<(&str, usize)> = Vec::new();
    let mut index = 0_usize;
    while index < messages.len() {
        let message = &messages[index];
        match message.role {
            Role::Assistant => {
                id_index.clear();
                for (position, call) in message.tool_calls.iter().enumerate() {
                    if let Some(id) = call.id.as_deref()
                        && !id_index.iter().any(|(existing, _)| *existing == id)
                    {
                        id_index.push((id, position));
                    }
                }
                ordered.push(message);
                index += 1;
            }
            Role::Tool => {
                let start = index;
                while index < messages.len() && messages[index].role == Role::Tool {
                    index += 1;
                }
                let run = &messages[start..index];
                let mut matched = Vec::with_capacity(run.len());
                let mut unresolved = false;
                for (offset, tool_message) in run.iter().enumerate() {
                    let position = tool_message.tool_call_id.as_deref().and_then(|id| {
                        id_index
                            .iter()
                            .find(|(existing, _)| *existing == id)
                            .map(|(_, position)| *position)
                    });
                    if let Some(position) = position {
                        matched.push((position, offset, tool_message));
                    } else {
                        unresolved = true;
                        break;
                    }
                }
                if unresolved {
                    for tool_message in run {
                        ordered.push(tool_message);
                    }
                } else {
                    matched.sort_by_key(|(position, offset, _)| (*position, *offset));
                    for (_, _, tool_message) in matched {
                        ordered.push(tool_message);
                    }
                }
            }
            _ => {
                ordered.push(message);
                index += 1;
            }
        }
    }
    ordered
}

/// Encode a chat conversation in the pinned non-thinking inference mode.
pub fn encode_chat(messages: &[Message], tools: &[Tool]) -> Result<Vec<TokenId>, TokenizerError> {
    encode_chat_with_mode(messages, tools, ReasoningMode::NonThinking)
}

/// Encode a chat conversation with an explicit reasoning mode.
pub fn encode_chat_with_mode(
    messages: &[Message],
    tools: &[Tool],
    mode: ReasoningMode,
) -> Result<Vec<TokenId>, TokenizerError> {
    if mode != ReasoningMode::NonThinking {
        return Err(TokenizerError::UnsupportedMode);
    }
    let ordered = ordered_messages(messages);
    let mut tokens = Vec::new();
    render_instruction_system(&mut tokens, tools);
    for message in ordered {
        match message.role {
            Role::System | Role::Developer => render_system(&mut tokens, message)?,
            Role::User => render_user(&mut tokens, message)?,
            Role::Assistant => render_assistant(&mut tokens, message)?,
            Role::Tool => render_tool(&mut tokens, message)?,
        }
    }
    push_protocol(&mut tokens, "<|im_start|>assistant\n");
    push_protocol(&mut tokens, THINK_OPEN);
    push_protocol(&mut tokens, THINK_CLOSE);
    Ok(tokens)
}

/// Incremental UTF-8 decoder for token-by-token or arbitrary byte chunks.
pub struct Utf8Decoder {
    pending: Vec<u8>,
}

impl Utf8Decoder {
    /// Create an empty decoder.
    pub const fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Feed one token's bytes.
    pub fn push_token(
        &mut self,
        token: TokenId,
        output: &mut String,
    ) -> Result<(), TokenizerError> {
        let bytes = token_bytes(token)?;
        self.push_bytes(bytes, output)
    }

    /// Feed arbitrary bytes, emitting only complete UTF-8 scalar values.
    pub fn push_bytes(&mut self, bytes: &[u8], output: &mut String) -> Result<(), TokenizerError> {
        self.pending.extend_from_slice(bytes);
        match core::str::from_utf8(&self.pending) {
            Ok(text) => {
                output.push_str(text);
                self.pending.clear();
                Ok(())
            }
            Err(error) => {
                let valid = error.valid_up_to();
                if valid > 0 {
                    let prefix = core::str::from_utf8(&self.pending[..valid])
                        .expect("valid_up_to is a UTF-8 boundary");
                    output.push_str(prefix);
                    self.pending.drain(..valid);
                }
                if error.error_len().is_some() {
                    self.pending.clear();
                    Err(TokenizerError::InvalidUtf8)
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Require that no incomplete trailing sequence remains.
    pub fn finish(&mut self) -> Result<(), TokenizerError> {
        if self.pending.is_empty() {
            Ok(())
        } else {
            self.pending.clear();
            Err(TokenizerError::IncompleteUtf8)
        }
    }
}

impl Default for Utf8Decoder {
    fn default() -> Self {
        Self::new()
    }
}
