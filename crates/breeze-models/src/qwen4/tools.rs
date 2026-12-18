//! Typed Qwen tool-call values and call/result matching.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

/// Tool-call choice for one response.
#[derive(Debug, PartialEq, Eq)]
pub enum Choice {
    Auto,
    Required,
    None,
    Named(String),
}

/// Typed argument value preserved after validation.
#[derive(Debug, PartialEq, Eq)]
pub enum ToolArgument {
    String(String),
    Integer(String),
    Number(String),
    Boolean(bool),
    Null,
    Array(Vec<ToolArgument>),
    Object(Vec<(String, ToolArgument)>),
}

impl ToolArgument {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// Render JSON text with strings escaped and numbers kept lexical.
    pub fn json_text(&self) -> String {
        let mut output = String::new();
        self.render_json(&mut output);
        output
    }

    fn render_json(&self, output: &mut String) {
        match self {
            Self::String(value) => render_string(value, output),
            Self::Integer(value) | Self::Number(value) => output.push_str(value),
            Self::Boolean(value) => output.push_str(if *value { "true" } else { "false" }),
            Self::Null => output.push_str("null"),
            Self::Array(items) => {
                output.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        output.push(',');
                    }
                    item.render_json(output);
                }
                output.push(']');
            }
            Self::Object(pairs) => {
                output.push('{');
                for (index, (key, value)) in pairs.iter().enumerate() {
                    if index > 0 {
                        output.push(',');
                    }
                    render_string(key, output);
                    output.push(':');
                    value.render_json(output);
                }
                output.push('}');
            }
        }
    }
}

impl PartialEq<&str> for ToolArgument {
    fn eq(&self, other: &&str) -> bool {
        matches!(self, Self::String(value) if value == other)
    }
}

fn render_string(value: &str, output: &mut String) {
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            control if control < '\u{20}' => {
                output.push_str("\\u");
                let code = control as u32;
                output.push_str(&format_u16(code as u16));
            }
            other => output.push(other),
        }
    }
    output.push('"');
}

fn format_u16(value: u16) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(4);
    for shift in [12_u32, 8, 4, 0] {
        text.push(DIGITS[((value >> shift) & 0x0f) as usize] as char);
    }
    text
}

/// Parsed and validated tool call.
#[derive(Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: BTreeMap<String, ToolArgument>,
}

impl ToolCall {
    pub fn new(name: String, arguments: BTreeMap<String, ToolArgument>) -> Self {
        Self {
            id: None,
            name,
            arguments,
        }
    }

    pub fn with_id(mut self, id: String) -> Self {
        self.id = Some(id);
        self
    }
}

/// External tool result associated with an opaque call ID.
#[derive(Debug, PartialEq, Eq)]
pub struct ToolResult {
    pub call_id: String,
    pub content: String,
}

/// Match one result to the single outstanding call, rejecting unknown or
/// duplicate result IDs. Tool execution itself remains external.
pub fn match_result<'a>(
    outstanding: &ToolCall,
    results: &'a [ToolResult],
) -> Result<&'a str, ToolMatchError> {
    let id = outstanding
        .id
        .as_deref()
        .ok_or(ToolMatchError::MissingCallId)?;
    let mut matched: Option<&ToolResult> = None;
    for result in results {
        if result.call_id == id {
            if matched.is_some() {
                return Err(ToolMatchError::DuplicateResult);
            }
            matched = Some(result);
        }
    }
    match matched {
        Some(result) => Ok(result.content.as_str()),
        None => Err(ToolMatchError::UnknownCallId),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ToolMatchError {
    MissingCallId,
    UnknownCallId,
    DuplicateResult,
}
