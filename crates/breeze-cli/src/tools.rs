//! Constrained Qwen native tool-call compilation and parsing.

use std::collections::BTreeMap;
use std::fmt;

use breeze_models::qwen4::tools::match_result;
use breeze_models::qwen4::tools::{Choice, ToolArgument, ToolCall, ToolResult};

use crate::grammar::{Constraint, ConstraintError, TokenTable};
use crate::json::OrderedJson;
use crate::tokenizer::{TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID, TokenId, Tool, decode_tokens};

#[derive(Debug, PartialEq, Eq)]
pub enum ToolError {
    EmptyTools,
    InvalidTool,
    DuplicateTool,
    UnknownTool,
    NamedChoiceMissing,
    CallsDisallowed,
    WrongTool,
    Malformed,
    Truncated,
    ExtraProperty,
    InvalidArguments,
    ConflictResponseSchema,
    UnknownCallId,
    DuplicateResult,
    MissingCallId,
    Constraint(ConstraintError),
}

impl fmt::Display for ToolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTools => formatter.write_str("no tools were provided"),
            Self::InvalidTool => formatter.write_str("tool definition is invalid"),
            Self::DuplicateTool => formatter.write_str("duplicate tool name"),
            Self::UnknownTool => formatter.write_str("tool name is not declared"),
            Self::NamedChoiceMissing => formatter.write_str("named tool choice is not declared"),
            Self::CallsDisallowed => formatter.write_str("tool calls are disallowed by choice"),
            Self::WrongTool => formatter.write_str("tool call does not match named choice"),
            Self::Malformed => formatter.write_str("native tool call is malformed"),
            Self::Truncated => formatter.write_str("native tool call is truncated"),
            Self::ExtraProperty => formatter.write_str("tool argument is not declared"),
            Self::InvalidArguments => formatter.write_str("tool arguments are invalid"),
            Self::ConflictResponseSchema => {
                formatter.write_str("tools and response schema cannot both be constrained")
            }
            Self::UnknownCallId => formatter.write_str("tool result call ID is unknown"),
            Self::DuplicateResult => formatter.write_str("duplicate tool result call ID"),
            Self::MissingCallId => formatter.write_str("outstanding tool call has no ID"),
            Self::Constraint(error) => write!(formatter, "tool constraint failed: {error}"),
        }
    }
}

impl std::error::Error for ToolError {}

impl From<ConstraintError> for ToolError {
    fn from(error: ConstraintError) -> Self {
        Self::Constraint(error)
    }
}

struct CompiledTool {
    name: String,
    schema_text: String,
}

/// Compiled tool grammar: declared names, strict parameter schemas and choice.
pub struct ToolGrammar {
    tools: Vec<CompiledTool>,
    choice: Choice,
}

fn dummy_constraint(schema_text: &str) -> Result<Constraint, ToolError> {
    Constraint::new(schema_text, TokenTable::from_bytes(vec![Vec::new()]), 0)
        .map_err(ToolError::from)
}

fn parse_tool(tool: &Tool) -> Result<CompiledTool, ToolError> {
    let parsed = OrderedJson::parse(tool.rendered()).map_err(|_| ToolError::InvalidTool)?;
    let pairs = match parsed {
        OrderedJson::Object(pairs) => pairs,
        _ => return Err(ToolError::InvalidTool),
    };
    let function = pairs
        .iter()
        .find(|(key, _)| key == "function")
        .map(|(_, value)| value)
        .ok_or(ToolError::InvalidTool)?;
    let function_pairs = match function {
        OrderedJson::Object(pairs) => pairs,
        _ => return Err(ToolError::InvalidTool),
    };
    let name = function_pairs
        .iter()
        .find(|(key, _)| key == "name")
        .and_then(|(_, value)| match value {
            OrderedJson::String(name) => Some(name.as_str()),
            _ => None,
        })
        .ok_or(ToolError::InvalidTool)?;
    if name.is_empty() {
        return Err(ToolError::InvalidTool);
    }
    let parameters = function_pairs
        .iter()
        .find(|(key, _)| key == "parameters")
        .map(|(_, value)| value)
        .ok_or(ToolError::InvalidTool)?;
    let mut schema_text = String::new();
    parameters.render_json(&mut schema_text);
    let _ = dummy_constraint(&schema_text)?;
    Ok(CompiledTool {
        name: String::from(name),
        schema_text,
    })
}

/// Compile declared tools and a choice into a strict tool grammar.
pub fn compile_tools(tools: &[Tool], choice: Choice) -> Result<ToolGrammar, ToolError> {
    let mut compiled = Vec::with_capacity(tools.len());
    for tool in tools {
        let parsed = parse_tool(tool)?;
        if compiled
            .iter()
            .any(|existing: &CompiledTool| existing.name == parsed.name)
        {
            return Err(ToolError::DuplicateTool);
        }
        compiled.push(parsed);
    }
    match &choice {
        Choice::Named(name) => {
            if !compiled.iter().any(|tool| tool.name == *name) {
                return Err(ToolError::NamedChoiceMissing);
            }
        }
        Choice::None => {}
        Choice::Auto | Choice::Required => {
            if compiled.is_empty() {
                return Err(ToolError::EmptyTools);
            }
        }
    }
    Ok(ToolGrammar {
        tools: compiled,
        choice,
    })
}

impl ToolGrammar {
    pub fn choice(&self) -> &Choice {
        &self.choice
    }

    pub fn names(&self) -> Vec<&str> {
        self.tools.iter().map(|tool| tool.name.as_str()).collect()
    }

    pub fn check_response_schema(&self, response_schema: Option<&str>) -> Result<(), ToolError> {
        if let Some(schema) = response_schema {
            let _ = dummy_constraint(schema)?;
            if !matches!(self.choice, Choice::None) {
                return Err(ToolError::ConflictResponseSchema);
            }
        }
        Ok(())
    }

    fn tool(&self, name: &str) -> Result<&CompiledTool, ToolError> {
        self.tools
            .iter()
            .find(|tool| tool.name == name)
            .ok_or(ToolError::UnknownTool)
    }

    fn check_choice(&self, name: &str) -> Result<(), ToolError> {
        match &self.choice {
            Choice::None => Err(ToolError::CallsDisallowed),
            Choice::Named(expected) if expected != name => Err(ToolError::WrongTool),
            Choice::Named(_) | Choice::Auto | Choice::Required => Ok(()),
        }
    }

    /// Build a JSON-schema Constraint for one tool's parameter object.
    pub fn arguments_constraint(
        &self,
        name: &str,
        table: TokenTable,
        eos_token: u32,
    ) -> Result<Constraint, ToolError> {
        let tool = self.tool(name)?;
        Constraint::new(&tool.schema_text, table, eos_token).map_err(ToolError::from)
    }

    /// Validate a JSON arguments object for a tool and convert to typed values.
    pub fn validate_json_call(
        &self,
        name: &str,
        arguments_json: &str,
    ) -> Result<ToolCall, ToolError> {
        let tool = self.tool(name)?;
        self.check_choice(name)?;
        let parsed = OrderedJson::parse(arguments_json).map_err(|_| ToolError::InvalidArguments)?;
        let pairs = match parsed {
            OrderedJson::Object(pairs) => pairs,
            _ => return Err(ToolError::InvalidArguments),
        };
        let constraint = dummy_constraint(&tool.schema_text)?;
        constraint
            .validate_value(arguments_json.as_bytes())
            .map_err(|_| ToolError::InvalidArguments)?;
        let schema = OrderedJson::parse(&tool.schema_text).map_err(|_| ToolError::InvalidTool)?;
        let properties = schema_properties(&schema)?;
        let mut arguments = BTreeMap::new();
        for (key, value) in pairs {
            if arguments.contains_key(&key) {
                return Err(ToolError::InvalidArguments);
            }
            let property = properties
                .iter()
                .find(|(property, _)| property == &key)
                .map(|(_, value)| value)
                .ok_or(ToolError::ExtraProperty)?;
            arguments.insert(key, convert_json_with_schema(property, value)?);
        }
        Ok(ToolCall::new(String::from(name), arguments))
    }

    fn validate_native_call(
        &self,
        name: &str,
        raw_arguments: &[(String, String)],
    ) -> Result<ToolCall, ToolError> {
        let tool = self.tool(name)?;
        self.check_choice(name)?;
        let schema = OrderedJson::parse(&tool.schema_text).map_err(|_| ToolError::InvalidTool)?;
        let schema_pairs = match schema {
            OrderedJson::Object(pairs) => pairs,
            _ => return Err(ToolError::InvalidTool),
        };
        let properties = schema_pairs
            .iter()
            .find(|(key, _)| key == "properties")
            .and_then(|(_, value)| match value {
                OrderedJson::Object(properties) => Some(properties),
                _ => None,
            })
            .ok_or(ToolError::InvalidTool)?;
        let mut arguments = BTreeMap::new();
        for (key, raw) in raw_arguments {
            if arguments.contains_key(key) {
                return Err(ToolError::InvalidArguments);
            }
            let property = properties
                .iter()
                .find(|(property, _)| property == key)
                .map(|(_, value)| value)
                .ok_or(ToolError::ExtraProperty)?;
            let converted = parse_native_value(property, raw)?;
            arguments.insert(String::from(key.as_str()), converted);
        }
        let call = ToolCall::new(String::from(name), arguments);
        let mut arguments_json = String::from("{");
        for (index, (key, value)) in call.arguments.iter().enumerate() {
            if index > 0 {
                arguments_json.push(',');
            }
            render_json_string(key, &mut arguments_json);
            arguments_json.push(':');
            arguments_json.push_str(&value.json_text());
        }
        arguments_json.push('}');
        let constraint = dummy_constraint(&tool.schema_text)?;
        constraint
            .validate_value(arguments_json.as_bytes())
            .map_err(|_| ToolError::InvalidArguments)?;
        Ok(call)
    }

    /// Parse one complete native Qwen tool call using this grammar's tools and
    /// choice, without rebuilding schemas per call.
    pub fn parse_call(&self, tokens: &[TokenId]) -> Result<ToolCall, ToolError> {
        let (name, raw_arguments) = parse_native_tokens(tokens)?;
        self.validate_native_call(&name, &raw_arguments)
    }
}

fn render_json_string(value: &str, output: &mut String) {
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            control if control < '\u{20}' => {
                output.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => output.push(other),
        }
    }
    output.push('"');
}

fn enum_contains(schema: &OrderedJson, value: &OrderedJson) -> bool {
    match schema {
        OrderedJson::Object(pairs) => pairs
            .iter()
            .find(|(key, _)| key == "enum")
            .and_then(|(_, enum_value)| match enum_value {
                OrderedJson::Array(items) => Some(items.iter().any(|item| item == value)),
                _ => None,
            })
            .unwrap_or(false),
        _ => false,
    }
}

fn parse_native_value(schema: &OrderedJson, raw: &str) -> Result<ToolArgument, ToolError> {
    let declared = schema_type(schema);
    match declared {
        Some("string") => Ok(ToolArgument::String(String::from(raw))),
        None => match OrderedJson::parse(raw) {
            Ok(parsed)
                if !matches!(parsed, OrderedJson::String(_)) && enum_contains(schema, &parsed) =>
            {
                convert_json_with_schema(schema, parsed)
            }
            _ => Ok(ToolArgument::String(String::from(raw))),
        },
        Some(_) => {
            let parsed = OrderedJson::parse(raw).map_err(|_| ToolError::InvalidArguments)?;
            convert_json_with_schema(schema, parsed)
        }
    }
}

fn valid_integer(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let mut index = 0;
    if bytes.first() == Some(&b'-') {
        index = 1;
    }
    if index >= bytes.len() {
        return false;
    }
    if bytes[index] == b'0' {
        return index + 1 == bytes.len();
    }
    if !(b'1'..=b'9').contains(&bytes[index]) {
        return false;
    }
    index += 1;
    while index < bytes.len() {
        if !bytes[index].is_ascii_digit() {
            return false;
        }
        index += 1;
    }
    true
}

fn schema_properties(schema: &OrderedJson) -> Result<&[(String, OrderedJson)], ToolError> {
    match schema {
        OrderedJson::Object(pairs) => pairs
            .iter()
            .find(|(key, _)| key == "properties")
            .and_then(|(_, value)| match value {
                OrderedJson::Object(properties) => Some(properties.as_slice()),
                _ => None,
            })
            .ok_or(ToolError::InvalidTool),
        _ => Err(ToolError::InvalidTool),
    }
}

fn schema_type(schema: &OrderedJson) -> Option<&str> {
    match schema {
        OrderedJson::Object(pairs) => {
            pairs
                .iter()
                .find(|(key, _)| key == "type")
                .and_then(|(_, value)| match value {
                    OrderedJson::String(name) => Some(name.as_str()),
                    _ => None,
                })
        }
        _ => None,
    }
}

fn convert_json_with_schema(
    schema: &OrderedJson,
    value: OrderedJson,
) -> Result<ToolArgument, ToolError> {
    let declared = schema_type(schema);
    match declared {
        Some("string") => match value {
            OrderedJson::String(text) => Ok(ToolArgument::String(text)),
            _ => Err(ToolError::InvalidArguments),
        },
        Some("integer") => match value {
            OrderedJson::Number(text) if valid_integer(&text) => Ok(ToolArgument::Integer(text)),
            _ => Err(ToolError::InvalidArguments),
        },
        Some("number") => match value {
            OrderedJson::Number(text) => Ok(ToolArgument::Number(text)),
            _ => Err(ToolError::InvalidArguments),
        },
        Some("boolean") => match value {
            OrderedJson::Bool(flag) => Ok(ToolArgument::Boolean(flag)),
            _ => Err(ToolError::InvalidArguments),
        },
        Some("array") => {
            let items = match schema {
                OrderedJson::Object(pairs) => pairs
                    .iter()
                    .find(|(key, _)| key == "items")
                    .map(|(_, value)| value)
                    .ok_or(ToolError::InvalidTool)?,
                _ => return Err(ToolError::InvalidTool),
            };
            match value {
                OrderedJson::Array(values) => {
                    let mut converted = Vec::with_capacity(values.len());
                    for item in values {
                        converted.push(convert_json_with_schema(items, item)?);
                    }
                    Ok(ToolArgument::Array(converted))
                }
                _ => Err(ToolError::InvalidArguments),
            }
        }
        Some("object") => {
            let properties = schema_properties(schema)?;
            match value {
                OrderedJson::Object(pairs) => {
                    let mut converted = Vec::with_capacity(pairs.len());
                    for (key, item) in pairs {
                        let property = properties
                            .iter()
                            .find(|(property, _)| property == &key)
                            .map(|(_, value)| value)
                            .ok_or(ToolError::ExtraProperty)?;
                        converted.push((key, convert_json_with_schema(property, item)?));
                    }
                    Ok(ToolArgument::Object(converted))
                }
                _ => Err(ToolError::InvalidArguments),
            }
        }
        None => convert_json_typeless(value),
        _ => Err(ToolError::InvalidTool),
    }
}

fn convert_json_typeless(value: OrderedJson) -> Result<ToolArgument, ToolError> {
    match value {
        OrderedJson::String(text) => Ok(ToolArgument::String(text)),
        OrderedJson::Bool(flag) => Ok(ToolArgument::Boolean(flag)),
        OrderedJson::Number(text) => {
            if valid_integer(&text) {
                Ok(ToolArgument::Integer(text))
            } else {
                Ok(ToolArgument::Number(text))
            }
        }
        OrderedJson::Null => Ok(ToolArgument::Null),
        OrderedJson::Array(items) => {
            let mut converted = Vec::with_capacity(items.len());
            for item in items {
                converted.push(convert_json_typeless(item)?);
            }
            Ok(ToolArgument::Array(converted))
        }
        OrderedJson::Object(pairs) => {
            let mut converted = Vec::with_capacity(pairs.len());
            for (key, item) in pairs {
                converted.push((key, convert_json_typeless(item)?));
            }
            Ok(ToolArgument::Object(converted))
        }
    }
}

/// Parse one complete native Qwen `<tool_call>` token sequence into a typed call
/// using a Named choice for the parsed tool name.
fn parse_native_tokens(tokens: &[TokenId]) -> Result<(String, Vec<(String, String)>), ToolError> {
    if tokens.is_empty() {
        return Err(ToolError::Truncated);
    }
    if tokens[0].value() != TOOL_CALL_OPEN_ID {
        return Err(ToolError::Malformed);
    }
    if tokens[tokens.len() - 1].value() != TOOL_CALL_CLOSE_ID {
        if tokens
            .iter()
            .any(|token| token.value() == TOOL_CALL_CLOSE_ID)
        {
            return Err(ToolError::Malformed);
        }
        return Err(ToolError::Truncated);
    }
    let bytes = decode_tokens(&tokens[1..tokens.len() - 1]).map_err(|_| ToolError::Malformed)?;
    let text = String::from_utf8(bytes).map_err(|_| ToolError::Malformed)?;
    let rest = text
        .strip_prefix("\n<function=")
        .ok_or(ToolError::Malformed)?;
    let name_end = rest.find(">\n").ok_or(ToolError::Malformed)?;
    let name = &rest[..name_end];
    if name.is_empty() {
        return Err(ToolError::Malformed);
    }
    let mut rest = &rest[name_end + 2..];
    let mut raw_arguments: Vec<(String, String)> = Vec::new();
    loop {
        if let Some(after) = rest.strip_prefix("</function>\n") {
            if !after.is_empty() {
                return Err(ToolError::Malformed);
            }
            break;
        }
        let after_parameter = rest
            .strip_prefix("<parameter=")
            .ok_or(ToolError::Malformed)?;
        let key_end = after_parameter.find(">\n").ok_or(ToolError::Malformed)?;
        let key = &after_parameter[..key_end];
        if key.is_empty() {
            return Err(ToolError::Malformed);
        }
        let after_key = &after_parameter[key_end + 2..];
        let value_end = after_key
            .find("\n</parameter>\n")
            .ok_or(ToolError::Malformed)?;
        let value = &after_key[..value_end];
        raw_arguments.push((String::from(key), String::from(value)));
        rest = &after_key[value_end + "\n</parameter>\n".len()..];
    }
    Ok((String::from(name), raw_arguments))
}

/// Parse one complete native `<tool_call>` token sequence using a Named choice.
pub fn parse_call(tokens: &[TokenId], tools: &[Tool]) -> Result<ToolCall, ToolError> {
    let (name, _) = parse_native_tokens(tokens)?;
    let grammar =
        compile_tools(tools, Choice::Named(String::from(name.as_str()))).map_err(|error| {
            if error == ToolError::NamedChoiceMissing {
                ToolError::UnknownTool
            } else {
                error
            }
        })?;
    grammar.parse_call(tokens)
}

/// Match a tool result to the single outstanding call.
pub fn match_tool_result<'a>(
    outstanding: &ToolCall,
    results: &'a [ToolResult],
) -> Result<&'a str, ToolError> {
    match_result(outstanding, results).map_err(|error| match error {
        breeze_models::qwen4::tools::ToolMatchError::MissingCallId => ToolError::MissingCallId,
        breeze_models::qwen4::tools::ToolMatchError::UnknownCallId => ToolError::UnknownCallId,
        breeze_models::qwen4::tools::ToolMatchError::DuplicateResult => ToolError::DuplicateResult,
    })
}
