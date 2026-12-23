//! Server-sent event envelopes and collection helpers.

use crate::api::{CompletionDiagnostics, push_json_string};
use crate::json::JsonValue;

#[derive(Debug, PartialEq, Eq)]
pub struct SseError;

pub struct SseSummary {
    pub content: String,
    pub tool_calls: Vec<(String, String, String)>,
    pub finish_reason: Option<String>,
    pub usage: Option<(usize, usize, usize)>,
    pub errors: usize,
    pub done_count: usize,
    pub events: usize,
}

fn begin_chunk(id: &str, created: u64, model: &str, first: bool) -> String {
    let mut output = String::from("data: {\"id\":");
    push_json_string(id, &mut output);
    output.push_str(",\"object\":\"chat.completion.chunk\"");
    output.push_str(",\"created\":");
    output.push_str(&created.to_string());
    output.push_str(",\"model\":");
    push_json_string(model, &mut output);
    output.push_str(",\"choices\":[{\"index\":0,\"delta\":{");
    if first {
        output.push_str("\"role\":\"assistant\",");
    }
    output
}

pub fn render_reasoning_chunk(
    id: &str,
    created: u64,
    model: &str,
    reasoning: &str,
    first: bool,
) -> String {
    let mut output = begin_chunk(id, created, model, first);
    output.push_str("\"reasoning_content\":");
    push_json_string(reasoning, &mut output);
    output.push_str("},\"finish_reason\":null}]}\n\n");
    output
}

pub fn render_content_chunk(
    id: &str,
    created: u64,
    model: &str,
    content: &str,
    first: bool,
    finish_reason: Option<&str>,
    usage: Option<&crate::api::Usage>,
) -> String {
    let mut output = begin_chunk(id, created, model, first);
    output.push_str("\"content\":");
    push_json_string(content, &mut output);
    output.push_str("},\"finish_reason\":");
    match finish_reason {
        Some(reason) => push_json_string(reason, &mut output),
        None => output.push_str("null"),
    }
    output.push_str("}]");
    append_usage(&mut output, usage);
    output.push_str("}\n\n");
    output
}

pub fn render_tool_chunk(
    id: &str,
    created: u64,
    model: &str,
    index: usize,
    tool: &crate::api::ResponseToolCall,
    first: bool,
) -> String {
    let mut output = begin_chunk(id, created, model, first);
    output.push_str("\"tool_calls\":[{\"index\":");
    output.push_str(&index.to_string());
    output.push_str(",\"id\":");
    push_json_string(&tool.id, &mut output);
    output.push_str(",\"type\":\"function\",\"function\":{\"name\":");
    push_json_string(&tool.name, &mut output);
    output.push_str(",\"arguments\":");
    push_json_string(&tool.arguments, &mut output);
    output.push_str("}}]},\"finish_reason\":null}]}\n\n");
    output
}

fn append_usage(output: &mut String, usage: Option<&crate::api::Usage>) {
    if let Some(usage) = usage {
        output.push_str(",\"usage\":{\"prompt_tokens\":");
        output.push_str(&usage.prompt_tokens.to_string());
        output.push_str(",\"completion_tokens\":");
        output.push_str(&usage.completion_tokens.to_string());
        output.push_str(",\"total_tokens\":");
        output.push_str(&usage.total_tokens.to_string());
        output.push('}');
    }
}

pub fn collect_sse(reply: &str) -> Result<SseSummary, SseError> {
    let mut summary = SseSummary {
        content: String::new(),
        tool_calls: Vec::new(),
        finish_reason: None,
        usage: None,
        errors: 0,
        done_count: 0,
        events: 0,
    };
    for block in reply.split("\n\n") {
        let block = block.trim();
        if block.is_empty() {
            continue;
        }
        let Some(data) = block.strip_prefix("data: ") else {
            return Err(SseError);
        };
        if data == "[DONE]" {
            summary.done_count += 1;
            continue;
        }
        let parsed = JsonValue::parse(data).map_err(|_| SseError)?;
        let fields = parsed.into_object().ok_or(SseError)?;
        summary.events += 1;
        if fields.contains_key("error") {
            summary.errors += 1;
            continue;
        }
        if let Some(JsonValue::Array(choices)) = fields.get("choices") {
            for choice in choices {
                if let JsonValue::Object(choice) = choice {
                    if let Some(JsonValue::String(reason)) = choice.get("finish_reason") {
                        summary.finish_reason = Some(String::from(reason.as_str()));
                    }
                    if let Some(JsonValue::Object(delta)) = choice.get("delta") {
                        if let Some(JsonValue::String(text)) = delta.get("content") {
                            summary.content.push_str(text);
                        }
                        if let Some(JsonValue::Array(tools)) = delta.get("tool_calls") {
                            for tool in tools {
                                if let JsonValue::Object(tool) = tool {
                                    let function = match tool.get("function") {
                                        Some(JsonValue::Object(function)) => Some(function),
                                        _ => None,
                                    };
                                    let id = match tool.get("id") {
                                        Some(JsonValue::String(value)) => value.as_str(),
                                        _ => "",
                                    };
                                    let name = function
                                        .and_then(|function| function.get("name"))
                                        .and_then(|value| match value {
                                            JsonValue::String(name) => Some(name.as_str()),
                                            _ => None,
                                        })
                                        .unwrap_or("");
                                    let arguments = function
                                        .and_then(|function| function.get("arguments"))
                                        .and_then(|value| match value {
                                            JsonValue::String(arguments) => {
                                                Some(arguments.as_str())
                                            }
                                            _ => None,
                                        })
                                        .unwrap_or("");
                                    summary.tool_calls.push((
                                        id.to_string(),
                                        name.to_string(),
                                        arguments.to_string(),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(JsonValue::Object(usage)) = fields.get("usage") {
            let prompt = match usage.get("prompt_tokens") {
                Some(JsonValue::Number(value)) => value.parse().unwrap_or(0),
                _ => 0,
            };
            let completion = match usage.get("completion_tokens") {
                Some(JsonValue::Number(value)) => value.parse().unwrap_or(0),
                _ => 0,
            };
            let total = match usage.get("total_tokens") {
                Some(JsonValue::Number(value)) => value.parse().unwrap_or(0),
                _ => 0,
            };
            summary.usage = Some((prompt, completion, total));
        }
    }
    Ok(summary)
}

pub fn render_diagnostics_chunk(diagnostics: &CompletionDiagnostics) -> String {
    let mut output = String::from("data: {\"breeze_diagnostics\":");
    output.push_str(&diagnostics.render());
    output.push_str("}\n\n");
    output
}
