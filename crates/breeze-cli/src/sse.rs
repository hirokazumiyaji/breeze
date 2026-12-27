//! Server-sent event envelopes and collection helpers.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::api::{ApiError, ChatRequest, ChatResponse, parse_chat_request, push_json_string};
#[cfg(test)]
use crate::api::{CompletionDiagnostics, Usage};
use crate::json::JsonValue;
use crate::serve::{Completion, OutputEvent, Protocol};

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

/// An event with a name, which its data repeats.
pub(crate) fn event(kind: &str, fields: &str) -> String {
    format!("event: {kind}\ndata: {{\"type\":\"{kind}\"{fields}}}\n\n")
}

/// The route `/v1/chat/completions`.
pub struct ChatCompletions {
    id: String,
    created: u64,
    model: String,
    diagnostics: bool,
    begun: bool,
    calls: usize,
}

impl ChatCompletions {
    fn begin_chunk(&mut self) -> String {
        let mut output = String::from("data: {\"id\":");
        push_json_string(&self.id, &mut output);
        output.push_str(",\"object\":\"chat.completion.chunk\"");
        output.push_str(",\"created\":");
        output.push_str(&self.created.to_string());
        output.push_str(",\"model\":");
        push_json_string(&self.model, &mut output);
        output.push_str(",\"choices\":[{\"index\":0,\"delta\":{");
        if !self.begun {
            output.push_str("\"role\":\"assistant\",");
            self.begun = true;
        }
        output
    }
}

impl Protocol for ChatCompletions {
    fn parse(body: &[u8], model: &str) -> Result<ChatRequest, ApiError> {
        parse_chat_request(body, model)
    }

    fn new(id: u64, request: &ChatRequest) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        Self {
            id: format!("chatcmpl-{id}"),
            created: now.map_or(0, |now| now.as_secs()),
            model: String::from(&request.model),
            diagnostics: request.diagnostics,
            begun: false,
            calls: 0,
        }
    }

    fn next(&mut self, event: &OutputEvent) -> String {
        let mut output = self.begin_chunk();
        match event {
            OutputEvent::Reasoning(text) => {
                output.push_str("\"reasoning_content\":");
                push_json_string(text, &mut output);
            }
            OutputEvent::Content(text) => {
                output.push_str("\"content\":");
                push_json_string(text, &mut output);
            }
            OutputEvent::ToolCall(call) => {
                output.push_str("\"tool_calls\":[{\"index\":");
                output.push_str(&self.calls.to_string());
                output.push_str(",\"id\":");
                push_json_string(&call.id, &mut output);
                output.push_str(",\"type\":\"function\",\"function\":{\"name\":");
                push_json_string(&call.name, &mut output);
                output.push_str(",\"arguments\":");
                push_json_string(&call.arguments, &mut output);
                output.push_str("}}]");
                self.calls += 1;
            }
        }
        output.push_str("},\"finish_reason\":null}]}\n\n");
        output
    }

    fn end(&mut self, completion: &Completion) -> String {
        let mut output = self.begin_chunk();
        output.push_str("\"content\":\"\"},\"finish_reason\":");
        push_json_string(&completion.finish_reason, &mut output);
        let usage = &completion.usage;
        output.push_str("}],\"usage\":{\"prompt_tokens\":");
        output.push_str(&usage.prompt_tokens.to_string());
        output.push_str(",\"completion_tokens\":");
        output.push_str(&usage.completion_tokens.to_string());
        output.push_str(",\"total_tokens\":");
        output.push_str(&usage.total_tokens.to_string());
        output.push_str("}}\n\n");
        if self.diagnostics
            && let Some(diagnostics) = &completion.diagnostics
        {
            output.push_str("data: {\"breeze_diagnostics\":");
            output.push_str(&diagnostics.render());
            output.push_str("}\n\n");
        }
        output.push_str("data: [DONE]\n\n");
        output
    }

    fn error(error: &ApiError) -> String {
        error.render()
    }

    fn failure(error: &ApiError) -> String {
        format!("data: {}\n\n", error.render())
    }

    fn whole(self, events: Vec<OutputEvent>, completion: Completion) -> String {
        let mut content = String::new();
        let mut reasoning_content = String::new();
        let mut tool_calls = Vec::new();
        for event in events {
            match event {
                OutputEvent::Reasoning(text) => reasoning_content.push_str(&text),
                OutputEvent::Content(text) => content.push_str(&text),
                OutputEvent::ToolCall(call) => tool_calls.push(call),
            }
        }
        let response = ChatResponse {
            id: self.id,
            created: self.created,
            model: self.model,
            content,
            reasoning_content,
            tool_calls,
            finish_reason: completion.finish_reason,
            usage: completion.usage,
            diagnostics: completion.diagnostics.filter(|_| self.diagnostics),
        };
        response.render()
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

#[cfg(test)]
pub(crate) fn completion(finish_reason: &str) -> Completion {
    Completion {
        usage: Usage {
            prompt_tokens: 100,
            completion_tokens: 9,
            total_tokens: 109,
        },
        finish_reason: String::from(finish_reason),
        diagnostics: Some(CompletionDiagnostics {
            cached_prompt_tokens: 64,
            prompt_ids: Vec::new(),
            output_ids: Vec::new(),
            prefill_ns: 0,
            ttft_ns: None,
            decode_ns: 0,
            total_ns: 0,
        }),
    }
}

/// Checks the data of the events in a stream, and that each has the name of its type.
#[cfg(test)]
pub(crate) fn assert_events(stream: &str, expected: &[&str]) {
    let events = stream.split_terminator("\n\n");
    let events: Vec<_> = events
        .map(|event| event.split_once("\ndata: ").unwrap())
        .collect();
    assert_eq!(events.len(), expected.len(), "{stream}");
    for ((name, data), expected) in events.into_iter().zip(expected) {
        assert_eq!(data, *expected);
        let kind = name.strip_prefix("event: ").unwrap();
        assert!(data.starts_with(&format!(r#"{{"type":"{kind}""#)), "{name}");
    }
}
