#![cfg(feature = "structured")]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use breeze_cli::json::{JsonValue, OrderedJson};
use breeze_cli::tokenizer::{
    Content, ContentPart, Message, Role, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID, TokenId, Tool,
    ToolCall as ChatToolCall, decode_tokens, encode_chat, encode_ordinary, encode_protocol,
};
use breeze_cli::tools::{ToolError, compile_tools, match_tool_result, parse_call};
use breeze_models::qwen4::tools::{Choice, ToolArgument, ToolCall, ToolResult};

const FIXTURE: &str = include_str!("../../../fixtures/quality/tools.json");

fn fixture_tools() -> Vec<Tool> {
    let parsed = OrderedJson::parse(FIXTURE).expect("tools fixture");
    let pairs = match parsed {
        OrderedJson::Object(pairs) => pairs,
        _ => panic!("fixture object"),
    };
    let tools_value = pairs
        .into_iter()
        .find(|(key, _)| key == "tools")
        .map(|(_, value)| value)
        .expect("tools field");
    let items = match tools_value {
        OrderedJson::Array(items) => items,
        _ => panic!("tools array"),
    };
    let mut tools = Vec::new();
    for item in items {
        let mut rendered = String::new();
        item.render_json(&mut rendered);
        tools.push(Tool::from_json(&rendered).expect("tool"));
    }
    tools
}

fn fixture_conflict_schema() -> String {
    let parsed = OrderedJson::parse(FIXTURE).expect("tools fixture");
    let pairs = match parsed {
        OrderedJson::Object(pairs) => pairs,
        _ => panic!("fixture object"),
    };
    let conflict = pairs
        .into_iter()
        .find(|(key, _)| key == "conflict")
        .map(|(_, value)| value)
        .expect("conflict");
    let conflict_pairs = match conflict {
        OrderedJson::Object(pairs) => pairs,
        _ => panic!("conflict object"),
    };
    let schema = conflict_pairs
        .into_iter()
        .find(|(key, _)| key == "response_schema")
        .map(|(_, value)| value)
        .expect("response_schema");
    let mut text = String::new();
    schema.render_json(&mut text);
    text
}

fn native_tokens(name: &str, parameters: &[(&str, &str)]) -> Vec<breeze_cli::tokenizer::TokenId> {
    let mut tokens = Vec::new();
    tokens.extend(encode_protocol("<tool_call>\n"));
    let mut body = String::from("<function=");
    body.push_str(name);
    body.push_str(">\n");
    for (key, value) in parameters {
        body.push_str("<parameter=");
        body.push_str(key);
        body.push_str(">\n");
        body.push_str(value);
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    tokens.extend(encode_ordinary(&body));
    tokens.extend(encode_protocol("</tool_call>"));
    tokens
}

#[test]
fn native_read_call_preserves_leading_zeros_and_types() {
    let tools = fixture_tools();
    let tokens = native_tokens(
        "read",
        &[
            ("path", "notes.txt"),
            ("zip", "007"),
            ("limit", "2"),
            ("flag", "true"),
        ],
    );
    let parsed = parse_call(&tokens, &tools).expect("parse native call");
    assert_eq!(parsed.arguments["zip"], "007");
    assert_eq!(parsed.arguments["path"], "notes.txt");
    assert_eq!(
        parsed.arguments.get("limit"),
        Some(&ToolArgument::Integer(String::from("2")))
    );
    assert_eq!(
        parsed.arguments.get("flag"),
        Some(&ToolArgument::Boolean(true))
    );
}

#[test]
fn compile_choices_and_schema_conflicts_are_explicit() {
    let tools = fixture_tools();
    let grammar = compile_tools(&tools, Choice::Auto).expect("auto grammar");
    let names = grammar.names();
    assert!(names.contains(&"read"));
    assert!(names.contains(&"write"));
    assert!(compile_tools(&tools, Choice::Required).is_ok());
    assert!(compile_tools(&tools, Choice::None).is_ok());
    assert!(compile_tools(&tools, Choice::Named(String::from("read"))).is_ok());
    assert_eq!(
        compile_tools(&tools, Choice::Named(String::from("missing"))).err(),
        Some(ToolError::NamedChoiceMissing)
    );
    assert_eq!(
        compile_tools(&[], Choice::Required).err(),
        Some(ToolError::EmptyTools)
    );
    let conflict_schema = fixture_conflict_schema();
    assert_eq!(
        grammar.check_response_schema(Some(&conflict_schema)),
        Err(ToolError::ConflictResponseSchema)
    );
    assert!(grammar.check_response_schema(None).is_ok());
    let none_with_schema = compile_tools(&tools, Choice::None).expect("none grammar");
    assert!(
        none_with_schema
            .check_response_schema(Some(&conflict_schema))
            .is_ok()
    );
    assert_eq!(
        compile_tools(&tools, Choice::Auto)
            .expect("grammar")
            .validate_json_call("read", r#"{"path":"a","zip":"007","extra":1}"#)
            .err(),
        Some(ToolError::InvalidArguments)
    );
    let none = compile_tools(&tools, Choice::None).expect("none grammar");
    assert_eq!(
        none.validate_json_call("read", r#"{"path":"a","zip":"007"}"#)
            .err(),
        Some(ToolError::CallsDisallowed)
    );
    let named = compile_tools(&tools, Choice::Named(String::from("write"))).expect("named");
    assert_eq!(
        named
            .validate_json_call("read", r#"{"path":"a","zip":"007"}"#)
            .err(),
        Some(ToolError::WrongTool)
    );

    let duplicate_a = Tool::from_json(r#"{"name":"dup","parameters":{"type":"object","additionalProperties":false,"required":[],"properties":{}}}"#).expect("tool");
    let duplicate_b = Tool::from_json(r#"{"name":"dup","parameters":{"type":"object","additionalProperties":false,"required":[],"properties":{}}}"#).expect("tool");
    assert_eq!(
        compile_tools(&[duplicate_a, duplicate_b], Choice::Auto).err(),
        Some(ToolError::DuplicateTool)
    );
}

#[test]
fn escaped_text_round_trips_and_extra_or_missing_arguments_are_rejected() {
    let tools = fixture_tools();
    let text = "line1\nline2 \"quoted\" \\ slash";
    let tokens = native_tokens("write", &[("path", "a.txt"), ("text", text)]);
    let parsed = parse_call(&tokens, &tools).expect("escaped call");
    assert_eq!(parsed.arguments["text"].as_str(), Some(text));
    let grammar = compile_tools(&tools, Choice::Auto).expect("grammar");
    let json = r#"{"path":"a.txt","text":"line1\nline2 \"quoted\" \\ slash"}"#;
    let validated = grammar
        .validate_json_call("write", json)
        .expect("json call");
    assert_eq!(validated.arguments["text"].as_str(), Some(text));

    let missing = native_tokens("read", &[("path", "a.txt")]);
    assert_eq!(
        parse_call(&missing, &tools).err(),
        Some(ToolError::InvalidArguments)
    );
    let extra = native_tokens("read", &[("path", "a.txt"), ("zip", "007"), ("other", "x")]);
    assert_eq!(
        parse_call(&extra, &tools).err(),
        Some(ToolError::ExtraProperty)
    );
    let wrong_type = native_tokens(
        "read",
        &[("path", "a.txt"), ("zip", "007"), ("limit", "abc")],
    );
    assert_eq!(
        parse_call(&wrong_type, &tools).err(),
        Some(ToolError::InvalidArguments)
    );
    let unknown = native_tokens("missing", &[("path", "a.txt")]);
    assert!(matches!(
        parse_call(&unknown, &tools),
        Err(ToolError::UnknownTool)
    ));
}

#[test]
fn malformed_and_truncated_calls_never_succeed() {
    let tools = fixture_tools();
    let tokens = native_tokens("read", &[("path", "a.txt"), ("zip", "007")]);
    assert!(parse_call(&[], &tools).is_err());
    for cut in [1, tokens.len() / 2, tokens.len() - 1] {
        let truncated = &tokens[..cut];
        assert_eq!(
            parse_call(truncated, &tools).err(),
            Some(ToolError::Truncated),
            "cut {cut}"
        );
    }
    let malformed_tokens = encode_ordinary("not a tool call");
    assert_eq!(
        parse_call(&malformed_tokens, &tools).err(),
        Some(ToolError::Malformed)
    );
    let mut trailing = tokens;
    trailing.extend(encode_ordinary(" trailing"));
    assert_eq!(
        parse_call(&trailing, &tools).err(),
        Some(ToolError::Malformed)
    );
}

#[test]
fn results_match_only_the_outstanding_call_id() {
    let mut call = ToolCall::new(String::from("read"), Default::default());
    let results = vec![ToolResult {
        call_id: String::from("call-1"),
        content: String::from("zip is 007"),
    }];
    assert_eq!(
        match_tool_result(&call, &results).err(),
        Some(ToolError::MissingCallId)
    );
    call.id = Some(String::from("call-1"));
    assert_eq!(
        match_tool_result(&call, &results).expect("result"),
        "zip is 007"
    );
    let unknown = vec![ToolResult {
        call_id: String::from("call-2"),
        content: String::from("other"),
    }];
    assert_eq!(
        match_tool_result(&call, &unknown).err(),
        Some(ToolError::UnknownCallId)
    );
    let duplicate = vec![
        ToolResult {
            call_id: String::from("call-1"),
            content: String::from("one"),
        },
        ToolResult {
            call_id: String::from("call-1"),
            content: String::from("two"),
        },
    ];
    assert_eq!(
        match_tool_result(&call, &duplicate).err(),
        Some(ToolError::DuplicateResult)
    );
}

#[test]
fn read_request_and_result_round_trip_through_next_prompt() {
    let tools = fixture_tools();
    let assistant_call = ChatToolCall::new("read", r#"{"path":"notes.txt","zip":"007"}"#)
        .expect("chat call")
        .with_id("call-1");
    assert_eq!(assistant_call.id(), Some("call-1"));
    assert_eq!(assistant_call.name(), "read");
    assert_eq!(assistant_call.arguments().len(), 2);
    let messages = vec![
        Message::user("Read notes.txt"),
        Message::assistant("").with_tool_calls(vec![assistant_call]),
        Message::tool("zip is 007", "call-1"),
    ];
    let tokens = encode_chat(&messages, &tools).expect("encode chat");
    let again = encode_chat(&messages, &tools).expect("encode again");
    assert_eq!(tokens, again);
    let values: Vec<u32> = tokens.iter().map(|token| token.value()).collect();
    assert!(values.contains(&TOOL_CALL_OPEN_ID));
    assert!(values.contains(&TOOL_CALL_CLOSE_ID));
    let decoded = decode_tokens(&tokens).expect("decode");
    let text = String::from_utf8(decoded).expect("utf8");
    assert!(text.contains("<function=read>"));
    assert!(text.contains("<parameter=zip>\n007\n</parameter>\n"));
    assert!(text.contains("zip is 007"));
}

#[test]
fn typeless_integer_enum_is_parsed_by_type_inference() {
    let tool = Tool::from_json(
        r#"{"name":"pick","parameters":{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"enum":[1,2]}}}}"#,
    )
    .expect("tool");
    let tools = vec![tool];
    let tokens = native_tokens("pick", &[("n", "1")]);
    let parsed = parse_call(&tokens, &tools).expect("typeless enum call");
    assert_eq!(
        parsed.arguments.get("n"),
        Some(&ToolArgument::Integer(String::from("1")))
    );
}

fn fixture_object(value: JsonValue) -> BTreeMap<String, JsonValue> {
    value.into_object().expect("JSON object")
}

fn fixture_string(fields: &mut BTreeMap<String, JsonValue>, key: &str) -> String {
    fields
        .remove(key)
        .expect("field")
        .into_string()
        .expect("string field")
}

fn fixture_message(value: JsonValue) -> Message {
    let mut fields = fixture_object(value);
    let role = match fixture_string(&mut fields, "role").as_str() {
        "system" => Role::System,
        "developer" => Role::Developer,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => panic!("unknown role {other}"),
    };
    let content = match fields.remove("content") {
        Some(JsonValue::String(text)) => Some(Content::Text(text)),
        Some(JsonValue::Array(items)) => {
            let mut parts = Vec::new();
            for item in items {
                parts.push(ContentPart::Text(item.into_string().expect("text part")));
            }
            Some(Content::Parts(parts))
        }
        Some(JsonValue::Null) | None => None,
        _ => panic!("content"),
    };
    let mut message = Message::new(role, content);
    if let Some(JsonValue::String(reasoning)) = fields.remove("reasoning_content") {
        message = message.with_reasoning(reasoning);
    }
    if let Some(JsonValue::Array(calls)) = fields.remove("tool_calls") {
        let mut parsed_calls = Vec::new();
        for call in calls {
            let mut call_fields = fixture_object(call);
            let name = fixture_string(&mut call_fields, "name");
            let arguments = fixture_string(&mut call_fields, "arguments_json");
            let mut parsed = ChatToolCall::new(name, &arguments).expect("call args");
            if let Some(JsonValue::String(id)) = call_fields.remove("id") {
                parsed = parsed.with_id(id);
            }
            parsed_calls.push(parsed);
        }
        message = message.with_tool_calls(parsed_calls);
    }
    if let Some(JsonValue::String(id)) = fields.remove("tool_call_id") {
        message = message.with_tool_call_id(id);
    }
    message
}

#[test]
fn pinned_history_tools_vector_matches_exact_ids() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny/chat.json");
    let text = fs::read_to_string(path).expect("chat fixture");
    let parsed = JsonValue::parse(&text).expect("parse fixture");
    let mut root = fixture_object(parsed);
    let cases = match root.remove("cases") {
        Some(JsonValue::Array(items)) => items,
        _ => panic!("cases"),
    };
    let mut matched = false;
    for case in cases {
        let mut fields = fixture_object(case);
        let name = fixture_string(&mut fields, "name");
        if name != "history_tools_and_reordering" {
            continue;
        }
        matched = true;
        let messages_json = match fields.remove("messages") {
            Some(JsonValue::Array(items)) => items,
            _ => panic!("messages"),
        };
        let mut messages = Vec::new();
        for message in messages_json {
            messages.push(fixture_message(message));
        }
        let tools_json = match fields.remove("tools") {
            Some(JsonValue::Array(items)) => items,
            _ => panic!("tools"),
        };
        let mut tools = Vec::new();
        for tool in tools_json {
            let rendered = tool.into_string().expect("tool text");
            tools.push(Tool::from_json(&rendered).expect("tool"));
        }
        let ids = match fields.remove("ids") {
            Some(JsonValue::Array(items)) => items,
            _ => panic!("ids"),
        };
        let mut expected: Vec<TokenId> = Vec::new();
        for id in ids {
            expected.push(TokenId::new(
                u32::try_from(id.into_u64().expect("id")).expect("u32"),
            ));
        }
        let actual = encode_chat(&messages, &tools).expect("encode fixture chat");
        let actual_values: Vec<u32> = actual.iter().map(|token| token.value()).collect();
        let expected_values: Vec<u32> = expected.iter().map(|token| token.value()).collect();
        assert_eq!(actual_values, expected_values);
    }
    assert!(matched, "history_tools_and_reordering case present");
}

#[test]
fn native_parse_enforces_grammar_choice() {
    let tools = fixture_tools();
    let tokens = native_tokens("read", &[("path", "a.txt"), ("zip", "007")]);
    let none = compile_tools(&tools, Choice::None).expect("none");
    assert_eq!(
        none.parse_call(&tokens).err(),
        Some(ToolError::CallsDisallowed)
    );
    let named = compile_tools(&tools, Choice::Named(String::from("write"))).expect("named");
    assert_eq!(named.parse_call(&tokens).err(), Some(ToolError::WrongTool));
    let auto = compile_tools(&tools, Choice::Auto).expect("auto");
    assert!(auto.parse_call(&tokens).is_ok());
}

#[test]
fn closed_call_inner_truncation_is_malformed_and_number_typing_is_consistent() {
    let tools = fixture_tools();
    let mut tokens = encode_protocol("<tool_call>");
    tokens.extend(encode_ordinary("\n<function=read"));
    tokens.extend(encode_protocol("</tool_call>"));
    assert_eq!(
        parse_call(&tokens, &tools).err(),
        Some(ToolError::Malformed)
    );

    let tool = Tool::from_json(
        r#"{"name":"ratio","parameters":{"type":"object","additionalProperties":false,"required":["value"],"properties":{"value":{"type":"number"}}}}"#,
    )
    .expect("tool");
    let tools = vec![tool];
    let tokens = native_tokens("ratio", &[("value", " 1 ")]);
    let native = parse_call(&tokens, &tools).expect("padded number native");
    assert_eq!(
        native.arguments.get("value"),
        Some(&ToolArgument::Number(String::from("1")))
    );
    let grammar = compile_tools(&tools, Choice::Auto).expect("grammar");
    let json = grammar
        .validate_json_call("ratio", r#"{"value": 1}"#)
        .expect("json number");
    assert_eq!(
        json.arguments.get("value"),
        Some(&ToolArgument::Number(String::from("1")))
    );
}

#[test]
fn typeless_boolean_and_mixed_enums_and_native_nested_number_types() {
    let bool_tool = Tool::from_json(
        r#"{"name":"flip","parameters":{"type":"object","additionalProperties":false,"required":["flag"],"properties":{"flag":{"enum":[true,false]}}}}"#,
    )
    .expect("bool tool");
    let bool_tools = vec![bool_tool];
    let tokens = native_tokens("flip", &[("flag", "true")]);
    let parsed = parse_call(&tokens, &bool_tools).expect("bool enum");
    assert_eq!(
        parsed.arguments.get("flag"),
        Some(&ToolArgument::Boolean(true))
    );

    let mixed_tool = Tool::from_json(
        r#"{"name":"mix","parameters":{"type":"object","additionalProperties":false,"required":["v"],"properties":{"v":{"enum":["a",1]}}}}"#,
    )
    .expect("mixed tool");
    let mixed_tools = vec![mixed_tool];
    let grammar = compile_tools(&mixed_tools, Choice::Auto).expect("mixed grammar");
    let call = grammar
        .validate_json_call("mix", r#"{"v":"a"}"#)
        .expect("mixed json");
    assert_eq!(
        call.arguments.get("v"),
        Some(&ToolArgument::String(String::from("a")))
    );
    let native =
        parse_call(&native_tokens("mix", &[("v", "1")]), &mixed_tools).expect("mixed native");
    assert_eq!(
        native.arguments.get("v"),
        Some(&ToolArgument::Integer(String::from("1")))
    );
    let native_string = parse_call(&native_tokens("mix", &[("v", "a")]), &mixed_tools)
        .expect("mixed native string");
    assert_eq!(
        native_string.arguments.get("v"),
        Some(&ToolArgument::String(String::from("a")))
    );
    let numeric_string_tool = Tool::from_json(
        r#"{"name":"label","parameters":{"type":"object","additionalProperties":false,"required":["v"],"properties":{"v":{"enum":["1","2"]}}}}"#,
    )
    .expect("numeric string enum tool");
    let numeric_string_tools = vec![numeric_string_tool];
    let numeric_string = parse_call(
        &native_tokens("label", &[("v", "1")]),
        &numeric_string_tools,
    )
    .expect("numeric string enum native");
    assert_eq!(
        numeric_string.arguments.get("v"),
        Some(&ToolArgument::String(String::from("1")))
    );

    let array_tool = Tool::from_json(
        r#"{"name":"nums","parameters":{"type":"object","additionalProperties":false,"required":["items"],"properties":{"items":{"type":"array","maxItems":4,"items":{"type":"number"}}}}}"#,
    )
    .expect("array tool");
    let array_tools = vec![array_tool];
    let grammar = compile_tools(&array_tools, Choice::Auto).expect("array grammar");
    let json = grammar
        .validate_json_call("nums", r#"{"items":[1]}"#)
        .expect("array json");
    let native = parse_call(&native_tokens("nums", &[("items", "[1]")]), &array_tools)
        .expect("array native");
    assert_eq!(json.arguments, native.arguments);
    assert_eq!(
        native.arguments.get("items"),
        Some(&ToolArgument::Array(vec![ToolArgument::Number(
            String::from("1")
        )]))
    );

    let int_tool = Tool::from_json(
        r#"{"name":"count","parameters":{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer"}}}}"#,
    )
    .expect("int tool");
    let int_tools = vec![int_tool];
    let padded =
        parse_call(&native_tokens("count", &[("n", " 1 ")]), &int_tools).expect("padded integer");
    assert_eq!(
        padded.arguments.get("n"),
        Some(&ToolArgument::Integer(String::from("1")))
    );
}
