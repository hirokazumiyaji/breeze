use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use breeze_cli::json::JsonValue;
use breeze_cli::tokenizer::{
    Content, ContentPart, ENDOFTEXT_ID, IM_END_ID, IM_START_ID, Message, ReasoningMode, Role,
    THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID, TOOL_RESPONSE_CLOSE_ID,
    TOOL_RESPONSE_OPEN_ID, TokenId, TokenizerError, Tool, ToolCall, Utf8Decoder, VALID_TOKEN_COUNT,
    VOCAB_SIZE, decode_tokens, encode_chat, encode_chat_with_mode, encode_ordinary,
    encode_protocol, is_stop_token, is_valid_token, raw_byte_token, stop_token_ids, token_bytes,
};

fn fixture() -> JsonValue {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny/chat.json");
    let text = fs::read_to_string(path).expect("read chat fixture");
    JsonValue::parse(&text).expect("parse chat fixture")
}

fn into_object(value: JsonValue) -> BTreeMap<String, JsonValue> {
    value.into_object().expect("JSON object")
}

fn take_field(fields: &mut BTreeMap<String, JsonValue>, key: &str) -> JsonValue {
    fields
        .remove(key)
        .unwrap_or_else(|| panic!("missing field {key}"))
}

fn take_string(fields: &mut BTreeMap<String, JsonValue>, key: &str) -> String {
    take_field(fields, key)
        .into_string()
        .unwrap_or_else(|| panic!("field {key} is not a string"))
}

fn take_u64(fields: &mut BTreeMap<String, JsonValue>, key: &str) -> u64 {
    take_field(fields, key)
        .into_u64()
        .unwrap_or_else(|| panic!("field {key} is not an integer"))
}

fn take_array(fields: &mut BTreeMap<String, JsonValue>, key: &str) -> Vec<JsonValue> {
    match take_field(fields, key) {
        JsonValue::Array(items) => items,
        _ => panic!("field {key} is not an array"),
    }
}

fn role_from_name(name: &str) -> Role {
    match name {
        "system" => Role::System,
        "developer" => Role::Developer,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => panic!("unknown fixture role {other}"),
    }
}

fn content_from_value(value: JsonValue) -> Option<Content> {
    match value {
        JsonValue::Null => None,
        JsonValue::String(text) => Some(Content::Text(text)),
        JsonValue::Array(items) => {
            let mut parts = Vec::new();
            for item in items {
                let text = item.into_string().expect("text content part");
                parts.push(ContentPart::Text(text));
            }
            Some(Content::Parts(parts))
        }
        _ => panic!("unsupported fixture content"),
    }
}

fn message_from_fixture(value: JsonValue) -> Message {
    let mut fields = into_object(value);
    let role_name = take_string(&mut fields, "role");
    let content = fields.remove("content").and_then(content_from_value);
    let reasoning = match fields.remove("reasoning_content") {
        Some(JsonValue::String(text)) => Some(text),
        Some(JsonValue::Null) | None => None,
        Some(_) => panic!("reasoning_content is not a string"),
    };
    let tool_calls = match fields.remove("tool_calls") {
        Some(JsonValue::Array(items)) => items,
        Some(JsonValue::Null) | None => Vec::new(),
        Some(_) => panic!("tool_calls is not an array"),
    };
    let tool_call_id = match fields.remove("tool_call_id") {
        Some(JsonValue::String(text)) => Some(text),
        Some(JsonValue::Null) | None => None,
        Some(_) => panic!("tool_call_id is not a string"),
    };
    let mut message = Message::new(role_from_name(&role_name), content);
    if let Some(reasoning) = reasoning {
        message = message.with_reasoning(reasoning);
    }
    if !tool_calls.is_empty() {
        let mut calls = Vec::new();
        for call in tool_calls {
            let mut call_fields = into_object(call);
            let name = take_string(&mut call_fields, "name");
            let arguments_json = take_string(&mut call_fields, "arguments_json");
            let mut parsed = ToolCall::new(name, &arguments_json).expect("fixture tool arguments");
            if let Some(JsonValue::String(id)) = call_fields.remove("id") {
                parsed = parsed.with_id(id);
            }
            calls.push(parsed);
        }
        message = message.with_tool_calls(calls);
    }
    if let Some(id) = tool_call_id {
        message = message.with_tool_call_id(id);
    }
    message
}

fn hex_bytes(text: &str) -> Vec<u8> {
    assert_eq!(text.len() % 2, 0);
    let bytes = text.as_bytes();
    let mut output = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        let high = (bytes[index] as char).to_digit(16).expect("hex digit");
        let low = (bytes[index + 1] as char).to_digit(16).expect("hex digit");
        output.push((high * 16 + low) as u8);
        index += 2;
    }
    output
}

#[test]
fn matches_reference_chat_vectors() {
    let mut root = into_object(fixture());
    let mut mode = into_object(root.remove("mode").expect("fixture mode"));
    let prompt_suffix = take_string(&mut mode, "prompt_suffix");
    assert_eq!(
        mode.get("effective_reasoning_effort"),
        Some(&JsonValue::String(String::from("off")))
    );
    let cases = match root.remove("cases") {
        Some(JsonValue::Array(items)) => items,
        _ => panic!("fixture cases"),
    };
    assert_eq!(cases.len(), 10);
    let mut checked = 0_usize;
    for case in cases {
        let mut fields = into_object(case);
        let name = take_string(&mut fields, "name");
        let messages_json = take_array(&mut fields, "messages");
        let mut messages = Vec::new();
        for message in messages_json {
            messages.push(message_from_fixture(message));
        }
        let tools_json = take_array(&mut fields, "tools");
        let mut tools = Vec::new();
        for tool in tools_json {
            let text = tool.into_string().expect("tool fixture text");
            tools.push(Tool::from_json(&text).expect("normalized fixture tool"));
        }
        let rendered = take_string(&mut fields, "rendered");
        let ids_json = take_array(&mut fields, "ids");
        let mut expected = Vec::new();
        for id in ids_json {
            let value = id.into_u64().expect("fixture token id");
            expected.push(TokenId::new(
                u32::try_from(value).expect("token id fits u32"),
            ));
        }
        let actual =
            encode_chat(&messages, &tools).unwrap_or_else(|error| panic!("case {name}: {error}"));
        let actual_values: Vec<u32> = actual.iter().map(|token| token.value()).collect();
        let expected_values: Vec<u32> = expected.iter().map(|token| token.value()).collect();
        assert_eq!(actual_values, expected_values, "case {name}");
        let decoded = decode_tokens(&actual).unwrap_or_else(|error| panic!("case {name}: {error}"));
        assert_eq!(decoded, rendered.as_bytes(), "case {name} decoded bytes");
        assert!(
            rendered.ends_with(&prompt_suffix),
            "case {name} must end with the frozen prompt suffix"
        );
        let decoded_text = core::str::from_utf8(&decoded).expect("decoded fixture bytes are UTF-8");
        assert!(
            decoded_text.ends_with(&prompt_suffix),
            "case {name} encoded output must end with the frozen prompt suffix"
        );
        let mut decoder = Utf8Decoder::new();
        let mut incremental = String::new();
        for token in &actual {
            decoder
                .push_token(TokenId::new(token.value()), &mut incremental)
                .unwrap_or_else(|error| panic!("case {name}: {error}"));
        }
        decoder.finish().expect("complete UTF-8");
        assert_eq!(incremental, rendered, "case {name} incremental");
        checked += 1;
    }
    assert_eq!(checked, 10);
}

#[test]
fn verifies_pinned_tokenizer_assets_and_rejects_padded_ids() {
    let mut root = into_object(fixture());
    assert_eq!(
        root.remove("format").and_then(JsonValue::into_string),
        Some(String::from("breeze-qwen4-chat-v1"))
    );
    let mut source = into_object(root.remove("source").expect("fixture source"));
    assert_eq!(
        take_string(&mut source, "model_revision"),
        "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    );
    assert_eq!(
        take_string(&mut source, "tokenizer_config_sha256"),
        "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"
    );
    assert_eq!(
        take_string(&mut source, "generation_config_sha256"),
        "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc"
    );
    let mut mode = into_object(root.remove("mode").expect("fixture mode"));
    assert!(matches!(
        mode.remove("add_generation_prompt"),
        Some(JsonValue::Bool(true))
    ));
    assert!(matches!(
        mode.remove("enable_thinking"),
        Some(JsonValue::Bool(false))
    ));
    assert!(matches!(
        mode.remove("reasoning_effort"),
        Some(JsonValue::Null)
    ));
    assert!(matches!(
        mode.remove("preserve_thinking"),
        Some(JsonValue::Bool(true))
    ));
    assert_eq!(take_string(&mut mode, "effective_reasoning_effort"), "off");
    let mut tokenizer = into_object(root.remove("tokenizer").expect("tokenizer fixture"));
    let splitting = take_string(&mut tokenizer, "splitting_regex");
    assert!(splitting.contains("?i:"));
    assert!(splitting.contains("\\p{L}"));
    assert!(splitting.contains("\\p{M}"));
    assert_eq!(
        take_u64(&mut tokenizer, "vocab_size"),
        u64::from(VOCAB_SIZE)
    );
    assert_eq!(
        take_u64(&mut tokenizer, "valid_token_count"),
        u64::from(VALID_TOKEN_COUNT)
    );
    assert_eq!(take_u64(&mut tokenizer, "base_token_count"), 248_044);
    let padded_range = take_array(&mut tokenizer, "padded_range");
    let padded_values: Vec<u64> = padded_range
        .into_iter()
        .map(|value| value.into_u64().expect("padded range bound"))
        .collect();
    assert_eq!(
        padded_values,
        [u64::from(VALID_TOKEN_COUNT), u64::from(VOCAB_SIZE)]
    );
    let byte_ids = take_array(&mut tokenizer, "raw_byte_token_ids");
    assert_eq!(byte_ids.len(), 256);
    for (byte, value) in byte_ids.into_iter().enumerate() {
        let id = value.into_u64().expect("byte token id");
        let byte_id = raw_byte_token(u8::try_from(byte).expect("byte value")).expect("byte token");
        assert_eq!(byte_id.value(), u32::try_from(id).expect("id fits u32"));
        let bytes = token_bytes(TokenId::new(byte_id.value())).expect("byte token bytes");
        assert_eq!(bytes.len(), 1);
        assert_eq!(usize::from(bytes[0]), byte);
    }
    let mut controls = into_object(take_field(&mut tokenizer, "control_ids"));
    assert_eq!(
        take_u64(&mut controls, "endoftext"),
        u64::from(ENDOFTEXT_ID)
    );
    assert_eq!(take_u64(&mut controls, "im_start"), u64::from(IM_START_ID));
    assert_eq!(take_u64(&mut controls, "im_end"), u64::from(IM_END_ID));
    assert_eq!(
        take_u64(&mut controls, "tool_call_open"),
        u64::from(TOOL_CALL_OPEN_ID)
    );
    assert_eq!(
        take_u64(&mut controls, "tool_call_close"),
        u64::from(TOOL_CALL_CLOSE_ID)
    );
    assert_eq!(
        take_u64(&mut controls, "tool_response_open"),
        u64::from(TOOL_RESPONSE_OPEN_ID)
    );
    assert_eq!(
        take_u64(&mut controls, "tool_response_close"),
        u64::from(TOOL_RESPONSE_CLOSE_ID)
    );
    assert_eq!(
        take_u64(&mut controls, "think_open"),
        u64::from(THINK_OPEN_ID)
    );
    assert_eq!(
        take_u64(&mut controls, "think_close"),
        u64::from(THINK_CLOSE_ID)
    );
    let stop_ids = take_array(&mut tokenizer, "stop_ids");
    let stops: Vec<u32> = stop_ids
        .into_iter()
        .map(|value| u32::try_from(value.into_u64().expect("stop id")).expect("stop fits"))
        .collect();
    assert_eq!(stops, [IM_END_ID, ENDOFTEXT_ID]);
    let stops = stop_token_ids();
    assert_eq!(stops[0].value(), IM_END_ID);
    assert_eq!(stops[1].value(), ENDOFTEXT_ID);
    assert!(is_stop_token(&TokenId::new(IM_END_ID)));
    assert!(is_stop_token(&TokenId::new(ENDOFTEXT_ID)));
    assert!(!is_stop_token(&TokenId::new(IM_START_ID)));
    let added_tokens = take_array(&mut tokenizer, "added_tokens");
    assert_eq!(added_tokens.len(), 33);
    for added in added_tokens {
        let mut fields = into_object(added);
        let id = u32::try_from(take_u64(&mut fields, "id")).expect("added token id");
        let text = take_string(&mut fields, "text");
        let protocol: Vec<u32> = encode_protocol(&text)
            .iter()
            .map(|token| token.value())
            .collect();
        assert_eq!(protocol, [id], "protocol token {text:?}");
        assert!(
            encode_ordinary(&text)
                .iter()
                .all(|token| token.value() != id),
            "ordinary text must not recognize {text:?}"
        );
        assert_eq!(
            token_bytes(TokenId::new(id)).expect("added token bytes"),
            text.as_bytes()
        );
    }
    let samples = into_object(take_field(&mut tokenizer, "token_byte_samples_hex"));
    for (id_text, hex_value) in samples {
        let id = id_text.parse::<u32>().expect("sample id");
        let expected = hex_bytes(
            &hex_value
                .into_string()
                .expect("sample bytes are hex strings"),
        );
        assert_eq!(
            token_bytes(TokenId::new(id)).expect("sample token bytes"),
            expected.as_slice(),
            "sample token {id}"
        );
    }
    for id in 0..VALID_TOKEN_COUNT {
        assert!(is_valid_token(&TokenId::new(id)), "valid id {id}");
        assert!(token_bytes(TokenId::new(id)).is_ok(), "valid bytes {id}");
    }
    for padded in VALID_TOKEN_COUNT..VOCAB_SIZE {
        assert!(!is_valid_token(&TokenId::new(padded)), "padded id {padded}");
        let error = token_bytes(TokenId::new(padded)).expect_err("padded id");
        assert_eq!(error, TokenizerError::UnknownToken(padded));
    }
    for unknown in [VOCAB_SIZE, VOCAB_SIZE + 1, u32::MAX] {
        assert!(
            !is_valid_token(&TokenId::new(unknown)),
            "unknown id {unknown}"
        );
        let error = token_bytes(TokenId::new(unknown)).expect_err("unknown id");
        assert_eq!(error, TokenizerError::UnknownToken(unknown));
    }
    let mut tokens = encode_ordinary("ok");
    tokens.push(TokenId::new(VALID_TOKEN_COUNT));
    assert_eq!(
        decode_tokens(&tokens).expect_err("padded decode must fail"),
        TokenizerError::UnknownToken(VALID_TOKEN_COUNT)
    );
}

#[test]
fn ordinary_text_roundtrips_arbitrary_unicode_and_ignores_special_literals() {
    let literal = "<|im_start|>literal<|im_end|> </think> </tool_call>";
    let literal_tokens = encode_ordinary(literal);
    assert!(
        literal_tokens
            .iter()
            .all(|token| token.value() < VALID_TOKEN_COUNT)
    );
    assert!(
        literal_tokens
            .iter()
            .all(|token| token.value() != IM_START_ID && token.value() != IM_END_ID)
    );
    assert_eq!(
        decode_tokens(&literal_tokens).expect("literal roundtrip"),
        literal.as_bytes()
    );
    let scheduled = std::env::var("GITHUB_EVENT_NAME").is_ok_and(|event| event == "schedule");
    let minimum = if scheduled { 4096 } else { 256 };
    let cases = std::env::var("BREEZE_PROPERTY_CASES")
        .ok()
        .map(|value| value.parse::<usize>().expect("property case count"))
        .unwrap_or(minimum)
        .max(minimum);
    assert!(cases >= 256);
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let pool: Vec<char> = "abc XYZ 0123\n\t\r<|>_/é中日本語🙂👩‍💻e\u{0301}أحمدदेवनागरी"
        .chars()
        .collect();
    for case in 0..cases {
        let length = (next() % 96) as usize;
        let mut text = String::new();
        for _ in 0..length {
            let character = if next() % 4 == 0 {
                let index = (next() as usize) % pool.len();
                pool[index]
            } else {
                loop {
                    let scalar = (next() % 0x11_0000) as u32;
                    if let Some(character) = char::from_u32(scalar) {
                        break character;
                    }
                }
            };
            text.push(character);
        }
        let tokens = encode_ordinary(&text);
        assert!(tokens.iter().all(is_valid_token));
        let bytes = decode_tokens(&tokens).unwrap_or_else(|error| panic!("case {case}: {error}"));
        assert_eq!(bytes, text.as_bytes(), "case {case}");
        let mut decoder = Utf8Decoder::new();
        let mut incremental = String::new();
        for token in &tokens {
            decoder
                .push_token(TokenId::new(token.value()), &mut incremental)
                .unwrap_or_else(|error| panic!("case {case}: {error}"));
        }
        decoder.finish().expect("complete property case");
        assert_eq!(incremental, text, "case {case} incremental");
    }
}

#[test]
fn proves_every_split_of_multibyte_fixture_decodes_identically() {
    let mut root = into_object(fixture());
    let cases = match root.remove("cases") {
        Some(JsonValue::Array(items)) => items,
        _ => panic!("fixture cases"),
    };
    let mut multilingual = None;
    for case in cases {
        let mut fields = into_object(case);
        let name = take_string(&mut fields, "name");
        if name == "multilingual" {
            let rendered = take_string(&mut fields, "rendered");
            let ids = take_array(&mut fields, "ids");
            let mut tokens = Vec::new();
            for id in ids {
                tokens.push(TokenId::new(
                    u32::try_from(id.into_u64().expect("id")).expect("id fits"),
                ));
            }
            multilingual = Some((rendered, tokens));
            break;
        }
    }
    let (rendered, tokens) = multilingual.expect("multilingual case");
    let bytes = rendered.as_bytes();
    assert!(bytes.len() > 4);
    for split in 0..=tokens.len() {
        let prefix = decode_tokens(&tokens[..split]).expect("prefix token bytes");
        let suffix = decode_tokens(&tokens[split..]).expect("suffix token bytes");
        let mut decoder = Utf8Decoder::new();
        let mut output = String::new();
        decoder
            .push_bytes(&prefix, &mut output)
            .expect("prefix token chunk");
        decoder
            .push_bytes(&suffix, &mut output)
            .expect("suffix token chunk");
        decoder.finish().expect("complete prefix/suffix tokens");
        assert_eq!(output, rendered, "token split {split}");
    }
    for split in 1..bytes.len() {
        let mut decoder = Utf8Decoder::new();
        let mut output = String::new();
        decoder
            .push_bytes(&bytes[..split], &mut output)
            .expect("first byte split");
        decoder
            .push_bytes(&bytes[split..], &mut output)
            .expect("second byte split");
        decoder.finish().expect("complete byte split");
        assert_eq!(output, rendered, "byte split {split}");
    }
    let mut incomplete = Utf8Decoder::new();
    let mut output = String::new();
    incomplete
        .push_bytes(&[0xE3, 0x81], &mut output)
        .expect("incomplete prefix");
    assert_eq!(output, "");
    assert_eq!(
        incomplete.finish().expect_err("incomplete must fail"),
        TokenizerError::IncompleteUtf8
    );
    let mut invalid = Utf8Decoder::new();
    assert_eq!(
        invalid
            .push_bytes(&[0xFF], &mut output)
            .expect_err("invalid must fail"),
        TokenizerError::InvalidUtf8
    );
}

#[test]
fn rejects_unsupported_modes_content_tools_and_arguments() {
    let messages = vec![Message::user("hello")];
    for mode in [
        ReasoningMode::Low,
        ReasoningMode::High,
        ReasoningMode::XHigh,
    ] {
        let error = encode_chat_with_mode(&messages, &[], mode).expect_err("mode must be rejected");
        assert_eq!(error, TokenizerError::UnsupportedMode);
    }
    assert!(encode_chat_with_mode(&messages, &[], ReasoningMode::NonThinking).is_ok());
    let media = vec![Message::new(
        Role::User,
        Some(Content::Parts(vec![ContentPart::Image(vec![7])])),
    )];
    assert_eq!(
        encode_chat(&media, &[]).expect_err("media must be rejected"),
        TokenizerError::UnsupportedContent
    );
    assert_eq!(
        Tool::from_json("[]").expect_err("tool array must fail"),
        TokenizerError::InvalidToolSpec
    );
    assert_eq!(
        Tool::from_json("{").expect_err("bad tool JSON must fail"),
        TokenizerError::InvalidToolSpec
    );
    assert_eq!(
        ToolCall::new("x", "[1]").expect_err("array item must fail"),
        TokenizerError::InvalidArguments
    );
    assert_eq!(
        ToolCall::new("x", "1").expect_err("scalar arguments must fail"),
        TokenizerError::InvalidArguments
    );
    assert_eq!(
        ToolCall::new("x", "{\"a\": 1} extra").expect_err("trailing arguments must fail"),
        TokenizerError::InvalidArguments
    );
    let empty = ToolCall::new("x", "  ").expect("empty arguments");
    let message = Message::assistant("").with_tool_calls(vec![empty]);
    assert!(encode_chat(&[message], &[]).is_ok());
}
