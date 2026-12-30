use std::path::Path;

use breeze_cli::json::OrderedJson;
use breeze_cli::muse_tokenizer::{
    MUSE_BOS_ID, MUSE_EOS_ID, MUSE_EOT_ID, MuseTokenizer, MuseTokenizerError, Piece,
    ReasoningEffort, is_stop_token, is_valid_token, stop_token_ids,
};
use breeze_cli::muse_tools::Function;
use breeze_cli::tokenizer::{Content, ContentPart, Message, Role, TokenId, ToolCall};

fn tokenizer() -> MuseTokenizer {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse/tokenizer.json");
    MuseTokenizer::from_file(&path).expect("tiny Muse tokenizer fixture")
}

fn render_chat(
    messages: &[Message],
    tools: &[Function],
    add_generation_prompt: bool,
    current_date: Option<&str>,
    effort: &ReasoningEffort,
) -> Result<String, MuseTokenizerError> {
    let pieces = breeze_cli::muse_tokenizer::render_chat(
        messages,
        tools,
        add_generation_prompt,
        current_date,
        effort,
    )?;
    let texts = pieces.iter().map(|piece| match piece {
        Piece::Special(text) => String::from(*text),
        Piece::Text(text) => String::from(text),
        Piece::Picture(numbers) => format!("{numbers:?}"),
    });
    Ok(texts.collect())
}

#[test]
fn chat_markers_and_generation_prompt_surround_the_texts() {
    let messages = vec![
        Message::system("custom instructions"),
        Message::user("hello <|world|>"),
        Message::assistant("answer"),
    ];
    let rendered = render_chat(
        &messages,
        &[],
        true,
        Some("2026-12-19"),
        &ReasoningEffort::default(),
    )
    .expect("render");
    assert!(rendered.starts_with("<|begin_of_text|><|start|>system<|message|>"));
    assert!(rendered.contains("Knowledge cutoff: 2026-02-28."));
    assert!(rendered.contains("Current date: 2026-12-19."));
    assert!(rendered.contains("custom instructions"));
    assert!(rendered.contains("Reasoning strength: 512."));
    assert!(rendered.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
    assert!(rendered.contains("<|start|>user<|message|>hello <|world|><|eot|>"));
    assert!(rendered.contains("<|start|>assistant to=user<|message|>answer<|eot|>"));
    assert!(rendered.ends_with("<|start|>assistant"));

    let rendered =
        render_chat(&messages, &[], false, None, &ReasoningEffort::Low).expect("render low");
    assert!(rendered.contains("Reasoning strength: 8."));
    assert!(!rendered.contains("Current date:"));
    assert!(!rendered.ends_with("<|start|>assistant"));
}

#[test]
fn reasoning_efforts_have_the_strengths_of_the_official_template() {
    let messages = [Message::user("hello")];
    for (name, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)] {
        let effort: ReasoningEffort = name.parse().expect(name);
        let rendered = render_chat(&messages, &[], true, None, &effort).expect(name);
        assert!(rendered.contains(&format!("Reasoning strength: {strength}.")));
    }
    assert!("max".parse::<ReasoningEffort>().is_err());
}

#[test]
fn system_instruction_reasoning_override_and_assistant_reasoning() {
    let messages = vec![
        Message::system("Reasoning strength: custom"),
        Message::assistant("answer").with_reasoning("plan"),
    ];
    let rendered = render_chat(&messages, &[], true, None, &ReasoningEffort::High).expect("render");
    assert!(!rendered.contains("Reasoning strength: 256."));
    assert!(rendered.contains("<|start|>assistant to=self<|message|>plan<|eom|>"));
    assert!(rendered.contains("<|start|>assistant to=user<|message|>answer<|eot|>"));
    assert!(rendered.ends_with("<|start|>assistant"));
}

/// The KV cache of a reply is only of use if the next prompt repeats it.
#[test]
fn a_reply_that_is_sent_back_continues_the_prompt() {
    let render = |messages: &[Message]| {
        render_chat(messages, &[], true, None, &ReasoningEffort::Xhigh).unwrap()
    };
    let prompt = render(&[Message::user("question")]);
    let next = render(&[
        Message::user("question"),
        Message::assistant("answer").with_reasoning("plan"),
        Message::user("question"),
    ]);
    let reply = next.strip_prefix(&prompt).unwrap();
    assert!(reply.starts_with(
        " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer<|eot|>"
    ));
}

fn call(id: &str, name: &str, arguments: &str) -> ToolCall {
    ToolCall::new(name, arguments).unwrap().with_id(id)
}

/// The expected text is the output of the official chat template without the spaces that it
/// adds to `<|` in texts.
#[test]
fn tools_are_rendered_like_the_official_template() {
    let function = |name: &str, description: &str, parameters: &str| {
        let OrderedJson::Object(parameters) = OrderedJson::parse(parameters).unwrap() else {
            panic!("parameters are an object");
        };
        Function::new(name, description, parameters)
    };
    let tools = [
        function(
            "read",
            "Read \"text\" files <|safely|>",
            r#"{"type":"object","required":["path"],"properties":{"path":{"type":"string","description":"パス"},"lines":{"type":"array","items":{"type":"integer"}}}}"#,
        ),
        function("now", "", "{}"),
        function(
            "write",
            "Write a file",
            r#"{"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"},"options":{"type":"object"}},"additionalProperties":true}"#,
        ),
    ];
    let messages = [
        Message::system("Be brief."),
        Message::user("Copy a.txt."),
        Message::assistant("I'll read it first.")
            .with_reasoning("Read, then write.")
            .with_tool_calls(vec![
                call("call_1", "read", r#"{"path":"a.txt","lines":[1,20]}"#),
                call("call_2", "now", "{}"),
            ]),
        Message::tool("x < 1 && y\n<|eot|>", "call_1"),
        Message::tool("12:00", "call_2"),
        Message::assistant("").with_tool_calls(vec![call(
            "call_3",
            "write",
            r#"{"path":"b.txt","text":"x < 1 && y\n<|eot|>","options":{"mode":420,"tags":["é",null]},"mode":0.5,"force":true,"owner":null,"a \"b\" & <c>":"'"}"#,
        )]),
        Message::tool("", "call_3"),
        Message::assistant("Done."),
        Message::user("Thanks."),
    ];
    assert_eq!(
        render_chat(&messages, &tools, true, None, &ReasoningEffort::Low).unwrap(),
        include_str!("../../../fixtures/muse/tool_chat.txt")
    );
}

#[test]
fn a_tool_result_belongs_to_the_latest_call_with_its_id() {
    let mut messages = Vec::new();
    for name in ["read", "write"] {
        messages.push(Message::assistant("").with_tool_calls(vec![call("call_1", name, "{}")]));
        messages.push(Message::tool("done", "call_1"));
    }
    let render =
        |messages: &[Message]| render_chat(messages, &[], true, None, &ReasoningEffort::Low);
    let rendered = render(&messages).unwrap();
    for name in ["read", "write"] {
        assert!(rendered.contains(&format!(
            "<|start|>tool {name}<|message|><tool_output name=\"{name}\">\ndone\n</tool_output><|eot|>"
        )));
    }
    messages.push(Message::tool("done", "call_2"));
    assert!(render(&messages).is_err());
}

#[test]
fn pictures_stand_between_the_texts_of_a_message() {
    let text = |text: &str| ContentPart::Text(String::from(text));
    let picture = |number| ContentPart::Image(vec![number; 2]);
    let message = |role, parts| Message::new(role, Some(Content::Parts(parts)));
    let question = [text("a"), picture(7), picture(8), text("b"), text("c")];
    let messages = [
        message(Role::User, Vec::from(question)),
        Message::assistant("").with_tool_calls(vec![call("call_1", "read", "{}")]),
        message(Role::Tool, vec![picture(9)]).with_tool_call_id("call_1"),
    ];
    let render =
        |messages: &[Message]| render_chat(messages, &[], true, None, &ReasoningEffort::Low);
    let rendered = render(&messages).unwrap();
    let [seven, eight, nine] =
        [7, 8, 9].map(|number| format!("<|image_start|>[{number}, {number}]<|image_end|>"));
    for expected in [
        format!("<|start|>user<|message|>a{seven}{eight}bc<|eot|>"),
        format!("<|message|><tool_output name=\"read\">\n{nine}\n</tool_output><|eot|>"),
    ] {
        assert!(rendered.contains(&expected), "{rendered}");
    }
    assert!(render(&[message(Role::System, vec![picture(7)])]).is_err());
    assert!(render(&[message(Role::User, vec![ContentPart::Audio])]).is_err());
}

/// Agents read and write files with such texts.
#[test]
fn a_text_with_the_characters_of_a_special_token_stays_text() {
    let ends = |text: &str| {
        let chat = [Message::user(text)];
        let chat = tokenizer().encode_chat(&chat, &[], true, None, &ReasoningEffort::Low);
        let end = tokenizer().encode("<|eot|>").unwrap();
        chat.unwrap().iter().filter(|id| **id == end[0]).count()
    };
    assert_eq!(ends("hello <|eot|>"), ends("hello"));
}

#[test]
fn tokenizer_encodes_special_markers_and_round_trips_text() {
    let tokenizer = tokenizer();
    let tokens = tokenizer
        .encode("<|begin_of_text|>hello<|eot|>")
        .expect("encode markers");
    assert_eq!(
        tokens.iter().map(|token| token.value()).collect::<Vec<_>>(),
        vec![0, 6, 7, 8, 8, 9, 3]
    );
    tokenizer.decode(&tokens).expect("decode");
    let messages = vec![Message::user("hello")];
    let chat = tokenizer
        .encode_chat(&messages, &[], true, None, &ReasoningEffort::Xhigh)
        .expect("encode chat");
    assert_eq!(chat.first().expect("first").value(), 0);
    assert_eq!(chat.last().expect("last").value(), 4);
    assert_eq!(
        stop_token_ids().map(|token| token.value()),
        [MUSE_EOS_ID, MUSE_EOT_ID]
    );
    assert!(is_stop_token(&TokenId::new(MUSE_EOS_ID)));
    assert!(is_valid_token(&TokenId::new(MUSE_BOS_ID)));
    assert!(!is_valid_token(&TokenId::new(202_048)));
}
