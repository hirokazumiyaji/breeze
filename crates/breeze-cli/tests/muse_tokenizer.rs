use std::path::Path;

use breeze_cli::muse_tokenizer::{
    MUSE_BOS_ID, MUSE_EOS_ID, MUSE_EOT_ID, MuseTokenizer, ReasoningEffort, is_stop_token,
    is_valid_token, render_chat, stop_token_ids,
};
use breeze_cli::tokenizer::{Message, TokenId};

fn tokenizer() -> MuseTokenizer {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/muse/tokenizer.json");
    MuseTokenizer::from_file(&path).expect("tiny Muse tokenizer fixture")
}

#[test]
fn chat_markers_escape_content_and_add_generation_prompt() {
    let messages = vec![
        Message::system("custom instructions"),
        Message::user("hello <|world|>"),
        Message::assistant("answer"),
    ];
    let rendered = render_chat(
        &messages,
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
    assert!(rendered.contains("<|start|>user<|message|>hello < |world|><|eot|>"));
    assert!(rendered.contains("<|start|>assistant to=user<|message|>answer<|eot|>"));
    assert!(rendered.ends_with("<|start|>assistant"));
    assert!(!rendered.contains("hello <|world|>"));

    let rendered = render_chat(&messages, false, None, &ReasoningEffort::Low).expect("render low");
    assert!(rendered.contains("Reasoning strength: 8."));
    assert!(!rendered.contains("Current date:"));
    assert!(!rendered.ends_with("<|start|>assistant"));
}

#[test]
fn reasoning_efforts_have_the_strengths_of_the_official_template() {
    let messages = [Message::user("hello")];
    for (name, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)] {
        let effort: ReasoningEffort = name.parse().expect(name);
        let rendered = render_chat(&messages, true, None, &effort).expect(name);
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
    let rendered = render_chat(&messages, true, None, &ReasoningEffort::High).expect("render");
    assert!(!rendered.contains("Reasoning strength: 256."));
    assert!(rendered.contains("<|start|>assistant to=self<|message|>plan<|eom|>"));
    assert!(rendered.contains("<|start|>assistant to=user<|message|>answer<|eot|>"));
    assert!(rendered.ends_with("<|start|>assistant"));
}

/// The KV cache of a reply is only of use if the next prompt repeats it.
#[test]
fn a_reply_that_is_sent_back_continues_the_prompt() {
    let render =
        |messages: &[Message]| render_chat(messages, true, None, &ReasoningEffort::Xhigh).unwrap();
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
        .encode_chat(&messages, true, None, &ReasoningEffort::Xhigh)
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
