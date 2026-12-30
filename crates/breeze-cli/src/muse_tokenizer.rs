//! Muse Glimmer 1.5 BPE tokenizer and chat rendering without video.
//!
//! The pinned Muse Glimmer tokenizer is a 200k-token byte-level BPE vocabulary
//! with 2048 added tokens and Unicode regex pre-tokenization. Ordinary
//! reference text uses the host `tokenizers` crate; the chat markers are emitted
//! explicitly and encoded as added tokens.

use std::collections::VecDeque;
use std::fs;
use std::mem::{replace, take};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use tokenizers::{DecodeOptions, EncodeOptions};

#[cfg(feature = "serve")]
use crate::muse_tools::render_call_start;
use crate::muse_tools::{
    Function, RESULT_END, escape_header, render_call, render_functions, render_result_start,
};
use crate::tokenizer::{Content, ContentPart, Message, Role, TokenId, TokenizerError};

pub const MUSE_VOCAB_SIZE: u32 = 202_048;
pub const MUSE_BOS_ID: u32 = 200_000;
pub const MUSE_EOS_ID: u32 = 200_001;
pub const MUSE_EOM_ID: u32 = 200_007;
pub const MUSE_EOT_ID: u32 = 200_008;
pub const MUSE_START_ID: u32 = 200_022;
pub const MUSE_MESSAGE_ID: u32 = 200_023;

/// How many texts keep the tokens that Muse wrote. One in 100 requests of coding agents
/// needed such a text.
const OWN_TEXTS: usize = 100;

/// Muse tokenizer and chat rendering failures.
#[derive(Debug)]
pub enum MuseTokenizerError {
    Load(String),
    Encode(String),
    Decode(String),
    Unsupported(String),
}

impl std::fmt::Display for MuseTokenizerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(detail) => write!(formatter, "cannot load Muse tokenizer: {detail}"),
            Self::Encode(detail) => write!(formatter, "Muse tokenization failed: {detail}"),
            Self::Decode(detail) => write!(formatter, "Muse detokenization failed: {detail}"),
            Self::Unsupported(detail) => write!(formatter, "unsupported Muse message: {detail}"),
        }
    }
}

impl std::error::Error for MuseTokenizerError {}

/// A text of a reply with the tokens that Muse wrote.
struct OwnText {
    /// How many tokens stand before it. The same text elsewhere, such as the header of
    /// another call, keeps the usual tokens.
    place: usize,
    text: String,
    ids: Vec<u32>,
}

/// Loaded Muse Glimmer tokenizer.
pub struct MuseTokenizer {
    inner: tokenizers::Tokenizer,
    /// Texts that Muse has split in another way, the oldest first.
    own: Mutex<VecDeque<OwnText>>,
    /// Has them for the next start: a line with the place and the tokens of each.
    file: Option<PathBuf>,
}

impl MuseTokenizer {
    /// Load a `tokenizer.json` file from a Muse model directory.
    pub fn from_file(path: &Path) -> Result<Self, MuseTokenizerError> {
        let inner = tokenizers::from_file(path)
            .map_err(|error| MuseTokenizerError::Load(error.to_string()))?;
        Ok(Self::new(inner))
    }

    fn new(inner: tokenizers::Tokenizer) -> Self {
        Self {
            inner,
            own: Mutex::default(),
            file: None,
        }
    }

    /// Encode text, recognizing Muse added special tokens without adding BOS.
    pub fn encode(&self, text: &str) -> Result<Vec<TokenId>, MuseTokenizerError> {
        self.encode_with(text, false)
    }

    fn encode_with(&self, text: &str, plain: bool) -> Result<Vec<TokenId>, MuseTokenizerError> {
        let options = EncodeOptions::default()
            .with_add_special_tokens(false)
            .with_encode_special_tokens(plain);
        let encodings = self
            .inner
            .encode(text, &options)
            .wait()
            .map_err(|error| MuseTokenizerError::Encode(error.to_string()))?;
        let encoding = encodings
            .first()
            .ok_or_else(|| MuseTokenizerError::Encode(String::from("empty encoding")))?;
        Ok(encoding.ids().iter().map(|id| TokenId::new(*id)).collect())
    }

    /// The header of a call and the beginning of its text.
    #[cfg(feature = "serve")]
    pub(crate) fn encode_call(&self, name: &str) -> Result<[Vec<u32>; 2], MuseTokenizerError> {
        let start = self.encode_ids(&[Piece::Text(render_call_start(name))])?;
        Ok([self.encode_header(name)?, start])
    }

    /// The end of a header, which says who gets the message.
    #[cfg(feature = "serve")]
    pub(crate) fn encode_header(&self, recipient: &str) -> Result<Vec<u32>, MuseTokenizerError> {
        let recipient = format!(" to={}", escape_header(recipient));
        self.encode_ids(&[Piece::Text(recipient), Piece::Special("<|message|>")])
    }

    #[cfg(feature = "serve")]
    fn encode_ids(&self, pieces: &[Piece]) -> Result<Vec<u32>, MuseTokenizerError> {
        let ids = self.encode_pieces(pieces)?;
        Ok(ids.iter().map(|id| id.value()).collect())
    }

    fn encode_pieces(&self, pieces: &[Piece]) -> Result<Vec<TokenId>, MuseTokenizerError> {
        let mut ids = Vec::new();
        for piece in pieces {
            ids.extend(match piece {
                Piece::Special(token) => self.encode_with(token, false)?,
                Piece::Text(text) => self.encode_text(ids.len(), text)?,
                Piece::Picture(numbers) => numbers.iter().map(|id| TokenId::new(*id)).collect(),
            });
        }
        Ok(ids)
    }

    /// Goes on with the texts in this file.
    #[cfg(feature = "serve")]
    pub(crate) fn with_own_texts(mut self, file: PathBuf) -> Self {
        let read = |line: &str| {
            let numbers: Result<Vec<u32>, _> = line.split(' ').map(str::parse).collect();
            let numbers = numbers.ok()?;
            let (place, ids) = numbers.split_first()?;
            Some(OwnText {
                place: *place as usize,
                text: self.decode_ids(ids).ok()?,
                ids: Vec::from(ids),
            })
        };
        let lines = fs::read_to_string(&file).unwrap_or_default();
        self.own = Mutex::new(lines.lines().filter_map(read).collect());
        self.file = Some(file);
        self
    }

    fn encode_text(&self, place: usize, text: &str) -> Result<Vec<TokenId>, MuseTokenizerError> {
        let same = |own: &&OwnText| own.place == place && own.text == text;
        if let Some(own) = self.own().iter().rev().find(same) {
            return Ok(own.ids.iter().map(|id| TokenId::new(*id)).collect());
        }
        self.encode_with(text, true)
    }

    fn own(&self) -> MutexGuard<'_, VecDeque<OwnText>> {
        self.own
            .lock()
            .expect("no thread fails while it holds them")
    }

    fn keep(&self, text: OwnText) {
        let mut own = self.own();
        own.push_back(text);
        if own.len() > OWN_TEXTS {
            own.pop_front();
        }
        let Some(file) = &self.file else {
            return;
        };
        let mut lines = String::new();
        for OwnText { place, ids, .. } in own.iter() {
            lines.push_str(&place.to_string());
            for id in ids {
                lines.push(' ');
                lines.push_str(&id.to_string());
            }
            lines.push('\n');
        }
        if let Err(error) = fs::write(file, lines) {
            eprintln!("cannot keep the tokens of Muse on disk: {error}");
        }
    }

    /// Keeps the tokens of the texts in a reply that the tokenizer would split in another way.
    /// The next prompt repeats the reply in the same place, and the KV cache only has the
    /// tokens of Muse.
    pub(crate) fn remember(
        &self,
        mut place: usize,
        reply: &[u32],
    ) -> Result<(), MuseTokenizerError> {
        for ids in reply.split(|id| *id >= MUSE_BOS_ID) {
            let text = self.decode_ids(ids)?;
            let usual = self.encode_text(place, &text)?;
            if !usual.iter().map(TokenId::value).eq(ids.iter().copied()) {
                self.keep(OwnText {
                    place,
                    text,
                    ids: Vec::from(ids),
                });
            }
            place += ids.len() + 1;
        }
        Ok(())
    }

    /// Decode token IDs to UTF-8 text using the model's byte-level decoder.
    pub fn decode(&self, tokens: &[TokenId]) -> Result<String, MuseTokenizerError> {
        let ids: Vec<u32> = tokens.iter().map(|token| token.value()).collect();
        self.decode_ids(&ids)
    }

    fn decode_ids(&self, ids: &[u32]) -> Result<String, MuseTokenizerError> {
        self.inner
            .decode(ids, &DecodeOptions::default())
            .map_err(|error| MuseTokenizerError::Decode(error.to_string()))
    }

    /// Encode a chat using the Muse Glimmer chat markers.
    pub fn encode_chat(
        &self,
        messages: &[Message],
        tools: &[Function],
        add_generation_prompt: bool,
        current_date: Option<&str>,
        reasoning_effort: &ReasoningEffort,
    ) -> Result<Vec<TokenId>, MuseTokenizerError> {
        self.encode_pieces(&render_chat(
            messages,
            tools,
            add_generation_prompt,
            current_date,
            reasoning_effort,
        )?)
    }
}

/// A piece of a prompt. The official chat template adds a space to every `<|` in a text, so
/// that nobody can write special tokens. Then an agent could not change such a line of a file.
#[derive(Debug, PartialEq, Eq)]
pub enum Piece {
    Special(&'static str),
    Text(String),
    /// The numbers that stand for its tokens.
    Picture(Vec<u32>),
}

/// How long the model reasons before it answers. The official chat template
/// defines the levels and the default.
#[derive(Debug, Default, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
    #[default]
    Xhigh,
}

impl std::str::FromStr for ReasoningEffort {
    type Err = &'static str;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::Xhigh),
            _ => Err("reasoning effort must be low, medium, high or xhigh"),
        }
    }
}

fn unsupported(error: impl std::fmt::Display) -> MuseTokenizerError {
    MuseTokenizerError::Unsupported(error.to_string())
}

fn message_text(message: &Message) -> Result<String, MuseTokenizerError> {
    Ok(message.content_text().map_err(unsupported)?.join(""))
}

/// The texts of a message and its pictures between them.
fn message_pieces(
    message: &Message,
    start: String,
    end: &str,
) -> Result<Vec<Piece>, MuseTokenizerError> {
    let (mut pieces, mut text) = (Vec::new(), start);
    match message.content() {
        None => {}
        Some(Content::Text(more)) => text.push_str(more),
        Some(Content::Parts(parts)) => {
            for part in parts {
                match part {
                    ContentPart::Text(more) => text.push_str(more),
                    ContentPart::Image(numbers) => pieces.extend([
                        Piece::Text(take(&mut text)),
                        Piece::Special("<|image_start|>"),
                        Piece::Picture(Vec::from(&numbers[..])),
                        Piece::Special("<|image_end|>"),
                    ]),
                    ContentPart::Video | ContentPart::Audio => {
                        return Err(unsupported(TokenizerError::UnsupportedContent));
                    }
                }
            }
        }
    }
    pieces.push(Piece::Text(text + end));
    Ok(pieces)
}

fn push_message(
    output: &mut Vec<Piece>,
    header: impl Into<String>,
    body: impl Into<String>,
    end: &'static str,
) {
    push_pieces(output, header, [Piece::Text(body.into())], end);
}

fn push_pieces(
    output: &mut Vec<Piece>,
    header: impl Into<String>,
    body: impl IntoIterator<Item = Piece>,
    end: &'static str,
) {
    output.extend([
        Piece::Special("<|start|>"),
        Piece::Text(header.into()),
        Piece::Special("<|message|>"),
    ]);
    output.extend(body);
    output.push(Piece::Special(end));
}

/// Render Muse Glimmer 1.5's chat template without video.
pub fn render_chat(
    messages: &[Message],
    tools: &[Function],
    add_generation_prompt: bool,
    current_date: Option<&str>,
    reasoning_effort: &ReasoningEffort,
) -> Result<Vec<Piece>, MuseTokenizerError> {
    let strength = match reasoning_effort {
        ReasoningEffort::Low => 8,
        ReasoningEffort::Medium => 32,
        ReasoningEffort::High => 256,
        ReasoningEffort::Xhigh => 512,
    };
    let mut output = vec![Piece::Special("<|begin_of_text|>")];
    let mut rest = messages;
    let mut instructions: Option<String> = None;
    if let Some(first) = messages.first()
        && matches!(first.role_ref(), Role::System | Role::Developer)
    {
        let text = message_text(first)?
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH");
        instructions = Some(text);
        rest = &messages[1..];
    }
    let mut system_parts: Vec<String> = Vec::new();
    system_parts.push(String::from(
        "You are an open source large language model trained by Meta Superintelligence Labs",
    ));
    system_parts.push(String::from("Knowledge cutoff: 2026-02-28."));
    if let Some(date) = current_date {
        system_parts.push(format!("Current date: {date}."));
    }
    let strength_present = instructions
        .as_deref()
        .map(|text| text.to_ascii_lowercase().contains("reasoning strength:"))
        .unwrap_or(false);
    if let Some(text) = instructions {
        system_parts.push(text);
    }
    if !tools.is_empty() {
        system_parts.push(render_functions(tools));
    }
    if !strength_present {
        system_parts.push(format!("Reasoning strength: {strength}."));
    }
    let (tool_line, tool_recipient) = match tools.first() {
        Some(tool) => (
            "- \"tool\" or \"[tool name]\": the name of the tool to call.\n",
            format!(", \"[func_name] (e.g., {})\"", escape_header(tool.name())),
        ),
        None => ("", String::new()),
    };
    system_parts.push(format!(
        "Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
{tool_line}\
- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
# Valid recipients: \"self\", \"commentary\"{tool_recipient}, \"user\"."
    ));
    push_message(&mut output, "system", system_parts.join("\n\n"), "<|eot|>");
    for (index, message) in rest.iter().enumerate() {
        let body = || message_pieces(message, String::new(), "");
        match message.role_ref() {
            Role::System => push_pieces(&mut output, "system", body()?, "<|eot|>"),
            Role::Developer => push_pieces(&mut output, "developer", body()?, "<|eot|>"),
            Role::User => push_pieces(&mut output, "user", body()?, "<|eot|>"),
            Role::Assistant => {
                let body = message_text(message)?;
                let reasoning = message.reasoning_text();
                if let Some(text) = reasoning
                    && !text.is_empty()
                {
                    push_message(&mut output, "assistant to=self", text, "<|eom|>");
                }
                let calls = message.tool_calls();
                if calls.is_empty() {
                    if !body.is_empty() || reasoning.is_none() {
                        push_message(&mut output, "assistant to=user", body, "<|eot|>");
                    }
                } else if !body.is_empty() {
                    push_message(&mut output, "assistant to=commentary", body, "<|eom|>");
                }
                for (index, call) in calls.iter().enumerate() {
                    let header = format!("assistant to={}", escape_header(call.name()));
                    let last = index + 1 == calls.len();
                    let end = if last { "<|eot|>" } else { "<|eom|>" };
                    push_message(&mut output, header, render_call(call, tools), end);
                }
            }
            Role::Tool => {
                let call = rest[..index]
                    .iter()
                    .rev()
                    .flat_map(Message::tool_calls)
                    .find(|call| call.id() == message.tool_call_id())
                    .ok_or_else(|| {
                        MuseTokenizerError::Unsupported(String::from(
                            "tool result without a matching tool call",
                        ))
                    })?;
                let header = format!("tool {}", escape_header(call.name()));
                let start = render_result_start(call.name());
                let body = message_pieces(message, start, RESULT_END)?;
                push_pieces(&mut output, header, body, "<|eot|>");
            }
        }
    }
    if add_generation_prompt {
        output.push(Piece::Special("<|start|>"));
        output.push(Piece::Text(String::from("assistant")));
    }
    Ok(output)
}

/// A piece of a Muse reply. The model reasons in private before it answers.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ReplyText {
    Reasoning(String),
    Content(String),
    Call { name: String, body: String },
}

enum Channel {
    Text(fn(String) -> ReplyText),
    Call(String),
}

/// Reads a reply message by message. A header names the recipient of each one,
/// and the prompt ends inside the first header.
pub(crate) struct ReplyDecoder<'a> {
    tokenizer: &'a MuseTokenizer,
    pending: Vec<u32>,
    channel: Option<Channel>,
    begun: [bool; 2],
}

impl<'a> ReplyDecoder<'a> {
    pub(crate) fn new(tokenizer: &'a MuseTokenizer) -> Self {
        Self {
            tokenizer,
            pending: Vec::new(),
            channel: None,
            begun: [false; 2],
        }
    }

    pub(crate) fn step(&mut self, id: u32) -> Result<Option<ReplyText>, MuseTokenizerError> {
        match id {
            MUSE_EOM_ID | MUSE_START_ID => self.finish(true),
            MUSE_MESSAGE_ID => {
                let header = self.tokenizer.decode_ids(&take(&mut self.pending))?;
                let recipient = header.rsplit_once(" to=").map_or("user", |(_, name)| name);
                let channel: fn(String) -> ReplyText = match recipient {
                    "self" => ReplyText::Reasoning,
                    "user" | "commentary" => ReplyText::Content,
                    name => {
                        self.channel = Some(Channel::Call(String::from(name)));
                        return Ok(None);
                    }
                };
                self.channel = Some(Channel::Text(channel));
                let private = usize::from(recipient == "self");
                let again = replace(&mut self.begun[private], true);
                Ok(again.then(|| channel(String::from("\n\n"))))
            }
            _ => {
                self.pending.push(id);
                let Some(Channel::Text(channel)) = self.channel else {
                    return Ok(None);
                };
                let text = self.tokenizer.decode_ids(&self.pending)?;
                if text.ends_with(char::REPLACEMENT_CHARACTER) {
                    return Ok(None);
                }
                self.pending.clear();
                Ok((!text.is_empty()).then(|| channel(text)))
            }
        }
    }

    /// End the message. A text that was cut short may stop inside a character, and a call
    /// that was cut short lacks arguments.
    pub(crate) fn finish(
        &mut self,
        complete: bool,
    ) -> Result<Option<ReplyText>, MuseTokenizerError> {
        let Some(channel) = self.channel.take() else {
            return Ok(None);
        };
        let mut text = self.tokenizer.decode_ids(&take(&mut self.pending))?;
        let channel = match channel {
            Channel::Text(channel) => channel,
            Channel::Call(name) => {
                return Ok(complete.then_some(ReplyText::Call { name, body: text }));
            }
        };
        if !complete && text.ends_with(char::REPLACEMENT_CHARACTER) {
            text.pop();
        }
        Ok((!text.is_empty()).then(|| channel(text)))
    }
}

/// Muse stop token IDs from generation_config.json (EOS and EOT).
pub fn stop_token_ids() -> [TokenId; 2] {
    [TokenId::new(MUSE_EOS_ID), TokenId::new(MUSE_EOT_ID)]
}

/// True when an ID is one of the Muse stop IDs.
pub fn is_stop_token(token: &TokenId) -> bool {
    token.value() == MUSE_EOS_ID || token.value() == MUSE_EOT_ID
}

/// True when an ID is inside the Muse vocabulary including added tokens.
pub fn is_valid_token(token: &TokenId) -> bool {
    token.value() < MUSE_VOCAB_SIZE
}

/// Convert a tokenizer error into the shared CLI tokenizer error type.
pub fn map_error(error: MuseTokenizerError) -> TokenizerError {
    match error {
        MuseTokenizerError::Decode(_) => TokenizerError::InvalidUtf8,
        _ => TokenizerError::UnsupportedMode,
    }
}

/// A few text tokens and a call plus the control tokens of the real vocabulary.
#[cfg(test)]
pub(crate) fn reply_tokenizer() -> MuseTokenizer {
    let inner = tokenizers::from_str(
        r#"{
        "version":"1.0",
        "added_tokens":[
            {"id":5,"content":"assistant","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
            {"id":6,"content":" to=self","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
            {"id":7,"content":" to=commentary","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
            {"id":8,"content":" to=user","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
            {"id":10,"content":" to=now","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
            {"id":11,"content":"<atem:function_calls>\n<atem:invoke name=\"now\">\n","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
            {"id":12,"content":"</atem:invoke>\n</atem:function_calls>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
            {"id":13,"content":"<atem:parameter name=\"at\">7</atem:parameter>\n</atem:invoke>\n</atem:function_calls>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
            {"id":200007,"content":"<|eom|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":200008,"content":"<|eot|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":200022,"content":"<|start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":200023,"content":"<|message|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":200080,"content":"<|image_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":200081,"content":"<|image_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
        ],
        "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
        "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
        "model":{"type":"BPE","vocab":{
            "a":0,"ã":1,"ģ":2,"Ĥ":3,"aã":4,"assistant":5," to=self":6," to=commentary":7," to=user":8,"5":9,
            " to=now":10,"<atem:function_calls>\n<atem:invoke name=\"now\">\n":11,"</atem:invoke>\n</atem:function_calls>":12,
            "<atem:parameter name=\"at\">7</atem:parameter>\n</atem:invoke>\n</atem:function_calls>":13,
            "<|eom|>":200007,"<|eot|>":200008,"<|start|>":200022,"<|message|>":200023,
            "<|image_start|>":200080,"<|image_end|>":200081
        },"merges":[]}
    }"#,
    )
    .unwrap();
    MuseTokenizer::new(inner)
}

/// The digit 5, which no other default instruction contains.
#[cfg(test)]
pub(crate) const STRENGTH_512: u32 = 9;

/// Reasons "aa" and answers "あa".
#[cfg(test)]
pub(crate) const REPLY: [u32; 13] = [
    6, 200_023, 0, 0, 200_007, 200_022, 5, 8, 200_023, 1, 2, 3, 0,
];

#[cfg(test)]
fn read_reply(ids: &[u32], complete: bool) -> Result<Vec<ReplyText>, MuseTokenizerError> {
    let tokenizer = reply_tokenizer();
    let mut decoder = ReplyDecoder::new(&tokenizer);
    let mut texts = Vec::new();
    for id in ids {
        texts.extend(decoder.step(*id)?);
    }
    texts.extend(decoder.finish(complete)?);
    Ok(texts)
}

#[cfg(test)]
fn reasoning(text: &str) -> ReplyText {
    ReplyText::Reasoning(String::from(text))
}

#[cfg(test)]
fn content(text: &str) -> ReplyText {
    ReplyText::Content(String::from(text))
}

#[test]
fn a_text_keeps_the_tokens_that_muse_wrote_in_its_place() {
    let tokenizer = reply_tokenizer();
    let ids = |place: usize| {
        let ids = tokenizer.encode_text(place, "aあ").unwrap();
        Vec::from_iter(ids.iter().map(TokenId::value))
    };
    // Token 4 is the "a" with the first byte of the next character.
    let (usual, own) = ([0, 1, 2, 3], [4, 2, 3]);
    let reply = [&[5, MUSE_MESSAGE_ID][..], &own, &[MUSE_EOM_ID], &usual].concat();
    tokenizer.remember(7, &reply).unwrap();
    assert_eq!([ids(7), ids(9), ids(13)], [&usual[..], &own, &usual]);
    // Another reply to the same prompt.
    tokenizer.remember(9, &usual).unwrap();
    assert_eq!(ids(9), usual);

    for place in 20..=20 + OWN_TEXTS {
        tokenizer.remember(place, &own).unwrap();
    }
    assert_eq!([ids(20), ids(21)], [&usual[..], &own]);
}

#[cfg(feature = "serve")]
#[test]
fn texts_with_tokens_of_their_own_survive_a_restart() {
    let name = format!("breeze-own-texts-{}", std::process::id());
    let file = std::env::temp_dir().join(name);
    let start = || reply_tokenizer().with_own_texts(PathBuf::from(&file));
    let own = [4, 2, 3];
    start().remember(9, &own).unwrap();
    // A crash may leave a part of a line.
    let lines = fs::read_to_string(&file).unwrap();
    fs::write(&file, lines + "x 4\n\n20 4").unwrap();
    let ids = start().encode_text(9, "aあ").unwrap();
    assert!(ids.iter().map(TokenId::value).eq(own));
    fs::remove_file(file).unwrap();
}

#[test]
fn replies_are_split_at_the_message_headers() {
    assert_eq!(
        read_reply(&REPLY, true).unwrap(),
        [reasoning("a"), reasoning("a"), content("あ"), content("a")]
    );
}

#[cfg(test)]
fn call(body: &str) -> ReplyText {
    ReplyText::Call {
        name: String::from("now"),
        body: String::from(body),
    }
}

#[test]
fn calls_are_read_whole_and_one_per_message() {
    let reply = [
        7, 200_023, 0, 200_007, 200_022, 5, 10, 200_023, 0, 0, 200_007, 200_022, 5, 10, 200_023, 1,
        2, 3,
    ];
    assert_eq!(
        read_reply(&reply, true).unwrap(),
        [content("a"), call("aa"), call("あ")]
    );
    assert_eq!(
        read_reply(&reply, false).unwrap(),
        [content("a"), call("aa")]
    );
}

#[test]
fn updates_stay_visible_and_apart_from_the_answer() {
    let reply = [7, 200_023, 0, 200_007, 200_022, 5, 8, 200_023, 0];
    assert_eq!(
        read_reply(&reply, true).unwrap(),
        [content("a"), content("\n\n"), content("a")]
    );
}

#[test]
fn a_reply_cut_in_a_header_shows_only_complete_messages() {
    assert_eq!(read_reply(&[6], false).unwrap(), []);
    let reply = [6, 200_023, 0, 200_007, 200_022, 5, 8];
    assert_eq!(read_reply(&reply, false).unwrap(), [reasoning("a")]);
}

#[test]
fn a_reply_that_ends_inside_a_character_is_not_lost() {
    let reply = [8, 200_023, 0, 4];
    assert_eq!(
        read_reply(&reply, false).unwrap(),
        [content("a"), content("a")]
    );
    assert_eq!(
        read_reply(&reply, true).unwrap(),
        [content("a"), content("a\u{fffd}")]
    );
    assert_eq!(
        read_reply(&[6, 200_023, 4, 200_007, 200_022, 5], false).unwrap(),
        [reasoning("a\u{fffd}")]
    );
}
