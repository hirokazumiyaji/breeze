//! A single reviewed JSON parser for configuration, headers and transport data.

use std::collections::BTreeMap;

const MAX_DEPTH: usize = 128;

/// A parsed JSON value.
#[derive(Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

/// A syntax error in a JSON document.
#[derive(Debug, PartialEq, Eq)]
pub struct JsonError {
    message: String,
}

impl JsonError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Return the diagnostic text.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for JsonError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for JsonError {}

/// An order-preserving JSON value for protocol rendering.
#[derive(Debug, PartialEq, Eq)]
pub enum OrderedJson {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<OrderedJson>),
    Object(Vec<(String, OrderedJson)>),
}

impl OrderedJson {
    /// Parse one complete JSON document while preserving object key order.
    pub fn parse(text: &str) -> Result<Self, JsonError> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            index: 0,
        };
        parser.skip_whitespace();
        let value = parser.parse_value(0)?;
        parser.skip_whitespace();
        if parser.index != parser.bytes.len() {
            return Err(JsonError::new(format!(
                "trailing JSON at byte {}",
                parser.index
            )));
        }
        Ok(value)
    }

    /// Render with Python `json.dumps(..., ensure_ascii=False)` spacing.
    pub fn render_json(&self, output: &mut String) {
        match self {
            Self::Null => output.push_str("null"),
            Self::Bool(value) => output.push_str(if *value { "true" } else { "false" }),
            Self::Number(text) => output.push_str(text),
            Self::String(text) => render_string(text, output),
            Self::Array(items) => {
                output.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        output.push_str(", ");
                    }
                    item.render_json(output);
                }
                output.push(']');
            }
            Self::Object(pairs) => {
                output.push('{');
                for (index, (key, value)) in pairs.iter().enumerate() {
                    if index > 0 {
                        output.push_str(", ");
                    }
                    render_string(key, output);
                    output.push_str(": ");
                    value.render_json(output);
                }
                output.push('}');
            }
        }
    }

    pub(crate) fn get(&self, name: &str) -> Option<&Self> {
        let Self::Object(pairs) = self else {
            return None;
        };
        let (_, value) = pairs.iter().find(|(key, _)| key == name)?;
        Some(value)
    }

    pub(crate) fn into_value(self) -> JsonValue {
        match self {
            Self::Null => JsonValue::Null,
            Self::Bool(value) => JsonValue::Bool(value),
            Self::Number(value) => JsonValue::Number(value),
            Self::String(value) => JsonValue::String(value),
            Self::Array(items) => {
                JsonValue::Array(items.into_iter().map(Self::into_value).collect())
            }
            Self::Object(pairs) => {
                let mut map = BTreeMap::new();
                for (key, value) in pairs {
                    map.insert(key, value.into_value());
                }
                JsonValue::Object(map)
            }
        }
    }
}

pub(crate) fn render_string(text: &str, output: &mut String) {
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{0008}' => output.push_str("\\b"),
            '\u{000C}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            value if (value as u32) < 0x20 => {
                output.push_str("\\u");
                let code = value as u32;
                for shift in [12_u32, 8, 4, 0] {
                    let digit = (code >> shift) & 0xF;
                    let encoded = if digit < 10 {
                        b'0' + digit as u8
                    } else {
                        b'a' + (digit - 10) as u8
                    };
                    output.push(encoded as char);
                }
            }
            value => output.push(value),
        }
    }
    output.push('"');
}

fn python_float_repr(value: f64) -> String {
    if value.is_infinite() {
        return String::from(if value.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        });
    }
    if value.is_nan() {
        return String::from("NaN");
    }
    let negative = value.is_sign_negative();
    let magnitude = value.abs();
    let shortest = format!("{magnitude:e}");
    let shortest_mantissa = shortest
        .split_once('e')
        .expect("scientific formatting has an exponent")
        .0;
    let digit_count = shortest_mantissa
        .chars()
        .filter(|character| character.is_ascii_digit())
        .count();
    let candidate = format!("{:.*e}", digit_count.saturating_sub(1), magnitude);
    let chosen = if candidate
        .parse::<f64>()
        .is_ok_and(|value| value.to_bits() == magnitude.to_bits())
    {
        candidate
    } else {
        shortest
    };
    let (mantissa, exponent_text) = chosen
        .split_once('e')
        .expect("scientific formatting has an exponent");
    let mut digits = String::new();
    let exponent = exponent_text
        .parse::<i32>()
        .expect("scientific exponent fits i32");
    for character in mantissa.chars() {
        if character.is_ascii_digit() {
            digits.push(character);
        }
    }
    if digits.is_empty() {
        digits.push('0');
    }
    let mut output = String::new();
    if negative {
        output.push('-');
    }
    if (-4..16).contains(&exponent) {
        if exponent >= 0 {
            let integer_digits = exponent as usize + 1;
            if digits.len() <= integer_digits {
                output.push_str(&digits);
                for _ in digits.len()..integer_digits {
                    output.push('0');
                }
                output.push_str(".0");
            } else {
                output.push_str(&digits[..integer_digits]);
                output.push('.');
                output.push_str(&digits[integer_digits..]);
            }
        } else {
            output.push_str("0.");
            for _ in 0..(-exponent - 1) {
                output.push('0');
            }
            output.push_str(&digits);
        }
    } else {
        output.push(digits.as_bytes()[0] as char);
        if digits.len() > 1 {
            output.push('.');
            output.push_str(&digits[1..]);
        }
        output.push('e');
        if exponent < 0 {
            output.push('-');
        } else {
            output.push('+');
        }
        let exponent_digits = exponent.unsigned_abs().to_string();
        if exponent_digits.len() < 2 {
            output.push('0');
        }
        output.push_str(&exponent_digits);
    }
    output
}

fn normalize_number(text: &str) -> Result<String, JsonError> {
    if !text.contains(['.', 'e', 'E']) {
        if text == "-0" {
            return Ok(String::from("0"));
        }
        return Ok(String::from(text));
    }
    let value = text
        .parse::<f64>()
        .map_err(|_| JsonError::new("JSON number is out of range"))?;
    Ok(python_float_repr(value))
}

impl JsonValue {
    /// Parse one complete JSON document.
    pub fn parse(text: &str) -> Result<Self, JsonError> {
        Ok(OrderedJson::parse(text)?.into_value())
    }

    /// Borrow the object map, if this is an object.
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Borrow the array items, if this is an array.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// Borrow the string, if this is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// Return the boolean, if this is a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// Parse the number as an unsigned 64-bit integer.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(text) => text.parse().ok(),
            _ => None,
        }
    }

    /// Parse the number as a signed 64-bit integer.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Number(text) => text.parse().ok(),
            _ => None,
        }
    }

    /// Consume the value and return an object map.
    pub fn into_object(self) -> Option<BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Consume the value and return array items.
    pub fn into_array(self) -> Option<Vec<JsonValue>> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// Consume the value and return a string.
    pub fn into_string(self) -> Option<String> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// Consume the value and return an unsigned integer.
    pub fn into_u64(self) -> Option<u64> {
        match self {
            Self::Number(text) => text.parse().ok(),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    index: usize,
}

impl<'a> Parser<'a> {
    fn parse_value(&mut self, depth: usize) -> Result<OrderedJson, JsonError> {
        if depth > MAX_DEPTH {
            return Err(JsonError::new("JSON nesting exceeds the depth limit"));
        }
        self.skip_whitespace();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(OrderedJson::String),
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(OrderedJson::Bool(true))
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(OrderedJson::Bool(false))
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(OrderedJson::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(JsonError::new(format!(
                "unexpected byte {other} at byte {}",
                self.index
            ))),
            None => Err(JsonError::new("unexpected end of JSON")),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<OrderedJson, JsonError> {
        self.expect(b'{')?;
        let mut pairs = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.index += 1;
            return Ok(OrderedJson::Object(pairs));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect(b':')?;
            let value = self.parse_value(depth)?;
            pairs.push((key, value));
            self.skip_whitespace();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => {
                    let mut keys: Vec<&str> = pairs.iter().map(|(key, _)| key.as_str()).collect();
                    keys.sort_unstable();
                    if let Some(window) = keys.windows(2).find(|window| window[0] == window[1]) {
                        return Err(JsonError::new(format!(
                            "duplicate JSON object key '{}'",
                            window[0]
                        )));
                    }
                    return Ok(OrderedJson::Object(pairs));
                }
                _ => {
                    return Err(JsonError::new(format!(
                        "expected ',' or '}}' at byte {}",
                        self.index
                    )));
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<OrderedJson, JsonError> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.index += 1;
            return Ok(OrderedJson::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_whitespace();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(OrderedJson::Array(items)),
                _ => {
                    return Err(JsonError::new(format!(
                        "expected ',' or ']' at byte {}",
                        self.index
                    )));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.expect(b'"')?;
        let mut bytes = Vec::new();
        loop {
            let Some(byte) = self.next() else {
                return Err(JsonError::new("unterminated JSON string"));
            };
            match byte {
                b'"' => {
                    return String::from_utf8(bytes)
                        .map_err(|_| JsonError::new("JSON string is not valid UTF-8"));
                }
                b'\\' => {
                    let Some(escaped) = self.next() else {
                        return Err(JsonError::new("unterminated JSON escape"));
                    };
                    match escaped {
                        b'"' => bytes.push(b'"'),
                        b'\\' => bytes.push(b'\\'),
                        b'/' => bytes.push(b'/'),
                        b'b' => bytes.push(0x08),
                        b'f' => bytes.push(0x0c),
                        b'n' => bytes.push(b'\n'),
                        b'r' => bytes.push(b'\r'),
                        b't' => bytes.push(b'\t'),
                        b'u' => {
                            let first = self.parse_hex4()?;
                            let code = if (0xD800..=0xDBFF).contains(&first) {
                                if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                    return Err(JsonError::new(
                                        "high surrogate is missing a low surrogate",
                                    ));
                                }
                                let second = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&second) {
                                    return Err(JsonError::new(
                                        "invalid low surrogate in JSON string",
                                    ));
                                }
                                0x10000
                                    + ((u32::from(first) - 0xD800) << 10)
                                    + (u32::from(second) - 0xDC00)
                            } else {
                                u32::from(first)
                            };
                            let Some(character) = char::from_u32(code) else {
                                return Err(JsonError::new(
                                    "invalid unicode escape in JSON string",
                                ));
                            };
                            let mut encoded = [0_u8; 4];
                            bytes.extend_from_slice(character.encode_utf8(&mut encoded).as_bytes());
                        }
                        other => {
                            return Err(JsonError::new(format!(
                                "invalid JSON escape \\{}",
                                other as char
                            )));
                        }
                    }
                }
                other if other < 0x20 => {
                    return Err(JsonError::new("control character in JSON string"));
                }
                other => bytes.push(other),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let mut value = 0_u16;
        for _ in 0..4 {
            let Some(byte) = self.next() else {
                return Err(JsonError::new("truncated unicode escape"));
            };
            let digit = match byte {
                b'0'..=b'9' => u16::from(byte - b'0'),
                b'a'..=b'f' => u16::from(byte - b'a') + 10,
                b'A'..=b'F' => u16::from(byte - b'A') + 10,
                _ => return Err(JsonError::new("invalid hex digit in JSON string")),
            };
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<OrderedJson, JsonError> {
        let start = self.index;
        if self.peek() == Some(b'-') {
            self.index += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.index += 1;
            }
            Some(b'1'..=b'9') => {
                self.index += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.index += 1;
                }
            }
            _ => return Err(JsonError::new("invalid JSON number")),
        }
        if self.peek() == Some(b'.') {
            self.index += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::new("invalid JSON fraction"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.index += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.index += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.index += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::new("invalid JSON exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.index += 1;
            }
        }
        let text = core::str::from_utf8(&self.bytes[start..self.index])
            .map_err(|_| JsonError::new("JSON number is not UTF-8"))?;
        Ok(OrderedJson::Number(normalize_number(text)?))
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.index += 1;
        }
    }

    fn expect_literal(&mut self, literal: &[u8]) -> Result<(), JsonError> {
        let end = self.index + literal.len();
        if self.bytes.get(self.index..end) == Some(literal) {
            self.index = end;
            Ok(())
        } else {
            Err(JsonError::new(format!(
                "expected literal at byte {}",
                self.index
            )))
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), JsonError> {
        match self.next() {
            Some(byte) if byte == expected => Ok(()),
            _ => Err(JsonError::new(format!(
                "expected '{}' at byte {}",
                expected as char, self.index
            ))),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.index).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.index += 1;
        Some(byte)
    }
}

#[cfg(test)]
mod tests {
    use super::{JsonValue, OrderedJson, python_float_repr};

    #[test]
    fn parses_nested_documents_and_rejects_duplicates() {
        let value = JsonValue::parse(r#"{"a":[1,true,null,"x\n\u263a"],"b":{"c":-2}}"#)
            .expect("valid JSON");
        let object = value.as_object().expect("object");
        assert_eq!(object.len(), 2);
        let duplicate = JsonValue::parse(r#"{"a":1,"a":2}"#);
        assert!(duplicate.is_err());
        let trailing = JsonValue::parse("{} trailing");
        assert!(trailing.is_err());
    }

    #[test]
    fn ordered_rendering_matches_python_json_dumps() {
        let text = r#"{"z":1.00,"a":1e5,"nested":{"b":1e-5,"c":1.0,"d":-0.0,"e":0.0001,"f":1e16,"g":"é\n","h":true,"i":null},"arr":[1,2]}"#;
        let value = OrderedJson::parse(text).expect("valid JSON");
        let mut rendered = String::new();
        value.render_json(&mut rendered);
        assert_eq!(
            rendered,
            r#"{"z": 1.0, "a": 100000.0, "nested": {"b": 1e-05, "c": 1.0, "d": -0.0, "e": 0.0001, "f": 1e+16, "g": "é\n", "h": true, "i": null}, "arr": [1, 2]}"#
        );
        let integers = OrderedJson::parse("[-0,0,12345678901234567890]").expect("integer JSON");
        let mut rendered = String::new();
        integers.render_json(&mut rendered);
        assert_eq!(rendered, "[0, 0, 12345678901234567890]");
        let parsed = JsonValue::parse("{\"value\":1.00}").expect("value JSON");
        assert_eq!(
            parsed.into_object().expect("object").remove("value"),
            Some(JsonValue::Number(String::from("1.0")))
        );
        let unicode = OrderedJson::parse("\"a\\u2028b\\u2029c\"").expect("unicode JSON");
        let mut rendered = String::new();
        unicode.render_json(&mut rendered);
        assert_eq!(rendered, "\"a\u{2028}b\u{2029}c\"");
        for (exponent, expected) in [
            (-24, "5.960464477539063e-08"),
            (-44, "5.684341886080802e-14"),
            (-77, "6.617444900424222e-24"),
            (-25, "2.9802322387695312e-08"),
            (-1074, "5e-324"),
            (89, "6.189700196426902e+26"),
            (1023, "8.98846567431158e+307"),
            (-1017, "7.120236347223045e-307"),
        ] {
            assert_eq!(python_float_repr(power_of_two(exponent)), expected);
        }
    }

    fn power_of_two(exponent: i32) -> f64 {
        if exponent >= -1022 {
            f64::from_bits(((exponent + 1023) as u64) << 52)
        } else {
            f64::from_bits(1_u64 << ((exponent + 1074) as u32))
        }
    }
}
