//! Strict JSON-schema constraints and forced spans behind `structured`.

use std::fmt;

use crate::json::OrderedJson;

/// Constraint failures.
#[derive(Debug, PartialEq, Eq)]
pub enum ConstraintError {
    InvalidSchema,
    SchemaTooLarge,
    SchemaTooDeep,
    UnsupportedKeyword,
    UnboundedArray,
    EmptyMask,
    TokenNotAllowed,
    InvalidToken,
    InvalidCheckpoint,
    LimitTooLarge,
    Finished,
    InvalidValue,
}

impl fmt::Display for ConstraintError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidSchema => "schema is invalid or unsupported",
            Self::SchemaTooLarge => "schema exceeds 64 KiB",
            Self::SchemaTooDeep => "schema nesting exceeds 16",
            Self::UnsupportedKeyword => "schema uses an unsupported keyword",
            Self::UnboundedArray => "array schema is unbounded",
            Self::EmptyMask => "constraint permits no token",
            Self::TokenNotAllowed => "token is not permitted by the constraint",
            Self::InvalidToken => "token has no byte encoding",
            Self::InvalidCheckpoint => "constraint checkpoint is invalid",
            Self::LimitTooLarge => "forced span limit exceeds 32",
            Self::Finished => "constraint rejected",
            Self::InvalidValue => "final value does not match the schema",
        })
    }
}

impl std::error::Error for ConstraintError {}

/// Byte table consumed by the grammar engine. Multiple IDs may share bytes.
pub struct TokenTable {
    entries: Vec<Vec<u8>>,
}

impl TokenTable {
    pub fn from_bytes(entries: Vec<Vec<u8>>) -> Self {
        Self { entries }
    }

    pub fn from_qwen4() -> Self {
        let mut entries = Vec::with_capacity(crate::tokenizer::VOCAB_SIZE as usize);
        for id in 0..crate::tokenizer::VOCAB_SIZE {
            let bytes = crate::tokenizer::token_bytes(crate::tokenizer::TokenId::new(id))
                .map(|value| {
                    let mut copy = Vec::with_capacity(value.len());
                    copy.extend_from_slice(value);
                    copy
                })
                .unwrap_or_default();
            entries.push(bytes);
        }
        Self { entries }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        self.entries.get(id as usize).map(|value| value.as_slice())
    }
}

/// Token permission bitset.
pub struct TokenMask {
    bits: Vec<u64>,
    len: usize,
}

impl TokenMask {
    fn new(len: usize) -> Self {
        Self {
            bits: vec![0_u64; len.div_ceil(64)],
            len,
        }
    }

    fn set(&mut self, id: u32) {
        let index = id as usize;
        if index < self.len {
            self.bits[index / 64] |= 1_u64 << (index % 64);
        }
    }

    pub fn allows(&self, id: u32) -> bool {
        let index = id as usize;
        if index >= self.len {
            return false;
        }
        (self.bits[index / 64] >> (index % 64)) & 1 != 0
    }

    pub fn is_empty(&self) -> bool {
        self.bits.iter().all(|word| *word == 0)
    }

    pub fn count(&self) -> usize {
        self.bits
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    pub fn singleton(&self) -> Result<u32, ConstraintError> {
        if self.count() != 1 {
            return Err(ConstraintError::EmptyMask);
        }
        for (index, word) in self.bits.iter().enumerate() {
            if *word != 0 {
                let bit = word.trailing_zeros() as usize;
                return u32::try_from(index * 64 + bit).map_err(|_| ConstraintError::InvalidToken);
            }
        }
        Err(ConstraintError::EmptyMask)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum EnumValue {
    String(Vec<u8>),
    Bool(bool),
    Integer(i64),
}

#[derive(Debug, PartialEq, Eq)]
enum SchemaKind {
    Object(Vec<Property>),
    Array {
        items: Box<Schema>,
        min_items: usize,
        max_items: usize,
    },
    String,
    Boolean,
    Integer,
    Number,
    Enum(Vec<EnumValue>),
}

#[derive(Debug, PartialEq, Eq)]
struct Property {
    name: Vec<u8>,
    required: bool,
    schema: Schema,
}

#[derive(Debug, PartialEq, Eq)]
struct Schema {
    kind: SchemaKind,
}

fn json_field<'a>(pairs: &'a [(String, OrderedJson)], name: &str) -> Option<&'a OrderedJson> {
    pairs
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value)
}

fn check_keywords(
    pairs: &[(String, OrderedJson)],
    allowed: &[&str],
) -> Result<(), ConstraintError> {
    for (key, _) in pairs {
        if !allowed.contains(&key.as_str()) {
            return Err(ConstraintError::UnsupportedKeyword);
        }
    }
    Ok(())
}

fn parse_non_negative(value: &OrderedJson) -> Result<usize, ConstraintError> {
    match value {
        OrderedJson::Number(text) => {
            let parsed = text
                .parse::<u64>()
                .map_err(|_| ConstraintError::InvalidSchema)?;
            usize::try_from(parsed).map_err(|_| ConstraintError::InvalidSchema)
        }
        _ => Err(ConstraintError::InvalidSchema),
    }
}

fn parse_enum_value(value: &OrderedJson) -> Result<EnumValue, ConstraintError> {
    match value {
        OrderedJson::String(text) => {
            let mut bytes = Vec::with_capacity(text.len());
            bytes.extend_from_slice(text.as_bytes());
            Ok(EnumValue::String(bytes))
        }
        OrderedJson::Bool(value) => Ok(EnumValue::Bool(*value)),
        OrderedJson::Number(text) => {
            let parsed = text
                .parse::<i64>()
                .map_err(|_| ConstraintError::InvalidSchema)?;
            Ok(EnumValue::Integer(parsed))
        }
        _ => Err(ConstraintError::InvalidSchema),
    }
}

fn parse_schema(value: OrderedJson, depth: usize) -> Result<Schema, ConstraintError> {
    if depth > 16 {
        return Err(ConstraintError::SchemaTooDeep);
    }
    let pairs = match value {
        OrderedJson::Object(pairs) => pairs,
        _ => return Err(ConstraintError::InvalidSchema),
    };
    let type_value = json_field(&pairs, "type");
    let type_name = match type_value {
        Some(OrderedJson::String(text)) => text.as_str(),
        Some(_) => return Err(ConstraintError::InvalidSchema),
        None => "",
    };
    let has_enum = json_field(&pairs, "enum").is_some();
    if has_enum {
        check_keywords(&pairs, &["type", "enum"])?;
        let enum_values = match json_field(&pairs, "enum") {
            Some(OrderedJson::Array(values)) if !values.is_empty() => values,
            _ => return Err(ConstraintError::InvalidSchema),
        };
        let mut parsed = Vec::with_capacity(enum_values.len());
        for value in enum_values {
            let parsed_value = parse_enum_value(value)?;
            if !type_name.is_empty() {
                let matches = matches!(
                    (&parsed_value, type_name),
                    (EnumValue::String(_), "string")
                        | (EnumValue::Bool(_), "boolean")
                        | (EnumValue::Integer(_), "integer")
                );
                if !matches {
                    return Err(ConstraintError::InvalidSchema);
                }
            }
            parsed.push(parsed_value);
        }
        return Ok(Schema {
            kind: SchemaKind::Enum(parsed),
        });
    }
    match type_name {
        "object" => {
            check_keywords(
                &pairs,
                &["type", "properties", "required", "additionalProperties"],
            )?;
            if let Some(additional) = json_field(&pairs, "additionalProperties")
                && !matches!(additional, OrderedJson::Bool(false))
            {
                return Err(ConstraintError::InvalidSchema);
            }
            let properties_value = match json_field(&pairs, "properties") {
                Some(OrderedJson::Object(properties)) => properties,
                Some(_) => return Err(ConstraintError::InvalidSchema),
                None => return Err(ConstraintError::InvalidSchema),
            };
            let mut required_names: Vec<String> = Vec::new();
            if let Some(required_value) = json_field(&pairs, "required") {
                match required_value {
                    OrderedJson::Array(items) => {
                        for item in items {
                            match item {
                                OrderedJson::String(name) => {
                                    if required_names.contains(name) {
                                        return Err(ConstraintError::InvalidSchema);
                                    }
                                    required_names.push(String::from(name.as_str()));
                                }
                                _ => return Err(ConstraintError::InvalidSchema),
                            }
                        }
                    }
                    _ => return Err(ConstraintError::InvalidSchema),
                }
            }
            let mut properties: Vec<Property> = Vec::new();
            for (name, property_value) in properties_value {
                let schema = parse_schema(property_value.copy_for_parse()?, depth + 1)?;
                if properties
                    .iter()
                    .any(|property| property.name == name.as_bytes())
                {
                    return Err(ConstraintError::InvalidSchema);
                }
                let required = required_names.iter().any(|required| required == name);
                let mut bytes = Vec::with_capacity(name.len());
                bytes.extend_from_slice(name.as_bytes());
                properties.push(Property {
                    name: bytes,
                    required,
                    schema,
                });
            }
            for required in &required_names {
                if !properties
                    .iter()
                    .any(|property| property.name == required.as_bytes())
                {
                    return Err(ConstraintError::InvalidSchema);
                }
            }
            Ok(Schema {
                kind: SchemaKind::Object(properties),
            })
        }
        "array" => {
            check_keywords(&pairs, &["type", "items", "minItems", "maxItems"])?;
            let items_value = match json_field(&pairs, "items") {
                Some(value) => value.copy_for_parse()?,
                None => return Err(ConstraintError::UnboundedArray),
            };
            let items = Box::new(parse_schema(items_value, depth + 1)?);
            let max_items = match json_field(&pairs, "maxItems") {
                Some(value) => parse_non_negative(value)?,
                None => return Err(ConstraintError::UnboundedArray),
            };
            let min_items = match json_field(&pairs, "minItems") {
                Some(value) => parse_non_negative(value)?,
                None => 0,
            };
            if min_items > max_items {
                return Err(ConstraintError::InvalidSchema);
            }
            Ok(Schema {
                kind: SchemaKind::Array {
                    items,
                    min_items,
                    max_items,
                },
            })
        }
        "string" => {
            check_keywords(&pairs, &["type"])?;
            Ok(Schema {
                kind: SchemaKind::String,
            })
        }
        "boolean" => {
            check_keywords(&pairs, &["type"])?;
            Ok(Schema {
                kind: SchemaKind::Boolean,
            })
        }
        "integer" => {
            check_keywords(&pairs, &["type"])?;
            Ok(Schema {
                kind: SchemaKind::Integer,
            })
        }
        "number" => {
            check_keywords(&pairs, &["type"])?;
            Ok(Schema {
                kind: SchemaKind::Number,
            })
        }
        _ => Err(ConstraintError::UnsupportedKeyword),
    }
}

impl OrderedJson {
    fn copy_for_parse(&self) -> Result<OrderedJson, ConstraintError> {
        // Schema parsing moves values; reconstruct the small subset without
        // introducing Clone/Copy into first-party types.
        match self {
            Self::Null => Ok(Self::Null),
            Self::Bool(value) => Ok(Self::Bool(*value)),
            Self::Number(value) => Ok(Self::Number(String::from(value.as_str()))),
            Self::String(value) => Ok(Self::String(String::from(value.as_str()))),
            Self::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.copy_for_parse()?);
                }
                Ok(Self::Array(out))
            }
            Self::Object(pairs) => {
                let mut out = Vec::with_capacity(pairs.len());
                for (key, value) in pairs {
                    out.push((String::from(key.as_str()), value.copy_for_parse()?));
                }
                Ok(Self::Object(out))
            }
        }
    }
}

const ROOT_STATUS_INVALID: u8 = 0;
const ROOT_STATUS_INCOMPLETE: u8 = 1;
const ROOT_STATUS_COMPLETE: u8 = 2;

#[derive(Debug, PartialEq, Eq)]
enum ValueParse {
    Complete(usize),
    Incomplete,
    Invalid,
}

fn is_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

fn skip_whitespace(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && is_whitespace(bytes[pos]) {
        pos += 1;
    }
    pos
}

fn prefix_of_any(decoded: &[u8], allowed: &[Vec<u8>]) -> bool {
    allowed.iter().any(|value| value.starts_with(decoded))
}

fn hex_value(byte: u8) -> Option<u16> {
    match byte {
        b'0'..=b'9' => Some(u16::from(byte - b'0')),
        b'a'..=b'f' => Some(u16::from(byte - b'a') + 10),
        b'A'..=b'F' => Some(u16::from(byte - b'A') + 10),
        _ => None,
    }
}

enum StringParse {
    Complete { end: usize, decoded: Vec<u8> },
    Incomplete,
    Invalid,
}

fn append_utf8(decoded: &mut Vec<u8>, code: u32) -> bool {
    match char::from_u32(code) {
        Some(character) => {
            let mut buffer = [0_u8; 4];
            let encoded = character.encode_utf8(&mut buffer);
            decoded.extend_from_slice(encoded.as_bytes());
            true
        }
        None => false,
    }
}

fn utf8_lead(byte: u8) -> Option<(u8, u8, u8)> {
    match byte {
        0xC2..=0xDF => Some((1, 0x80, 0xBF)),
        0xE0 => Some((2, 0xA0, 0xBF)),
        0xE1..=0xEC => Some((2, 0x80, 0xBF)),
        0xED => Some((2, 0x80, 0x9F)),
        0xEE..=0xEF => Some((2, 0x80, 0xBF)),
        0xF0 => Some((3, 0x90, 0xBF)),
        0xF1..=0xF3 => Some((3, 0x80, 0xBF)),
        0xF4 => Some((3, 0x80, 0x8F)),
        _ => None,
    }
}

fn parse_string(bytes: &[u8], pos: usize, allowed: Option<&[Vec<u8>]>) -> StringParse {
    if pos >= bytes.len() {
        return StringParse::Incomplete;
    }
    if bytes[pos] != b'"' {
        return StringParse::Invalid;
    }
    let mut index = pos + 1;
    let mut decoded: Vec<u8> = Vec::new();
    let mut utf8_needed = 0_u8;
    let mut utf8_min = 0x80_u8;
    let mut utf8_max = 0xBF_u8;
    loop {
        if index >= bytes.len() {
            return StringParse::Incomplete;
        }
        let byte = bytes[index];
        if byte == b'"' {
            if utf8_needed != 0 {
                return StringParse::Invalid;
            }
            if let Some(allowed) = allowed
                && !allowed
                    .iter()
                    .any(|value| value.as_slice() == decoded.as_slice())
            {
                return StringParse::Invalid;
            }
            return StringParse::Complete {
                end: index + 1,
                decoded,
            };
        }
        if byte == b'\\' {
            if utf8_needed != 0 {
                return StringParse::Invalid;
            }
            index += 1;
            if index >= bytes.len() {
                return StringParse::Incomplete;
            }
            let escaped = bytes[index];
            let simple = match escaped {
                b'"' => Some(b'"'),
                b'\\' => Some(b'\\'),
                b'/' => Some(b'/'),
                b'b' => Some(0x08),
                b'f' => Some(0x0c),
                b'n' => Some(b'\n'),
                b'r' => Some(b'\r'),
                b't' => Some(b'\t'),
                b'u' => None,
                _ => return StringParse::Invalid,
            };
            if let Some(value) = simple {
                decoded.push(value);
                index += 1;
            } else {
                index += 1;
                let available = (bytes.len() - index).min(4);
                for offset in 0..available {
                    if hex_value(bytes[index + offset]).is_none() {
                        return StringParse::Invalid;
                    }
                }
                if available < 4 {
                    return StringParse::Incomplete;
                }
                let mut code = 0_u16;
                for offset in 0..4 {
                    code = (code << 4) | hex_value(bytes[index + offset]).unwrap_or(0);
                }
                index += 4;
                if (0xD800..=0xDBFF).contains(&code) {
                    if index >= bytes.len() {
                        return StringParse::Incomplete;
                    }
                    if bytes[index] != b'\\' {
                        return StringParse::Invalid;
                    }
                    index += 1;
                    if index >= bytes.len() {
                        return StringParse::Incomplete;
                    }
                    if bytes[index] != b'u' {
                        return StringParse::Invalid;
                    }
                    index += 1;
                    let available = (bytes.len() - index).min(4);
                    for offset in 0..available {
                        if hex_value(bytes[index + offset]).is_none() {
                            return StringParse::Invalid;
                        }
                    }
                    if available >= 1 && !matches!(bytes[index], b'D' | b'd') {
                        return StringParse::Invalid;
                    }
                    if available < 4 {
                        return StringParse::Incomplete;
                    }
                    let mut low = 0_u16;
                    for offset in 0..4 {
                        low = (low << 4) | hex_value(bytes[index + offset]).unwrap_or(0);
                    }
                    index += 4;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return StringParse::Invalid;
                    }
                    let combined =
                        0x1_0000 + ((u32::from(code) - 0xD800) << 10) + (u32::from(low) - 0xDC00);
                    if !append_utf8(&mut decoded, combined) {
                        return StringParse::Invalid;
                    }
                } else if (0xDC00..=0xDFFF).contains(&code)
                    || !append_utf8(&mut decoded, u32::from(code))
                {
                    return StringParse::Invalid;
                }
            }
            if let Some(allowed) = allowed
                && !prefix_of_any(&decoded, allowed)
            {
                return StringParse::Invalid;
            }
            continue;
        }
        if byte < 0x20 {
            return StringParse::Invalid;
        }
        if utf8_needed == 0 {
            if byte >= 0x80 {
                let Some((needed, min, max)) = utf8_lead(byte) else {
                    return StringParse::Invalid;
                };
                utf8_needed = needed;
                utf8_min = min;
                utf8_max = max;
            }
        } else {
            if byte < utf8_min || byte > utf8_max {
                return StringParse::Invalid;
            }
            utf8_needed -= 1;
            utf8_min = 0x80;
            utf8_max = 0xBF;
        }
        decoded.push(byte);
        if let Some(allowed) = allowed
            && !prefix_of_any(&decoded, allowed)
        {
            return StringParse::Invalid;
        }
        index += 1;
    }
}

fn parse_literal(bytes: &[u8], pos: usize, literals: &[&[u8]]) -> ValueParse {
    if pos >= bytes.len() {
        return ValueParse::Incomplete;
    }
    let remaining = &bytes[pos..];
    let mut partial = false;
    for literal in literals {
        if remaining.len() >= literal.len() {
            if &remaining[..literal.len()] == *literal {
                return ValueParse::Complete(pos + literal.len());
            }
        } else if literal.starts_with(remaining) {
            partial = true;
        }
    }
    if partial {
        ValueParse::Incomplete
    } else {
        ValueParse::Invalid
    }
}

fn parse_number(
    bytes: &[u8],
    pos: usize,
    integer: bool,
    enum_values: Option<&[EnumValue]>,
) -> ValueParse {
    let start = pos;
    let mut index = pos;
    if index >= bytes.len() {
        return ValueParse::Incomplete;
    }
    if bytes[index] == b'-' {
        index += 1;
        if index >= bytes.len() {
            if let Some(values) = enum_values
                && integer
            {
                let negative = values
                    .iter()
                    .any(|candidate| matches!(candidate, EnumValue::Integer(value) if *value < 0));
                return if negative {
                    ValueParse::Incomplete
                } else {
                    ValueParse::Invalid
                };
            }
            return ValueParse::Incomplete;
        }
    }
    if index >= bytes.len() {
        return ValueParse::Incomplete;
    }
    if bytes[index] == b'0' {
        index += 1;
    } else if (b'1'..=b'9').contains(&bytes[index]) {
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
    } else {
        return ValueParse::Invalid;
    }
    if index < bytes.len() && bytes[index] == b'.' {
        if integer {
            return ValueParse::Invalid;
        }
        index += 1;
        if index >= bytes.len() {
            return ValueParse::Incomplete;
        }
        if !bytes[index].is_ascii_digit() {
            return ValueParse::Invalid;
        }
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
    }
    if index < bytes.len() && (bytes[index] == b'e' || bytes[index] == b'E') {
        if integer {
            return ValueParse::Invalid;
        }
        index += 1;
        if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
            index += 1;
        }
        if index >= bytes.len() {
            return ValueParse::Incomplete;
        }
        if !bytes[index].is_ascii_digit() {
            return ValueParse::Invalid;
        }
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
    }
    if let Some(values) = enum_values {
        let text = match std::str::from_utf8(&bytes[start..index]) {
            Ok(text) => text,
            Err(_) => return ValueParse::Invalid,
        };
        if integer {
            let exact = text.parse::<i64>().ok().is_some_and(|value| {
                values.iter().any(
                    |candidate| matches!(candidate, EnumValue::Integer(other) if *other == value),
                )
            });
            if index >= bytes.len() {
                if exact {
                    return ValueParse::Complete(index);
                }
                let prefix = values.iter().any(|candidate| match candidate {
                    EnumValue::Integer(value) => value.to_string().starts_with(text),
                    _ => false,
                });
                return if prefix {
                    ValueParse::Incomplete
                } else {
                    ValueParse::Invalid
                };
            }
            if !exact {
                return ValueParse::Invalid;
            }
        } else {
            return ValueParse::Invalid;
        }
    }
    ValueParse::Complete(index)
}

fn parse_string_enum(bytes: &[u8], pos: usize, values: &[EnumValue]) -> ValueParse {
    let mut allowed: Vec<Vec<u8>> = Vec::new();
    for value in values {
        if let EnumValue::String(text) = value {
            let mut copy = Vec::with_capacity(text.len());
            copy.extend_from_slice(text);
            allowed.push(copy);
        }
    }
    match parse_string(bytes, pos, Some(&allowed)) {
        StringParse::Complete { end, .. } => ValueParse::Complete(end),
        StringParse::Incomplete => ValueParse::Incomplete,
        StringParse::Invalid => ValueParse::Invalid,
    }
}

fn parse_value(bytes: &[u8], pos: usize, schema: &Schema) -> ValueParse {
    if pos >= bytes.len() {
        return ValueParse::Incomplete;
    }
    match &schema.kind {
        SchemaKind::Object(properties) => parse_object(bytes, pos, properties),
        SchemaKind::Array {
            items,
            min_items,
            max_items,
        } => parse_array(bytes, pos, items, *min_items, *max_items),
        SchemaKind::String => match parse_string(bytes, pos, None) {
            StringParse::Complete { end, .. } => ValueParse::Complete(end),
            StringParse::Incomplete => ValueParse::Incomplete,
            StringParse::Invalid => ValueParse::Invalid,
        },
        SchemaKind::Boolean => parse_literal(bytes, pos, &[b"true", b"false"]),
        SchemaKind::Integer => parse_number(bytes, pos, true, None),
        SchemaKind::Number => parse_number(bytes, pos, false, None),
        SchemaKind::Enum(values) => {
            let has_string = values
                .iter()
                .any(|value| matches!(value, EnumValue::String(_)));
            let has_bool = values
                .iter()
                .any(|value| matches!(value, EnumValue::Bool(_)));
            let has_integer = values
                .iter()
                .any(|value| matches!(value, EnumValue::Integer(_)));
            let byte = bytes[pos];
            if has_string && byte == b'"' {
                return parse_string_enum(bytes, pos, values);
            }
            if has_bool && (byte == b't' || byte == b'f') {
                let mut literals: Vec<&[u8]> = Vec::new();
                if values
                    .iter()
                    .any(|value| matches!(value, EnumValue::Bool(true)))
                {
                    literals.push(b"true");
                }
                if values
                    .iter()
                    .any(|value| matches!(value, EnumValue::Bool(false)))
                {
                    literals.push(b"false");
                }
                return parse_literal(bytes, pos, &literals);
            }
            if has_integer && (byte == b'-' || byte.is_ascii_digit()) {
                return parse_number(bytes, pos, true, Some(values));
            }
            ValueParse::Invalid
        }
    }
}

fn parse_object(bytes: &[u8], pos: usize, properties: &[Property]) -> ValueParse {
    if pos >= bytes.len() {
        return ValueParse::Incomplete;
    }
    if bytes[pos] != b'{' {
        return ValueParse::Invalid;
    }
    let mut index = pos + 1;
    let mut seen = vec![false; properties.len()];
    loop {
        index = skip_whitespace(bytes, index);
        if index >= bytes.len() {
            return ValueParse::Incomplete;
        }
        if bytes[index] == b'}' {
            if properties
                .iter()
                .enumerate()
                .any(|(position, property)| property.required && !seen[position])
            {
                return ValueParse::Invalid;
            }
            return ValueParse::Complete(index + 1);
        }
        if bytes[index] != b'"' {
            return ValueParse::Invalid;
        }
        let mut allowed_names: Vec<Vec<u8>> = Vec::new();
        for (position, property) in properties.iter().enumerate() {
            if seen[position] {
                continue;
            }
            let mut name = Vec::with_capacity(property.name.len());
            name.extend_from_slice(&property.name);
            allowed_names.push(name);
        }
        if allowed_names.is_empty() {
            return ValueParse::Invalid;
        }
        let (key_end, key) = match parse_string(bytes, index, Some(&allowed_names)) {
            StringParse::Complete { end, decoded } => (end, decoded),
            StringParse::Incomplete => return ValueParse::Incomplete,
            StringParse::Invalid => return ValueParse::Invalid,
        };
        let Some(property_index) = properties.iter().position(|property| property.name == key)
        else {
            return ValueParse::Invalid;
        };
        seen[property_index] = true;
        index = skip_whitespace(bytes, key_end);
        if index >= bytes.len() {
            return ValueParse::Incomplete;
        }
        if bytes[index] != b':' {
            return ValueParse::Invalid;
        }
        index = skip_whitespace(bytes, index + 1);
        match parse_value(bytes, index, &properties[property_index].schema) {
            ValueParse::Complete(end) => index = end,
            ValueParse::Incomplete => return ValueParse::Incomplete,
            ValueParse::Invalid => return ValueParse::Invalid,
        }
        index = skip_whitespace(bytes, index);
        if index >= bytes.len() {
            return ValueParse::Incomplete;
        }
        if bytes[index] == b',' {
            if seen.iter().all(|value| *value) {
                return ValueParse::Invalid;
            }
            index += 1;
            index = skip_whitespace(bytes, index);
            if index >= bytes.len() {
                return ValueParse::Incomplete;
            }
            if bytes[index] != b'"' {
                return ValueParse::Invalid;
            }
        } else if bytes[index] == b'}' {
            if properties
                .iter()
                .enumerate()
                .any(|(position, property)| property.required && !seen[position])
            {
                return ValueParse::Invalid;
            }
            return ValueParse::Complete(index + 1);
        } else {
            return ValueParse::Invalid;
        }
    }
}

fn parse_array(
    bytes: &[u8],
    pos: usize,
    items: &Schema,
    min_items: usize,
    max_items: usize,
) -> ValueParse {
    if pos >= bytes.len() {
        return ValueParse::Incomplete;
    }
    if bytes[pos] != b'[' {
        return ValueParse::Invalid;
    }
    let mut index = pos + 1;
    let mut count = 0_usize;
    loop {
        index = skip_whitespace(bytes, index);
        if index >= bytes.len() {
            return ValueParse::Incomplete;
        }
        if bytes[index] == b']' {
            if count < min_items || count > max_items {
                return ValueParse::Invalid;
            }
            return ValueParse::Complete(index + 1);
        }
        if count >= max_items {
            return ValueParse::Invalid;
        }
        match parse_value(bytes, index, items) {
            ValueParse::Complete(end) => {
                index = end;
                count += 1;
            }
            ValueParse::Incomplete => return ValueParse::Incomplete,
            ValueParse::Invalid => return ValueParse::Invalid,
        }
        index = skip_whitespace(bytes, index);
        if index >= bytes.len() {
            return ValueParse::Incomplete;
        }
        if bytes[index] == b',' {
            if count >= max_items {
                return ValueParse::Invalid;
            }
            index += 1;
            index = skip_whitespace(bytes, index);
            if index >= bytes.len() {
                return ValueParse::Incomplete;
            }
            if bytes[index] == b']' {
                return ValueParse::Invalid;
            }
        } else if bytes[index] == b']' {
            if count < min_items {
                return ValueParse::Invalid;
            }
            return ValueParse::Complete(index + 1);
        } else {
            return ValueParse::Invalid;
        }
    }
}

fn root_status(prefix: &[u8], schema: &Schema) -> u8 {
    let start = skip_whitespace(prefix, 0);
    if start >= prefix.len() {
        return ROOT_STATUS_INCOMPLETE;
    }
    match parse_value(prefix, start, schema) {
        ValueParse::Invalid => ROOT_STATUS_INVALID,
        ValueParse::Incomplete => ROOT_STATUS_INCOMPLETE,
        ValueParse::Complete(end) => {
            let rest = skip_whitespace(prefix, end);
            if rest == prefix.len() {
                ROOT_STATUS_COMPLETE
            } else {
                ROOT_STATUS_INVALID
            }
        }
    }
}

/// Schema-constrained JSON state with checkpoint/restore and forced spans.
pub struct Constraint {
    schema: Schema,
    table: TokenTable,
    eos_token: u32,
    committed: Vec<u8>,
    finished: bool,
}

fn is_json_integer_text(text: &str) -> bool {
    let bytes = text.as_bytes();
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

fn validate_ordered(schema: &Schema, value: &OrderedJson) -> bool {
    match &schema.kind {
        SchemaKind::Object(properties) => {
            let pairs = match value {
                OrderedJson::Object(pairs) => pairs,
                _ => return false,
            };
            let mut seen = vec![false; properties.len()];
            for (key, item) in pairs {
                let Some(index) = properties
                    .iter()
                    .position(|property| property.name == key.as_bytes())
                else {
                    return false;
                };
                if seen[index] {
                    return false;
                }
                seen[index] = true;
                if !validate_ordered(&properties[index].schema, item) {
                    return false;
                }
            }
            properties
                .iter()
                .enumerate()
                .all(|(index, property)| !property.required || seen[index])
        }
        SchemaKind::Array {
            items,
            min_items,
            max_items,
        } => match value {
            OrderedJson::Array(values) => {
                values.len() >= *min_items
                    && values.len() <= *max_items
                    && values.iter().all(|item| validate_ordered(items, item))
            }
            _ => false,
        },
        SchemaKind::String => matches!(value, OrderedJson::String(_)),
        SchemaKind::Boolean => matches!(value, OrderedJson::Bool(_)),
        SchemaKind::Integer => match value {
            OrderedJson::Number(text) => is_json_integer_text(text),
            _ => false,
        },
        SchemaKind::Number => matches!(value, OrderedJson::Number(_)),
        SchemaKind::Enum(values) => values.iter().any(|candidate| match candidate {
            EnumValue::String(bytes) => match value {
                OrderedJson::String(text) => text.as_bytes() == bytes.as_slice(),
                _ => false,
            },
            EnumValue::Bool(expected) => {
                matches!(value, OrderedJson::Bool(actual) if actual == expected)
            }
            EnumValue::Integer(expected) => match value {
                OrderedJson::Number(text) => text.parse::<i64>().ok() == Some(*expected),
                _ => false,
            },
        }),
    }
}

impl Constraint {
    /// Parse a strict schema (<=64 KiB, depth<=16) and build a constraint.
    pub fn new(
        schema_text: &str,
        table: TokenTable,
        eos_token: u32,
    ) -> Result<Self, ConstraintError> {
        if schema_text.len() > 64 * 1024 {
            return Err(ConstraintError::SchemaTooLarge);
        }
        if table.is_empty() || eos_token as usize >= table.len() {
            return Err(ConstraintError::InvalidSchema);
        }
        let parsed = OrderedJson::parse(schema_text).map_err(|_| ConstraintError::InvalidSchema)?;
        let schema = parse_schema(parsed, 0)?;
        Ok(Self {
            schema,
            table,
            eos_token,
            committed: Vec::new(),
            finished: false,
        })
    }

    fn mask_for(&self, prefix: &[u8], finished: bool) -> TokenMask {
        let mut mask = TokenMask::new(self.table.len());
        if finished {
            return mask;
        }
        let status = root_status(prefix, &self.schema);
        if status == ROOT_STATUS_COMPLETE {
            mask.set(self.eos_token);
        }
        for id in 0..self.table.len() {
            if id as u32 == self.eos_token || mask.allows(id as u32) {
                continue;
            }
            let Some(bytes) = self.table.bytes(id as u32) else {
                continue;
            };
            if bytes.is_empty() {
                continue;
            }
            let mut candidate = Vec::with_capacity(prefix.len() + bytes.len());
            candidate.extend_from_slice(prefix);
            candidate.extend_from_slice(bytes);
            if root_status(&candidate, &self.schema) != ROOT_STATUS_INVALID {
                mask.set(id as u32);
            }
        }
        mask
    }

    /// Current token mask; EOS is set only at an accepting state.
    pub fn allowed(&self) -> TokenMask {
        self.mask_for(&self.committed, self.finished)
    }

    pub fn eos_token(&self) -> u32 {
        self.eos_token
    }

    pub fn committed(&self) -> &[u8] {
        &self.committed
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Consume one permitted token (or EOS) and advance the grammar state.
    pub fn commit(&mut self, token: u32) -> Result<(), ConstraintError> {
        if self.finished {
            return Err(ConstraintError::Finished);
        }
        let status = root_status(&self.committed, &self.schema);
        if token == self.eos_token {
            if status != ROOT_STATUS_COMPLETE {
                return Err(ConstraintError::TokenNotAllowed);
            }
            self.finished = true;
            return Ok(());
        }
        let bytes = self
            .table
            .bytes(token)
            .filter(|bytes| !bytes.is_empty())
            .ok_or(ConstraintError::TokenNotAllowed)?;
        let mut candidate = Vec::with_capacity(self.committed.len() + bytes.len());
        candidate.extend_from_slice(&self.committed);
        candidate.extend_from_slice(bytes);
        if root_status(&candidate, &self.schema) == ROOT_STATUS_INVALID {
            return Err(ConstraintError::TokenNotAllowed);
        }
        self.committed = candidate;
        Ok(())
    }

    /// Serialize the grammar state for speculation rollback.
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(9 + self.committed.len());
        bytes.push(if self.finished { 1 } else { 0 });
        bytes.extend_from_slice(&(self.committed.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&self.committed);
        bytes
    }

    /// Restore a previously serialized grammar state.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), ConstraintError> {
        if bytes.len() < 9 {
            return Err(ConstraintError::InvalidCheckpoint);
        }
        let finished = match bytes[0] {
            0 => false,
            1 => true,
            _ => return Err(ConstraintError::InvalidCheckpoint),
        };
        let mut length = [0_u8; 8];
        length.copy_from_slice(&bytes[1..9]);
        let length = usize::try_from(u64::from_le_bytes(length))
            .map_err(|_| ConstraintError::InvalidCheckpoint)?;
        if bytes.len() != 9 + length {
            return Err(ConstraintError::InvalidCheckpoint);
        }
        let candidate = &bytes[9..];
        if root_status(candidate, &self.schema) == ROOT_STATUS_INVALID {
            return Err(ConstraintError::InvalidCheckpoint);
        }
        self.committed.clear();
        self.committed.extend_from_slice(candidate);
        self.finished = finished;
        Ok(())
    }

    /// Independently validate a final UTF-8 JSON value against the schema.
    pub fn validate_value(&self, value: &[u8]) -> Result<(), ConstraintError> {
        let text = std::str::from_utf8(value).map_err(|_| ConstraintError::InvalidValue)?;
        let parsed = OrderedJson::parse(text).map_err(|_| ConstraintError::InvalidValue)?;
        if validate_ordered(&self.schema, &parsed) {
            Ok(())
        } else {
            Err(ConstraintError::InvalidValue)
        }
    }
}

/// Compute up to `limit` forced token IDs and return the mask after them.
pub fn forced_span_with_mask(
    constraint: &Constraint,
    limit: usize,
) -> Result<(Vec<u32>, TokenMask), ConstraintError> {
    if limit > 32 {
        return Err(ConstraintError::LimitTooLarge);
    }
    let mut prefix = Vec::with_capacity(constraint.committed.len());
    prefix.extend_from_slice(&constraint.committed);
    let mut forced = Vec::new();
    let mut mask = constraint.mask_for(&prefix, constraint.finished);
    for _ in 0..limit {
        if mask.count() != 1 {
            break;
        }
        let id = mask.singleton()?;
        if id == constraint.eos_token {
            break;
        }
        let bytes = match constraint.table.bytes(id) {
            Some(bytes) if !bytes.is_empty() => bytes,
            _ => break,
        };
        prefix.extend_from_slice(bytes);
        forced.push(id);
        mask = constraint.mask_for(&prefix, false);
    }
    Ok((forced, mask))
}

/// Compute up to `limit` forced token IDs that are the unique legal next ID.
pub fn forced_span(constraint: &Constraint, limit: usize) -> Result<Vec<u32>, ConstraintError> {
    forced_span_with_mask(constraint, limit).map(|(forced, _)| forced)
}
