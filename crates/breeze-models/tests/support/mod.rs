#![allow(dead_code)]

#[derive(Debug)]
pub enum Json {
    Null,
    Bool(bool),
    Integer(u64),
    Float(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn object(&self) -> &[(String, Json)] {
        match self {
            Self::Object(entries) => entries,
            _ => panic!("expected object"),
        }
    }

    pub fn array(&self) -> &[Json] {
        match self {
            Self::Array(items) => items,
            _ => panic!("expected array"),
        }
    }

    pub fn number(&self) -> f64 {
        match self {
            Self::Integer(value) => *value as f64,
            Self::Float(value) => *value,
            _ => panic!("expected number"),
        }
    }

    pub fn unsigned(&self) -> u64 {
        match self {
            Self::Integer(value) => *value,
            Self::Float(value) => *value as u64,
            _ => panic!("expected unsigned number"),
        }
    }

    pub fn string(&self) -> &str {
        match self {
            Self::String(value) => value,
            _ => panic!("expected string"),
        }
    }

    pub fn get(&self, key: &str) -> &Json {
        self.object()
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
            .unwrap_or_else(|| panic!("missing key {key}"))
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Parser<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn skip_ws(&mut self) {
        while self.position < self.bytes.len()
            && matches!(self.bytes[self.position], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.position += 1;
        }
    }

    fn parse(&mut self) -> Json {
        self.skip_ws();
        match self.bytes[self.position] {
            b'{' => {
                self.position += 1;
                let mut entries = Vec::new();
                loop {
                    self.skip_ws();
                    if self.bytes[self.position] == b'}' {
                        self.position += 1;
                        break;
                    }
                    let key = self.parse_string();
                    self.skip_ws();
                    assert_eq!(self.bytes[self.position], b':');
                    self.position += 1;
                    let value = self.parse();
                    entries.push((key, value));
                    self.skip_ws();
                    if self.bytes[self.position] == b',' {
                        self.position += 1;
                    }
                }
                Json::Object(entries)
            }
            b'[' => {
                self.position += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_ws();
                    if self.bytes[self.position] == b']' {
                        self.position += 1;
                        break;
                    }
                    items.push(self.parse());
                    self.skip_ws();
                    if self.bytes[self.position] == b',' {
                        self.position += 1;
                    }
                }
                Json::Array(items)
            }
            b'"' => Json::String(self.parse_string()),
            b't' => {
                self.position += 4;
                Json::Bool(true)
            }
            b'f' => {
                self.position += 5;
                Json::Bool(false)
            }
            b'n' => {
                self.position += 4;
                Json::Null
            }
            _ => {
                let start = self.position;
                while self.position < self.bytes.len()
                    && !matches!(
                        self.bytes[self.position],
                        b',' | b']' | b'}' | b' ' | b'\n' | b'\r' | b'\t'
                    )
                {
                    self.position += 1;
                }
                let text =
                    core::str::from_utf8(&self.bytes[start..self.position]).expect("utf8 number");
                if !text.contains('.')
                    && !text.contains('e')
                    && !text.contains('E')
                    && let Ok(integer) = text.parse::<u64>()
                {
                    Json::Integer(integer)
                } else {
                    Json::Float(text.parse::<f64>().expect("json number"))
                }
            }
        }
    }

    fn parse_string(&mut self) -> String {
        assert_eq!(self.bytes[self.position], b'"');
        self.position += 1;
        let mut value = String::new();
        loop {
            let byte = self.bytes[self.position];
            self.position += 1;
            match byte {
                b'"' => break,
                b'\\' => {
                    let escaped = self.bytes[self.position];
                    self.position += 1;
                    match escaped {
                        b'"' => value.push('"'),
                        b'\\' => value.push('\\'),
                        b'/' => value.push('/'),
                        b'b' => value.push('\u{0008}'),
                        b'f' => value.push('\u{000c}'),
                        b'n' => value.push('\n'),
                        b'r' => value.push('\r'),
                        b't' => value.push('\t'),
                        b'u' => {
                            let hex =
                                core::str::from_utf8(&self.bytes[self.position..self.position + 4])
                                    .expect("unicode escape");
                            let code = u32::from_str_radix(hex, 16).expect("hex escape");
                            self.position += 4;
                            value.push(char::from_u32(code).expect("unicode scalar"));
                        }
                        other => panic!("unsupported escape {other}"),
                    }
                }
                other => value.push(other as char),
            }
        }
        value
    }
}

pub fn load_manifest() -> Json {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/tiny/manifest.json");
    let bytes = std::fs::read(path).expect("manifest bytes");
    Parser::new(&bytes).parse()
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

struct Rng {
    state: u64,
}

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.state)
    }
}

fn constant_override(name: &str) -> Option<f32> {
    if name.ends_with(".linear_attn.norm.weight") || name.ends_with(".dt_bias") {
        Some(1.0)
    } else if name.ends_with(".hc_norm.weight")
        || name.ends_with(".q_norm.weight")
        || name.ends_with(".k_norm.weight")
        || name.ends_with(".q_layernorm.weight")
        || name.ends_with(".k_layernorm.weight")
        || name.ends_with(".norm_key.weight")
        || name.ends_with(".norm_query.weight")
        || name.ends_with(".norm_conv.weight")
    {
        Some(0.0)
    } else {
        None
    }
}

pub fn generate_weights(
    manifest: &Json,
    wanted: &[&str],
    seed: u64,
    scale: f64,
) -> Vec<(String, Vec<f32>)> {
    let mut tensors: Vec<(String, Vec<usize>)> = manifest
        .get("tensors")
        .array()
        .iter()
        .map(|tensor| {
            (
                String::from(tensor.get("name").string()),
                tensor
                    .get("shape")
                    .array()
                    .iter()
                    .map(|dimension| dimension.unsigned() as usize)
                    .collect(),
            )
        })
        .collect();
    tensors.sort_by(|left, right| left.0.cmp(&right.0));
    let mut rng = Rng { state: seed };
    let mut generated = Vec::new();
    for (name, shape) in tensors {
        let count = shape.iter().product::<usize>();
        let wanted_index = wanted
            .iter()
            .position(|candidate| *candidate == name.as_str());
        let override_value = constant_override(&name);
        let mut values = if wanted_index.is_some() {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };
        for _ in 0..count {
            let random = rng.next_u64();
            if wanted_index.is_none() {
                continue;
            }
            let bits = if let Some(fixed) = override_value {
                breeze_core::quant::f32_to_bf16(fixed)
            } else {
                let sample = (((random >> 40) as f64) / ((1_u64 << 24) as f64) * 2.0 - 1.0) * scale;
                breeze_core::quant::f32_to_bf16(sample as f32)
            };
            values.push(breeze_core::quant::bf16_to_f32(bits));
        }
        if wanted_index.is_some() {
            generated.push((name, values));
        }
    }
    generated
}

pub fn take_weight(weights: &mut Vec<(String, Vec<f32>)>, name: &str) -> Vec<f32> {
    let position = weights
        .iter()
        .position(|(candidate, _)| candidate == name)
        .unwrap_or_else(|| panic!("missing tensor {name}"));
    let (_, values) = weights.swap_remove(position);
    values
}
