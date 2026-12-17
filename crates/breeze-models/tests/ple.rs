use std::fs;
use std::path::PathBuf;

use breeze_core::quant::{bf16_to_f32, f32_to_bf16};
use breeze_models::qwen4::math::sqrt_f32;
use breeze_models::qwen4::ple::{
    History, PleError, PleLayout, PleRowSource, PleState, PleWeights, Streams, TokenId, inject_ple,
    ple_rows, ple_rows_with_layout,
};

const MANIFEST: &str = "../../fixtures/tiny/manifest.json";

#[derive(Debug)]
#[allow(dead_code)]
enum Json {
    Null,
    Bool(bool),
    Integer(u64),
    Float(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn object(&self) -> &[(String, Json)] {
        match self {
            Self::Object(entries) => entries,
            _ => panic!("expected object"),
        }
    }

    fn array(&self) -> &[Json] {
        match self {
            Self::Array(items) => items,
            _ => panic!("expected array"),
        }
    }

    fn number(&self) -> f64 {
        match self {
            Self::Integer(value) => *value as f64,
            Self::Float(value) => *value,
            _ => panic!("expected number"),
        }
    }

    fn unsigned(&self) -> u64 {
        match self {
            Self::Integer(value) => *value,
            Self::Float(value) => *value as u64,
            _ => panic!("expected unsigned number"),
        }
    }

    fn string(&self) -> &str {
        match self {
            Self::String(value) => value,
            _ => panic!("expected string"),
        }
    }

    fn get(&self, key: &str) -> &Json {
        self.object()
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
            .unwrap_or_else(|| panic!("missing key {key}"))
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> JsonParser<'a> {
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
        let byte = self.bytes[self.position];
        match byte {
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

fn load_manifest() -> Json {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(MANIFEST);
    let bytes = fs::read(path).expect("manifest bytes");
    JsonParser::new(&bytes).parse()
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

struct WeightRng {
    state: u64,
}

impl WeightRng {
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

struct GeneratedPleWeights {
    embedding: Vec<f32>,
    key_proj: Vec<f32>,
    value_proj: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv1d: Vec<f32>,
}

fn generate_ple_weights(manifest: &Json, seed: u64, scale: f64) -> GeneratedPleWeights {
    let mut tensors: Vec<(String, Vec<usize>)> = manifest
        .get("tensors")
        .array()
        .iter()
        .map(|tensor| {
            let name = String::from(tensor.get("name").string());
            let shape = tensor
                .get("shape")
                .array()
                .iter()
                .map(|dimension| dimension.unsigned() as usize)
                .collect();
            (name, shape)
        })
        .collect();
    tensors.sort_by(|left, right| left.0.cmp(&right.0));
    let mut rng = WeightRng { state: seed };
    let mut result = GeneratedPleWeights {
        embedding: Vec::new(),
        key_proj: Vec::new(),
        value_proj: Vec::new(),
        norm_key: Vec::new(),
        norm_query: Vec::new(),
        norm_conv: Vec::new(),
        conv1d: Vec::new(),
    };
    for (name, shape) in tensors {
        let count = shape.iter().product::<usize>();
        let target = match name.as_str() {
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight" => 1,
            "model.layers.1.ple.key_proj.weight" => 2,
            "model.layers.1.ple.value_proj.weight" => 3,
            "model.layers.1.ple.norm_key.weight" => 4,
            "model.layers.1.ple.norm_query.weight" => 5,
            "model.layers.1.ple.norm_conv.weight" => 6,
            "model.layers.1.ple.conv1d.weight" => 7,
            _ => 0,
        };
        let override_value = constant_override(&name);
        for _ in 0..count {
            let random = rng.next_u64();
            if target == 0 {
                continue;
            }
            let value = if let Some(fixed) = override_value {
                f32_to_bf16(fixed)
            } else {
                let sample = (((random >> 40) as f64) / ((1_u64 << 24) as f64) * 2.0 - 1.0) * scale;
                f32_to_bf16(sample as f32)
            };
            let value = bf16_to_f32(value);
            match target {
                1 => result.embedding.push(value),
                2 => result.key_proj.push(value),
                3 => result.value_proj.push(value),
                4 => result.norm_key.push(value),
                5 => result.norm_query.push(value),
                6 => result.norm_conv.push(value),
                _ => result.conv1d.push(value),
            }
        }
    }
    result
}

fn fixture_rows(manifest: &Json) -> Vec<Vec<u64>> {
    manifest.get("ple").get("layers").array()[0]
        .get("rows")
        .array()
        .iter()
        .map(|row| row.array().iter().map(|value| value.unsigned()).collect())
        .collect()
}

fn ref_bf16(value: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(value))
}

fn ref_sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        let z = ((-value) as f64).exp() as f32;
        1.0 / (1.0 + z)
    } else {
        let z = (value as f64).exp() as f32;
        z / (1.0 + z)
    }
}

fn ref_linear(weight: &[f32], out_features: usize, in_features: usize, input: &[f32]) -> Vec<f32> {
    let mut output = Vec::with_capacity(out_features);
    for out_index in 0..out_features {
        let mut total = 0.0_f32;
        let base = out_index * in_features;
        for in_index in 0..in_features {
            total += weight[base + in_index] * input[in_index];
        }
        output.push(ref_bf16(total));
    }
    output
}

fn ref_rms(input: &[f32], weight: &[f32], epsilon: f32, groups: usize) -> Vec<f32> {
    let group_size = input.len() / groups;
    let mut output = Vec::with_capacity(input.len());
    for group in 0..groups {
        let start = group * group_size;
        let mut variance = 0.0_f32;
        for index in 0..group_size {
            let value = input[start + index];
            variance += value * value;
        }
        variance /= group_size as f32;
        let inverse = (1.0_f64 / ((variance + epsilon) as f64).sqrt()) as f32;
        for index in 0..group_size {
            let position = start + index;
            output.push(ref_bf16(
                (input[position] * inverse) * (1.0 + weight[position]),
            ));
        }
    }
    output
}

fn reference_streams(
    manifest: &Json,
    weights: &GeneratedPleWeights,
    ids: &[u32],
    initial_hidden: &[f32],
) -> Vec<f32> {
    let rows = fixture_rows(manifest);
    let hidden_size = 32_usize;
    let hc_count = 4_usize;
    let hc_hidden = hidden_size * hc_count;
    let head_dim = 8_usize;
    let ngram_heads = 4_usize;
    let ple_embed_dim = ngram_heads * head_dim;
    let kernel = 4_usize;
    let dilation = 3_usize;
    let buffer_rows = (kernel - 1) * dilation;
    let mut hidden = Vec::with_capacity(initial_hidden.len());
    for value in initial_hidden {
        hidden.push(*value);
    }
    let mut conv_buffer = vec![0.0_f32; buffer_rows * hc_hidden];
    for (token_index, token_rows) in rows.iter().enumerate().take(ids.len()) {
        let mut embedding = vec![0.0_f32; ple_embed_dim];
        for (head, row) in token_rows.iter().enumerate() {
            let row = *row as usize;
            let start = head * head_dim;
            for index in 0..head_dim {
                embedding[start + index] = weights.embedding[row * head_dim + index];
            }
        }
        let key = ref_linear(&weights.key_proj, hc_hidden, ple_embed_dim, &embedding);
        let value = ref_linear(&weights.value_proj, hidden_size, ple_embed_dim, &embedding);
        let stream_start = token_index * hc_hidden;
        let query_normed = ref_rms(
            &hidden[stream_start..stream_start + hc_hidden],
            &weights.norm_query,
            1e-6,
            hc_count,
        );
        let key_normed = ref_rms(&key, &weights.norm_key, 1e-6, hc_count);
        let mut gated = vec![0.0_f32; hc_hidden];
        for stream in 0..hc_count {
            let mut dot = 0.0_f32;
            for index in 0..hidden_size {
                let offset = stream * hidden_size + index;
                dot += ref_bf16(key_normed[offset] * query_normed[offset]);
            }
            let dot = ref_bf16((dot as f64 / (hidden_size as f64).sqrt()) as f32);
            let sign = if dot == 0.0 {
                0.0
            } else if dot > 0.0 {
                1.0
            } else {
                -1.0
            };
            let bounded = ref_bf16(dot.abs().max(1e-6));
            let gate = ref_bf16(((bounded as f64).sqrt() * sign) as f32);
            let scale = ref_bf16(ref_sigmoid(gate));
            for (index, value_value) in value.iter().enumerate() {
                let offset = stream * hidden_size + index;
                gated[offset] = ref_bf16(scale * value_value);
            }
        }
        let normalized_gated = ref_rms(&gated, &weights.norm_conv, 1e-6, hc_count);
        let mut convolved = vec![0.0_f32; hc_hidden];
        for channel in 0..hc_hidden {
            let mut total = 0.0_f32;
            for lag in 0..kernel {
                let back = lag * dilation;
                let source_channel = if back == 0 {
                    normalized_gated[channel]
                } else if back <= buffer_rows {
                    let state_row = buffer_rows - back;
                    conv_buffer[state_row * hc_hidden + channel]
                } else {
                    continue;
                };
                let coefficient = weights.conv1d[channel * kernel + (kernel - 1 - lag)];
                total += coefficient * source_channel;
            }
            let rounded = ref_bf16(total);
            let silu = rounded * ref_sigmoid(rounded);
            convolved[channel] = ref_bf16(silu);
        }
        for channel in 0..hc_hidden {
            let ple_value = ref_bf16(gated[channel] + convolved[channel]);
            let position = stream_start + channel;
            hidden[position] = ref_bf16(hidden[position] + ple_value);
        }
        conv_buffer.copy_within(hc_hidden.., 0);
        let start = conv_buffer.len() - hc_hidden;
        conv_buffer[start..].copy_from_slice(&normalized_gated);
    }
    hidden
}

struct MemoryRows {
    table: Vec<f32>,
    rows: usize,
    head_dim: usize,
}

impl PleRowSource for MemoryRows {
    fn read_row(&mut self, row: u64, destination: &mut [f32]) -> Result<(), PleError> {
        let row = usize::try_from(row).map_err(|_| PleError::RowOutOfRange)?;
        if row >= self.rows || destination.len() != self.head_dim {
            return Err(PleError::RowOutOfRange);
        }
        let start = row * self.head_dim;
        destination.copy_from_slice(&self.table[start..start + self.head_dim]);
        Ok(())
    }
}

fn manifest_ids(manifest: &Json) -> Vec<u32> {
    manifest
        .get("trace")
        .get("ids")
        .array()
        .iter()
        .map(|value| value.unsigned() as u32)
        .collect()
}

fn copy_ids(ids: &[u32]) -> Vec<u32> {
    let mut copied = Vec::with_capacity(ids.len());
    copied.extend_from_slice(ids);
    copied
}

fn manifest_initial_hidden(manifest: &Json) -> Vec<f32> {
    manifest.get("trace").get("layer_hidden").array()[0]
        .array()
        .iter()
        .flat_map(|token| token.array().iter().map(|value| value.number() as f32))
        .collect()
}

fn manifest_layout(manifest: &Json) -> PleLayout {
    let layout = manifest.get("ple").get("layers").array()[0].get("layout");
    let ngram_size = layout.get("ngram_size").unsigned() as usize;
    let heads_per_ngram = layout.get("heads_per_ngram").unsigned() as usize;
    let ple_layer_index = layout.get("ple_layer_index").unsigned() as u32;
    let built = PleLayout::build(
        64,
        ngram_size,
        heads_per_ngram,
        101,
        8,
        ple_layer_index,
        1234,
    )
    .expect("tiny layout");
    let multipliers: Vec<u64> = layout
        .get("multipliers")
        .array()
        .iter()
        .map(|value| value.unsigned())
        .collect();
    let sizes: Vec<u64> = layout
        .get("head_vocab_sizes")
        .array()
        .iter()
        .map(|value| value.unsigned())
        .collect();
    let offsets: Vec<u64> = layout
        .get("head_offsets")
        .array()
        .iter()
        .map(|value| value.unsigned())
        .collect();
    assert_eq!(built.multipliers(), multipliers.as_slice());
    assert_eq!(built.head_vocab_sizes(), sizes.as_slice());
    assert_eq!(built.head_offsets(), offsets.as_slice());
    assert_eq!(
        built.total_vocab_size(),
        layout.get("total_vocab_size").unsigned()
    );
    assert_eq!(
        built.padded_vocab_size(),
        layout.get("padded_vocab_size").unsigned()
    );
    built
}

#[test]
fn production_layout_matches_pinned_rules() {
    let built =
        PleLayout::build(248_320, 3, 8, 10_000_000, 512, 0, 1234).expect("production layout");
    assert_eq!(built, PleLayout::production());
    assert_eq!(
        built.multipliers(),
        &[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
    );
    assert_eq!(built.head_vocab_sizes()[0], 10_000_019);
    assert_eq!(built.head_vocab_sizes()[15], 10_000_339);
    assert_eq!(built.total_vocab_size(), 160_003_086);
    assert_eq!(built.padded_vocab_size(), 160_003_584);
}

#[test]
fn production_rows_match_pinned_vectors_and_eos_rules() {
    let eos_value = 248_044_u32;
    let current_value = 42_u32;
    let mut empty = History::new(TokenId::new(eos_value));
    let expected_empty = [
        5_998_820,
        14_601_799,
        24_612_208,
        37_333_136,
        42_379_258,
        50_490_979,
        65_956_499,
        74_891_934,
        89_619_142,
        92_046_996,
        108_749_534,
        110_789_850,
        124_470_921,
        136_329_843,
        141_801_273,
        152_159_428,
    ];
    assert_eq!(
        ple_rows(&empty, TokenId::new(current_value)),
        expected_empty
    );
    empty.push(TokenId::new(5));
    empty.push(TokenId::new(7));
    let expected_history = [
        8_186_088,
        19_307_894,
        27_773_904,
        39_129_943,
        40_491_405,
        59_532_174,
        66_106_498,
        76_525_046,
        82_131_118,
        95_210_115,
        104_450_307,
        117_531_914,
        121_641_394,
        136_780_125,
        143_234_990,
        151_768_675,
    ];
    assert_eq!(
        ple_rows(&empty, TokenId::new(current_value)),
        expected_history
    );
    empty.push(TokenId::new(eos_value));
    assert_eq!(
        ple_rows(&empty, TokenId::new(current_value)),
        expected_empty
    );
    assert_eq!(empty.previous_token(0).value(), eos_value);
    assert_eq!(empty.previous_token(1).value(), eos_value);

    // EOS as the current token still observes the preceding segment; after
    // consuming it, the next token starts from EOS padding.
    let mut segment = History::new(TokenId::new(eos_value));
    segment.push(TokenId::new(5));
    segment.push(TokenId::new(7));
    let expected_eos_current = [
        9_035_993,
        15_574_605,
        24_721_877,
        36_031_353,
        45_439_703,
        54_392_516,
        69_117_386,
        70_362_734,
        87_513_167,
        91_665_842,
        109_522_579,
        110_607_540,
        125_305_934,
        139_261_475,
        140_934_748,
        157_989_803,
    ];
    assert_eq!(
        ple_rows(&segment, TokenId::new(eos_value)),
        expected_eos_current
    );
    segment.push(TokenId::new(eos_value));
    assert_eq!(
        ple_rows(&segment, TokenId::new(current_value)),
        expected_empty
    );
    let fresh = History::new(TokenId::new(eos_value));
    assert_eq!(
        ple_rows(&segment, TokenId::new(99)),
        ple_rows(&fresh, TokenId::new(99))
    );

    let mut last_pair = History::new(TokenId::new(eos_value));
    last_pair.push(TokenId::new(37));
    last_pair.push(TokenId::new(41));
    assert_eq!(
        ple_rows(&last_pair, TokenId::new(current_value)),
        [
            3_155_404,
            10_272_008,
            29_126_720,
            33_270_639,
            47_417_235,
            58_989_378,
            61_000_428,
            76_726_628,
            83_620_461,
            93_474_841,
            103_038_045,
            112_892_785,
            129_366_000,
            132_457_282,
            148_351_147,
            157_484_396,
        ]
    );
}

#[test]
fn tiny_fixture_rows_match_after_chunk_splits_and_eos() {
    let manifest = load_manifest();
    let layout = manifest_layout(&manifest);
    let ids = manifest_ids(&manifest);
    let expected_rows: Vec<Vec<u64>> = manifest.get("ple").get("layers").array()[0]
        .get("rows")
        .array()
        .iter()
        .map(|row| row.array().iter().map(|value| value.unsigned()).collect())
        .collect();
    let eos_value = 1_u32;
    let mut history = History::new(TokenId::new(eos_value));
    for (index, id) in ids.iter().enumerate() {
        let rows = ple_rows_with_layout(&history, TokenId::new(*id), &layout).expect("tiny rows");
        assert_eq!(rows, expected_rows[index], "row oracle at {index}");
        history.push(TokenId::new(*id));
    }
    assert_eq!(history.previous_token(0), TokenId::new(41));
    assert_eq!(history.previous_token(1), TokenId::new(37));
    // After EOS, the previous segment cannot change future rows.
    let mut cleared = History::new(TokenId::new(eos_value));
    cleared.push(TokenId::new(37));
    cleared.push(TokenId::new(41));
    cleared.push(TokenId::new(eos_value));
    let fresh = History::new(TokenId::new(eos_value));
    assert_eq!(
        ple_rows_with_layout(&cleared, TokenId::new(17), &layout),
        ple_rows_with_layout(&fresh, TokenId::new(17), &layout)
    );
}

#[test]
fn tiny_inject_ple_matches_fixture_conv_state_and_chunks() {
    let manifest = load_manifest();
    let layout = manifest_layout(&manifest);
    let ids = manifest_ids(&manifest);
    let generated = generate_ple_weights(
        &manifest,
        manifest
            .get("model")
            .get("weight_generator")
            .get("seed")
            .unsigned(),
        manifest
            .get("model")
            .get("weight_generator")
            .get("scale")
            .number(),
    );
    assert_eq!(generated.embedding.len(), 424 * 8);
    assert_eq!(generated.key_proj.len(), 128 * 32);
    assert_eq!(generated.value_proj.len(), 32 * 32);
    assert_eq!(generated.norm_key.len(), 128);
    assert_eq!(generated.norm_query.len(), 128);
    assert_eq!(generated.norm_conv.len(), 128);
    assert_eq!(generated.conv1d.len(), 128 * 4);
    let initial_hidden = manifest_initial_hidden(&manifest);
    let expected_streams = reference_streams(&manifest, &generated, &ids, &initial_hidden);
    assert_eq!(initial_hidden.len(), ids.len() * 128);
    let fixture_conv: Vec<f32> = manifest
        .get("trace")
        .get("state_boundaries")
        .get("ple")
        .array()[0]
        .get("conv_buffer")
        .array()
        .iter()
        .flat_map(|row| row.array().iter().map(|value| value.number() as f32))
        .collect();
    assert_eq!(fixture_conv.len(), 9 * 128);

    let mut rows = MemoryRows {
        table: generated.embedding,
        rows: 424,
        head_dim: 8,
    };
    let weights = PleWeights::new(
        generated.key_proj,
        generated.value_proj,
        generated.norm_key,
        generated.norm_query,
        generated.norm_conv,
        generated.conv1d,
    );
    let mut state = PleState::new(
        layout,
        weights,
        &mut rows,
        4,
        32,
        32,
        8,
        4,
        TokenId::new(1),
        1e-6,
    )
    .expect("tiny PLE state");
    let token_ids = copy_ids(&ids);
    let mut streams = Streams::new(token_ids, 128, initial_hidden).expect("tiny streams");
    inject_ple(&mut streams, &mut state).expect("tiny inject");
    let mut mismatches = 0_usize;
    let mut first_mismatch = None;
    for (index, actual) in state.conv_buffer().iter().enumerate() {
        let expected = fixture_conv[index];
        if f32_to_bf16(*actual) != f32_to_bf16(expected) {
            if first_mismatch.is_none() {
                first_mismatch = Some((index, *actual, expected));
            }
            mismatches += 1;
        }
    }
    assert_eq!(first_mismatch, None, "mismatches={mismatches}");
    for (index, actual) in streams.values().iter().enumerate() {
        assert_eq!(
            f32_to_bf16(*actual),
            f32_to_bf16(expected_streams[index]),
            "updated stream mismatch at {index}"
        );
    }
    assert_eq!(state.history().previous_token(0), TokenId::new(41));
    assert_eq!(state.history().previous_token(1), TokenId::new(37));
}

#[test]
fn tiny_inject_ple_matches_fresh_state_across_chunk_splits() {
    let manifest = load_manifest();
    let ids = manifest_ids(&manifest);
    let initial_hidden = manifest_initial_hidden(&manifest);
    let seed = manifest
        .get("model")
        .get("weight_generator")
        .get("seed")
        .unsigned();
    let scale = manifest
        .get("model")
        .get("weight_generator")
        .get("scale")
        .number();
    let full_generated = generate_ple_weights(&manifest, seed, scale);
    let mut full_rows = MemoryRows {
        table: full_generated.embedding,
        rows: 424,
        head_dim: 8,
    };
    let mut full_state = PleState::new(
        manifest_layout(&manifest),
        PleWeights::new(
            full_generated.key_proj,
            full_generated.value_proj,
            full_generated.norm_key,
            full_generated.norm_query,
            full_generated.norm_conv,
            full_generated.conv1d,
        ),
        &mut full_rows,
        4,
        32,
        32,
        8,
        4,
        TokenId::new(1),
        1e-6,
    )
    .expect("full state");
    let mut full_streams = Streams::new(copy_ids(&ids), 128, initial_hidden).expect("full streams");
    inject_ple(&mut full_streams, &mut full_state).expect("full inject");

    let chunk_generated = generate_ple_weights(&manifest, seed, scale);
    let mut chunk_rows = MemoryRows {
        table: chunk_generated.embedding,
        rows: 424,
        head_dim: 8,
    };
    let mut chunk_state = PleState::new(
        manifest_layout(&manifest),
        PleWeights::new(
            chunk_generated.key_proj,
            chunk_generated.value_proj,
            chunk_generated.norm_key,
            chunk_generated.norm_query,
            chunk_generated.norm_conv,
            chunk_generated.conv1d,
        ),
        &mut chunk_rows,
        4,
        32,
        32,
        8,
        4,
        TokenId::new(1),
        1e-6,
    )
    .expect("chunk state");
    let mut chunk_outputs = Vec::new();
    let initial_hidden_for_chunks = manifest_initial_hidden(&manifest);
    for (start, end) in [(0_usize, 4_usize), (4, 9), (9, ids.len())] {
        let mut values = Vec::new();
        for token in start..end {
            let source_start = token * 128;
            for index in 0..128 {
                values.push(initial_hidden_for_chunks[source_start + index]);
            }
        }
        let mut chunk_streams =
            Streams::new(copy_ids(&ids[start..end]), 128, values).expect("chunk streams");
        inject_ple(&mut chunk_streams, &mut chunk_state).expect("chunk inject");
        chunk_outputs.extend_from_slice(chunk_streams.values());
    }
    assert_eq!(chunk_state.conv_buffer(), full_state.conv_buffer());
    assert_eq!(full_streams.values(), chunk_outputs.as_slice());
    assert_eq!(chunk_state.history().previous_token(0), TokenId::new(41));
}

#[test]
fn rejects_invalid_layouts_tokens_and_nonfinite_weights() {
    assert_eq!(
        PleLayout::build(64, 4, 1, 101, 8, 0, 1234),
        Err(PleError::InvalidLayout)
    );
    let layout = PleLayout::build(64, 3, 2, 101, 8, 0, 1234).expect("layout");
    let mut history = History::new(TokenId::new(1));
    history.push(TokenId::new(1000));
    assert_eq!(
        ple_rows_with_layout(&history, TokenId::new(2), &layout),
        Err(PleError::InvalidLayout)
    );
    assert_eq!(
        ple_rows_with_layout(&history, TokenId::new(100), &layout),
        Err(PleError::InvalidLayout)
    );

    let mut rows = MemoryRows {
        table: vec![0.0_f32; 424],
        rows: 424,
        head_dim: 1,
    };
    let weights = PleWeights::new(
        vec![f32::NAN; 4],
        vec![0.0; 4],
        vec![0.0],
        vec![0.0],
        vec![0.0],
        vec![0.0; 2],
    );
    assert_eq!(
        PleState::new(
            PleLayout::build(64, 3, 2, 101, 8, 0, 1234).expect("layout"),
            weights,
            &mut rows,
            1,
            1,
            4,
            1,
            2,
            TokenId::new(1),
            1e-6,
        )
        .err(),
        Some(PleError::InvalidWeights)
    );

    let mut rows = MemoryRows {
        table: vec![0.0_f32; 424],
        rows: 424,
        head_dim: 1,
    };
    let weights = PleWeights::new(
        vec![0.0; 4],
        vec![0.0; 4],
        vec![0.0],
        vec![0.0],
        vec![0.0],
        vec![0.0; 2],
    );
    let mut state = PleState::new(
        PleLayout::build(64, 3, 2, 101, 8, 0, 1234).expect("layout"),
        weights,
        &mut rows,
        1,
        1,
        4,
        1,
        2,
        TokenId::new(1),
        1e-6,
    )
    .expect("small state");
    let mut streams = Streams::new(vec![100], 1, vec![5.0]).expect("streams");
    assert_eq!(
        inject_ple(&mut streams, &mut state),
        Err(PleError::InvalidStreams)
    );
    assert_eq!(streams.values(), &[5.0]);
    assert_eq!(state.history().previous_token(0), TokenId::new(1));
    assert!(state.conv_buffer().iter().all(|value| *value == 0.0));

    assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    assert_ne!(f32_to_bf16(f32::NAN), 0);
    assert_eq!(sqrt_f32(f32::INFINITY), f32::INFINITY);
}
