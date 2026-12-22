use breeze_core::quant::f32_to_f16;
use breeze_models::muse_glimmer::config::{
    ConfigError, LayerType, MuseGlimmerConfig, RawMuseGlimmerConfig,
};
use breeze_models::muse_glimmer::forward::MuseModel;
use breeze_models::muse_glimmer::weights::{
    MuseGgufMatrix, MuseLayerWeights, MuseMatrix, MuseQuantMatrix, MuseWeights,
};
use breeze_models::{Model, ModelError};

const VOCAB: usize = 32;
const HIDDEN: usize = 16;
const INTERMEDIATE: usize = 24;
const LAYERS: usize = 4;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 4;
const Q_DIM: usize = HEADS * HEAD_DIM;
const KV_DIM: usize = KV_HEADS * HEAD_DIM;

fn tiny_config() -> MuseGlimmerConfig {
    MuseGlimmerConfig::new(RawMuseGlimmerConfig {
        architectures: vec![String::from("MuseGlimmerForConditionalGeneration")],
        outer_model_type: String::from("muse_glimmer"),
        text_model_type: String::from("muse_glimmer_text"),
        dtype: String::from("bfloat16"),
        tie_word_embeddings: false,
        vocab_size: VOCAB as u64,
        hidden_size: HIDDEN as u64,
        intermediate_size: INTERMEDIATE as u64,
        num_hidden_layers: LAYERS as u64,
        num_attention_heads: HEADS as u64,
        num_key_value_heads: KV_HEADS as u64,
        head_dim: HEAD_DIM as u64,
        hidden_activation: String::from("silu"),
        max_position_embeddings: 32,
        rms_norm_eps: 1e-5,
        post_norm_eps: 1e-8,
        sliding_window: 3,
        attention_bias: false,
        layer_types: Vec::new(),
        layer_rope_theta: Vec::new(),
        rope_theta: 10_000.0,
        final_logit_softcapping: 20.0,
        qk_scale_factor: 3.87,
        output_multiplier: 0.19611613513818404,
    })
    .expect("tiny config")
}

fn weight_value(index: usize) -> f32 {
    let raw = ((index as u64 * 2_654_435_761 + 12_345) % 1_000_003) as f64 / 1_000_003.0 - 0.5;
    (raw * 0.2) as f32
}

fn take(offset: &mut usize, length: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(length);
    for index in 0..length {
        values.push(weight_value(*offset + index));
    }
    *offset += length;
    values
}

fn tiny_weights() -> MuseWeights {
    let mut offset = 0_usize;
    let embed_tokens = take(&mut offset, VOCAB * HIDDEN);
    let lm_head = take(&mut offset, VOCAB * HIDDEN);
    let final_norm = take(&mut offset, HIDDEN);
    let mut layers = Vec::with_capacity(LAYERS);
    for _ in 0..LAYERS {
        layers.push(MuseLayerWeights {
            input_layernorm: take(&mut offset, HIDDEN),
            post_attention_layernorm: take(&mut offset, HIDDEN),
            pre_feedforward_layernorm: take(&mut offset, HIDDEN),
            post_feedforward_layernorm: take(&mut offset, HIDDEN),
            q_proj: MuseMatrix::dense(take(&mut offset, Q_DIM * HIDDEN)),
            k_proj: MuseMatrix::dense(take(&mut offset, KV_DIM * HIDDEN)),
            v_proj: MuseMatrix::dense(take(&mut offset, KV_DIM * HIDDEN)),
            o_proj: MuseMatrix::dense(take(&mut offset, HIDDEN * Q_DIM)),
            attention_gate: MuseMatrix::dense(take(&mut offset, Q_DIM * HIDDEN)),
            mlp_gate: MuseMatrix::dense(take(&mut offset, INTERMEDIATE * HIDDEN)),
            mlp_up: MuseMatrix::dense(take(&mut offset, INTERMEDIATE * HIDDEN)),
            mlp_down: MuseMatrix::dense(take(&mut offset, HIDDEN * INTERMEDIATE)),
        });
    }
    MuseWeights {
        embed_tokens: MuseMatrix::dense(embed_tokens),
        lm_head: MuseMatrix::dense(lm_head),
        final_norm,
        layers,
    }
}

fn assert_logits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (left, right)) in actual.iter().zip(expected.iter()).enumerate() {
        let difference = (left - right).abs();
        assert!(
            difference < 2e-4,
            "logit {index}: {left} vs {right} (difference {difference})"
        );
    }
}

const EXPECTED_1: [f32; VOCAB] = [
    0.00372110,
    -0.00648503,
    -0.00409653,
    -0.00013873,
    0.00332211,
    0.00442911,
    0.00153790,
    -0.00866822,
    -0.00627972,
    -0.00228507,
    0.00264068,
    0.00608070,
    0.00718769,
    0.00429649,
    -0.00590963,
    -0.00446826,
    0.00045749,
    0.00389751,
    0.00500450,
    0.00211330,
    -0.00809282,
    -0.00570433,
    -0.00170968,
    0.00321608,
    0.00665609,
    0.00776309,
    -0.00072660,
    -0.00788752,
    -0.00389287,
    0.00103289,
    0.00447290,
    0.00557990,
];
const EXPECTED_2: [f32; VOCAB] = [
    -0.00114727,
    -0.00536147,
    -0.00021345,
    0.00044100,
    0.00469204,
    0.00168069,
    -0.00268868,
    -0.00690288,
    -0.00175486,
    -0.00113404,
    0.00242657,
    0.00663970,
    0.00362835,
    -0.00074102,
    -0.00495522,
    -0.00267545,
    0.00088516,
    0.00509829,
    0.00208694,
    -0.00228243,
    -0.00649663,
    -0.00134861,
    -0.00072779,
    0.00283282,
    0.00704595,
    0.00403460,
    -0.00380203,
    -0.00289002,
    -0.00226920,
    0.00129141,
    0.00550454,
    0.00249319,
];
const EXPECTED_3: [f32; VOCAB] = [
    -0.00326061,
    0.00120332,
    0.00221730,
    -0.00027481,
    0.00137095,
    -0.00053806,
    -0.00327812,
    0.00118580,
    0.00219979,
    -0.00035691,
    -0.00030704,
    0.00139307,
    -0.00051593,
    -0.00325599,
    0.00120793,
    -0.00037443,
    -0.00032455,
    0.00137556,
    -0.00053345,
    -0.00327350,
    0.00119042,
    0.00220441,
    -0.00035230,
    -0.00030242,
    0.00139769,
    -0.00051132,
    -0.00562781,
    0.00218690,
    -0.00036981,
    -0.00031994,
    0.00138018,
    -0.00052883,
];

#[test]
fn config_validates_layers_and_rejects_unsupported_fields() {
    let config = tiny_config();
    assert_eq!(
        config.layer_types(),
        &[
            LayerType::Sliding,
            LayerType::Sliding,
            LayerType::Sliding,
            LayerType::Full,
        ]
    );
    assert_eq!(
        config.layer_rope_theta(),
        &[10_000.0, 10_000.0, 10_000.0, 0.0]
    );
    let error = MuseGlimmerConfig::new(RawMuseGlimmerConfig {
        architectures: vec![String::from("WrongForCausalLM")],
        outer_model_type: String::from("muse_glimmer"),
        text_model_type: String::from("muse_glimmer_text"),
        dtype: String::from("bfloat16"),
        tie_word_embeddings: false,
        vocab_size: VOCAB as u64,
        hidden_size: HIDDEN as u64,
        intermediate_size: INTERMEDIATE as u64,
        num_hidden_layers: LAYERS as u64,
        num_attention_heads: HEADS as u64,
        num_key_value_heads: KV_HEADS as u64,
        head_dim: HEAD_DIM as u64,
        hidden_activation: String::from("silu"),
        max_position_embeddings: 32,
        rms_norm_eps: 1e-5,
        post_norm_eps: 1e-8,
        sliding_window: 3,
        attention_bias: false,
        layer_types: Vec::new(),
        layer_rope_theta: Vec::new(),
        rope_theta: 10_000.0,
        final_logit_softcapping: 20.0,
        qk_scale_factor: 3.87,
        output_multiplier: 0.19611613513818404,
    })
    .expect_err("wrong architecture must fail");
    assert_eq!(error, ConfigError::InvalidArchitecture);
}

#[test]
fn tiny_text_model_matches_reference_and_restores() {
    let config = tiny_config();
    let mut model = MuseModel::new(config, tiny_weights()).expect("model");
    let mut state = model.start().expect("state");

    let logits = model.advance(&mut state, &[1, 2, 3]).expect("prefill");
    assert_logits(logits.values(), &EXPECTED_1);
    assert_eq!(state.position(), 3);

    let snapshot = model.checkpoint(&state).expect("checkpoint");
    let logits = model.advance(&mut state, &[4]).expect("next token");
    assert_logits(logits.values(), &EXPECTED_2);
    assert_eq!(state.position(), 4);

    let mut restored = model.restore(&snapshot).expect("restore");
    assert_eq!(restored.position(), 3);
    let logits = model.advance(&mut restored, &[4]).expect("restored token");
    assert_logits(logits.values(), &EXPECTED_2);
    let logits = model.advance(&mut restored, &[5, 6]).expect("multi token");
    assert_logits(logits.values(), &EXPECTED_3);
    assert_eq!(restored.position(), 6);

    let mut fresh = model.start().expect("fresh state");
    let expected = model.advance(&mut fresh, &[1, 2, 3, 4]).expect("one shot");
    assert_logits(expected.values(), &EXPECTED_2);
}

#[test]
fn invalid_inputs_context_and_weights_are_rejected() {
    let config = tiny_config();
    let mut model = MuseModel::new(config, tiny_weights()).expect("model");
    let mut state = model.start().expect("state");
    assert_eq!(
        model.advance(&mut state, &[]).err(),
        Some(ModelError::InvalidInput)
    );
    assert_eq!(
        model.advance(&mut state, &[VOCAB as u32]).err(),
        Some(ModelError::InvalidInput)
    );
    let mut overflow = model.start().expect("overflow state");
    let ids = vec![0_u32; 33];
    assert_eq!(
        model.advance(&mut overflow, &ids).err(),
        Some(ModelError::ContextOverflow)
    );
    let mut long = model.start().expect("long state");
    assert_eq!(model.advance(&mut long, &[1; 32]).err(), None);
    let mut weights = tiny_weights();
    let dense = match weights.layers[0].q_proj {
        MuseMatrix::Dense(ref mut values) => values,
        MuseMatrix::Quant(_) | MuseMatrix::Gguf(_) => panic!("tiny weights are dense"),
    };
    dense.pop();
    assert!(MuseModel::new(tiny_config(), weights).is_err());
}

#[test]
fn packed_int4_matrix_dequantizes_and_matmuls() {
    let columns = 256;
    let packed = vec![0x21_u8; columns / 2];
    let scale = f32_to_f16(0.5);
    let offset = f32_to_f16(1.0);
    let matrix = MuseQuantMatrix::new(1, columns, packed, vec![scale], vec![offset])
        .expect("quantized matrix");
    let input = vec![1.0_f32; columns];
    let mut output = vec![0.0_f32; 1];
    let wrapped = MuseMatrix::Quant(matrix);
    wrapped.matvec(&input, &mut output).expect("matvec");
    let expected = 128.0_f32 * ((1.0 + 1.0) + (2.0 + 1.0)) * 0.5;
    assert!(
        (output[0] - expected).abs() < 1e-4,
        "{} vs {}",
        output[0],
        expected
    );
    let row = wrapped.row(0, columns).expect("row");
    assert_eq!(row.len(), columns);
    assert!((row[0] - 1.0).abs() < 1e-6);
    assert!((row[1] - 1.5).abs() < 1e-6);
}

#[test]
fn gguf_q4k_block_dequantizes_and_matmuls() {
    let mut block = vec![0_u8; 144];
    block[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    block[4..16].copy_from_slice(&[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
    for byte in &mut block[16..144] {
        *byte = 0x21;
    }
    let matrix = MuseGgufMatrix::from_q4k(1, 256, block).expect("gguf matrix");
    let wrapped = MuseMatrix::Gguf(matrix);
    let row = wrapped.row(0, 256).expect("row");
    assert_eq!(row.len(), 256);
    assert!((row[0] - 1.0).abs() < 1e-6);
    assert!((row[32] - 2.0).abs() < 1e-6);
    assert!((row[255] - 2.0).abs() < 1e-6);
    let input = vec![1.0_f32; 256];
    let mut output = vec![0.0_f32; 1];
    wrapped.matvec(&input, &mut output).expect("matvec");
    assert!((output[0] - 384.0).abs() < 1e-3);
}

#[test]
fn bf16_matrix_converts_to_q4k() {
    let values: Vec<f32> = (0..512)
        .map(|i| ((i * 37 % 101) as f32 - 30.0) * (1 + i / 32) as f32)
        .collect();
    let raw = values
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let matrix = MuseGgufMatrix::from_bf16(2, 256, raw).unwrap();
    let matrix = matrix.quantized().unwrap();
    assert!(matrix.q4k_bytes().is_some());
    let matrix = MuseMatrix::Gguf(matrix);
    for (row, expected) in values.chunks_exact(256).enumerate() {
        let largest = expected.iter().fold(0.0_f32, |high, v| high.max(v.abs()));
        for (got, want) in matrix.row(row, 256).unwrap().iter().zip(expected) {
            assert!((got - want).abs() < largest / 15.0, "{got} vs {want}");
        }
    }
}
