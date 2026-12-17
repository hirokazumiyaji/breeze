use breeze_core::quant::Encoding;
use breeze_core::tensor::{Encoding as SourceEncoding, Shape};
use breeze_models::qwen4::convert::Recipe::Mixed;
use breeze_models::qwen4::convert::Recipe::MixedPle2;
use breeze_models::qwen4::convert::{Recipe, role_byte_report};

fn affine_bits(encoding: &Encoding) -> Option<u8> {
    match encoding {
        Encoding::Affine { bits, .. } => Some(*bits),
        _ => None,
    }
}

#[test]
fn mixed_recipe_assigns_role_specific_bit_widths() {
    let shape = Shape::new(&[2, 64]).expect("shape");
    let source = SourceEncoding::Bf16;
    let cases = [
        (breeze_core::index::TensorRole::ExpertGateUp, Some(3)),
        (breeze_core::index::TensorRole::ExpertDown, Some(3)),
        (breeze_core::index::TensorRole::QsaQProj, Some(6)),
        (breeze_core::index::TensorRole::GdnInProjQkv, Some(6)),
        (breeze_core::index::TensorRole::SharedExpertUpProj, Some(6)),
        (breeze_core::index::TensorRole::MlpHyperDown, Some(4)),
        (breeze_core::index::TensorRole::LmHead, Some(4)),
        (breeze_core::index::TensorRole::PleNgramEmbedding, Some(3)),
        (breeze_core::index::TensorRole::PleKeyProj, Some(3)),
        (breeze_core::index::TensorRole::MoeRouter, None),
        (breeze_core::index::TensorRole::SharedExpertGateScalar, None),
        (breeze_core::index::TensorRole::QsaQNorm, None),
    ];
    for (role, expected) in cases {
        let report = role_byte_report(&Mixed, &role, &source, &shape).expect("report");
        assert_eq!(affine_bits(&report.encoding), expected);
        if expected.is_none() {
            assert!(matches!(report.encoding, Encoding::Bf16));
        }
        assert_eq!(report.rows, 2);
        assert_eq!(report.columns, 64);
        assert_eq!(
            report.bytes,
            report.encoding.row_bytes(64).expect("row") as u64 * 2
        );
    }
}

#[test]
fn mixed_ple_two_bit_ablation_is_independent_and_lossy() {
    let shape = Shape::new(&[1, 32]).expect("shape");
    let source = SourceEncoding::Bf16;
    let three = role_byte_report(
        &Mixed,
        &breeze_core::index::TensorRole::PleNgramEmbedding,
        &source,
        &shape,
    )
    .expect("three");
    let two = role_byte_report(
        &MixedPle2,
        &breeze_core::index::TensorRole::PleNgramEmbedding,
        &source,
        &shape,
    )
    .expect("two");
    assert_eq!(affine_bits(&three.encoding), Some(3));
    assert_eq!(affine_bits(&two.encoding), Some(2));
    assert!(two.bytes < three.bytes);
    assert!(Recipe::Mixed.is_lossy());
    assert!(Recipe::MixedPle2.is_lossy());
    assert_eq!(Recipe::from_name("mixed").expect("mixed").name(), "mixed");
    assert_eq!(
        Recipe::from_name("mixed-ple2").expect("mixed-ple2").name(),
        "mixed-ple2"
    );
    let expert = role_byte_report(
        &MixedPle2,
        &breeze_core::index::TensorRole::ExpertDown,
        &source,
        &shape,
    )
    .expect("expert remains three bit");
    assert_eq!(affine_bits(&expert.encoding), Some(3));
}

#[test]
fn single_change_recipes_start_from_q4_baseline() {
    let shape = Shape::new(&[2, 64]).expect("shape");
    let source = SourceEncoding::Bf16;
    let cases = [
        (Recipe::MixedExperts3, Some(3), Some(4), Some(4)),
        (Recipe::MixedSensitive6, Some(4), Some(6), Some(4)),
        (Recipe::MixedPle3, Some(4), Some(4), Some(3)),
        (Recipe::MixedPle2Only, Some(4), Some(4), Some(2)),
    ];
    for (recipe, expert_bits, sensitive_bits, ple_bits) in cases {
        let expert = role_byte_report(
            &recipe,
            &breeze_core::index::TensorRole::ExpertDown,
            &source,
            &shape,
        )
        .expect("expert");
        let sensitive = role_byte_report(
            &recipe,
            &breeze_core::index::TensorRole::QsaQProj,
            &source,
            &shape,
        )
        .expect("sensitive");
        let ple = role_byte_report(
            &recipe,
            &breeze_core::index::TensorRole::PleNgramEmbedding,
            &source,
            &shape,
        )
        .expect("ple");
        assert_eq!(affine_bits(&expert.encoding), expert_bits);
        assert_eq!(affine_bits(&sensitive.encoding), sensitive_bits);
        assert_eq!(affine_bits(&ple.encoding), ple_bits);
        assert!(recipe.is_lossy());
        let roundtrip = Recipe::from_name(recipe.name()).expect("recipe name");
        assert_eq!(roundtrip.name(), recipe.name());
    }
}

#[test]
fn source_and_q4_reports_remain_unchanged() {
    let shape = Shape::new(&[4, 32]).expect("shape");
    let source = SourceEncoding::Bf16;
    let source_report = role_byte_report(
        &Recipe::Source,
        &breeze_core::index::TensorRole::QsaQProj,
        &source,
        &shape,
    )
    .expect("source");
    assert!(matches!(source_report.encoding, Encoding::Bf16));
    assert_eq!(source_report.bytes, 4 * 32 * 2);
    let q4_report = role_byte_report(
        &Recipe::Q4,
        &breeze_core::index::TensorRole::QsaQProj,
        &source,
        &shape,
    )
    .expect("q4");
    assert_eq!(affine_bits(&q4_report.encoding), Some(4));
    assert_eq!(q4_report.bytes, 4 * (4 + 64 / 2));
    let mixed_report = role_byte_report(
        &Mixed,
        &breeze_core::index::TensorRole::QsaQProj,
        &source,
        &shape,
    )
    .expect("mixed");
    assert_eq!(affine_bits(&mixed_report.encoding), Some(6));
    assert_eq!(mixed_report.bytes, 4 * (4 + 64 * 6 / 8));
}
