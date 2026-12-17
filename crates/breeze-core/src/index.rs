//! Logical tensor roles and identifiers shared by import and model code.

/// A stable numeric identifier for a validated logical tensor.
#[derive(Debug, PartialEq, Eq)]
pub struct TensorId(u32);

impl TensorId {
    /// Build a tensor identifier.
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Return the numeric identifier.
    pub const fn value(&self) -> u32 {
        self.0
    }
}

/// The semantic role of a logical Qwen4 tensor.
#[derive(Debug, PartialEq, Eq)]
pub enum TensorRole {
    EmbedTokens,
    LmHead,
    HyperMixerNorm,
    HyperMixerDown,
    HyperMixerUp,
    AttnHyperNorm,
    AttnHyperDown,
    AttnHyperUp,
    AttnHyperInject,
    MlpHyperNorm,
    MlpHyperDown,
    MlpHyperUp,
    MlpHyperInject,
    GdnInProjQkv,
    GdnInProjZ,
    GdnInProjB,
    GdnInProjA,
    GdnConv1d,
    GdnALog,
    GdnDtBias,
    GdnNorm,
    GdnOutProj,
    QsaQProj,
    QsaKProj,
    QsaVProj,
    QsaOProj,
    QsaQNorm,
    QsaKNorm,
    IndexerQkProj,
    IndexerQLayerNorm,
    IndexerKLayerNorm,
    MoeRouter,
    ExpertGateUp,
    ExpertDown,
    SharedExpertGateProj,
    SharedExpertUpProj,
    SharedExpertDownProj,
    SharedExpertGateScalar,
    PleNgramEmbedding,
    PleKeyProj,
    PleValueProj,
    PleNormKey,
    PleNormQuery,
    PleNormConv,
    PleConv1d,
    PleLayerMultipliers,
    PleHeadOffsets,
    PleHeadVocabSizes,
}
