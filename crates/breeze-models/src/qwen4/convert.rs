//! Qwen4 artifact conversion recipe and row-layout policy.

use breeze_core::index::TensorRole;
use breeze_core::quant::{Encoding, QuantError};
use breeze_core::tensor::{self, Shape};

/// Pinned Qwen4 checkpoint revision recorded in artifacts.
pub const MODEL_REVISION: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
/// Artifact manifest version.
pub const ARTIFACT_VERSION: u32 = 1;
/// Alignment in bytes for the start of each tensor.
pub const TENSOR_ALIGNMENT: u64 = 256;
/// Default affine group size.
pub const DEFAULT_GROUP: u16 = 64;

/// Supported conversion recipes.
#[derive(Debug, PartialEq, Eq)]
pub enum Recipe {
    Source,
    Q4,
    Mixed,
    MixedPle2,
    MixedExperts3,
    MixedSensitive6,
    MixedPle3,
    MixedPle2Only,
}

impl Recipe {
    /// Recipe name recorded in the manifest.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Q4 => "q4",
            Self::Mixed => "mixed",
            Self::MixedPle2 => "mixed-ple2",
            Self::MixedExperts3 => "mixed-experts3",
            Self::MixedSensitive6 => "mixed-sensitive6",
            Self::MixedPle3 => "mixed-ple3",
            Self::MixedPle2Only => "mixed-ple2-only",
        }
    }

    /// Whether the recipe changes stored weight precision.
    pub const fn is_lossy(&self) -> bool {
        match self {
            Self::Source => false,
            Self::Q4
            | Self::Mixed
            | Self::MixedPle2
            | Self::MixedExperts3
            | Self::MixedSensitive6
            | Self::MixedPle3
            | Self::MixedPle2Only => true,
        }
    }

    /// Parse a manifest recipe name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "source" => Some(Self::Source),
            "q4" => Some(Self::Q4),
            "mixed" => Some(Self::Mixed),
            "mixed-ple2" => Some(Self::MixedPle2),
            "mixed-experts3" => Some(Self::MixedExperts3),
            "mixed-sensitive6" => Some(Self::MixedSensitive6),
            "mixed-ple3" => Some(Self::MixedPle3),
            "mixed-ple2-only" => Some(Self::MixedPle2Only),
            _ => None,
        }
    }

    /// Target encoding for one tensor role and source encoding.
    pub fn encoding_for(
        &self,
        role: &TensorRole,
        source: &tensor::Encoding,
    ) -> Result<Encoding, QuantError> {
        match source {
            tensor::Encoding::I64 => Ok(Encoding::I64),
            tensor::Encoding::Bf16 => match self {
                Self::Source => Ok(Encoding::Bf16),
                Self::Q4 => {
                    if is_protected_role(role) {
                        Ok(Encoding::Bf16)
                    } else {
                        Ok(Encoding::Affine {
                            bits: 4,
                            group: DEFAULT_GROUP,
                        })
                    }
                }
                Self::Mixed => mixed_encoding(role, 3, 3, 6, 4),
                Self::MixedPle2 => mixed_encoding(role, 2, 3, 6, 4),
                Self::MixedExperts3 => mixed_encoding(role, 4, 3, 4, 4),
                Self::MixedSensitive6 => mixed_encoding(role, 4, 4, 6, 4),
                Self::MixedPle3 => mixed_encoding(role, 3, 4, 4, 4),
                Self::MixedPle2Only => mixed_encoding(role, 2, 4, 4, 4),
            },
        }
    }
}

fn mixed_encoding(
    role: &TensorRole,
    ple_bits: u8,
    expert_bits: u8,
    sensitive_bits: u8,
    remaining_bits: u8,
) -> Result<Encoding, QuantError> {
    if is_protected_role(role) {
        return Ok(Encoding::Bf16);
    }
    if is_ple_matrix_role(role) {
        return Encoding::affine(ple_bits, DEFAULT_GROUP);
    }
    let bits = if is_expert_role(role) {
        expert_bits
    } else if is_sensitive_role(role) {
        sensitive_bits
    } else {
        remaining_bits
    };
    Encoding::affine(bits, DEFAULT_GROUP)
}

/// Whether a role stores one of the PLE projection/embedding matrices.
pub fn is_ple_matrix_role(role: &TensorRole) -> bool {
    matches!(
        role,
        TensorRole::PleNgramEmbedding | TensorRole::PleKeyProj | TensorRole::PleValueProj
    )
}

/// Whether a role stores a routed expert matrix (3-bit in mixed recipes).
pub fn is_expert_role(role: &TensorRole) -> bool {
    matches!(role, TensorRole::ExpertGateUp | TensorRole::ExpertDown)
}

/// Whether a role is a sensitive attention/shared-expert matrix (6-bit in mixed).
pub fn is_sensitive_role(role: &TensorRole) -> bool {
    matches!(
        role,
        TensorRole::GdnInProjQkv
            | TensorRole::GdnInProjZ
            | TensorRole::GdnInProjB
            | TensorRole::GdnInProjA
            | TensorRole::GdnOutProj
            | TensorRole::QsaQProj
            | TensorRole::QsaKProj
            | TensorRole::QsaVProj
            | TensorRole::QsaOProj
            | TensorRole::IndexerQkProj
            | TensorRole::AttnHyperDown
            | TensorRole::AttnHyperUp
            | TensorRole::AttnHyperInject
            | TensorRole::SharedExpertGateProj
            | TensorRole::SharedExpertUpProj
            | TensorRole::SharedExpertDownProj
    )
}

/// Encoded byte footprint for one tensor role under a recipe.
#[derive(Debug, PartialEq, Eq)]
pub struct RoleByteReport {
    pub encoding: Encoding,
    pub rows: usize,
    pub columns: usize,
    pub bytes: u64,
}

/// Report the target encoding and encoded bytes for one role/shape pair.
pub fn role_byte_report(
    recipe: &Recipe,
    role: &TensorRole,
    source: &tensor::Encoding,
    shape: &Shape,
) -> Result<RoleByteReport, QuantError> {
    let encoding = recipe.encoding_for(role, source)?;
    let layout = row_layout(shape)?;
    let row = encoding.row_bytes(layout.columns())?;
    let bytes = u64::try_from(row)
        .map_err(|_| QuantError::DimensionOverflow)?
        .checked_mul(u64::try_from(layout.rows()).map_err(|_| QuantError::DimensionOverflow)?)
        .ok_or(QuantError::DimensionOverflow)?;
    Ok(RoleByteReport {
        encoding,
        rows: layout.rows(),
        columns: layout.columns(),
        bytes,
    })
}

/// Tensors that stay at source precision for the Q4 recipe: norms, routing
/// gates, convolution/recurrent parameters and derived integer metadata.
pub fn is_protected_role(role: &TensorRole) -> bool {
    matches!(
        role,
        TensorRole::HyperMixerNorm
            | TensorRole::AttnHyperNorm
            | TensorRole::MlpHyperNorm
            | TensorRole::GdnConv1d
            | TensorRole::GdnALog
            | TensorRole::GdnDtBias
            | TensorRole::GdnNorm
            | TensorRole::QsaQNorm
            | TensorRole::QsaKNorm
            | TensorRole::IndexerQLayerNorm
            | TensorRole::IndexerKLayerNorm
            | TensorRole::MoeRouter
            | TensorRole::SharedExpertGateScalar
            | TensorRole::PleNormKey
            | TensorRole::PleNormQuery
            | TensorRole::PleNormConv
            | TensorRole::PleConv1d
            | TensorRole::PleLayerMultipliers
            | TensorRole::PleHeadOffsets
            | TensorRole::PleHeadVocabSizes
    )
}

/// Whether a tensor belongs to the isolated PLE data file.
pub fn is_ple_role(role: &TensorRole) -> bool {
    matches!(
        role,
        TensorRole::PleNgramEmbedding
            | TensorRole::PleKeyProj
            | TensorRole::PleValueProj
            | TensorRole::PleNormKey
            | TensorRole::PleNormQuery
            | TensorRole::PleNormConv
            | TensorRole::PleConv1d
            | TensorRole::PleLayerMultipliers
            | TensorRole::PleHeadOffsets
            | TensorRole::PleHeadVocabSizes
    )
}

/// Output binary file for a tensor role.
pub fn output_file(role: &TensorRole) -> &'static str {
    if is_ple_role(role) {
        "ple-0.bin"
    } else {
        "weights-0.bin"
    }
}

/// Flattened row layout of a logical tensor.
#[derive(Debug, PartialEq, Eq)]
pub struct RowLayout {
    rows: usize,
    columns: usize,
}

impl RowLayout {
    /// Number of contiguous rows.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Values per row.
    pub const fn columns(&self) -> usize {
        self.columns
    }
}

/// Flatten all leading dimensions into rows and use the last dimension as
/// columns.
pub fn row_layout(shape: &Shape) -> Result<RowLayout, QuantError> {
    let dims = shape.dims();
    if dims.is_empty() {
        return Err(QuantError::DimensionOverflow);
    }
    let columns =
        usize::try_from(dims[dims.len() - 1]).map_err(|_| QuantError::DimensionOverflow)?;
    let mut rows = 1_usize;
    for dimension in &dims[..dims.len() - 1] {
        let value = usize::try_from(*dimension).map_err(|_| QuantError::DimensionOverflow)?;
        rows = rows
            .checked_mul(value)
            .ok_or(QuantError::DimensionOverflow)?;
    }
    Ok(RowLayout { rows, columns })
}
