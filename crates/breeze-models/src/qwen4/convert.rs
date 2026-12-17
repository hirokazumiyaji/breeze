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
}

impl Recipe {
    /// Recipe name recorded in the manifest.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Q4 => "q4",
        }
    }

    /// Whether the recipe changes stored weight precision.
    pub const fn is_lossy(&self) -> bool {
        match self {
            Self::Source => false,
            Self::Q4 => true,
        }
    }

    /// Parse a manifest recipe name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "source" => Some(Self::Source),
            "q4" => Some(Self::Q4),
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
            },
        }
    }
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
