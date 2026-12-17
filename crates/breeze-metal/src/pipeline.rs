//! Conservative kernel-fusion policy selection.

use core::fmt;

/// Device capabilities relevant to fusion eligibility.
#[derive(Debug, PartialEq, Eq)]
pub struct DeviceCaps {
    pub max_workgroup_size: u32,
    pub max_threadgroup_bytes: u32,
    pub max_storage_binding_bytes: u64,
    pub supports_subgroups: bool,
    pub supports_f16: bool,
}

impl DeviceCaps {
    /// Baseline safe Metal device capabilities.
    pub fn reference() -> Self {
        Self {
            max_workgroup_size: 64,
            max_threadgroup_bytes: 16 * 1024,
            max_storage_binding_bytes: 256 * 1024 * 1024,
            supports_subgroups: false,
            supports_f16: false,
        }
    }

    pub fn with_subgroups(mut self) -> Self {
        self.supports_subgroups = true;
        self.supports_f16 = true;
        self
    }
}

/// Matrix, stream and recurrence dimensions for one trial.
#[derive(Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub columns: usize,
    pub batch: usize,
    pub streams: usize,
    pub hidden: usize,
    pub lowrank: usize,
    pub key_heads: usize,
    pub key_head_dim: usize,
    pub value_heads: usize,
    pub value_head_dim: usize,
}

impl Shape {
    /// Small tail-heavy single-token shape.
    pub fn small() -> Self {
        Self {
            rows: 4,
            columns: 65,
            batch: 1,
            streams: 4,
            hidden: 16,
            lowrank: 8,
            key_heads: 2,
            key_head_dim: 4,
            value_heads: 4,
            value_head_dim: 8,
        }
    }

    /// Larger batch/multi-row prefill and verification shape.
    pub fn large() -> Self {
        Self {
            rows: 128,
            columns: 4096,
            batch: 64,
            streams: 4,
            hidden: 256,
            lowrank: 64,
            key_heads: 4,
            key_head_dim: 64,
            value_heads: 16,
            value_head_dim: 128,
        }
    }
}

/// Fixed policy controlling which fusion trials may be selected.
#[derive(Debug, PartialEq, Eq)]
pub struct Policy {
    pub norm_projection: bool,
    pub gated_injection: bool,
    pub gdn_update: bool,
    pub combined: bool,
}

impl Policy {
    pub fn reference() -> Self {
        Self {
            norm_projection: false,
            gated_injection: false,
            gdn_update: false,
            combined: false,
        }
    }

    pub fn trial_norm_projection() -> Self {
        Self {
            norm_projection: true,
            ..Self::reference()
        }
    }

    pub fn trial_gated_injection() -> Self {
        Self {
            gated_injection: true,
            ..Self::reference()
        }
    }

    pub fn trial_gdn_update() -> Self {
        Self {
            gdn_update: true,
            ..Self::reference()
        }
    }

    pub fn trial_combined() -> Self {
        Self {
            combined: true,
            ..Self::reference()
        }
    }
}

/// Selected execution pipeline; Reference is always retained as fallback.
#[derive(Debug, PartialEq, Eq)]
pub enum PipelineId {
    Reference,
    NormProjection,
    GatedInjection,
    GdnUpdate,
    Combined,
}

impl PipelineId {
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::NormProjection => "norm-projection",
            Self::GatedInjection => "gated-injection",
            Self::GdnUpdate => "gdn-update",
            Self::Combined => "combined",
        }
    }

    pub const fn is_fused(&self) -> bool {
        !matches!(self, Self::Reference)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum PipelineError {
    InvalidDeviceCaps,
    InvalidShape,
    MultipleTrials,
}

impl fmt::Display for PipelineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidDeviceCaps => "device capabilities cannot run a 64-lane workgroup",
            Self::InvalidShape => "fusion trial shape is invalid or unsupported",
            Self::MultipleTrials => "enable at most one isolated fusion trial or combined mode",
        })
    }
}

impl std::error::Error for PipelineError {}

fn checked_bytes(values: usize, width: usize) -> Option<u64> {
    let values = u64::try_from(values).ok()?;
    let width = u64::try_from(width).ok()?;
    values.checked_mul(width)
}

fn valid_caps(caps: &DeviceCaps) -> bool {
    caps.max_workgroup_size >= 64
        && caps.max_threadgroup_bytes > 0
        && caps.max_storage_binding_bytes > 0
}

fn valid_shape(shape: &Shape) -> bool {
    shape.rows > 0
        && shape.columns > 0
        && shape.batch > 0
        && (1..=8).contains(&shape.streams)
        && shape.hidden > 0
        && (1..=256).contains(&shape.lowrank)
        && shape.key_heads > 0
        && shape.key_head_dim > 0
        && shape.value_heads > 0
        && shape.value_head_dim > 0
}

fn norm_supported(caps: &DeviceCaps, shape: &Shape) -> bool {
    if caps.max_threadgroup_bytes < 256 {
        return false;
    }
    let Some(weight_bytes) =
        checked_bytes(shape.rows, shape.columns).and_then(|value| value.checked_mul(2))
    else {
        return false;
    };
    let Some(activation_bytes) = checked_bytes(shape.columns, 4) else {
        return false;
    };
    let Some(output_bytes) = checked_bytes(shape.rows, 4) else {
        return false;
    };
    weight_bytes <= caps.max_storage_binding_bytes
        && activation_bytes <= caps.max_storage_binding_bytes
        && output_bytes <= caps.max_storage_binding_bytes
}

fn injection_supported(caps: &DeviceCaps, shape: &Shape) -> bool {
    if caps.max_threadgroup_bytes < 8 * 4 + 256 * 4 {
        return false;
    }
    let Some(stream_elements) = shape.streams.checked_mul(shape.hidden) else {
        return false;
    };
    let Some(input_bytes) =
        checked_bytes(stream_elements, shape.batch).and_then(|value| value.checked_mul(4))
    else {
        return false;
    };
    let Some(norm_bytes) = checked_bytes(stream_elements, 4) else {
        return false;
    };
    let Some(inject_bytes) =
        checked_bytes(stream_elements, shape.streams).and_then(|value| value.checked_mul(4))
    else {
        return false;
    };
    let Some(matrix_bytes) =
        checked_bytes(stream_elements, shape.lowrank).and_then(|value| value.checked_mul(4))
    else {
        return false;
    };
    let Some(mixed_bytes) =
        checked_bytes(shape.hidden, shape.batch).and_then(|value| value.checked_mul(4))
    else {
        return false;
    };
    let Some(injection_bytes) =
        checked_bytes(shape.streams, shape.batch).and_then(|value| value.checked_mul(4))
    else {
        return false;
    };
    input_bytes <= caps.max_storage_binding_bytes
        && norm_bytes <= caps.max_storage_binding_bytes
        && inject_bytes <= caps.max_storage_binding_bytes
        && matrix_bytes <= caps.max_storage_binding_bytes
        && mixed_bytes <= caps.max_storage_binding_bytes
        && injection_bytes <= caps.max_storage_binding_bytes
}

fn gdn_supported(caps: &DeviceCaps, shape: &Shape) -> bool {
    if shape.value_heads % shape.key_heads != 0 || caps.max_threadgroup_bytes < 8 {
        return false;
    }
    let Some(key_elements) = shape.key_heads.checked_mul(shape.key_head_dim) else {
        return false;
    };
    let Some(key_bytes) = checked_bytes(key_elements, 4) else {
        return false;
    };
    let Some(value_elements) = shape.value_heads.checked_mul(shape.value_head_dim) else {
        return false;
    };
    let Some(value_bytes) = checked_bytes(value_elements, 4) else {
        return false;
    };
    let Some(gate_bytes) =
        checked_bytes(shape.value_heads, 4).and_then(|value| value.checked_mul(4))
    else {
        return false;
    };
    let Some(state_elements) = shape
        .value_heads
        .checked_mul(shape.key_head_dim)
        .and_then(|value| value.checked_mul(shape.value_head_dim))
    else {
        return false;
    };
    let Some(state_bytes) = checked_bytes(state_elements, 4) else {
        return false;
    };
    key_bytes <= caps.max_storage_binding_bytes
        && value_bytes <= caps.max_storage_binding_bytes
        && gate_bytes <= caps.max_storage_binding_bytes
        && state_bytes <= caps.max_storage_binding_bytes
}

/// Select a fusion variant only when the fixed policy and device support it;
/// otherwise retain the reference pipeline. Invalid inputs are errors.
pub fn select_pipeline(
    caps: &DeviceCaps,
    shape: &Shape,
    policy: &Policy,
) -> Result<PipelineId, PipelineError> {
    if !valid_caps(caps) {
        return Err(PipelineError::InvalidDeviceCaps);
    }
    if !valid_shape(shape) {
        return Err(PipelineError::InvalidShape);
    }
    let trials = usize::from(policy.norm_projection)
        + usize::from(policy.gated_injection)
        + usize::from(policy.gdn_update);
    if policy.combined && trials > 0 {
        return Err(PipelineError::MultipleTrials);
    }
    if trials > 1 {
        return Err(PipelineError::MultipleTrials);
    }
    if policy.combined {
        return Ok(
            if norm_supported(caps, shape)
                && injection_supported(caps, shape)
                && gdn_supported(caps, shape)
            {
                PipelineId::Combined
            } else {
                PipelineId::Reference
            },
        );
    }
    if policy.norm_projection {
        return Ok(if norm_supported(caps, shape) {
            PipelineId::NormProjection
        } else {
            PipelineId::Reference
        });
    }
    if policy.gated_injection {
        return Ok(if injection_supported(caps, shape) {
            PipelineId::GatedInjection
        } else {
            PipelineId::Reference
        });
    }
    if policy.gdn_update {
        return Ok(if gdn_supported(caps, shape) {
            PipelineId::GdnUpdate
        } else {
            PipelineId::Reference
        });
    }
    Ok(PipelineId::Reference)
}
