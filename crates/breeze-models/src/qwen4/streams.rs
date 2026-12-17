//! Gated residual stream mixing.

use alloc::vec;
use alloc::vec::Vec;

use super::gdn::Activations;
use super::math::{bf16_round, linear_bf16, sigmoid_f32, silu_f32, sqrt_f64};
pub use super::ple::Streams;

/// Mixer failures.
#[derive(Debug, PartialEq, Eq)]
pub enum StreamError {
    InvalidDimensions,
    InvalidWeights,
    InvalidStreams,
    InvalidLayerOutput,
    MissingInjection,
    NonFinite,
}

impl core::fmt::Display for StreamError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDimensions => formatter.write_str("stream dimensions are invalid"),
            Self::InvalidWeights => formatter.write_str("mixer weights are invalid"),
            Self::InvalidStreams => formatter.write_str("stream input is invalid"),
            Self::InvalidLayerOutput => formatter.write_str("layer output is invalid"),
            Self::MissingInjection => formatter.write_str("mixer has no injection weights"),
            Self::NonFinite => formatter.write_str("stream values must be finite"),
        }
    }
}

impl core::error::Error for StreamError {}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn rms_norm_one_plus(
    input: &[f32],
    weight: &[f32],
    epsilon: f32,
    groups: usize,
    output: &mut [f32],
) {
    let group_size = input.len() / groups;
    for group in 0..groups {
        let start = group * group_size;
        let mut variance = 0.0_f32;
        for index in 0..group_size {
            let value = input[start + index];
            variance += value * value;
        }
        variance /= group_size as f32;
        let inverse = (1.0_f64 / sqrt_f64((variance + epsilon) as f64)) as f32;
        for index in 0..group_size {
            let position = start + index;
            output[position] = bf16_round((input[position] * inverse) * (1.0 + weight[position]));
        }
    }
}

/// Weights for one gated residual mixer.
pub struct Mixer {
    streams: usize,
    hidden: usize,
    lowrank: usize,
    epsilon: f32,
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Option<Vec<f32>>,
}

impl Mixer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        streams: usize,
        hidden: usize,
        lowrank: usize,
        norm: Vec<f32>,
        down: Vec<f32>,
        up: Vec<f32>,
        inject: Option<Vec<f32>>,
        epsilon: f32,
    ) -> Result<Self, StreamError> {
        if streams == 0 || hidden == 0 || lowrank == 0 || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(StreamError::InvalidDimensions);
        }
        let hc_hidden = streams
            .checked_mul(hidden)
            .ok_or(StreamError::InvalidDimensions)?;
        let inject_len = streams
            .checked_mul(hc_hidden)
            .ok_or(StreamError::InvalidWeights)?;
        if norm.len() != hc_hidden
            || down.len()
                != lowrank
                    .checked_mul(hc_hidden)
                    .ok_or(StreamError::InvalidWeights)?
            || up.len()
                != hc_hidden
                    .checked_mul(lowrank)
                    .ok_or(StreamError::InvalidWeights)?
            || inject
                .as_ref()
                .is_some_and(|weights| weights.len() != inject_len)
            || !finite(&norm)
            || !finite(&down)
            || !finite(&up)
            || inject.as_ref().is_some_and(|weights| !finite(weights))
        {
            return Err(StreamError::InvalidWeights);
        }
        Ok(Self {
            streams,
            hidden,
            lowrank,
            epsilon,
            norm,
            down,
            up,
            inject,
        })
    }

    pub fn streams(&self) -> usize {
        self.streams
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn lowrank(&self) -> usize {
        self.lowrank
    }

    pub fn has_injection(&self) -> bool {
        self.inject.is_some()
    }
}

/// Mixed activations and optional per-stream injection weights.
pub struct Mixed {
    activations: Activations,
    injections: Option<Vec<f32>>,
    streams: usize,
    hidden: usize,
}

impl Mixed {
    pub fn activations(&self) -> &Activations {
        &self.activations
    }

    pub fn activations_values_mut(&mut self) -> &mut [f32] {
        self.activations.values_mut()
    }

    pub fn injections(&self) -> &[f32] {
        match &self.injections {
            Some(values) => values,
            None => &[],
        }
    }

    pub fn has_injections(&self) -> bool {
        self.injections.is_some()
    }

    pub fn streams(&self) -> usize {
        self.streams
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn into_activations(self) -> Activations {
        self.activations
    }

    /// Combine original four-stream residuals with an attention or MLP output
    /// using this mixer's injection weights.
    pub fn combine_residual(
        &self,
        residual: &[f32],
        layer_output: &[f32],
    ) -> Result<Vec<f32>, StreamError> {
        let tokens = self.activations.tokens();
        let hidden = self.hidden;
        let streams = self.streams;
        let injections = match &self.injections {
            Some(values) => values,
            None => return Err(StreamError::MissingInjection),
        };
        let residual_len = tokens
            .checked_mul(streams)
            .and_then(|value| value.checked_mul(hidden))
            .ok_or(StreamError::InvalidStreams)?;
        let output_len = tokens
            .checked_mul(hidden)
            .ok_or(StreamError::InvalidLayerOutput)?;
        let injection_len = tokens
            .checked_mul(streams)
            .ok_or(StreamError::InvalidStreams)?;
        if residual.len() != residual_len || injections.len() != injection_len {
            return Err(StreamError::InvalidStreams);
        }
        if layer_output.len() != output_len {
            return Err(StreamError::InvalidLayerOutput);
        }
        if !finite(residual) || !finite(layer_output) {
            return Err(StreamError::NonFinite);
        }
        let mut combined = vec![0.0_f32; residual_len];
        for token in 0..tokens {
            for stream in 0..streams {
                let injection = injections[token * streams + stream];
                for index in 0..hidden {
                    let position = (token * streams + stream) * hidden + index;
                    let delta = bf16_round(injection * layer_output[token * hidden + index]);
                    combined[position] = bf16_round(residual[position] + delta);
                }
            }
        }
        if !finite(&combined) {
            return Err(StreamError::NonFinite);
        }
        Ok(combined)
    }
}

fn mix_checked(streams: &Streams, mixer: &Mixer) -> Result<Mixed, StreamError> {
    let width = streams.width();
    let hidden = mixer.hidden;
    let stream_count = mixer.streams;
    let tokens = streams.len();
    let hc_hidden = stream_count
        .checked_mul(hidden)
        .ok_or(StreamError::InvalidDimensions)?;
    if width != hc_hidden
        || streams.values().len()
            != tokens
                .checked_mul(hc_hidden)
                .ok_or(StreamError::InvalidDimensions)?
    {
        return Err(StreamError::InvalidStreams);
    }
    if !finite(streams.values()) {
        return Err(StreamError::NonFinite);
    }
    let mut mixed_values = Vec::with_capacity(
        tokens
            .checked_mul(hidden)
            .ok_or(StreamError::InvalidDimensions)?,
    );
    let mut injections = if mixer.inject.is_some() {
        Some(Vec::with_capacity(
            tokens
                .checked_mul(stream_count)
                .ok_or(StreamError::InvalidDimensions)?,
        ))
    } else {
        None
    };
    let mut normed = vec![0.0_f32; hc_hidden];
    let mut down_values = vec![0.0_f32; mixer.lowrank];
    let mut activated = vec![0.0_f32; mixer.lowrank];
    let mut up_values = vec![0.0_f32; hc_hidden];
    let mut injection_values = vec![0.0_f32; stream_count];
    let mut mean = vec![0.0_f32; hidden];
    for token in 0..tokens {
        let row = &streams.values()[token * hc_hidden..(token + 1) * hc_hidden];
        rms_norm_one_plus(row, &mixer.norm, mixer.epsilon, stream_count, &mut normed);
        linear_bf16(&mixer.down, &mut down_values, &normed);
        for (index, value) in down_values.iter().enumerate() {
            activated[index] = bf16_round(silu_f32(bf16_round(*value / stream_count as f32)));
        }
        linear_bf16(&mixer.up, &mut up_values, &activated);
        mean.fill(0.0);
        for stream in 0..stream_count {
            for (index, mean_value) in mean.iter_mut().enumerate() {
                let position = stream * hidden + index;
                let weight = bf16_round(sigmoid_f32(up_values[position]));
                let gated = bf16_round(weight * normed[position]);
                *mean_value += gated;
            }
        }
        for value in &mean {
            mixed_values.push(bf16_round(*value / stream_count as f32));
        }
        if let Some(inject) = &mixer.inject
            && let Some(injection_values_out) = injections.as_mut()
        {
            linear_bf16(inject, &mut injection_values, &normed);
            for value in &injection_values {
                let scaled = bf16_round(*value / stream_count as f32);
                let activated_value = bf16_round(sigmoid_f32(scaled));
                injection_values_out.push(bf16_round(2.0 * activated_value));
            }
        }
    }
    if !finite(&mixed_values) || injections.as_ref().is_some_and(|values| !finite(values)) {
        return Err(StreamError::NonFinite);
    }
    Ok(Mixed {
        activations: Activations::from_validated(tokens, hidden, mixed_values),
        injections,
        streams: stream_count,
        hidden,
    })
}

/// Fallible stream mixing entry point.
pub fn try_mix(streams: &Streams, mixer: &Mixer) -> Result<Mixed, StreamError> {
    mix_checked(streams, mixer)
}

/// Mix four input streams through the low-rank gates.
///
/// The mixer and stream shape are validated separately; this convenience
/// entry point assumes they match. Use [`try_mix`] when the shapes are not
/// already checked.
pub fn mix(streams: &Streams, mixer: &Mixer) -> Mixed {
    match try_mix(streams, mixer) {
        Ok(mixed) => mixed,
        Err(error) => panic!("invalid stream mixer input: {error}"),
    }
}
