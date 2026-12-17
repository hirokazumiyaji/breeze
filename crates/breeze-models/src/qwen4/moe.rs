//! Exact Qwen4 mixture-of-experts routing and accumulation.

use alloc::vec;
use alloc::vec::Vec;

use super::gdn::Activations;
use super::math::{bf16_round, exp_f32, linear_bf16, sigmoid_f32, silu_f32};

/// MoE failures.
#[derive(Debug, PartialEq, Eq)]
pub enum MoeError {
    InvalidDimensions,
    InvalidWeights,
    InvalidActivations,
    NonFinite,
}

impl core::fmt::Display for MoeError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDimensions => formatter.write_str("MoE dimensions are invalid"),
            Self::InvalidWeights => formatter.write_str("MoE weights are invalid"),
            Self::InvalidActivations => formatter.write_str("MoE activations are invalid"),
            Self::NonFinite => formatter.write_str("MoE values must be finite"),
        }
    }
}

impl core::error::Error for MoeError {}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

/// Selected experts and normalized BF16 weights for one token.
pub struct TokenRoute {
    experts: Vec<usize>,
    weights: Vec<f32>,
}

impl TokenRoute {
    pub fn experts(&self) -> &[usize] {
        &self.experts
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
}

/// Return the descending top-k expert indices for a router logit vector,
/// using stable lower-index tie breaking.
pub fn top_k(logits: &[f32], k: usize) -> Vec<usize> {
    if logits.is_empty() || k == 0 {
        return Vec::new();
    }
    let mut maximum = f32::NEG_INFINITY;
    for logit in logits {
        if *logit > maximum {
            maximum = *logit;
        }
    }
    let mut exponential = Vec::with_capacity(logits.len());
    let mut total = 0.0_f32;
    for logit in logits {
        let value = exp_f32(*logit - maximum);
        exponential.push(value);
        total += value;
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|left, right| {
        let left_probability = exponential[*left] / total;
        let right_probability = exponential[*right] / total;
        right_probability
            .total_cmp(&left_probability)
            .then_with(|| left.cmp(right))
    });
    order.truncate(k.min(order.len()));
    order
}

/// Weights for one MoE layer.
pub struct Experts {
    hidden: usize,
    expert_count: usize,
    top_k: usize,
    intermediate: usize,
    shared_intermediate: usize,
    normalize_topk: bool,
    router: Vec<f32>,
    gate_up: Vec<f32>,
    down: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_up: Vec<f32>,
    shared_down: Vec<f32>,
    shared_router: Vec<f32>,
}

impl Experts {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden: usize,
        expert_count: usize,
        top_k: usize,
        intermediate: usize,
        shared_intermediate: usize,
        normalize_topk: bool,
        router: Vec<f32>,
        gate_up: Vec<f32>,
        down: Vec<f32>,
        shared_gate: Vec<f32>,
        shared_up: Vec<f32>,
        shared_down: Vec<f32>,
        shared_router: Vec<f32>,
    ) -> Result<Self, MoeError> {
        if hidden == 0
            || expert_count == 0
            || top_k == 0
            || top_k > expert_count
            || intermediate == 0
            || shared_intermediate == 0
        {
            return Err(MoeError::InvalidDimensions);
        }
        let gate_up_stride = 2_usize
            .checked_mul(intermediate)
            .and_then(|value| value.checked_mul(hidden))
            .ok_or(MoeError::InvalidDimensions)?;
        let down_stride = hidden
            .checked_mul(intermediate)
            .ok_or(MoeError::InvalidDimensions)?;
        let shared_gate_len = shared_intermediate
            .checked_mul(hidden)
            .ok_or(MoeError::InvalidDimensions)?;
        let shared_down_len = hidden
            .checked_mul(shared_intermediate)
            .ok_or(MoeError::InvalidDimensions)?;
        if router.len()
            != expert_count
                .checked_mul(hidden)
                .ok_or(MoeError::InvalidWeights)?
            || gate_up.len()
                != expert_count
                    .checked_mul(gate_up_stride)
                    .ok_or(MoeError::InvalidWeights)?
            || down.len()
                != expert_count
                    .checked_mul(down_stride)
                    .ok_or(MoeError::InvalidWeights)?
            || shared_gate.len() != shared_gate_len
            || shared_up.len() != shared_gate_len
            || shared_down.len() != shared_down_len
            || shared_router.len() != hidden
            || !finite(&router)
            || !finite(&gate_up)
            || !finite(&down)
            || !finite(&shared_gate)
            || !finite(&shared_up)
            || !finite(&shared_down)
            || !finite(&shared_router)
        {
            return Err(MoeError::InvalidWeights);
        }
        Ok(Self {
            hidden,
            expert_count,
            top_k,
            intermediate,
            shared_intermediate,
            normalize_topk,
            router,
            gate_up,
            down,
            shared_gate,
            shared_up,
            shared_down,
            shared_router,
        })
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn expert_count(&self) -> usize {
        self.expert_count
    }
}

#[allow(clippy::too_many_arguments)]
fn route_into(
    hidden: &[f32],
    experts: &Experts,
    router_logits: &mut Vec<f32>,
    exponential: &mut Vec<f32>,
    probabilities: &mut Vec<f32>,
    order: &mut Vec<usize>,
    selected: &mut Vec<usize>,
    weights: &mut Vec<f32>,
) -> Result<(), MoeError> {
    if hidden.len() != experts.hidden {
        return Err(MoeError::InvalidActivations);
    }
    if !finite(hidden) {
        return Err(MoeError::NonFinite);
    }
    router_logits.clear();
    router_logits.resize(experts.expert_count, 0.0);
    linear_bf16(&experts.router, router_logits, hidden);
    if !finite(router_logits) {
        return Err(MoeError::NonFinite);
    }
    let mut maximum = f32::NEG_INFINITY;
    for logit in router_logits.iter() {
        if *logit > maximum {
            maximum = *logit;
        }
    }
    exponential.clear();
    exponential.resize(experts.expert_count, 0.0);
    let mut total = 0.0_f32;
    for (index, logit) in router_logits.iter().enumerate() {
        let value = exp_f32(*logit - maximum);
        exponential[index] = value;
        total += value;
    }
    if !total.is_finite() || total == 0.0 {
        return Err(MoeError::NonFinite);
    }
    probabilities.clear();
    probabilities.resize(experts.expert_count, 0.0);
    for index in 0..experts.expert_count {
        probabilities[index] = exponential[index] / total;
    }
    order.clear();
    for expert in 0..experts.expert_count {
        order.push(expert);
    }
    order.sort_by(|left, right| {
        probabilities[*right]
            .total_cmp(&probabilities[*left])
            .then_with(|| left.cmp(right))
    });
    order.truncate(experts.top_k);
    selected.clear();
    weights.clear();
    if experts.normalize_topk {
        let mut sum = 0.0_f64;
        for expert in order.iter() {
            sum += f64::from(probabilities[*expert]);
        }
        for expert in order.iter() {
            selected.push(*expert);
            weights.push(bf16_round((f64::from(probabilities[*expert]) / sum) as f32));
        }
    } else {
        for expert in order.iter() {
            selected.push(*expert);
            weights.push(bf16_round(probabilities[*expert]));
        }
    }
    Ok(())
}

/// Route one hidden token to its top-k experts with BF16 normalized weights.
pub fn route_token(hidden: &[f32], experts: &Experts) -> Result<TokenRoute, MoeError> {
    let mut router_logits = Vec::new();
    let mut exponential = Vec::new();
    let mut probabilities = Vec::new();
    let mut order = Vec::new();
    let mut selected = Vec::new();
    let mut weights = Vec::new();
    route_into(
        hidden,
        experts,
        &mut router_logits,
        &mut exponential,
        &mut probabilities,
        &mut order,
        &mut selected,
        &mut weights,
    )?;
    Ok(TokenRoute {
        experts: selected,
        weights,
    })
}

/// Expert load trace for verifying skipped experts are never read.
pub struct MoeTrace {
    active_experts: Vec<usize>,
    gate_up_loads: usize,
    down_loads: usize,
}

impl MoeTrace {
    pub fn active_experts(&self) -> &[usize] {
        &self.active_experts
    }

    pub fn gate_up_loads(&self) -> usize {
        self.gate_up_loads
    }

    pub fn down_loads(&self) -> usize {
        self.down_loads
    }
}

fn moe_inner(
    input: &Activations,
    experts: &Experts,
    mut trace: Option<&mut MoeTrace>,
) -> Result<Activations, MoeError> {
    if input.width() != experts.hidden {
        return Err(MoeError::InvalidActivations);
    }
    if !finite(input.values()) {
        return Err(MoeError::NonFinite);
    }
    let tokens = input.tokens();
    let hidden = experts.hidden;
    let gate_up_stride = 2 * experts.intermediate * hidden;
    let down_stride = hidden * experts.intermediate;
    let route_capacity = tokens
        .checked_mul(experts.top_k)
        .ok_or(MoeError::InvalidDimensions)?;
    let output_capacity = tokens
        .checked_mul(hidden)
        .ok_or(MoeError::InvalidDimensions)?;
    let mut assignments = Vec::new();
    assignments
        .try_reserve(route_capacity)
        .map_err(|_| MoeError::InvalidDimensions)?;
    let mut expert_outputs = Vec::new();
    expert_outputs
        .try_reserve(output_capacity)
        .map_err(|_| MoeError::InvalidDimensions)?;
    expert_outputs.resize(output_capacity, 0.0);
    let mut router_logits = Vec::new();
    let mut exponential = Vec::new();
    let mut probabilities = Vec::new();
    let mut order = Vec::new();
    let mut selected = Vec::new();
    let mut weights = Vec::new();
    for token in 0..tokens {
        let row = &input.values()[token * hidden..(token + 1) * hidden];
        route_into(
            row,
            experts,
            &mut router_logits,
            &mut exponential,
            &mut probabilities,
            &mut order,
            &mut selected,
            &mut weights,
        )?;
        for (expert, weight) in selected.iter().zip(weights.iter()) {
            assignments.push((*expert, token, *weight));
        }
    }
    assignments.sort_unstable_by_key(|assignment| (assignment.0, assignment.1));
    let mut gate_up_values = vec![0.0_f32; 2 * experts.intermediate];
    let mut activated = vec![0.0_f32; experts.intermediate];
    let mut down_values = vec![0.0_f32; hidden];
    let mut start = 0_usize;
    while start < assignments.len() {
        let expert = assignments[start].0;
        let mut end = start + 1;
        while end < assignments.len() && assignments[end].0 == expert {
            end += 1;
        }
        let gate_up_start = expert * gate_up_stride;
        let gate_up_slice = &experts.gate_up[gate_up_start..gate_up_start + gate_up_stride];
        let down_start = expert * down_stride;
        let down_slice = &experts.down[down_start..down_start + down_stride];
        if let Some(trace) = trace.as_deref_mut() {
            trace.active_experts.push(expert);
            trace.gate_up_loads += 1;
            trace.down_loads += 1;
        }
        for assignment in &assignments[start..end] {
            let (_, token, weight) = *assignment;
            let row = &input.values()[token * hidden..(token + 1) * hidden];
            linear_bf16(gate_up_slice, &mut gate_up_values, row);
            for index in 0..experts.intermediate {
                let gate = gate_up_values[index];
                let up = gate_up_values[experts.intermediate + index];
                activated[index] = bf16_round(bf16_round(silu_f32(gate)) * up);
            }
            linear_bf16(down_slice, &mut down_values, &activated);
            let output_start = token * hidden;
            for index in 0..hidden {
                expert_outputs[output_start + index] = bf16_round(
                    expert_outputs[output_start + index] + bf16_round(weight * down_values[index]),
                );
            }
        }
        start = end;
    }
    let mut output_values = Vec::new();
    output_values
        .try_reserve(output_capacity)
        .map_err(|_| MoeError::InvalidDimensions)?;
    let mut shared_gate = vec![0.0_f32; experts.shared_intermediate];
    let mut shared_up = vec![0.0_f32; experts.shared_intermediate];
    let mut shared_output = vec![0.0_f32; hidden];
    let mut shared_logit = [0.0_f32; 1];
    for token in 0..tokens {
        let row = &input.values()[token * hidden..(token + 1) * hidden];
        linear_bf16(&experts.shared_gate, &mut shared_gate, row);
        linear_bf16(&experts.shared_up, &mut shared_up, row);
        for (gate, up) in shared_gate.iter_mut().zip(shared_up.iter()) {
            *gate = bf16_round(bf16_round(silu_f32(*gate)) * up);
        }
        linear_bf16(&experts.shared_down, &mut shared_output, &shared_gate);
        linear_bf16(&experts.shared_router, &mut shared_logit, row);
        let shared_scale = bf16_round(sigmoid_f32(shared_logit[0]));
        for index in 0..hidden {
            output_values.push(bf16_round(
                expert_outputs[token * hidden + index]
                    + bf16_round(shared_scale * shared_output[index]),
            ));
        }
    }
    if !finite(&output_values) {
        return Err(MoeError::NonFinite);
    }
    Activations::new(tokens, hidden, output_values).map_err(|_| MoeError::InvalidDimensions)
}

/// Run the MoE block over token activations.
pub fn moe(input: &Activations, experts: &Experts) -> Result<Activations, MoeError> {
    moe_inner(input, experts, None)
}

/// Run MoE while recording which experts were loaded and how often.
pub fn moe_traced(
    input: &Activations,
    experts: &Experts,
) -> Result<(Activations, MoeTrace), MoeError> {
    let mut trace = MoeTrace {
        active_experts: Vec::new(),
        gate_up_loads: 0,
        down_loads: 0,
    };
    let output = moe_inner(input, experts, Some(&mut trace))?;
    Ok((output, trace))
}
