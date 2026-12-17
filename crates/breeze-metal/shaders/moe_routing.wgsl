struct MoeParams {
    tokens: u32,
    experts: u32,
    top_k: u32,
    normalize_topk: u32,
}

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> selected_experts: array<u32>;
@group(0) @binding(2) var<storage, read_write> selected_weights: array<f32>;
@group(0) @binding(3) var<uniform> params: MoeParams;

var<workgroup> probabilities: array<f32, 256>;
var<workgroup> used: array<u32, 256>;

fn round_bf16(input: f32) -> f32 {
    let bits = bitcast<u32>(input);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if ((bits & 0x007fffffu) != 0u) {
            return bitcast<f32>((bits & 0x80000000u) | 0x7fc00000u);
        }
        return input;
    }
    let lsb = (bits >> 16u) & 1u;
    let rounded = bits + 0x7fffu + lsb;
    return bitcast<f32>(rounded & 0xffff0000u);
}

@compute @workgroup_size(64)
fn moe_topk(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let lane = local.x;
    if (params.tokens == 0u
        || params.experts == 0u
        || params.experts > 256u
        || params.top_k == 0u
        || params.top_k > 8u
        || params.top_k > params.experts)
    {
        if (workgroup.x == 0u) {
            var index = lane;
            loop {
                if (index >= arrayLength(&selected_experts)) {
                    break;
                }
                selected_experts[index] = 0u;
                index = index + 64u;
            }
            index = lane;
            loop {
                if (index >= arrayLength(&selected_weights)) {
                    break;
                }
                selected_weights[index] = 0.0;
                index = index + 64u;
            }
        }
        return;
    }
    let token = workgroup.x;
    if (token >= params.tokens) {
        return;
    }
    if (lane != 0u) {
        return;
    }
    let experts = params.experts;
    let base = token * experts;
    var maximum = -3.4028235e38;
    var expert = 0u;
    loop {
        if (expert >= experts) {
            break;
        }
        let index = base + expert;
        if (index < arrayLength(&logits) && logits[index] > maximum) {
            maximum = logits[index];
        }
        expert = expert + 1u;
    }
    var total = 0.0;
    expert = 0u;
    loop {
        if (expert >= experts) {
            break;
        }
        let index = base + expert;
        if (index < arrayLength(&logits)) {
            total = total + exp(logits[index] - maximum);
        }
        expert = expert + 1u;
    }
    if (!(total > 0.0)) {
        var rank = 0u;
        loop {
            if (rank >= params.top_k) {
                break;
            }
            let output_index = token * params.top_k + rank;
            if (output_index < arrayLength(&selected_experts)) {
                selected_experts[output_index] = 0u;
            }
            if (output_index < arrayLength(&selected_weights)) {
                selected_weights[output_index] = 0.0;
            }
            rank = rank + 1u;
        }
        return;
    }
    expert = 0u;
    loop {
        if (expert >= experts) {
            break;
        }
        let index = base + expert;
        if (index < arrayLength(&logits)) {
            probabilities[expert] = exp(logits[index] - maximum) / total;
        } else {
            probabilities[expert] = 0.0;
        }
        used[expert] = 0u;
        expert = expert + 1u;
    }
    var chosen: array<u32, 8>;
    var rank = 0u;
    loop {
        if (rank >= params.top_k) {
            break;
        }
        var best_index = 0u;
        var best_probability = -1.0;
        var found = 0u;
        expert = 0u;
        loop {
            if (expert >= experts) {
                break;
            }
            let probability = probabilities[expert];
            if (used[expert] == 0u
                && (found == 0u || probability > best_probability))
            {
                best_index = expert;
                best_probability = probability;
                found = 1u;
            }
            expert = expert + 1u;
        }
        if (found == 0u) {
            break;
        }
        used[best_index] = 1u;
        chosen[rank] = best_index;
        rank = rank + 1u;
    }
    var normalization = 1.0;
    if (params.normalize_topk != 0u) {
        var sum = 0.0;
        rank = 0u;
        loop {
            if (rank >= params.top_k) {
                break;
            }
            sum = sum + probabilities[chosen[rank]];
            rank = rank + 1u;
        }
        if (sum > 0.0) {
            normalization = sum;
        }
    }
    rank = 0u;
    loop {
        if (rank >= params.top_k) {
            break;
        }
        let expert_index = chosen[rank];
        let output_index = token * params.top_k + rank;
        if (output_index < arrayLength(&selected_experts)) {
            selected_experts[output_index] = expert_index;
        }
        if (output_index < arrayLength(&selected_weights)) {
            selected_weights[output_index] = round_bf16(
                probabilities[expert_index] / normalization,
            );
        }
        rank = rank + 1u;
    }
}
