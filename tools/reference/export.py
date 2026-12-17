#!/usr/bin/env python3
"""Freeze the Qwen4 reference oracle and the tiny deterministic fixture.

The full BF16 oracle requires the pinned 35B checkpoint, a high-memory host and
the independent environment in ``requirements.lock``.  This module always
refuses to substitute synthetic data for full-model evidence: the tiny
four-layer fixture is marked as test-only in every manifest it writes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

FORMAT = "breeze-reference-oracle-v1"
PINNED_REPOSITORY = "Qwen/Qwen4-35B-A3B"
PINNED_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
DEFAULT_SEED = 17
DEFAULT_PROBE_IDS = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
WEIGHT_ALGORITHM = "splitmix64-uniform-bf16-v1"
WEIGHT_SCALE = 0.125
TRACE_ROUND_DIGITS = 9
PINNED_TOKENIZER_ASSETS = {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
}

MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
PRIME_1 = 10007


class FullOracleBlocked(RuntimeError):
    """The pinned full checkpoint cannot be exported in this environment."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(_canonical_json(value))


def _round(value: float, digits: int = TRACE_ROUND_DIGITS) -> float:
    return round(float(value), digits)


def _round_vector(values: list[float]) -> list[float]:
    return [_round(value) for value in values]


def _bf16_bits(value: float) -> int:
    bits = struct.unpack(">I", struct.pack(">f", float(value)))[0]
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
    return (bits >> 16) & 0xFFFF


def _bf16_value(bits: int) -> float:
    return struct.unpack(">f", struct.pack(">I", bits << 16))[0]


def _bf16(value: float) -> float:
    return _bf16_value(_bf16_bits(value))


def _bf16_vector(values: list[float]) -> list[float]:
    return [_bf16(value) for value in values]


def _bf16_sequence(values: list[list[float]]) -> list[list[float]]:
    return [_bf16_vector(row) for row in values]


def _f32(value: float) -> float:
    return struct.unpack(">f", struct.pack(">f", float(value)))[0]


def _f32_vector(values: list[float]) -> list[float]:
    return [_f32(value) for value in values]


def _mix64(value: int) -> int:
    value &= MASK64
    value = ((value ^ (value >> 30)) * SPLITMIX_M1) & MASK64
    value = ((value ^ (value >> 27)) * SPLITMIX_M2) & MASK64
    return (value ^ (value >> 31)) & MASK64


def _splitmix64(value: int) -> int:
    return _mix64((value + SPLITMIX_GAMMA) & MASK64)


class _WeightRng:
    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + SPLITMIX_GAMMA) & MASK64
        return _mix64(self.state)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def _build_layer_multipliers(
    unigram_vocab_size: int,
    ngram_size: int,
    ple_layer_index: int,
    seed: int,
) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + PRIME_1 * ple_layer_index
    multipliers: list[int] = []
    for index in range(ngram_size):
        value = (base_seed + SPLITMIX_GAMMA * (index + 1)) & MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _ple_layout(text: dict[str, Any], ple_layer_index: int) -> dict[str, Any]:
    ngram_size = int(text["ngram_size"])
    heads_per_ngram = int(text["heads_per_ngram"])
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    head_vocab_sizes: list[int] = []
    head_offsets: list[int] = []
    total = 0
    for head_idx in range(ngram_heads):
        global_head_idx = ple_layer_index * ngram_heads + head_idx
        size = _find_nth_prime_after(
            int(text["ngram_vocab_size_base"]) - 1, global_head_idx + 1
        )
        head_vocab_sizes.append(size)
        head_offsets.append(total)
        total += size
    divisor = int(text["make_ngram_vocab_size_divisible_by"])
    padded = math.ceil(total / divisor) * divisor
    return {
        "ple_layer_index": ple_layer_index,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ngram_heads": ngram_heads,
        "head_vocab_sizes": head_vocab_sizes,
        "head_offsets": head_offsets,
        "total_vocab_size": total,
        "padded_vocab_size": padded,
        "multipliers": _build_layer_multipliers(
            int(text["vocab_size"]),
            ngram_size,
            ple_layer_index,
            int(text.get("seed", 1234)),
        ),
    }


def _normalize_layer_types(text: dict[str, Any]) -> list[str]:
    layer_types = [
        "indexed_attention" if layer == "full_attention" else layer
        for layer in text["layer_types"]
    ]
    if len(layer_types) != int(text["num_hidden_layers"]):
        raise ValueError("layer_types must match num_hidden_layers")
    unsupported = sorted(
        set(layer_types) - {"linear_attention", "indexed_attention"}
    )
    if unsupported:
        raise ValueError(f"unsupported layer types: {unsupported}")
    return layer_types


def _rotary_dim(text: dict[str, Any]) -> int:
    rope = text.get("rope_parameters") or {}
    partial = float(
        rope.get(
            "partial_rotary_factor",
            text.get("partial_rotary_factor", 1.0),
        )
    )
    return int(int(text["head_dim"]) * partial)


def _validate_config(config: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    if config.get("model_type") != "qwen4_moe":
        raise ValueError("outer model_type must be qwen4_moe")
    if not config.get("architectures"):
        raise ValueError("outer architectures must be present")
    if "text_config" not in config:
        raise ValueError("outer config must contain text_config")
    text = config["text_config"]
    if text.get("model_type") != "qwen4_moe_text":
        raise ValueError("text_config.model_type must be qwen4_moe_text")
    if text.get("dtype") != "bfloat16":
        raise ValueError("the reference fixture requires bfloat16 weights")
    if text.get("tie_word_embeddings", False):
        raise ValueError("the reference fixture requires an untied LM head")
    layer_types = _normalize_layer_types(text)
    for key in (
        "hidden_size",
        "vocab_size",
        "head_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "hc_count",
        "hc_lowrank",
        "num_hidden_layers",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "ngram_size",
        "heads_per_ngram",
        "ple_embed_dim",
        "ple_conv_kernel_size",
        "make_ngram_vocab_size_divisible_by",
    ):
        if int(text[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    if int(text["ngram_size"]) < 2:
        raise ValueError("ngram_size must be at least two")
    if int(text["hc_count"]) <= 1:
        raise ValueError("hc_count must be greater than one")
    if int(text["num_experts"]) <= 0:
        raise ValueError("num_experts must be positive")
    if not 0 < int(text["num_experts_per_tok"]) <= int(text["num_experts"]):
        raise ValueError("num_experts_per_tok is outside the expert range")
    if int(text["num_attention_heads"]) % int(text["num_key_value_heads"]) != 0:
        raise ValueError("attention heads must divide by KV heads")
    if int(text["linear_num_value_heads"]) % int(text["linear_num_key_heads"]) != 0:
        raise ValueError("GDN value heads must divide by key heads")
    ratio = int(text["indexer_compress_ratio"])
    for key in (
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
    ):
        if int(text[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    if int(text["indexer_budget"]) % ratio != 0:
        raise ValueError("indexer_budget must be divisible by compress ratio")
    if int(text["indexer_kv_heads"]) != 1:
        raise ValueError("Qwen4 QSA requires indexer_kv_heads == 1")
    output_gate = str(text.get("output_gate_type") or text.get("hidden_act"))
    if output_gate not in {"sigmoid", "silu"}:
        raise ValueError(f"unsupported output gate activation {output_gate}")
    rotary_dim = _rotary_dim(text)
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError("rotary width must be a positive even integer")
    if rotary_dim > int(text["indexer_head_dim"]):
        raise ValueError("attention rotary dim exceeds indexer head dim")
    if rotary_dim > int(text["head_dim"]):
        raise ValueError("attention rotary dim exceeds the attention head dim")
    ngram_heads = (int(text["ngram_size"]) - 1) * int(text["heads_per_ngram"])
    if ngram_heads <= 0 or int(text["ple_embed_dim"]) % ngram_heads != 0:
        raise ValueError("PLE embedding width must divide the n-gram heads")
    ple_layers = sorted(
        {int(layer) for layer in (text.get("ple_layer_ids") or [])}
    )
    text["ple_layer_ids"] = ple_layers
    for layer_id in ple_layers:
        if layer_id < 1 or layer_id > len(layer_types):
            raise ValueError("PLE layer id is outside the layer schedule")
        if layer_types[layer_id - 1] != "linear_attention":
            raise ValueError("PLE is only supported on linear attention layers")
    if text.get("eos_token_id") is None:
        raise ValueError("eos_token_id is required")
    return text, layer_types


def _constant_override(name: str) -> float | None:
    if name.endswith(".linear_attn.norm.weight"):
        return 1.0
    if name.endswith(".dt_bias"):
        return 1.0
    if (
        name.endswith(".hc_norm.weight")
        or name.endswith(".q_norm.weight")
        or name.endswith(".k_norm.weight")
        or name.endswith(".q_layernorm.weight")
        or name.endswith(".k_layernorm.weight")
        or name.endswith(".norm_key.weight")
        or name.endswith(".norm_query.weight")
        or name.endswith(".norm_conv.weight")
    ):
        return 0.0
    return None


def _build_tensor_specs(
    text: dict[str, Any], layer_types: list[str]
) -> dict[str, tuple[int, ...]]:
    hidden = int(text["hidden_size"])
    vocab = int(text["vocab_size"])
    hc_count = int(text["hc_count"])
    hc_hidden = hidden * hc_count
    hc_lowrank = int(text["hc_lowrank"])
    experts = int(text["num_experts"])
    moe_intermediate = int(text["moe_intermediate_size"])
    shared_intermediate = int(text["shared_expert_intermediate_size"])
    head_dim = int(text["head_dim"])
    num_heads = int(text["num_attention_heads"])
    num_kv_heads = int(text["num_key_value_heads"])
    linear_key_heads = int(text["linear_num_key_heads"])
    linear_value_heads = int(text["linear_num_value_heads"])
    linear_key_dim = int(text["linear_key_head_dim"])
    linear_value_dim = int(text["linear_value_head_dim"])
    linear_conv_kernel = int(text["linear_conv_kernel_dim"])
    key_dim = linear_key_heads * linear_key_dim
    value_dim = linear_value_heads * linear_value_dim
    conv_dim = key_dim * 2 + value_dim
    indexer_heads = int(text["indexer_n_heads"])
    indexer_dim = int(text["indexer_head_dim"])
    ple_layer_indices = [int(layer) - 1 for layer in text.get("ple_layer_ids", [])]
    ple_layouts = [
        _ple_layout(text, index) for index in range(len(ple_layer_indices))
    ]
    ple_by_layer = {
        layer_index: layout
        for layer_index, layout in zip(ple_layer_indices, ple_layouts)
    }

    specs: dict[str, tuple[int, ...]] = {}

    def add(name: str, shape: tuple[int, ...]) -> None:
        if name in specs:
            raise ValueError(f"duplicate logical tensor {name}")
        specs[name] = shape

    add("model.embed_tokens.weight", (vocab, hidden))
    add("lm_head.weight", (vocab, hidden))
    add("model.hyper_connection_mixer.hc_norm.weight", (hc_hidden,))
    add(
        "model.hyper_connection_mixer.input_mix_weight_down.weight",
        (hc_lowrank, hc_hidden),
    )
    add(
        "model.hyper_connection_mixer.input_mix_weight_up.weight",
        (hc_hidden, hc_lowrank),
    )

    for layer_idx, layer_type in enumerate(layer_types):
        prefix = f"model.layers.{layer_idx}"
        for mixer in ("attn_hyper_connection", "mlp_hyper_connection"):
            add(f"{prefix}.{mixer}.hc_norm.weight", (hc_hidden,))
            add(
                f"{prefix}.{mixer}.input_mix_weight_down.weight",
                (hc_lowrank, hc_hidden),
            )
            add(
                f"{prefix}.{mixer}.input_mix_weight_up.weight",
                (hc_hidden, hc_lowrank),
            )
            add(
                f"{prefix}.{mixer}.block_inject_weight.weight",
                (hc_count, hc_hidden),
            )

        if layer_type == "linear_attention":
            add(
                f"{prefix}.linear_attn.in_proj_qkv.weight",
                (conv_dim, hidden),
            )
            add(f"{prefix}.linear_attn.in_proj_z.weight", (value_dim, hidden))
            add(
                f"{prefix}.linear_attn.in_proj_b.weight",
                (linear_value_heads, hidden),
            )
            add(
                f"{prefix}.linear_attn.in_proj_a.weight",
                (linear_value_heads, hidden),
            )
            add(
                f"{prefix}.linear_attn.conv1d.weight",
                (conv_dim, 1, linear_conv_kernel),
            )
            add(f"{prefix}.linear_attn.A_log", (linear_value_heads,))
            add(f"{prefix}.linear_attn.dt_bias", (linear_value_heads,))
            add(f"{prefix}.linear_attn.norm.weight", (linear_value_dim,))
            add(f"{prefix}.linear_attn.out_proj.weight", (hidden, value_dim))
        else:
            add(
                f"{prefix}.self_attn.q_proj.weight",
                (num_heads * head_dim * 2, hidden),
            )
            add(
                f"{prefix}.self_attn.k_proj.weight",
                (num_kv_heads * head_dim, hidden),
            )
            add(
                f"{prefix}.self_attn.v_proj.weight",
                (num_kv_heads * head_dim, hidden),
            )
            add(
                f"{prefix}.self_attn.o_proj.weight",
                (hidden, num_heads * head_dim),
            )
            add(f"{prefix}.self_attn.q_norm.weight", (head_dim,))
            add(f"{prefix}.self_attn.k_norm.weight", (head_dim,))
            add(
                f"{prefix}.self_attn.indexer.index_qk_proj.weight",
                ((indexer_heads + 1) * indexer_dim, hidden),
            )
            add(
                f"{prefix}.self_attn.indexer.q_layernorm.weight",
                (indexer_dim,),
            )
            add(
                f"{prefix}.self_attn.indexer.k_layernorm.weight",
                (indexer_dim,),
            )

        add(f"{prefix}.mlp.gate.weight", (experts, hidden))
        add(
            f"{prefix}.mlp.experts.gate_up_proj",
            (experts, 2 * moe_intermediate, hidden),
        )
        add(
            f"{prefix}.mlp.experts.down_proj",
            (experts, hidden, moe_intermediate),
        )
        add(
            f"{prefix}.mlp.shared_expert.gate_proj.weight",
            (shared_intermediate, hidden),
        )
        add(
            f"{prefix}.mlp.shared_expert.up_proj.weight",
            (shared_intermediate, hidden),
        )
        add(
            f"{prefix}.mlp.shared_expert.down_proj.weight",
            (hidden, shared_intermediate),
        )
        add(f"{prefix}.mlp.shared_expert_gate.weight", (1, hidden))

        if layer_idx in ple_by_layer:
            layout = ple_by_layer[layer_idx]
            ngram_heads = layout["ngram_heads"]
            ple_embed_dim = int(text["ple_embed_dim"])
            ple_head_dim = ple_embed_dim // ngram_heads
            add(
                f"{prefix}.ple.ple_embedding.ngram_embedding.weight",
                (layout["padded_vocab_size"], ple_head_dim),
            )
            add(
                f"{prefix}.ple.key_proj.weight",
                (hc_hidden, ple_embed_dim),
            )
            add(
                f"{prefix}.ple.value_proj.weight",
                (hidden, ple_embed_dim),
            )
            for norm_name in ("norm_key", "norm_query", "norm_conv"):
                add(f"{prefix}.ple.{norm_name}.weight", (hc_hidden,))
            add(
                f"{prefix}.ple.conv1d.weight",
                (hc_hidden, 1, int(text["ple_conv_kernel_size"])),
            )

    return specs


def _generate_weights(
    specs: dict[str, tuple[int, ...]], seed: int
) -> tuple[dict[str, list[float]], list[dict[str, Any]], int]:
    rng = _WeightRng(seed)
    weights: dict[str, list[float]] = {}
    descriptors: list[dict[str, Any]] = []
    parameters = 0
    for name, shape in sorted(specs.items()):
        count = math.prod(shape)
        raw_bits = bytearray()
        for _ in range(count):
            value = ((rng.next_u64() >> 40) / float(1 << 24) * 2.0 - 1.0) * WEIGHT_SCALE
            raw_bits.extend(struct.pack("<H", _bf16_bits(value)))
        override = _constant_override(name)
        if override is not None:
            constant_bits = _bf16_bits(override)
            raw_bits = bytearray(struct.pack("<H", constant_bits) * count)
            values = [_bf16_value(constant_bits)] * count
        else:
            values = [
                _bf16_value(struct.unpack_from("<H", raw_bits, index * 2)[0])
                for index in range(count)
            ]
        weights[name] = values
        descriptors.append(
            {
                "name": name,
                "shape": list(shape),
                "dtype": "bfloat16",
                "sha256": _sha256_bytes(bytes(raw_bits)),
            }
        )
        parameters += count
    return weights, descriptors, parameters


def _linear_vec(
    x: list[float], weight: list[float], out_features: int, in_features: int
) -> list[float]:
    result = [0.0] * out_features
    for out_index in range(out_features):
        base = out_index * in_features
        total = 0.0
        for in_index in range(in_features):
            total = _f32(total + _f32(weight[base + in_index] * x[in_index]))
        result[out_index] = _bf16(total)
    return _bf16_vector(result)


def _linear_seq(
    xs: list[list[float]],
    weight: list[float],
    out_features: int,
    in_features: int,
) -> list[list[float]]:
    return [
        _linear_vec(x, weight, out_features, in_features)
        for x in xs
    ]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = _f32(math.exp(_f32(-x)))
        return _f32(1.0 / _f32(1.0 + z))
    z = _f32(math.exp(_f32(x)))
    return _f32(z / _f32(1.0 + z))


def _silu(x: float) -> float:
    return _f32(x * _sigmoid(x))


def _softplus(x: float) -> float:
    if x > 0.0:
        return _f32(x + _f32(math.log1p(_f32(math.exp(_f32(-x))))))
    return _f32(math.log1p(_f32(math.exp(_f32(x)))))


def _softmax(values: list[float]) -> list[float]:
    maximum = max(values)
    exponentials = [
        _f32(math.exp(_f32(value - maximum))) for value in values
    ]
    total = 0.0
    for value in exponentials:
        total = _f32(total + value)
    return [_f32(value / total) for value in exponentials]


def _rms_norm(
    x: list[float],
    weight: list[float],
    eps: float,
    groups: int = 1,
    one_plus_weight: bool = True,
) -> list[float]:
    if len(x) % groups != 0:
        raise ValueError("RMSNorm input length must divide by groups")
    group_size = len(x) // groups
    result = [0.0] * len(x)
    for group in range(groups):
        start = group * group_size
        variance = 0.0
        for index in range(group_size):
            value = x[start + index]
            variance = _f32(variance + _f32(value * value))
        variance = _f32(variance / group_size)
        inverse = _f32(1.0 / math.sqrt(_f32(variance + eps)))
        for index in range(group_size):
            position = start + index
            scale = 1.0 + weight[position] if one_plus_weight else weight[position]
            result[position] = _bf16(
                _f32(_f32(x[position] * inverse) * scale)
            )
    return _bf16_vector(result)


def _gated_rms_norm(
    x: list[float],
    gate: list[float],
    weight: list[float],
    eps: float,
    activation: str,
) -> list[float]:
    variance = 0.0
    for value in x:
        variance = _f32(variance + _f32(value * value))
    variance = _f32(variance / len(x))
    inverse = _f32(1.0 / math.sqrt(_f32(variance + eps)))
    if activation == "sigmoid":
        gated = [_sigmoid(value) for value in gate]
    elif activation == "silu":
        gated = [_silu(value) for value in gate]
    else:
        raise ValueError(f"unsupported output gate activation {activation}")
    result = []
    for index in range(len(x)):
        normalized = _bf16(_f32(x[index] * inverse))
        weighted = _bf16(_f32(normalized * weight[index]))
        result.append(_bf16(_f32(weighted * gated[index])))
    return result


def _conv1d(
    inputs: list[list[float]],
    weight: list[float],
    channels: int,
    kernel: int,
    dilation: int,
    activation: str | None,
) -> list[list[float]]:
    sequence_length = len(inputs)
    outputs: list[list[float]] = []
    for position in range(sequence_length):
        row = [0.0] * channels
        for channel in range(channels):
            total = 0.0
            for lag in range(kernel):
                source = position - lag * dilation
                if source < 0:
                    continue
                coefficient = weight[channel * kernel + (kernel - 1 - lag)]
                total = _f32(
                    total + _f32(coefficient * inputs[source][channel])
                )
            if activation == "silu":
                total = _silu(_bf16(total))
            row[channel] = _bf16(total)
        outputs.append(row)
    return outputs


def _shift_right_ignore_eos(token_ids: list[int], shift: int, eos: int) -> list[int]:
    positions = list(range(len(token_ids)))
    eos_positions = [
        position if token == eos else -1
        for position, token in zip(positions, token_ids)
    ]
    previous_eos_inclusive: list[int] = []
    current = -1
    for position in eos_positions:
        if position > current:
            current = position
        previous_eos_inclusive.append(current)
    previous_eos = [-1] + previous_eos_inclusive[:-1]
    segment_starts = [position + 1 for position in previous_eos]
    shifted: list[int] = []
    for position in positions:
        source = position - shift
        valid = (
            position - segment_starts[position] >= shift and source >= 0
        )
        shifted.append(token_ids[source] if valid else eos)
    return shifted


def _rope_cos_sin(
    position: int, rotary_dim: int, theta: float
) -> tuple[list[float], list[float]]:
    inverse_frequencies = [
        _f32(1.0 / (theta ** (index / rotary_dim)))
        for index in range(0, rotary_dim, 2)
    ]
    frequencies = [
        _f32(position * frequency) for frequency in inverse_frequencies
    ]
    cosines = [_f32(math.cos(frequency)) for frequency in frequencies]
    sines = [_f32(math.sin(frequency)) for frequency in frequencies]
    return (
        _bf16_vector(cosines + cosines),
        _bf16_vector(sines + sines),
    )


def _apply_rope(
    vector: list[float], cosines: list[float], sines: list[float]
) -> list[float]:
    rotary_dim = len(cosines)
    half = rotary_dim // 2
    result = list(vector)
    for index in range(rotary_dim):
        source = index if index < half else index - half
        rotated = -vector[source + half] if index < half else vector[source]
        result[index] = _bf16(
            _f32(
                _bf16(vector[index] * cosines[index])
                + _bf16(rotated * sines[index])
            )
        )
    return _bf16_vector(result)


class TinyModel:
    def __init__(
        self,
        text: dict[str, Any],
        layer_types: list[str],
        seed: int,
    ) -> None:
        self.text = text
        self.layer_types = layer_types
        self.seed = seed
        self.hidden = int(text["hidden_size"])
        self.vocab = int(text["vocab_size"])
        self.hc_count = int(text["hc_count"])
        self.hc_hidden = self.hidden * self.hc_count
        self.hc_lowrank = int(text["hc_lowrank"])
        self.eps = float(text["rms_norm_eps"])
        self.head_dim = int(text["head_dim"])
        self.num_heads = int(text["num_attention_heads"])
        self.num_kv_heads = int(text["num_key_value_heads"])
        self.linear_key_heads = int(text["linear_num_key_heads"])
        self.linear_value_heads = int(text["linear_num_value_heads"])
        self.linear_key_dim = int(text["linear_key_head_dim"])
        self.linear_value_dim = int(text["linear_value_head_dim"])
        self.linear_conv_kernel = int(text["linear_conv_kernel_dim"])
        self.key_dim = self.linear_key_heads * self.linear_key_dim
        self.value_dim = self.linear_value_heads * self.linear_value_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.experts = int(text["num_experts"])
        self.top_k = int(text["num_experts_per_tok"])
        self.moe_intermediate = int(text["moe_intermediate_size"])
        self.shared_intermediate = int(text["shared_expert_intermediate_size"])
        self.norm_topk = bool(text.get("norm_topk_prob", True))
        self.output_gate_activation = str(
            text.get("output_gate_type") or text.get("hidden_act")
        )
        self.indexer_heads = int(text["indexer_n_heads"])
        self.indexer_dim = int(text["indexer_head_dim"])
        self.indexer_budget = int(text["indexer_budget"])
        self.compress_ratio = int(text["indexer_compress_ratio"])
        self.layer_count = int(text["num_hidden_layers"])
        self.ple_layer_indices = [
            int(layer) - 1 for layer in text.get("ple_layer_ids", [])
        ]
        self.ple_layouts = [
            _ple_layout(text, index)
            for index in range(len(self.ple_layer_indices))
        ]
        self.ple_by_layer = {
            layer_index: layout
            for layer_index, layout in zip(
                self.ple_layer_indices, self.ple_layouts
            )
        }
        rope = text.get("rope_parameters") or {}
        self.rope_theta = float(rope.get("rope_theta", 10000000))
        self.rotary_dim = _rotary_dim(text)
        self.specs = _build_tensor_specs(text, layer_types)
        self.weights, self.tensor_descriptors, self.parameter_count = (
            _generate_weights(self.specs, seed)
        )
        self.eos = self._eos_id(text)

    @staticmethod
    def _eos_id(text: dict[str, Any]) -> int:
        eos = text["eos_token_id"]
        if isinstance(eos, list):
            if not eos:
                raise ValueError("eos_token_id list is empty")
            return int(eos[0])
        return int(eos)

    def w(self, name: str) -> list[float]:
        return self.weights[name]

    def gated_residual(
        self, hidden: list[list[float]], prefix: str, combine: bool
    ) -> tuple[
        list[list[float]],
        list[list[float]] | None,
        list[list[float]] | None,
    ]:
        norm_weight = self.w(f"{prefix}.hc_norm.weight")
        down_weight = self.w(f"{prefix}.input_mix_weight_down.weight")
        up_weight = self.w(f"{prefix}.input_mix_weight_up.weight")
        inject_weight = (
            self.w(f"{prefix}.block_inject_weight.weight")
            if combine
            else None
        )
        mixed: list[list[float]] = []
        injections: list[list[float]] = []
        for token_hidden in hidden:
            normed = _rms_norm(
                token_hidden,
                norm_weight,
                self.eps,
                groups=self.hc_count,
                one_plus_weight=True,
            )
            down = _linear_vec(
                normed,
                down_weight,
                self.hc_lowrank,
                self.hc_hidden,
            )
            down = [
                _bf16(_silu(_bf16(value / self.hc_count)))
                for value in down
            ]
            up = _linear_vec(
                down,
                up_weight,
                self.hc_hidden,
                self.hc_lowrank,
            )
            weights = [_bf16(_sigmoid(value)) for value in up]
            mean = [0.0] * self.hidden
            for stream in range(self.hc_count):
                for index in range(self.hidden):
                    position = stream * self.hidden + index
                    mean[index] = _f32(
                        mean[index]
                        + _bf16(_f32(weights[position] * normed[position]))
                    )
            mixed.append(
                [_bf16(_f32(value / self.hc_count)) for value in mean]
            )
            if combine:
                raw_injection = _linear_vec(
                    normed,
                    inject_weight,
                    self.hc_count,
                    self.hc_hidden,
                )
                injections.append(
                    [
                        _bf16(
                            2.0
                            * _bf16(
                                _sigmoid(_bf16(value / self.hc_count))
                            )
                        )
                        for value in raw_injection
                    ]
                )
        if combine:
            return mixed, hidden, injections
        return mixed, None, None

    def ple_forward(
        self,
        hidden: list[list[float]],
        ids: list[int],
        layer_index: int,
        layout: dict[str, Any],
    ) -> tuple[
        list[list[float]],
        list[list[int]],
        dict[str, Any],
    ]:
        prefix = f"model.layers.{layer_index}.ple"
        ngram_size = layout["ngram_size"]
        heads_per_ngram = layout["heads_per_ngram"]
        ngram_heads = layout["ngram_heads"]
        ple_embed_dim = int(self.text["ple_embed_dim"])
        ple_head_dim = ple_embed_dim // ngram_heads
        context_len = ngram_size - 1
        history = [self.eos] * context_len + ids
        shifted = [
            _shift_right_ignore_eos(history, shift, self.eos)
            for shift in range(ngram_size)
        ]
        embedding_table = self.w(
            f"{prefix}.ple_embedding.ngram_embedding.weight"
        )
        multipliers = layout["multipliers"]
        embeddings: list[list[float]] = []
        rows_per_token: list[list[int]] = []
        for token_index in range(len(ids)):
            position = token_index + context_len
            embedding: list[float] = []
            rows: list[int] = []
            for ngram in range(2, ngram_size + 1):
                mixed = shifted[0][position] * multipliers[0]
                for order in range(1, ngram):
                    mixed ^= shifted[order][position] * multipliers[order]
                start = (ngram - 2) * heads_per_ngram
                for head_offset in range(heads_per_ngram):
                    head_index = start + head_offset
                    size = layout["head_vocab_sizes"][head_index]
                    offset = layout["head_offsets"][head_index]
                    row = offset + (mixed % size)
                    rows.append(row)
                    embedding.extend(
                        embedding_table[
                            row * ple_head_dim : (row + 1) * ple_head_dim
                        ]
                    )
            embeddings.append(embedding)
            rows_per_token.append(rows)

        keys = _linear_seq(
            embeddings,
            self.w(f"{prefix}.key_proj.weight"),
            self.hc_hidden,
            ple_embed_dim,
        )
        values = _linear_seq(
            embeddings,
            self.w(f"{prefix}.value_proj.weight"),
            self.hidden,
            ple_embed_dim,
        )
        norm_key_weight = self.w(f"{prefix}.norm_key.weight")
        norm_query_weight = self.w(f"{prefix}.norm_query.weight")
        norm_conv_weight = self.w(f"{prefix}.norm_conv.weight")
        gated_values: list[list[float]] = []
        normalized_gated: list[list[float]] = []
        for token_index in range(len(ids)):
            key_normed = _rms_norm(
                keys[token_index],
                norm_key_weight,
                self.eps,
                groups=self.hc_count,
                one_plus_weight=True,
            )
            query_normed = _rms_norm(
                hidden[token_index],
                norm_query_weight,
                self.eps,
                groups=self.hc_count,
                one_plus_weight=True,
            )
            gated = [0.0] * self.hc_hidden
            for stream in range(self.hc_count):
                dot = 0.0
                for index in range(self.hidden):
                    offset = stream * self.hidden + index
                    dot = _f32(
                        dot
                        + _bf16(
                            _f32(key_normed[offset] * query_normed[offset])
                        )
                    )
                dot = _bf16(_f32(dot / math.sqrt(self.hidden)))
                if dot == 0.0:
                    sign = 0.0
                else:
                    sign = 1.0 if dot > 0.0 else -1.0
                gate = _bf16(
                    _f32(
                        math.sqrt(_bf16(max(abs(dot), 1e-6))) * sign
                    )
                )
                scale = _bf16(_sigmoid(gate))
                for index in range(self.hidden):
                    gated[stream * self.hidden + index] = _bf16(
                        _f32(scale * values[token_index][index])
                    )
            gated_values.append(gated)
            normalized_gated.append(
                _rms_norm(
                    gated,
                    norm_conv_weight,
                    self.eps,
                    groups=self.hc_count,
                    one_plus_weight=True,
                )
            )

        convolved = _conv1d(
            normalized_gated,
            self.w(f"{prefix}.conv1d.weight"),
            self.hc_hidden,
            int(self.text["ple_conv_kernel_size"]),
            ngram_size,
            "silu",
        )
        output: list[list[float]] = []
        for token_index in range(len(ids)):
            ple_output = [
                _bf16(
                    gated_values[token_index][index]
                    + convolved[token_index][index]
                )
                for index in range(self.hc_hidden)
            ]
            output.append(
                [
                    _bf16(hidden[token_index][index] + ple_output[index])
                    for index in range(self.hc_hidden)
                ]
            )
        conv_kernel = int(self.text["ple_conv_kernel_size"])
        conv_state_length = (conv_kernel - 1) * ngram_size
        padding_rows = max(0, conv_state_length - len(normalized_gated))
        tail_rows = (
            normalized_gated[-conv_state_length:]
            if conv_state_length > 0
            else []
        )
        conv_buffer = [
            [0.0] * self.hc_hidden for _ in range(padding_rows)
        ] + [list(row) for row in tail_rows]
        boundary = {
            "layer_id": layer_index + 1,
            "history_length": context_len,
            "history": list(ids[-context_len:])
            if len(ids) >= context_len
            else [self.eos] * (context_len - len(ids)) + list(ids),
            "conv_shape": [conv_state_length, self.hc_hidden],
            "conv_buffer": [
                _round_vector(row) for row in conv_buffer
            ],
        }
        return output, rows_per_token, boundary

    def gdn_forward(
        self, hidden: list[list[float]], layer_index: int
    ) -> tuple[
        list[list[float]],
        list[dict[str, Any]],
        list[list[float]],
    ]:
        prefix = f"model.layers.{layer_index}.linear_attn"
        mixed_qkv = _linear_seq(
            hidden,
            self.w(f"{prefix}.in_proj_qkv.weight"),
            self.conv_dim,
            self.hidden,
        )
        z = _linear_seq(
            hidden,
            self.w(f"{prefix}.in_proj_z.weight"),
            self.value_dim,
            self.hidden,
        )
        b = _linear_seq(
            hidden,
            self.w(f"{prefix}.in_proj_b.weight"),
            self.linear_value_heads,
            self.hidden,
        )
        a = _linear_seq(
            hidden,
            self.w(f"{prefix}.in_proj_a.weight"),
            self.linear_value_heads,
            self.hidden,
        )
        convolved = _conv1d(
            mixed_qkv,
            self.w(f"{prefix}.conv1d.weight"),
            self.conv_dim,
            self.linear_conv_kernel,
            1,
            "silu",
        )
        conv_state_length = self.linear_conv_kernel - 1
        if conv_state_length == 0:
            conv_state = []
        elif len(mixed_qkv) >= conv_state_length:
            conv_state = [
                list(row) for row in mixed_qkv[-conv_state_length:]
            ]
        else:
            conv_state = [
                [0.0] * self.conv_dim
                for _ in range(conv_state_length - len(mixed_qkv))
            ] + [list(row) for row in mixed_qkv]
        A_log = self.w(f"{prefix}.A_log")
        dt_bias = self.w(f"{prefix}.dt_bias")
        group_ratio = self.linear_value_heads // self.linear_key_heads
        state = [
            [
                [0.0] * self.linear_value_dim
                for _ in range(self.linear_key_dim)
            ]
            for _ in range(self.linear_value_heads)
        ]
        core_outputs: list[list[float]] = []
        boundaries: list[dict[str, Any]] = []
        q_scale = 1.0 / math.sqrt(self.linear_key_dim)
        for token_index in range(len(hidden)):
            token_qkv = convolved[token_index]
            query_raw = token_qkv[: self.key_dim]
            key_raw = token_qkv[self.key_dim : self.key_dim * 2]
            value_raw = token_qkv[self.key_dim * 2 :]
            query_heads: list[list[float]] = []
            key_heads: list[list[float]] = []
            value_heads: list[list[float]] = []
            for head in range(self.linear_key_heads):
                start = head * self.linear_key_dim
                q_head = query_raw[start : start + self.linear_key_dim]
                k_head = key_raw[start : start + self.linear_key_dim]
                q_sum = 0.0
                k_sum = 0.0
                for value in q_head:
                    q_sum = _f32(q_sum + _f32(value * value))
                for value in k_head:
                    k_sum = _f32(k_sum + _f32(value * value))
                q_norm = math.sqrt(_f32(q_sum + 1e-6))
                k_norm = math.sqrt(_f32(k_sum + 1e-6))
                query_heads.append(
                    [
                        _f32(_f32(value / q_norm) * q_scale)
                        for value in q_head
                    ]
                )
                key_heads.append([_f32(value / k_norm) for value in k_head])
            for head in range(self.linear_value_heads):
                start = head * self.linear_value_dim
                value_heads.append(value_raw[start : start + self.linear_value_dim])
            outputs_for_token = [0.0] * self.value_dim
            for head in range(self.linear_value_heads):
                group = head // group_ratio
                q_head = query_heads[group]
                k_head = key_heads[group]
                v_head = value_heads[head]
                a_value = _f32(a[token_index][head] + dt_bias[head])
                decay = _f32(
                    math.exp(
                        _f32(
                            -_f32(math.exp(A_log[head]))
                            * _softplus(a_value)
                        )
                    )
                )
                beta = _bf16(_sigmoid(b[token_index][head]))
                head_state = state[head]
                for row_index in range(self.linear_key_dim):
                    row = head_state[row_index]
                    for column_index in range(self.linear_value_dim):
                        row[column_index] = _f32(
                            row[column_index] * decay
                        )
                kv_memory = [
                    _f32(
                        sum(
                            _f32(
                                k_head[row_index]
                                * head_state[row_index][column_index]
                            )
                            for row_index in range(self.linear_key_dim)
                        )
                    )
                    for column_index in range(self.linear_value_dim)
                ]
                delta = [
                    _f32(
                        _f32(v_head[column_index] - kv_memory[column_index])
                        * beta
                    )
                    for column_index in range(self.linear_value_dim)
                ]
                for row_index in range(self.linear_key_dim):
                    key_value = k_head[row_index]
                    row = head_state[row_index]
                    for column_index in range(self.linear_value_dim):
                        row[column_index] = _f32(
                            row[column_index]
                            + _f32(key_value * delta[column_index])
                        )
                head_output = [
                    _f32(
                        sum(
                            _f32(
                                q_head[row_index]
                                * head_state[row_index][column_index]
                            )
                            for row_index in range(self.linear_key_dim)
                        )
                    )
                    for column_index in range(self.linear_value_dim)
                ]
                start = head * self.linear_value_dim
                outputs_for_token[start : start + self.linear_value_dim] = head_output
            core_outputs.append(_bf16_vector(outputs_for_token))
            flat_state: list[float] = []
            for head_index in range(self.linear_value_heads):
                for row in state[head_index]:
                    flat_state.extend(_round_vector(row))
            boundaries.append(
                {
                    "position": token_index,
                    "shape": [
                        self.linear_value_heads,
                        self.linear_key_dim,
                        self.linear_value_dim,
                    ],
                    "state": flat_state,
                }
            )

        norm_weight = self.w(f"{prefix}.norm.weight")
        normalized: list[float] = []
        for token_index in range(len(hidden)):
            for head in range(self.linear_value_heads):
                start = head * self.linear_value_dim
                x = core_outputs[token_index][
                    start : start + self.linear_value_dim
                ]
                gate = z[token_index][start : start + self.linear_value_dim]
                normalized.extend(
                    _gated_rms_norm(
                        x,
                        gate,
                        norm_weight,
                        self.eps,
                        self.output_gate_activation,
                    )
                )
        projected = _linear_seq(
            [
                normalized[index * self.value_dim : (index + 1) * self.value_dim]
                for index in range(len(hidden))
            ],
            self.w(f"{prefix}.out_proj.weight"),
            self.hidden,
            self.value_dim,
        )
        return projected, boundaries, conv_state

    def qsa_forward(
        self, hidden: list[list[float]], layer_index: int
    ) -> tuple[list[list[float]], list[dict[str, Any]]]:
        prefix = f"model.layers.{layer_index}.self_attn"
        sequence_length = len(hidden)
        q_proj = _linear_seq(
            hidden,
            self.w(f"{prefix}.q_proj.weight"),
            self.num_heads * self.head_dim * 2,
            self.hidden,
        )
        k_proj = _linear_seq(
            hidden,
            self.w(f"{prefix}.k_proj.weight"),
            self.num_kv_heads * self.head_dim,
            self.hidden,
        )
        v_proj = _linear_seq(
            hidden,
            self.w(f"{prefix}.v_proj.weight"),
            self.num_kv_heads * self.head_dim,
            self.hidden,
        )
        q_norm_weight = self.w(f"{prefix}.q_norm.weight")
        k_norm_weight = self.w(f"{prefix}.k_norm.weight")
        queries: list[list[list[float]]] = []
        gates: list[list[float]] = []
        keys: list[list[list[float]]] = []
        values: list[list[list[float]]] = []
        kv_group_size = self.num_heads // self.num_kv_heads
        cos_sin = [
            _rope_cos_sin(position, self.rotary_dim, self.rope_theta)
            for position in range(sequence_length)
        ]
        for token_index in range(sequence_length):
            q_flat = q_proj[token_index]
            gate_flat = [0.0] * (self.num_heads * self.head_dim)
            token_queries: list[list[float]] = []
            for head in range(self.num_heads):
                start = head * self.head_dim * 2
                q_head = q_flat[start : start + self.head_dim]
                gate_head = q_flat[start + self.head_dim : start + self.head_dim * 2]
                q_head = _rms_norm(
                    q_head, q_norm_weight, self.eps, groups=1, one_plus_weight=True
                )
                cosines, sines = cos_sin[token_index]
                token_queries.append(_apply_rope(q_head, cosines, sines))
                gate_flat[
                    head * self.head_dim : (head + 1) * self.head_dim
                ] = gate_head
            queries.append(token_queries)
            gates.append(gate_flat)
            k_flat = k_proj[token_index]
            cosines, sines = cos_sin[token_index]
            token_keys: list[list[float]] = []
            token_values: list[list[float]] = []
            for kv_head in range(self.num_kv_heads):
                start = kv_head * self.head_dim
                k_head = k_flat[start : start + self.head_dim]
                k_head = _rms_norm(
                    k_head,
                    k_norm_weight,
                    self.eps,
                    groups=1,
                    one_plus_weight=True,
                )
                token_keys.append(_apply_rope(k_head, cosines, sines))
                token_values.append(
                    v_proj[token_index][start : start + self.head_dim]
                )
            keys.append(token_keys)
            values.append(token_values)

        indexer_prefix = f"{prefix}.indexer"
        indexer_proj = _linear_seq(
            hidden,
            self.w(f"{indexer_prefix}.index_qk_proj.weight"),
            (self.indexer_heads + 1) * self.indexer_dim,
            self.hidden,
        )
        indexer_q_weight = self.w(f"{indexer_prefix}.q_layernorm.weight")
        indexer_k_weight = self.w(f"{indexer_prefix}.k_layernorm.weight")
        indexer_queries_all: list[list[list[float]]] = []
        indexer_raw_keys: list[list[float]] = []
        for token_index in range(sequence_length):
            qk = indexer_proj[token_index]
            q_part = qk[: self.indexer_heads * self.indexer_dim]
            k_part = qk[self.indexer_heads * self.indexer_dim :]
            token_indexer_queries: list[list[float]] = []
            cosines, sines = cos_sin[token_index]
            for head in range(self.indexer_heads):
                start = head * self.indexer_dim
                q_head = q_part[start : start + self.indexer_dim]
                q_head = _rms_norm(
                    q_head,
                    indexer_q_weight,
                    self.eps,
                    groups=1,
                    one_plus_weight=True,
                )
                token_indexer_queries.append(
                    _apply_rope(q_head, cosines, sines)
                )
            indexer_queries_all.append(token_indexer_queries)
            indexer_raw_keys.append(k_part)

        group_count = sequence_length // self.compress_ratio
        compressed_keys: list[list[float]] = []
        for group in range(group_count):
            start = group * self.compress_ratio
            mean_key = [
                _bf16(
                    sum(
                        indexer_raw_keys[start + offset][index]
                        for offset in range(self.compress_ratio)
                    )
                    / self.compress_ratio
                )
                for index in range(self.indexer_dim)
            ]
            normed = _rms_norm(
                mean_key,
                indexer_k_weight,
                self.eps,
                groups=1,
                one_plus_weight=True,
            )
            cosines, sines = cos_sin[group * self.compress_ratio]
            compressed_keys.append(_apply_rope(normed, cosines, sines))

        scale = 1.0 / math.sqrt(self.head_dim)
        indexer_scale = 1.0 / math.sqrt(self.indexer_dim)
        group_budget = self.indexer_budget // self.compress_ratio
        attention_groups: list[dict[str, Any]] = []
        outputs: list[list[float]] = []
        for token_index in range(sequence_length):
            visible = token_index + 1
            complete_groups = visible // self.compress_ratio
            scores: list[float] = []
            for group in range(complete_groups):
                score = 0.0
                for head in range(self.indexer_heads):
                    dot = 0.0
                    for index in range(self.indexer_dim):
                        dot = _f32(
                            dot
                            + _f32(
                                indexer_queries_all[token_index][head][index]
                                * compressed_keys[group][index]
                            )
                        )
                    score += max(dot, 0.0)
                scores.append(_f32(score * _f32(indexer_scale)))
            order = sorted(
                range(complete_groups),
                key=lambda group: (-scores[group], group),
            )
            selected_groups = order[: min(group_budget, complete_groups)]
            tail = [
                complete_groups * self.compress_ratio + offset
                for offset in range(self.compress_ratio - 1)
                if complete_groups * self.compress_ratio + offset < visible
            ]
            selected_positions: list[int] = []
            for group in selected_groups:
                for offset in range(self.compress_ratio):
                    selected_positions.append(group * self.compress_ratio + offset)
            selected_positions.extend(tail)
            selected_positions = sorted(set(selected_positions))
            attention_groups.append(
                {
                    "position": token_index,
                    "complete_groups": complete_groups,
                    "selected_groups": selected_groups,
                    "tail": tail,
                    "selected_positions": selected_positions,
                    "group_scores": [_round(score) for score in scores],
                }
            )
            token_output: list[float] = []
            for head in range(self.num_heads):
                kv_head = head // kv_group_size
                logits = [
                    _bf16(
                        _bf16(
                            _f32(
                                sum(
                                    _f32(
                                        queries[token_index][head][index]
                                        * keys[position][kv_head][index]
                                    )
                                    for index in range(self.head_dim)
                                )
                            )
                        )
                        * _f32(scale)
                    )
                    for position in selected_positions
                ]
                probabilities = _bf16_vector(_softmax(logits))
                head_output = [0.0] * self.head_dim
                for probability, position in zip(
                    probabilities, selected_positions
                ):
                    for index in range(self.head_dim):
                        head_output[index] = _f32(
                            head_output[index]
                            + _f32(
                                probability
                                * values[position][kv_head][index]
                            )
                        )
                token_output.extend(_bf16_vector(head_output))
            gated = [
                _bf16(
                    token_output[index]
                    * _bf16(_sigmoid(gates[token_index][index]))
                )
                for index in range(self.num_heads * self.head_dim)
            ]
            outputs.append(
                _linear_vec(
                    gated,
                    self.w(f"{prefix}.o_proj.weight"),
                    self.hidden,
                    self.num_heads * self.head_dim,
                )
            )
        return outputs, attention_groups

    def moe_forward(
        self, hidden: list[list[float]], layer_index: int
    ) -> tuple[list[list[float]], list[dict[str, Any]]]:
        prefix = f"model.layers.{layer_index}.mlp"
        router_weight = self.w(f"{prefix}.gate.weight")
        gate_up = self.w(f"{prefix}.experts.gate_up_proj")
        down = self.w(f"{prefix}.experts.down_proj")
        shared_gate_weight = self.w(f"{prefix}.shared_expert.gate_proj.weight")
        shared_up_weight = self.w(f"{prefix}.shared_expert.up_proj.weight")
        shared_down_weight = self.w(f"{prefix}.shared_expert.down_proj.weight")
        shared_router_weight = self.w(f"{prefix}.shared_expert_gate.weight")
        gate_up_stride = 2 * self.moe_intermediate * self.hidden
        down_stride = self.hidden * self.moe_intermediate
        outputs: list[list[float]] = []
        selections: list[dict[str, Any]] = []
        for token_index, token_hidden in enumerate(hidden):
            router_logits = _linear_vec(
                token_hidden, router_weight, self.experts, self.hidden
            )
            probabilities = _softmax(router_logits)
            order = sorted(
                range(self.experts),
                key=lambda expert: (-probabilities[expert], expert),
            )[: self.top_k]
            top_probabilities = [probabilities[expert] for expert in order]
            if self.norm_topk:
                total = sum(top_probabilities)
                top_probabilities = [
                    probability / total for probability in top_probabilities
                ]
            top_probabilities = [
                _bf16(probability) for probability in top_probabilities
            ]
            expert_output = [0.0] * self.hidden
            contributions = sorted(
                zip(order, top_probabilities),
                key=lambda pair: pair[0],
            )
            for expert, weight in contributions:
                gate_up_expert = gate_up[
                    expert * gate_up_stride : (expert + 1) * gate_up_stride
                ]
                gate_up_values = _linear_vec(
                    token_hidden,
                    gate_up_expert,
                    2 * self.moe_intermediate,
                    self.hidden,
                )
                gate = gate_up_values[: self.moe_intermediate]
                up = gate_up_values[self.moe_intermediate :]
                activated = [
                    _bf16(_bf16(_silu(gate[index])) * up[index])
                    for index in range(self.moe_intermediate)
                ]
                down_expert = down[
                    expert * down_stride : (expert + 1) * down_stride
                ]
                down_values = _linear_vec(
                    activated,
                    down_expert,
                    self.hidden,
                    self.moe_intermediate,
                )
                for index in range(self.hidden):
                    expert_output[index] = _bf16(
                        expert_output[index]
                        + _bf16(weight * down_values[index])
                    )
            shared_gate = _linear_vec(
                token_hidden,
                shared_gate_weight,
                self.shared_intermediate,
                self.hidden,
            )
            shared_up = _linear_vec(
                token_hidden,
                shared_up_weight,
                self.shared_intermediate,
                self.hidden,
            )
            shared_activated = [
                _bf16(_bf16(_silu(shared_gate[index])) * shared_up[index])
                for index in range(self.shared_intermediate)
            ]
            shared_output = _linear_vec(
                shared_activated,
                shared_down_weight,
                self.hidden,
                self.shared_intermediate,
            )
            shared_scale = _bf16(
                _sigmoid(
                    _linear_vec(
                        token_hidden,
                        shared_router_weight,
                        1,
                        self.hidden,
                    )[0]
                )
            )
            outputs.append(
                [
                    _bf16(
                        expert_output[index]
                        + _bf16(shared_scale * shared_output[index])
                    )
                    for index in range(self.hidden)
                ]
            )
            selections.append(
                {
                    "experts": order,
                    "weights": [_round(weight) for weight in top_probabilities],
                }
            )
        return outputs, selections

    def forward(self, ids: list[int]) -> dict[str, Any]:
        if not ids:
            raise ValueError("probe sequence must not be empty")
        if len(ids) > int(self.text["max_position_embeddings"]):
            raise ValueError("probe sequence exceeds max_position_embeddings")
        for token in ids:
            if token < 0 or token >= self.vocab:
                raise ValueError(f"token id {token} is outside the vocabulary")
        embed_weight = self.w("model.embed_tokens.weight")
        hidden: list[list[float]] = []
        for token in ids:
            row = embed_weight[token * self.hidden : (token + 1) * self.hidden]
            hidden.append(row * self.hc_count)

        layer_hidden: list[list[list[float]]] = []
        selected_experts: list[list[dict[str, Any]]] = []
        attention_groups: list[dict[str, Any]] = []
        gdn_boundaries: list[dict[str, Any]] = []
        ple_rows: dict[str, list[list[int]]] = {}
        ple_boundaries: list[dict[str, Any]] = []
        conv_states: dict[str, dict[str, Any]] = {}
        for layer_index, layer_type in enumerate(self.layer_types):
            prefix = f"model.layers.{layer_index}"
            if layer_index in self.ple_by_layer:
                layout = self.ple_by_layer[layer_index]
                hidden, rows, boundary = self.ple_forward(
                    hidden, ids, layer_index, layout
                )
                ple_rows[prefix] = rows
                ple_boundaries.append(boundary)
            mixed, hyper_input, injection_weights = self.gated_residual(
                hidden, f"{prefix}.attn_hyper_connection", True
            )
            if layer_type == "linear_attention":
                layer_output, boundaries, conv_state = self.gdn_forward(
                    mixed, layer_index
                )
                gdn_boundaries.append(
                    {
                        "layer": layer_index,
                        "shape": [
                            self.linear_value_heads,
                            self.linear_key_dim,
                            self.linear_value_dim,
                        ],
                        "after_token": boundaries,
                    }
                )
                conv_states[prefix] = {
                    "shape": [
                        self.linear_conv_kernel - 1,
                        self.conv_dim,
                    ],
                    "values": [
                        _round_vector(row) for row in conv_state
                    ],
                }
            else:
                layer_output, groups = self.qsa_forward(mixed, layer_index)
                attention_groups.append(
                    {"layer": layer_index, "positions": groups}
                )
            assert hyper_input is not None
            assert injection_weights is not None
            hidden = [
                [
                    _bf16(
                        hyper_input[token_index][
                            stream * self.hidden + index
                        ]
                        + _bf16(
                            injection_weights[token_index][stream]
                            * layer_output[token_index][index]
                        )
                    )
                    for stream in range(self.hc_count)
                    for index in range(self.hidden)
                ]
                for token_index in range(len(ids))
            ]
            mixed, hyper_input, injection_weights = self.gated_residual(
                hidden, f"{prefix}.mlp_hyper_connection", True
            )
            layer_output, selections = self.moe_forward(
                mixed, layer_index
            )
            selected_experts.append(
                {"layer": layer_index, "positions": selections}
            )
            assert hyper_input is not None
            assert injection_weights is not None
            hidden = [
                [
                    _bf16(
                        hyper_input[token_index][
                            stream * self.hidden + index
                        ]
                        + _bf16(
                            injection_weights[token_index][stream]
                            * layer_output[token_index][index]
                        )
                    )
                    for stream in range(self.hc_count)
                    for index in range(self.hidden)
                ]
                for token_index in range(len(ids))
            ]
            layer_hidden.append(
                [_round_vector(vector) for vector in hidden]
            )

        mixed, _, _ = self.gated_residual(
            hidden, "model.hyper_connection_mixer", False
        )
        lm_head = self.w("lm_head.weight")
        logits: list[list[float]] = []
        greedy: list[int] = []
        for token_mixed in mixed:
            row = _linear_vec(token_mixed, lm_head, self.vocab, self.hidden)
            logits.append([_round(value) for value in row])
            best_index = 0
            best_value = row[0]
            for index in range(1, self.vocab):
                if row[index] > best_value:
                    best_value = row[index]
                    best_index = index
            greedy.append(best_index)

        return {
            "ids": list(ids),
            "layer_hidden": layer_hidden,
            "logits": logits,
            "greedy": greedy,
            "selected_experts": selected_experts,
            "attention_groups": attention_groups,
            "ple_rows": ple_rows,
            "state_boundaries": {
                "sequence_length": len(ids),
                "gdn": gdn_boundaries,
                "ple": ple_boundaries,
                "conv_state": conv_states,
            },
        }


def _tiny_tokenizer_assets(
    text: dict[str, Any], ids: list[int], eos: int
) -> dict[str, Any]:
    bos = text.get("bos_token_id")
    return {
        "kind": "tiny-model-vocabulary",
        "vocab_size": int(text["vocab_size"]),
        "eos_token_id": eos,
        "bos_token_id": eos if bos is None else int(bos),
        "pad_token_id": text.get("pad_token_id"),
        "probe_ids": list(ids),
        "note": (
            "The four-layer fixture uses a synthetic model-only vocabulary. "
            "Pinned Qwen4 tokenizer assets are copied and hashed only by the "
            "full-oracle export on the high-memory host; see README.md."
        ),
        "pinned_tokenizer": {
            "status": "blocked",
            "repository": PINNED_REPOSITORY,
            "revision": PINNED_REVISION,
            "assets": PINNED_TOKENIZER_ASSETS,
            "reason": (
                "The pinned tokenizer asset files require the full-model "
                "oracle environment; their SHA-256 digests are frozen here."
            ),
        },
    }


def export(
    source: str | Path,
    output: str | Path,
    seed: int = DEFAULT_SEED,
    ids: list[int] | tuple[int, ...] | None = None,
    quality_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Write and return the frozen reference manifest for a model directory."""
    source_path = Path(source)
    output_path = Path(output)
    config_path = source_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing config.json in {source_path}")
    if any(source_path.glob("*.safetensors")) or (
        source_path / "model.safetensors.index.json"
    ).exists():
        raise FullOracleBlocked(
            "The pinned 35B BF16 checkpoint requires a high-memory host and "
            "the independent environment in tools/reference/requirements.lock. "
            "See tools/reference/README.md; synthetic tiny traces are never "
            "substituted for full-model evidence."
        )
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes.decode("utf-8"))
    text, layer_types = _validate_config(config)
    probe_ids = list(DEFAULT_PROBE_IDS if ids is None else ids)
    if not probe_ids:
        raise ValueError("probe ids must not be empty")
    model = TinyModel(text, layer_types, seed)
    trace = model.forward(probe_ids)
    tokenizer = _tiny_tokenizer_assets(text, probe_ids, model.eos)
    quality_hash = (
        _sha256_bytes(Path(quality_manifest).read_bytes())
        if quality_manifest is not None
        else None
    )
    corpus = {
        "probe_ids": probe_ids,
        "quality_manifest_sha256": quality_hash,
    }
    tensor_descriptors = model.tensor_descriptors
    tensor_sha256 = _sha256_json(tensor_descriptors)
    token_sha256 = _sha256_json({"ids": probe_ids, "tokenizer": tokenizer})
    logit_sha256 = _sha256_json(trace["logits"])
    corpus_sha256 = _sha256_json(corpus)
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "mode": "tiny-test-fixture",
        "seed": seed,
        "model": {
            "repository": PINNED_REPOSITORY,
            "revision": PINNED_REVISION,
            "config_sha256": _sha256_bytes(config_bytes),
            "weight_generator": {
                "algorithm": WEIGHT_ALGORITHM,
                "seed": seed,
                "scale": WEIGHT_SCALE,
                "order": "sorted logical tensor name",
                "rounding": "round-to-nearest-even bfloat16",
                "constants": {
                    "standard_rms_norm_weights": 0.0,
                    "gated_rms_norm_weights": 1.0,
                    "dt_bias": 1.0,
                },
                "tensor_count": len(tensor_descriptors),
                "parameter_count": model.parameter_count,
            },
            "draft": {
                "status": "separate",
                "reason": "MTP draft weights are inventoried separately and are not part of the text oracle.",
            },
            "vision": {
                "status": "skipped",
                "reason": "The text-only oracle skips the vision tower.",
            },
        },
        "tokenizer": tokenizer,
        "precision": {
            "weights": "bfloat16",
            "reductions": "float32",
            "norms": "float32 internal, bfloat16 output",
            "softmax": "float32 probabilities cast to bfloat16 where the reference does",
            "recurrent_state": "float32, bfloat16 module output",
            "rounding": "round-to-nearest-even bfloat16",
            "implementation": (
                "Python arithmetic with explicit bfloat16 cast boundaries "
                "matching the pinned Transformers Qwen4 reference"
            ),
        },
        "discrepancies": [
            {
                "field": "output_gate_type",
                "design": (
                    "docs/design/model.md describes multiplying the GDN "
                    "normalized output by SiLU of projected z"
                ),
                "pinned_implementation": (
                    "The pinned checkpoint config and Transformers reference "
                    "set output_gate_type to sigmoid"
                ),
                "resolution": (
                    "Follow the pinned checkpoint and reference implementation "
                    "with sigmoid for the tiny fixture"
                ),
            }
        ],
        "layer_defaults": {
            "layers": [
                {
                    "index": index,
                    "type": layer_type,
                    "ple": index in model.ple_by_layer,
                }
                for index, layer_type in enumerate(layer_types)
            ],
            "hidden_size": model.hidden,
            "hc_count": model.hc_count,
            "hc_lowrank": model.hc_lowrank,
            "head_dim": model.head_dim,
            "num_attention_heads": model.num_heads,
            "num_key_value_heads": model.num_kv_heads,
            "rotary_width": model.rotary_dim,
            "rope_theta": model.rope_theta,
            "rms_norm_eps": model.eps,
            "output_gate_type": model.output_gate_activation,
            "vocab_size": model.vocab,
            "eos_token_id": model.eos,
            "linear_num_key_heads": model.linear_key_heads,
            "linear_num_value_heads": model.linear_value_heads,
            "linear_key_head_dim": model.linear_key_dim,
            "linear_value_head_dim": model.linear_value_dim,
            "linear_conv_kernel_dim": model.linear_conv_kernel,
            "indexer_n_heads": model.indexer_heads,
            "indexer_kv_heads": int(text["indexer_kv_heads"]),
            "indexer_head_dim": model.indexer_dim,
            "indexer_compress_ratio": model.compress_ratio,
            "indexer_budget": model.indexer_budget,
            "num_experts": model.experts,
            "num_experts_per_tok": model.top_k,
            "moe_intermediate_size": model.moe_intermediate,
            "shared_expert_intermediate_size": model.shared_intermediate,
            "norm_topk_prob": model.norm_topk,
        },
        "ple": {
            "layer_ids": [int(layer) for layer in text.get("ple_layer_ids", [])],
            "layers": [
                {
                    "layer_id": layer_index + 1,
                    "layout": layout,
                    "rows": trace["ple_rows"][f"model.layers.{layer_index}"],
                }
                for layer_index, layout in zip(
                    model.ple_layer_indices, model.ple_layouts
                )
            ],
        },
        "tensors": tensor_descriptors,
        "trace": {
            "ids": trace["ids"],
            "layer_hidden": trace["layer_hidden"],
            "logits": trace["logits"],
            "greedy": trace["greedy"],
            "selected_experts": trace["selected_experts"],
            "attention_groups": trace["attention_groups"],
            "state_boundaries": trace["state_boundaries"],
        },
        "corpus": corpus,
        "hashes": {
            "tensor_sha256": tensor_sha256,
            "token_sha256": token_sha256,
            "logit_sha256": logit_sha256,
            "corpus_sha256": corpus_sha256,
        },
        "evidence": {
            "tiny_reference": {
                "status": "complete",
                "scope": "test-only synthetic four-layer fixture",
            },
            "full_bf16_oracle": {
                "status": "blocked",
                "reason": (
                    "The pinned Qwen4-35B-A3B BF16 checkpoint and independent "
                    "reference environment require a high-memory host and are "
                    "not available in this workspace."
                ),
            },
            "quality_corpus": {
                "status": "blocked",
                "reason": (
                    "Private held-out and tuning prompts/tasks and full-model "
                    "reference outputs are not committed; see "
                    "fixtures/quality/manifest.json."
                ),
            },
        },
    }
    manifest["digest"] = _sha256_json(manifest)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="model directory with config.json")
    parser.add_argument("output", type=Path, help="directory for manifest.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--ids",
        default=None,
        help="comma-separated probe token ids (default: the frozen 13-id sequence)",
    )
    parser.add_argument(
        "--quality-manifest",
        type=Path,
        default=None,
        help="optional quality manifest whose SHA-256 is recorded as the corpus hash",
    )
    args = parser.parse_args()
    ids = None
    if args.ids is not None:
        ids = [int(value) for value in args.ids.split(",") if value]
    try:
        manifest = export(
            args.source,
            args.output,
            args.seed,
            ids,
            args.quality_manifest,
        )
    except FullOracleBlocked as error:
        print(f"blocked: {error}")
        return 1
    print(
        f"wrote {Path(args.output) / 'manifest.json'} "
        f"({manifest['model']['weight_generator']['parameter_count']} parameters, "
        f"digest {manifest['digest']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
