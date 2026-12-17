# Model and artifact contract

## Freeze inputs before writing kernels

Use the [Qwen checkpoint at c93e56b](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8), including its updated draft weights. Resolve all files at the same immutable revision. The [configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) and tensor headers determine shapes. The [Transformers text implementation](https://github.com/huggingface/transformers/blob/28477b081466cdd4ddc1748e1c1c1ab5abc8ef36/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) and [configuration defaults](https://github.com/huggingface/transformers/blob/28477b081466cdd4ddc1748e1c1c1ab5abc8ef36/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py) specify the target math. Record discrepancies in the fixture manifest and resolve them against tensor shapes and reference traces before accepting a new revision.

Read `config.json`, `generation_config.json`, `model.safetensors.index.json`, its referenced shards and the tokenizer assets. Validate the outer architecture and `text_config` separately. Map text embeddings, each layer, final mixer and untied LM head into logical names. Inventory vision and `mtp.*` separately. Skip vision, and map the draft section only when requested. Reject an absent required weight, an unexplained text key, a duplicate, a mismatched type, or a dimension inconsistent with the configured layer. Persist a sorted mapping from each logical name to its source key, shape, dtype and shard. Handle source expert tensors by their actual axes. Verify gate/up order with per-expert output fixtures.

| Field | Expected text configuration |
| --- | --- |
| Vocabulary and width | 248320 output rows, hidden width 2048, four residual streams, mixing rank 256, RMS epsilon 1e-6 |
| Layer schedule | 40 layers in ten groups of three gated delta networks (GDN) and one indexed attention layer (QSA). Normalize the config spelling `full_attention` to indexed attention. |
| Routed block | 256 experts, top 8 plus one independently gated shared expert, intermediate width 512 each |
| GDN | 16 Q/K heads, 32 V heads, 128 channels per head, convolution width 4, FP32 recurrent state |
| QSA | 16 query and 2 KV heads of width 256, 64 rotary channels, theta 10000000, 4 index queries and 1 index key of width 128 |
| Per-layer embedding (PLE) | One-based layer ID 2, zero-based array index 1. Two- and three-token hashes, 8 heads each, 128 values per head. |
| Multi-token prediction (MTP) | One indexed layer, shared token embeddings. Keep its state and weights distinct from target attention. |

Treat these values as assertions for the pinned production model. Generate a separate test-only configuration with four layers, four streams, width 32, rank 8, four experts selecting two, intermediate width 16, two Q/K and four V heads of width 8, four attention heads and one KV head of width 8, rotary width 4, two index queries and one index key of width 8, group size 4 and budget 8. Use vocabulary 64, EOS 1, two heads per n-gram, PLE width 32 and base 101. Keep PLE at layer ID 2. Generate deterministic weights in sorted logical-name order with seed 17, store their hashes and emit first-layer through final-logit traces for IDs `[2,3,5,7,11,13,17,19,23,29,31,37,41]`. Isolation tests may use smaller explicit tensors.

## Token identity

Follow the [Qwen4 chat encoding protocol](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md). The offline fixture tool extracts byte ranks, splitting rules, byte-to-ID mapping, control IDs and stop IDs from pinned assets. Use the host tokenizer for ordinary spans with added-token recognition disabled. Insert protocol IDs separately for role boundaries and generation prompts. Compare against the original encoder, including whitespace, split UTF-8, literal control-like strings, tool results and assistant history. Rendering the compatibility template alone can change token IDs.

Build a token-to-raw-bytes table for streaming and grammar masking. Mark unused padded output rows invalid. Derive termination from generation settings and chat end markers. PLE history uses the text config's EOS, independently of chat stopping. Select one non-thinking text mode supported by the pinned encoder and freeze its exact prompt suffix in the fixtures. Reject unsupported modes. Preserve string-valued arguments such as `"007"` across tool round trips.

## Weight storage and conversion

The reference path reads immutable BF16 source slices. Use the host file adapter to fill bounded windows, then lend byte slices to the model. A view may never outlive its window. Check file length, header length, shape products and offsets using checked integer arithmetic. Safetensors offsets are relative to the data area. Reject paths escaping the model directory, overlaps, truncation, non-finite converted values and unsupported encodings before dispatch. Treat input files as immutable during a run. Reject a short read and never expose the previous contents of a reused slot. Verification of full-file hashes runs at import or explicit audit, outside the timed inference path.

`breeze convert` writes a new sibling staging directory, never edits the source and refuses an existing destination. Stream complete rows in bounded tiles, sync data, validate by reopening, then rename on the same filesystem. Store a versioned `breeze.json`, source configuration and tokenizer assets plus one or more read-only binary data files. Hash source and output files with SHA-256. The manifest records revision, tokenizer digest, recipe, byte order and sorted logical tensors. For example, one row of four real weights padded to 64 has this descriptor.

```json
{"name":"example.weight","file":"weights-0.bin","offset":0,"length":36,
 "shape":[1,4],"encoding":"affine4","group":64,"row_stride":36}
```

Use little-endian storage and 256-byte alignment for the start of each tensor. Validate each range including row padding. For higher-rank tensors flatten all leading dimensions into independent rows. Keep expert rows contiguous by expert ID. PLE rows occupy a separate file. Raw BF16 vectors keep their original bits. Reject unknown manifest versions.

For an affine group of 64 values (also test 32), store two binary16 fields, scale then minimum, followed by `group * bits / 8` bytes. Fit over valid elements only. Let `m = f16(min(x))`, `s = f16((max(x) - min(x)) / (2^bits - 1))`. Compute in FP32 using the stored fields. Round `(x - m) / s` to nearest even, clamp to the unsigned code range and pack code i starting at bit `i * bits`, least significant bit first. Zero unused codes. A constant group uses zero scale and zero codes. Reject nonconstant underflow and non-finite metadata. Decode as `m + s * code` in FP32. Example for 3-bit codes 0 through 7 gives the bytes `88 c6 fa` in hex.

| Recipe | Routed matrices | Other projection matrices | PLE | Norms, gates for routing, convolution and recurrent parameters |
| --- | --- | --- | --- | --- |
| Source | BF16 | BF16 | BF16 streamed | Source |
| `q4` baseline experiment | 4 bits | 4 bits | 4 bits streamed | Source |
| `mixed` experiment | 3 bits | 6 bits for attention and shared expert, 4 bits for remaining matrices | 3 bits, 2 bits as a separate ablation | Source |

Keep router and shared gate precision at source precision for the first mixed trial. Evaluate a 6-bit router separately only after routing parity is available. A recipe is an explicit artifact choice. Never describe converting arbitrary BF16 inputs to these formats as lossless.

## Ordered forward pass

Process the same logical operations during prefill, single-token decode and verification. Time is the outer dependency for recurrent updates. Use FP32 for reductions, normalizers, exponentials, softmax and recurrent matrices. Honor the reference cast boundaries for BF16 outputs, including round-to-nearest-even. Disable fast math for parity runs. Preserve deterministic reductions and stable lower-index tie breaking. Flag a disagreement with the pinned oracle even on a near tie.

1. **Embed.** Borrow the token row for all four streams until the first distinct stream update. RMS normalization operates per group as `x * rsqrt(mean(x²) + eps) * (1 + weight)` except for the gated GDN norm below.
2. **Inject PLE before attention on the configured layer.** Gather current ID and up to two preceding IDs, padding missing history or history before EOS with the model EOS. Precompute the reference SplitMix64 odd multipliers (seed 1234 unless overridden) and the 16 consecutive primes starting at or above the vocabulary base of 10000000. Export the multipliers, prime sizes and cumulative offsets in the fixture manifest. For each order XOR the products of each ID with its position multiplier, then use `offset[h] + hash % prime[h]`. Resolve the global row through the shard index. Concatenate in order then head order. Project a shared value and four keys. For each stream compute `d = dot(norm(key),norm(stream))/sqrt(width)`, then multiply the value by `sigmoid(sign(d) * sqrt(max(abs(d),1e-6)))`. Add that gated value and a SiLU depthwise convolution of its normalized form to the stream. Width 4 and dilation 3 require nine previous inputs.
3. **Mix streams.** For each attention and MoE sublayer separately let N be the concatenated per-stream normalized input. Compute `w = sigmoid(up(silu(down(N)/4)))` and take the mean of the four elementwise weighted normalized streams. Preserve the original streams. Inject the sublayer output into each with gain `2 * sigmoid(inject(N)/4)`. Recompute the mixture after attention before entering the MoE.
4. **GDN on linear layers.** Project QKV through causal depthwise convolution and SiLU. Keep three previous inputs. L2-normalize q and k, repeat each across two value heads and scale q by `1/sqrt(128)`. For each head let `g = -exp(A_log) * softplus(a + dt_bias)` and `beta = sigmoid(b)`. Starting from zeros, compute `D = exp(g) * S`, `S = D + outer(k, beta * (v - kᵀD))`, `y = qᵀS`. Apply RMS normalization with direct weight, multiply by SiLU of projected z, then output-project.
5. **QSA on indexed layers.** Split each projected query head into query and output gate. Normalize q and k, apply partial rotary encoding at absolute text positions and append K/V. For the indexer, normalize and rotate index queries. Average each complete causal group of four raw index keys in FP32, normalize and rotate at its first position. Rank groups by the sum over index heads of positive query-key dot products divided by the square root of index width. Select at most 512 complete groups, expand to token positions and include the incomplete causal tail of up to three tokens. Exclude invalid entries. Compute scaled softmax attention only over these positions, mapping eight adjacent Q heads to each KV head. Multiply by sigmoid of the gate, then output-project. Keep all past KV available for future selection.
6. **MoE after every attention.** Compute FP32 softmax over router logits, gather top eight, renormalize their probabilities per the pinned default and accumulate selected outputs in stable order. Each expert computes `down(silu(gate(x)) * up(x))`. Add the shared expert multiplied by its own sigmoid gate exactly once.
7. **Logits.** Apply the final stream mixer without injection and the untied vocabulary projection. Retain pre-mixer streams when drafting. Mask invalid IDs before the greedy decision.

Use the fixture dimensions in place of production constants in test builds. Assert intermediate tensors before combining sublayers. When token IDs diverge, locate the first differing input, PLE row, selected group, expert, state, or logit. Keep the failure as a regression case.
