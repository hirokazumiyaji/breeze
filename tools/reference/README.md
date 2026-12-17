# Qwen4 reference oracle

`export.py` freezes the oracle manifests used by Breeze's model and format
tests. It has two paths:

- **Tiny test-only fixture** (runnable here): generates deterministic BF16
  weights for the four-layer fixture, runs a pure-Python reference forward
  pass and writes `manifest.json` with tensor, token, logit and corpus hashes.
- **Pinned full BF16 oracle** (documented but blocked here): needs the
  `Qwen/Qwen4-35B-A3B` checkpoint at revision
  `c93e56b88723044caa5fb44d752795e41f7a0cc8`, the independent environment in
  `requirements.lock` and a high-memory host. `export.py` refuses a directory
  containing `.safetensors` weights instead of substituting synthetic data.

## Run the tiny fixture

From the repository root:

```sh
python3 tools/reference/export.py fixtures/tiny fixtures/tiny --seed 17 \
  --quality-manifest fixtures/quality/manifest.json
python3 -m unittest discover -s tools/reference -p test_export.py
```

The exporter is deterministic; running it again on the frozen config must
produce the same `fixtures/tiny/manifest.json` and `digest`. Changing one
probe token ID, the weight seed or a tensor changes the corresponding hash and
the manifest digest.

## Frozen tiny fixture

- `fixtures/tiny/config.json` is the HF-style outer config plus
  `text_config` for four layers, four streams, hidden width 32, mixing rank 8,
  four experts (top two) with intermediate width 16, two K/Q and four V heads
  of width 8, four attention heads and one KV head of width 8, rotary width 4,
  two indexer query heads and one indexer key head of width 8, index group
  size 4 and token budget 8, vocabulary 64, EOS 1, two n-gram heads per order,
  PLE width 32 with base 101 at one-based layer ID 2, and the pinned MTP and
  vision sections kept separate.
- Probe IDs: `2,3,5,7,11,13,17,19,23,29,31,37,41`.
- Weight seed: `17`.

### Weight generator (for Rust parity tests)

Tensors are enumerated in sorted logical-name order. One SplitMix64 stream is
seeded with `17`; every element consumes one `u64`:

```text
state = (state + 0x9E3779B97F4A7C15) mod 2^64
z = state
z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) mod 2^64
z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) mod 2^64
z = z ^ (z >> 31)
unit = (z >> 40) / 2^24
value = (unit * 2 - 1) * 0.125
```

Each value is rounded to IEEE bfloat16 with round-to-nearest-even. Elements
are still drawn for constant tensors, then replaced:

| Logical tensor role | Constant |
| --- | --- |
| standard RMSNorm weights (`*.hc_norm.weight`, `*.q_norm.weight`, `*.k_norm.weight`, `*.q_layernorm.weight`, `*.k_layernorm.weight`, `*.norm_key.weight`, `*.norm_query.weight`, `*.norm_conv.weight`) | `0.0` |
| gated RMSNorm weights (`*.linear_attn.norm.weight`) | `1.0` |
| `*.dt_bias` | `1.0` |

`vision` (`model.visual.*`) and `draft` (`mtp.*`) are kept as separate sections
in the manifest; the text oracle does not include vision or draft weights.

### Precision and cast boundaries

The pinned reference runs BF16 weights and activations with FP32 reductions,
normalizers, exponentials, softmax and recurrent matrices. The tiny exporter
mirrors those cast boundaries with round-to-nearest-even BF16 at every module
output: linear projections, depthwise convolutions, RMSNorm and gated RMSNorm
outputs, rotary cos/sin and rotated heads, PLE projections and gates, GDN
recurrent outputs, indexer compressed keys, attention logits/probabilities
and outputs, MoE router probabilities and expert outputs, hyper-connection
mixing/injection, residual updates and final logits. `manifest["precision"]`
records this contract.

The pinned checkpoint config sets `output_gate_type` to `sigmoid` for the GDN
output gate, while `docs/design/model.md` describes SiLU of projected `z`.
The tiny fixture follows the pinned checkpoint and Transformers reference
(`sigmoid`); the discrepancy is recorded in `manifest["discrepancies"]` and in
`manifest["layer_defaults"]["output_gate_type"]`.

### Manifest contents

`fixtures/tiny/manifest.json` records:

- sorted tensor descriptors (logical name, shape, dtype, SHA-256 of canonical
  little-endian BF16 bytes) and the weight-generator recipe;
- tokenizer assets (`tiny-model-vocabulary`) and pinned tokenizer asset
  digests;
- layer defaults, normalized layer types, PLE constants, prime vocabulary
  layout, per-token PLE row IDs and the precision/cast contract;
- per-layer hidden states, final logits, greedy IDs, selected experts,
  attention group selections, per-token GDN state boundaries, GDN
  convolution buffers and PLE conv/history state boundaries;
- tensor, token, logit and corpus hashes plus the combined manifest digest.

Layer fields named `layer` or `index` are zero-based; one-based PLE layer IDs
use the explicit name `layer_id`.

The corpus hash covers the frozen probe IDs and, when passed explicitly with
`--quality-manifest`, the SHA-256 of that quality manifest. There is no
implicit sibling-directory lookup, so copying `fixtures/tiny` does not change
the digest.

The manifest is test-only evidence. It is not quality evidence for the
full model.

## Collect the full BF16 oracle on a high-memory host

The full oracle is currently **blocked** in this workspace: the raw BF16
checkpoint is about 65.2 GiB before PLE/MTP and activation overhead, and
neither the checkpoint nor PyTorch/Transformers is installed here.

To collect it:

1. Provision a host with enough RAM for the unquantized checkpoint plus
   activations and the reference cache (at least 128 GiB; 192 GiB or more is
   safer). Keep the checkpoint and private prompts outside version control.
2. With Python >= 3.12 (required by the pinned NumPy), install the independent
   environment exactly as pinned:
   ```sh
   python3 -m pip install -r tools/reference/requirements.lock
   ```
   The Transformers revision is
   `28477b081466cdd4ddc1748e1c1c1ab5abc8ef36` and supplies
   `Qwen4MoeForCausalLM` / `Qwen4MoeForConditionalGeneration`.
3. Download the checkpoint and tokenizer at revision
   `c93e56b88723044caa5fb44d752795e41f7a0cc8`, then record the SHA-256 of
   `config.json`, `generation_config.json`, `tiktoken.model`,
   `tokenizer_config.json`, `encoding_qwen4.py`, every shard and the
   `model.safetensors.index.json` index.
4. With deterministic settings (BF16 weights, float32 reductions, eager
   attention, no stochastic decoding, the pinned tokenizer protocol) export:
   tokenizer assets, layer defaults, PLE constants, selected experts,
   attention groups, state boundaries, first-layer through final logits and
   greedy output for the frozen probe IDs and the full quality prompts.
5. Write a new manifest with status `complete` only after the run succeeds;
   record tensor/token/logit/corpus hashes and the hardware, software lock and
   artifact revision. Add the generated evidence to the frozen fixture set
   and update `fixtures/quality/manifest.json` from `blocked` to the matching
   suite results.

Never replace this run with synthetic tiny traces or a different checkpoint.
The tiny fixture stays explicitly labelled `tiny-test-fixture`.

## Quality corpus splits

`fixtures/quality/manifest.json` freezes:

- held-out suites: deterministic continuations, likelihood, coding tasks,
  structured JSON and tool turns;
- a separate tuning split with distinct IDs, seeds and provenance;
- the pinned model revision, tokenizer asset digests and the evaluation
  protocol digest.

Both splits are currently `blocked`: private prompts/tasks and full-model
reference outputs are not committed. The manifest states this explicitly and
contains no synthetic quality labels. Update it only from the collected
high-memory evidence.
