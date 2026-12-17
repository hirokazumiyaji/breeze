# Mixed-precision precision report

## Status and scope

The pinned full Qwen4-35B-A3B checkpoint, private held-out prompts, BF16 reference
outputs, the M2 Pro target host, a calibrated AC power meter and verified
Ollama/llama.cpp reference engines are unavailable in this workspace. Full-model
quality, peak residency, latency and energy comparisons for BF16, Q4, mixed, and
the 2-bit PLE ablation remain **blocked**; no performance or quality claim is made
here. This report records the implemented packed formats, role policy, device
readers and test-only per-role byte accounting.

Every mixed recipe is an explicit lossy artifact (`"lossy": true` in
`breeze.json`); loading it in the CLI requires `--allow-lossy`. Converting or
loading an artifact never substitutes mixed weights for a source BF16 path.

## Implemented recipes and packing

- `Recipe::Mixed`: 3-bit routed experts and PLE matrices, 6-bit attention and
  shared-expert projections, 4-bit remaining matrices; norms, convolutions,
  recurrent parameters, routers and the shared gate scalar stay at source BF16.
  Shared router/source-gate precision is preserved for the first trial.
- `Recipe::MixedPle2`: the same policy with an independent 2-bit PLE ablation;
  expert and sensitive-matrix widths do not change.
- Single-change recipes start from the Q4 baseline and switch one choice:
  `Recipe::MixedExperts3` (3-bit experts only), `Recipe::MixedSensitive6`
  (6-bit sensitive matrices only), `Recipe::MixedPle3` (3-bit PLE only) and
  `Recipe::MixedPle2Only` (2-bit PLE only).
- `Encoding::Affine` supports 2, 3, 4 and 6 bits with groups 32 or 64.
  `pack_codes_into`/`unpack_codes` and the const-array `pack_codes` helper pack
  codes LSB-first across word boundaries; `pack_row`/`unpack_row` retain the
  little-endian binary16 scale/minimum header and zero-padding checks.
- `role_byte_report` reports the target encoding, rows, columns and encoded byte
  count for a role/shape pair under any recipe.
- The Metal reader (`dequant_gemv.wgsl::gemv_affine`) decodes 2/3/4/6-bit codes
  with guarded word reads across byte and word boundaries; the Rust GEMV
  dispatch validates group, bits, padding and row stride for all widths.

## Role policy

| Role group | Recipe::Source | Recipe::Q4 | Recipe::Mixed | Recipe::MixedPle2 |
| --- | --- | --- | --- | --- |
| Routers, shared gate scalar, norms, convolutions, recurrent/gate parameters, integer metadata | source | source | source | source |
| Routed experts (`ExpertGateUp`, `ExpertDown`) | BF16 | 4-bit | 3-bit | 3-bit |
| Attention and shared-expert matrices (GDN/QSA/indexer projections, attention hyper-connections, shared-expert projections) | BF16 | 4-bit | 6-bit | 6-bit |
| Remaining matrices (embeddings, LM head, MLP/final hyper-connections) | BF16 | 4-bit | 4-bit | 4-bit |
| PLE matrices (`PleNgramEmbedding`, `PleKeyProj`, `PleValueProj`) | BF16 | 4-bit | 3-bit | 2-bit |

Single-change recipes equal the Q4 column except one cell: `MixedExperts3`
changes routed experts to 3-bit; `MixedSensitive6` changes attention and
shared-expert matrices to 6-bit; `MixedPle3` changes PLE matrices to 3-bit;
`MixedPle2Only` changes PLE matrices to 2-bit.

## Test-only per-role byte report (tiny fixture)

Computed with `role_byte_report` over the frozen four-layer tiny fixture shapes
(86,800 parameters; optional derived PLE metadata tensors not present in the
frozen manifest are excluded) and asserted by
`cargo test -p breeze-cli --test convert mixed_role_byte_report_tiny_fixture_matches_precision_document`.
The test asserts every per-group cell and total below. This is test-only
accounting, not a full-model measurement.

| Recipe | Protected / source | PLE matrices | Routed experts | Attention + shared expert | Remaining matrices | **Total** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source | 7,072 | 17,024 | 49,152 | 67,584 | 32,768 | **173,600** |
| Q4 | 7,072 | 21,024 | 36,864 | 50,688 | 31,680 | **147,328** |
| Mixed | 7,072 | 16,352 | 28,672 | 73,216 | 31,680 | **156,992** |
| Mixed-PLE2 | 7,072 | 11,680 | 28,672 | 73,216 | 31,680 | **152,320** |
| Mixed-Experts3 | 7,072 | 21,024 | 28,672 | 50,688 | 31,680 | **139,136** |
| Mixed-Sensitive6 | 7,072 | 21,024 | 36,864 | 73,216 | 31,680 | **169,856** |
| Mixed-PLE3 | 7,072 | 16,352 | 36,864 | 50,688 | 31,680 | **142,656** |
| Mixed-PLE2-Only | 7,072 | 11,680 | 36,864 | 50,688 | 31,680 | **137,984** |

Mixed is larger than Q4 on the tiny fixture because 6-bit attention/shared
projections outweigh the 3-bit expert savings. The single-change rows isolate
each change against Q4: 3-bit experts and 3/2-bit PLE reduce their own groups,
while 6-bit sensitive matrices increase their group's bytes. Full-model byte,
residency, latency and energy effects require the blocked full checkpoint and
target hosts.

## Device and packing evidence

- `cargo test -p breeze-core --test packing` (5 tests): acceptance
  `pack_codes(3, &[0,1,2,3,4,5,6,7]) == [0x88,0xc6,0xfa]`, all legal codes across
  32/64 groups and partial rows/word crossings, error cases, pack-row round trips,
  and a pinned matrix-vector case where packed-code parity matches while the
  BF16-reference product (6.0) and packed decoded product (6.0009765625) differ.
- `cargo test -p breeze-models --test mixed` (4 tests): role-specific
  3/6/4/2-bit assignment, protected routers/norms, independent PLE ablation,
  single-change recipes checked against the Q4 baseline, per-role byte reports
  and source/Q4 invariants.
- `cargo test -p breeze-metal --test gemv` (device test
  `reads_two_three_and_six_bit_affine_weights`): guarded Metal reads for 2/3/6-bit
  affine groups 32/64 across partial rows and slot boundaries.
- `cargo test -p breeze-cli --test convert converts_mixed_recipes_with_role_specific_encodings`:
  converts and validates `Mixed`, `MixedPle2`, `MixedExperts3`, `MixedSensitive6`,
  `MixedPle3` and `MixedPle2Only`, checking their expert, sensitive-matrix, PLE
  and protected/router encodings.
- `cargo test -p breeze-cli --test convert mixed_role_byte_report_tiny_fixture_matches_precision_document`:
  asserts all five per-group cells and totals for all eight recipes in the table above.

## Blocked comparisons

| Configuration | Quality | Peak residency | Latency | Energy |
| --- | --- | --- | --- | --- |
| BF16 source | blocked (full oracle) | blocked (no full checkpoint) | blocked (no full checkpoint/M2 Pro) | blocked (no meter) |
| Q4 | blocked (full oracle) | blocked (no full checkpoint) | blocked (no full checkpoint/M2 Pro) | blocked (no meter) |
| Mixed | blocked (full oracle) | blocked (no full checkpoint) | blocked (no full checkpoint/M2 Pro) | blocked (no meter) |
| Mixed-PLE2 | blocked (full oracle) | blocked (no full checkpoint) | blocked (no full checkpoint/M2 Pro) | blocked (no meter) |
| Mixed-Experts3 | blocked (full oracle) | blocked (no full checkpoint) | blocked (no full checkpoint/M2 Pro) | blocked (no meter) |
| Mixed-Sensitive6 | blocked (full oracle) | blocked (no full checkpoint) | blocked (no full checkpoint/M2 Pro) | blocked (no meter) |
| Mixed-PLE3 | blocked (full oracle) | blocked (no full checkpoint) | blocked (no full checkpoint/M2 Pro) | blocked (no meter) |
| Mixed-PLE2-Only | blocked (full oracle) | blocked (no full checkpoint) | blocked (no full checkpoint/M2 Pro) | blocked (no meter) |

The reproducible full-model commands and blocked baseline rows are in
`docs/results/baseline.md`; quality evidence is scored with
`tools/quality/score.py` and `tools/quality/run.py`. No comparison from the tiny
fixture is promoted to a full-model claim.
