# CLI dependency review

## `tiktoken` 5.9.2

- **Owner**: `breeze-cli` only (host build). `breeze-core` and `breeze-models`
  remain `#![no_std]` and free of external dependencies (the bare-metal target
  checks both). `breeze-metal` remains free of external dependencies and
  depends only on `breeze-core`.
- **Features**: `default-features = false`, `vocab-qwen3_5` only. This embeds
  the pinned Qwen 3.5/Qwen4 byte-level BPE vocabulary, the Qwen Unicode
  pre-tokenizer and the added-token table; no other vocabulary is compiled.
- **MSRV**: `tiktoken` 5.9.2 uses Rust 2024 let-chains (Rust 1.88) and
  `ruzstd` 0.9.1 declares Rust 1.87, so `breeze-cli` declares
  `rust-version = "1.88"` for this host-only dependency while the portable
  crates keep their 1.85 MSRV.
- **Capability**: exact ordinary and added-token-aware BPE encoding, raw
  token-byte lookup, and a token ID range that distinguishes valid rows
  (`0..248077`) from padded/unknown rows.
- **Why std is insufficient**: the pinned tokenizer is the Qwen byte-level BPE
  protocol: Unicode category pre-tokenization, a 248,044-entry rank merge table
  and 33 added tokens. Reproducing the Unicode splitting rules, rank merge
  order, and vocabulary faithfully would be larger and riskier than using the
  reviewed tokenizer crate. `docs/design/model.md` allows a proven host
  tokenizer when ordinary spans must match the reference exactly.
- **Internals**: the crate is pure Rust. It contains internal `unsafe` blocks
  in its merge/piece-cache implementation (isolated inside the dependency
  crate); the workspace keeps `#![forbid(unsafe_code)]`, and our code only uses
  its safe API.
- **Direct/transitive count**: one direct external dependency; two transitive
  crates (`tiktoken-vocab-qwen` 1.0.0 and `ruzstd` 0.9.1); 7 unique packages in
  the normal `breeze-cli` tree including workspace crates. `cargo tree -d`
  reports no duplicates. Targets: host macOS arm64 and Linux x86_64.
- **Binary size**: the `breeze` shell binary is 455,584 bytes both before and
  after adding the dependency because B05 does not yet call the tokenizer from
  `main`. A minimal release binary that calls `encode_chat` is 2,137,936 bytes
  (1,682,352 bytes more), reflecting the embedded compressed vocabulary.
- **Benchmark** (macOS arm64, Rust 1.100.1, release): warmed ordinary encoding
  of a 4,480-byte multilingual text took 14.46 us (1,664 tokens, 309.8 MB/s);
  20,000 warmed simple-chat encodes averaged 1.00 us/op (27 tokens, about
  26.9M tokens/s).
