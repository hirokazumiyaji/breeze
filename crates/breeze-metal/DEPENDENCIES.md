# Metal adapter dependency review

## `wgpu` 26.0.1

- **Owner**: `breeze-metal` only, behind the macOS target dependency
  (`cfg(target_os = "macos")`). The Linux and bare-metal builds do not compile
  wgpu. The workspace still forbids `unsafe`, `Clone`, and native handles.
- **Version**: 26.0.1 is the newest release compatible with the workspace
  `rust-version = "1.85"` (wgpu 26 requires Rust 1.84; wgpu 31 requires Rust
  1.87).
- **Features**: `default-features = false` with only `std`, `metal` and `wgsl`.
  DirectX, Vulkan, GLES, WebGPU and other unnecessary defaults are disabled.
  `wgpu`'s optional `parking_lot` feature is disabled, although `wgpu-core` and
  `wgpu-hal` still pull in `parking_lot` transitively.
- **Capability**: safe Metal adapter discovery, device/queue creation, WGSL
  validation, buffer creation, compute dispatch, submission completion and
  bounded mapped readback. Used only through safe wgpu APIs; no raw Metal
  handles or unchecked shader APIs enter Breeze.
- **Why std is insufficient**: Metal device, command encoding, synchronization
  and safe resource lifetime tracking require the platform graphics API. The
  crate supplies the safe Metal adapter required by the runtime design without
  native unsafe calls in first-party code.
- **Internals**: wgpu and its wgpu-core/wgpu-hal dependencies contain internal
  `unsafe` blocks for the Metal backend; those are isolated in third-party
  crates. Our code uses only safe calls; `#![forbid(unsafe_code)]` and the
  policy source scan pass.
- **Dependency counts** (`cargo tree -p breeze-metal -e normal,build --target
  aarch64-apple-darwin --no-dedupe`, unique packages): 63 total including
  `breeze-metal` and `breeze-core`; 1 direct external crate (`wgpu`) and 60
  transitive external crates. Duplicate versions reported by `cargo tree -d`:
  `hashbrown` 0.15.5 and 0.17.2; `syn` 2.0.119 and 3.0.10.
  The B09 integration tests also use the workspace `breeze-models` crate as a
  test-only dev-dependency; it is not a normal or build dependency and adds no
  external packages to the normal build graph.
- **Binary size**: the B07 shell binary was 455,584 bytes. From B14 the
  `breeze` CLI links the Metal adapter and model forward path, so the release
  shell binary is 6,750,832 bytes (B15 adds the bench command); a minimal Metal example that opens the
  device, copies guarded data and reads it back is 5,326,784 bytes. The
  B09-B14 device open validates and embeds the GEMV, PLE, GDN, QSA, streams and
  MoE pipelines.
- **Dispatch cost** (MacBook-class Apple M3 Max, 48 GiB unified memory,
  40 cores, Metal 4; Rust 1.100.1 release): 2,000 sequential 3-element guarded
  copy dispatches using `submit` + `Ticket::wait_buffers` averaged **1,634 us
  (1.63 ms)** per dispatch with per-submission completion callbacks. These are
  measured values for the safe adapter, not a claim about optimized kernel
  throughput.
