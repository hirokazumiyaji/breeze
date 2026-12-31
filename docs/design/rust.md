# Rust boundaries and ownership

Apply these rules to all Rust written for Breeze, including build scripts, tools, examples, tests and benchmarks. Third-party libraries and the Rust distribution have their own internals. The prohibition covers first-party code. Review dependency internals before adopting them. Moving a prohibited call into a local wrapper, generated file or another language does not satisfy the policy.

## Portable crates

| Member | Environment | Allowed production dependencies |
| --- | --- | --- |
| `breeze-core` | `#![no_std]`, no allocator | `core` only. Use checked arithmetic, fixed arrays, borrowed slices and caller-provided storage. |
| `breeze-models` | `#![no_std]` with explicit `alloc` | `core`, `alloc` and `breeze-core`. Reserve bounded model metadata and state at setup. |
| `breeze-metal` | macOS host with `std` | `breeze-core` and one safe GPU adapter, scoped to the macOS target. |
| `breeze-msl` | macOS host with `std`; empty elsewhere | The same GPU adapter. Holds the one permitted `unsafe` block. |
| `breeze-cli` | Host with `std` | Wire model and device together. Own command parsing, file reads, system observations, text encoding, transport and optional constraints. |

Neither portable crate depends on a host crate, including via a default feature. Model code describes operations with validated dimensions and buffer IDs. The CLI owns a small adapter that implements the model's execution trait over the device. This keeps both the trait and the GPU library independent of the other crate's concrete types. Put reference CPU implementations needing host math in the test harness. Avoid relying on host-only floating-point methods in the portable code.

Use safe byte conversions such as `u32::from_le_bytes`. Keep packed formats as bytes until a conversion is needed. Encode shader arguments field by field. Let the GPU handle device math. For a portable conversion that needs a half-precision representation, verify the bit-level implementation over all 65536 half encodings against an independent offline oracle, including signed zero, subnormals and ties.

## Dependency decisions

Begin B01 with only workspace members. Add a dependency in the first task that needs it. Document the capability, why standard facilities are insufficient, selected features, target, changes in direct and transitive counts, binary size and the relevant benchmark. Review `cargo tree -e normal,build --target aarch64-apple-darwin` and `cargo tree -d` with the lockfile diff. Disable unnecessary defaults. Avoid dependencies used only for argument parsing, error messages, byte casting, logging or test assertions.

- Use standard library files, threads, bounded channels and TCP/Unix sockets. Read into reusable windows. File-backed [memmap2 mapping](https://docs.rs/memmap2/latest/memmap2/struct.Mmap.html#method.map) requires an unsafe call.
- Use a single reviewed JSON parser for headers, configuration and API data. Validate the safetensors header and checked ranges against independent fixtures. Prefer a proven tokenizer when the reference byte protocol cannot be reproduced exactly with smaller components.
- Evaluate [wgpu](https://docs.rs/crate/wgpu/latest/features) in B07 with only the required standard-library, Metal and WGSL support. It brings transitive dependencies. Measure their cost and validate safe buffer access, dispatch and completion before adoption. Keep native handles and unchecked shader APIs out of Breeze, apart from the [`breeze-msl` exception](#the-unsafe-exception). Block the backend task if no safe adapter meets the contract.
- Gate the HTTP parser behind `serve` and the schema engine behind `structured`. Reuse a maintained framing parser and strict grammar implementation where needed. Keep the default CLI lean. The full release builds a single binary with both features enabled. Verify that disabling them drops their dependency trees.
- Decode pictures with [zune-png](https://docs.rs/zune-png) and [zune-jpeg](https://docs.rs/zune-jpeg), also behind `serve`. They add five crates and 0.4 MB. Leave out their default features: `zune-core`, `zune-inflate` and `zune-jpeg` then forbid unsafe code. `zune-png` and `simd-adler32` keep NEON code, which only touches blocks of 16 and 32 bytes inside slices of a known length. The decoders and Pillow gave the same pixels for all 9,677 pictures of macOS that both can read, and 440,000 damaged files caused no panic. Repeat both tests before an update.
- Keep property-test helpers in dev dependencies. Quint, TLC, the reference runtime and measurement tooling run outside the shipped program.

## Ownership rules

Move request and buffer ownership into the worker. Borrow a prompt or tensor as a slice. On submission move the lease into a ticket. Completion consumes the ticket and returns the lease. Cancellation can stop publication, but the ticket stays live until completion. Share pages by validated slot and generation, with explicit owner and pin counts. A snapshot records only the state needed for replay. Charge every required byte transfer, including a divergent partial page, to the memory plan.

Forbid `unsafe` blocks, functions, traits, implementations and unsafe attributes. Forbid implementing, deriving or invoking `Clone`, including `clone_from`, `Arc::clone`, `Rc::clone`, fully qualified calls and `.cloned()`. Since [Copy requires Clone](https://doc.rust-lang.org/core/marker/trait.Copy.html), Breeze types do not derive `Copy`. Plain primitive values and references remain usable. Do not substitute `to_owned`, `to_vec` or a new allocation to duplicate ownership. Explicit bounded transfers into reserved destinations, such as reading file bytes or updating a state slot, are part of the algorithm. Test their sizes and lifetimes.

## The unsafe exception

`breeze-msl` contains the only first-party `unsafe` block. WGSL has no equivalent of Metal's `simdgroup_matrix`, and wgpu accepts Metal source only through an unsafe call. The [kernels for prompts](../results/muse_glimmer_model.md#matrix-instructions-for-prefill) and for attention need it, both for texts and for [pictures](../results/muse_glimmer_model.md#pictures).

The crate denies unsafe code except in the private function that loads these kernels. All other crates keep `#![forbid(unsafe_code)]`. The source check accepts one `unsafe` in `crates/breeze-msl/src/lib.rs` and rejects a second. The shaders ship with the crate, so callers cannot pass their own source. wgpu does not bounds-check them: callers must follow the shape rules documented on each function.

## Enforcement in B01

The repository [Clippy configuration](../../clippy.toml) lists disallowed methods and types. The bootstrap task enables their lint levels in the workspace and includes `#![forbid(unsafe_code)]` at crate roots. Each member except `breeze-msl` opts into workspace lints with `[lints]` and `workspace = true`.

```toml
[workspace.lints.rust]
unsafe_code = "forbid"

[workspace.lints.clippy]
disallowed_methods = "forbid"
disallowed_types = "forbid"
```

Clippy alone does not catch every derive, inherent method or macro. Add a source check for forbidden identifiers in first-party Rust, including aliases, manual implementations and derives. Review macro expansions and ownership changes. Keep deliberately invalid snippets as text fixtures. Run each fixture through the checks separately and require the intended diagnostic. Include an empty struct deriving Clone, a trait-qualified call, a method call, an iterator adapter, an unsafe declaration and a valid move-only example.

Run these checks on the workspace once B01 lands. Install the bare-metal standard target once with `rustup target add thumbv7em-none-eabi`. Building both libraries for that target catches accidental links to `std`. It does not require a board, a linker or a GPU.

```sh
cargo check --locked --lib --no-default-features --target thumbv7em-none-eabi -p breeze-core -p breeze-models
cargo clippy --workspace --all-targets --all-features --locked --no-deps -- -D warnings
cargo test --workspace --locked
cargo test --workspace --all-features --locked
```

In CI inspect Cargo metadata for every portable member. Reject external normal or build dependencies, including optional ones. Reject direct use of `alloc` in `breeze-core`. Run host tests on Linux and Metal tests on Apple Silicon. The portable check complements runtime tests for bounded allocation, token identity and cancellation.
