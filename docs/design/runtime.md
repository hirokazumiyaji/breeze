# Runtime and memory design

## Admission

At startup query `/usr/sbin/sysctl -n hw.memsize` using `std::process::Command`. Parse a checked byte count. Use the safe adapter and host inventory to identify the Metal device, unified memory and supported limits. Record GPU core count from macOS hardware inventory when available. Unknown core count is explicit. Do not infer it from threadgroup width. Select EcoStream for M2 Pro with 32 GiB, BalancedFast for M3 Max with 48 GiB and 40 cores. Require an explicit supported profile and cap for other Apple Silicon devices and mark results unqualified. Refuse a missing unified-memory Metal device at inference startup.

Use the [profile table](../breeze_rust_metal.md#scope-and-budgets). Clamp neither an invalid option nor an oversized request silently. Reject caps above the profile maximum or physical RAM minus minimum reserve. Use the lower of the profile cap and a reported device working-set limit as the GPU budget. Record when no independent working-set limit is available. Check individual buffer and binding limits separately. All sizes are checked unsigned byte counts.

```text
planned_peak = nonoverlapping_weight_windows + active_PLE_windows
             + scratch_arena + transfer_slots + active_state
             + draft_state + speculative_copies + cache_pool
             + host_buffers + process_headroom
headroom     = max(512 MiB, measured_empty_process_peak + 256 MiB)
admit        = planned_peak <= cap and GPU_subtotal <= device_limit
```

Count distinct backing storage once, including rounded sizes. The arena includes activations and scratch. Cache pool bytes include all reserved K/V pages, index pages and saved snapshots. Active state excludes those pages. Charge copied Metal staging separately from the host read window. Compute peak over overlapping lifetimes, including a pending dispatch during cancellation. Emit component values on both success and refusal.

### Capacity examples

* At 35 billion parameters, raw BF16 is about 65.2 GiB before PLE and MTP. Four-bit groups of 64 with four metadata bytes need about 18.34 GiB for the same count. Three-bit groups need 14.26 GiB. These estimates omit padding, higher-precision tensors and buffers. Calculate the real sizes from the index.
* Thirty GDN matrices alone cost `30 × 32 × 128 × 128 × 4 = 60 MiB` per sequence or full snapshot. Add convolution histories, PLE and index state explicitly. A snapshot per 16 tokens would waste most of the budget.
* Ten QSA layers hold `10 × 2 × 2 × 256 × 2 = 20480` bytes per token in BF16, or 80 MiB at 4096 tokens. Q8 with a two-byte scale per 32 values uses 10880 bytes per token, or 42.5 MiB at 4096. Both exclude the index, tails and page headers. Sparse selection reduces reads. It does not bound stored history.

### Weight movement

Start with a fixed 64 MiB source window and two 64 MiB shared upload slots. Read whole rows with `FileExt::read_exact_at` into borrowed, initialized storage. Split matrices into tiles that respect the GPU binding limit. Reject an unsupported row larger than a slot. Account for backend staging storage as well as the source and destination. Retain only a measured hot set in the remaining weight budget. Stream other projections tile by tile. Route before fetching expert blocks. Group prefill rows by expert ID and scatter to the original token order. Never drop a selected expert on a miss. Track bytes read, page faults, slot waits and bytes reused.

Both profiles use a separate PLE file reader. EcoStream uses a bounded worker with one chunk of lookahead, at most 32 MiB of page-aligned PLE windows and two small gather buffers. Gather only the 16 rows for each known token, deduplicate page reads and restore head order. Overlap reads with earlier layers. BalancedFast may reserve up to 256 MiB for the same windows and admit draft verification. Reserve the chosen maximum upfront. No unknown future ID can enter committed history. A prefetch miss waits for the exact data. Additional I/O and SSD energy may prevent BF16 streaming from qualifying. Measure this before assuming it is useful.

Check application reservations at admission, before each chunk and at completion. Use a safe macOS metrics provider for process observations every 50 ms during active work. Read its most recent sample without spawning processes on the hot path. Record unavailable fields explicitly and require external measurement of RSS and physical footprint for qualification. Track system pressure, swap deltas, Metal allocated bytes and system wired bytes separately. Never sum overlapping OS and Metal counters. At 90% of the cap, stop prefetch and evict unpinned cache entries. On critical pressure, a sampled breach or an unsatisfiable reservation, stop admission, drain outstanding work and return `BudgetExceeded`. Retain the peak as a failed run. At idle, arm one timer after the last worker and prefetch completion. After 10 s release idle snapshots and drop unneeded host windows and device buffers once their tickets finish. Re-admit before reallocation. Recheck the generation of the timer before release. Record released bytes and RSS after 1 s and 10 s. Reclamation timing is OS-controlled.

## Metal execution

Follow the [Rust boundaries](rust.md). In the initial safe-adapter trial, select the Metal backend explicitly, embed WGSL sources with `include_str!` and create validated pipelines once at startup. Reject unsupported device limits and shader features before allocation. Encode packed weights as aligned u32 words and pad final buffer reads. Preserve the logical byte length. Decode BF16 in FP32 and use explicit rounding at the reference boundaries. Encode parameters with little-endian integer fields. Surface shader name, command status and error description on failure.

Use one queue and one ordered sequence of encoders per worker. A dispatch owns its buffer handles, page pins and upload slot until its completion callback. Retire slots in submission order. A CPU reader waits for completion and a CPU writer acquires a free slot. Explicitly order dependent writes and reads across encoders. Never release resources just because a client disappeared. Limit the in-flight command count to two for transfer overlap. The first implementation may wait between dependent steps.

For each scratch buffer compute first producer, final consumer and required binding size and offset alignment from the adapter limits. Sort by first use then stable ID. Reuse the lowest aligned gap only after the previous last consumer, including cross-command synchronization. Allocate one storage buffer as a scratch arena at startup. Reject a plan exceeding the supported buffer size. Bind validated ranges and keep writable ranges disjoint within a dispatch. Keep persistent state outside it. Precreate views and pipelines. Assert zero new scratch buffers, arena growth or per-token weight allocations after warm-up. Command objects, event serialization and transport buffers have separate bounded lifetimes.

Use one workgroup per output row as the first GEMV mapping. Stride over inputs by lane and reduce in FP32 in a fixed tree. Mask tail lanes before any read. Bind weights, input, output and a constant parameter block in slots 0–3. Pass rows, columns, byte stride and group size as four u32 fields. Use separate pipelines by encoding. Test fused RMSNorm/projection, four-stream injection and GDN updates against their unfused equivalents. Trial tiled multi-row prefill and verification with safe subgroup operations only where supported. Measure M3 threadgroup storage and occupancy with GPU counters. Select by full-job energy and latency after parity, with no assumption that a larger fusion wins.

## Hybrid prefix storage

The model owns a sequence state containing the absolute cursor, GDN matrices and convolution histories, PLE IDs and history, QSA compressed keys and tail, K/V page table and the last target streams needed for logits. Keep draft state separate. A page spans 16 consecutive positions in one layer. Allocate by `(slot, generation)` to reject stale handles. Immutable full pages can have multiple owners. Allocate a private partial page on divergence. Pins for in-flight work outlive the request. Free a page only at zero references and zero pins.

For experimental Q8 store groups of 32 consecutive channels with `scale = f16(max(abs(x))/127)` and signed codes rounded to nearest even in [-127,127]. Use zero codes for all-zero groups, reject other zero or non-finite scales. Keep the indexer and recurrent state at reference precision. Treat FP8 as a separately evaluated alternative only if a specific format and accuracy case justify another kernel.

Key the radix tree by model and tokenizer hashes, weight and KV encodings, numerical kernel policy, positional settings, draft mode and exact prompt token IDs. Compare actual IDs after a hash match. Split edges on first divergence. Checkpoint only at complete 512-token boundaries during prefill, initially keeping at most four checkpoints within the cache reservation. Each node references an immutable page chain and a matching complete hybrid snapshot. Include aligned draft history when enabled. Prompt cache entries contain no response grammar or client state.

On lookup take the longest complete matching checkpoint. Restore its state and consume the suffix. At an exact hit project the stored final streams without replaying the last token. If no complete checkpoint fits, start at zero. Never combine KV from one length with GDN from another. Evict least-recently-used unborrowed snapshots, release page ownership, prune empty edges and retry admission once. Publish only after successful prefill fences. A cancelled or failed computation cannot publish speculative state.
