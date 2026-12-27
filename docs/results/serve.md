# Local serving evidence

## Implementation

- `breeze-cli` gains the `serve` feature (enabling `structured`).
- `api.rs`: standard-library HTTP/1.1 framing parser (one reviewed parser),
  rejecting conflicting Content-Length values, unsupported/ambiguous
  Transfer-Encoding, malformed headers/request lines,
  header/body limits (16 KiB/32 MiB), and JSON request validation (model id,
  messages/roles/content, max_tokens conflict, `temperature` from 0 to 2, `top_p`
  from 0 to 1, only n=1, stream boolean, allowed top-level/message fields only). Typed API errors map to
  400/404/413/429/499/500/503; completion envelope includes choices, terminal text,
  tool calls, finish_reason and usage.
- `sse.rs`: SSE chunk rendering and `collect_sse(&str)` aggregating content,
  tool call IDs/names/arguments, finish reason, usage, errors and done markers;
  chunks use indexed tool deltas, no non-standard top-level fields, and
  post-header errors emit `data:` + `ApiError::render()` JSON.
- `serve.rs`: `ChatBackend` trait, single-worker bounded `ServeWorker` (one
  backend lock, max queue, active accounting, admission permit taken before
  streaming headers so full queues return HTTP 429 even for `stream:true`),
  `WorkerBackend` over `generate::Worker<LoadedModel>` for `breeze serve`
  (chat messages encoded, greedy generation unless the request sets a
  temperature, stop tokens, decoded visible text,
  usage/finish mapping), loopback TCP and Unix-socket
  listeners, loopback-only TCP listener validation, private UDS permissions
  (0o600), stale-socket recovery (connect refused -> dev/ino recheck -> unlink;
  live sockets, regular files and symlinks are refused), owned-socket inode
  check on shutdown, HTTP routes
  `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, streaming SSE
  with cancellation when a sink write fails, nonstream JSON, error envelopes,
  and pre-header/post-header error handling, loopback Host/Origin/Content-Type
  checks; `run_cli` parses `--listen`/`--uds`/run options and loads the model.
  `main.rs` wires the `serve` subcommand.
- `breeze_diagnostics: true` is accepted in chat requests; non-streaming JSON
  and the final SSE chunk carry `breeze_diagnostics` with `prompt_ids`,
  `output_ids`, `prefill_ns`, `ttft_ns`, `decode_ns` and `total_ns`. The flag
  is rejected unless boolean. These diagnostics are outside timing and are used
  by `tools/bench/measure.py` for token-ID capture and phase timing.
- Tests in `crates/breeze-cli/tests/serve.rs` (10 feature tests) use a mock
  `ChatBackend`; the HTTP/API/SSE/worker paths are real. Stale-socket reuse,
  live-socket refusal and symlink refusal are tested; streams assert role
  appears once in the first data frame; shutdown waits without a timeout and
  the test asserts it does not finish while a request is still active.

## Evidence

Run `cargo test -p breeze-cli --features serve,structured --test serve`:

- acceptance `assert_eq!(collect_sse(&reply)?.done_count, 1)` passes over TCP;
- TCP and UDS serve the same nonstream transcript (identical terminal fields
  after stripping only id/created) and the same streaming content/tool choice/
  finish/usage, with UTF-8 content and tool call arguments preserved;
- UDS mode is 0o600, removes the owned socket only when dev/inode match (a
  replacement file is kept); stale refused sockets are reused, while regular
  files, symlinks and live sockets return `SocketExists`;
- split TCP writes across a multibyte request body and UTF-8 response content
  are reassembled correctly;
- HTTP parser rejects conflicting lengths, non-digit content lengths, whitespace
  in header names, chunked/ambiguous transfer encodings, oversized headers and
  bodies (400/413); Origin/non-loopback Host/wrong Content-Type are rejected
  (400) and `[::1]:8080` Host is accepted; split UTF-8 cuts inside a multibyte
  request character; streaming full-queue returns 429; streaming tool arguments
  are asserted;
- error mappings 400 (invalid JSON), 404 (model/route), 413 (large body),
  429 (full queue), 500 (backend error), 503 (backend pressure) and post-header
  streaming failure emits exactly one SSE error event, no finish reason and no
  `[DONE]`, with partial content;
- full queue returns 429 while one request blocks and returns to active 0 after
  release; worker sink-closure cancellation is observed by the backend and
  active count returns to 0 (no leaked leases);
- shutdown joins accept loops; socket ownership tests pass;
- validation edge test covers null content, misplaced system message, empty
  user content, missing turns, temperature/n rejection, max_tokens/
  max_completion_tokens naming and conflict, trailing request-line tokens,
  overlong/trailing-slash/dot socket paths and long-parent temp SUN_LEN
  rejection (InvalidConfiguration), model ID
  derivation from a symlink and `.`, and `--idle-evict` rejection.

## Limits and blocked evidence

- Slow receiver/disconnect over a real socket is exercised at the worker sink
  closure level (`emit` returning false sets cancellation) rather than with a
  wall-clock slow TCP reader. `WorkerBackend` streams decoded content increments
  per committed token, but the underlying model implementation is still the
  Qwen4 architecture; Muse Glimmer 1.5 support requires a model port. `run_cli`
  has no signal handling/shutdown path and runs forever; shutdown drain/unlink
  is exercised in tests only.
- No channel, thread pool, connection limit or overall request deadline; one
  unbounded thread is spawned per connection; accept loops poll a nonblocking
  listener every 5ms (idle wakeups, not blocking-accept energy optimal);
  requests already waiting on the backend lock are not failed on shutdown;
  rejected (413) request bodies are not drained; request parsing may repeat and
  copy the body; connection thread spawn failures drop the connection and are
  not surfaced. `run_cli` rejects `--prompt` and `--max-tokens` (per-request
  max_tokens default 256 is used), and repeated `--uds`/`--listen` flags error.
  503 from memory pressure is currently only returned by the mock backend; the
  real WorkerBackend maps non-context/non-cancel GenerateError failures to 500.
  `RunningServer` shares worker/shutdown via per-server `Box::leak` references
  because the Rust policy forbids `Clone`/`Arc::clone`;
  those allocations are bounded per server process and not reclaimed. The
  startup policy report required by the serving design (profile/context/KV/cap)
  is not printed on startup; only listen addresses are reported.
- Tool serving is not implemented: requests with `tools`, `tool_choice`,
  `response_format`, tool roles, or per-message `tool_calls`/`tool_call_id` are
  rejected with 400 (message tool roles too). Request bodies without max_tokens
  default to 256 generated tokens. No end-to-end test against the
  synthetic checkpoint/WorkerBackend and no real/full Qwen4 model, latency,
  memory-pressure, or hardware measurements are claimed.
- The UDS private-bind temp directory is created beside the target (atomic
  `DirBuilder::mode(0o700)`) with a short `.bz-PID-N/s` name and cleaned on
  setup error. Both the target path and `<parent>/.bz-PID-N/s` must fit within
  the OS SUN_LEN limit, so a target filename can be long only if its parent is
  short enough for the temporary name; the error names the target and parent
  directory too long. A stale socket whose connect is refused is unlinked after
  a dev/ino recheck; a race remains between that recheck and unlink. On macOS a
  live server with a full listener backlog can also refuse connections, so an
  overloaded live socket can be mistaken for stale and removed. Regular files
  and symlinks are refused; live sockets are refused except that macOS backlog
  case. The run_cli precheck creates and removes a 0o700 probe directory beside
  the socket path to test writability before model loading; a TCP bind probe is
  made before loading but is released before start rebinds, leaving a small
  bind race. TCP Host
  checking accepts IPv4/IPv6 loopback and localhost; UDS skips Host checking;
  Origin is always rejected; POST requires exact case-insensitive
  application/json media type. `--max-tokens` as a serve default is rejected
  rather than silently ignored.

## Checks

- `cargo test -p breeze-cli --features serve,structured --test serve` (9)
- full workspace locked tests both modes, clippy all-targets/all-features,
  bare-metal, Linux Metal, policy and Python suites
