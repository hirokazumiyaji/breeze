# Generation and local serving

## Model boundary

The following are intended Rust interfaces. Type aliases here omit crate qualifiers. Use one architecture factory for construction and static dispatch for the active model. Keep device handles out of the transport. The host supplies the validated index, execution adapter and storage. Place allocating session state in the model or host layer.

```rust
trait Architecture {
    type Engine: Model;
    fn load(index: ValidatedIndex, plan: MemoryPlan) -> Result<Self::Engine>;
}
trait Model {
    type State;
    fn start(&mut self) -> Result<Self::State>;
    fn advance(&mut self, state: &mut Self::State, ids: &[TokenId]) -> Result<Logits>;
    fn checkpoint(&mut self, state: &Self::State) -> Result<Checkpoint>;
    fn restore(&mut self, snapshot: &Checkpoint) -> Result<Self::State>;
}
```

An advance consumes a nonempty slice once and returns the next-position logits after its final token. An error invalidates private state. Restore only a complete fenced checkpoint for the same model and precision. Verification uses an additional Qwen4 method returning logits and state boundaries for each candidate position. Keep the normal advance path independent of draft weights.

## Commit protocol

1. Tokenize once, including the generation suffix. Reject empty raw input and any request whose prompt plus output allowance exceeds context. Prefill unmatched input in chunks of at most 128. A chunk split cannot change positional, convolution or n-gram semantics.
2. Intersect valid model IDs and any grammar mask. Reject an empty intersection. In greedy mode choose the largest finite permitted logit, breaking ties by smallest ID. Treat non-finite model values as numerical errors. At a legal stop marker finish without displaying the marker. Count sampled stop IDs in completion usage and keep them separate from visible content.
3. For an ordinary selection, consume the token into the target state before publishing it. Advance the grammar once for each committed output ID. For a forced span consume the complete span in causal order with the same model, batching positions where possible. Check output budget, cancellation and stop conditions at every position.
4. Keep partial UTF-8 bytes until a full character is available. Never emit invalid bytes. At length termination discard only an incomplete trailing character and report `length`. On normal text completion require a valid final byte sequence. Return usage and release all active resources after the final fence.

### Verified drafting

Use the [Qwen4-family draft implementation](https://github.com/vllm-project/vllm/blob/124580b75b3a566506360a762409194b7fede2e0/vllm/models/qwen4_exp/nvidia/mtp.py) as a wiring reference. Validate against the actual checkpoint and draft traces. Normalize prior target streams and the next committed embedding separately, project the hidden branches with shared weights, inject the projected embedding, run the draft layer and mixer and score using the shared output head. During prefill align each preceding hidden state with the next token. Track a separate draft KV/index cursor. Missing or incompatible draft weights reject explicit MTP mode.

Start with depth one and test depth two on BalancedFast. Save the committed cursor, target logits, recurrent and convolution states, index tails, page table, draft history and grammar checkpoint. Write speculative changes into private state. Score candidate zero against the saved target logits, then candidate i against the target output **after candidate i−1**. Apply the grammar mask at each corresponding prefix. Only a consecutive prefix of exact target choices may commit.

On the first mismatch discard the speculative branch, restore the checkpoint, replay accepted IDs and consume the target replacement. Align the draft history to the corrected target sequence. On full acceptance adopt the private target state and its next logits. Stop at the first legal termination or length limit. Publish once after reconciliation. Rejected IDs never enter usage, streaming or the radix tree. A cancelled batch drains without publishing further IDs. Record draft count, acceptance, replay work and energy per committed token. Disable speculation by default until it wins the combined gates.

### Structured responses

For the optional `structured` feature, evaluate [llguidance](https://docs.rs/llguidance/latest/llguidance/) with the exact raw token-byte mapping. Accept a strict first subset of object schemas with required named properties, closed objects, nested objects, arrays with bounded length, strings, booleans, integers, numbers and enums. Reject unknown keywords, external references, recursion, unsupported unions and unbounded arrays up front. Limit schema bytes to 64 KiB and depth to 16. Validate the final parsed value independently. A grammar may restrict EOS to an accepting state. Forced output is safe only when there is exactly one legal next **token ID**, accounting for alternative tokenizations and EOS. Limit a forced batch to 32 IDs. Do not speculate across a forced span until draft state is synchronized.

For tools with Qwen, support one function call per reply. Compile each name and its parameter schema into a corresponding branch. For `required` constrain the next answer to a call. For `auto` allow a normal answer or the pinned protocol's tool-opening marker, then constrain the selected call. Encode the native Qwen delimiters and parameter values with a protocol adapter. Convert the completed call to the API's name and JSON-string arguments. Support an explicit named choice and `none`. Reject simultaneous tools and a response schema. Match each tool result to a prior call ID. Never execute a function inside Breeze. Buffer constrained content until final validation. A length limit mid-object returns `length` with no claimed valid object or partial call.

No grammar constrains the calls of Muse. It writes them in its own format, several per reply if it wants to. Convert each value by the type that the parameter schema declares and leave the check of the arguments to the client. Return a call that does not follow the format as text.

## CLI surface

Resolve model arguments as local directories. Examples assume those directories exist in the working directory. All commands below are planned interfaces.

```bash
breeze run ./Qwen4-35B-A3B -p "Hello" --max-tokens 128
breeze run ./Qwen4-35B-A3B
breeze convert ./Qwen4-35B-A3B --recipe mixed --output ./qwen-mixed
breeze bench ./Qwen4-35B-A3B --prompt-len 4096 --gen-len 256 --json
breeze serve ./Qwen4-35B-A3B --max-mem 18G --offload-ple --uds /tmp/breeze.sock --idle-evict 10s
```

Use `--context 8192`, `--idle-evict 10s` and temperature zero by default. `run` stops after `--max-tokens 256`, while a request to `serve` without a limit may fill the context. `--offload-ple` forces EcoStream's PLE policy. `--mtp-depth 0|1|2`, `--prefix-cache` and `--kv bf16|q8` select explicit experiments. Default to 0, off and bf16. With `--prefix-cache`, `serve --disk-cache SIZE` also keeps the KV cache of the first message of a prompt, its instructions, on disk. It is off by default. Write nothing else of a conversation to disk, and let only the owner open the folder. `--reasoning-effort low|medium|high|xhigh` sets how long Muse reasons and defaults to `xhigh`, like the official chat template. Report unavailable build features in help and reject requests for them explicitly. A non-source artifact requires `--allow-lossy` in run, bench and serve. Treat Q8 KV the same way. Report the exact policy on startup. Invalid arguments exit 2 and runtime failures exit 1. Diagnostics and private reasoning go to stderr. Without a prompt, read one line per user turn, retain assistant history and end on EOF. Ctrl-C cancels the active generation.

## Transport contract

The optional `serve` feature uses standard-library listeners, a bounded pool of connection handlers and one shared, reviewed HTTP/1.1 parser. Reject conflicting length headers, unsupported transfer encodings and oversized headers before reading the body. Serve HTTP on `127.0.0.1:8080` by default. With `--uds PATH` alone serve HTTP over that Unix socket only. An explicit loopback `--listen` plus `--uds` enables both. Refuse non-loopback TCP, occupied socket paths and symlinks. Create the socket with owner-only access and unlink only the same socket inode created by this process after shutdown.

* `GET /v1/models` returns one list entry with the loaded ID. `GET /health` returns 200 when ready and 503 when unavailable.
* `POST /v1/chat/completions` supports the [Chat Completions](https://developers.openai.com/api/reference/resources/chat) subset below. Require the loaded model ID and optional system messages followed by text user/assistant turns and matched tool messages. Content is a string or a list of text parts. An assistant message may include the `reasoning_content` of an earlier reply. Accept `reasoning_effort` for models that reason, `n=1`, `temperature=0`, positive `max_tokens` or `max_completion_tokens` exclusively, `stream` and strict `response_format.json_schema`. For Muse, accept `tools`, `parallel_tool_calls` and a `tool_choice` of `auto`, `none` or one function. Ignore the hints `stream_options` and `prompt_cache_key`. Reject unsupported fields explicitly.
* A complete response contains `id`, `object=chat.completion`, Unix `created`, `model`, a single indexed assistant choice, `finish_reason` and prompt/completion/total usage. The message has a `reasoning_content` when the model reasoned in private. Tool calls have a unique ID, type `function`, name and JSON-string arguments. Finish reasons are `stop`, `length` and `tool_calls`.
* Streaming sends UTF-8 SSE `data` records separated by a blank line. Use a stable ID, `object=chat.completion.chunk`, role delta, `reasoning_content`, content or validated indexed tool delta, terminal finish reason and one `data: [DONE]`. After headers, send one error event then close on failure. Never send a successful finish after an error.
* Limit bodies to 1 MiB, the waiting queue to eight and each response channel to 16 events. A dedicated inference thread owns the request receiver. A full channel suspends further generation. A disconnected receiver cancels work. Read from the connection until the reply is complete, so that a client that leaves is noticed even while there is nothing to send. A client that closes only its sending side has left, too. On shutdown stop admissions, fail queued requests, drain active work and close listeners.

```bash
curl --unix-socket /tmp/breeze.sock http://localhost/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":32,"stream":true}'
```

Before streaming, return JSON shaped like `{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"Prompt and output exceed context","param":"max_tokens"}}`. Use 400 for syntax, context or feature errors, 404 for a different model, 413 for body size, 429 for queue saturation, 503 for pressure or shutdown and 500 for computation failures. Keep prompts, tool inputs and completions out of default logs.
