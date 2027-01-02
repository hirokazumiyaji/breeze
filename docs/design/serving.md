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

No grammar constrains the arguments that Muse writes. It has its own format for calls and writes several per reply if it wants to. The header of a call names the function, and the text repeats that name. Do not let the model choose this beginning of the text, because it sometimes gets it wrong. Convert each value by the type that the parameter schema declares and leave the check of the arguments to the client. Return a call that does not follow the format as text. Clients may add the default of a parameter that the model left out, as Claude Code does with `replace_all`. So let the ID of a call end with the number of arguments that the model wrote. If just as many come back that differ from their default, leave the others out, because only the text that the model wrote matches the cache.

Give Muse all texts as they are, and encode them without looking for special tokens. The official chat template adds a space to `<|`, `<image>` and `<video>` instead, so that nobody can write special tokens. A coding agent then reads something else than the file has, fails to edit such lines or writes the space into the file.

## CLI surface

Resolve model arguments as local directories. Examples assume those directories exist in the working directory. All commands below are planned interfaces.

```bash
breeze run ./Qwen4-35B-A3B -p "Hello" --max-tokens 128
breeze run ./Qwen4-35B-A3B
breeze convert ./Qwen4-35B-A3B --recipe mixed --output ./qwen-mixed
breeze bench ./Qwen4-35B-A3B --prompt-len 4096 --gen-len 256 --json
breeze serve ./Qwen4-35B-A3B --max-mem 18G --offload-ple --uds /tmp/breeze.sock --idle-evict 10s
```

Use `--context 8192` and `--idle-evict 10s` by default, and [choose tokens](#choosing-tokens) as the model file recommends. `run` stops after `--max-tokens 256`, while a request to `serve` without a limit may fill the context. `--offload-ple` forces EcoStream's PLE policy. `--mtp-depth 0|1|2`, `--prefix-cache` and `--kv bf16|q8` select explicit experiments. Default to 0, off and bf16. With `--prefix-cache`, `serve --disk-cache SIZE` also keeps the KV cache [on disk](#requests-that-share-the-model). It is off by default, because conversations are private and take much space. Let only the owner open the folder. `--reasoning-effort low|medium|high|xhigh` sets how long Muse reasons and defaults to `xhigh`, like the official chat template. Report unavailable build features in help and reject requests for them explicitly. A non-source artifact requires `--allow-lossy` in run, bench and serve. Treat Q8 KV the same way. Report the exact policy on startup. Invalid arguments exit 2 and runtime failures exit 1. Diagnostics and private reasoning go to stderr. Without a prompt, read one line per user turn, retain assistant history and end on EOF. Ctrl-C cancels the active generation.

## Choosing tokens

The model scores all tokens. The CPU chooses the next one from the 64 best.

* **Settings.** A request may set `temperature` and `top_p`. The model file recommends what to do otherwise, for Muse a temperature of 1 and a `top_p` of 0.95. Without a recommendation, or with a temperature of 0, take the best token.
* **Guesses.** The draft model chooses its guesses in the same way from its own candidates. If the model wants a guess less often than the draft model makes it, take it only in that proportion. Otherwise take it always. In place of a rejected guess, choose among the tokens that the draft model guesses too rarely. So guesses [do not change](https://arxiv.org/abs/2211.17192) how likely each reply is. Copies of earlier text need no such rule, because they do not depend on chance.
* **Repetition.** The model may get stuck in a passage and repeat it until the reply reaches its limit, even with the recommended settings, because each round makes it surer. From the third round on, lower the score of the token that goes on by d · n / 256. Here, n is the number of repeated tokens, and d is the negative logarithm of the probability that the model gave them all together. A repetition that somebody asked for, such as a table of zeros, is likely from the start. Then d is almost zero, and nothing changes. Do this at a temperature of 0, too, because some agents ask for it.

## Requests that share the model

With `--prefix-cache`, Muse works on several requests at the same time. Everything else answers one request after the other. Keep the rules apart from threads and the GPU, so that they can be tested alone.

* **Turns.** A turn is one call of the model. After it, a request lets others go first for as long as the turn took, times the thousands of tokens that it still has to read or has already written. The request whose pause ends first goes next. So short requests end soon, and a long prompt goes on however many of them come. The time that a request has used before does not count. Otherwise a short reply would pay for its long prompt.
* **Replies.** In a pass, the model reads all its weights once. This takes much longer than the work for each of up to eight tokens. So when a reply goes next, up to seven others that are ready go on in the same pass, in the order of their turns. They share the eight tokens and the time of the pass evenly. The share of a reply has its last token and guesses for the next ones. The thread of the request that goes next runs the pass for all. An error in it ends all requests that take part.
* **Patience.** After a pass, the replies need about a millisecond to send their tokens. The next pass waits for them, but not for longer than 20 ms. So a client that does not read its reply does not hold up the others.
* **Tiles.** The KV cache consists of tiles of 64 positions. Each text has a table of its tiles, and the kernels look up every position in it. Texts with the same beginning use the same tiles. A full tile never changes while a text uses it. The last tile of a text often has room left. Only one request can fill it, so the first one that goes on with the text of an earlier request takes this tile over. Others read its tokens again.
* **Window.** 39 of the 52 layers only see the last 2,048 tokens of a text, and so does the draft model. With a place for every tile, they take 82% of the KV cache. So if the disk cache has room for a whole context, give them places for 32,768 tokens of all texts together. A running request keeps the tiles that its next pass sees. Of the others, the least recently used one loses its place first. A request can only go on where these layers have all that they see from there, or where the disk has it. So it starts after the last such place, and takes from the disk only what the layers have lost. All of this must be complete before another request can use the tiles.
* **Reading once.** Before each turn, a request takes over what others have read of its prompt in the meantime. The model gets only the tokens after that.
* **Tokens of Muse.** Muse sometimes splits a text in another way than the tokenizer, mostly code with many symbols. The next prompt repeats the text, and the cache only has the tokens that Muse wrote. So keep them for the last 100 of these texts, and use them for the same text in the same place of later prompts. Elsewhere, such as in the header of an earlier call to the same tool, the cache has the usual tokens. With a disk cache, keep this list there, too.
* **Room.** Promise each request its prompt and up to 8192 tokens of reply. Give it a tile only if all requests can still get what they were promised, one after another. Otherwise it waits until one of them ends. A prompt gets all its tiles at once, because prompts that wait for each other would only take room. A longer reply gets more as long as this is safe, and ends with `length` if it is not. The tiles come from the texts of earlier requests, the least recently used one first and from its end.
* **Rest.** If others use the model too, a text keeps its room for five seconds after a reply. The next request of an agent usually follows within this time and needs more room than the last one. So a request that takes room meanwhile leaves as much again for each text that rests. Without these rules, agents whose conversations do not fit into the cache together would push each other out during every tool call.
* **Readiness.** macOS takes memory away from a GPU that has done nothing for a second, and the next request would have to wait for it. So while no request runs, let the GPU read a few bytes of the weights and the KV cache every half second. Stop five minutes after the last request, so that other programs can have the memory.
* **Disk.** With a disk cache, write what the model reads and writes to the disk in blocks of 256 tokens, each as soon as it is complete. One thread writes the blocks of all requests, so that those of a text come in order and the model does not wait for the disk. A later prompt takes from there what has left the memory, for each kind of layer only what it needs. The name of a block is a hash of all tokens up to its end, so texts share the blocks before their first difference. Above the limit, delete what was not used for the longest time, and the end of a text before its start. Do not write a block if the one before it is not there. Otherwise conversations that fit into the memory but not on the disk would replace each other there in every request.
* **Failure.** After an error, forget the texts of earlier requests. After a panic, refuse new requests until a restart.

## Pictures

If the encoder for pictures lies next to the model, `serve` loads it when it starts, and requests to all three APIs may have pictures. Refuse to start if the file is broken, because whoever puts it there wants to use it.

* **Files.** Take PNG and JPEG files in base64, alone or as a data URL. Do not fetch addresses, because a local server should not reach the network for a client. Refuse a file that is cut off or broken, because the decoder would show the rest in black or gray. Refuse more than 8,000 pixels on a side before decoding, because a small file may unpack to gigabytes. Put transparent pictures on white, because most of them have dark text. Ignore the orientation in a JPEG file, and take the first frame of an animation.
* **Size.** A token covers 28 × 28 pixels. Shrink a picture to 2,048 tokens if it has more. This is a compromise. With the 4,096 of the official limit, Muse read [small letters on a full screen](../results/muse_glimmer_model.md#pictures) without a mistake, but its answer began after 20 instead of 12 seconds.
* **Place.** A picture goes directly between the texts around it, as in the official template.
* **Cache.** In a prompt, numbers stand for the tokens of a picture. They come from the SHA-256 of its file. So the KV cache treats a picture like a text, in memory and on the disk. Clients repeat all pictures of a conversation in each request. Decode them every time to find out how many tokens they have, but run the encoder only for those that the cache does not have completely. Then drop its result, which takes 27 KB per token. So another conversation about the same picture runs the encoder again, because conversations share whole blocks of 64 tokens, and the block with the end of the picture also has the beginning of the question.
* **Unusable pictures.** Chat completions return an error that says why. The clients of the other two APIs are agents, and they would repeat the picture and get the error until the conversation is lost. So put a note with the reason in its place, such as `[image left out: it is neither PNG nor JPEG]`.
* **Turns.** The encoder does all of a picture at once, so other replies pause meanwhile.

## Transport contract

The optional `serve` feature uses standard-library listeners, a bounded pool of connection handlers and one shared, reviewed HTTP/1.1 parser. Reject conflicting length headers, unsupported transfer encodings and oversized headers before reading the body. Serve HTTP on `127.0.0.1:8080` by default. With `--uds PATH` alone serve HTTP over that Unix socket only. An explicit loopback `--listen` plus `--uds` enables both. Refuse non-loopback TCP, occupied socket paths and symlinks. Create the socket with owner-only access and unlink only the same socket inode created by this process after shutdown.

* `GET /v1/models` returns one list entry with the loaded ID. `GET /health` returns 200 when ready and 503 when unavailable.
* `POST /v1/chat/completions` supports the [Chat Completions](https://developers.openai.com/api/reference/resources/chat) subset below. Require the loaded model ID and optional system messages followed by user/assistant turns and matched tool messages. Content is a string or a list of texts and [pictures](#pictures). An assistant message may include the `reasoning_content` of an earlier reply. Accept `reasoning_effort` for models that reason, `n=1`, a `temperature` from 0 to 2, a `top_p` from 0 to 1, positive `max_tokens` or `max_completion_tokens` exclusively, `stream` and strict `response_format.json_schema`. For Muse, accept `tools`, `parallel_tool_calls` and a `tool_choice` of `auto`, `none` or one function. Ignore the hints `stream_options` and `prompt_cache_key`. Reject unsupported fields explicitly.
* `POST /v1/messages` runs the same requests in the [Messages API](#messages-api), which Claude Code uses.
* `POST /v1/responses` runs them in the [Responses API](#responses-api), which Codex uses.
* A complete response contains `id`, `object=chat.completion`, Unix `created`, `model`, a single indexed assistant choice, `finish_reason` and prompt/completion/total usage. The message has a `reasoning_content` when the model reasoned in private. Tool calls have a unique ID, type `function`, name and JSON-string arguments. Finish reasons are `stop`, `length` and `tool_calls`.
* Streaming sends UTF-8 SSE `data` records separated by a blank line. Use a stable ID, `object=chat.completion.chunk`, role delta, `reasoning_content`, content or validated indexed tool delta, terminal finish reason and one `data: [DONE]`. While a request waits for its first token, send the headers and a comment every five seconds, because many clients give up after five minutes without a word. After headers, send one error event then close on failure. Never send a successful finish after an error.
* Limit bodies to 32 MiB and the requests to nine at the same time. The thread of a request writes its reply, so a client that does not read suspends it. Give up after five seconds. A client that leaves cancels its request. Read from the connection until the reply is complete, so that a client that leaves is noticed even while there is nothing to send. A client that closes only its sending side has left, too. On shutdown stop admissions, drain active work and close listeners.

```bash
curl --unix-socket /tmp/breeze.sock http://localhost/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":32,"stream":true}'
```

Before streaming, return JSON shaped like `{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"Prompt and output exceed context","param":"max_tokens"}}`. Use 400 for syntax, context or feature errors, 404 for a different model, 413 for body size, 429 for too many requests, 503 for pressure or shutdown and 500 for computation failures. Keep prompts, tool inputs and completions out of default logs.

### Messages API

`POST /v1/messages` supports the part of the [Messages API](https://platform.claude.com/docs/en/api/messages) that Claude Code needs.

* **Requests.** Accept any `model` and return its name in the reply, because Claude Code uses several names. Read `system`, `messages`, `tools`, `tool_choice`, `max_tokens`, `stream`, `temperature`, `top_p`, `thinking` and `output_config.effort`. Messages consist of texts, [pictures](#pictures), thinking, calls and results. In place of anything else, such as a PDF file, tell the model what was left out. Ignore unknown fields, because each version of Claude Code sends others. Refuse `stop_sequences` and a `tool_choice` of `any`, because the reply would not do what the client asked for.
* **Effort.** Muse always reasons. Use `low` for a request without `thinking` and `xhigh` for the effort `max`.
* **Beginning.** The cache only helps prompts that begin in the same way. So leave out the billing header in `system`, which differs in each conversation. Refuse messages with the role `system` in the words of the original service. Claude Code then sends their text as reminders before the question. Some of them change in each conversation, such as the output of hooks, the date and the state of Git. Move those that the next conversation in the folder has, too, to a second system message, and those that change more often behind the others: first the lists of agents, skills and tools, then `CLAUDE.md` and the folder. The section about notes in `system` names a folder of the project, so move it there as well. Do this for the first message only, because the beginning of a conversation must stay the same. But when Claude Code sums up a conversation in the middle of its work, the lists come with the message after the summary, before the question or behind the result of the last tool. Move them from there, too, and each kind only once, because the result may show a file with such reminders.
* **Later tools.** Leave tools with `defer_loading` out of the list in the prompt. When the client loads one, its result only has a `tool_reference`. Put the definition of the tool there. Do this for tools from the list in the prompt, too, because the model may search for a tool that it has already.
* **Replies.** Send reasoning as `thinking` with an empty signature. End the block of each call at once, so that the client can run it while the model writes the next one. `input_tokens` are the prompt tokens that the model had to read, and `cache_read_input_tokens` the others.
* **Length.** Claude Code always asks for up to 32,000 tokens. End the reply where the context is full, even if `max_tokens` is higher.
* **Errors.** Use the same status codes, in the form `{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 140000 tokens > 131071 maximum"}}`. After these words, Claude Code sums up the conversation and goes on with the summary.

### Responses API

`POST /v1/responses` supports the part of the [Responses API](https://developers.openai.com/api/reference/resources/responses) that Codex needs.

* **Requests.** Accept any `model`. Read `instructions`, `input`, `tools`, `parallel_tool_calls`, `max_output_tokens`, `stream`, `temperature`, `top_p` and `reasoning.effort`. Ignore unknown fields, because each version of Codex sends others. Refuse a `tool_choice` other than `auto`, a JSON schema for the reply and `previous_response_id`, because the reply would not do what the client asked for. Codex uses such a schema to ask for the title of a conversation. If that fails, it takes the question as the title.
* **Effort.** Muse always reasons. Use `low` for `none` and `minimal`, and `xhigh` for `max` and `ultra`.
* **Instructions.** Before the question come messages of the developer and a message of the user with the rules in `AGENTS.md` and the environment. Pass on each of their texts as a system message. The cache only has what comes before the first difference to another conversation. So the texts that name the folder come last, and the heading of the rules leaves it out.
* **Items.** The input is a list of texts, [pictures](#pictures), reasoning, calls and results. Muse writes all of its reply as one message, so join its items. In place of anything else in a message, such as a file, tell the model what was left out. Skip items that belong to other services, such as a web search.
* **Tools.** Muse has one list of functions. So put the name of a namespace and a dot before each name in it, and split them again in the calls. The description of a namespace may be the instructions of a tool server. Put it before the description of its first tool. Leave out tools that the original service runs itself.
* **Replies.** Send the reasoning as text and not encrypted. Codex sends it back with the other items, and only the whole reply matches the cache. Send each call as soon as it is complete.
* **Waiting.** Codex gives up after five minutes without an event, and a comment is none. So send `response.in_progress` instead.
* **Summaries.** When the context is nearly full, Codex asks for a summary to go on with. It usually leaves out the tools then. The prompt begins in another way, and Muse has to read the whole conversation again. With `remote_compaction = "v2"` in its settings, Codex keeps the request as it is and adds a `compaction_trigger`. Put a request for a summary there. Begin the reply as a text to the user, because the conversation would be lost if Muse called a tool instead. Return the text as an item of the type `compaction`, which Codex then sends in place of the conversation.
* **Room for a summary.** Codex only estimates how long new results are, so this request may be too long. After an error or an incomplete summary, it sends the same one again with each question. So put a note in the place of results until 4,096 tokens are free. Begin with the newest one, because the cache has what comes before it. Call a summary complete even if it ends where the context is full.
* **Errors.** Use the status codes and the form of chat completions. Codex does not repeat a request after 400 or 429, and it explains `context_length_exceeded` to the user. After this error, it takes the context for emptier than it is. So it does not ask for a summary with the next question, but only after `/compact`.
