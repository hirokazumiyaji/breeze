# Constrained Qwen tool calls evidence

## Typed tool layer and compilation

- `breeze-models::qwen4::tools` defines `Choice::{Auto,Required,None,Named}`,
  typed `ToolArgument` (string/integer/number/boolean/null/array/object with
  JSON rendering and `PartialEq<&str>` for string assertions), `ToolCall` with
  ordered argument map and optional opaque ID, `ToolResult`, and external result
  matching (`match_result`) that rejects missing/unknown/duplicate call IDs.
- `breeze-cli::tools` (behind the `structured` feature) provides
  `compile_tools(&[Tool], Choice) -> Result<ToolGrammar>`, `parse_call(&[TokenId],
  &[Tool]) -> Result<ToolCall>` and `match_tool_result`. Tool definitions are
  read from the normalized tokenizer rendering; names must be nonempty and
  unique; parameter schemas are validated by the B24 strict schema engine.
  Choice semantics are enforced (None rejects calls, Named rejects unknown or
  wrong tools, Auto/Required require at least one tool, Named must exist).
- `ToolGrammar::validate_json_call` validates a JSON arguments object through
  `Constraint::validate_value` and converts to typed values;
  `ToolGrammar::arguments_constraint` builds a token-level JSON argument
  `Constraint` for a named tool; `check_response_schema` rejects tools combined
  with a conflicting response schema.
- `parse_call` decodes native Qwen token sequences strictly
  (`<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n...
  </function>\n</tool_call>`), rejects malformed/truncated/trailing input,
  preserves leading zeros and escaped text for string parameters, converts
  typed values according to the declared schema, rejects extra/missing
  properties and invalid types, and validates before returning a typed call.
  Tool execution stays external.
- `fixtures/quality/tools.json` contains the read/write tool specs and the
  response-schema conflict case used by tests; leading-zero and escaped-text
  cases are encoded inline in the test suite.

## Evidence

`crates/breeze-cli/tests/tools.rs` (11 tests, run with `--features structured`)
covers:

- fail-first: the test importing `breeze_cli::tools` failed before the module
  existed;
- native read call with leading-zero zip `007`, integer and boolean parameters;
  acceptance `assert_eq!(parsed.arguments["zip"], "007")`;
- Auto/Required/None/Named choices, named-missing, duplicate tools, empty tools,
  conflicting response schemas, extra arguments, None/Named enforcement;
- escaped text round-trip through native markers and JSON validation
  (newline, quotes, backslash), missing required/extra/wrong-type/unknown tool
  rejection;
- truncated cuts return `Truncated` specifically, a closed control-token pair
  with inner truncation returns `Malformed`, plain-text spellings of the native
  markers are rejected as `Malformed` (control token IDs are required),
  malformed input and trailing text never parse successfully;
- result matching by call ID rejects missing/unknown/duplicate result IDs;
- read request → assistant call → tool result round-trip through the next chat
  prompt: deterministic exact token sequence equality between encodes, presence
  of tool-call open/close control IDs, and decoded native markers/result text;
- pinned `fixtures/tiny/chat.json` `history_tools_and_reordering` case matches
  its exact expected token ID vector; typeless numeric enum inference; None
  choice plus response schema is allowed and response schemas are validated;
  native grammar choice enforcement (None/Named reject read); padded number and
  integer native parsing stores parsed lexical text `1`; typeless boolean,
  integer, and mixed enums convert by JSON kind; native nested array number
  conversion matches JSON schema typing. `cargo test -p breeze-cli --test tools`
  without `--features structured` runs zero tests by design; the structured
  feature command is the required check.

## Limits and blocked evidence

- The native `<tool_call>` marker text is parsed and validated, but it is not
  currently compiled into a token-level `Constraint`: `compile_tools` compiles
  typed argument schemas/choices (and `arguments_constraint` exposes the JSON
  argument constraint), while full native-marker branching grammar and
  forcing tool-name/parameter markers remain future integration work. This is
  recorded as a gap rather than claimed as complete marker-level constrained
  decoding.
- The read/007 round-trip test checks deterministic token equality plus control
  markers; the pinned token vector assertion uses the existing
  `fixtures/tiny/chat.json` lookup/weather case rather than a new golden vector
  for the read/007 tool pair.
- Real Qwen4 constrained tool calls, malformed model streaming, hardware and
  energy/quality measurements remain blocked. No performance or quality claim
  is made.

## Checks

- `cargo test -p breeze-cli --features structured --test tools` (11)
- full workspace tests both modes, clippy all-targets/all-features, bare-metal,
  Linux metal check, policy and Python suites
