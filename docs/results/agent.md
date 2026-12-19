# Coding-agent replay evidence (B28)

## Implementation

- `tools/agent/replay.py`: `replay(endpoint, transcript) -> JobReport` with calls,
  call IDs, outputs, per-step timings, structured attempts (call ID/tool/
  arguments/status/error/elapsed ns), initial-test-failed marker, wall ns,
  optional energy, failures, completed and project-test status; CLI
  (`--transcript`, optional `--endpoint`) prints the JSON report and exits
  nonzero unless the job completed.
- The replay creates a disposable temporary project from the transcript, requires
  the initial pinned test to fail (initially passing projects are rejected),
  executes only external read/edit/test tools restricted to that project, and
  validates argument shapes (path traversal rejected, edit requires string
  content, test takes no arguments, edits are restricted to `calc.py` so test or
  stdlib shadowing cannot pass; success requires the unittest summary "Ran N test(s)" and a final "OK" summary line (any Ran N test(s) count); skipped/expected-failure runs do not pass,
  though code inside calc.py shares the unittest process and a malicious edit
  could still forge output—the gate is not an OS sandbox). Tests
  run with a minimal environment (`PATH`, `PYTHONDONTWRITEBYTECODE`), no bytecode
  cache reuse, and a timeout that returns a failed result rather than losing the
  report.
- Duplicate call IDs, wrong result call IDs, cancelled output, missing/extra
  calls, invalid arguments and failing/timeout tests are preserved as failures;
  completion requires read, edit and test calls exactly once in that order, a passing test call
  and a clean final project test, so a job cannot pass by rewriting tests or
  omitting tools.
- `invocation` is the pinned agent invocation from the transcript; CLI runs also
  record `replay_invocation` built with shlex.join from resolved script/transcript
  paths and `--endpoint` only when supplied.
- Endpoint mode (`http://` or `unix://`) uses the common chat client with a
  finite endpoint timeout and requires exactly one choice with finish_reason
  tool_calls and exactly one tool call matching the scripted call ID, tool and
  arguments; endpoint errors/extra calls/wrong IDs are failures and raw returned
  calls are preserved on the attempt.
  Because the Breeze serve API rejects `tools` and tool roles, endpoint mode is
  a scripted single-message adapter and cannot yet drive a real multi-turn
  tool-calling agent (documented blocker).
- Energy is reported only when the transcript supplies an external `meter`
  callable invoked with the step-loop window (excluding project setup/initial
  and final checks) start/end/jobs and returning
  finite nonnegative joules; failed jobs report no energy and there is no canned
  transcript meter data. Wall energy per completed job uses that reading.
- `fixtures/agent/transcript.json`: pinned agent identity/invocation, sample
  failing `calc` project, delays and three steps (call-1 read, call-2 edit,
  call-3 test).

## Evidence

- Fail-first observed: the initial test failed with
  `ModuleNotFoundError: No module named 'replay'`.
- `python3 -m unittest discover -s tools/agent -p test_replay.py` passes 25
  tests: fixed episode calls read/edit/test with call IDs/version/invocation and
  initial failing test, clean subsequent session; invalid path preserved with
  structured failed attempt and no execution; cancelled output and wrong result
  call ID; duplicate call ID; TCP and UDS mock endpoint replay; meter callback
  300J only on completed jobs and no energy (null) for failed/invalid meter; editing
  test file rejected; initially passing project rejected; hanging test timeout
  returns report; required read/edit/test enforced; endpoint wrong tool/extra
  calls rejected; CLI success/failure exit codes and JSON report.
- Acceptance `result.calls == ["read", "edit", "test"]` is covered.

## Limits and blocked evidence

- No pinned real coding agent, real model/tool-calling endpoint (Breeze serve
  rejects `tools`/tool roles), 35B checkpoint, calibrated AC meter (optional diagnostic) or hardware
  is available; fixture uses scripted mock tool responses/delays and a
  disposable sample project. No real-agent redacted event capture, real
  TCP/UDS model round-trip or hardware measurement is claimed.
- Tool test execution is not OS-sandboxed (and a hostile edit to calc.py can
  still run arbitrary code or forge unittest summary output; a separate-process
  verifier is future work); it runs with a minimal environment and fixed
  working directory, so connecting a real untrusted agent requires a sandbox
  before use. Endpoint mode does not send tool schemas or prior tool results
  (scripted single-message exchange), and real multi-turn agent support remains
  blocked. Energy requires a caller-supplied meter callback; the fixture has
  none. Rejected/truncated endpoint response handling requires exactly one
  choice/finish tool_calls; CLI replay_invocation tracks actual arguments and
  wall_ns remains separate from the step-loop meter window.

## Checks

- `python3 -m unittest discover -s tools/agent -p test_replay.py` (25)
- existing tools/bench and tools/quality suites
