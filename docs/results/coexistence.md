# Idle reclamation and developer-workload coexistence evidence

## Event-driven pressure core

`breeze-core::pressure` exposes `Residency`, `Observation`, `Effects`,
`IdleTimer`, `TelemetryField` and `PressureError`, with
`reclaim(&Residency, Observation) -> Result<Effects, PressureError>`.

- Physical and process metrics are separate observation fields; a missing
  process RSS, physical used, or physical total sample returns a typed
  `MissingTelemetry(field)` refusal rather than treating it as zero.
- Process RSS above the cap still emits `stop_admission`, `drain_outstanding`,
  prefetch suspension and unpinned-cache eviction rather than silently doing
  nothing; an unsatisfiable reservation sets `reservation_refused` plus
  admission stop/drain alongside any cap-breach pressure effects (never hides
  relief behind an error), a zero cap returns typed `BudgetExceeded`, and
  physical used above total or total 0 returns typed
  `InvalidTelemetry(PhysicalUsed/PhysicalTotal)`.
- At 90% of the process cap or physical memory, prefetch is suspended and only
  unpinned cache entries are evicted (pinned entries and snapshots remain).
  Pinned snapshot/cache byte counts are tracked separately so uneven item sizes
  never inflate released bytes; release is `bytes - pinned_bytes`.
- Idle timers are event-driven and armed at `last_activity_ms + 10,000 ms`; the
  worker updates last activity on busy observations and on busy→idle completion
  and prefetch completion (with an explicit completion time), so the 10 s delay
  counts from work completion. A timer is armed only when there is releasable
  (unpinned or owned) state, and observations before the deadline are empty (no
  idle polling). A matching timer event at/after the deadline releases unpinned
  snapshots/cache, owned file windows and device buffers, and disarms the timer.
  Stale timer generations (including after restart) are rejected and rearmed;
  blocked or refused timer events disarm the expired timer so reclamation cannot
  wedge. A busy sample clears the old timer, so a new idle timer is armed from
  completion; an expired timer without its event leaves the timer untouched and
  returns empty effects.
- Outstanding tickets, in-flight gathers (including cancelled gathers) and
  active prefetch block idle release until fenced; cancellation emits
  `cancel_gather` without releasing live buffers. Applying effects retires only
  the reported unpinned state, keeps pinned state, and clears the timer; new
  activity/re-admission rearms from the new time.

`crates/breeze-core/tests/pressure.rs` (10 tests) drives the fake clock through
9,999/10,000 ms, stale timeout after restart, 90% pressure, cap/reservation/
invalid-telemetry handling, missing telemetry fields, cancelled in-flight gather,
effect application, uneven pinned bytes and first-idle/rearm/no-polling
behavior. Acceptance `effects_at(9999).is_empty()` is exercised. The test failed
first before `pressure` existed.

`crates/breeze-cli/src/worker.rs` wraps the residency as an event-driven host
type (`ReclaimWorker`: `observe`, `note_activity`, `set_prefetch_active(active,
now_ms)`, `next_deadline_ms`, `readmit`); it has no polling loop. Its five unit
tests cover no timer for empty state, arming once, release/disarm, prefetch
blocking idle and completion activity, ticket→idle deadline counting from
completion, busy clearing an old timer so an old-deadline event cannot release,
blocked/refused timer events and rearm after error, and re-admission.
`ReclaimWorker` is not yet wired into the real generation worker
(`generate::Worker`) or the CLI run loop, and `BREEZE_IDLE_RECLAIM` is not read
by production code yet.

## Developer-workload coexistence scenario

`tools/bench/coexist.py` is the paired control/treatment harness for the
30-minute build, container and agent scenarios. It runs a configured scenario
command with `BREEZE_IDLE_RECLAIM=0` and `1`, samples the process tree RSS
separately from physical memory, records wall time/build duration and exit
status, and emits a `breeze-coexist-v1` JSON report with control/treatment
deltas. Physical memory remains explicitly unavailable in the harness (no OS
physical-memory provider is wired yet), and for the container scenario container
memory is also recorded unavailable (runtime/VM-owned). The `finally` path kills
the process group. Both arms currently execute the same command because
production code does not yet read `BREEZE_IDLE_RECLAIM` and the harness does not
attach to a Breeze process; therefore even a full 30-minute run could not show a
reclaim effect yet. This is recorded explicitly rather than presenting delta
numbers as a benefit.

The full 30-minute build, container and agent scenario against its control is
**blocked and not run** in this environment (no container/agent workload
orchestration and no full Breeze worker hook into those external workloads).
Short harness validation was run:

- `python3 tools/bench/coexist.py --self-test` (passed; schema/control/treatment
  assertions).
- Short smoke (`--scenario build --command "python3 -c 'import time;
  time.sleep(0.05)'" --duration-seconds 2 --interval-seconds 0.02`): control wall
  0.195 s, treatment wall 0.199 s, process RSS peak 40,517,632 bytes, wall delta
  +0.005 s, RSS peak delta -294,912 bytes. This is noise from a 50 ms command,
  not a memory/build benefit claim.

No 30-minute memory or build delta is published because the scenario did not
run. The model output path is unchanged by this feature (existing fixture parity
tests pass), but reclamation is not yet wired into model generation in this
baseline, so identical resumed model output after reclaim is recorded as
**blocked** rather than claimed. Full hardware/OS physical-footprint and power
measurements remain blocked as well.

## Checks

- `cargo test -p breeze-core --test pressure` (10)
- `cargo test -p breeze-cli --lib worker` (5)
- `python3 tools/bench/coexist.py --self-test` and short smoke
- `python3 -m unittest discover -s tools/bench -p test_energy.py` (17 tests,
  including coexist delta and process-tree RSS unit tests)
- full workspace tests both modes, clippy, bare-metal, Linux metal check,
  policy and Python suites
