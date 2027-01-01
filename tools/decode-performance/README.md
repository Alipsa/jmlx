# Decode performance preparation (Phase 9.1 WP0)

WP1's opt-in async ownership probes have a separate
[record and reproduction procedure](../../req/plans/phase9-1-wp1-async-findings.md).
They use fresh bounded JVMs and charge `shared_other`; they do not run as part
of builds or qualify production async/compile APIs. Select one graph per run with
`--workload`: `MATMUL_128` (the original default), `MATMUL_16`, `MATMUL_512`,
`TRANSPOSED_128` or `FANOUT_128`. Each invocation keeps the same reservation and
worker bounds; the report, JVM command and stdout must identify the same workload
and the stdout matrix size must agree. Ownership/Cleaner reports use schema 8;
the stream suite uses schema 9. Both require an explicit workload even if the
command omits its workload property. Existing
schema-1/2/3/4/5/6/7 evidence remains supported. `FANOUT_128` is the historical identifier
for `add(C, C)`, two edges into one Add node; it does not exercise separate
consumer nodes.

`--suite compile-lifecycle` selects eight fresh JVMs for the shaped unary/binary
trace and callback-failure procedure in the [compile findings](../../req/plans/phase9-1-wp1-compile-findings.md).
It uses schema 15, requires `MATMUL_128` as the launcher envelope identity,
and keeps the same budget, deadlines and memory gates. The compile graphs
themselves are four-element vectors, not matmuls. It is not production compile
qualification or a performance measurement.

`--suite compile-specialization` selects four fresh JVMs for shaped/shapeless
size, dtype, rank, transpose/slice-view and immutable captured-scalar checks.
It uses schema 16 and the same launcher bounds; see the
[specialization procedure](../../req/plans/phase9-1-wp1-compile-specialization-findings.md).
The `MATMUL_128` label again names the envelope, not the elementwise workload.

`--suite compile-cleanup` selects eight fresh JVMs for traced/untraced compiled
wrapper Cleaner cleanup, explicit close and six injected Java construction
checkpoints. Schema 17 records cleanup threads, successful free calls and
collection/detection witnesses; see the
[cleanup procedure](../../req/plans/phase9-1-wp1-compile-cleanup-findings.md).
The Cleaner wait deadline is 20 seconds after entry to the cleanup probe's
`run` method and includes work outside polling. It is checked during polling;
the owner makes no MLX calls while waiting. The launcher retains its separate
30-second worker timeout.
This does not inject native allocation failures or measure a memory plateau.

`--suite compile-memory` selects twelve schema-20 JVMs for captured-weight
retention/release, fixed versus sixteen shaped signatures, and sequential
worker exit after explicit cleanup. It records native allocator counters and
process RSS and used/committed Java heap across 64 close/recreate cycles per
case, with paired eager controls that never call `mlx_compile`. After-close
RSS growth flags are derived explicitly; passing the broad RSS cap does not
qualify a host-memory plateau. See the
[cache-memory procedure and limits](../../req/plans/phase9-1-wp1-compile-memory-findings.md).

`--suite compile-modes` selects eight schema-18 JVMs for all four initial
compile modes, mode changes on existing wrappers, close/recreate and controls
between construction and first apply. Ten boundaries per iteration require
exact outputs and owner-thread callback counts; see the
[mode procedure](../../req/plans/phase9-1-wp1-compile-mode-findings.md).
It keeps the same launcher bounds and absent-only environment gate. The small
elementwise graphs do not measure fusion, performance or cache-memory plateaus.

`--suite ownership` is the default. `--suite cleaner` selects two fresh JVMs
(one per precision), each requiring 64 scope-collection/native-memory-drop
observations after async submission. It accepts only `MATMUL_128`, keeps the
same memory gates/reservation/worker bounds, and adds a shared 20 s polling
deadline inside each worker after warmup. Schemas 5–8 require the suite identity
and per-repetition observations, including `elapsed_nanos` and `polls`. The
monotonic interval starts immediately after the helper returns without strong
scope/array references and ends after the collection/memory polling loop,
before synchronization and the follow-up matmul. Each completed GC/10 ms sleep/
memory-read cycle counts as one poll; zero polls is valid if the first check
already succeeds. Timing validation requires at least 10 ms per completed poll
(assuming the pinned HotSpot JDK 25 sleep behavior), at most 2,000 polls, and
elapsed time at most 21 s (20 s deadline plus 1 s slack), or 100 ms for zero
polls. These are plausibility caps; long JVM pauses can exceed them.
This measures detection delay, including GC and sleep, and
cannot locate the Cleaner action within that interval or relative to GPU
completion. A cleared weak reference alone is insufficient; see the linked
findings for the witness allocation and timing limitations.

`--suite cleaner-scopes` selects four fresh JVMs: `cleaner-child` and
`cleaner-tree`, each in both precision modes with 64 repetitions. It requires
`MATMUL_128` and retains the 300 s reservation, 30 s worker timeout, 20 s shared
polling deadline per JVM, and timing plausibility checks. The child case drops
only a child while retaining its parent and a material 65,536-byte parent input;
it observes child collection and a 4 MB witness drop, then checks the parent's
original input with a new matmul. The tree case drops a root and its child,
requires both weak references cleared and an 8 MB witness drop (4 MB per scope).
Schema 6 adds `collected_scopes` and `parent_verified` only to these new cases,
with exact stdout agreement. Historical suites keep their observation keys.
These are case identity/assertion fields: scope count is the number of weak
references that must clear, and parent verification is implied by printing only
after all parent assertions pass. Schema 7 additionally requires nonnegative
`pre_parent_bytes` in the child case and a measured baseline increase of at
least 65,536 bytes above that pre-allocation reading. The previous absolute
baseline check could be satisfied by unrelated memory. Historical schema-6
records retain that earlier contract.
The parent check occurs after the detection interval and before synchronization
and the independent follow-up request. The tree observation cannot distinguish
parent-first cascading cleanup from independent Cleaner actions, or establish
cleanup before GPU completion. The child's strong parent reference prevents
observing parent collection while the child remains reachable. In the
schema-6/7 producers, Cleaner-closed child holders stayed in a live
parent's children set until that parent closed; repeated abandoned children
could grow Java heap. The `cleaner-scopes` probe uses a fresh parent each
repetition and cannot test that accumulation.

`--suite cleaner-retention` adds two schema-8 GPU JVMs. Each retains one parent
and its original input across all 64 repetitions. It requires one registered
child holder before dropping references and zero after real Cleaner cleanup,
as well as the existing scope collection, 4 MB witness reclamation, parent
allocation delta and exact parent-input matmul checks. The child's pre-drop
count is sampled while it is strongly reachable. Polling waits for detachment,
not merely weak-reference clearing or native memory reclamation. Baseline and
pre-parent readings must stay constant across repetitions; verification outputs
are closed immediately. New measured `registered_children` and
`remaining_children` fields must match stdout. Schema 8 additionally pins the
test-only child-count adapter source (15 source/native files). The production
cleanup callback now removes a child holder after releasing its own monitor;
cascade lock order and scope capture rules are unchanged. Existing schema-6/7
reports retain their original contracts and retention limitation.

`--suite streams` uses schema 9 and runs eight fresh JVMs: `stream-owner`,
`stream-workers`, `stream-foreign` and `stream-virtual`, each in both precision
modes. It requires `MATMUL_128` and keeps the existing 300 s reservation,
30 s worker timeout and memory gates. A shared 20 s join deadline bounds
each JVM's helper threads. The main thread initializes and evaluates first.
The worker case then runs two successive independent platform threads, each
with its own root/child scopes and 64 enqueue/synchronize/exact-matmul checks.
Workers are serialized, preserving the one-MLX-thread-at-a-time contract; this
does not qualify concurrent native callers. The other cases run 64 iterations
on the main owner. Foreign platform and virtual threads must reject enqueue,
scope-based synchronization, synchronous eval, child creation and scope close;
virtual threads must also reject root creation. No native handle is extracted
on these rejected threads. The owner then evaluates its original graph and
another request, and the original main stream remains usable after workers exit.

`PHASE91_STREAM_MAIN` records the main Java thread ID and native stream index.
Per-iteration `PHASE91_STREAM_OBS` records the worker/iteration, owner,
submission, completion and accessing Java thread IDs, native stream index,
successful guard-rejection count and thread-kind flag. Schema 9 requires exact
stdout/report agreement, stable owner/stream identities, consistent
owner/submit/completion fields, and distinct main/worker streams and worker thread IDs.
The three Java IDs match by construction within a synchronous call chain; they
are trace-format fields, not independent evidence of affinity. Rejection
cases require another accessing thread and exactly 5/6 successful rejections.
Thread IDs observe the Java caller at native boundaries, not OS thread IDs or
GPU execution threads. Native stream indices come from `mlx_stream_get_index`.
Schema 9 pins 21 source/native files, adding the MLX and mlx-c stream sources,
Metal encoder lookup and Java array/operation/eval guards to schema 8's set.
Existing schemas retain their original file sets and contracts. This suite
does not probe delayed failures, concurrency, completion-before-close timing,
compile behavior or pipeline state, and qualifies no production async facade.

`v1/` is the workload/environment copy required by WP0 step 2 in
[the plan](../../req/plans/phase9-1-plan.md). Its `protocol.json` carries the
lifecycle status **frozen** since the 2026-12-12 freeze act (the status flip and the
frozen inventory are recorded in
`req/plans/evidence/phase9-1-freeze-recheck-2026-12-12/README.md`). The freeze is
enforced by `protocol.py`: the status must be `frozen` (a revert is refused) and the
file's bytes must equal the frozen digest `a402a4f8…` it pins, so any later edit —
budgets, limits, schedules or an unchecked field — fails protocol validation; the Java
capture worker's plan binding mirrors the same two checks (frozen status and frozen
digest), so neither consumer of the protocol can run against an unfrozen one. The
session plans' `status` field echoes that protocol lifecycle status; it does not mark
the plans' own character — the tools and the emitted session plans never qualify a
baseline by themselves (`executable: false`, `qualification_status: pending`; the
launcher accepts `purpose: preparatory` or `purpose: acceptance`, and acceptance
qualification remains a separate dated owner decision). No
benchmark worker or native optimization is launched by this directory's tools.

The workload, requirement locks, distribution list and installed `mlx_lm` source
digests are byte-for-byte copies of the frozen Phase 8.2 inputs. `protocol.json`
records each original path and full SHA-256, including the workload manifest digest
`e8c7730178a2e8f1bf1ace461db14119d2394fff4f60fa90deca34ef4857a270`.
The copied workload retains its original schema, dates, qualification claims and
worker-source pins as **historical** data. Those claims do not qualify 9.1.
Checkpoint revisions, file sizes/hashes/licenses, prompt IDs and digests, lengths,
controlled/stock contracts and request counts are unchanged. No download is needed
for protocol validation. Frozen Phase 8.2 files and its environment are unmodified.

The preparatory Python selection reuses `tools/decode-baseline/.venv`, with MLX and
Metal 0.32.4 and `mlx-lm` 0.32.2. The copied source manifest describes the complete
202-file installed `mlx_lm` Python source set. Reuse requires the historical verifier,
which checks the source set and hashes before importing it. This selection agrees
with the [preparatory runtime record](../../req/plans/evidence/phase9-0-2026-12-06/README.md).
It may change following the final pairing recheck; a changed environment must get a
separate versioned selection rather than altering the historical environment.

Offline verification and tests (Python 3.9+, no MLX or Java required):

```sh
python3 tools/decode-performance/protocol.py
python3 scripts/tests/test_decode_performance_protocol.py
python3 scripts/tests/test_decode_performance_launcher.py  # POSIX host; synthetic workers only
python3 scripts/tests/test_decode_performance_budget.py
python3 scripts/tests/test_decode_performance_qualification.py
python3 scripts/tests/test_decode_performance_metrics.py
```

Verify the actual selected environment on Apple Silicon macOS before qualification:

```sh
python3 tools/decode-performance/protocol.py && ./tools/decode-baseline/verify.sh
```

This verifies the historical environment in place; it neither installs packages nor
creates an independent venv. The input check alone does not inspect installed packages,
staged libraries, checkpoint bytes or loaded runtime images.

Generate a session plan to stdout (all eight combinations of kind/session/precision
are supported):

```sh
python3 tools/decode-performance/protocol.py --kind baseline --session 1 --precision 1
python3 tools/decode-performance/protocol.py --kind comparison --session 2 --precision 0
```

`jmlx-decode-performance-session-plan-1` is a planning schema, **not an executable
job or worker report schema**. It records the protocol digest, explicit requested
precision, finite worker/cell/session limits, reservation budgets and every planned
worker's arm/block/cell, prompt digest, block order and immediately preceding worker
identity. The predecessor crosses block and cell boundaries and is null only at the
start of a session. These are planned orders; future raw reports must retain actual
execution order and host observations. Generating a plan refuses an inherited
`MLX_DISABLE_COMPILE`, including an empty value. Plans also declare
`required_unset_env: ["MLX_DISABLE_COMPILE"]`; the future launcher and every worker
must enforce that requirement against their own environment before native initialization.
The planner's check alone cannot establish the environment of a later worker.

The baseline plans alternate B/P and P/B across six blocks. Comparison plans retain
the five-worker order from §6. Session 2 reverses cells and each block's workers;
the same schedules apply separately to both precision modes. A complete baseline
session has 108 workers; a comparison session has 270. Both retain nine cells, one
first request, five warmups, twenty measured requests and 128 emitted tokens.
The WP0 baseline acceptance scope is eight cells (96 workers per session) under the
dated scope amendment recorded in `req/plans/phase9-1-plan.md` § "Scope amendment —
2026-12-09"; the manifest and the frozen protocol are unchanged, and the exclusion
is applied at the session job set level through the optional `cells` launch-spec
field, which selects complete cells of the reconstructed plan and bounds the run by
the session reservation. The historical 2026-12-14 owner decision kept all nine
comparison cells (the frozen plan's 270-worker comparison session). Owner
re-confirmation of the nine-cell scope under the corrected consequence is pending:
a cold timeout in the first session-2 cell prevents all nine cells from supporting
a default-on claim, and an unchanged retry repeats the expected failure. The
original consequence and Basis remain as history, with the correction in a separate
2026-12-15 note in `req/plans/phase9-1-plan.md` § "Comparison session scope —
2026-12-14"; the operator-local decision file still holds the withdrawn recovery
claim. The four step-7 sessions launch through this tool with
`purpose: acceptance` and that eight-cell `cells` set, charging the 48-hour baseline
allowance (owner decision 2026-12-13, recorded in the plan). An acceptance launch is
gated to exactly that scope: `cells` must equal the frozen plan's cells minus the
excluded cell, `pilot_cell` is refused, and the rejection precedes any budget
reservation; `summarize` applies the same rule to the recorded launch.
The protocol records the §7 statistical definitions and 160-hour ceiling (48 baseline,
96 comparison, 16 shared). This tool does not enforce elapsed deadlines or account for
device reservations because it executes no measurements.

The digest-pinned `v1/metrics.json` now defines the implemented controlled-headline metrics.
The offline summary tool recomputes B/P metrics and baseline repeatability, while the paired
comparison arithmetic has analytic regression tests. Preparatory logit-capture/policy schemas,
the offline comparison verifier and the two native capture workers are available below.
Baseline collection and owner qualification are complete within the eight-cell scope
recorded below. The five-worker comparison launcher, workers, metric contract, summary/verifier
and descriptive section-7 rule evaluator are now implemented separately below (they never
modify the baseline modules). Comparison memory measurements exist only from comparison runs
(Java native allocator/RSS samples); default enablement remains an owner decision after
comparison sessions and review. These preparatory statistics cannot qualify a model or enable
an optimization.
The [comparison runbook](COMPARISON-RUNBOOK.md) is a draft pending execution readiness
and owner disposition of its proposals. It includes the approved post-session snapshot
audit; client-locality documentation, handoff steps, OpenCode inactivity and a pre-launch
runbook gate are reviewer proposals pending owner approval, as distinguished in the plan's
[comparison quiet-host enforcement section](../../req/plans/phase9-1-plan.md#comparison-quiet-host-enforcement--2026-12-14-keep-the-operating-agent-off-this-host).

The WP0 qualification captures are complete, verified and accepted: the owner accepted
step 4's controlled logit/greedy requalification on 2026-12-11, within its documented
scope (the inherited 32-token prompt, not 512/2048-prompt or 128-token headline
qualification). The six
tolerance policies are reviewed and approved, the three text-case checkpoints are the
locally present Phase 8.2 artifacts (artifact-verified at job build), and the 2026-12-09
run produced 12 controlled captures (dense/quantized/MoE, both TF32 modes, both
runtimes) with six offline compare+verify reports, all VERIFIED — fixed logits within
tolerance, 33/33 fixed argmax rows exact, continuation identity and all 16 greedy tokens
exact in every case; the quantized case's greedy margin gate is false by design on its
exact top-2 tie rows, as its approved policy reason records. Copies of the six reports,
the policy digests and the archive's 30-entry capture/job/report digest manifest are
committed under `req/plans/evidence/phase9-1-wp0-qualification-2026-12-09/`; the 643 MB
captures stay in the operator-local archive. Stock divergence is the separate
inherited Phase 8.2 record, accepted as step 4's stock record by the dated owner
decision recorded in `req/plans/phase9-1-plan.md` § "Stock-record inheritance —
2026-12-12" (scoped: a fresh stock capture is a precondition for any later stock
comparison, not for the freeze). The slowest-cell pilot is recorded and closed on
owner decision (two attempts; budget review closed without a re-run); the dated scope
amendment — recorded in `req/plans/phase9-1-plan.md` § "Scope amendment — 2026-12-09"
— excludes qwen3-8b-4bit/2048, leaving the 8-cell baseline scope. The device-hour
envelope validation for the eight in-scope cells is recorded and closed on the
owner-directed slowest-cell pilot of 2026-12-12 (`qwen3-8b-4bit/512`: 12/12 workers
complete within the frozen budgets at precision 1, no io_affected occurrence;
recorded in `req/plans/phase9-1-plan.md` § "Envelope pilot — 2026-12-12", which
also states the TF32=0 extrapolation and defines the memory-headroom criterion: a
≥ 50% launch gate (`memory_pressure -Q` immediately before launch, recorded in the
session's notes) plus a 40% in-run floor checked at every cell boundary and after
the session, with a breach stopping the session via SIGINT/SIGTERM to the
launcher). The comparison-session scope decision the amendment flags and the
remaining metric gates still stand before baseline collection. The freeze change's
own fresh step-6 recheck — the §3 pairing queries plus the runtime/environment
identity refresh — ran on 2026-12-12 with no newer tagged pair, so 9.0 completes at
the freeze under 9.0 §3's first rule; the record is
`req/plans/evidence/phase9-1-freeze-recheck-2026-12-12/README.md`, superseding the
2026-12-11 pre-freeze recheck candidate. The freeze-act PR flips `protocol.json`'s
status to `frozen` and records the frozen inventory; the owner's freeze review is
the review and merge of that change. After the freeze, collect all four no-change
baseline sessions before WP3.
Preparatory plans and pilots cannot substitute for acceptance sessions. Reuse compatible
historical harness code only after preserving or explicitly versioning its measurement
boundaries.

## Preparatory baseline launcher

`launcher.py` is an explicit Python 3.9+ tool for POSIX hosts. Actual native execution
requires Apple Silicon macOS and the staged runtime; Linux CI runs synthetic orchestration
tests only. It supports the controlled B/P arms, retaining the original single-prefill,
synchronous decode and primed-per-request timing boundaries. It does not implement the five-worker production-pipeline comparison or A/C/AC arms (those live
in `comparison_launcher.py` and the WP5 section below); baseline summary/repeatability remain
handled by `summarize.py`.
It accepts only `purpose: "preparatory"`; even a complete run remains unqualified and
cannot supply the frozen acceptance baseline. No native measurements accompanied this change.

Build the historical Java worker and write its current test runtime classpath:

```sh
./gradlew :jmlx-models:writeDecodePerformanceClasspath
```

Create an uncommitted JSON spec outside the checkout with these fields:

| Field | Required value or meaning |
| --- | --- |
| `schema` | `jmlx-decode-performance-launch-1` |
| `purpose` | `preparatory` or `acceptance`. Preparatory runs and retries charge `shared_other` and can never be acceptance sessions. An acceptance baseline session charges the protocol's 48-hour `baseline` allowance — its retries included — and is eligible to count as one of the four step-7 baseline sessions. An acceptance session must select exactly the step-7 scope: `cells` equal to the frozen plan's cells minus the 2026-12-09 amendment's excluded cell (`qwen3-8b-4bit/2048`); `pilot_cell` is refused, and `summarize` applies the same rule. Acceptance mode does not self-certify — summaries stay `qualification_status: pending` until a dated owner acceptance decision. |
| `session`, `precision` | Integer 1/2 and integer 0/1 respectively; booleans are rejected. |
| `output` | New absolute directory outside the checkout, preferably in a durable evidence archive. |
| `budget_ledger` | Must resolve to the protocol-defined `~/jmlx-evidence-archive/phase9-1/reservation-budget.json`. Alternate paths are rejected. Do not copy, reset or delete it to obtain a new allowance. |
| `java_executable` | Absolute path to the Java 25 `bin/java` used by the controlled Java worker. |
| `java_classpath_file` | Absolute path to `build/decode-performance/models-test-classpath.txt` from the setup task. |
| `artifact_dirs` | Map of all three text-case names to existing local checkpoint directories pinned by `v1/workloads.json`. |
| `pilot_cell` | Optional single `case/length`, such as `qwen3-8b-4bit/2048`; retains all six complete B/P blocks. Omit for the full nine-cell preparatory session. |
| `cells` | Optional nonempty list of complete `case/length` cell names without duplicates; each must exist in the reconstructed plan. Selects exactly those cells' workers (12 per baseline cell), always in the frozen plan's order — the spec's order is ignored. A multi-cell selection is bounded by the session reservation, not a single cell's. Used for the 2026-12-09 scope amendment's eight-cell baseline job set; required for `purpose: acceptance`, which must select exactly the amendment's scope (see the `purpose` row). |

After the runtime/model qualification needed for the planned pilot, launch explicitly:

```sh
python3 -I tools/decode-performance/launcher.py /path/to/preparatory-spec.json
```

This command reserves the host and may run for hours. It is not run by builds or CI.
Exit 0 means transport-complete, 1 means setup/uncertain-supervisor failure, and 2 means
an incomplete worker session. Interruptions exit with 128 plus the received signal number:
130 for SIGINT, 143 for SIGTERM and 129 for SIGHUP. None means model qualification
or baseline acceptance.

The launcher reconstructs the canonical baseline order from the protocol instead of
trusting a supplied worker list. A selected pilot cell starts with a null predecessor;
the actual predecessor then crosses each block boundary. Every worker runs in a fresh
process group with explicit precision. Both the supervisor and envelope check
`MLX_DISABLE_COMPILE` before starting any native worker. The envelope delegates to the
unchanged Java `BaselineWorker` or the frozen isolated Python worker. Those workers
independently hash consumed checkpoint bytes and retain their original job/report schemas.
The planner verifies the frozen Python worker-source digests. Session plans, jobs and
session reports record the launcher's HEAD and the SHA-256 of the classpath file;
job creation refuses a changed classpath file. Raw reports from either runtime must
record that same HEAD and `dirty: false`. Before reserving budget, the supervisor also
runs its own checked `git status --porcelain`, rejecting dirty state or a failed status
command independently of the frozen workers. Build the Java worker from the clean checkout
before launching. The classpath-file digest identifies the selected paths, not their
compiled contents; it does not prove that those classes were rebuilt from HEAD.

The new transport contracts are:

| Schema | Record |
| --- | --- |
| `jmlx-decode-performance-worker-job-1` | Identity (arm/block/cell), session, worker index/order, predecessor, session-plan and protocol hashes, precision/unset-environment requirements, explicit Java command inputs and the nested historical controlled job. |
| `jmlx-decode-performance-worker-report-1` | Exact job hash and matching identity/order/environment fields; wrapper PID and legacy command; child exit and path/hash of the untouched `raw/report.json`. |
| `jmlx-decode-performance-session-report-1` | Plan hash, reservation identity, per-worker start/finish/status and job/report/host-observation hashes. Remaining workers stay `not-started` after a failure. `qualification_status` is always `pending`. |
| `jmlx-decode-performance-budget-2` | Hash-linked reservation/completion/reconciliation events, the replayed balance snapshot, reviewed ceilings and the current history head. |

Each worker directory retains the new job/envelope, historical job/raw report, stdout,
stderr and host observations before/after completed workers. Full thermal, memory-pressure,
VM, process, uptime and filesystem command outputs are retained with bounded waits or an
explicit missing reason. These are host observations, not proof of an uncontended or cold
host. The supervisor checks hashes, runtime/case/precision links, all 26 request kinds/counts,
128 emitted tokens and positive finite headline fields. It does not qualify logits/IDs,
recompute timing aggregates or decide page-cache stability; those remain freeze gates.

The active deadline is the earliest of worker, cell, session and remaining reservation
budget. The supervisor allows a fixed 60-second grace beyond the historical worker's
1800-second timeout for startup and timeout-report persistence, still capped by the
cell, session and reservation deadlines. Startup or validation longer than this grace
can still cause the supervisor to expire first. Cell time spans all six blocks.
In-flight workers receive the remaining time,
not a fresh full allowance. At expiration the supervisor kills the entire worker process
group, waits at most five seconds for reaping and stops the session. Cleanup and persistence
time before each finalization attempt are charged too; an overrun cannot create additional
budget. Unconfirmed termination
leaves a full outstanding reservation and incomplete evidence. SIGTERM and SIGHUP
become interruptions so the same group cleanup runs as for Ctrl-C. SIGINT handling is
installed explicitly even when the launcher inherits an ignored SIGINT. Signals during
process creation are deferred in Python until the child handle is available for cleanup;
the OS signal mask is unchanged. Once interruption begins, further SIGINT, SIGTERM
and SIGHUP signals are ignored through worker cleanup and budget persistence. A signal
deferred during a failed spawn still determines the exit status. An unavailable stderr
after a hangup does not replace that status. A confirmed kill and reap finalizes actual
elapsed time, including on interruption; cleanup failure
retains the full reservation. Normal worker exit also kills any remaining group members.
On normal exit, Python reaps the group leader before this kill. We accept the small race
where an empty group's ID could be reused by an unrelated new session between those
operations; the process-group kill could then reach that session.

The journal lock excludes concurrent supervisors using the same ledger. A full bounded
reservation is fsynced before any fork; normal completion replaces that charge with actual
elapsed wall time. One-cell pilots reserve at most the four-hour cell limit; full preparatory
sessions reserve at most the twelve-hour session limit, capped by remaining budget.
If the final ledger write fails, the supervisor retries finalization. A successful retry
records `finalization_retried: true` and `budget_ledger_sha256` in the session report.
A recovered write error preserves the session's normal exit status (0 for complete,
2 for incomplete); an interruption retains its signal-specific exit status. Failure
to publish the final report still exits as an error.
Setup and persistence exceptions between workers finalize the elapsed charge too;
this requires the journal update to succeed. A launch requires at least one full
worker allowance including supervisor grace (1860 seconds) remaining before reserving
any budget. Budget refusal creates no output directory. A crash leaves the full charge in place, so the
next run cannot silently
refund unknown work. Preparatory runs and retries consume `shared_other` (16 hours), within
the 160-hour total; they cannot spend the 48/96-hour frozen-session allowances. Acceptance
baseline sessions (`purpose: acceptance`, owner decision 2026-12-13) consume the 48-hour
`baseline` allowance, within the same 160-hour total; comparison sessions are not
launchable through this tool. A retry of a failed acceptance session is a fresh launch
with its own `purpose: acceptance` spec and charges `baseline` again; the failed
attempt's elapsed time stays charged to `baseline` — the bucket its reservation named —
as does a crash's full charge (below). Missing or
lost journal history invalidates cumulative budget accounting. Review an explicit amendment
if the remaining budget cannot support the accepted workload.

An unresolved `reserved` entry blocks every later launch, including a retry: losing the
supervisor lock does not prove its native descendants stopped. Recover only after reviewed
termination evidence and accounting reconciliation; do not delete the entry to bypass it.
The protocol fixes the experiment identity and journal path under the current OS account's
home directory. Session reports retain that identity, `budget_reservation_sha256` for the
reserved journal and `budget_ledger_sha256` for the journal after normal finalization. They also retain
`budget_reservation_history_head` and `budget_history_head` for prefix verification.
Version 2 history and reviewed reconciliation are described below. Keep trusted history heads
with the evidence archive: local hash links detect broken history and snapshot edits, while a
retained trusted head also detects deletion/rewriting of history through that head. Hash links
are not signatures. A writer can append a forged finish immediately after an unresolved
reserve, or append a forged reconciliation, without rewriting any existing event. These
appends cannot be distinguished from tool-written events without an external trusted anchor
covering the completion or reconciliation. An anchor taken at or before the reservation,
including `--contains-head` against that anchor, cannot authenticate its later release.


Session reports record inherited `MLX_*`, `JMLX_*`, `JAVA_*`, `PYTHON*`, `MTL_*`, `METAL_*`,
`DYLD_*`, `OMP_*`, `HF_*`, `VECLIB_MAXIMUM_THREADS`, `JDK_JAVA_OPTIONS` and
`_JAVA_OPTIONS` settings, including empty values.
Each worker envelope records the same filtered snapshot in its own process after the explicit
precision override; the supervisor
checks that snapshot against the inherited settings plus the requested precision. These
are observed environment values, not proof that each option has an effect (isolated Python,
for example, ignores its `PYTHON*` settings). macOS SIP may strip `DYLD_*` before a
protected interpreter (including stock `/usr/bin/python3`) or Java stub starts.
The supervisor can only record values it receives, and the envelope snapshot describes
the wrapper rather than the legacy child. A protected child may therefore receive
fewer settings than its envelope records. Use the actual installed interpreter and
JDK executables when collecting environment evidence; these snapshots do not establish
the child's complete environment.

Exact producer files may contain local paths. Keep originals outside `build/` and checkout
cleanup; normalize only publication copies with original/representation digests as in 9.0.
Replace home and checkout paths with `<operator-home>` and `<checkout>`, and the
hostname (`host[1]`) with `<operator-host>`. Keep the original report digest in
`index.json` as `producer_sha256` and refresh the committed digest and findings anchor.
The async evidence verifier scans every bundle file for home paths under the
`Users` and `home` root directories and for `.local` hostnames, without regard
to case and including decoded JSON strings. The hostname scan is a heuristic
limited to `.local` names: the normalized report no longer identifies the
original host. Review publication copies manually for bare
hostnames and other identifying paths before committing them.

## Offline baseline metric verification

`summarize.py` reads complete preparatory B/P output directories, including one-cell pilots.
It launches no processes or native work and accesses no paths from inside the recorded jobs.
Generate new plans/jobs with the metric-contract pin; older preparatory directories without
that pin are rejected. Sessions archived before the freeze (for example the 2026-12-12
envelope pilot) can only be summarized or verified from a pre-freeze checkout: their plans
pin the pre-freeze protocol digest and status, which the frozen protocol no longer
reproduces (PR #146 review round 1). Keep the producer files unchanged and write summaries
outside their source directories:

```sh
python3 -I tools/decode-performance/summarize.py session /archive/session-1 \
  --output /archive/s1.json
python3 -I tools/decode-performance/summarize.py verify /archive/session-1 /archive/s1.json
python3 -I tools/decode-performance/summarize.py repeatability \
  /archive/session-1 /archive/session-2 --output /archive/repeatability.json
python3 -I tools/decode-performance/summarize.py verify-repeatability \
  /archive/session-1 /archive/session-2 /archive/repeatability.json
```

Exit 0 means the descriptive summary was written or verified; exit 1 means invalid or changed
input, incomplete evidence or an output error. Output creation refuses an existing file or a
path inside a source directory. Verify checks every recorded byte digest and the exact file
set. Before creating a summary, it requires exactly `launch.json`, `plan.json` and
`session-report.json` at the top level, and each scheduled worker's `job.json`,
`worker-report.json`, `stdout.txt`, `stderr.txt`, `host-before.json`, `host-after.json`, and
`raw/{job.json,report.json,worker-claim,worker-ready}`. Both legacy markers must name the raw
worker's PID, and the ready marker must match its adapter/case. Missing files and unknown files
or directories fail with their paths. Finder metadata such as `.DS_Store` is rejected, including
when it predates the first summary; keep it outside the captured evidence layout. Missing,
changed or additional files also fail later verification. JSON duplicate keys, nonfinite values
and evidence symlinks are rejected.
Store the summary's digest with the archive: these local digests detect drift against retained
records, not an operator rewriting both evidence and summary.

Each session summary reconstructs the reviewed schedule from the pinned protocol, then checks
worker identities/order/predecessors, job/envelope/raw hashes, requested precision, clean code
identity and the inherited environment snapshot. It records Java version/vendor, Python and
MLX/MLX-Metal/MLX-LM versions, and the reported device identity, and requires each to be constant
per runtime within the session. Java flags are omitted from this comparison because they embed
the per-worker native-cache path; the complete raw reports remain pinned. Java's device record
contains host facts while Python's contains MLX device facts, so the two are compared separately.
It validates 26 ordered requests and 128 token
IDs and strictly increasing host event times per request. Throughput is recomputed as
`127 / (last event - first event)`. TTFT and full generation match the first and last host events;
prefill ends at evaluated prefill logits and must precede the first token. Inter-token p50/p90
use type-7 quantiles of the 127 adjacent event intervals **within each request**. Each worker's
warm statistic is then the type-7 median of its 20 measured request statistics; first requests
and warmups are excluded. Summaries retain warm p10/median/p90, the first request separately,
and worker load time separately. Load time is not compilation cost. Uninstrumented historical
workers report no allocator/RSS or compilation-startup measurements; those remain unavailable.

B/P ratios are within each complete block and are emitted only when all corresponding request
token sequences match. Cell B/P quantiles require all six matched blocks. Unmatched blocks
retain absolute metrics and an explicit mismatch. `metric_definitions` in every session summary
records each metric's unit, formula and `higher_is_better`: B/P above 1 favors Java for throughput
and favors Python for the latency metrics.
Recorded I/O-affected flags and the historical 4-bit/2048 label remain visible. Neither a
matched token sequence nor transport completeness establishes controlled-logit qualification,
repeatability, page-cache stability, thermal independence or acceptance-session eligibility.

Repeatability requires sessions 1 and 2 at the same precision, code/protocol/metric contract,
classpath-file digest, recorded environment and cell scope, from distinct directories. It also
requires the same per-runtime versions/devices and producer-recorded Java executable and
checkpoint paths. The executable must agree across all jobs and with each B envelope's recorded
Java command; checkpoint directories must agree per case. The summary records only checkpoint
cases actually used by the session, so pilots retain their single case. These absolute path strings come from the already-resolved jobs and
are compared without consulting the verifier's filesystem or HOME. The original launch strings
remain pinned in `launch.json`; retargeting SDKMAN/checkpoint symlinks or moving verification to
another account does not reinterpret them.

Repeatability calculates each session's six-worker Java spread independently, then takes the
larger spread and the 5% floor for each metric/cell. It retains both sessions and never pools
their workers. Session identity checks cannot prove that the host was independently reset. Mixed
precisions, missing blocks and incompatible scopes are rejected; a pilot's thresholds cannot
substitute for full acceptance sessions.

`metrics.paired_comparison` separately implements the reviewed future X/B arithmetic: six
within-block ratios per Java arm, their type-7 median, signed improvement/regression in the
metric's direction, the descriptive `R[AC]/(R[A]*R[C])` interaction, and paired AC/A and AC/C
medians. It rejects zero denominators and incomplete blocks. Python remains one shared
reference per block. This arithmetic does not supply comparison workers or make default
choices. All summary schemas retain `qualification_status: pending` and
`default_enablement: false`. Review of the recovery workflow and model qualification
remain required before accepted baseline collection. The freeze review is the
freeze-act PR's merge; under 9.0 §3 the freeze change carries its own fresh step-6
recheck, recorded as the 2026-12-12 record (the §3 pairing procedure plus the
runtime/environment identity refresh), which replaces the 2026-12-11 pairing recheck
(a pre-freeze recheck candidate).


## Five-worker comparison tooling (Phase 9.1 WP5, tooling slice)

Implemented on branch `phase9-1-wp5-comparison-tooling`. **No comparison session, pilot or
measurement was run to produce or verify this tooling.** CI and local Python tests exercise the
full stack offline with fake inner workers through the real `comparison_worker.py` envelope;
the Java worker itself is tested on a tiny Llama model in `ComparisonWorkerTest`. Execution on
the real host is still governed by the [comparison runbook](COMPARISON-RUNBOOK.md) and its
pending owner dispositions (scope re-confirmation under the corrected session-2 cold-timeout
consequence, quiet-host proposals, comparison-envelope pilot or baseline-coverage disposition,
and the `qwen3-8b-4bit/2048` §7 threshold question). The 2026-12-14 quiet-host decision — owner
operates launches and monitoring from an off-host client with the operating agent shut down —
applies unchanged.

### Modules and boundaries

| File | Role |
| --- | --- |
| `comparison_launcher.py` | POSIX five-worker B/A/C/AC/P launcher; purposes `comparison` and `pilot`; budgets, deadlines, signals, host snapshots |
| `comparison_worker.py` | Fresh-process envelope; Java arms run `ComparisonWorker`, arm P runs frozen `tools/decode-baseline/worker.py` |
| `comparison_metrics.py` | Metric contract loader/pin, strict per-request and per-worker reductions, Java-only memory pairing |
| `comparison_summarize.py` | Strict evidence/digest verifier, session summary, `verify`, descriptive `evaluate` / `verify-evaluate` |
| `v1/comparison-metrics.json` | Separate comparison metric contract (`jmlx-decode-performance-comparison-metric-contract-1`), sha256-pinned by `comparison_metrics.CONTRACT_SHA256` and by every job/launch plan |
| `jmlx-models/src/test/java/.../ComparisonWorker.java` | Java `production-pipeline` adapter worker (schema `jmlx-decode-comparison-job-1` / report `jmlx-decode-comparison-1`) |

Nothing frozen changed: `v1/protocol.json`, `v1/metrics.json`, `protocol.py`, `launcher.py`,
`worker.py`, `summarize.py`, `metrics.py`, `BaselineWorker.java`, `BaselineAdapters.java` and
`tools/decode-baseline/worker.py` are byte-identical. Because baseline `summarize.verify` hashes
its own source files into `summary_sources`, adding comparison logic in separate modules also
keeps re-verification of archived WP0 baseline summaries byte-exact.

### Java `production-pipeline` adapter and arm gates

Java arms B, A, C and AC all call `DecoderModel.generate` with `GenerationRequest` built from
prompt IDs (no tokenizer attached, so no incremental detokenization on any Java arm — Python P's
controlled loop likewise produces argmax token IDs without detokenization), greedy policy with
`maxNewTokens = 128` and an **empty stop set** (`FinishReason.MAX_TOKENS`, so all 128 tokens are
emitted and measured on every arm), and FULL cache retention (`GenerationCachePolicy.full()`).
Only the two execution flags vary, per plan §6:

| Arm | `asyncDecode` | `compiledActivations` | Inner runner |
| --- | --- | --- | --- |
| B | off | off | Java `ComparisonWorker` |
| A | on | off | Java `ComparisonWorker` |
| C | off | on | Java `ComparisonWorker` |
| AC | on | on | Java `ComparisonWorker` |
| P | controlled reference (uninstrumented, `memory: null`) | n/a | Frozen Python `tools/decode-baseline/worker.py` (`adapter: controlled`) |

Arm P is never relabeled pipelined: the Python reference stays the frozen controlled adapter.
Cross-runtime `X/P` ratios compare a Java production-pipeline adapter against a Python controlled
adapter — the summary labels them descriptive context only (and each block's four Java ratios
share that block's single `P` sample). Optimization comparisons use direct within-block Java
`X/B` ratios.

Every Java request installs the same package-private `DecodeExecutionObserver` and verifies its
decisions after `generate` returns (the callbacks fire once per flag at `generate` entry, before
the loop, on all four arms uniformly):

- Requested flags equal the arm's flags; `effective_async` equals `requested_async` and
  `async_fallback` is null. All three pinned text cases are qualified for greedy FULL
  pipelining, so A/AC must actually run pipelined.
- `effective_compiled` equals `requested_compiled` on non-MoE cases and is `false` with a
  non-null `compiled_fallback` reason on MoE cases (MoE routing is uncompiled per WP4 scope).
  Silent or unlogged fallback fails the worker instead of producing a mislabeled benchmark arm.

Timing and memory boundaries:

- Per-request priming reads every safetensors file sequentially before timing (`prime_s`,
  `prime_excluded: true`), matching the manifest's `primed-per-request` regime on all Java arms.
- `MLXMemory.resetPeak()` runs right before `t0`. `t0` is `System.nanoTime()` immediately before
  `generate`; `event_s[i]` are listener token-event times relative to `t0`. `ttft_s = event_s[0]`,
  `full_generation_s = event_s[127]` (the frozen metric formula; the token event is emitted only
  after that token materialized, so enqueue time is never end-of-request time), and `return_s`
  also records wall time until `generate` returns after join/drain. All reported `event_s` times
  must be strictly increasing and reported throughput must equal `127 / (event_s[127] - event_s[0])`
  (verified by the summarizer, which recomputes throughput).
- Native `active_bytes`, per-request `peak_active_bytes`, `cached_bytes` and RSS (`ps -o rss=`)
  are sampled **after** `return_s` is taken — outside every measured span, including the `ps`
  fork. Before reporting `instrumented: false`, the worker rejects an installed binding counter
  agent and any JVM input argument beginning with `-javaagent`, `-agentlib`, `-agentpath`,
  `-Xrun`, `-XX:StartFlightRecording` or `-XX:+FlightRecorder`. Raw JVM flags remain in worker
  reports for the instrumentation check; runtime identity compares Java version/vendor and device
  facts, excluding flags because the native cache path differs for each worker. The unmeasured
  device working-set limit is `null`. Errors (including native initialization failures) get a failed report before rethrow.
  `load_memory` snapshots native bytes after model load, before priming/resetPeak.
- `prefill_s` is not in the comparison metric set: pipelined prefill is overlapped with the
  first decode steps and is not separately observable without instrumenting timers. `TTFT`
  measures first-token latency on every arm. Python P's raw `prefill_s` remains in its raw
  report but is not used in comparison ratios.
- Startup/cold cost is reported explicitly via worker `load_s`, `load_memory`, and each arm's
  `first` request metrics (cold first-call compile/load cost, including first lazy trace for
  compiled arms). Warm metrics exclude first request and warmups (20 measured requests, type-7
  median per worker).

### Comparison metric contract and memory metrics

`v1/comparison-metrics.json` has five timing metrics (`streaming_decode_tps` higher-is-better;
`ttft_s`, `full_generation_s`, `inter_token_p50_s`, `inter_token_p90_s` lower-is-better) and four
Java-only memory metrics, each with an explicit worker statistic (plan §7: peak fields are peaks,
never mislabeled per-request medians):

| Memory metric | Worker statistic `m` over the 20 measured requests |
| --- | --- |
| `active_bytes` | type-7 median of post-request `active_bytes` |
| `cached_bytes` | type-7 median of post-request `cached_bytes` |
| `peak_active_bytes` | max of per-request reset peaks (`peak_active_bytes`) — the worker's measured peak |
| `sampled_rss_max_bytes` | max of post-request `rss_bytes` samples (sampled lower bound on peak RSS, not lifetime `ru_maxrss`) |

Memory comparisons pair Java arms directly (`java_only_pairing` implements the same X/B ratios,
signed improvement/regression, interaction and AC/A, AC/C medians as `metrics.paired_comparison`
without requiring a `P` value). Python P memory is never fabricated and Java/P memory ratios are
never computed. Direct timing `X/B` pairings, interaction `R[AC]/(R[A]*R[C])` and within-block
`AC/A`, `AC/C` use the already-reviewed `metrics.paired_comparison` unchanged.

### Launch spec, purposes, budgets and timeouts

Build the Java classpath file (same task/classpath as the baseline Java worker; it includes test
runtime classes, where `ComparisonWorker` lives — never published):

```sh
./gradlew :jmlx-models:writeDecodePerformanceClasspath
```

The launch spec is schema `jmlx-decode-performance-comparison-launch-1`:

```json
{
  "schema": "jmlx-decode-performance-comparison-launch-1",
  "purpose": "comparison",
  "session": 1,
  "precision": 1,
  "output": "/absolute/archive/comparison-p1-s1",
  "budget_ledger": "/absolute/archive/phase9-1/reservation-budget.json",
  "java_executable": "/absolute/path/to/java25",
  "java_classpath_file": "/absolute/checkout/build/decode-performance/models-test-classpath.txt",
  "artifact_dirs": {
    "qwen3-0.6b": "/absolute/checkpoints/qwen3-0.6b",
    "tinymistral-6x248m": "/absolute/checkpoints/tinymistral-6x248m",
    "qwen3-8b-4bit": "/absolute/checkpoints/qwen3-8b-4bit"
  }
}
```

(Paths above are placeholders for illustration; the operator supplies real absolute paths.)

Rules enforced by `prepare` before any budget reservation:

- `purpose` is `"comparison"` or `"pilot"` only (no `preparatory`/`acceptance` reuse of baseline
  allowances). `session` is 1 or 2 and `precision` is 1 or 0, with the frozen comparison
  schedules (`comparison_orders` in session 1; reversed cells and reversed block orders in
  session 2) and `predecessor` chain recomputed over the selected workers.
- `budget_ledger` must resolve to the protocol's canonical ledger (`~` resolved via `pwd`
  account home, matching `launcher.canonical_ledger`), outside the checkout; `output` must not
  exist and must be outside the checkout and disjoint from the ledger.
- `pilot` requires `pilot_cell` naming one complete 30-worker cell of the frozen session plan;
  `comparison` selects all nine frozen cells by default (270 workers), or a nonempty unique
  subset via optional `cells` (whole cells only; `pilot_cell` and `cells` are mutually
  exclusive). `full_scope` is true only for a full nine-cell `comparison` session.
- Checkout must be clean at a real `git rev-parse HEAD` (`checkout_identity`), Java binary and
  classpath file must exist; its text digest and ordered `java_classpath_entries` content digests
  are pinned into the plan and re-verified per job,
  `artifact_dirs` must name all three manifest text cases and existing directories. `MLX_DISABLE_COMPILE`
  must be absent from launcher, envelope and workers (checked before native initialization and
  recorded as `{'present': False, 'value': None}`).
- Budget reservation: `purpose: comparison` charges bucket `comparison` with maximum
  `limits.comparison.session` = 86,400 s (reserving full session cap; actual session deadline is
  capped by `reservation['reserved_seconds']`); `purpose: pilot` charges bucket `shared_other`
  with maximum `limits.comparison.cell` = 28,800 s (the runbook's single-cell pilot reservation
  figure). Minimum reservation is `3600 + 60` s (worker limit + grace). Both purposes write
  `qualification_status: 'pending'` and `default_enablement: false`. A pilot still requires
  prior owner authorization and a `shared_other` balance/allocation review — the code does not
  authorize it.

Timeout split (explicit and tested): Java inner jobs carry `timeout_s = 3600` (comparison worker
limit). The frozen Python P worker (`tools/decode-baseline/worker.py`, digest-pinned in
`workloads.json`) rejects any `timeout_s` other than the manifest's `run_policy.worker_timeout_s`
(1800 s), so P's inner job keeps **1800 s**. P's internal self-watchdog is therefore strictly
tighter than — never looser than — the launcher's outer per-worker process-group deadline of
**3600 s + 60 s grace** (capped further by cell, session and reservation deadlines). Java's
3,600 s inner deadline is anchored at worker entry (`System.nanoTime()` on entry, before
`validateJob` hashes checkpoint files), so checkpoint digest hashing, model load, requests and
the 10 s watchdog backstop grace all finish inside the outer process-group kill window. No frozen
worker source or manifest byte was changed to achieve this.

### Failure and stop semantics (explicit comparison rule)

Plan §6 freezes "Stop on the first exhausted applicable limit and retain all partial evidence".
Whether non-deadline worker failures must also stop a comparison session was explicitly left open
by the runbook. This implementation resolves it as follows:

- **Deadline exhaustion always stops the session.** Before each worker, `clock() >= deadline`
  stops with `stop_reason: 'deadline'` and leaves remaining workers `not-started`. Launcher
  deadline checks raise `DeadlineExhausted` directly (`execute` pre-start, post-`host-before`
  observation, post-`host-after`, and post-report validation) — never message-text matching —
  alongside supervisor `subprocess.TimeoutExpired` (after `execute` kills and reaps the group),
  worker self-timeout exit status 3 (`DeadlineExhausted` raised by `validate_report`), and
  session/cell deadline crossings after a worker. All stop the loop with `stop_reason` set to
  `'deadline'` or `'deadline-after-worker'`. A short session report is never
  `'transport-complete'` when any worker failed or was not started.
- **Non-deadline worker failures are contained, bounded by global and per-arm failure caps.**
  A worker exiting 1 (validation/model failure), missing its report, or failing
  digest/transport validation with time remaining is recorded `'failed'` with its exception
  message and continues to the next scheduled worker while deadlines remain. Two consecutive
  failure counters guard continuation:
  - `consecutive_failures` counts failures across all arms and resets to 0 on any
    `transport-complete` worker. Reaching `MAX_CONSECUTIVE_FAILURES = 5` stops with
    `stop_reason: 'consecutive-failures'`.
  - `arm_failures[arm]` counts consecutive failures of one specific arm and resets only when
    **that same arm** is `transport-complete`. Reaching `MAX_ARM_CONSECUTIVE_FAILURES = 3`
    stops with `stop_reason: 'consecutive-arm-failures'`. This catches one systematically
    broken arm (e.g. a missing/broken Python `.venv` failing every P while Java arms
    interleave and succeed, which never trips the global consecutive counter) within the
    first three attempts of that arm (well under 20 workers) rather than burning all 270.

  Either stop leaves remaining workers `not-started`. `record.status` is persisted as
  `'running'` before the worker directory is created, `stdout.txt`/`stderr.txt` are pre-created
  before host observation and opened `'ab'` by `execute`, and `make_job` runs inside the guarded
  `try`, so even pre-spawn failures produce summarizable partial evidence. Incomplete
  blocks/cells close `complete: false` and never upgrade to acceptance claims; this containment
  differs deliberately from the B/P baseline launcher's stop-on-first-failure and is documented
  here and in `COMPARISON-RUNBOOK.md`.
- **Integrity drift stops immediately, not as a worker failure.** `make_job` re-reads the
  classpath file bytes once per worker and verifies their SHA-256 against
  `plan.java_classpath_file_sha256`. It also hashes each explicit classpath file (including jars)
  and each directory tree: sorted relative file names and file SHA-256 values are serialized as
  compact ASCII JSON and hashed. Only direct Gradle resource outputs at
  `*/build/resources/<source-set>` (without a file suffix) may be absent; these are recorded as
  `{"path": "...", "kind": "absent"}` and rechecked for continued absence. Missing jars and all
  other missing paths fail `prepare` before budget reservation. Wildcards and symlinks are refused.
  Appearing, removed or changed build outputs fail the comparison against `plan.java_classpath_entries`.
  A mismatch raises `IntegrityError` (a `ValueError`
  subclass, distinguished by type before the generic worker-failure handler), marks that
  worker `'failed'`, and stops the session at once with `stop_reason: 'integrity-failure'`
  and remaining workers `not-started` — matching baseline fail-fast behavior for integrity
  violations and never attempting further workers after evidence drift is detected.
- Ledger finalization follows `Budget` rules: a cleanly ending loop calls `budget.finish()`
  (charging actual elapsed time). Signal interruption (`SIGINT`, `SIGTERM`, `SIGHUP` to the
  launcher, never `SIGKILL`) runs the existing baseline `terminate`/`begin_interruption` cleanup
  paths: process group killed and reaped within 5 s, reservation finished with elapsed charge;
  if worker termination cannot be confirmed within 5 s, `worker termination unconfirmed; full
  reservation retained` is raised and the reservation stays open, requiring the reviewed
  [recovery procedure](#reservation-history-and-reviewed-recovery) before any further launch.

### Summary, verification and section-7 evaluation

Run from the repository root (pure Python 3.9+, no MLX import, never launches workers; outputs
must be outside evidence roots and use exclusive-create `'x'` so existing summaries are never
overwritten):

```sh
python3 tools/decode-performance/comparison_summarize.py session /path/to/session-root --output /path/to/summary.json
python3 tools/decode-performance/comparison_summarize.py verify /path/to/session-root /path/to/summary.json
python3 tools/decode-performance/comparison_summarize.py evaluate /path/to/s1-p1 /path/to/s2-p1 --thresholds /path/to/thresholds-p1.json --output /path/to/eval-p1.json
python3 tools/decode-performance/comparison_summarize.py evaluate /path/to/s1-p1 /path/to/s2-p1 /path/to/s1-p0 /path/to/s2-p0 --thresholds /path/to/thresholds-both.json --output /path/to/eval-both.json
python3 tools/decode-performance/comparison_summarize.py verify-evaluate /path/to/s1-p1 /path/to/s2-p1 /path/to/s1-p0 /path/to/s2-p0 --thresholds /path/to/thresholds-both.json --summary /path/to/eval-both.json
```

`comparison_summarize.py` is independent of the launcher (selection rules and schema strings are
restated and pinned together by tests, like `summarize.py`):

- **Strict JSON and evidence inventory.** Duplicate object keys, nonfinite numbers (`NaN`/
  `Infinity`), non-finite floats, symlinks, special files, unknown files/directories and missing
  required files all fail verification. `transport-complete` workers have an exact fixed 10-file set
  (`job.json`, `worker-report.json`, `stdout.txt`, `stderr.txt`, `host-before.json`,
  `host-after.json`, `raw/job.json`, `raw/report.json`, `raw/worker-claim`, `raw/worker-ready`).
  Failed (non-`not-started`, non-complete) workers allow any subset of those same 16 names —
  nothing individually required, so a failure in `make_job`, `observe()` or before `execute()`
  still summarizes — plus only known atomic-write leftover temp names in their own directory and
  `raw/`: `*.<32-hex>.tmp` (`budget.atomic_json`), `.report-<pid>.tmp` (Java worker atomic report
  write) and `report.json.tmp.<pid>` (frozen Python worker). Any other file or directory, and any
  temp file on a complete worker, is rejected; `not-started` workers must have no directory.
  Every file's SHA-256 is recorded in `summary.evidence` and re-checked after summary
  computation so evidence cannot change mid-summarize.
- **Plan and identity checks.** Reconstructs the frozen comparison plan plus scope selection
  (`expected_workers`), verifies every plan worker and field, predecessor chain, block orders,
  `full_scope`, `protocol_sha256` (frozen digest), comparison metric contract digest, classpath
  file digest (and identical `java_classpath` text across all jobs), git SHA,
  `qualification_status: pending` and `default_enablement: false`.
  Per complete worker it verifies `job.json`, `worker-report.json` and `raw/job.json` consistency,
  the exact expected command vector for the arm, environment (`inherited_environment` plus
  precision override), `MLX_DISABLE_COMPILE` absence, marker files (`worker-claim` /
  `worker-ready` `pid` and identity), raw code SHA/dirty=false/manifest/precision/`instrumented:
  false`, and per-runtime versions/device identity constant within each runtime across the
  session. Timings and memory fields are re-validated and throughput recomputed from `event_s`.
  Execution decisions are checked against expected per-arm effective flags and MoE compiled
  fallback reason presence (`comparison_metrics.worker_metrics`).
- **Cell and block outputs.** Grouped by `(cell, block)` with uniqueness checks on
  `(cell, block, arm)`; blocks must contain all five arms (`B`, `A`, `C`, `AC`, `P`), and a
  `complete` cell requires all six blocks with `transport-complete` status and no extra blocks.
  Complete cells publish `blocks` (`tokens_match_b`, `tokens_match_p`, matched cross-runtime
  `X/P` ratios), `metrics` (direct X/B pairing, interaction, AC/A and AC/C for the five timing
  metrics), `memory` (Java-only pairing for the four memory metrics), `java_over_python`
  (aggregated quantiles per Java arm only when all six blocks' token sequences match that P
  worker; `null` otherwise), `java_absolute` (warm medians, memory, `load_s`, `first` quantiles),
  `all_java_tokens_match_b`, `io_affected` (worker flags or manifest `io_affected_cells`) and
  `java_repeatability_spread` on B. Incomplete cells publish `complete: false` and explicit
  `reasons` with `null` ratios — partial-block ratios are never computed.
  Java-only `memory` pairings also carry `ratio_available`/`absolute_only` and per-arm `absolute`
  quantiles: per §7, a zero baseline (B) memory field reports absolute values only (`median_ratio`
  and ratio fields `null`) and cannot satisfy the ratio gate; auxiliary `AC_over_A`/`AC_over_C` and
  `interaction_factor` are `null` whenever their denominators are zero.

`evaluate` consumes only freshly recomputed session summaries (`purpose: comparison`, 2 roots of
precision 1 or 4 roots covering precision 1 and 0, each precision having sessions 1 and 2, distinct
root paths and no duplicate `(precision, session)` pair across all roots). All evaluated summaries —
including across precision modes — must match in `git_sha`, classpath file/content digests
(`java_classpath` text is also verified identical across jobs within each session), protocol/contract digests,
runtime/device identities, `java_executable`, `artifact_dirs`, non-`MLX_ENABLE_TF32` environment
entries and cell scope, so a TF32=0 pair from another build or environment cannot be combined with a
TF32=1 pair. Cell scope compares the actual selected cell sets and `full_scope`; raw launch-list
order and implicit versus explicit selection of all nine cells do not affect pairing.
Thresholds are an explicit input file — the evaluator never invents or defaults them:

```json
{
  "schema": "jmlx-decode-performance-comparison-thresholds-1",
  "provenance": "owner-reviewed threshold record reference (path, digest or dated decision id)",
  "wp0_summaries": [
    {"path": "/evidence/wp0-s1-p1-summary.json", "sha256": "<file SHA-256>", "cells": ["<cell-name>"]},
    {"path": "/evidence/wp0-s2-p1-summary.json", "sha256": "<file SHA-256>", "cells": ["<cell-name>"]}
  ],
  "owner_overrides": {
    "1/<cell-name>/cached_bytes": "dated owner decision for unavailable WP0 memory spread"
  },
  "by_precision": {
    "1": { "<cell-name>": { "streaming_decode_tps": 0.05, "...": 0.05 } }
  }
}
```

`by_precision` keys must equal the exact set of evaluated precisions, and every evaluated cell
needs every one of the 9 timing+memory metric keys with a finite threshold **>= 0.05**.
`wp0_summaries` pins the owner-selected baseline summary files by absolute path and file SHA-256.
The schema is `jmlx-decode-performance-summary-1`; the frozen producer purposes `preparatory`
and `acceptance` are accepted. Either purpose still requires the separate owner review;
re-verify those archived summaries against WP0 roots with the baseline `verify` command before
selecting them. Each pin's `cells` selects the cells governed by that summary, allowing the accepted
rerun to replace a contaminated session for particular cells. Duplicate precision/cell/session
selections, wrong summary schemas/purposes and digest drift are rejected. A pin may include cells
outside the evaluated comparison scope, but it must cover at least one evaluated cell; wholly
irrelevant pins are rejected before publishing provenance.
For every metric/cell/precision with both WP0 session spreads, the evaluator requires
`threshold >= max(0.05, session1_spread, session2_spread)`. An owner override cannot lower a known
spread. If either spread is missing (notably memory and `qwen3-8b-4bit/2048`), a nonempty dated
owner decision must appear in `owner_overrides` under `"<precision>/<cell>/<metric>"`; the threshold
must still meet the floor and any available spread. Unused overrides are rejected. The example
above is schematic: all missing metrics need their own override, and all values must be written
explicitly. Evaluation enriches each `wp0_summaries` pin with the `purpose`, `session` and
`precision` read from the digest-verified summary; `uses_preparatory_wp0` flags any referenced
preparatory summary for owner review. It also records `owner_overrides`, `uses_owner_overrides`,
and a nullable `owner_override` on each metric/precision row so undecided arithmetic is
explicitly marked.
Rule arithmetic per cell and arm (`A`, `C`, `AC`):

- Warm throughput benefit (`improvement > threshold`, strictly) from the **TF32=1** session pair.
- Latency (`ttft_s`, `full_generation_s`) and memory regression (`regression > threshold`) in
  both sessions of an evaluated precision blocks that mode.
- TF32=0 throughput slowdown (`regression` on higher-is-better TPS, i.e. `1 - R`, exceeding
  threshold in both TF32=0 sessions) sets `tf32_0_slowdown_blocks_cross_mode` and blocks the arm.
- Zero-baseline memory rule: a memory metric with a zero baseline (B) denominator has
  `ratio_available: false` on its ratio rows and adds a blocking reason (`zero baseline memory …
  absolute reporting only, memory ratio gate not satisfied`), while absolute values remain
  published in session summaries.
- Cell ineligibility reasons: incomplete blocks in any evaluated session, `io_affected` label in
  any evaluated session, or `all_java_tokens_match_b` false (Java greedy tokens differing from B).

Evaluation output (`jmlx-decode-performance-comparison-evaluation-1`) reports `default_rules_pass`
and `blocking_reasons` per arm/cell alongside all ratios/improvements/thresholds, `full_five_arm_nine_cell_scope`
(true only when every session is a complete nine-cell full-scope session) and
`tf32_0_cross_mode_guard_evaluated`. **Every summary and evaluation JSON hardcodes
`qualification_status: 'pending'` and `default_enablement: false`** (the same tool-constant
convention as the WP0 baseline summaries and repeatability reports): only the owner's dated
decision under §7 can enable a default, and WP5's report/roadmap gates still require the real
off-host runs and their four-arm report.

### Offline tests and CI

- `scripts/tests/test_decode_performance_comparison.py` (39 tests, pure Python, in the
  Linux `java` job's `Verify Phase 9 evidence and verifier regressions` step in `.github/workflows/ci.yml`)
  runs real `comparison_launcher.launch` with fake inner subprocesses routed through the real
  `comparison_worker.py` envelope: 30-worker pilots, full 270-worker 9-cell sessions 1 and 2,
  budget bucket selection and ledger finalization, non-deadline containment with global
  (`MAX_CONSECUTIVE_FAILURES = 5`) and per-arm (`MAX_ARM_CONSECUTIVE_FAILURES = 3`) failure caps
  and reset behavior — including the reproduced single-arm-always-fails case (`P` or `A` failing
  on every attempt over 60 workers while other arms succeed, which now stops early instead of
  running all 60) — immediate classpath `IntegrityError` stop (`stop_reason: 'integrity-failure'`,
  zero further workers attempted), pre-`job.json`/`make_job` and `observe()` failures with missing
  stream files and leftover temp-file inventory acceptance (while complete workers stay exact),
  typed `DeadlineExhausted` / timeout exit-3 / `TimeoutExpired` stops, strict
  inventory/tamper/duplicate-key/symlink/missing-file rejection, execution-flag tamper rejection,
  envelope environment and contract-pin refusals, zero-baseline/zero-numerator memory rules, 5%
  threshold floor plus digest-pinned WP0 spreads and explicit missing-spread overrides,
  frozen `summarize.summarize()` outputs from real preparatory/acceptance producer paths,
  preparatory threshold provenance, reordered/implicit cell selections, missing-file rejection
  before budget reservation, classpath directory/jar/absent-entry drift, precision-specific
  zero-memory reasons, JVM agent refusals, duplicate `(precision, session)` and cross-precision
  build/classpath/git identity rejection, and `evaluate` benefit/regression/TF32=0 gates plus `verify`/`verify-evaluate` round-trips.
  It also runs **real Java `ComparisonWorker` reports** (committed, SHA-256-pinned fixture
  `scripts/tests/fixtures/comparison-worker-real-reports.json`: two unmodified 26-request × 128-token
  reports from real runs — arm AC on tiny Llama and arm C on the tiny Mixtral golden checkpoint, with
  local absolute path strings normalized to `/repo`/`/work`) through `comparison_metrics.worker_metrics`
  and verifies strict event-time monotonicity, `return_s` boundary and memory invariants reject tampered
  copies.
- `ComparisonWorkerTest` (`@EnabledIfNativeAvailable`, added to `native_suites.py` for `jmlx-models`
  `test`, 7 tests) tests arm mapping, job validation and tamper cases (including blank `out_dir` on both
  `validateJob` and in-process `run`), checks failed reports before native-load/OOM Error rethrow
  and JVM-agent refusals, executes all four Java arms B/A/C/AC end-to-end on a tiny Llama
  model verifying exact cross-arm greedy token equality, observed effective flags, native memory/RSS
  blocks, sticky claims and clean exit codes, runs arms B/A/C/AC on the committed tiny Mixtral
  checkpoint verifying `effective_async` on A/AC (MoE pipelining qualification), `effective_compiled:
  false` with non-null `compiled_fallback` on C/AC, and identical greedy tokens across all four arms.
  `launcherAcceptsClasspathProducedByGradle` consumes the classpath emitted by Gradle's
  `writeDecodePerformanceClasspath` task (a `test` dependency), including its nonexistent
  resource-output directories. The fixture drift guard
  (`freshWorkerReportsMatchFixtureKeysAndPassPythonWorkerMetrics`) produces **fresh**
  26-request × 128-token Java reports (dense AC and MoE C) on every native test run,
  asserts top-level/`worker`/`requests[0]`/`memory` key sets equal the committed fixture's key sets, and
  invokes `python3` on `comparison_metrics.worker_metrics` against the fresh reports to prove they pass.

#### Regenerating `comparison-worker-real-reports.json`

Only needed when `ComparisonWorker`'s report format or expected fields change intentionally (the
Java freshness test above fails first if fresh reports drift from the committed fixture). Generate
two real in-process runs in a JUnit/package-local helper under `se.alipsa.jmlx.models` (or reuse the
fresh-report loop in `freshWorkerReportsMatchFixtureKeysAndPassPythonWorkerMetrics`):

1. Use a throwaway clean git repository (outside the checkout, e.g. `git init` + one empty commit)
   as `Anchors.canonicalRepo()` so `identity.code.dirty` is `false`; use its `HEAD` SHA for `git_sha`
   in both inner job and outer `job['git_sha']`. Keep the fixture manifest JSON **outside** that clean
   repo so its untracked bytes never make `git status --porcelain` non-empty.
2. Build two manifests with `first_requests=1`, `warmups=5`, `measured_requests=20`,
   `emitted_tokens=128`, `worker_timeout_s=1800`, `cache_regime='primed-per-request'`,
   `io_affected_cells=[]` and `controlled_generation.prompt_lengths` containing the case's prompt
   length. For `dense_ac` use `TinyCheckpoints.randomLlama(dir, 17L, 2, false, false)` with case name
   `tiny-dense`, role `dense-unquantized`, prompt length `12`, IDs `[(i % 8) + 1]`; for `moe_c` use
   `tools/hf-reference/goldens/checkpoints/mixtral` (hash every regular file in `files`, keep its exact
   `model.safetensors` set) with case name `tiny-moe`, role `moe`, prompt length `1`, ID `[1]`. Compute
   `prompt_sha256` over compact canonical JSON IDs (`[1,2,...]` without spaces). Set `metric_contract_sha256`
   to the real `v1/comparison-metrics.json` digest, `timeout_s` to `3600`, and `precision_env` to the
   JVM's `MLX_ENABLE_TF32` (`'1'` when set to `'1'`).
3. Invoke `ComparisonWorker.run(jobPath, anchors)` in a JVM with `MLX_ENABLE_TF32` exported to the same
   value and `-Djmlx.library.path=<repo>/native/install/lib`. Confirm exit code `0` and `status: 'ok'`.
4. Assemble `{"dense_ac": {"moe_cell": false, "job": {"identity": {"arm": "AC"}, "git_sha": ..., "inner_job": ...}, "raw": ...}, "moe_c": {"moe_cell": true, ...}}`,
   serialize compact sorted JSON with one trailing newline, replace local checkout prefixes (such as
   `/Users/<name>/...`) with `/repo` so no local usernames enter the tree, write to
   `scripts/tests/fixtures/comparison-worker-real-reports.json`, and update `REAL_FIXTURE_SHA256` in
   `scripts/tests/test_decode_performance_comparison.py` to the new file's SHA-256. `worker_metrics`
   ignores the stored path strings, so path normalization does not change its result; re-run both
   `python3 scripts/tests/test_decode_performance_comparison.py` and `ComparisonWorkerTest`.

## Preparatory logit qualification evidence

`qualification.py` plans and checks offline evidence for WP0's next qualification step.
The verifier itself imports no native runtime and launches no processes or model work;
the native capture producers are the separate workers documented below. Ordinary
historical headline reports cannot supply full logit rows, so captures come only from
those workers. All outputs retain `qualification_status: pending`,
`baseline_eligible: false` (comparisons), and `default_enablement: false`, even when
every numerical check passes.

```sh
python3 -I tools/decode-performance/qualification.py plan
python3 -I tools/decode-performance/qualification.py compare \
  /archive/reviewed-policy.json /archive/java-capture.json /archive/python-capture.json \
  --output /archive/logit-comparison.json
python3 -I tools/decode-performance/qualification.py verify \
  /archive/reviewed-policy.json /archive/java-capture.json /archive/python-capture.json \
  /archive/logit-comparison.json
```

The plan names all three cases and both precisions, the current protocol/workload pins,
model revisions/file inventories/stored dtype counts, and the actual prompt and continuation
IDs. Its scope is the inherited 32-token qualification prompt, 33 fixed-context logit rows
(prefill plus the 32 IDs from `prefix512[32:64]`) and 16 actual greedy tokens/logit rows.
This scope does not establish 512/2048-prompt qualification or the 128-token headline contract.
Native capture coverage, effective dtypes/casts, loaded runtime identity, stock divergence,
longer-prompt coverage review and the remaining WP0 gates stay pending.

Each comparison requires one explicit policy, bound to one case, precision and clean code SHA.
The inherited workload contains historical observations, not machine-readable absolute and
relative tolerance limits; the tool invents no defaults and does not infer a limit from a
new observed error. Freeze reviewed, dtype-appropriate values before capturing evidence, as
required by the Phase 8.2 qualification contract carried into 9.1. A policy has exactly:

| Field | Meaning |
| --- | --- |
| `schema` | `jmlx-decode-performance-qualification-policy-1` |
| `case`, `precision` | One planned case and integer `0` or `1`. |
| `code_sha` | Full 40-character clean capture checkout SHA, common to both runtimes. |
| `protocol_sha256`, `workloads_sha256` | Exact pins emitted by `plan`. |
| `absolute_tolerance`, `relative_tolerance` | Explicit finite, nonnegative numbers; no defaults. |
| `minimum_greedy_margin` | Explicit finite number at least the inherited 0.05 bound. |
| `reviewed_by`, `reason` | Nonempty review identity and rationale for the numerical policy. |

The six WP0 qualification policies live in `tools/decode-performance/policies/` — one per
case per TF32 mode — committed for review rather than invented at run time. The tolerance
values, their derivation and the draft status live in each file's `reason`: the reviewer
signs off on that text, it is part of the hashed policy bytes, and approval is its own
commit — rewriting a reason changes the bytes and therefore the `policy_sha256` every
capture binds, so jobs are built only from the merged, approved file. That is enforced,
not a convention: `capture.py`'s job builder and both capture workers refuse a policy
whose `reviewed_by` (after stripping whitespace, case-insensitive) still starts with
`pending` or whose `reason` still starts with `draft`.

These six policies are historical qualification facts bound to the **pre-freeze**
protocol digest `c9ab40d0…`, and the freeze act means the shipped tools can no longer
re-verify them from a post-freeze checkout: `validate_policy` requires a policy's
`protocol_sha256` to equal the current protocol's digest (now the frozen
`a402a4f8…`), so `qualification.py verify` refuses the archived comparison reports
(and the reports also pin the pre-freeze `protocol.py` source digest `b656d455…` in
`verifier_sources_sha256`), and `capture.py job` can no longer build a job from them.
Historical re-verification requires a checkout of `bb94a7b` (or `6318c298`; at both,
the verifier sources and the pre-freeze protocol are byte-identical) — recorded in
`req/plans/evidence/phase9-1-wp0-qualification-2026-12-09/README.md` and the freeze
record. Post-freeze qualification requires new policies binding the frozen protocol
digest; qualifying changed code requires new policies by design anyway.

Captures run from a clean checkout at the policy's bound `code_sha` (both workers enforce
it at capture time), and the job builder makes the matching rule self-enforcing: it hashes
the producer source as the blob committed at the policy's `code_sha` (`git -C <repo-root>
cat-file blob`, the guaranteed-raw form, never a working tree), so the pinned
`producer_source_sha256` is the bytes the workers re-hash from their clean capture
checkout — a builder run from a checkout at the wrong commit, or with modified worker
files, still pins the correct digest. One recorded assumption closes the remaining gap:
the committed blob is what the workers see in their checkout as long as no checkout-time
conversion touches the path. Two conditions, one per side of that gap: the repository has
no `.gitattributes` rules for the `.py`/`.java` producer sources (a repository fact), and
the capture host must not check those paths out with CRLF conversion, a per-user/per-clone
requirement no repository can guarantee. `core.autocrlf=true` is the setting that
converts; `core.eol=crlf` alone does not (it applies only where git treats a path as
text, via a text attribute or `autocrlf=true`, and `git check-attr` reports the text
and eol attributes unspecified for the producers). `core.autocrlf=input` and unset both
leave checkout bytes untouched. A converting host would check out CRLF bytes the workers
hash and refuse (a safe failure, but a confusing cause). The builder's repository (or
`--repo-root`) must therefore be a git checkout whose history contains `code_sha`; its
own HEAD and working-tree state are irrelevant. The approved policy file itself must
never be placed inside that capture checkout — the approved bytes are produced by the
approval commit, and copying them in dirties the tree, which the workers refuse. It is
passed by path from the evidence archive, whose copy must hash to the reviewed policy's
exact SHA-256.

A capture has schema `jmlx-decode-performance-logit-capture-1` and exactly these fields:

| Fields | Required content |
| --- | --- |
| `runtime`, `adapter` | `java` then `python`; adapter `historical-controlled`. Stock captures are refused. |
| `case`, `precision`, `code_sha`, `protocol_sha256`, `workloads_sha256` | Identical to the reviewed policy. Precision must be an integer. |
| `policy_sha256`, `dirty` | SHA-256 of the policy's exact bytes, and boolean `false`. |
| `model_revision`, `model_files`, `stored_dtype_histogram` | Exact planned revision, full manifest file inventory and stored dtype counts. Counts must retain integer JSON types. |
| `runtime_version`, `producer_source_sha256` | Nonempty reported runtime version and full SHA-256 of the capture producer source. |
| `compile_environment` | Exactly `{"present": false, "value": null}`, attesting `MLX_DISABLE_COMPILE` was absent in the capture process. |
| `prompt_ids`, `fixed_continuation_ids` | Exact planned 32 prompt IDs and 32 continuation IDs. |
| `fixed_logits` | 33 arrays of evaluated, finite, full-vocabulary logits, one row before any continuation ID is fed and one after each fed ID. |
| `greedy_tokens`, `greedy_logits` | 16 selected token IDs and their 16 full-vocabulary evaluated logit rows, starting at prefill and then feeding each prior selected token through a fresh per-request cache. |

Both fixed and greedy captures use a fresh full-retention cache and the same own-head,
last-position-only projection contract as the historical controlled adapter. The capture
contract requires one evaluated prefill result shared by both sequences: the fixed and
greedy prefill rows must be bit-identical within each capture and the verifier refuses a
capture whose two prefill rows differ. A producer must reuse that single prefill result
instead of running a second prefill pass; repeated independent prefills are not assumed to
be bit-identical under either precision mode. Model files, dtypes, clean state, producer
source and compile environment are producer attestations checked for consistency, not
independent proof that the running process consumed those bytes or used that native pair.
A policy reviewer field is also an attestation, not a signature. Native workers must still
capture and verify that provenance before real model qualification can be accepted.

### Native capture workers

Two workers implement the capture contract, one per runtime, consuming the same job file.
The job (schema `jmlx-decode-performance-capture-job-1`) is built offline by `capture.py`
and binds the run to the reviewed policy file and the repository's pinned plan:

```sh
python3 -I tools/decode-performance/capture.py job \
  --case <case-name> --precision <0|1> --runtime <java|python> \
  --policy /archive/reviewed-policy.json \
  --artifact-dir <checkpoint-dir> \
  --output /archive/capture-job.json \
  --capture-output /archive/capture.json
```

`--output` receives the job file; `--capture-output` is the new, exclusive path the
worker writes its capture to (the job's `output_path` field). The two must name
different, new paths: both workers refuse an existing `output_path`, and the job file
necessarily exists at `--output` by the time a worker reads it, so a same-path job would
be dead on arrival. The builder refuses nearly every such condition before its artifact
verification: an existing job file, a missing parent directory, an existing capture
output (`exists()` follows symlinks, so `is_symlink()` catches the dangling ones too),
and — via `resolve()`, which normalizes both paths — any alias of the job file that
comparison can see. A case- or Unicode-variant spelling of the job file is invisible to
that comparison on a case-/normalization-insensitive volume (the default,
case-insensitive APFS is both; case-sensitive APFS volumes exist), so the capture path
is checked again immediately after the job file is written. There, a volume alias — or
a capture path that appeared concurrently during the build — refuses the job and
removes the job file again: on an alias that is the capture path's own file, leaving
the volume as the pre-checks found it; on a concurrent creation only this builder's
file is removed, and the other process's file stays untouched. The workers re-check all
of these at capture time regardless; the pre-checks exist to fail a mistaken invocation
before minutes of checkpoint hashing, not to add a boundary the workers do not already
enforce. The workers' own existence checks share the dangling-symlink blind spot (they
refuse an occupied path only at link() time, after a full capture), but they are pinned
producer sources, so fixing them would rebind every policy — a deliberate follow-up.

Run the builder from any checkout that contains the `--capture-output` fix — it need
not be at the policy's `code_sha`, because the producer pin is hashed from the
repository history via `--repo-root`. The workers, by contrast, run from the separate
clean checkout at the `code_sha`; a builder older than this fix rejects the example's
`--capture-output` as an unrecognized argument. Both paths must live outside the
workers' capture checkout: the clean-tree rule reads plain `git status --porcelain`,
so the job file (which must exist before a worker runs) would already dirty the tree,
and a capture output written inside it would dirty the checkout for every subsequent
run from it — the same "outside the checkout" rule the launcher spec follows.

| Job field | Meaning |
| --- | --- |
| `schema`, `runtime` | `jmlx-decode-performance-capture-job-1`; `java` or `python` — each worker refuses the other runtime's job. |
| `case`, `precision` | One planned case name and integer precision, both also bound in the policy. |
| `policy_path`, `policy_sha256` | The reviewed policy file and the SHA-256 of its exact bytes. |
| `code_sha`, `protocol_sha256`, `workloads_sha256` | Clean-checkout SHA and the plan's two digests. |
| `model_revision`, `model_files`, `expected_dtype_histogram`, `vocab_size` | Plan-derived checkpoint identity. |
| `prompt_ids`, `fixed_continuation_ids` | The planned 32 prompt and 32 continuation IDs. |
| `artifact_dir`, `output_path` | Checkpoint directory and the new, exclusive capture output path, set by `--capture-output` (distinct from `--output`, which receives the job file itself). |
| `producer_source_path`, `producer_source_sha256` | The worker's own source, re-hashed from the anchored checkout at capture time. |

Job building verifies the artifact against the plan (per-file digest and size, exact
safetensors set, recomputed dtype histogram), derives the plan context (revision, file
inventory, expected histogram, vocabulary size, prompt IDs and the `prefix512[32:64]`
continuation slice), and writes exclusively to a new path. Both workers then run the same
pre-native validation chain: job shape, policy binding (the job must equal the policy field
for field, and the policy must pass the inherited tolerance checks), plan re-derivation
from the repository's own `v1` copies, producer attestation, a clean checkout at the
policy's `code_sha`, and artifact verification. Evidence documents (policy, protocol,
workloads) are each read exactly once — symlink-checked and opened without following
symlinks — so the SHA-256 pin and the enforced fields come from the same bytes, and
duplicate JSON keys are refused wherever a document is parsed, mirroring the frozen
journal rule. A checkpoint size pin is compared as a 64-bit integer whenever present (the
real plans pin multi-gigabyte files), and a non-integer pin is refused rather than
ignored.

The capture loop is identical on both sides: one evaluated prefill shared by both
sequences (row 0 is the same host read-back, so the capture's two prefill rows are
bit-identical by construction), then the post-prefill cache is forked; 32 fixed steps
advance the original cache feeding the pinned IDs, and 15 greedy steps advance the fork
feeding the first-maximum (lowest index) of each prior read-back row. `greedy_tokens` is
the first maximum over all 16 greedy rows, matching the verifier's own recomputation.
Every step evaluates its logits and cache state before the row is read back.

Python worker, under the frozen reference venv in isolated mode:

```sh
tools/decode-baseline/.venv/bin/python -I \
  tools/decode-performance/logit_capture_worker.py /archive/capture-job.json
```

The Python worker sets `MLX_ENABLE_TF32` from the job before any mlx import, requires the
GPU default device, re-checks the venv pins and the full installed `mlx_lm` source freeze,
and re-validates its assembled capture with the frozen `qualification.validate_capture`
before writing.

Java worker, from the same clean checkout; the classpath task of the launcher section above
also serves it:

```sh
./gradlew :jmlx-models:writeDecodePerformanceClasspath
MLX_ENABLE_TF32=<0|1> java --enable-native-access=ALL-UNNAMED \
  -Djmlx.library.path="$PWD/native/install/lib" \
  -cp "$(cat build/decode-performance/models-test-classpath.txt)" \
  se.alipsa.jmlx.models.LogitCaptureWorker /archive/capture-job.json
```

JDK 25 removed `System.setenv`, so the launcher owns the worker's process environment: the
Java worker verifies (not sets) that `MLX_DISABLE_COMPILE` is absent and `MLX_ENABLE_TF32`
equals the job precision, before any native initialization. Its capture drives the same
`DecoderModel` seam entries as the historical controlled adapter (`stepLogits` prefill,
one-token `decode` steps, `stepCacheArrays` evaluation), forks the post-prefill cache with
`KVCache.fork`, and attests its runtime identity from the staged native pin file it
actually runs against.

The Java worker asserts the process default device is the GPU — through the committed mlx-c
binding (`mlx_device_get_type` against `MLX.defaultDevice()`) — mirroring the Python
worker's requirement, so both runtimes' evidence is GPU-comparable. One documented
asymmetry against the Python worker: the Java worker's producer attestation hashes its
*source* in the pinned checkout while the JVM runs compiled classes from the build output —
the documented launcher flow recompiles from the same clean checkout, but a stale build
directory from a foreign checkout is not detectable from source hashes alone, so the
attestation is source provenance, not a binary hash. The Python worker runs its source
directly and has no such gap.

Both workers write the capture exclusively: fully serialized to a per-process temp file
created exclusively (an existing temp name or a pre-placed symlink is refused without
being written through or deleted — only this call's own temp file is ever removed),
fsynced before it is hard-linked into place (failing if the target exists, so a capture is
never overwritten), the link's directory entry fsynced afterwards (best effort), and temp
removed afterwards — a killed worker leaves no capture and a partial capture cannot exist.
A SIGKILLed worker cannot run the cleanup at all, so it can leave a stale `.capture.json.tmp.*`
file next to the output; stale temp files from killed runs are safe to delete, and only a
rerun whose process happens to reuse the killed worker's PID is refused until then.
A plain fsync does not flush the drive's write cache on macOS (that would need
F_FULLFSYNC), so the guarantee is flush-to-the-OS, not flush-to-the-drive. The offline
regression suites cover both sides:
`scripts/tests/test_decode_performance_capture.py` (Python, synthetic fixtures),
`LogitCaptureWorkerTest` (Java, offline validation matrix) and the native-gated
`LogitCaptureWorkerProtocolTest` (Java, end-to-end against the tiny vocab-4 fixture
artifact, including a seeded non-degenerate checkpoint whose rows are compared bit-for-bit
against an independent fresh-cache replay). The greedy cache's fork independence — the
`astype` copies that keep the fork from aliasing the original's slot buffers — is pinned
by an opt-in probe under the frozen venv:

```sh
tools/decode-baseline/.venv/bin/python -I tools/decode-performance/fork_check.py
```

It checks, for float32 and bfloat16, that advancing the fork leaves the original cache's
bytes untouched and — the worker-order direction — that advancing the original afterwards
leaves the fork's bytes untouched, with an aliasing negative control proving the check
detects the bug it guards against. Neither worker's self-check is the binding gate:
`qualification.compare_files` re-validates every capture at comparison time.

Two accepted limitations of the replay oracle are documented rather than closed here. The
independent fresh-cache replay reuses the same model-code seam entries the worker drives
(`stepLogits`, `decode`, `stepCacheArrays`), so it catches loop, cache, fork and
token-feeding bugs — a swapped sequence or an aliased cache diverges immediately — but not
a projection bug inside those shared entries; a wrong output-head projection would be
reproduced identically by the replay. And the artifact files are read more than once on the
capture path (the inventory hash, the safetensors header histogram and the model load each
open the files separately); the window between those reads is not closed by re-verification
alone — it could only be closed by loading the model from the already-verified bytes, which
the current `DecoderModel` load path does not support.

For every comparable row the verifier derives the lowest-index first-maximum argmax and
top-2 margin from the complete vocabulary. Per row it records the count of elements
violating `abs(java - python) <= absolute_tolerance + relative_tolerance * abs(python)`,
a SHA-256 over the canonical JSON of the complete violating-element list in index order,
and at most eight worst elements by error (token ID breaking ties), each with both values,
the absolute error and the allowed bound, plus the row's maximum absolute error and both
argmax/margin facts. The capped detail keeps a widely failing capture's report small and
its verification cheap; `verify` recomputes every element, the count, the digest and the
retained detail from the captures. The Python value is the relative-error reference and a
negative reference uses its magnitude; a zero reference leaves only the absolute tolerance.
Fixed-continuation rows remain comparable after an argmax mismatch because both runtimes
feed the pinned IDs. Greedy logit comparisons include the first divergent decision and
stop there, since later contexts differ. All 16 selected IDs, every positional token
mismatch and each runtime's own argmax/margin facts for all 16 greedy rows remain in the
report (`greedy_runtime_facts`); only the cross-runtime logit comparison stops at the
divergence. Exact top-2 ties obey the first-maximum rule and withhold
`matched_greedy_checks_passed`. Fixed argmax follows the inherited Phase 8.2 §2.4 rule: a
fixed-continuation step whose top-2 gap is below the inherited 0.05 bound is tie-eligible
and its argmax flip is not a hard mismatch. The bound applies to both runtimes' own gaps
(the larger of the two): a flip against a clearly separated top two is a hard mismatch
even when the other runtime's gap is small. The source never recorded per-runtime margins
for this classification — section 16.3's largest cross-runtime margin difference was
8.9e-4, far below the bound — so this is a deliberate conservative reading. Each row
retains its `tie_eligible` fact and its `below_margin_bound` fact against the policy
margin; the report keeps `fixed_argmax_hard_matched`, `fixed_argmax_tie_eligible_mismatches`
and the `fixed_continuation_identity_matches` verdict (hard matches plus tie-eligible
mismatches only), alongside the stricter `fixed_argmax_exact`. `matched_greedy_checks_passed`
additionally requires all fixed logits within tolerance, that identity verdict, 16 equal
greedy IDs, and all greedy rows within tolerance and at or above the margin bound. It
neither upgrades the historical 4-bit fixed-continuation claim nor accepts timing ratios.
Stock observations remain explicitly unavailable in this report and require separate evidence.

The comparison pins all three exact input byte digests and the SHA-256 of each of the three
verifier source files (`qualification.py`, `journal.py` and `protocol.py`), because the
verification arithmetic spans all three; a change to any of them invalidates a recorded
comparison on recomputation. `verify` recomputes the whole result, including those pins;
even a whitespace-only input edit invalidates the recorded comparison. Duplicate JSON keys,
nonfinite data, malformed shapes, wrong model/context/precision/policy links and
evidence-file symlinks are refused; the symlink rule covers the evidence file itself,
opened with `O_NOFOLLOW`, while symlinked parent directories are resolved by the OS and
are not themselves refused. Inputs are read without locks or writes, including read-only
archives. Output uses exclusive creation; it must differ from the evidence inputs and
cannot overwrite a prior report. The report is serialized before the file is created, and
a write that fails partway removes the partial file so a rerun to the same path is not
blocked. Exit 0 means the descriptive comparison was written or verified, including any
recorded numerical failures; exit 1 means invalid input, changed evidence or an output
error. It never means WP0 acceptance.


## Reservation history and reviewed recovery

New ledgers use `jmlx-decode-performance-budget-2`. Each reservation, finish or reviewed
reconciliation appends a numbered event linked to its predecessor by canonical-JSON SHA-256.
The initial link hashes the schema, experiment identity and reviewed ceilings.
The original reservation event keeps its full charge; the `entries` array is a materialized
view reconstructed from the entire history. Every open verifies event ordering, hashes,
legal state transitions, budgets and exact agreement of that view. An unresolved reservation
retains its full charge and blocks the next launch. A finish must immediately follow its own
reserve event; imported legacy reservations require reconciliation. These transition checks
validate structure, not the identity or authorization of the writer.

Reservation creation, replay and inspection sum charges with explicit left-to-right additions
in entry order. This preserves the pre-Python-3.12 accounting arithmetic across supported
interpreters; Python's built-in float `sum()` changed in 3.12. Fractional boundary reservations
therefore replay against the same remaining allowance, without rounding or a tolerance that
would permit spending above it.

This is not full compatibility with every earlier v2 ledger. A `-budget-2` ledger written by
Python 3.12+ before this change may contain a boundary reservation based on a compensated sum
that exceeds the allowance under left-to-right addition. Such a ledger is deliberately
rejected by replay, budget open and inspection with `reservation exceeds remaining budget`.
The committed synthetic `budget2-python315-boundary.json` fixture records this case.
No v2 arithmetic migration or compatibility command is provided. If this affects a real
ledger, preserve its original bytes, trusted anchors and evidence, and require an explicit
review of its accounting and recovery procedure before further use. Do not edit the charges
or recreate an empty ledger to restore allowance. No affected real ledger is known locally;
archives on other hosts have not been checked.

The compatibility decision for this preparatory change is to retain strict rejection and
ship without a v2 arithmetic recovery command. Cross-host archive verification remains
unverified; it is not a claim that no affected ledger exists. A discovered affected ledger
blocks further use of that account until its recovery has been separately reviewed against
the retained evidence. Designing that procedure requires the actual ledger and accounting
review; it is not an automatic conversion or an allowance reset.

Finalization publishes its new history before updating committed memory. On a publication
failure, its retry preserves the prior attempted prefix and appends a nondecreasing
`finish-adjustment` event for elapsed retry time. Charges are sampled just before each write;
that final write and later report persistence fall after the sample. This is host reservation
accounting rather than GPU-kernel timing. An overrun is recorded even if it exceeds the allowance.

Inspect an existing live ledger or archived copy without changing its accounting:

```sh
python3 -I tools/decode-performance/reconcile.py inspect /archive/reservation-budget.json
python3 -I tools/decode-performance/reconcile.py inspect /archive/reservation-budget.json \
  --contains-head <trusted-history-head>
```

`--contains-head` requires the current history to extend a retained trusted head, such as a
prior session report or recovery receipt. `--expect-head` instead requires an exact current tip.
Preserve the latest trusted heads separately from the mutable ledger; checking an older anchor
cannot detect the loss of later history that the anchor never covered. The journal and these
anchors require the same durable evidence retention as the raw measurements. Inspection of the
canonical live ledger takes the supervisor's lock and refuses while a live supervisor holds it.
Other paths are read as one byte snapshot without creating directories or lock files, including
read-only archives. Inspect stable archived copies to avoid a concurrent external writer.

A version 1 ledger is inspectable but cannot accept new reservations until explicit migration.
Prepare a reviewed migration spec using the current inspection's byte digest:

```json
{
  "schema": "jmlx-decode-performance-migration-1",
  "ledger": "/Users/you/jmlx-evidence-archive/phase9-1/reservation-budget.json",
  "expected_ledger_sha256": "<current ledger SHA-256>",
  "reviewed_by": "<reviewer>",
  "reason": "<migration review record>"
}
```

```sh
python3 -I tools/decode-performance/reconcile.py migrate /archive/reviewed-migration.json
```

Migration retains the exact UTF-8 source bytes (including original line endings) and their
SHA-256 in the first event. It preserves all existing charges and unresolved reservations;
it does not establish that abandoned workers have stopped. Both mutation commands require
the protocol's canonical account ledger path. Alternate ledgers cannot supply a new allowance.
No migration or reconciliation of the actual experiment ledger accompanied this implementation.

After an abandoned supervisor, review evidence that its entire worker group is terminated and
reconcile the actual host reservation consumed. Keep the full charge if that evidence or the
elapsed accounting is uncertain. Applying a reconciliation requires an explicit reviewed spec:

```json
{
  "schema": "jmlx-decode-performance-reconciliation-1",
  "ledger": "/Users/you/jmlx-evidence-archive/phase9-1/reservation-budget.json",
  "expected_ledger_sha256": "<current ledger SHA-256>",
  "expected_history_head": "<current history head>",
  "reservation_id": "<unresolved reservation ID>",
  "charged_seconds": 123.5,
  "reviewed_by": "<reviewer>",
  "reason": "<termination and elapsed-time review record>",
  "termination_confirmed": true,
  "termination_evidence": [
    {"path": "/archive/termination-evidence.txt", "sha256": "<reviewed evidence SHA-256>"}
  ]
}
```

```sh
python3 -I tools/decode-performance/reconcile.py reconcile /archive/reviewed-reconciliation.json
```

The command verifies current ledger bytes, the exact history tip and each evidence file's
reviewed hash while holding the same supervisor lock. It requires the named reservation to be
unresolved and records the reviewer, reason, evidence hashes and reviewed prior ledger identity
in a new event. The reviewed charge must be finite and nonnegative. Zero is permitted when
the reviewer can substantiate zero consumed time; a charge above the reserved allowance is
permitted to account for an overrun. Neither value is inferred automatically. The reviewer
must justify the charge in the reason and retained evidence; uncertain accounting keeps the
full reservation. The effective state becomes `reconciled` with the explicit reviewed charge;
prior events and imported source bytes stay intact. Reviewers attest to termination and elapsed
time: the tool does not infer them from a released lock or a reused PID. Evidence paths must
be absolute; symlinks and `..` segments are resolved and deduplicated before their hashes are
checked on application. The paths and hashes are retained as provenance; later journal replay
does not reopen paths on the verifier's machine. Archive those evidence bytes alongside the receipt.

Commands return JSON inspection/receipt records on success (exit 0) and fail with exit 1 for
invalid, stale or locked inputs. Archive successful receipts and their hashes. A filesystem
error after atomic replacement can mean the operation became visible before the error;
inspect again before preparing any retry. Reapplying a stale spec or reconciling a resolved
reservation is refused. Migration preserves the version 1 source as historical evidence;
replay verifies its structure and charges but cannot reconstruct audit history that never
existed before migration. Model qualification and the remaining WP0 freeze gates are unchanged.


WP1 completion/failure slice: run `async_probe.py` with the same `--java`,
`--classpath` and external `--output` arguments and `--suite failures`.
Four fresh JVMs cover native nonsquare-inverse construction errors and queued
CPU singular-inverse errors, in both TF32 modes with 64 repetitions each.
The suite records the actual Java observing boundary and native error message,
discards the failed graph after draining, and checks fresh exact CPU/GPU results.
Each delayed-case JVM must include a synchronization-observed error after enqueue
returned; enqueue-only failures cannot pass. This uses the default GPU device
but the failing primitive executes on CPU. It does not qualify Metal
command-buffer failure recovery or production cache state. See the
[procedure](../../req/plans/phase9-1-wp1-async-findings.md#completionfailure-procedure--2026-12-18).
Schema 10 retains 28 source/native identity files. Parser negative tests cover
both runner and verifier copies; verifier subprocesses also reject consistent
stdout/report tampering under normal Python and `python -O`.
