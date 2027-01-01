# Phase 9.1 comparison operator runbook

Prepared 2026-12-15; updated by the **2027-01-01 owner approval**.
The owner approved an eight-cell scope, the quiet-host handoff, and one
`qwen3-8b-4bit/512` TF32=1 comparison-envelope pilot with a maximum 28,800 s
`shared_other` reservation. See the [dated decision and executable handoff](../../req/plans/phase9-1-wp5-pilot-handoff-2027-01-01.md).
The operator must complete the pre-launch checks with the operating agent shut
down. Full comparison sessions remain unauthorized pending pilot review.

The [plan](../../req/plans/phase9-1-plan.md) §§6–7 and its dated decisions
govern. The [frozen protocol](v1/protocol.json) supplies schedules and limits.
The baseline B/P launcher (`launcher.py`) accepts only `preparatory` and
`acceptance` and is unchanged. The five-worker B/A/C/AC/P comparison launcher
(`comparison_launcher.py`) and its summary/verifier (`comparison_summarize.py`)
are now implemented (see the [comparison tooling section](README.md#five-worker-comparison-tooling-phase-91-wp5-tooling-slice)).
Its command interface is documented below. The dated handoff limits the current
authorization to the single pilot; historical proposals below are retained with
their 2027-01-01 dispositions in the table.

## Readiness decisions and operator checks

| Item | Disposition before execution |
| --- | --- |
| Comparison scope | Approved 2027-01-01: use the eight qualified WP0 cells; exclude `qwen3-8b-4bit/2048`. Preserve frozen ordering within the selected cells. |
| Quiet-host handoff | Approved 2027-01-01: document client locality and inference-server use, shut down the operating agent, keep OpenCode inactive against this host's omlx server, and record these checks before launch. The operator must complete the actual checks; approval is not evidence that the host is quiet. |
| Comparison-envelope validation | Approved 2027-01-01: one five-worker `qwen3-8b-4bit/512` pilot in session 1, TF32=1, with up to 28,800 s charged to `shared_other`. Review results and remaining budget before authorizing sessions. |
| Comparison implementation | Merged in PR #173 (`6e3869b9`), including reviewed failure containment and integrity checks. Summary/evaluator outputs remain `qualification_status: pending`, `default_enablement: false` and never replace the published four-arm report or owner default decision. |
| Optimization readiness | WP1 findings, WP2 core foundations (`asyncEval`/`synchronize`/`MLXCompile`), WP3 bounded pipelined decode (`asyncDecode`) and WP4 compiled SiLU/SwiGLU (`compiledActivations`) are implemented and merged (WP4 merged as PR #172, merge commit `722c9aee`). Link the reviewed WP2/WP3 evidence before WP5 independent evaluation of the four Java arms against P. |
| Executable handoff | Concrete pilot spec and commands are in the dated handoff. The operator records client identity, current memory/budget checks and review coverage at launch. |

The historical 2026-12-14 scope decision kept nine cells. Under the unchanged
schedule, qwen3-8b-4bit/2048 runs first in session 2. Its expected cold timeout
ends that session before the other cells run; all nine cells then lack the
two complete counterbalanced sessions required for a default-on claim. An
unchanged retry repeats that expected failure. Another session alone cannot
recover the pairs: recovery needs an owner scope/ordering decision and run
authorization. See the plan's separate **Repository scope correction —
2026-12-15**, including its cache-state caveat and the mismatch with the
operator-local historical decision file. The 2027-01-01 amendment resolves this
scope question by excluding that cell; the historical decision remains preserved.

Record dated owner dispositions in both the repository and the corresponding
operator-local decision-of-record files named in the plan. Preserve historical
wording and identify amendments separately. Merging the runbook does not itself
record scope re-confirmation or adoption of the quiet-host proposals; the
2027-01-01 owner's explicit approval records those decisions separately.

The ≥40% floor was validated under the B/P baseline pilot; the comparison
worker/cell/session limits began as linear five-worker versus two-worker
planning estimates, before extra variability or trace cost. The plan does not
explicitly require a comparison pilot. The comparison-envelope row began as
a proposal, selected by the owner on 2027-01-01 rather than imposed by the
frozen protocol. For the pilot option, first resolve the scope
and cold-timeout problem above, integrate and review the comparison launcher,
and complete the applicable WP2–WP4 implementations and correctness reviews
for the actual A, C and AC arms. The pilot must exercise those optimized arms
in five-worker B/A/C/AC/P blocks; baseline-only plans or stand-in arms cannot
validate optimization-arm memory and duration. The implemented `comparison_launcher.py`
now runs five-worker B/A/C/AC/P pilot blocks with `purpose: "pilot"` and a required
`pilot_cell` (one 30-worker cell), charged to `shared_other`; `launcher.py` remains
unchanged and still builds baseline B/P plans only.
Use the dated pilot authorization and reserve its time in the shared 57,600 s
pilot/probe allowance (`shared_other`), within the total ceiling.
Review observed memory, elapsed time and remaining budget
against five-worker blocks before authorizing full sessions. If the owner
instead accepts baseline coverage, record the basis and residual uncertainty
about optimization-arm memory and duration in that dated decision.

The pilot authorization review must show the owner the current `shared_other` balance,
open reservations, proposed maximum pilot reservation and resulting balance
available for WP1 probes, controlled-adapter checks, diagnostics and VLM
regressions. A single-cell comparison pilot using the frozen comparison cell
limit would reserve up to 28,800 s. The implemented `comparison_launcher.py` reserves
up to 28,800 s for `purpose: "pilot"` on `shared_other` (minimum 3,660 s) and up to
86,400 s for `purpose: "comparison"` on `comparison` (actual session deadline also
capped by the reservation granted); reviewers must still review that reservation
behavior and ledger availability before launch. The 2027-01-01 handoff records
the reviewed allocation; recheck current balances before execution.
As a dated illustration, the operator-local ledger inspected on 2026-12-15
has shared charges of 44.41 s, 1,833.20 s and 828.94 s (rounded), leaving
54,893.46 s and no open reservations. A 28,800 s reservation would hold about
52.47% of that balance, leaving 26,093.46 s for the other shared uses while
reserved, or after a full charge. Actual confirmed elapsed time determines the
final charge. Record the owner's allocation trade-off, including anticipated
other shared work; refresh the ledger figures before authorization and launch.
This illustration neither reserves budget nor authorizes a pilot.

## Approved handoff procedure (2027-01-01)

This procedure defines the handoff directly; it does not rely on the
undefined historical “2026-12-13 operator-handoff pattern.” The approved
requirement to keep the operating agent off this host remains as recorded in
the plan. The committed evidence identifies OpenCode as the interfering client
without establishing that it was the operating agent's session.

1. Prepare a dated session sheet with the fields below and the reviewed launch,
   monitoring and stop commands. Give it to the owner before shutting down the
   operating agent. Do not have the agent monitor the measurement through this
   host's inference server.
2. Record the launch/monitoring client's identity, whether it runs on this host
   or elsewhere, and whether it uses this host's omlx-server. A different client
   can still load a model through that server, regardless of its location.
3. Keep OpenCode inactive against this host's omlx-server
   throughout measurement and document how the chosen monitoring client avoids
   that server. Keeping the operating agent off this host alone does not prove
   OpenCode or other clients inactive. No server stop or model unload is
   authorized by the handoff approval.
4. Shut down the operating agent before measurement and keep it inactive through
   session end. The owner performs launches and monitoring using the prepared
   commands. Record completion of these checks as the approved pre-launch
   runbook gate. Approval of the procedure does not establish host readiness.

## Session sheet to complete after readiness review

Record values, artifact paths and hashes rather than marking this template as
already satisfied:

- Dated scope decision, quiet-host proposal disposition and run authorization;
  links to matching repository and operator-local records.
- Comparison-envelope proposal disposition: pilot authorization, `shared_other`
  reservation, five-worker evidence and budget review, or the dated owner
  decision accepting baseline validation for comparisons.
- Pilot budget review, if selected: ledger observation time and history head,
  current `shared_other` balance and open reservations, maximum pilot
  reservation (seconds and percentage of available shared budget), balance
  left after that reservation, anticipated WP1 probes/controlled-adapter
  checks/diagnostics/VLM costs, and the owner's dated allocation decision.
- Clean checkout commit, rebuilt Java worker/classpath identity, native/runtime
  identity, frozen protocol/workload/metric hashes, Python environment and
  checkpoint digests, and applicable correctness/probe reviews.
- Precision mode (TF32=1 or TF32=0), session (1 or 2), exact selected cells,
  complete ordered plan and per-worker predecessor identities.
- Launch/monitoring client identity, location, inference-server usage and the
  owner responsible for launch and stop handling.
- Immediately-pre-launch gate: exact `/usr/bin/memory_pressure -Q`
  “System-wide memory free percentage” reading, timestamp and operator name,
  written in the session's archive notes. Link the first `host-before.json`
  snapshot as machine-recorded confirmation; the launch reading must be ≥50%.
- Review coverage: named reviewer and expected boundary times for every cell,
  including overnight coverage and any reviewer handoff. Record estimates as
  estimates and update them using observed progress.
- Each cell-boundary floor review: cell identity, all per-worker snapshot paths,
  their timestamps and exact free-percentage readings, minimum reading, review
  time and reviewer's name. Every snapshot must meet ≥40%; a boundary's latest
  reading alone cannot clear an earlier breach. Include the final post-session
  floor review.
- Breach/stop record, when applicable: offending reading and snapshot, detection
  time, signal sent to the launcher and time sent, termination evidence, partial
  evidence paths, charged elapsed time, reservation outcome (finalized or full
  reservation retained/unresolved), and ledger event/report references. Mark
  the session's feasibility conclusion `condition-breached` and record the
  owner's dated re-run decision, or explicitly mark it pending. No automatic
  retry follows a breach.
- New durable evidence directory and canonical budget ledger:
  `~/jmlx-evidence-archive/phase9-1/reservation-budget.json`. Record current
  balances and open reservations; never copy/reset the ledger for more budget.
- **Launch command (one pilot approved; full sessions await authorization):**
  use the [dated handoff](../../req/plans/phase9-1-wp5-pilot-handoff-2027-01-01.md)
  for the approved spec path/digest, purpose, session, precision, cell and fixed
  source revision. It explicitly checks out that revision detached, rebuilds
  with `--no-daemon`, stops remaining Gradle daemons, verifies the reviewed
  classpath contents and prints the open-reservation count before launch.
  The handoff explains that `--stop` reaches other projects' daemons of the
  same Gradle version, lists daemons with `--status` in a separate block for
  owner coordination, and defers the whole pilot if they cannot be stopped.
  Command blocks use subshells with `set -e` to stop on foreground failures.
  Before detaching, it
  checks the local authorization's recorded digest and equality with the
  handoff fetched from merged `origin/main`.
  It enforces a clean reviewed checkout and the approved spec digest before
  rebuilding. Its subshell `nohup` command saves the launcher PID and appends
  stdout/stderr to a durable log outside the evidence root. It requires recorded AC-power
  checks and automatically verifies both `caffeinate -is -w` sleep assertions
  under the saved caffeinate PID on behalf of the launcher PID; power
  loss or a missing assertion requires stopping and preserving partial evidence.
  Do not substitute the baseline
  B/P `launcher.py` command or assume that merged `main` matches the source pin.
- **Monitoring and stop commands:** monitor read-only via `session-report.json` (worker
  `status` fields and cell boundaries), per-worker `host-before.json` / `host-after.json`
  snapshots for the ≥40% floor review, and the handoff's saved PID/log (confirm
  PID identity with `ps` before signalling); never write into an
  evidence root while a session runs (summary verification rejects changed/unknown files).
  On a <40% floor reading or other stop decision, send `kill -INT <launcher-pid>` (SIGINT, or
  SIGTERM/SIGHUP) to the **launcher** process only — never SIGKILL, never signal a worker
  directly. Record signal time and confirm the launcher exits and the reservation reaches
  `finished` (or is explicitly retained if termination was unconfirmed, then use the reviewed
  recovery procedure).

## Measurement and stop requirements from the plan

Retain six complete B/A/C/AC/P blocks per cell, using the protocol's session-1
orders and session-2 reversal of cells and each block. Use the same schedules
separately in each precision mode. Each fresh worker retains one first request,
five warmups and twenty measured requests, with 128 emitted tokens. Keep the
controlled synchronous and production-pipeline contracts separately named.

Run sequentially on a quiet host. Retain the ≥50% launch memory gate, ≥40%
in-run memory floor with cell-boundary reviews, and SIGINT/SIGTERM/SIGHUP stop
rule. Use `memory_pressure -Q` for the immediately-pre-launch check; review
the archived memory snapshots at cell boundaries while the session is running.
A reading below 40% stops the session: send SIGINT, SIGTERM or SIGHUP to the
launcher process, never SIGKILL. Comparison limits are 3,600 s per worker,
28,800 s per cell and 86,400 s per session, within the cumulative 345,600 s
comparison allowance and 576,000 s
total ceiling. Retries consume the same budget.

A comparison cell contains 30 workers and can take up to eight hours; a
session can take up to 24 hours. With the operating agent shut down, the named
operator reviewers must cover every cell boundary. A breach detected only at
the next boundary can waste up to about eight device-hours. As an additional
operational recommendation, inspect every worker's snapshots when available,
rather than waiting for its cell to finish (worker execution is capped at
3,600 s; snapshot persistence and review can add delay). This supplements the
required cell-boundary reviews and does not provide continuous monitoring.
On a breach, preserve the records listed in the session sheet, mark
`condition-breached`, and leave any re-run to the owner.

Stop on the first exhausted applicable limit and retain partial evidence.
Stopping on every other worker failure is current B/P launcher behavior, not
an established comparison rule. The implemented `comparison_launcher.py`
resolves that open choice as follows (an implementation choice submitted for
PR review, not a frozen protocol amendment): worker/cell/session/reservation
deadline exhaustion (including supervisor `TimeoutExpired` and worker timeout
exit status 3) stops the session with `stop_reason: 'deadline'` (or
`'deadline-after-worker'` on post-worker deadline crossing) and leaves later
workers `not-started`; launcher deadline checks raise `DeadlineExhausted`
directly rather than matching error text. Non-deadline worker failures (exit 1, transport/digest validation failure,
or `make_job` failure) mark that worker `failed` and continue to the next
scheduled worker while deadlines remain, subject to two caps: up to
`MAX_CONSECUTIVE_FAILURES = 5` consecutive failures across all arms (counter
resets on any `transport-complete` worker; `stop_reason: 'consecutive-failures'`)
or `MAX_ARM_CONSECUTIVE_FAILURES = 3` consecutive failures of the same arm (that
arm's counter resets only when that arm completes; `stop_reason` set to
`'consecutive-arm-failures'`), after either of which the session stops and
leaves later workers `not-started`, leaving the affected block and cell
incomplete. The per-arm cap catches a single broken arm (such as a missing
Python `.venv` failing every P while Java arms interleave and succeed). A changed
classpath file digest or changed compiled classpath contents raises `IntegrityError`
(evidence integrity failure, not a worker failure): it stops the session immediately at that worker with
`stop_reason` set to `'integrity-failure'` and attempts no further workers.


Status is persisted `'running'` before the
worker directory is created, `stdout.txt`/`stderr.txt` are pre-created and opened
`'ab'`, and `comparison_summarize.py` treats all per-worker files as optional
for failed workers (allowing only known atomic/report `.tmp` leftovers in failed
worker directories while keeping an exact 10-file set for complete workers), so
early failures never make the session unsummarizable. `comparison_summarize.py`
labels such cells `complete: false` with `null` ratios and summarizes only complete
cells into ratios, while still verifying all recorded file digests and rejecting
other unknown files. Java's 3,600 s inner deadline starts at worker entry before
checkpoint SHA-256 hashing, with a 10 s watchdog grace, strictly inside the outer
3,600 s + 60 s grace process-group kill. This containment choice was reviewed
in merged PR #173; the dated pilot authorization exercises it with real arms.
Preserve interruption/termination evidence and
outstanding reservations when termination is uncertain. Use the existing
[reviewed recovery procedure](README.md#reservation-history-and-reviewed-recovery)
rather than assuming an interrupted reservation was refunded.

## Approved post-session audit and reporting

The 2026-12-14 round-1 owner addendum requires a recorded post-session audit of
archived per-worker `host-before.json` and `host-after.json`: inspect omlx-server
CPU/RSS and any process with high CPU or large RSS. Record the observations,
missing snapshots and suspected recurrence, with evidence paths. This audit is
a recorded check, not an enforcement gate; snapshots cannot establish absence
of serving activity between samples.

Retain raw reports, failures, actual order/predecessors, stdout/stderr, host
observations and digests. Verify aggregates against the complete evidence set.
Label incomplete, I/O-affected or unstable cells, inspect predecessor effects,
and withhold attributed/default-on claims where the plan's gates are unmet.
Use the accepted precision-specific baseline pairs and metric thresholds from
the plan for the eight qualified baseline cells; the contaminated original
TF32=1 session-2 pair is historical only. If the nine-cell comparison scope is
re-confirmed, `qwen3-8b-4bit/2048` still has no qualified baseline spread or
accepted metric thresholds. Do not assign it the 5% floor by default or borrow
another cell's spread. Its §7 treatment remains undecided and needs owner
review before any acceptance/default claim for that cell.
Publish direct within-block Java ratios and separate session results, including
absolute latency/memory and startup cost. Threshold files supplied to `evaluate`
must explicitly list all 9 timing/memory metrics per cell and precision with
`provenance` and values >= the 5% contract floor (`0.05`); `evaluate` rejects lower
values and never fills in spreads itself. A zero baseline (B) memory field is
reported as absolute values only and cannot satisfy its memory ratio gate. Transport
completion is not acceptance.
