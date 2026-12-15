# Phase 9.1 comparison operator runbook

Draft prepared 2026-12-15. **Not ready for execution.** This document prepares
the handoff; it records no new owner decision and authorizes no measurements,
host reservation, server intervention or budget expenditure.

The [plan](../../req/plans/phase9-1-plan.md) §§6–7 and its dated decisions
govern. The [frozen protocol](v1/protocol.json) supplies schedules and limits.
The [tooling README](README.md) describes the implemented B/P launcher, which
accepts only `preparatory` and `acceptance`. Neither purpose launches comparison
arms. There is no comparison launch command to execute yet.

## Decisions and implementation still required

| Item | Disposition before execution |
| --- | --- |
| Comparison scope | Owner re-confirmation under the corrected consequence, or an explicit scope/ordering amendment, remains pending. |
| Quiet-host proposals | Client locality, handoff steps, OpenCode inactivity and the proposed pre-launch runbook gate await owner approval. The steps below describe that proposal, not approved conditions. |
| Comparison implementation | Integrate B/A/C/AC/P workers, memory/startup metrics and default-decision verification; validate their evidence and failure handling. |
| Optimization readiness | Complete applicable WP1 lifetime/scheduling/compile probes and the subsequent implementation gates before measuring optimization arms. |
| Executable handoff | Replace the launch-command placeholder below with reviewed commands for the implemented comparison launcher and selected scope. |

The historical 2026-12-14 scope decision kept nine cells. Under the unchanged
schedule, qwen3-8b-4bit/2048 runs first in session 2. Its expected cold timeout
ends that session before the other cells run; all nine cells then lack the
two complete counterbalanced sessions required for a default-on claim. An
unchanged retry repeats that expected failure. Another session alone cannot
recover the pairs: recovery needs an owner scope/ordering decision and run
authorization. See the plan's separate **Repository scope correction —
2026-12-15**, including its cache-state caveat and the mismatch with the
operator-local historical decision file.

Record dated owner dispositions in both the repository and the corresponding
operator-local decision-of-record files named in the plan. Preserve historical
wording and identify amendments separately. Merging this draft does not itself
record scope re-confirmation or adoption of the quiet-host proposals.

## Proposed handoff for owner review

This procedure defines the proposed handoff directly; it does not rely on the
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
3. Under the proposal, keep OpenCode inactive against this host's omlx-server
   throughout measurement and document how the chosen monitoring client avoids
   that server. Keeping the operating agent off this host alone does not prove
   OpenCode or other clients inactive. No server stop or model unload is
   authorized by this draft.
4. Shut down the operating agent before measurement and keep it inactive through
   session end. The owner performs launches and monitoring using the prepared
   commands. If approved, record completion of these proposed checks as the
   pre-launch runbook gate; until then, their approval remains pending.

## Session sheet to complete after readiness review

Record values, artifact paths and hashes rather than marking this template as
already satisfied:

- Dated scope decision, quiet-host proposal disposition and run authorization;
  links to matching repository and operator-local records.
- Clean checkout commit, rebuilt Java worker/classpath identity, native/runtime
  identity, frozen protocol/workload/metric hashes, Python environment and
  checkpoint digests, and applicable correctness/probe reviews.
- Precision mode (TF32=1 or TF32=0), session (1 or 2), exact selected cells,
  complete ordered plan and per-worker predecessor identities.
- Launch/monitoring client identity, location, inference-server usage and the
  owner responsible for launch and stop handling.
- New durable evidence directory and canonical budget ledger:
  `~/jmlx-evidence-archive/phase9-1/reservation-budget.json`. Record current
  balances and open reservations; never copy/reset the ledger for more budget.
- **Launch command: unavailable until comparison integration is reviewed.**
  Include exact monitoring and signal-delivery commands for that launcher in
  the completed handoff. Do not substitute the existing acceptance B/P command.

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

Stop on the first exhausted applicable limit and retain partial evidence.
Stopping on every other worker failure is current B/P launcher behavior, not
an established comparison rule; comparison implementation review must resolve
and document that behavior. Preserve interruption/termination evidence and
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
the plan; the contaminated original TF32=1 session-2 pair is historical only.
Publish direct within-block Java ratios and separate session results, including
absolute latency/memory and startup cost. Transport completion is not acceptance.
