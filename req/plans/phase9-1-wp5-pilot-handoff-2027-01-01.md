# WP5 owner decision and pilot handoff — 2027-01-01

## Decision and authorization

The owner replied "ok go a head" to the readiness package asking for approval
of eight comparison cells, the quiet-host operator handoff, and one
`qwen3-8b-4bit/512` pilot reserving up to eight hours. This records those
approvals. No measurement or reservation was made during preparation.

Comparison scope is the eight qualified WP0 cells:

- `qwen3-0.6b/32`, `/512`, `/2048`;
- `tinymistral-6x248m/32`, `/512`, `/2048`;
- `qwen3-8b-4bit/32`, `/512`.

`qwen3-8b-4bit/2048` is excluded. This supersedes the historical nine-cell
choice after the corrected consequence was explained: its expected cold
timeout could stop session 2 before the other cells run. Whole-cell selection
preserves frozen ordering and labels scope `full_scope: false`; no frozen
protocol, workload, deadline or budget ceiling changes.

The owner adopts the runbook's quiet-host proposals: record the operator's
client identity/locality and inference-server use, shut down the operating
agent before measurement and keep it inactive through session end, keep
OpenCode inactive against this host's omlx server, and document these checks
before launch. Other clients must avoid competing inference on the host. The
post-session CPU/RSS snapshot audit remains required. No server intervention
or model unload is performed by this approval record.

The pilot authorization covers **one** session-1 TF32=1
`qwen3-8b-4bit/512` cell, six B/A/C/AC/P blocks (30 fresh sequential workers),
using the real optimized Java arms and frozen controlled Python arm.
It reserves at most **28,800 s** from `shared_other`. The owner accepts this
allocation, leaving at least the reviewed 25,791.66 s for further shared work
after a full charge if the ledger has not changed. The launcher charges actual
elapsed time. Full sessions and retries require later authorization after
pilot review. No memory threshold or default enablement is approved here.

Append this dated amendment to the operator-local records, preserving history:

- `~/jmlx-evidence-archive/phase9-1/comparison-scope-2026-12-14.md`;
- `~/jmlx-evidence-archive/phase9-1/comparison-quiet-host-enforcement-2026-12-14.md`.

The pilot authorization copy is
`~/jmlx-evidence-archive/phase9-1/comparison-pilot-authorization-2027-01-01.md`.

## Prepared inputs and verification

Reviewed worker implementation: PR #173, merge `6e3869b9`. Optimized paths are
the merged WP2 foundations, [WP3 implementation and correctness/overlap findings](phase9-1-wp3-findings.md)
and WP4 compiled activations (PR #172, `722c9aee`). Defaults remain off.
WP3's diagnostic timing was confounded and showed no strict availability
overlap; it supports no performance claim. This pilot measures feasibility.

The models test classpath was rebuilt with
`./gradlew :jmlx-models:writeDecodePerformanceClasspath`. Read-only
`comparison_launcher.prepare` and `preflight_runtime` passed on clean
`6e3869b9`: 30 workers, six per arm, 22 pinned classpath entries (18 files,
three directory trees, one absent Gradle resources directory). The reference
Python, staged native runtime, Java executable and checkpoint directories
exist. This is input validation, not a completed memory or quiet-host gate.

The approved spec is:

`~/jmlx-evidence-archive/phase9-1/launch-spec-comparison-pilot-2027-01-01.json`

Its SHA-256 is
`3b5ccfcb5b762ff6cfc21c1ad47c3d9ccfe5fd36146cc10996438a1a0bfdf523`.
Its output is
`~/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01`.
The output must remain nonexistent until the launcher creates it.

Journal replay passed; the canonical ledger was unchanged:

| Observation | Value |
| --- | --- |
| Time | 2027-01-01T18:42:36Z |
| Ledger SHA-256 | `44cb71afa1d1d5fd3602f3088aa3682239158da568d23e59e49180ceeb3bb7a9` |
| History head | `d689773a96684950dd72589099ccb6400c8320b728fdc59489d060b7fabf1eca` |
| Open reservations | 0 |
| Shared remaining | 54,591.66 s |
| Maximum pilot reservation | 28,800 s (52.76% of shared remaining) |
| Shared left after maximum reservation | 25,791.66 s |
| Comparison remaining | 345,600 s |

Recheck the ledger before launch. The operator-local
`comparison-pilot-handoff-2027-01-01/` directory contains the preparation
checks, classpath pins, budget observation and reviewed checkout record.
Four accepted WP0 summary pins supply 80 timing thresholds for the eight-cell
scope. The 64 missing memory thresholds are null in the separate draft and
remain owner decisions before evaluation; the evaluator rejects that draft.

## Operator launch

The repository owner operates the pilot manually from Terminal; record the
actual operator name, machine, client and locality in the notes. Terminal
launch/monitoring must not use this host's inference server. If another client
is used, record its identity and how it avoids that server. Cover every worker
snapshot review and the final cell boundary for up to eight hours.

1. Complete repository work first. Use the clean handoff commit recorded in
   the operator-local `reviewed-checkout.txt`; rebuilding and measurement must
   use that checkout. Do not edit/build the checkout during the pilot.
2. Shut down this operating agent session. Keep OpenCode and other inference
   clients inactive against this host's omlx server. If another project is
   serving, the owner must pause that activity and arrange sufficient memory
   before proceeding. No host-quiescence check is claimed to have happened yet.
3. In Terminal, verify the approved spec and checkout:

   ```sh
   cd /Users/per/project/jmlx
   git status --short
   git rev-parse HEAD
   cat ~/jmlx-evidence-archive/phase9-1/comparison-pilot-handoff-2027-01-01/reviewed-checkout.txt
   shasum -a 256 ~/jmlx-evidence-archive/phase9-1/launch-spec-comparison-pilot-2027-01-01.json
   ./gradlew :jmlx-models:writeDecodePerformanceClasspath
   python3 -I tools/decode-performance/reconcile.py inspect /Users/per/jmlx-evidence-archive/phase9-1/reservation-budget.json --expect-head d689773a96684950dd72589099ccb6400c8320b728fdc59489d060b7fabf1eca
   ```

   Require clean status, matching checkout and the spec digest above. Record
   the operator/client, quiet-host checks and review coverage in
   `~/jmlx-evidence-archive/phase9-1/comparison-pilot-prelaunch-notes-2027-01-01.md`,
   outside the evidence output. Recheck the canonical ledger's balances and
   open reservations. Do not launch over an unresolved reservation. If the
   expected history head differs, review the changed allocation before launch.
4. Immediately before launch run `/usr/bin/memory_pressure -Q`. Record the
   timestamp, operator and exact **System-wide memory free percentage** in
   those notes. Require **at least 50%**; otherwise defer. Then launch once:

   ```sh
   python3 -I tools/decode-performance/comparison_launcher.py /Users/per/jmlx-evidence-archive/phase9-1/launch-spec-comparison-pilot-2027-01-01.json
   ```

## Monitoring, stop and completion

Use a second Terminal to identify the launcher PID with `ps -ax -o pid,command`
and record it. Read `session-report.json` and each worker's `host-before.json`
and `host-after.json` under the output directory. Review every snapshot when
available and record each reading/time/path outside the output; every reading
must be **at least 40%**. Perform the final cell-boundary review even after the
launcher exits. Audit omlx-server CPU/RSS and other high-load processes from
the same snapshots after the session. Do not write notes into the evidence root.

On a floor breach or other stop decision, send `kill -INT <launcher-pid>` to
the launcher (never SIGKILL or a signal to an individual worker). Record the
offending snapshot, reading, detection and signal times, launcher exit and
termination evidence. Preserve partial evidence and the ledger. A deadline,
integrity failure or failure cap may also stop the session. No automatic retry
is authorized. If worker termination is uncertain, retain the full reservation
and use the runbook's reviewed recovery procedure.

After the launcher exits, confirm all workers have terminated and the ledger
entry is finished (or document unresolved termination/accounting). Only then
resume the agent for the offline summary and audit. Generate and verify a
summary outside the evidence root:

```sh
python3 -I tools/decode-performance/comparison_summarize.py session /Users/per/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01 --output /Users/per/jmlx-evidence-archive/phase9-1/summary-comparison-pilot-2027-01-01.json
python3 -I tools/decode-performance/comparison_summarize.py verify /Users/per/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01 /Users/per/jmlx-evidence-archive/phase9-1/summary-comparison-pilot-2027-01-01.json
```

Review duration, memory floor, host interference, `io_affected` markers,
failures, optimized-arm execution and remaining budget before requesting full
sessions. Preserve negative results. The pilot makes no default-on claim.
