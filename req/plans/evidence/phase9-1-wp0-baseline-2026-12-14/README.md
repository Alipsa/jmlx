# Phase 9.1 WP0 step 7 baseline evidence — 2026-12-14

Four complete no-optimization acceptance sessions were collected at frozen capture
HEAD `781cc64124c7e58f201ab0244ea551b36aa0b595`, using the frozen eight-cell scope
(excluding `qwen3-8b-4bit/2048`). Each session ran six B/P blocks per cell:
48 Java B workers and 48 Python P workers. Protocol session 2 reverses the cell
order and each block's arm order. Session numbers restart at 1 for each precision.

**Collection and verification are complete; qualification remains pending separate
dated owner acceptance.** Both repeatability reports retain
`qualification_status: pending` and `default_enablement: false`.
No comparison session or optimization ran.

**Dated review correction (2026-12-14).** Original TF32=1 session 2 deviated from
the quiet-host condition: an unrelated `omlx-server` ran competing MLX/Metal GPU
inference with a 45.84 GB model during qwen3-8b-4bit/512. The preserved
[server log](server-log-review/omlx-server-2026-12-14T1426-1430Z.log) records the
load, tool-call completions, aborts, and manual admin-interface unload during the
session. The owner subsequently identified OpenCode as the client using this model
and reported shutting it down on recognizing the interference. Its thresholds are
marked contaminated pending
owner disposition. The owner-authorized verification rerun completed with fresh
output; its separate pair puts all six affected-cell thresholds at 5%. This does
not accept or replace the original session. See the
[completion review addendum](completion-review-2026-12-14.md) for snapshot evidence,
the separate qwen3-0.6b/32 timing groups, and the rerun record. The original
[completion index](step7-baseline-completion-2026-12-14.md) and operator notes remain
unaltered historical archive copies; this correction governs their interpretation.

## Results and review limits

| TF32 | Session | Workers | Elapsed seconds | Minimum worker memory free |
|---|---|---|---|---|
| 1 | 1 | 96/96 | 2584.852606 | 80% |
| 1 | 2 | 96/96 | 2705.439401 | 58% |
| 0 | 1 | 96/96 | 2699.832912 | 81% |
| 0 | 2 | 96/96 | 2706.996375 | 81% |

Every launcher exited 0 with `transport-complete`; all four immediately-prelaunch
memory gates read 96% (required ≥50%). The four first host-before snapshots also
read 96%. All 768 worker host-before/host-after readings were ≥40%, with all seven
cell boundaries plus end reviewed in each session (32 reviews). No memory breach,
stop signal, retry, or overlapping launcher occurred during those four runs. The
Codex benchmark operator did not stop or reconfigure another process. However, the server log
records a manual admin-interface model unload at 14:29:55.860 UTC during session 2;
the owner identifies the corrective shutdown as their intervention. Thus manual
intervention did occur, and the
record must not imply otherwise. The serving activity documented in the review
addendum was missed by the memory-only monitoring. Passing the memory floor and transport
verification does not satisfy the quiet-host policy.

Four baseline reservations are finished, zero reservations remain open, and
10,697.125572957 s (2.971424 h) was charged against the 172,800 s baseline allowance.
The report and ledger independently sample their monotonic timers, producing about
1.0–1.1 ms difference per run; notes preserve both values. The ledger snapshot is
historical and must never be copied over the live ledger for a later run.
The eight-cell planning estimate was about 17 device-hours for these four sessions;
actual reserved-host wall time charged was 2.971424 h. Use this observed baseline
when sizing comparisons, while preserving the separately frozen comparison budgets
and accounting for their different worker schedule. Rerun time is additional.

The original computed §7 thresholds require distinct interpretations:

- qwen3-0.6b/32: prefill 79.921%, TTFT 62.093%. Prefill has distinct low/high
  timing groups in both TF32=1 sessions (with intermediate values in session 1),
  unlike the tighter TF32=0 observations. A six-point spread spanning groups is
  not a stable estimate; a later group switch must not be read as an optimization
  gain or regression. The mechanism is unverified.
- qwen3-8b-4bit/512: contaminated warm streaming throughput 18.937%, inter-token
  p90 35.859%, inter-token p50 30.499%, full generation 28.251%. The Java B block-2
  outlier coincides with competing server activity; do not attribute these to TF32.
- TF32=0's maximum is 8.134%, qwen3-8b-4bit/32 inter-token p90.

Each threshold is `max(0.05, spread_session_1, spread_session_2)` for its metric and
cell, with spread computed across the six Java B worker medians by the frozen
metric contract. These values do not measure an optimization or decide acceptance.
Both sessions in both pairs report no I/O-affected cells; that flag does not exclude
competing serving activity. No evidence was rewritten
to reduce variation. Existing step-4 qualification remains limited to its documented
32-token prompt scope; these performance sessions do not extend that qualification.

## Contents and provenance

- Four `summary-baseline-session*-precision*.json` files and two
  `repeatability-baseline-precision*-2026-12-14.json` files: byte-identical copies
  of the frozen summarizer's archive outputs. Each summary's `evidence` mapping
  pins the exact raw session file set and SHA-256 digests. Each repeatability
  report embeds both session summaries and the metric/cell thresholds.
- Four session subdirectories: byte-identical `launch.json`, `plan.json`, and
  `session-report.json` metadata. The remaining raw worker files stay in the
  operator archive; these subdirectories are intentionally incomplete evidence
  roots and cannot be passed to `summarize.py verify` themselves.
- Four launch specs, four per-session operator notes, the remaining-sessions
  coordination notes, the [archive completion index](step7-baseline-completion-2026-12-14.md),
  and the settled `reservation-budget.json`: byte-identical archive snapshots.
  Session 1 keeps the handoff's `2026-12-13` filenames, but ran on 2026-12-14.
  The later three sessions were authorized by the owner's subsequent go-ahead.
- `SHA256SUMS`: every committed file here except the manifest itself, including
  this README. Frozen tools, protocol, workload manifest, native/runtime selection,
  existing launch specs and raw session evidence were not edited.

Archive root: `~/jmlx-evidence-archive/phase9-1/`. The captured source/runtime and
summary-source digests remain in the committed metadata and summaries. The capture
checkout stayed clean at the frozen HEAD; the launcher inherited no matching
MLX/JMLX/Java/DYLD/Metal/OMP/HF/Python environment overrides. Precision was set by
the protocol in each fresh worker process.

The initial snapshot contains `/Users/per/...` paths in 24 committed files.
Retaining byte identity and the verifier's digest bindings takes precedence here
over Phase 8.2's no-usernames convention, following the rc2/rc3 evidence precedent.
Normalizing those paths would change the historical evidence. This is an explicit
provenance/privacy trade-off, not a new convention for hand-written documentation.

## Verification rerun — owner-authorized on 2026-12-14

The [completion review addendum](completion-review-2026-12-14.md) records the
rerun, original-versus-new thresholds, remaining timing-group limitation, and
pending owner disposition. `verification-rerun1/` holds eight additional
byte-identical archive snapshots: new spec, operator notes, verified summary,
separate verified repeatability pair, three session metadata files, and a ledger
snapshot after the rerun. These copies retain absolute paths under the same
byte-identity trade-off as the original snapshot. Raw worker captures stay local,
pinned by the new summary. Both ledger copies are historical snapshots.

The rerun completed 96/96 workers, exit 0; its 96% memory launch gate, all 192
worker readings (minimum 83%), and eight boundary/end reviews passed. No sampled
serving CPU/RSS observation triggered the additional operator guard. The log ends
at 15:29:08.094 UTC, before the rerun window, so it neither supports nor contradicts
the sampled snapshots. The idle-server observations rest on the 192 worker process
snapshots and live checks. All six qwen3-8b-4bit/512
thresholds in the separate pair are now 5%; qwen3-0.6b/32 prefill remains 70.803%
because session 1's timing groups remain in that pair. The original snapshots,
contaminated thresholds, and original completion index remain unchanged.

## Server-log preservation and comparison enforcement

`server-log-review/` contains five byte-identical archive copies: the raw
14:26–14:30 UTC excerpt (original CET timestamps), the 126 rejected `/v1/models`
polling lines from 14:26:37.332 to 15:29:08.094 UTC, source provenance,
a session-window audit bound to report digests, and their
archive SHA-256 manifest. The root manifest also pins these files. The inference
excerpt SHA-256 is
`149286eeba96b9254fed5b5a864fee5ab302b4e19936ccb58270bb349373135b`.
See the [completion addendum](completion-review-2026-12-14.md#server-log-corroboration-and-manual-intervention)
for the UTC timeline and separate owner-supplied OpenCode/shutdown attribution.
Raw log copies retain
source paths under the same byte-identity trade-off as the other evidence.

On owner direction, the complete 289-line source snapshot is archive-only:
`~/jmlx-evidence-archive/phase9-1/omlx-server-source-snapshot-2026-12-14.log`.
Its SHA-256 remains
`a1e63315cfa7e14e2581e475099a10e38b176cfdb4be1637ef8509acf87231b6`,
pinned by the committed provenance, audit and archive manifest. The audit's
`source_snapshot` name and that manifest's full-snapshot entry resolve against the
operator archive, not this directory. The two excerpts remain committed and can
be reproduced from the archived source. The root `SHA256SUMS` covers the final
committed file set, which excludes the full snapshot. Earlier PR commits still
contain it, so a normal merge commit would retain it in main's history. The owner
approved squash-merging PR #148 once review and checks are satisfactory, explicitly
departing from the usual `--merge` rule for this PR. The squash must use the final
file set, keeping the full snapshot out of main's ancestry. This does not erase
previous GitHub disclosure: old PR commits may remain reachable by SHA, and full
removal from GitHub could require support. No history rewrite is claimed.

Before comparison sessions, a dated owner decision must select quiet-host
enforcement: carry serving guards forward, require the server unloaded or stopped,
or keep the operating agent off this host. The rerun guard did not establish a
comparison policy. Memory floors and `io_affected: false` missed the original
interference; the larger comparison budget is not authorized by passing those
checks alone. No process intervention or comparison launch is authorized here.

## Verification

Verify the committed snapshot without native execution or archive access:

```sh
cd req/plans/evidence/phase9-1-wp0-baseline-2026-12-14
shasum -a 256 -c SHA256SUMS
```

From that evidence directory, check the four committed server-log manifest entries
while skipping the archive-only full snapshot:

```sh
cd server-log-review
shasum -a 256 --ignore-missing -c omlx-server-log-SHA256SUMS-2026-12-14.txt
```

The root manifest above verifies that the committed files are present. To check
all five entries, including the complete source snapshot, run the server-log
manifest check without `--ignore-missing` from the operator archive root.

Full recomputation requires the original raw archive roots and the frozen capture
checkout at the SHA above. All five `verify` commands and all three
`verify-repeatability` commands succeeded on 2026-12-14, each reporting
`VERIFIED unqualified session summary and exact evidence file set`.
For example, from that checkout:

```sh
python3 tools/decode-performance/summarize.py verify \
  ~/jmlx-evidence-archive/phase9-1/baseline-session2-precision1-2026-12-14 \
  ~/jmlx-evidence-archive/phase9-1/summary-baseline-session2-precision1.json
python3 tools/decode-performance/summarize.py verify-repeatability \
  ~/jmlx-evidence-archive/phase9-1/baseline-session1-precision1-2026-12-13 \
  ~/jmlx-evidence-archive/phase9-1/baseline-session2-precision1-2026-12-14 \
  ~/jmlx-evidence-archive/phase9-1/repeatability-baseline-precision1-2026-12-14.json
python3 tools/decode-performance/summarize.py verify \
  ~/jmlx-evidence-archive/phase9-1/baseline-session2-precision1-rerun1-2026-12-14 \
  ~/jmlx-evidence-archive/phase9-1/summary-baseline-session2-precision1-rerun1.json
python3 tools/decode-performance/summarize.py verify-repeatability \
  ~/jmlx-evidence-archive/phase9-1/baseline-session1-precision1-2026-12-13 \
  ~/jmlx-evidence-archive/phase9-1/baseline-session2-precision1-rerun1-2026-12-14 \
  ~/jmlx-evidence-archive/phase9-1/repeatability-baseline-precision1-rerun1-2026-12-14.json
```

The summaries pin verifier source digests as well as evidence digests. If those
sources change later, historical full verification requires the frozen checkout;
a digest-only snapshot check is not a substitute for raw-evidence recomputation.
Do not launch workers, regenerate summaries, or alter the frozen capture to verify
this documentation record.
