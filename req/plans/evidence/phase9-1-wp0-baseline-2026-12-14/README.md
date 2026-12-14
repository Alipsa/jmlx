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
stop signal, retry, overlapping launcher, or intervention in another process occurred.

Four baseline reservations are finished, zero reservations remain open, and
10,697.125572957 s (2.971424 h) was charged against the 172,800 s baseline allowance.
The report and ledger independently sample their monotonic timers, producing about
1.0–1.1 ms difference per run; notes preserve both values. The ledger snapshot is
historical and must never be copied over the live ledger for a later run.

Material TF32=1 variation remains visible in the computed §7 thresholds:

- qwen3-0.6b/32: prefill 79.921%, TTFT 62.093%.
- qwen3-8b-4bit/512: warm streaming throughput 18.937%, inter-token p90 35.859%.
- TF32=0's maximum is 8.134%, qwen3-8b-4bit/32 inter-token p90.

Each threshold is `max(0.05, spread_session_1, spread_session_2)` for its metric and
cell, with spread computed across the six Java B worker medians by the frozen
metric contract. These values do not measure an optimization or decide acceptance.
Both sessions in both pairs report no I/O-affected cells. No evidence was rewritten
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

## Verification

Verify the committed snapshot without native execution or archive access:

```sh
cd req/plans/evidence/phase9-1-wp0-baseline-2026-12-14
shasum -a 256 -c SHA256SUMS
```

Full recomputation requires the original raw archive roots and the frozen capture
checkout at the SHA above. All four `verify` commands and both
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
```

The summaries pin verifier source digests as well as evidence digests. If those
sources change later, historical full verification requires the frozen checkout;
a digest-only snapshot check is not a substitute for raw-evidence recomputation.
Do not launch workers, regenerate summaries, or alter the frozen capture to verify
this documentation record.
