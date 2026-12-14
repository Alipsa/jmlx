# Phase 9.1 WP0 Step 7 — baseline collection complete

Recorded 2026-12-14T16:43:42.053970+00:00. All four acceptance sessions are transport-complete, launcher exit 0, on frozen capture HEAD `781cc64124c7e58f201ab0244ea551b36aa0b595`. The owner authorized session 1 in the original handoff and sessions 2–4 with the subsequent “go ahead”.

Qualification remains **pending** separate dated owner acceptance. This records collection and verification, not acceptance or default enablement. No comparison sessions were launched.

| Overall run | Protocol session | TF32 | Workers complete | Report elapsed (s) | Minimum worker memory free | Verified summary | Operator notes |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 96/96 | 2584.852606 | 80% | [summary-baseline-session1-precision1.json](summary-baseline-session1-precision1.json) | [baseline-session1-2026-12-13-notes.md](baseline-session1-2026-12-13-notes.md) |
| 2 | 2 | 1 | 96/96 | 2705.439401 | 58% | [summary-baseline-session2-precision1.json](summary-baseline-session2-precision1.json) | [baseline-session2-precision1-2026-12-14-notes.md](baseline-session2-precision1-2026-12-14-notes.md) |
| 3 | 1 | 0 | 96/96 | 2699.832912 | 81% | [summary-baseline-session1-precision0.json](summary-baseline-session1-precision0.json) | [baseline-session1-precision0-2026-12-14-notes.md](baseline-session1-precision0-2026-12-14-notes.md) |
| 4 | 2 | 0 | 96/96 | 2706.996375 | 81% | [summary-baseline-session2-precision0.json](summary-baseline-session2-precision0.json) | [baseline-session2-precision0-2026-12-14-notes.md](baseline-session2-precision0-2026-12-14-notes.md) |

Each session covered the same eight in-scope cells, excluding `qwen3-8b-4bit/2048`, with 48 B and 48 P workers. Protocol session 2 reversed cell order and each block’s arm order. No frozen tool, existing spec, or raw evidence was edited; new specs were created and validated with `launcher.prepare()` before launch. Both working trees remained clean.

All four immediately-before-launch gates were 96% (required ≥50%). All first worker host-before snapshots confirmed 96%. All seven boundaries plus end were reviewed per session: 32 boundary/end reviews total; all 768 host-before/host-after worker readings ≥40%. Lowest worker reading across all runs: 58%, in TF32=1 session 2. No condition breach, launcher stop signal, retry, overlapping launcher, or other process intervention.

## Repeatability reports

- [TF32=1 repeatability](repeatability-baseline-precision1-2026-12-14.json): generated and independently verified against both distinct session evidence roots. Eight cells; qualification pending; default enablement false. Computed thresholds range from 5% to 79.921%; maximum at `qwen3-0.6b/32`, `prefill_s`.
- [TF32=0 repeatability](repeatability-baseline-precision0-2026-12-14.json): generated and independently verified against both distinct session evidence roots. Eight cells; qualification pending; default enablement false. Computed thresholds range from 5% to 8.134%; maximum at `qwen3-8b-4bit/32`, `inter_token_p90_s`.

TF32=1 variation is material: Qwen3 0.6B `/32` prefill threshold 79.921%, TTFT 62.093%; Qwen3 8B 4-bit `/512` warm streaming throughput threshold 18.937% and inter-token p90 35.859%. These are the frozen tool’s computed repeatability thresholds, not a pass/fail acceptance decision or evidence of an optimization. Both summaries in both precision pairs report no I/O-affected cells. No evidence was regenerated to reduce variation.

## Budget and final verification

Four finished baseline reservations, zero open reservations, no launcher remaining. Baseline charge: 10697.125572957 seconds (2.971424 hours) out of 172800 seconds; remaining 162102.874427043 seconds. Final ledger history head: `e116dfc3071345847c88926738977aeb01110ac67f1ae4523ec5f853a61db665`. Per-run charged versus report elapsed values differ by about 1.0–1.1 ms because the frozen launcher and budget timer samples are separate; both original values are preserved in notes.

Each `summarize.py session` passed the acceptance scope gate, each `verify` passed, and both `verify-repeatability` commands passed with “VERIFIED unqualified session summary and exact evidence file set”. Final audit confirmed 384/384 transport-complete workers, 768 worker memory observations, 32 boundary/end reviews, four finished baseline entries, zero open reservations, frozen HEAD and clean capture checkout.

Stopped after Step 7 collection and repeatability verification. Further experiments and qualification/default decisions are outside this run.
