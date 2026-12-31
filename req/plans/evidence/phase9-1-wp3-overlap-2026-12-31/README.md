# Phase 9.1 WP3 overlap diagnostic evidence — 2026-12-31

Six fresh JVMs ran `Phase91Wp3OverlapProbe` from clean producer commit
`1f13fe22f4b8d1494bb5ca131c74864cb9e36a70` (working tree clean before launch). Each
JVM loaded one pinned text checkpoint from `tools/decode-baseline/artifacts/` and ran
prompt lengths 32, 512 and 2048 with 64 greedy tokens (no EOS/stop IDs), one warmup
per path and four measured request pairs (fixed order: synchronous then pipelined)
per prompt length.

This is a development overlap diagnostic only: it is not a section 6 comparison
session, did not use the WP0 budget reservation ledger, and establishes no section 7
benefit or default-on qualification. Defaults stay disabled (`asyncDecode = false`).

## Summary

- All six JVMs exited 0. All 18 prompt-length cells (and 4 measured requests each)
  matched synchronous `generatedTokenIds()` and `finishReason()` exactly and ran
  with `effectiveAsync = true` and fallback reason `null`.
- Every request submitted exactly 63 successors after one prefill (64 forwards in
  total — never beyond the token limit).
- Strict overlap, defined by the WP1 probe's availability proxy (the current step's
  token still unavailable immediately after the successor's `asyncEval` returned),
  occurred **0 times** across 4,536 successor submissions (0 in all 72 measured
  requests, 63 successors per request) — histogram is empty in every cell.
- Descriptive median request wall times (synchronous vs pipelined, lower is faster)
  are recorded per cell in the JSON files; they are non-counterbalanced (synchronous
  always preceded pipelined within each pair) and taken on a host with `omlx-server`
  resident (PID 765, RSS 29.6–43.0 GB, sampled CPU 0.3–65.1%). They support no
  performance claim. `tinymistral-6x248m` TF32=1's first launch was refused by the
  >=50% pre-launch free-memory gate at 44% free and ran after recovery to 58%.

## Contents and digests

- Six `*.json` files: per-cell wall-time arrays and per-request overlap step lists.
- `host-log.txt`: timestamps, pre-launch `memory_pressure -Q` free percentages,
  `omlx-server` PID/RSS/CPU snapshots and Java version (BellSoft Liberica OpenJDK
  `25.0.5+11-LTS`).
- `workload-manifest.sha256`: SHA-256 of the unchanged frozen workload manifest
  (`e8c7730178a2e8f1bf1ace461db14119d2394fff4f60fa90deca34ef4857a270`).
- `SHA256SUMS`: SHA-256 of every committed data file above.

Interpretation and reproduction command are in
[the WP3 findings](../../phase9-1-wp3-findings.md).
