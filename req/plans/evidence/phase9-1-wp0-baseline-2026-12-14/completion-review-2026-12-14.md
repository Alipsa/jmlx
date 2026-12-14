# Step 7 completion review addendum — 2026-12-14

This dated correction supplements the byte-identical historical
[completion index](step7-baseline-completion-2026-12-14.md) and per-session notes.
Their collection/transport facts remain recorded, but their references to generic
“TF32=1 variation” and absence of operator intervention do not establish quiet-host
compliance. Original archive copies, computed summaries, thresholds and raw evidence
remain unchanged. Qualification is pending separate dated owner acceptance.

## Quiet-host deviation: original TF32=1 session 2

The plan requires sequential workers on a quiet host and retention of deviations;
`tools/decode-baseline/README.md` excludes competing benchmark/build/serving
activity. The archived `host-before.json` and `host-after.json` process snapshots
confirm unrelated `omlx-server` PID 837 activity during qwen3-8b-4bit/512:

| Worker / arm / block | Snapshot | Server RSS (KiB) | Server CPU (%) | Memory free |
|---|---|---|---|---|
| 001 / B / 1 | before | 513312 | 0.1 | 96% |
| 001 / B / 1 | after | 11177328 | 76.0 | 58% |
| 002 / B / 2 | before | 11177344 | 81.0 | 58% |
| 002 / B / 2 | after | 11998784 | 0.4 | 59% |
| 003 / P / 2 | before | 11998784 | 0.4 | 59% |
| 003 / P / 2 | after | 723664 | 0.1 | 95% |

Raw snapshot paths are relative to the operator archive's
`baseline-session2-precision1-2026-12-14/worker-NNN/` directories, and their digests
are pinned by the original committed session summary's `evidence` mapping. RSS is
reported in the snapshot's original KiB units. CPU/RSS overlap is observed; the
trigger and GPU use are unverified. The reviewer's scan of all 768 snapshots found
no other serving/benchmark load, only ordinary macOS background activity.

Java B worker warm medians in block order 1–6, from the committed original summary:

| Metric | B1 | B2 | B3 | B4 | B5 | B6 |
|---|---|---|---|---|---|---|
| streaming decode (tokens/s) | 76.184 | 47.791 | 76.511 | 76.372 | 76.322 | 76.337 |
| inter-token p90 (s) | 0.013356 | 0.022769 | 0.013259 | 0.013314 | 0.013303 | 0.013357 |
| full generation (s) | 1.828869 | 2.853239 | 1.824091 | 1.825828 | 1.826538 | 1.827131 |

Block 2 is the outlier overlapping the server's large RSS/high CPU observations.
The original session-1 streaming throughput spread for this cell is 0.374%.
Original pair thresholds are therefore marked **contaminated**: streaming
throughput 18.937%, inter-token p90 35.859%, inter-token p50 30.499%, and full
generation 28.251%. Their max-with-5% rule would otherwise raise the later default
acceptance bar. They must not silently satisfy the quiet-host policy or be
attributed to TF32. Passing the memory floor (minimum 58%) and transport/digest
verification did not detect or excuse this deviation. `io_affected: false` is not
a quiet-host attestation. No worker was removed and no threshold was recalculated
to hide the outlier.

## Separate finding: qwen3-0.6b/32 prefill timing groups

Java B prefill medians, milliseconds, in block order 1–6:

| Mode / session | B1 | B2 | B3 | B4 | B5 | B6 | Recorded spread |
|---|---|---|---|---|---|---|---|
| TF32=1 / 1 | 5.330 | 8.695 | 8.697 | 12.078 | 5.413 | 5.473 | 70.803% |
| TF32=1 / 2 | 12.694 | 5.426 | 12.338 | 12.426 | 5.456 | 5.478 | 79.921% |
| TF32=0 / 1 | 12.349 | 12.785 | 12.834 | 12.901 | 12.854 | 12.932 | 2.721% |
| TF32=0 / 2 | 12.873 | 12.745 | 12.684 | 12.891 | 12.592 | 12.835 | 1.911% |

Both TF32=1 sessions show low (~5.3–5.5 ms) and high (~12.1–12.7 ms) groups;
session 1 also has intermediate ~8.7 ms observations. TF32=0 is tightly grouped
near the high group. This is mode-associated behavior across both original sessions,
not explained by the localized competing-server finding; the mechanism remains
unverified. A p90–p10 spread over six medians spanning timing groups is not a stable
estimate. A later group switch must not be interpreted by itself as a gain or
regression. Preserve the frozen computed 79.921% threshold with this limitation.

## Owner-directed verification rerun and disposition

After this deviation was reported, the owner explicitly authorized “yes rerun to
verify”. This authorizes exactly one new TF32=1 session-2 capture, using the same
frozen tools, cell schedule, arm order and workload, with a fresh spec/output path.
It does not accept the deviation, qualify the baseline, authorize more retries, or
automatically replace the original repeatability pair.

The rerun uses the original ≥50% launch gate and ≥40% in-run floor. Additional
operator serving-activity observations check live processes and the recorded worker
snapshots. Conservative stop guards are sampled known inference-server CPU ≥5% or
RSS ≥1 GiB; they are operator precautions, not amendments to the frozen protocol or
proof of GPU inactivity. The operator neither stops nor reconfigures other processes.
The existing server was observed idle at 0.1% CPU and 727632 KiB RSS before the
rerun's observation interval. Any detected competing activity stops only the
launcher with SIGTERM and requires another owner decision.

The rerun completed on 2026-12-14: launcher PID 13726, launch gate 96% at
17:05:17.821682 UTC, exit 0, 96/96 transport-complete, elapsed 2668.650578 s.
The generated plan exactly matches original session 2; only the launch spec's
output path changed. All 192 worker memory observations were ≥83%; seven cell
boundaries plus end were reviewed and passed. The 192 worker process snapshots
show server CPU 0.0–0.1% and RSS 727632–727712 KiB; live observations also triggered
no serving guard. The server remained present; these sampled CPU/RSS facts do not
prove GPU inactivity or exclude every unsampled transient.

New evidence is under `verification-rerun1/`, copied byte-for-byte from the operator
archive. The new session summary and separate session-1-plus-rerun repeatability
report both passed full frozen-tool verification against their raw roots. Original
session 2 and its pair have not been overwritten or silently replaced.

| qwen3-8b-4bit/512 metric | Original pair threshold | Session 1 + rerun threshold |
|---|---|---|
| streaming decode throughput | 18.937% | 5% |
| inter-token p90 | 35.859% | 5% |
| inter-token p50 | 30.499% | 5% |
| full generation | 28.251% | 5% |
| prefill | 11.118% | 5% |
| TTFT | 11.132% | 5% |

All six rerun Java B throughput medians are 76.798–77.216 tokens/s, compared with
the original block-2 outlier at 47.791 tokens/s. Rerun spreads for throughput,
inter-token p90, inter-token p50 and full generation are respectively 0.367%,
0.549%, 0.346% and 0.454%. The former outlier did not recur, supporting the
interference finding without establishing the server's trigger or GPU use.

For qwen3-0.6b/32, rerun Java B prefill medians are
`[13.180, 13.009, 12.997, 13.068, 13.077, 13.218]` ms. The separate pair retains
70.803% prefill and 52.662% TTFT thresholds from original session 1. Thus this
rerun removes neither the evidence of the original timing groups nor the need
to account for them in a later optimization comparison.

Rerun budget charge is 2668.651679917 s. The new historical ledger snapshot has
five finished baseline reservations, total charge 13365.777252874 s (3.712716 h),
159434.222747126 s remaining, and zero open reservations. Its history head is
`4be3ab2b9cbd18a1c34f74fc10036c4a9839092fc0d03316aa4c1f40cbc82662`.
The original four-run ledger snapshot remains unchanged.

The qualification decision must explicitly dispose of the contaminated original
session/pair and the new evidence. If the owner elects to retain the original
thresholds, their contamination must remain explicit. Rerun authorization alone
does not qualify either pair; no further run is authorized by this record.

## Planning and provenance notes

The original four sessions charged 2.971424 reserved-host device-hours versus the
rough eight-cell planning estimate of 17 h. This observation can inform comparison
sizing, but comparisons have a different worker schedule and retain their frozen
limits. Rerun time is additional to the four-run figure.

Twenty-four files in the original committed snapshot contain `/Users/per/...`.
Their byte identity and digest bindings are retained, following the rc2/rc3 evidence
precedent. This is a documented departure from Phase 8.2's no-usernames convention;
normalizing historical copies would invalidate their digest identity. New review
prose uses archive-relative paths where practical.
