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
reported in the snapshot's original KiB units. CPU/RSS overlap was the initial
evidence; the subsequently preserved server log below confirms competing GPU
inference and a manual model unload. The owner's subsequent attribution identifies
OpenCode as the client and the shutdown as their corrective intervention, as
recorded below. The reviewer's scan of all 768 snapshots found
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

## Server-log corroboration and manual intervention

The server log was preserved before rotation in the operator archive, including
the raw [14:26–14:30 UTC excerpt](server-log-review/omlx-server-2026-12-14T1426-1430Z.log),
its [source provenance](server-log-review/omlx-server-log-provenance-2026-12-14.json),
and [SHA-256 manifest](server-log-review/omlx-server-log-SHA256SUMS-2026-12-14.txt).
Committed copies are byte-identical. The excerpt digest is
`149286eeba96b9254fed5b5a864fee5ab302b4e19936ccb58270bb349373135b`.
Original timestamps remain CET (`Europe/Stockholm`, UTC+01:00); the timeline below
converts them to UTC without rewriting the retained bytes.

| UTC on 2026-12-14 | Recorded event |
|---|---|
| 14:27:49.318 | Loading Qwen4-35B-A3B-oQ6e-mtp |
| 14:28:02.538–14:28:02.786 | NAX GPU/native MLX SDPA and Metal prefill-kernel messages; model loaded, actual 45.84 GB |
| 14:28:12.582–14:28:42.740 | Seven logged chat completions: one `stop`, six `tool_calls`; up to 169.3 tokens/s |
| 14:29:30.835 | Aborting a request after decoding; MTP timing entry records 4603 tokens |
| 14:29:31.041–14:29:31.988 | Reserving prefill capacity for 31538 tokens, then aborting/interrupted prefill |
| 14:29:54.583 | Immediate-abort model unload |
| 14:29:55.860 | Unloaded, freed 45.77 GB; admin route records “Manually unloaded model” |

This establishes competing MLX/Metal GPU inference with an approximately 46 GB
model, not just CPU/RSS coincidence. The log does not identify which client or
admin actor; the owner supplied that attribution separately on 2026-12-14:
OpenCode was using omlx with `Qwen4-35B-A3B-oQ6e-mtp` for inference, and the owner
shut it down when they realized it interfered with the test. This is owner testimony
about the request source and corrective shutdown, distinct from the log's
inference/abort/manual-unload events. The historical note about an agent riding
on the server is no longer needed to speculate about which client was involved.
The earlier statement that this operator did not intervene must not imply that
nobody did: the owner identifies their own intervention.

Worker 002 (Java B, block 2) ran 14:28:15.859509–14:29:40.243336 UTC: entirely
within model residency (14:28:02.786–14:29:55.860) and overlapping the logged
decoding and prefill activity before the aborts. Worker 001 ran
14:27:07.311673–14:28:15.857103 UTC, overlapping loaded-model residency for only
about 13 seconds, though model loading started earlier. These bounds, the outlier,
and its absence in the rerun substantiate the competing-inference explanation.
They do not require attributing the client or claiming uninterrupted active
inference through worker 002's final seconds after the aborts.

The preserved [polling excerpt](server-log-review/omlx-models-polling-2026-12-14T1426-1529Z.log)
contains 126 `GET /v1/models` requests, all rejected with 401, from
14:26:37.332 to 15:29:08.094 UTC at approximately 30-second intervals. This is
negligible load, but establishes a client targeting the server from session launch.
The owner identifies OpenCode as the inference client; the polling lines alone do
not identify the polling client or establish that it was the same client.

On owner direction, the full source snapshot remains archive-only as
`omlx-server-source-snapshot-2026-12-14.log` under the operator archive root.
Its SHA-256 is `a1e63315cfa7e14e2581e475099a10e38b176cfdb4be1637ef8509acf87231b6`;
the committed provenance, archive manifest and digest-bound
[session-window audit](server-log-review/omlx-server-session-window-audit-2026-12-14.json)
retain its identity. The two committed excerpts reproduce from that archived
source. Earlier PR commits still contain the full file; the final file set does
not. The owner approved squash-merging PR #148 after satisfactory review/checks,
as an explicit exception to the usual merge-commit rule, to keep those commits
out of main's ancestry. Old PR commits may still remain reachable on GitHub;
this is not full removal of the earlier public disclosure.
The last entry is 15:29:08.094 UTC. TF32=0 session 1 is
covered only from its 15:11:58 start to that entry, not through its 15:56:58 end;
the log records no inference event in that covered portion. TF32=0 session 2
(15:57:01–16:42:08) and the rerun (17:05:17–17:49:46) begin after the last entry.
The log says nothing either way about those two windows and cannot corroborate
their sampled process observations. Empty `server_events` arrays for them are
outside the log's coverage, not evidence of an idle server.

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
no serving guard. The server remained present. The log ends before this window,
so it neither supports nor contradicts the sampled snapshots. The rerun's
idle-server observations rest on those 192 process snapshots and live checks.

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
interference finding, now independently supported by the retained MLX/Metal
inference log and the owner's OpenCode/corrective-shutdown attribution above.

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

## Pending comparison quiet-host decision — 2026-12-14

The serving CPU/RSS guard covered only the rerun. It does not carry forward to
comparisons without a dated owner decision. Before comparison sessions spend any
of their 345600-second allowance, the owner must select quiet-host enforcement:
carry the guard forward, require the server unloaded or stopped, or keep the
operating agent off this host. Memory floors and `io_affected: false` both missed
the original serving interference. The plan's explicit pending list now includes
this decision alongside step-7 qualification and the comparison-scope decision.
No server stop, unload, process reconfiguration, or comparison run is authorized
by adding this pending item.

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
