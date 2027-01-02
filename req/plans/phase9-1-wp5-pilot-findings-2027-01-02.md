# WP5 comparison pilot findings — 2027-01-02

The approved one-cell comparison pilot completed successfully. All 30 fresh
workers passed, including the real async, compiled and combined Java paths.
This establishes pilot feasibility for this cell on this host. It does not
qualify defaults or authorize full comparison sessions.

## Authorization and execution

The [2027-01-01 handoff](phase9-1-wp5-pilot-handoff-2027-01-01.md) authorized
one session-1, TF32=1 `qwen3-8b-4bit/512` pilot, six B/A/C/AC/P blocks and at
most 28,800 seconds from `shared_other`. No retry was performed.

On 2027-01-02 the owner corrected the client assumption: “this is codex, not
opencode using omlx,” instructed continuation, and confirmed “yes, other
clients are idle.” This supersedes the requirement to shut down the operating
agent and launch/monitor manually from Terminal **for this pilot**. Codex used
no local oMLX inference, launched the pilot and monitored it automatically.
The source pin, scope, budget, memory floor, power and stop requirements were
retained. No other project's process was stopped or model memory cleared.
The amendment and checks were appended to the operator-local prelaunch notes.
Before launch, a Codex tool call compared the local authorization bytes with
the working-tree handoff on `main` and the digest in
`approved-pilot-preflight.json`; its session output reported both matches.
This was not the exact handoff step 1: the `git fetch` and comparison with
`git show origin/main:...` were not performed for this launch, and no dedicated
authorization-check receipt was retained. Preserving the authorization file
and its digest does not establish that this omitted step ran.
`operator-observations.json` records that distinction and the transcript output
retrospectively; it is not a contemporaneous receipt or independent verification.

A post-run check was performed at **2027-01-02 15:20:55 UTC**, after fetching
`origin`. The local authorization bytes match the handoff in fetched
`origin/main` commit `7d80d1442961377002e76b6c36e69d92f7ff7ae9`, and both match
`approved-pilot-preflight.json`'s `handoff_document_sha256`:
`7f80082644f3beaaf0ccb98f87b775a6f8d4188ba73b5a3be9754859730ad4e2`.
The handoff's last change is `a93a31f842ad9dfba674521d4c9445d4499ee4bb`, merged
in PR #174. `authorization-postrun-check.json` records the time, file paths,
digests and Git revisions. The comparison therefore matches **after the run**;
it does not establish that the omitted prelaunch step happened.

Execution used clean detached source
`410ba5192e063562a445150defbc3f150c826345`, as approved. The single-use Gradle
build passed, the classpath text and every entry matched the reviewed pins,
`prepare`/runtime preflight passed, and no Gradle daemons remained after
`--stop`. The original spec digest remained
`3b5ccfcb5b762ff6cfc21c1ad47c3d9ccfe5fd36146cc10996438a1a0bfdf523`.
Repository work resumed only after the workers and monitor terminated.

| Observation | Result |
| --- | --- |
| Measurement interval (UTC) | 2027-01-02 13:47:17–14:13:58 |
| Launcher status | `transport-complete`, stop reason `completed`, exit 0 |
| Fresh workers | 30/30, six per arm, zero failures |
| Requests | 780 total; 600 measured; 128 tokens per request |
| Token agreement | Every request matches the first baseline's corresponding request, across all arms and blocks |
| Effective Java execution | All 156 requests per Java arm use exactly the requested options, without fallback |
| I/O-affected requests | 0 |
| Summary verification | Exact evidence set and summary verified |
| Qualification/defaults | `pending` / `false` |

The [committed evidence receipt](evidence/phase9-1-wp5-pilot-2027-01-02/README.md)
contains the unchanged summary, session report, reproducible host audit and its
script, historical operator observations, monitor source/log, and final budget
snapshot. Raw evidence remains at
`~/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01`;
the historical `2027-01-01` path name was retained from the approved spec.

## Host, power and accounting

Prelaunch memory was 96% free. All 60 before/after worker snapshots were
reviewed, including the final cell boundary, and ranged from 95% to 96% free.
These are `memory_pressure -Q` gate readings, not attribution of host memory
to jmlx. The monitor checked every five seconds for new snapshots, polled
power/assertions on a 30-second timer, and also checked them at snapshot
reviews while the launcher was active. It recorded 115 AC-power readings,
verified both caffeinate sleep assertions, reached the final review and
reported no stop condition. Polling does not prove that no shorter interruption
occurred.

The amended procedure kept the Codex client active, and that activity must be
included in timing interpretation. The following CPU/RSS ranges are from all
60 process snapshots; each listed PID appears in every snapshot. CPU readings
are the values reported by `ps`, not per-request utilization measurements.

| Process | PID | CPU range (%) | RSS range (KiB) |
| --- | ---: | ---: | ---: |
| Codex client | 7801 | 1.0–3.4 | 110,512–114,384 |
| Codex app-server daemon | 7803 | 0.0–23.2 | 319,312–428,976 |
| Additional Codex process | 7822 | 0.0 | 48,720–48,736 |
| Codex code-mode host | 8130 | 0.0 | 34,496–36,032 |
| Launcher Python | 8800 | 0.0–8.2 | 26,000–26,640 |
| Monitor Python | 8795 | 0.0–7.7 | 19,696–20,288 |
| omlx-server | 7622 | 0.0–0.1 | 289,872–289,904 |

Codex PID 7803 reached 23.2% before worker 0 (block 1, B), 19.2% after worker
13 and before worker 14 (block 3, B/A), and 21.8% before worker 15 (block 4,
AC). Launcher CPU peaked before worker 11 (block 3, AC), and monitor CPU
peaked before worker 0. oMLX RSS was 289,904 KiB in 49 snapshots and 289,872
KiB in 11. OpenCode was absent from the process snapshots. Absence of local
oMLX inference does not establish absence of interference from Codex or its
supervision processes.

The **25% CPU cutoff was a retrospective audit-time reporting choice**, not a
runbook, handoff or frozen-protocol criterion, validity threshold or stop gate.
The revised audit retains Codex, launcher, monitor and oMLX observations at
every CPU level. For other processes, it lists readings at or above the
chosen cutoff, excluding recorded benchmark-worker PIDs. Lower readings from
other processes remain in the pinned raw snapshots.

The seven other-process observations map to these positions (worker numbers
are zero-based; block numbers are one-based):

| Process | CPU (%) | Snapshot positions |
| --- | ---: | --- |
| Spotlight knowledge updater | 91.0 | worker 2 after (block 1, C); worker 3 before (block 1, AC) |
| XProtect Pirrit remediator | 68.1 / 73.9 | worker 10 after (block 3, C); worker 11 before (block 3, AC) |
| XProtect SnowDrift remediator | 98.5 | worker 11 after (block 3, AC); worker 12 before (block 3, P) |
| `hybridsearchd` | 31.7 | worker 14 after (block 3, A) |

The six compiled/B time-to-first-token ratios are 0.995070, 0.964744,
**0.888350**, 0.970381, 0.962712 and 0.976027 in block order. The block-3
outlier coincides with the XProtect observations at that block's boundaries.
This does not establish causation, the activity's duration, or its effect on
the measured intervals. All observations and positions are retained in
`host-audit.json`; no blocks or timings were removed. The active Codex client
and system activity limit timing interpretation across the pilot.

The session transcript records a live check of 63 target PIDs (30 envelopes,
30 inner workers, launcher, caffeinate and monitor), reporting none present.
The process-list output itself was not retained. `audit.py` reconstructs the
target PIDs from the pinned reports and monitor log, but cannot re-derive their
historical absence; `operator-observations.json` explicitly labels that result
as an unverified historical observation. The budget journal replay passed and
the reservation was finished:

| Accounting | Seconds |
| --- | ---: |
| Maximum reservation | 28,800 |
| Actual charge | 1,600.76181 |
| Shared remaining before | 54,591.65799 |
| Shared remaining after | 52,990.89618 |
| Comparison remaining | 345,600 |
| Total remaining | 558,025.11892 |

Open reservations: zero. Final journal head:
`d4f3f9cafa63fd723ca8e974000aa12af338f157b8bf80bb1d70160df4da18cd`.
The launcher's measured elapsed time is 1,600.76133 seconds; the small
difference from the ledger charge comes from the accounting boundary.

## Descriptive results and limits

The following are **medians of six paired within-block X/B ratios**, from
the verified summary. Throughput ratios above 1 improve; latency ratios below
1 improve. They are not ratios of separately aggregated arm medians.

| Metric | Async / baseline | Compiled / baseline | Combined / baseline |
| --- | ---: | ---: | ---: |
| Streaming decode throughput | 0.981516 | 1.010587 | 0.991633 |
| Time to first token | 1.065279 | 0.967563 | 1.026939 |
| Full generation latency | 1.023854 | 0.987370 | 1.010282 |

No optimized arm reaches a 5% median throughput improvement in this pilot.
Async's time to first token regresses by about 6.5%. These descriptive
observations neither pass nor replace the required acceptance gates.

Java memory statistics below are medians across the six worker statistics.
Cached/active bytes are measured-request medians; peak active and sampled
RSS are maxima over measured requests as defined by the comparison metric contract. Native
cache, native active bytes and RSS have different meanings and are not added.

| Arm | Active GiB | Cached GiB | Peak active GiB | Sampled RSS maximum GiB |
| --- | ---: | ---: | ---: | ---: |
| B | 4.291 | 26.118 | 8.240 | 5.493 |
| A | 4.291 | 46.734 | 8.603 | 5.464 |
| C | 4.291 | 25.272 | 7.396 | 5.482 |
| AC | 4.291 | 45.886 | 7.757 | 5.449 |

Async and combined retain substantially more allocator cache than baseline,
despite the comfortable host gate readings. No memory regression threshold
is inferred from those readings.

Only one cell, one session and TF32=1 were run. The reversed second session,
TF32=0 guard, other seven selected cells, VLM regressions, carryover analysis,
memory threshold decisions and owner default decision remain outstanding.
Python ratios in the summary compare different adapter contracts and remain
descriptive. Preserve the negative timing and cache-retention observations.
Full sessions and retries still require owner authorization after reviewing
this pilot and the remaining budget; defaults remain off.
