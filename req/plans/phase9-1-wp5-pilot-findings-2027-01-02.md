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
The amendment and checks were appended to the operator-local prelaunch notes;
the original authorization and its digest were preserved.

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
contains the unchanged summary, session report, host audit, monitor source/log,
and final budget snapshot. Raw evidence remains at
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

All 60 process snapshots show omlx-server PID 7622 with constant RSS
289,904 KiB and 0.0–0.1% CPU; OpenCode was absent from those snapshots.
Seven observations show other processes at or above 25% CPU: Apple XProtect
remediators, `hybridsearchd`, and the Spotlight knowledge updater. These are
retained in `host-audit.json`. They limit timing interpretation; this is not
evidence of an entirely idle host or of activity between snapshots.

The termination audit checked the exact 63 recorded PIDs (30 envelopes,
30 inner workers, launcher, caffeinate and monitor): none remained present.
The budget journal replay passed and the reservation was finished:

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
