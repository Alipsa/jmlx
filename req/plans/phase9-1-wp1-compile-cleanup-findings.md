# WP1 compile cleanup and construction unwinding

## Procedure

`async_probe.py --suite compile-cleanup` runs eight fresh JVMs: four cases in
both TF32 modes, 64 iterations each. It retains the inherited `MATMUL_128`
launcher envelope label, 300-second soft `shared_other` reservation, 30-second
worker timeout, process-group cleanup, memory floors (50% before launch, 40%
after each worker), absent-only `MLX_DISABLE_COMPILE` gate and clean
source/compiled-byte identities. Actual graphs are four-element `x + x`, not
matmul or model graphs. Compilation is shaped (`shapeless=false`). No production
API is added or changed.

| Case | Expected callback count | Cleanup thread | Collection proof |
| --- | ---: | --- | --- |
| `compile-cleanup-traced` | 1 | Cleaner, different from owner | Wrapper and upcall target collected |
| `compile-cleanup-untraced` | 0 | Cleaner, different from owner | Wrapper and upcall target collected |
| `compile-cleanup-explicit` | 1 | Owner | Not requested |
| `compile-cleanup-partial` | 0 | Owner | Not requested |

A probe-only wrapper uses a shared FFM arena and separates its cleanup holder
and bound upcall target from the wrapper, following `MLXGrad.Fn`. Neither the
holder nor the upcall target has a reference path back to the wrapper. Both C
closure handles stay live until cleanup, unlike the earlier lifecycle slice
that freed the source C handle before apply. A reachability fence keeps the
wrapper alive through construction/unwinding, explicit close, and apply with
temporary-vector release. Native/Java body exceptions cannot cross the upcall
boundary.

The Cleaner cases return from a helper that keeps only weak references to the
wrapper and upcall target, an independent witness and (for traced cleanup) the
unevaluated second output. Traced cases first check an exact result, then
apply again with different values at the same shape. One callback across both
calls is required, so a compile bypass cannot satisfy reuse. They poll until
the cleanup completion latch and both weak reference checks succeed. The
Cleaner wait deadline is 20 seconds after entry to the probe's `run` method;
applies, exact evaluations and fresh compile requests also count against that
deadline. It is checked while polling. The launcher separately limits the
entire worker to 30 seconds. Every poll requests GC then sleeps 10 ms. The
owner performs no MLX work while waiting; it resumes only after native cleanup
completes. It then verifies that one cleanup action freed the compiled
closure, source closure and arena in that order, on a non-owner thread,
without a recorded cleanup error. Traced output must still evaluate exactly
after cleanup. The unused case establishes no callback occurred before
abandonment.

The explicit case evaluates an output after two explicit closes (followed by
the automatic close), requiring the same release counts/order on the owner.
After every case/iteration, a new independent compiled unary request must trace
once across two same-shaped calls on its owner, produce both exact results,
and close successfully before any observation lines are printed.

The partial case injects the same Java exception object at each checkpoint
below, requiring its exact identity and no suppressed cleanup failure. This
checks unwinding after successful acquisitions; it does not simulate allocator
failure inside native construction. The final checkpoint also exercises
registered cleanup followed by a repeated holder cleanup call.

| Checkpoint | Inject after | Successful source free calls | Successful compiled free calls |
| --- | --- | ---: | ---: |
| 1 | Shared arena acquired, before upcall stub | 0 | 0 |
| 2 | Upcall stub allocated | 0 | 0 |
| 3 | Source closure created and validated | 1 | 0 |
| 4 | Empty compiled closure placeholder acquired | 1 | 1 |
| 5 | Successful compile, nonempty compiled context | 1 | 1 |
| 6 | Cleaner registration | 1 | 1 |

Every checkpoint requires one cleanup action and one arena close. Free counts
are successful native free calls, including the empty placeholder's no-op free;
they are not native allocation counters. Available handles are detached from
the holder before native free. Cleanup records failures and attempts subsequent
releases, with the original constructor exception preserved. Release ordering
is checked by program assertions, not a separately measured report field.

Schema 17 prints `PHASE91_CLEANUP_OBS` followed by iteration, checkpoint (0 for
non-partial cases), owner thread, cleanup thread, callback count, source free
calls, compiled free calls, arena closes, cleanup runs, collection-verified flag,
poll count and elapsed nanoseconds. Collection verification means both weak
references cleared and cleanup completed; 0 means no collection proof was
requested, not an assertion that the objects remain reachable. Elapsed/polls
measure owner-side detection delay, not Cleaner-action latency or duration.
Non-Cleaner cases report zero polling/elapsed values. There are 512 iterations
and 1,152 rows: one row per ordinary case/iteration, six per partial iteration.

The shared standalone verifier owns the case list and parser. Compile helpers
load only its pinned bytes; every report row must agree exactly with stdout.
Build with `./gradlew :jmlx-core:writePhase91ProbeClasspath`, then follow the
[existing launcher procedure](phase9-1-wp1-async-findings.md#reproduction-and-accounting)
using `--suite compile-cleanup` and a new durable external output directory.

## Source review

The pinned C++ capturing-callable overload owns its function identity and
captures its originating compile cache in the function deleter. `CompileCache`
explicitly allows erasure from a separate thread and protects `erase` with its
mutex. The C wrapper copies the callable; freeing both C closures before the
arena removes their raw upcall-pointer references before the stub disappears.
The staged `private/closure.h` frees an empty closure as a no-op. These source
facts motivate the test; none alone qualifies arbitrary native frees from a
Cleaner thread. Source digests include these files and the unchanged
`MLXGrad.java` reference design.

## Limits

This is bounded lifecycle evidence, not a production `MLXCompile` contract.
It does not prove a native-memory plateau, general Cleaner thread safety,
concurrent native caller safety, native allocation-failure recovery, native
free-error recovery, invalid native outputs, mutable captures, all compile
modes, shapeless cleanup, or model cache/reload bounds. No global compile controls or
`mlx_detail_compile*` calls are used. Existing production `MLXGrad` stays
unchanged.

## Execution

The two bounded native runs below passed; the committed bundle uses the final
probe source with all reachability fences.

The first bounded run from `37259fc7072d427b4ad0cad2a8d0a32696063f11`
passed all eight JVMs and 1,152 rows. Raw archive:
`~/jmlx-evidence-archive/phase9-1/wp1-compile-cleanup-2026-12-29`.
Reservation `97962af1f53c4f058ef3521ff775f20c` finalized at
13.157887291999941 seconds in `shared_other`. The subsequent probe also fences
construction/unwinding and explicit close against premature reachability loss;
its final-source rerun is recorded below. The initial raw run is retained.

The [final-source eight-JVM bundle](evidence/phase9-1-wp1-async-compile-cleanup-2026-12-29/README.md)
passed from clean producer `604000d82e8ec40da12a53e0554d30fa0d37fd17`.
All 512 iterations and 1,152 rows passed: 256 Cleaner collection witnesses,
128 explicit-close controls and 768 construction-checkpoint observations.
Both weak references cleared in every Cleaner observation; every off-owner
cleanup recorded one successful compiled free, source free and arena close,
with the program-asserted order. Pending outputs and independent compiled
follow-ups passed exact numerical checks. Unused wrappers recorded no callback.
All 256 collection detections took two polls, with elapsed nanoseconds ranging
from 26012708 to 31158916. This is detection delay, not action timing.

Memory percentages (pre-launch followed by each worker) were
`[56, 56, 56, 56, 56, 55, 56, 56, 56]`. No quiet-host or memory-plateau
claim is made. Reservation `f71d68d881474e7993e7596e1c3ba60e` finalized at
10.473833000000013 seconds in `shared_other`, with zero open
reservations at inspection. Ledger SHA-256:
`32deb4bcdd1602e8eb7f511a20241e3a660b3f6d99d5d1968570a2c2d68526ff`.
The 165 Phase 9 tests, core/root checks and all 34 historical bundles under
normal and optimized Python passed before execution. The final bundle is
verified separately in both Python modes. The limits above remain open.
