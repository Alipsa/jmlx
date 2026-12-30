# WP1 retained compile-cache memory

## Procedure

`async_probe.py --suite compile-memory` runs six fresh GPU JVMs: three cases
in both TF32 modes, 64 cycles each. The existing launcher retains its soft
300-second `shared_other` reservation, 30-second worker timeout, process-group
cleanup, absent-only `MLX_DISABLE_COMPILE` gate, source/compiled-byte identities
and host memory floors (50% before launch, 40% after each worker). No quiet-host
or performance claim is made. `MATMUL_128` names the launcher envelope; the
actual workload below uses a 512 by 512 matrix. No production API is added.

Each cycle creates and evaluates a float32 weight matrix occupying 1 MiB,
with every weight equal to `cycle + 1`. A shaped capturing wrapper computes
`input @ weights + 7`. Inputs have shape `[batch, 512]` and exact integer values.
All output values, shape and dtype are checked, as is callback owner-thread
identity. Changing weights between cycles checks against stale wrapper reuse.
Construction must invoke no callback.

| Case | Calls before returning to the first shape | Expected traces per cycle | End boundary |
| --- | --- | ---: | --- |
| `compile-memory-reuse` | 16 calls with batch 1 and changing values | 1 | Wrapper closed twice |
| `compile-memory-signatures` | Batches 1 through 16 | 16 | Wrapper closed twice |
| `compile-memory-worker` | 16 calls with batch 1 on a fresh platform worker | 1 | Wrapper closed twice, then worker joined |

Every cycle additionally calls batch 1 with a different value. Its lack of an
additional trace checks that the oldest of the finite signature set remains
cached. All wrappers, outputs and weight scopes close explicitly. The worker
case runs sequentially: only scalar observations cross threads, and each
worker closes its native resources before exiting. It does not test worker
exit as a substitute for closing a live wrapper.

Before measurement, each JVM runs one full sixteen-signature cycle, closes it,
and records a post-warmup anchor. Each measured cycle records three boundaries:

1. Before allocating weights.
2. After evaluating outputs and closing all input/output and Java weight
   scopes, while the compiled wrapper remains live. A further batch-1 call
   must still evaluate exactly without retracing after the Java weight scope
   closes. Active native bytes must
   exceed the cycle baseline by at least 1,048,576 bytes.
3. After compiled-wrapper release, and after joining the worker in the worker
   case. Active bytes must return within 16,384 bytes of the cycle baseline.

Sampling polls active bytes for three unchanged readings, 1 ms apart, with a
1-second deadline. Boundary 3 must also stay within the post-warmup anchor's
active bytes plus 16 KiB, allocator cache plus 32 MiB and process RSS plus
128 MiB. These broad, predeclared envelopes detect substantial accumulation
over 64 cycles; they are not a proof of an asymptotic plateau. RSS comes from
`/bin/ps -o rss= -p <current-pid>` with a 1-second deadline and KiB-to-byte
conversion. It includes the JVM, native code and other process storage.
No compiler-cache flush, allocator-cache clear, peak reset or forced GC is used.

Schema 19 prints one `PHASE91_MEMORY_ANCHOR` and 192
`PHASE91_MEMORY_OBS` rows per JVM: cycle, boundary, callback owner/thread,
final cycle trace count, active/cached/peak native bytes and process RSS bytes.
Rows print only after the cycle's exact outputs and release checks pass.
The owner, callback and count fields describe the completed cycle, including
on its pre-load boundary; they do not imply a callback during sampling.
The worker's last sample is taken by the joining thread after worker exit.
There are 384 measured cycles and 1,152 rows across the six JVMs.

The shared standalone verifier owns the parser. Both launcher and verifier
reject missing retention witnesses, release failures, exceeded envelopes,
wrong callbacks/threads, malformed/out-of-order observations and report/stdout
disagreement. New schema source identities include the memory probe,
`MLXMemory.java` and pinned Metal allocator source. Build with
`./gradlew :jmlx-core:writePhase91ProbeClasspath`, then follow the
[existing launcher procedure](phase9-1-wp1-async-findings.md#reproduction-and-accounting)
using `--suite compile-memory` and a new durable external output directory.

## Source review and production consequence

At pinned MLX `36969c094354086e15d2a327a9c50feb20b9cf11`,
`CompileCache::find` appends a `CacheEntry` for each unmatched signature to a
per-function vector. The matching checks include stream, shapeless setting,
input rank/dtype, shaped dimensions and constants. Entries hold traced inputs,
outputs and tape, and can retain captured device buffers. There is no capacity
or eviction policy in this path. Revisiting an old signature need not retrace.

The cache is thread-local behind a shared pointer. For a capturing callable,
the public `compile` overload captures a shared callable whose deleter erases
its function identity through a weak pointer to the originating cache. The
mlx-c wrapper supplies a capturing callable. Releasing the last compiled
callable therefore removes that function's entries; thread exit also releases
the thread-local cache owner. Pending outputs can retain their own graph
resources independently, so this experiment evaluates and closes all outputs
before measuring release. No `mlx_detail_compile*` API is used.

A live shaped wrapper with unrestricted distinct shapes has no source-level
cache bound. Passing a small finite memory experiment cannot qualify that
usage for production. A future contract needs a demonstrably finite signature
set or bounded wrapper replacement, together with actual model reload evidence.
Shapeless compilation alone is not a general bound: rank, dtype, stream and
other matching fields can still generate new entries.

## Limits

This measures captured device-buffer retention and release, plus broad finite
process envelopes. MLX active/cached counters describe the device allocator,
not C++ graph metadata or Metal kernel/pipeline caches. RSS includes Java heap,
thread stacks, driver state and native graph storage; it cannot isolate those
components. System-wide memory percentages are host gates, not per-process
release evidence. Worker exit observations follow explicit cleanup and do not
qualify abandoned wrappers, concurrent MLX callers or cross-thread handles.

Full model load/generate/close/reload, larger signature counts, arbitrary graph
sizes, native allocation/free failures and production compilation remain open.
The execution records below qualify only this bounded slice. They do not
complete the remaining WP1 gates or establish a production memory contract.

## First native attempt — 2026-12-30

Clean producer `c4acf983a573f6213157a5b3b0a0a30c7163abd4` stopped in the
first JVM during warmup: the temporary callback scope and captured weight scope
were unrelated, and the existing `MLXScope.innermost` guard rejected matmul.
No measured memory cycle completed. This is a probe scope-layout failure,
not native cache-retention evidence. The correction creates callback scopes
as children of the captured weight scope; existing callbacks without captured
weights keep their original scope arrangement.

The incomplete raw archive remains at
`~/jmlx-evidence-archive/phase9-1/wp1-compile-memory-2026-12-30`.
Report SHA-256:
`6ea9e81355ec578f7fc41fc84bad05783dbd426f5c2ee5ef87b26392b5797b0d`.
Reservation `8e4f9861d0b44e1bb1bc4fee2fae6216` finalized at
0.27942841700041754 seconds in `shared_other`. The corrected run must use a
new output directory and clean producer; the failed attempt is not overwritten.


## Preliminary passing run — 2026-12-30

Clean producer `97282fdaaeece33d7439facb039810c1c230c62e` passed all six
JVMs, 384 cycles and 1,152 observations. Every closed active-byte sample was
zero; retained samples were 1,048,580 bytes for one signature and 1,048,640
bytes for sixteen. This run predates the additional exact cached-result check
after the Java weight scope closes. The final evidence will use the revised
producer; this preliminary run is retained separately and is not rebound.

Raw archive:
`~/jmlx-evidence-archive/phase9-1/wp1-compile-memory-rerun1-2026-12-30`.
Report SHA-256:
`fbdc91073a2943bb2644ad93ac1423dac372104df2c40915b1fefcd3c72c0b79`.
Reservation `d7f6f24a8ea44666b60fb05717dcc37b` finalized at
15.779607457999191 seconds in `shared_other`. All host memory readings were
59%. Ledger SHA-256 at inspection, with zero open reservations:
`48ab37968e9516992195594aa1cb0348732d33cc8c52f8cce9e873e11195af56`.


## Final native execution — 2026-12-30

The [digest-pinned six-JVM bundle](evidence/phase9-1-wp1-async-compile-memory-2026-12-30/README.md)
passed from clean producer `77efb512fe29d810965695b65258a3d15f4b1e2e`.
All 384 cycles and 1,152 sampled boundaries passed, including the additional
exact cached-output check after closing each Java weight scope. Repeated
close/recreate used different weight values and preserved exact outputs.
All post-close active-byte samples were zero; the worker samples were taken
after explicit cleanup and worker join. The oldest of the sixteen signatures
remained cached. Both TF32 modes produced the same retained-byte witnesses.

| Case | Active bytes while wrapper live | Active bytes after close | Maximum RSS increase over anchor, TF32 1 / 0 (bytes) |
| --- | ---: | ---: | ---: |
| Reuse | 1,048,580 | 0 | 19,939,328 / 20,873,216 |
| Sixteen signatures | 1,048,640 | 0 | 40,534,016 / 39,993,344 |
| Worker exit after close | 1,048,580 | 0 | 25,395,200 / 25,182,208 |

Allocator-cached bytes stayed at their anchor: 1,261,640 bytes with TF32 1,
and 1,314,888 with TF32 0. RSS increased across these finite runs; remaining
below the broad envelope is not a plateau or an attribution to compiler-cache
metadata. These results establish release of the captured device-buffer
witness under explicit cleanup, not a bound for unrestricted live signatures.

Both native source checkouts were clean at their recorded pins: MLX
`36969c094354086e15d2a327a9c50feb20b9cf11` and mlx-c
`a26f2d584a14ec619ae8db9a09be03becd47598a`. Matching source provenance is
not a reproducible-build claim for the wheel.

Raw archive:
`~/jmlx-evidence-archive/phase9-1/wp1-compile-memory-final-2026-12-30`.
Report SHA-256:
`3148c5fae12e512077715d502c7ac7759bb0fcf0dd6fbb0a1520c3e05dbf5c40`.
Prelaunch and all six post-worker host memory readings were 59%. Reservation
`68a094719160403c82109514f965f840` finalized at 15.15877166700011 seconds
in `shared_other`, with zero open reservations at inspection. Ledger SHA-256:
`7e770c9ec8f44b7574e6f8f32610725acafe3386bd16a249800fabbde96cf113`.
The earlier incomplete and preliminary passing runs remain separate archives.

Core/root checks and the 165-test offline probe suite passed. The new bundle
and all 36 historical bundles verify in normal and optimized Python. Full model
reload is the next global-mode/cache slice; unrestricted live-signature caches
remain blocked by the source-level absence of eviction.
