# WP1 retained compile-cache memory

## Procedure

`async_probe.py --suite compile-memory` now runs twelve fresh GPU JVMs: three
compiled cases and three paired eager controls in both TF32 modes, 64 cycles
each. This is schema 20; the original schema-19 six-JVM bundle below remains
unchanged and is historical device-buffer evidence. The existing launcher
retains its soft 300-second `shared_other` reservation, 30-second worker
timeout, process-group cleanup, absent-only `MLX_DISABLE_COMPILE` gate,
source/compiled-byte identities and host memory floors (50% before launch, 40%
after each worker). No quiet-host or performance claim is made. `MATMUL_128`
names the launcher envelope; the actual workload below uses a 512 by 512
matrix. No production API is added.

Each cycle creates and evaluates a float32 weight matrix occupying 1 MiB,
with every weight equal to `cycle + 1`. A shaped capturing wrapper computes
`input @ weights + 7`. Inputs have shape `[batch, 512]` and exact integer values.
All output values, shape and dtype are checked, as is callback owner-thread
identity. Changing weights between cycles checks against stale wrapper reuse.
Construction must invoke no callback. Warmup uses weight 65; measured cycles
use weights 1 through 64, so the first measured cycle also detects stale
warmup-wrapper reuse.

| Case | Calls before returning to the first shape | Expected traces per cycle | End boundary |
| --- | --- | ---: | --- |
| `compile-memory-reuse` | 16 calls with batch 1 and changing values | 1 | Wrapper closed twice |
| `compile-memory-signatures` | Batches 1 through 16 | 16 | Wrapper closed twice |
| `compile-memory-worker` | 16 calls with batch 1 on a fresh platform worker | 1 | Wrapper closed twice, then worker joined |
| `compile-memory-eager-reuse` | Same batch-1 calls without compilation | 18 eager callbacks | Source closure and weight scope closed |
| `compile-memory-eager-signatures` | Same batch-1 through batch-16 calls without compilation | 18 eager callbacks | Source closure and weight scope closed |
| `compile-memory-eager-worker` | Same batch-1 calls on a fresh platform worker without compilation | 18 eager callbacks | Resources closed, then worker joined |

Each compiled cycle additionally calls batch 1 with a different value. Its
lack of an additional trace checks that the oldest of the finite signature set
remains cached. All wrappers, outputs and weight scopes close explicitly. The
worker case runs sequentially: only scalar observations cross threads, and
each worker closes its native resources before exiting. It does not test
worker exit as a substitute for closing a live wrapper. `Thread.join()`
witnesses Java thread termination; these samples do not independently witness
completion of OS-thread native thread-local destructors.

The eager controls directly apply the source closure and never invoke
`mlx_compile`. They use the same eighteen input shapes/values, matrix weights,
readbacks, Java result-array sizes and sampling/worker schedule. Their last
call occurs while the Java weight scope remains open, and boundary 2 holds
that scope open intentionally: this is a known buffer-retention control,
not a compiler-cache witness. Compiled cases instead perform the last call
after closing the Java weight scope, checking cached-output independence.
Eager callbacks run eighteen times, so intermediate callback allocations and
native graphs differ from cached execution. The controls compare shared
allocation costs; subtracting their RSS is not an isolated cache-byte count.

The [repository threading guidance](../../AGENTS.md) records that each MLX
thread's stream is created once and never freed, at approximately 60 KB per
thread. Each worker case creates 64 new platform threads, so its RSS includes
this known per-worker cost in addition to Java/OS thread setup. This limits
scaling of the worker experiment under a fixed RSS cap. The exact stream cost
and its contribution to the measured worker-minus-reuse difference are not
measured here; neither can be attributed from RSS alone.

Before measurement, each JVM runs one full sixteen-signature cycle, closes it,
and records a post-warmup anchor. Each measured cycle records three boundaries:

1. Before allocating weights.
2. After evaluating outputs and closing all input/output and Java weight
   scopes, while the compiled wrapper remains live. A further batch-1 call
   must still evaluate exactly without retracing after the Java weight scope
   closes. The eager controls instead retain their Java weight scope.
   Active native bytes must exceed the cycle baseline by at least 1,048,576 bytes.
3. After compiled-wrapper release, and after joining the worker in the worker
   case. Active bytes must return within 16,384 bytes of the cycle baseline.

Sampling polls active bytes for three unchanged readings, 1 ms apart, with a
1-second deadline. Boundary 3 must also stay within the post-warmup anchor's
active bytes plus 16 KiB, allocator cache plus 32 MiB and process RSS plus
128 MiB. The RSS cap is a coarse run limit, not a leak detector: it allows
roughly 2 MiB of average growth per cycle and the original run accumulated
steadily below it. Passing this limit cannot qualify retained host memory.
RSS comes from
`/bin/ps -o rss= -p <current-pid>` with a 1-second deadline and KiB-to-byte
conversion. It includes the JVM, native code and other process storage.
Schema 20 also samples used and committed Java heap bytes through
`MemoryMXBean.getHeapMemoryUsage()`. Heap and RSS are adjacent observations,
not an atomic partition of resident memory; committed heap need not be resident.
No compiler-cache flush, allocator-cache clear, peak reset or forced GC is used.

Schema 20 prints one `PHASE91_MEMORY_ANCHOR` and 192
`PHASE91_MEMORY_OBS` rows per JVM: cycle, boundary, callback owner/thread,
final cycle trace count, active/cached/peak native bytes, process RSS bytes,
and Java heap used/committed bytes. Eager rows report callback count 18.
Rows print only after the cycle's exact outputs and release checks pass.
The owner, callback and count fields describe the completed cycle, including
on its pre-load boundary; they do not imply a callback during sampling.
The worker's last sample is taken by the joining thread after Java thread
termination. There are 768 measured cycles and 2,304 rows across twelve JVMs.
The report derives after-close RSS net growth, positive-transition count and
a strictly-increasing flag, plus heap used/committed net growth. The verifier
recomputes those fields from stdout, including rejecting a false growth flag.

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
callable removes entries created on the wrapper's creating thread. Each apply
looks up the calling thread's cache, while the deleter only erases from the
originating cache. Hypothetical use on another thread can leave entries and
captured weights in that other thread's cache until native thread exit. This
probe creates/applies/closes every wrapper on one owner thread and does not
authorize cross-thread handles. Source-level native thread exit releases the
thread-local cache owner; a joining-thread sample after Java thread
termination does not establish when that native destruction completed. Pending
outputs can retain their own graph resources independently, so this experiment
evaluates and closes all outputs before measuring release. No
`mlx_detail_compile*` API is used.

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

## Original schema-19 final native execution — 2026-12-30

The [digest-pinned six-JVM bundle](evidence/phase9-1-wp1-async-compile-memory-2026-12-30/README.md)
passed from clean producer `77efb512fe29d810965695b65258a3d15f4b1e2e`.
All 384 cycles and 1,152 sampled boundaries passed, including the additional
exact cached-output check after closing each Java weight scope. Repeated
close/recreate used different weight values and preserved exact outputs.
All post-close active-byte samples were zero; the worker samples were taken
after explicit cleanup and worker join. The oldest of the sixteen signatures
remained cached. Both TF32 modes produced the same retained-byte witnesses.

| Case | Active bytes while wrapper live | Active bytes after close | Maximum after-close RSS increase over anchor, TF32 1 / 0 (bytes) |
| --- | ---: | ---: | ---: |
| Reuse | 1,048,580 | 0 | 19,939,328 / 20,873,216 |
| Sixteen signatures | 1,048,640 | 0 | 40,534,016 / 39,993,344 |
| Worker exit after close | 1,048,580 | 0 | 25,395,200 / 25,182,208 |

The table's RSS maxima refer specifically to boundary 3 (after close; raw
step 2). The worker maxima across all boundaries are 25,444,352 / 25,264,128
bytes; the other cases' maxima coincide with their after-close maxima.

Allocator-cached bytes never exceeded their anchor and returned to it at every
close: 1,261,640 bytes with TF32 1 and 1,314,888 with TF32 0. While a wrapper
was live, cached bytes instead fell to 213,060 / 266,308 bytes for reuse and
worker cases, or 213,000 / 266,248 for sixteen signatures. The retained 1 MiB
weight buffer was reused from the allocator's pool; its active-byte witness
is not an additional 1 MiB of new process allocation on each cycle.

RSS rose in every one of the 63 after-close cycle transitions in all six JVMs.
The following table derives the mean from `(cycle63 - cycle0) / 63`; each half
uses the 31 transitions within cycles 0–31 and 32–63, respectively. All values
are bytes, reported as TF32 1 / 0.

| Case | Mean increase per cycle | First-half increase | Second-half increase |
| --- | ---: | ---: | ---: |
| Reuse | 302,974 / 319,098 | 11,157,504 / 11,436,032 | 7,667,712 / 7,749,632 |
| Sixteen signatures | 620,511 / 610,889 | 21,692,416 / 20,938,752 | 16,875,520 / 16,990,208 |
| Worker | 384,114 / 380,993 | 13,582,336 / 13,631,488 | 10,338,304 / 10,092,544 |

Growth slowed but did not stop. The original run did not record Java heap
usage, so heap expansion, graph/driver storage and other causes cannot be
separated retrospectively. The worker excess is compatible with the known
stream cost and thread setup, but this report does not verify that
attribution. The 128 MiB cap passed despite steady accumulation; retained
host-memory qualification remains open. These results establish release of the
captured device-buffer witness under explicit cleanup, not a bound for
unrestricted live signatures.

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

## PR 166 review follow-up

Schema 20 adds used/committed Java heap snapshots and three paired eager
controls while retaining the original schema-19 evidence and its producer.
The report derives after-close RSS growth explicitly; it must not be interpreted
as a plateau merely because the coarse RSS cap passes. The old run's monotonic
per-cycle growth, allocator-pool reuse and exact after-close versus all-boundary
maxima are recorded above. The source review now limits deleter erasure to
entries in the wrapper's creating-thread cache. Worker samples follow explicit
cleanup and Java thread termination, include the documented per-thread stream
cost, and do not witness native TLS destructor completion.

Warmup uses weight 65 instead of the first measured weight 1. Trace counters
are private again, exposed only by read-only package accessors. Blank lines
before execution headings are normalized. The revised native run is
recorded below from a clean producer in a new archive; earlier results are not
rebound.

## Schema-20 review execution — 2026-12-30

The [new twelve-JVM bundle](evidence/phase9-1-wp1-async-compile-memory-review-2026-12-30/README.md)
passed from clean producer `ae3558fdd97e3a40e61edb966d4586b9956be1aa`:
768 cycles and 2,304 memory observations, with exact outputs, warmup weight 65,
private trace counters and three eager controls per precision mode. Eager
controls invoked the callback eighteen times per cycle without calling
`mlx_compile`; compiled cases retained the expected 1 / 16 / 1 trace counts.
Every after-close active-byte sample was zero, and every compiled case's
allocator cache returned to its anchor. Eager pool samples could exceed their
anchor by a few bytes (at most eight); all stayed within the declared limit.

After-close RSS rose in all 63 transitions in each of the twelve JVMs,
including every eager control. The report's derived growth flags are all true.
The following growth values compare cycle 63 with cycle 0 at the after-close
boundary, in MiB rounded to two decimals. They are net changes, not maxima over
anchor or totals of positive fluctuations; raw bytes remain in the report.

| Case | TF32 | Compiled RSS growth | Eager RSS growth | Compiled heap-used growth | Eager heap-used growth |
| --- | ---: | ---: | ---: | ---: | ---: |
| reuse | 1 | 18.23 | 22.70 | 16.00 | 16.00 |
| reuse | 0 | 18.34 | 23.59 | 16.00 | 16.00 |
| signatures | 1 | 37.22 | 38.06 | 32.00 | 32.00 |
| signatures | 0 | 37.44 | 38.02 | 32.00 | 32.00 |
| worker | 1 | 22.98 | 26.56 | 65.71 | 81.78 |
| worker | 0 | 23.11 | 27.55 | 81.72 | 65.75 |

Committed heap was 2,164,260,864 bytes (129 regions of 16 MiB) in every sample
in all twelve JVMs. The used-heap readings are too coarse to compare the
cases. Every increase was exactly one 16,777,216-byte (16 MiB) step. In the
eight reuse and signature JVMs, compiled and eager alike, used heap changed
only once (reuse) or twice (signatures) across the 193 samples, anchor
included, and never decreased, so there is no sign of a collection in those
runs. Each of the four worker JVMs had one drop of about 78 MiB, consistent
with one collection. The reuse and signature heap columns above are therefore
counts of one or two regions, not matched allocation, and the worker columns
are net values across a collection.

The launcher sets no heap-size or pre-touch flags. A later `-Xlog:gc+init`
check of Java 25.0.5+11 on the same host, without flags, reported G1 with 16
MiB regions, a 2 GiB initial and 30,688 MiB maximum heap, and pre-touch
disabled. The workers did not record their own GC settings. First-time
touching of fresh eden pages is therefore expected to raise RSS while
allocation continues, with or without compilation, and is a plausible source
of the steady growth. The heap data can neither confirm nor exclude that, or
show how much of the RSS growth lies outside the Java heap. No forced GC or
matched post-GC live-set measurement was performed. Compilation is not
required for the observed RSS growth, and subtracting the eager run is not an
isolated cache measurement.

A future attribution run could record collection counts
(`GarbageCollectorMXBean`) and allocated bytes with
`com.sun.management.ThreadMXBean.getTotalThreadAllocatedBytes()`, which
includes exited workers; the per-thread `getThreadAllocatedBytes(id)` returns
-1 once a thread has exited. It could instead make heap pages resident before
the anchor (equal `-Xms` and `-Xmx` with `-XX:+AlwaysPreTouch`), so that later
RSS growth excludes first-touch of the Java heap. Neither was done here.

This review resolves the missing instrumentation and control comparison, not
retained host-memory qualification. Steady RSS growth and the known never-freed
per-worker streams leave a host-memory plateau unestablished. Actual model
reload and any production memory bound remain open. The 128 MiB cap is only a
coarse run limit and must not be used as evidence that accumulation stopped.

Raw archive:
`~/jmlx-evidence-archive/phase9-1/wp1-compile-memory-pr166-review-2026-12-30`.
Report SHA-256:
`cf2f51e8a388453b8c1444d3901c4a181b1e2fe870aeb07fb5f83fe01841fe6b`.
Reservation `f72658d6a98149c2a33e5a2d596b2447` finalized at
30.626375874999212 seconds in `shared_other`, with zero open reservations
at inspection. Ledger SHA-256:
`13600ed60ed77e57c9db4d62426366689fbee9466b9c2c141f4057e1d0f9cca3`.
Prelaunch host free memory was 59%; post-worker readings were 59–60%.
Source/compiled identities and the original schema-19 bundle remain distinct.

Core/root checks and 167 offline tests passed in both Python modes. All 38
historical/current WP1 bundles verify in normal and optimized Python.

## Model reload procedure

`async_probe.py --suite compile-reload` (schema 21) runs eight fresh GPU JVMs:
a compiled and an eager case, on the main thread and on a fresh platform worker
per cycle, in both TF32 modes, 64 cycles each. Build its classpath with
`./gradlew :jmlx-models:writePhase91ReloadClasspath` and pass
`build/phase91-probes/reload-classpath.txt` to the launcher. The reservation,
timeout, environment gate, identities and memory floors are those above.

Each cycle loads the pinned synthetic Mistral checkpoint
(`tools/hf-reference/goldens/checkpoints/mistral`, 361,728 bytes of float32
tensors) through `TextGenerationModels.load`, loads its embedding matrix a
second time through `MLXIO` for the wrapper to capture, and builds the wrapper.
The wrapper is applied, the model generates sixteen greedy tokens that must
equal the reference's `long_decode`, and the wrapper is applied again. Both
applications must equal the eager `matmul` and add. The compiled case traces
once per cycle and the eager control twice. The wrapper, capture scope and model
scope then close. One cycle of the same case, on a worker for the worker cases,
warms the JVM before the anchor. The first execution below predates this and
warmed every case on the main thread.

The decoder itself compiles nothing: production has no compiled path yet. The
experiment therefore shows whether reload releases weights with a compiled
wrapper present, not how a compiled decoder would behave.

Each cycle samples before loading, with model and wrapper live (active bytes
must exceed the first sample by at least 394,496: the model's 361,728 plus the
captured embedding's 32,768), and after closing (active
bytes within 16,384 of the first sample and of the anchor, allocator cache
within 32 MiB and RSS within 128 MiB of the anchor). Workers run one at a time
and are joined before the last sample.

This suite fixes the heap with `-Xms512m -Xmx512m -XX:+AlwaysPreTouch`, so
later RSS growth is not first use of Java heap pages. Rows add collection counts
and `getTotalThreadAllocatedBytes()`. Committed heap must not change.

## Model reload execution — 2026-12-30

The [eight-JVM bundle](evidence/phase9-1-wp1-async-compile-reload-2026-12-30/README.md)
passed from clean producer `f5b592721622e7d1d23ea441a20df230f57e10a7`: 512 cycles and 1,536 samples.
Every cycle produced the reference tokens and exact wrapper output. Live
active bytes were 394,500 compiled and 394,496 eager. Every after-close
active-byte sample was zero, and allocator-cached bytes returned exactly to the
anchor (644,889 or 644,885 bytes with TF32 1; 565,017 or 565,013 with TF32 0).

All values compare after-close RSS samples, in MiB. The first two columns start
at the anchor, the sample after warmup; the last three name the cycles compared.
The two half columns omit the step from cycle 31 to 32, so they do not add up to
the cycle 0 to 63 column.

| Case | TF32 | Anchor to cycle 0 | Anchor to cycle 63 | Cycle 0 to 63 | Cycle 0 to 31 | Cycle 32 to 63 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| compiled | 1 | 6.98 | 16.14 | 9.16 | 7.12 | 1.97 |
| eager | 1 | 5.16 | 22.69 | 17.53 | 15.28 | 2.30 |
| compiled worker | 1 | 19.41 | 31.33 | 11.92 | 9.20 | 2.69 |
| eager worker | 1 | 6.12 | 30.64 | 24.52 | 21.31 | 3.17 |
| compiled | 0 | 12.47 | 21.47 | 9.00 | 7.11 | 1.89 |
| eager | 0 | 5.11 | 24.58 | 19.47 | 16.77 | 2.70 |
| compiled worker | 0 | 14.23 | 28.77 | 14.53 | 11.42 | 3.09 |
| eager worker | 0 | 5.00 | 32.05 | 27.05 | 23.72 | 3.28 |

RSS rose in 46 to 54 of the 63 transitions per JVM and fell in at most one.
Committed heap stayed at 536,870,912 bytes and no collection ran during the
measured cycles (each JVM had one before the anchor). Used heap and allocated
bytes each grew by roughly 1 MiB per cycle inside the pre-touched heap, so the
RSS growth is not first use of Java heap pages. It may include JIT code,
class metadata, thread stacks, driver state and native allocator storage; this
run does not separate them.

Growth was slower in the second half of every JVM, but it did not stop, so no
plateau is claimed. From cycle 0, every eager case grew more than its compiled
pair. From the anchor this holds in three of four pairs: the compiled worker
case with TF32 1 grew 31.33 MiB against 30.64 MiB. The eager callback runs on
every application and the compiled callback once, so the difference is not a
cache measurement. Worker cases include the never-freed per-thread stream.

The checkpoint is tiny and the decoder compiles nothing. This shows that
explicit close releases the weights across reload with a capturing wrapper
present. It does not qualify real-size models, a compiled decoder, unrestricted
live signatures or abandoned wrappers, and retained host-memory qualification
remains open.

Raw archive:
`~/jmlx-evidence-archive/phase9-1/wp1-compile-reload-2026-12-30`.
Report SHA-256:
`e7db1c87b747321daaa9bdd875680b0f4262b8341d970091d995974b8cff39d4`.
Prelaunch free memory was 61%; post-worker readings were 60–61%. Reservation
`cf8721f974ec4833861144cc017a891a` finalized at
24.760847290999664 seconds in `shared_other`, with
0 open reservations at inspection. Ledger SHA-256:
`af312fa42053d8276fb6e51c3e480dae7e98e651a3e127981eabc32aba5cf69c`.

## Model reload review execution — 2026-12-30

The [review
bundle](evidence/phase9-1-wp1-async-compile-reload-review-2026-12-30/README.md)
passed from clean producer `aaaf3f25739126372efc871ec7d1a2788ae9e01c` after two
changes: worker cases warm up on a worker, and the retention check counts the
captured embedding. The first bundle's observations also satisfy the stricter
check. Eight JVMs completed 512 cycles and 1,536 samples, with the reference
tokens and exact wrapper output in every cycle. Live active bytes were 394,500
compiled and 394,496 eager, every after-close active sample was zero, and
allocator-cached bytes returned to the anchor. No collection ran during the
measured cycles.

All values compare after-close RSS samples, in MiB. The first two columns start
at the anchor, the sample after warmup; the last three name the cycles compared.
The two half columns omit the step from cycle 31 to 32, so they do not add up to
the cycle 0 to 63 column.

| Case | TF32 | Anchor to cycle 0 | Anchor to cycle 63 | Cycle 0 to 63 | Cycle 0 to 31 | Cycle 32 to 63 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| compiled | 1 | 10.17 | 19.22 | 9.05 | 7.22 | 1.83 |
| eager | 1 | 8.00 | 22.77 | 14.77 | 12.78 | 1.98 |
| compiled worker | 1 | 5.16 | 23.39 | 18.23 | 14.16 | 3.95 |
| eager worker | 1 | 5.20 | 36.94 | 31.73 | 28.02 | 3.59 |
| compiled | 0 | 8.20 | 17.58 | 9.38 | 7.02 | 2.36 |
| eager | 0 | 5.19 | 24.25 | 19.06 | 16.45 | 2.61 |
| compiled worker | 0 | 13.61 | 27.16 | 13.55 | 10.55 | 2.94 |
| eager worker | 0 | 8.80 | 36.20 | 27.41 | 22.98 | 4.31 |

RSS rose in 44 to 60 of the 63 transitions per JVM and fell in at most three.
Every eager case grew more than its compiled pair, both from the anchor and
from cycle 0. The first run had one exception from the anchor, so this ordering
is an observation about these runs, not a cache measurement.

The compiled worker step from the anchor to cycle 0 was 5.16 MiB with TF32 1
(19.41 in the first run) but 13.61 MiB with TF32 0 (14.23). Warming on a worker
therefore does not account for that step. Its size varies between runs and this
experiment does not explain it. The limits of the first execution still apply.

Raw archive:
`~/jmlx-evidence-archive/phase9-1/wp1-compile-reload-pr167-review-2026-12-30`.
Report SHA-256:
`3ae4d355984049eba62fde4c1930cb7d2c459a4dde6e10ec1018617a87a6af07`.
Prelaunch free memory was 60%; post-worker readings were 59–61%. Reservation
`a9ab1b916a2a4a5d8099a96ba8a2d394` finalized at
25.9796478749995 seconds in `shared_other`, with
0 open reservations at inspection. Ledger SHA-256:
`e42a75adf51986c3cdb23af74382118da57023689fc765d6a60462035ad20b88`.
