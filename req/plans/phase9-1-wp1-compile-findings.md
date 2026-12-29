# WP1 shaped compile trace lifecycle

## Procedure

The next finite WP1 slice is `async_probe.py --suite compile-lifecycle`.
It runs eight fresh JVMs: unary, binary, throwing callback and Java null-validation
cases in both TF32 modes, 64 repetitions each. It retains the existing soft
300-second `shared_other` reservation, 30-second per-worker timeout,
50% pre-launch and 40% post-worker memory floors, process-group cleanup,
clean-producer/source/compiled-byte identities and absent-only
`MLX_DISABLE_COMPILE` gate. This is an opt-in probe, outside ordinary tests.

Each repetition creates a new shaped compiled closure and frees the source
C closure before apply. Unary `x + x` and binary `x + y` use four-element
float32 inputs, two same-shape calls with different exact values, and require
one callback invocation. The second output is evaluated after both closures
and the upcall arena have closed. The callback copies input array references
into a temporary scope and transfers its output through the native vector
before that scope closes. The apply result copies a reference out before
freeing the temporary input/output vectors. Explicit close is repeated.

Failure cases allocate a traced intermediate before throwing a sentinel
exception or rejecting a null output in Java (`compile-invalid`).
Both cases inject Java exceptions before writing native outputs; neither
returns status 0 with an invalid native output vector. No Java throwable crosses
the upcall:
the callback returns status 1 and the caller recovers the original exception
object with the native `MLXException` suppressed. Each repetition then closes
the failed wrapper and successfully evaluates a new independent compiled unary
request. Schema 15 records iteration, caller and callback Java thread IDs,
callback count and recovered failure count. Rows print only after all numerical,
cleanup and follow-up checks pass; those checks are program assertions rather
than separately measured report fields.

Build with `./gradlew :jmlx-core:writePhase91ProbeClasspath`, then use the
[existing launcher procedure](phase9-1-wp1-async-findings.md#reproduction-and-accounting)
with `--suite compile-lifecycle` and a new durable external output directory.
Source, Java executable and complete classpath bytes are rechecked before
every worker. The shared offline verifier accepts schema 15 only for these
four cases and requires exact stdout/report agreement.
The launcher reuses the standalone verifier's compile parser and case list,
checking its pinned SHA-256 and executing those same bytes on compile use.
Unrelated suites do not load or check this verifier. This keeps the imported parser
bound to the recorded launcher source without changing historical schema 15
file sets. An offline parity check covers the Java case list.

## Source review

The retained mlx-c `compile.cpp` passes a copy of the source `std::function`
to public `mlx::core::compile`. The C closure's capturing lambda in
`closure.cpp` owns the upcall pointer; its input/output vector wrappers are
freed on callback success and nonzero-status failure. The Java arena must
therefore outlive the compiled closure even after freeing the source C handle.
The public C++ compile overload's capturing-callable path wraps the function
in a `shared_ptr` whose deleter erases its function key from the compile cache
before deleting the function. This source behavior motivates the lifecycle
probe; it does not measure a general native-memory plateau. No
`mlx_detail_compile*` API or global mode toggle is used.

## Qualification limits

The finite run below passed. This slice does not qualify a production
`MLXCompile` facade. It does not cover Cleaner cleanup, injected native
allocation failures, invalid native outputs (empty/wrong-count vectors or empty
array handles returned with status 0), partial native construction failures,
shaped versus shapeless specialization, dtype/rank/stride changes, constants, global modes,
model reload or cache-memory plateaus. One observed trace and cache reuse do
not prove Metal fusion or a performance benefit. Async pipeline request-state
and commit-on-success cache handling remain separate open gates.

## Initial attempt — 2026-12-28

The first bounded attempt from producer `091fb32c` stopped before tracing:
`mlx_closure_new()` intentionally returns a null-context placeholder, which
is populated by `mlx_compile`. The probe incorrectly rejected that placeholder
before compile. The check is moved after successful compilation. No passing
compile observations came from this attempt. Raw files remain at
`~/jmlx-evidence-archive/phase9-1/wp1-compile-lifecycle-2026-12-28`.
Reservation `d97eb013e44d44ec972b26e836875959` finalized at
0.20542216600006213 seconds in `shared_other`.

## Execution — 2026-12-28

The [digest-pinned eight-JVM bundle](evidence/phase9-1-wp1-async-compile-lifecycle-2026-12-28/README.md)
passed from clean producer `959eff8af77da4e857f5a8d114f06774057c3655`. All 512 observations recorded one
callback on the owner thread. Unary/binary cases passed two exact numerical
results, one trace across both same-shaped calls, and output evaluation after
compiled closure/stub cleanup. Throwing/Java null-validation cases preserved exception
identity with the native error suppressed, then discarded the failed wrapper.
Every repetition passed an independent fresh compiled unary request. The
recorded producer checked its value only; the revised probe additionally
requires one fresh callback on the owner thread. These stronger assertions
have not been applied retroactively to the recorded run.
Pre-launch and all eight post-worker memory readings were 56%; oMLX was
running on the shared host. This is not a quiet-host performance experiment
or a measurement of jmlx's share of host memory.

Reservation `deb1486f7aae48e9b9b509ada969b2b3` finalized at
2.2882898340030806 seconds in `shared_other`; the subsequent inspection
found zero open reservations. Ledger SHA-256 at inspection:
`ceb58dc63978001deda98825efd572ad58109f692080496c46b1bab30ba791d4`. All 131 offline probe tests,
31 historical bundles under normal and optimized Python, and core checks
(including both precision tasks) passed before the corrected native run.
The qualification limits above remain open; the next slice must address
Cleaner/partial-construction behavior or specialization before a production
compile contract can be proposed.

The first successful raw run (`wp1-compile-lifecycle-rerun1-2026-12-28`)
was followed by stricter checks requiring the injected exception's exact type
and message, so unrelated callback failures cannot satisfy the negative cases.
The final committed evidence comes from that strengthened producer; the
first raw success remains archived separately.

## Review validation — 2026-12-29

The revised probe ran natively from clean producer
`0e66041e2c9ce0d8fe46a05c7a89d9c164725d79`: eight JVMs and 512 observations
passed across both TF32 modes, including the fresh callback count/thread checks,
cleared exception state and reordered source-handle release. The durable raw
archive is `~/jmlx-evidence-archive/phase9-1/wp1-compile-pr162-review-2026-12-29`;
this validation does not replace the historical committed evidence bundle.
Reservation `65488f53258b4e709ac90510a6188305` finalized at
2.229601541999955 seconds in `shared_other`. The report records status `passed`.
Raw report SHA-256: `c0a9f0731df310768e6d4d0a5099c2c88e4c300a264423c6ccbff767cbce0da5`.

The lazy-verifier launcher then passed the same eight JVMs and 512 observations
from clean producer `82663c0567e48367d46313e0269cd31b25feacb3`. Raw archive:
`~/jmlx-evidence-archive/phase9-1/wp1-compile-pr162-lazy-verifier-2026-12-29`.
Reservation `7aa84f3423eb42e39237074b63736501` finalized at
3.0507903329998953 seconds in `shared_other`, with report status `passed`.
Raw report SHA-256: `3e4fccf3e9b47a71aae6b0388a94bdabdc6906bb2497a947d90efcbcbd83ec14`.

## Next bounded slice

The [specialization procedure](phase9-1-wp1-compile-specialization-findings.md)
extends this probe with shaped/shapeless size changes, dtype/rank boundaries,
transpose/slice views and immutable captured-scalar isolation. It remains a
separate finite qualification slice; Cleaner and partial-construction behavior
are still open.

## Cleanup follow-up

The [bounded cleanup procedure](phase9-1-wp1-compile-cleanup-findings.md) adds
traced/untraced Cleaner cleanup, an explicit-close control and six Java-injected
construction checkpoints. Its final eight-JVM run passed 1,152 observations.
Actual native allocation and free errors, invalid native outputs, global modes and memory plateaus remain
separate open gates.
