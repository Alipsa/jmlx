# Phase 9.1 WP1: initial async ownership probes

Initial execution completed 2026-12-15. This is the first WP1 slice, not completed WP1
qualification or approval of the proposed production `MLX.asyncEval` API.

## Executed result

All eight fresh GPU JVMs passed: four cases × two precision modes × 64
repetitions, with a separate valid request checked after each repetition.
The [committed evidence](evidence/phase9-1-wp1-async-2026-12-15/README.md)
records clean producer commit `51a519a5c8cc6729ccbef2b8d87f9d8b07a7c8e9`,
Java 25.0.5+11-LTS, macOS/arm64 identity and native/source hashes.
Pre-launch and all eight post-worker free-memory readings were 96%.
Reservation `408f910af0cc4385ab06c9a8dc7a8a79` reserved 300 s and finalized
1.6759653749977588 s in `shared_other`; no reservation remained open.
These are positive initial ownership observations, not proof of arbitrary
in-flight lifetime safety or completion of WP1.

The original run pins source/native files and classpath text, but not the
compiled Java bytes. That historical limitation is retained; new digests must
not be retroactively attributed to its executed classes. The corrected runner
records the probe class digest, directory content digests (including resources) and each
classpath JAR digest, and checks for changes before each worker. These identify
executable bytes; they do not prove that stale classes correspond to HEAD.
Build from the clean checkout before running, as described below.

The [separate executable-pinned rerun](evidence/phase9-1-wp1-async-rerun1-2026-12-15/README.md)
passed the same eight cases from clean producer
`9f7de97e7e9057beb053142315768711c45401fe`, after rebuilding the classpath.
It records the probe class and all 17 classpath entries (including core/FFI
main JARs), all ten source/native digests, and 96% memory readings throughout.
Its 300 s reservation finalized 1.5443856670026435 s in `shared_other`, with no
open reservations at inspection. The original run's missing compiled-byte
identity is not retroactively repaired. Together these runs charge
3.2203510420004023 s; use the current ledger for future budget decisions.

The [schema-2 overlap run](evidence/phase9-1-wp1-async-overlap-2026-12-16/README.md)
completed on 2026-12-16 from clean merged producer
`753b25e3cef2f17ec136d4609b51549d1ad8798d`, after rebuilding the classpath.
All eight GPU JVMs passed. In both TF32 modes, each inputs/output/parent case
observed an unavailable output immediately before close in 64/64 repetitions:
384/384 pending-at-close observations across the six cases. The vector case
has no availability observation. Completion can still race the close; these
counts strengthen the overlap evidence without proving release-before-completion
for every repetition or arbitrary graph/resource lifetime safety.

This run records the new environment, Java executable and complete classpath
file identities, and requires pending counts matching stdout. All nine memory
readings were 95%. Its soft 300 s reservation finalized 2.342147125000338 s in
`shared_other`, with zero open reservations at receipt inspection. The three
ownership runs together charge 5.5624981670007403 s; use the current ledger for
future budget decisions. In the two historical schema-1 reports, only the
hostname was normalized to `<operator-host>`. Their results and
`producer_sha256` values are unchanged; their README normalization notes,
committed report/index digests and findings anchors were refreshed.

The opt-in `Phase91AsyncProbe` uses package-private vector construction and raw
FFM calls in test sources. It adds no production facade. Four cases run in
separate JVMs in each precision mode, with 64 repetitions each:

| Case | Release after enqueue | Completion check |
| --- | --- | --- |
| vector | Temporary vector and its confined arena | Evaluate retained output; check every matrix element |
| inputs | Vector, then explicit input array handles | Evaluate retained output; check every matrix element |
| output | Vector, then explicit output handle | Synchronize retained owner-thread stream |
| parent | Vector, then parent scope cascading to child inputs/output | Synchronize retained owner-thread stream |

Every case then evaluates a separate valid matrix multiply. GC requests add
pressure but do not establish that a scope Cleaner ran. The output/parent cases
check completion and subsequent usability; they cannot read closed outputs.
Small operations may complete before handles close, so passing these runs alone
does not prove retention of all resources during arbitrary in-flight work. The
new run measures output unavailability just before close, with the race
limitation above; the earlier two runs did not measure it.

## Source review to accompany execution

The staged native pin is MLX 0.32.4 / mlx-c
`a26f2d584a14ec619ae8db9a09be03becd47598a`.
Local sources inspected:

- `native/scratch/mlx-c/mlx/c/vector.cpp`: `mlx_vector_array_new_data`
  copies each C handle's C++ array into a vector.
- `native/scratch/mlx-c/mlx/c/transforms.cpp`: `mlx_async_eval` passes
  that vector to `mlx::core::async_eval`; C++ exceptions are converted to
  the C error handler and a nonzero status.
- `native/scratch/mlx-release-audit/mlx/transforms.cpp`: `async_eval`
  accepts the vector by value; `eval_impl` moves outputs into a synchronizer,
  constructs the tape, attaches events and finalizes touched GPU streams.
- `native/scratch/mlx-release-audit/mlx/backend/metal/eval.cpp`: Metal
  evaluation retains input/sibling buffer references in completion handlers.
  This supports the ownership investigation but is not yet a complete audit
  of output buffers, all primitives or CPU/backend failure paths.
- `MLXScope` retains a thread's stream beyond individual scope close; this
  permits same-thread synchronization after the probe's scope has closed.

Source checkout provenance and hashes must accompany actual results; a scratch
directory name alone does not establish that its contents match the wheel.
The inspected mlx-c checkout was clean at the pin above; the clean MLX source
checkout was at tag `v0.32.4`, commit
`36969c094354086e15d2a327a9c50feb20b9cf11`. A matching release tag supports
source attribution, but does not prove a reproducible build of the wheel.

## Reproduction and accounting

Build without executing native probes:

```sh
./gradlew :jmlx-core:writePhase91ProbeClasspath
```

From a clean checkout, use the built Java 25 executable and a new durable
directory outside the checkout:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java /absolute/path/to/java25/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --output /absolute/path/to/new-evidence-directory
```

The runner reserves 300 s in the canonical ledger's `shared_other` bucket, uses
a soft 300 s launch deadline, runs eight fresh JVMs sequentially with 30 s
timeouts, retains stdout/stderr, and confirms process-group termination before
finalizing elapsed time. An unconfirmed termination retains the full
reservation. It refuses inherited `MLX_DISABLE_COMPILE`, including an empty
value, before native initialization. It records a ≥50% pre-launch memory reading
and checks the ≥40% floor after each completed worker; a breach stops further
workers and records `condition-breached` with any owner re-run decision pending.
No model download or comparison/default-enable measurement is involved. Late
signals are ignored during finalization, and a failed finish is retried once
using the budget journal's pending finish. Persistent write failure is recorded
as `finalization-unconfirmed` and requires inspection/recovery; it is not
reported as a successful refund. Failed/timed-out cases retain explicit
statuses, errors, finish times and an unknown exit code when none was observed.
All ten source/native identity files are required before reserving budget and
rechecked before each worker, along with classpath files and the Java
executable. Deadline checks run before each case and again after identity
observations and immediately before process creation. Hashing, host
observations, process cleanup and finalization can exceed the reservation; the
ledger charges actual elapsed time even above 300 s. This is a soft reservation,
not a hard wall-clock limit. Schemas 2–4 record the filtered
inherited JVM/MLX/dyld environment, precision overrides and Java executable
digest. Before recording, the runner rejects filtered variable names containing
`TOKEN`, `SECRET`, `PASSWORD` or `KEY` (case-insensitive). It also rejects
values containing `password=`, `secret=`, `token=` or `key=` (allowing
whitespace before `=`), or a word-boundary `hf_` prefix followed by at least 20
alphanumeric characters, case-insensitively. Ordinary paths such as
`/data/hf_cache` are accepted. Diagnostics include no environment values, and
the verifier applies the same checks. This screening detects these recognizable
patterns, not every possible credential format. The historical schema-1 reports
lack those identities; neither their environments nor their JVM bytes are
retroactively verified. A failed post-worker memory observation records a
host-observation-error, preserves the worker exit code and stops further
launches.

The inputs case tests async-specific input-data retention after enqueue. Before
evaluation, an output graph owns its input arrays through `ArrayDesc`. During
`eval_impl`, however, `mlx/transforms.cpp` marks the output evaluated and calls
`arr.detach()` for non-tracers; `mlx/array.cpp` clears its input vector. Metal
evaluation first captures input `data_shared_ptr()` references in `buffers`,
then retains them in the command-buffer completion lambda (or completed handler)
in `mlx/backend/metal/eval.cpp`. After `mlx_async_eval` returns and the explicit
input handles close, this command-buffer retention keeps input data alive for
pending work; the retained output graph no longer owns those input arrays.

New inputs/output/parent probes observe `!isAvailable(output)` immediately
before closing the respective handles, using `_mlx_array_is_available`. This
mlx-c function is explicitly internal ("use at your own risk") and used only by
the test probe. Each case prints a pending/total count, which the runner records
as `pending_at_close`; schemas 2–4 require valid counts
that agree with stdout and the requested repetitions. This is a point-in-time
observation; completion may race the subsequent close. The vector case does not
report this observation. The two earlier schema-1 runs did not collect it and
cannot establish how many closes overlapped execution. The repetition count is
supplied by the runner to the JVM.

## Selectable graph workloads

The runner now accepts `--workload` with one workload per eight-JVM run.
The default `MATMUL_128` retains the original all-ones 128×128 graph.
Each new workload uses float32 left rows valued `row % 7 + 1` and right
columns valued `column % 5 + 1`. The exact matmul result at `(row, column)`
is `size * (row % 7 + 1) * (column % 5 + 1)`. These small integer products
are exactly representable in float32 and in the inputs to TF32 multiplication.

| Workload | Size | Graph |
| --- | --- | --- |
| `MATMUL_128` | 128×128 | Original all-ones matmul; expected value 128 |
| `MATMUL_16` | 16×16 | Patterned matmul |
| `MATMUL_512` | 512×512 | Patterned matmul |
| `TRANSPOSED_128` | 128×128 | Patterned right operand built transposed, then viewed through transpose |
| `FANOUT_128` | 128×128 | Patterned matmul feeding both edges of an add; expected result doubled |

`FANOUT_128` retains its executed workload identifier. It computes `add(C, C)`:
two edges from one matmul into a single Add consumer, not separate consumer
nodes. It does not test an intermediate outliving one consumer while another
still needs it; that lifetime pattern remains unqualified.

The inputs-close case releases every explicit input/view/intermediate handle
before reading the retained output, including the matmul in the
duplicated-operand case. The output-close case retains its inputs until stream
synchronization; the parent-close case cascades to every graph handle before
synchronization. Vector and inputs cases check every output element. Output and
parent cases check synchronization and the separate follow-up request, since the
closed output cannot be read. Every repetition still checks that original
follow-up request independently of the selected workload.

For example, after rebuilding from a clean checkout:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java /absolute/path/to/java25/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --workload TRANSPOSED_128 \
  --output /absolute/path/to/new-evidence-directory
```

Each ownership-suite invocation retains the soft 300 s reservation, eight
fresh JVMs, 30 s worker bounds and 64 repetitions per case. There is no
automatic workload sweep or retry. New reports use schema 4 and require a
workload identity; the runner and shared verifier bind it to the JVM property
and exactly one stdout workload marker per case. Both also require the printed
matrix size to match the workload; a mismatch stops the runner before the next
JVM and finalizes an incomplete report. Historical schema-1/2 reports retain
their original format, including the schema-2 varied-graph runs recorded below.
Schemas 3–4 reject a missing workload even when every command also omits its
workload property. The property and workloads are probe-only and add no
production API.

## Varied graph execution — 2026-12-16

The five selectable workloads each passed all eight fresh GPU JVMs from clean
feature-branch producer `d48fb6a2d8cb488969e5df5676c8784464ff5f5b`, rebuilt
with `:jmlx-core:writePhase91ProbeClasspath`: 40 JVMs and 2,560 repetitions.
Of 1,920 pre-close availability observations, 1,918 were pending. In TF32=1,
`MATMUL_512` parent and `FANOUT_128` output each observed 63/64 pending;
every other inputs/output/parent case observed 64/64 in both modes. The vector
case does not measure availability. Both already-complete observations are
preserved; passing is not conditional on every repetition being pending.
Completion can still race every subsequent close.

All 45 memory readings were 95%. The five soft 300 s reservations finalized
13.041699666002387 s total in `shared_other`; the post-run
ledger inspection found zero open reservations. Raw outputs remain in the
operator-local archive. Each linked bundle includes the workload-bound command,
stdout, executable/source/native identities, original/committed digests and a
derived receipt; its index is anchored below.

- [MATMUL_128](evidence/phase9-1-wp1-async-varied-matmul-128-2026-12-16/README.md): 2.5489705830004823 s.
- [MATMUL_16](evidence/phase9-1-wp1-async-varied-matmul-16-2026-12-16/README.md): 2.787937957997201 s.
- [MATMUL_512](evidence/phase9-1-wp1-async-varied-matmul-512-2026-12-16/README.md): 2.7335906670014083 s.
- [TRANSPOSED_128](evidence/phase9-1-wp1-async-varied-transposed-128-2026-12-16/README.md): 2.5516943750008068 s.
- [FANOUT_128](evidence/phase9-1-wp1-async-varied-fanout-128-2026-12-16/README.md): 2.4195060830024886 s.

These are finite ownership observations for three matrix sizes, a transposed
operand and duplicated edges into one Add consumer. They do not prove arbitrary
graph/resource lifetime safety, Cleaner execution, stream affinity, delayed
failure recovery, compile behavior or pipeline safety, and do not qualify the
production API.

## Cleaner observation procedure

`--suite ownership` remains the default eight-JVM run. The separate
`--suite cleaner` runs one fresh JVM per precision mode, 64 repetitions each,
using `MATMUL_128` only. Both suites retain the soft 300 s reservation,
30 s worker timeout, compile-environment rejection and memory gates. The
Cleaner worker also shares one 20 s polling deadline across its repetitions,
after warmup. Timeout or missing collection/reclamation evidence fails the
case and stops the suite; it is not reported as a skip or retried.

Each Cleaner repetition allocates a 1,000,000-element float32 witness in the
same root scope as the 128×128 matmul, submits async work, samples active
native memory and output availability, then drops the scope/array wrappers.
`Reference.reachabilityFence` keeps the scope alive through submission and
measurement. A helper frame returns only a weak reference, the owner-thread
stream handle and scalar observations; no scope is explicitly closed on the
success path and no extra Cleaner registration is installed.

The native active-memory counter must rise at least 4,000,000 bytes above the
per-repetition baseline. The probe requests GC and polls until the weak
reference is cleared AND active memory returns within 16,384 bytes of that
baseline. The unqueued witness remains owned by the scope's native handle;
GPU completion alone cannot release it. Requiring its substantial memory drop
therefore distinguishes the real cleanup action from mere referent clearing.
After both observations, the owner thread synchronizes its retained stream
and checks every element of a separate valid matmul. Raw per-repetition
markers and report records preserve the baseline, before-drop and after-GC
memory counts, collection-assertion outcome and pending-before-drop flag.
`scope_collected: true` (the literal `1` in each marker) records that the
probe's weak-reference-clearing assertion passed. It is not a separate
observation at print time; a failed assertion throws before any success marker.
The runner and independent verifier require all 64 records to agree. Pending
markers are accepted only in inputs/output/parent cases; a stray marker in a
vector or Cleaner case stops the runner after that JVM and finalizes an
incomplete report. The runner-side stray-marker stop was added after producer
`efa7cdad`; the recorded bundles were checked for stray markers by the verifier
only.

Source inspection accompanies execution: `MLXScope` registers
`holder::closeAll` with the JVM Cleaner; the static holder captures no scope,
frees native array handles and closes its shared arena. The witness is
retained in that holder until cleanup. mlx-c's `array.cpp` delegates
`mlx_array_free` to `private/array.h`, whose helper deletes the C++ array
object. These source facts do not prove every destructor/backend path safe
on the Cleaner thread. Schemas 1–3 keep their original identity file sets;
schema 4 additionally pins `MLXScope.java`, `NativeMemoryProbe.java`, mlx-c's
`array.cpp` and `private/array.h` (14 files total). Tracked Java source digests
are checked against the recorded producer when Git history is available.

New schema-4 reports require `probe_suite` and workload identity. The verifier
accepts exactly eight ownership cases or two Cleaner cases and still checks
Java/classpath/workload/size identities. Historical schemas 1–3 and their
recorded results are unchanged.

After building the probe classpath from a clean checkout:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java /absolute/path/to/java25/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner \
  --output /absolute/path/to/new-evidence-directory
```

This can establish actual Cleaner-driven native-memory reclamation after
async submission for this finite graph. It cannot establish that cleanup
ran while GPU work was still pending: completion may precede the GC/cleanup
action even when the pre-drop availability check was pending. It also cannot
prove that every native handle was released, general Cleaner thread safety,
child/parent cascade behavior during pending work, or other graph/backend
lifetimes. Those limitations remain part of WP1 qualification.

This producer records neither elapsed time from dropping references to
reclamation nor GC/sleep poll counts. The loop requests GC and sleeps 10 ms
before re-reading memory, so the existing records cannot establish cleanup
latency or its relation to GPU duration. The timing follow-up below adds
monotonic elapsed nanoseconds and poll counts using a new producer/run, with
matching runner/verifier checks. The original records remain unchanged; timing
values must not be inferred from the sleep interval or retrofitted into them.

## Cleaner execution — 2026-12-16

The Cleaner suite passed in two fresh GPU JVMs from clean feature-branch
producer `efa7cdad12d761a625a4630dff38d1c2cecdea60`. Both TF32 modes observed
64/64 scope collections and native active-memory reclamations after async
submission. All 128 pre-drop availability checks were pending. Every baseline
and after-cleanup active-memory reading was 0 bytes; before-drop readings were
4,210,696 bytes in TF32=1 and 4,341,768 bytes in TF32=0. The independent
follow-up matmul succeeded after every observation and owner-thread completion.

The separate default ownership control passed all eight JVMs and 512
repetitions from the same producer. Inputs/output/parent each reported 64/64
pending-at-close in both modes. The control demonstrates the ownership suite
still runs under schema 4; it does not observe Cleaner execution.

All 12 host memory readings across the two suites were 95%. The Cleaner suite
charged 2.90942725000059 s and the ownership control
2.231386790997931 s, totaling 5.140814040998521 s in
`shared_other`; the post-run ledger inspection found zero open reservations.
The normalized, digest-pinned evidence preserves every per-repetition counter
and original producer digest, with derived budget receipts and anchors below:

- [Cleaner observations](evidence/phase9-1-wp1-async-cleaner-2026-12-16/README.md).
- [Ownership control](evidence/phase9-1-wp1-async-cleaner-control-2026-12-16/README.md).

These runs establish observed backstop reclamation after submission for this
finite graph, not cleanup while GPU work is pending or general thread safety.
The timing and lifetime limitations in the procedure above remain in force.
No production async API is qualified by this slice.

## Cleaner detection timing procedure

The timing producer extends the Cleaner marker and per-repetition records with
`elapsed_nanos` and `polls`, under schema 5. Existing schema-4 records remain
unchanged. A `System.nanoTime()` interval starts immediately after the helper
returns without strong scope/array references and ends after the polling loop,
before owner-thread synchronization and the independent follow-up matmul.
Each completed `System.gc()`, 10 ms sleep and memory read counts as one poll.
Zero polls is valid if collection and the memory drop already pass at the
first check. Runner and verifier require positive integer elapsed nanoseconds,
nonnegative integer polls, at least 10 ms per completed poll, and exact stdout
agreement. Plausibility limits cap elapsed time at 21 s (the 20 s deadline
plus 1 s GC/scheduling slack), polls at 2,000, and zero-poll intervals at 100 ms.
The lower bound assumes the pinned HotSpot JDK 25 completes each sleep only
after 10 ms; the sleep API itself does not guarantee this. Long JVM pauses can
exceed the plausibility caps. Malformed records stop the runner before the next worker.

This is detection delay after helper return, including checks, GC and sleeps.
The scope can become unreachable before the helper returns, and reclamation
can occur before the first read or between polls. These values do not measure
Cleaner action duration, exact time from last strong reference to reclamation,
or whether cleanup preceded GPU completion. The finite graph and lifetime
limitations above continue to apply.

## Cleaner timing execution — 2026-12-16

Clean producer `ff00f9312385c417dc370fc1dfcb5f462f497216` passed the two-JVM
Cleaner suite and eight-JVM ownership control under schema 5. Both precision
modes passed 64/64 collection assertions and native-memory-drop guards, with
all baseline/after-cleanup readings at zero. Every Cleaner repetition required
one poll and every pre-drop availability check was pending.

| TF32 | Detection minimum (ms) | Median (ms) | Maximum (ms) | Polls |
| --- | --- | --- | --- | --- |
| 1 | 12.523916 | 16.555479 | 19.472500 | 1 each |
| 0 | 14.909334 | 18.2649795 | 21.373875 | 1 each |

This records millisecond-scale detection intervals for this GC/sleep-driven
probe; it does not measure GPU duration, exact reclamation latency or cleanup
while work was pending. The 10 ms sleep is included in every observed interval.
The ownership control passed all 512 repetitions, with 64/64 pending-at-close
for inputs/output/parent in both modes. All 12 host memory readings were 96%.
Cleaner and control charged 2.9909045829990646 s and 2.206231250005658 s,
respectively (5.197135833004722 s total), with zero open reservations at
post-run inspection. Historical reports and their anchors remain unchanged.

- [Cleaner timing observations](evidence/phase9-1-wp1-async-cleaner-timing-2026-12-16/README.md).
- [Schema-5 ownership control](evidence/phase9-1-wp1-async-cleaner-timing-control-2026-12-16/README.md).

## Child and parent Cleaner procedure — 2026-12-17

The schema-6 `cleaner-scopes` suite adds four fresh, bounded GPU JVMs:
`cleaner-child` and `cleaner-tree` in both precision modes, with 64 repetitions
per case. It retains the reservation, worker timeout, memory gates, shared
20 s polling deadline per JVM and poll-cycle timing method above.

- `cleaner-child` keeps the parent and its material 128×128 FLOAT32 input
  strongly reachable while dropping the child and all child arrays. The child
  holds an unqueued 4 MB witness and submits the original async matmul. After
  the child's weak reference clears and native active memory returns within
  16,384 bytes of baseline, the probe checks that the parent's 65,536-byte input
  allocation remains visible and uses that original input for an exact matmul.
  The parent is explicitly closed only after the observation is recorded.
- `cleaner-tree` drops a root and its child together. Each scope owns an
  independent unqueued 4 MB witness, and the child submits the async matmul.
  Both weak references must clear and active memory must return within
  16,384 bytes of baseline; the before-drop reading must include at least 8 MB
  above baseline. Neither scope is explicitly closed on the success path.

Both cases synchronize on the owner thread and run a separate valid request
before printing success. Detection timing ends before the parent check,
synchronization and follow-up. Schema 6 adds `collected_scopes` (1 or 2) and
`parent_verified` (true only for the child case) to these cases' observation
records and stdout; the runner and verifier check the exact field set, memory
bounds, case identities and marker agreement. Historical schemas and evidence
keep their original contracts; the new suite is rejected under schemas 4/5.
The old ownership and root-Cleaner suites remain available under schema 6.

Source inspection: a parent's `Holder.children` set retains child holders,
not child scopes. This permits child-scope collection while its parent stays
reachable. A child scope itself strongly retains its parent via the `parent`
field, so a reachable child prevents parent collection. The parent's
`Holder.closeAll()` cascades to children before freeing its own handles;
child cleanup and later parent cleanup can also encounter the same holder,
whose closed guard makes subsequent cleanup a no-op. The source/native identity
set still pins these implementations and mlx-c's array deletion helpers.

In the schema-6/7 producers, the Cleaner calls only `Holder.closeAll()`, which
has no parent reference and
cannot remove the closed holder from the live parent's `children` set. Only
explicit `MLXScope.close()` removes it. Repeatedly abandoning children under
one long-lived parent therefore retains closed holders (including their
closed arenas and empty sets) and can grow Java heap without bound even when
native memory is reclaimed. This probe creates and closes a fresh parent per
repetition, so it cannot detect that accumulation. A later probe should keep
one parent across repetitions and inspect its child count through a test hook;
production cleanup changes and lock-order analysis remain separate work.

The tree case observes eventual reclamation, not which Cleaner action ran
first, whether the parent's cascade freed the child, or coverage of all
possible races. Neither case establishes cleanup while GPU work remains
pending or general backend thread safety. Finer timing remains future work.
No production API or WP1 completion is qualified by these probes.

Reproduce after building the classpath from a clean committed producer:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java /absolute/path/to/java25/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner-scopes \
  --output /absolute/path/to/new-evidence-directory
```

## Child and parent Cleaner execution — 2026-12-17

Clean producer `f0de773b31967041f9b57c1f23eb44019787515f` passed all four
new GPU JVMs under schema 6. Each case/precision passed all 64 repetitions:

| TF32 | Case | Baseline/after bytes | Before-drop bytes | Detection min/median/max (ms) |
| --- | --- | --- | --- | --- |
| 1 | `cleaner-child` | 65536 | 4276232 | 13.956000/16.565708/19.996542 |
| 1 | `cleaner-tree` | 0 | 8224776 | 14.172834/17.821875/20.476208 |
| 0 | `cleaner-child` | 65536 | 4407304 | 13.763875/18.263645/21.332584 |
| 0 | `cleaner-tree` | 0 | 8355848 | 15.041375/17.910750/20.831792 |

All 256 pre-drop availability checks were pending, and every observation
required one poll. The child's collection and 4 MB witness reclamation left
the live parent's allocation unchanged at 65,536 bytes and its original input
usable. The tree cases observed both weak references cleared and active
memory returned to zero after dropping both scopes, with an 8 MB witness
required above baseline before dropping references. These observations do
not identify which Cleaner action ran first or whether cleanup preceded GPU
completion; the procedure's limitations remain in force.

The eight-JVM ownership control passed all 512 repetitions, with 64/64
pending-at-close for inputs/output/parent in both modes. The two-JVM root
Cleaner control passed all 128 observations with zero baseline/after readings
and one poll each. All 17 memory readings across the three suites were 95–96%.
Charges in `shared_other` were 6.2667638750001515 s (new cases),
2.2244868749999114 s (ownership control), and
2.945173625000052 s (root-Cleaner control), totaling
11.436424375000115 s. Post-run ledger inspection found zero open reservations.
Historical evidence remains unchanged.

- [Child and parent observations](evidence/phase9-1-wp1-async-cleaner-scopes-2026-12-17/README.md).
- [Schema-6 ownership control](evidence/phase9-1-wp1-async-cleaner-scopes-control-2026-12-17/README.md).
- [Schema-6 root-Cleaner control](evidence/phase9-1-wp1-async-cleaner-scopes-root-control-2026-12-17/README.md).

## Parent allocation delta procedure — 2026-12-17

Schema 6's `baseline >= 65536` check does not prove that the baseline contains
the parent's input: unrelated live allocations could satisfy it. The recorded
schema-6 child baselines are exactly 65,536 bytes and the other cases have zero
baselines, consistent with the intended allocation, but that is not an enforced
allocation delta. Historical reports and indexes retain their original bytes.

Schema 7 adds `pre_parent_bytes` only to `cleaner-child`. The owner thread reads
active memory immediately before allocating the material parent input, then
records the baseline before creating the child. Java, runner and verifier
require `baseline_bytes - pre_parent_bytes >= 65536`; the verifier requires a
nonnegative integer and exact stdout agreement. The after-cleanup reading must
still lie within 16,384 bytes of baseline, and the original parent input must
still produce an exact matmul result. A high unrelated baseline without a
parent allocation increase is rejected. This is aggregate active-memory
accounting, not per-allocation attribution or a Java-heap retention check.

`collected_scopes` and `parent_verified` are case identity/assertion fields,
not separately measured counters. The former counts the weak references created
for the case, all of which must clear before success. The latter is true for
the child case because failed parent checks throw before any observation is
printed. The timing method and the limits on cascade-order conclusions are
unchanged. Closed child-holder accumulation under a long-lived parent remains
an open qualification issue.

## Parent allocation delta execution — 2026-12-17

Clean producer `ba1e2757b7800d36da26b0d86d381ad99c1b97ad` passed four
scope JVMs, eight ownership-control JVMs and two root-Cleaner-control JVMs
under schema 7. All 128 child observations measured pre-parent memory of
zero, a baseline rise to 65,536 bytes and after-cleanup memory of 65,536 bytes;
the original parent input remained usable. All 128 whole-tree observations
returned active memory to zero after both weak references cleared.

| TF32 | Case | Pending before drop | Detection min/median/max (ms) |
| --- | --- | --- | --- |
| 1 | `cleaner-child` | 63/64 | 13.356125/16.019604/20.021500 |
| 1 | `cleaner-tree` | 64/64 | 13.294375/18.245271/20.480917 |
| 0 | `cleaner-child` | 64/64 | 12.904458/17.901395/20.552916 |
| 0 | `cleaner-tree` | 64/64 | 14.818125/17.976354/20.060458 |

One TF32=1 child pre-drop check was already complete. All 256 scope
observations and 128 root-Cleaner controls required one poll. The latter
retained zero baseline/after memory and all-pending pre-drop checks. The
ownership control passed 512 repetitions with 64/64 pending-at-close for
inputs/output/parent in both modes. All 17 memory readings were 96%.

The scope suite charged 6.080572083000334 s, ownership control
2.2898902910001198 s, and root-Cleaner control
2.9022389159999875 s, totaling 11.272701290000441 s in
`shared_other`. All reservations finalized and post-run inspection found
zero open reservations. Earlier schema-6 reports and index pins are unchanged.
Timing remains one poll cycle, and these results do not resolve Java-heap
retention under a long-lived parent, cascade order or cleanup before GPU
completion.

- [Parent allocation delta observations](evidence/phase9-1-wp1-async-cleaner-parent-delta-2026-12-17/README.md).
- [Schema-7 ownership control](evidence/phase9-1-wp1-async-cleaner-parent-delta-control-2026-12-17/README.md).
- [Schema-7 root-Cleaner control](evidence/phase9-1-wp1-async-cleaner-parent-delta-root-control-2026-12-17/README.md).

## Retained-parent cleanup procedure — 2026-12-17

The next slice addresses the holder retention identified during PR 156 review.
The registered cleanup action is now created by a static factory that captures
only the child holder and its parent holder, never either scope. It runs the
child's `closeAll()` and only after that method releases its monitor removes
the child from the parent's set. Cascades still call `closeAll()` directly and
clear their own child sets. No parent monitor is acquired while holding a child
monitor, preserving the existing parent-before-child cascade lock order.
Explicit close and late cleanup remain idempotent. The constructor
attaches the holder before registering its Cleaner, preventing an immediately
eligible scope from cleaning before insertion. Registration failure closes the
holder and removes the attachment before propagating the original exception.

Package-private test hooks expose the registered child-holder count and the
actual `Cleaner.Cleanable` to same-package regression tests. The opt-in probe
uses a read-only adapter in test sources; no public runtime API is added.
Deterministic tests exercise repeated registered cleanup under one parent,
cleanup of descendants, and concurrent registered parent/child callbacks.
A mutation that omits detachment must fail the repeated-cleanup regression;
these callback tests do not depend on GC scheduling. They do not prove all
possible interleavings.

PR 157 review adds an ordinary `MLXScopeTest` GC regression that drops a child
while its parent stays open, waits for both collection and registered-action
detachment, and verifies the parent still supports native operations. The suite
is also required by the CI/release native execution inventory. Detachment runs
in `finally`, including constructor rollback, which suppresses cleanup failures
onto the original registration exception. Explicit close waits for holder cleanup
and delegates detachment to the registered action, avoiding a second parent-lock
acquisition. The action retains the parent holder until child cleanup; successful
parent cleanup has already released its native resources and emptied its sets.

This hardening is committed as `85e2cdbc`. Local `:jmlx-core:check` and formatting
checks passed, with all 28 `MLXScopeTest` tests passing, including the GC-driven
child-detachment test. Disabling detachment made that new GC regression fail as
expected. CI was still pending when this follow-up was recorded. The retained-parent
GPU suite had not been rerun on this code: `bf66b5e8` was the last GPU-probed producer
at that point. The merged-code follow-up below records subsequent GPU execution.

The schema-8 `cleaner-retention` suite runs two fresh GPU JVMs, one per TF32
mode. Each keeps one parent and its original material input alive across all
64 repetitions. Before each child is created the registered child-holder count
must be zero. The helper samples the count as one while the child is still
strongly reachable, alongside its before-drop memory and availability checks.
Polling then requires collection, the native witness drop, and zero remaining
child holders. This also waits for detachment if native cleanup finishes first.
The original parent input must produce an exact matmul result after each
observation; that verification output is explicitly closed before the next
repetition so it cannot accumulate native allocations in the retained parent.

The marker retains schema 7's collection, timing, parent allocation delta and
case assertion fields, adding measured `registered_children` and
`remaining_children` counts (required to be 1 and 0). Baseline and pre-parent
memory must remain constant across all repetitions within a worker. Schema 8
also pins the test adapter source, expanding the identity set to 15 files.
Historical schemas keep their original field/file sets and evidence bytes.

Worker/reservation deadlines, memory gates and poll-cycle timing stay unchanged.
The suite observes the real GC/Cleaner path and directly checks the collection
that retained closed holders; it does not measure total Java heap or establish
all backend destructor safety. Cleanup before GPU completion and general
async API qualification remain open.

## Retained-parent cleanup execution — 2026-12-17

Clean producer `57f3c706f6a6660c44e0b11d99a6b78ed92eec2d` passed the new two-JVM
retention suite and all 14 control JVMs under schema 8. Both retained-parent
workers recorded 64/64 holder registrations at one and remaining counts at
zero after real Cleaner cleanup, while keeping the same parent alive across
all repetitions. Pre-parent memory was zero and baseline/after memory remained
65,536 bytes throughout. Every original-parent input check and independent
follow-up request passed. All 128 pre-drop checks in the retention suite were
pending, and every observation took one poll.

The mutation check disabled callback detachment while retaining the other
cleanup work. `registeredCleanupDetachesChildrenFromALongLivedParent` then
failed on iteration 0 with expected child count 0, actual 1. Restoring the fix
passed all 27 scope tests, including repeated registered cleanup, descendant
cleanup and 64 concurrent parent/child callback pairs. The full core check
passed 453 ordinary tests (one additional test was skipped) and 42 strict
float32 tests. These finite callback races supplement the lock-order source
argument; they do not prove all interleavings.

| TF32 | Retained-parent detection min/median/max (ms) | Holders before/after |
| --- | --- | --- |
| 1 | 14.034625/15.894666/16.748250 | 1/0 each |
| 0 | 13.471250/16.193979/17.124666 | 1/0 each |

Scope-tree control passed 256 observations, ownership control passed 512
repetitions, and root-Cleaner control passed 128 observations. Scope pre-drop
checks were all pending; root-Cleaner TF32=1 had 63/64 pending and TF32=0 had
64/64. Every Cleaner observation took one poll. All 20 host memory readings
were 96%. Charges in `shared_other` were
2.8080462079960853 s (`cleaner-retention`),
5.637719708000077 s (`cleaner-scopes`),
2.2033093749996624 s (`ownership`),
2.72123845799797 s (`cleaner`),
totaling 13.370313748993794 s. All four reservations finalized and post-run
inspection found zero open reservations. Historical source/evidence pins stay
unchanged. This fixes normal Cleaner-path holder retention under a live parent;
general Cleaner/backend safety and cleanup before GPU completion remain open.

- [Retained-parent observations](evidence/phase9-1-wp1-async-cleaner-retention-2026-12-17/README.md).
- [Scope-tree control](evidence/phase9-1-wp1-async-cleaner-retention-scopes-control-2026-12-17/README.md).
- [Ownership control](evidence/phase9-1-wp1-async-cleaner-retention-ownership-control-2026-12-17/README.md).
- [Root-Cleaner control](evidence/phase9-1-wp1-async-cleaner-retention-root-control-2026-12-17/README.md).

## Retained-parent constructor GPU check — 2026-12-17

Clean producer `bf66b5e88c4cbee2376ec7097303b6a14b3c3631` adds constructor ordering
that attaches the child before registering its Cleaner and rolls back attachment
if registration fails. The full core check passed again. Both fresh GPU JVMs using the
retained-parent case passed 64/64 observations: each measured holder count 1 before
dropping references and 0 after cleanup, with constant pre-parent memory of
zero and baseline/after memory of 65,536 bytes. Original-parent matmul and
independent follow-up checks all passed. Every pre-drop check was pending
and every observation took one poll.

| TF32 | Pending before drop | Detection min/median/max (ms) | Holders before/after |
| --- | --- | --- | --- |
| 1 | 64/64 | 12.758042/18.281979/20.161000 | 1/0 each |
| 0 | 64/64 | 14.142375/18.914729/19.881334 | 1/0 each |

All 3 memory readings were 96%. The finalized reservation charged
3.1123332909992314 s in `shared_other`, with zero open reservations
at inspection. The earlier 16-JVM controls remain pinned to producer
`57f3c706`; this two-JVM run pins the constructor implementation at `bf66b5e8`,
the last GPU-probed producer at PR 157 review. It does not cover subsequent
cleanup hardening in `85e2cdbc`, whose validation status at that review is recorded
above. Broader race/backend and async qualification limits remain unchanged.

- [Pre-hardening constructor retained-parent evidence](evidence/phase9-1-wp1-async-cleaner-retention-final-2026-12-17/README.md).

## Retained-parent merged-code check — 2026-12-18

PR 157 passed Java and native CI ([run 50308000564](https://github.com/Alipsa/jmlx/actions/runs/50308000564))
and merged with a merge commit. Clean merged producer
`a9aa159eb906dec139d43319400b31cbb8d0147e` includes the `85e2cdbc` cleanup
hardening: detachment in `finally`, suppressed rollback errors, and explicit-close
detachment delegated to the registered action. After building its probe classpath,
the unchanged schema-8 retained-parent suite passed both fresh GPU JVMs and all
128 observations. This closes the merged-code retained-parent evidence gap;
earlier bundles remain pinned to their own producers.

Each JVM retained one parent and its original input across all 64 repetitions.
Every observation measured holders 1 before dropping the child and 0 after real
Cleaner cleanup, collected the child, reclaimed its 4 MB witness, and verified
the original parent input and a separate valid request. Pre-parent memory was
always zero; baseline and after-cleanup memory stayed at 65,536 bytes.

| TF32 | Pending before drop | Detection min/median/max (ms) | Holders before/after |
| --- | --- | --- | --- |
| 1 | 64/64 | 13.508292/16.658250/20.033500 | 1/0 each |
| 0 | 64/64 | 14.778208/17.832084/19.496917 | 1/0 each |

All three free-memory readings were 96%. The soft 300 s reservation finalized
3.116066332999708 s in `shared_other`. Inspection verified extension of the prior
trusted ledger head and zero open reservations. Every detection took one poll;
these timings include GC, sleep and checks. Passing this finite normal-path suite
does not verify exception paths, all races, or cleanup before GPU completion, and
does not establish general backend/Cleaner safety. Stream-affinity, delayed-failure,
compile and pipeline qualification remain open; no production API is qualified.

- [Merged-code retained-parent evidence](evidence/phase9-1-wp1-async-cleaner-retention-merged-2026-12-18/README.md).

## Stream-affinity procedure — 2026-12-18

The schema-9 `--suite streams` slice runs owner,
successive-worker, foreign-platform-thread and virtual-thread cases in eight
fresh GPU JVMs, one per case/TF32 combination. The existing soft 300 s
`shared_other` reservation, 30 s process timeout, 50% pre-launch memory gate and
40% in-run floor remain unchanged. Helper-thread joins share a 20 s deadline
per JVM; the external process bound also covers native calls. These probes are
never invoked by ordinary builds or `check`.

The main thread creates and evaluates on its stream before any worker starts.
The worker case runs 64 iterations on each of two successive platform threads,
creating scopes and arrays on each worker itself and returning only scalar
thread/stream observations. Each request creates a child, verifies inheritance
of its root stream, enqueues a 128×128 FLOAT32 ones matmul, synchronizes its
owner's explicit stream and checks all output elements exactly. The owner case
runs the same 64 requests on main. The workers are serialized; the existing
one-MLX-thread-at-a-time rule remains in force. Main performs another valid
request after both workers have exited.

In each of 64 foreign/virtual iterations, a separate thread attempts enqueue,
scope-based synchronization, `MLX.eval`, `newChild` and scope close against
main-owned Java objects. Each must throw the confinement error before exposing
native handles; virtual threads additionally must reject root-scope creation.
The owner then enqueues and checks the original graph and a separate valid
request. Recorded rejection counts are successful expected exceptions, not
inferred from a completion marker. This checks Java guard behavior, not raw
FFM calls made by an application that bypasses those guards.

Each stdout trace records main's Java thread ID/native stream index, then
iteration/worker, owner/submit/completion/access Java IDs, native stream index,
rejection count and accessing-thread kind. The report and verifier require
stable identities, distinct main/worker stream indices and distinct worker
thread IDs, consistent owner/submit/completion fields, and exact 5/6 rejection counts
from another platform/virtual thread. Completion means successful explicit
synchronization followed by exact host-value checks. The owner, submission and
completion Java IDs are read within one synchronous call chain and therefore
match by construction; their equality checks trace-format consistency and adds
no independent affinity evidence. It does not identify a
GPU execution thread or attest OS thread IDs. No cross-thread native-handle
transfer or simultaneous native evaluation is tested.

Source review accompanies execution. The clean mlx-c checkout remains at
`a26f2d584a14ec619ae8db9a09be03becd47598a` and the clean MLX `v0.32.4` checkout at
`36969c094354086e15d2a327a9c50feb20b9cf11`. `mlx/c/stream.cpp` exposes the native
stream index and converts synchronization exceptions through the C error
boundary. `mlx/stream.cpp` stores device defaults per thread and assigns each
new stream a unique index under a lock. Metal's `get_command_encoder` looks
in main's static table or a non-main thread's thread-local table, then the
explicit global table, and throws when a stream is absent. `MLXScope` creates
one stream per platform thread and rejects virtual roots and foreign access;
`MLXArray.handle`, operation helpers and `MLX.eval` enforce that scope guard
before native work. The probe's enqueue captures `output.handle()` before
building its temporary vector, and synchronization obtains `scope.stream()`
on the calling thread. Schema 9 pins all these sources (21 files total), in
addition to the Java executable and compiled classpath bytes. Matching source
tags support attribution but do not prove a reproducible wheel build.

The clean producer's execution is recorded below. Delayed-failure recovery,
concurrency, compile and pipeline qualification are separate gates; no
production API is added here.

## Stream-affinity execution — 2026-12-18

All eight stream-probe GPU JVMs and eight ownership-control JVMs passed from
clean feature-branch producer `e1a0ad6ee98b27ac0e5a2471f010c4d5854a8307`, after
building its classpath. This producer adds only opt-in probe, runner/verifier,
inventory and documentation changes; production Java sources and native pins
are unchanged. Schema 9 pins 21 source/native files and the complete compiled
classpath and Java executable. The ownership control keeps schema 8's original
15-file identity set and original case contracts.

| Case (per TF32 mode) | Observations | Expected guard rejections | Observed owner/stream |
| --- | --- | --- | --- |
| owner | 64 | 0 | main Java thread 3 / native stream 1 |
| successive workers | 128 | 0 | Java threads 35/36 / native streams 2/3 |
| foreign platform thread | 64 | 320 | main 3/1; another accessing thread |
| virtual thread | 64 | 384 | main 3/1; another accessing thread |

Both precision modes recorded those same JVM-local identities. In all 640
request observations, explicit synchronization succeeded, child/root stream
indices agreed, and all matmul elements matched exactly. The matching
owner/submit/completion Java IDs are a consequence of the synchronous call
chain, retained only for trace-format consistency. The two successive workers
had distinct thread and stream identities, and main's original stream remained
usable after they exited.
All 1,408 expected guard exceptions occurred on foreign platform or virtual
threads; each rejection group was followed by successful evaluation of the
owner's original graph and another valid request. No native handle was extracted
on a rejected thread. These are positive finite observations for the existing
serialized contract, not evidence permitting concurrent native callers.

The ownership control passed all 512 repetitions and independent follow-up
requests. Of 384 pre-close checks, 383 were pending; TF32=0's parent case had
63/64 pending and all other close-order cases had 64/64. Completion still races
close, so this does not establish reclamation before GPU completion.

All 18 free-memory readings were 95%. The two soft 300 s reservations finalized
2.157535958000153 s (streams) and 2.226882332999594 s (ownership control), totaling
4.384418290999747 s in `shared_other`. Each receipt inspection verified extension
of its trusted predecessor history head and zero open reservations. Local
`:jmlx-core:check`, formatting and API-inventory checks passed before execution;
109 runner/verifier tests cover the extended contracts, tampering and historical
evidence. The new bundles verify under normal Python and `python -O`.
PR 159 review adds negative tests against both parser copies and verifier
subprocess tests with consistently altered stdout/report fields, covering
thread-field consistency, rejection counts, thread kind and accessing-thread
identity in both Python modes. These add coverage without changing probe code
or the recorded GPU results. All 110 tests pass after the review fixes; scratch
mutations removing each of the three verifier consistency/guard checks now
fail the negative parser tests.

The traces observe Java caller boundaries and native stream indices, not OS
thread IDs, GPU execution threads or general native thread safety. The workers
never overlap native use. Delayed-error attribution/recovery, broader schedules,
compile lifecycle/specialization/global controls and pipeline state remain open.
No production async facade or default enablement is qualified by this run.

- [Stream-affinity observations](evidence/phase9-1-wp1-async-streams-2026-12-18/README.md).
- [Ownership control](evidence/phase9-1-wp1-async-streams-ownership-control-2026-12-18/README.md).

## Completion/failure procedure — 2026-12-18

The next bounded slice is `--suite failures`: four fresh JVMs, two cases in
both TF32 modes, 64 repetitions each. It uses no model, cache, production API,
custom native injection, oversized allocation or concurrent Java native callers.
The default device must remain GPU, but the delayed failure is deliberately a
**CPU scheduler** failure, not a Metal command-buffer failure.

Source review of the staged MLX v0.32.4 producer identifies a small real error:
`linalg.cpp::inv_impl` rejects nonsquare inputs at construction and otherwise
requires a CPU stream. `backend/cpu/inverse.cpp::general_inv` throws on LAPACK's
nonzero LU status inside a dispatched task. A zero 128×128 float32 matrix yields
singular-pivot error 1 without a large allocation. `scheduler.cpp::enqueue`
retains the first task error; `error.h::Error::check` throws and clears that
stored message. The per-array event may also retain an error. This is why the
probe discards the entire failed child scope after draining, never retries its
output and verifies a fresh graph on the same CPU stream.

`failure-input` builds a 2×3 inverse and requires the native square-matrix
construction error. `failure-async` builds a 128×128 singular inverse, invokes
`mlx_async_eval`, then explicitly synchronizes the CPU stream. It records
whether the failure was observed at enqueue or synchronization: scheduler
execution can race the enqueue epilogue. Every delayed-case JVM must have at
least one failure observed **after enqueue returned**; an enqueue-only run
cannot qualify completion-boundary evidence. After catching the first native
`MLXException`, a further synchronization drains the stream before scope close;
a secondary exception is suppressed onto the first. The primary native text
and named observing operation must survive in the record. Each iteration then
requires an exact 2×2 identity inverse on that same CPU stream and an exact
GPU matmul request in a fresh child of the still-open parent.

Schema 10 records iteration, the Java thread catching the exception, the actual
observing boundary, base64-encoded primary message and flags emitted only after
discard and both result checks. The flags are fixed `1 1` values marking that
the line was reached; checking them validates the trace format, not independent
discard or recovery observations. These identify the Java observation boundary,
not the native scheduler/upcall thread. The runner and offline verifier each
parse all observations; synthetic negative inputs exercise both copies and
verifier subprocesses under normal Python and `python -O`, including consistent
stdout/report tampering. Schema 10 adds CPU inversion, scheduler/error and
native error-handler sources to the existing stream provenance set (28 files).

The existing 300-second `shared_other` reservation, 30-second per-JVM timeout,
50% launch/40% in-run memory floors, full process-group cleanup, compiled-byte
pins and finalization rules apply. GPU command-buffer errors, arbitrary backend
failures, request/cache poisoning and a production drain/discard contract remain
unqualified even if this finite slice passes. Native execution is recorded
separately after a clean producer commit.

### Initial completion/failure attempt

Clean producer `15bd287efc1a679152ce31aea5bbec61f51d0ce6` stopped in the
first `failure-input` JVM at the CPU identity recovery assertion, before any
completed observation. The original check used `Arrays.equals(float[], float[])`,
which distinguishes signed zero. The revised check requires length four and
exact numeric equality to `[1, 0, 0, 1]` (no tolerance; NaN fails), and records
the first identity result so a retry can confirm the signed-zero explanation.
This failed attempt is not completion/recovery evidence. Raw report/stdout/stderr
and its receipt remain in the external archive directory
`phase9-1/wp1-async-completion-failure-2026-12-18`; they are not overwritten.
Reservation `f6ffd0f5afae45fa836210edc516d45c` finalized at
0.35487695800020447 seconds, zero open reservations, extending the previous
trusted head `cda5fb94628e723acf24af27320d40439c94005ed43eb5bb6a110b4b24d13230`
to `175c10684a5ce0874584e93e4dd7ec48a39fd5b0dab98b0a6257af748e3e1a36`.
The receipt's ledger SHA-256 is recorded with the final execution results.

### Completion/failure execution — 2026-12-18

The [four-JVM completion/failure evidence](evidence/phase9-1-wp1-async-completion-failure-2026-12-18/README.md)
passed from clean producer `7358156e9625128d76b6bdd770d500c1c8f215d1`.
Both precision modes observed 64 nonsquare-inverse errors at native construction
and 64 singular-inverse errors at CPU synchronization **after enqueue returned**.
All 256 iterations discarded the failed scope after draining, retained the
original native text, and passed exact fresh CPU inverse and GPU matmul checks.
The catching Java thread was 3 throughout; the native scheduler/upcall thread
was not instrumented. No failed output was retried or read. There is no request
cache to qualify; these results are limited to the recorded CPU failure path.
Metal command-buffer errors and a general production recovery contract remain open.

The retry's first exact CPU results were `[1.0, 0.0, -0.0, 1.0]` in all four
JVMs, confirming the initial assertion's signed-zero problem. Diagnostic material
from that initial attempt is retained in the evidence bundle as well as the raw
archive. The initial receipt ledger SHA-256 is
`191729545c7e2cab3e86645cee1dbca550e9c6f805e068720175b9cf7f822571`.
The successful receipt has ledger SHA-256
`9ace115a18572b5563de4664ef7c0c4628fc10917f3596b5877f3e5ab4401515`
and history head
`289d316a5e1a4a5c7d1b335d8ff78698958f8f770ac1accda47e5ee80ea9fda5`.
It extends the retained failed-attempt head. Retry reservation
`541c0b9a421842249d8625e472320769` charged 1.0969486249996407 seconds;
total including the failed attempt was 1.4518255829998452 seconds in `shared_other`.
Both inspections found zero open reservations. All five successful-run memory
readings were 59%, satisfying the existing gates; no quiet-host or performance
claim follows from this bounded correctness probe.

Local validation passed `:jmlx-core:check`, formatting and API inventory checks,
and all 114 offline probe tests. The new parser and consistent stdout/report
tampering tests also passed when launched under `python -O`. CI verifies this
bundle without native execution. The raw/native source changes stop at the
pinned clean producer; publication adds evidence, tests/CI wiring and docs. Offline parser hardening
after collection additionally distinguishes error code 1 from 10 and status 1
from other statuses; it does not change the Java/native producer or raw results.

## Metal failure procedure — 2026-12-28

The bounded slice is `--suite failures-metal`: four fresh JVMs, two cases in
both TF32 modes, 64 repetitions each. It uses no model, production API,
custom native injection, oversized allocation or concurrent Java native
callers. The default device remains GPU. The first published form used
schema 11; review found its retry path unrecorded and its cache check vacuous,
and later reviews narrowed schemas 12 and 13. The accepted slice is schema 14
below; the earlier bundles are historical and still verify.

A genuine Metal command-buffer *execution* error is not reproducible from
public mlx-c ops on this platform. Source review of the staged MLX v0.32.4
producer finds the error plumbing — `backend/metal/device.cpp::commit`
records `[METAL] Command buffer execution failed:` from the completion
handler into `CommandEncoder::error_`, poisons signaled events, and
`error.h::Error::check` throws and clears at `synchronize` — but no public op
deterministically fails a command buffer at execution: the gather kernels
(`kernels/indexing/gather.h`, `gather_front.h`) index without bounds checks,
yet an empirical check shows unmapped device reads on this host silently
return zeros (an `as_strided` view at a 2^40-element offset read `0.0`
through an add kernel without error, while offset 2 read the real value 6.0).
The reproducible delayed GPU-stream failure is therefore the cross-stream
event-poisoning path. Within one `async_eval`, `transforms.cpp` makes the GPU
op wait on the CPU inverse through a stream `Fence` (`needs_fence`), not
through the events attached to the outputs. `backend/metal/fence.cpp` backs
that fence with an `Event` (an `MTLSharedEvent`) only while
`MLX_METAL_FAST_SYNCH` is off, its default; with it on, a Metal 3 device on
macOS 15 or newer uses a spin buffer that carries no error. With the event
path, `scheduler.cpp::signal_event` poisons the fence event when the CPU stream
carries an error, the GPU command buffer that waited on it is poisoned with the
original cause when it completes, and the GPU-stream `mlx_synchronize` throws
on the calling Java thread. The runner and verifier reject
`MLX_METAL_FAST_SYNCH`.

Two ordering facts are load-bearing and recorded here for the still-open
production drain/discard contract. First, draining the GPU stream before any
CPU-stream operation is required: `Event::set_error` stores a pointer to the
CPU stream's `Error` object (`event.h`), so if anything clears the CPU error
(a CPU `synchronize` or main-thread enqueue) before the GPU command buffer
completes, the completion handler's `store_if_valid` reads a null message and
the GPU encoder is never poisoned; the failed output then stays unwritten
with no error raised. The probe always synchronizes the GPU stream first.
Second, recovery requires draining both streams: the GPU observe clears only
the encoder error, while the CPU stream keeps its own copy of the cause, so
the CPU drain must rethrow and clear it before the next enqueue; the probe
asserts exactly that (a clean GPU drain and a CPU drain rethrowing the same
cause) on every recorded iteration.

`failure-metal` builds a singular 128×128 float32 CPU-stream inverse and a
GPU-stream graph consuming it, enqueues the graph, and requires the failure at
the GPU-stream synchronize with the unmodified CPU cause retained. The whole
failed child scope is discarded without reading its outputs; fresh exact CPU
(2×2 identity inverse, with a length check) and GPU (128×128 ones matmul)
requests must then pass. `failure-cache` additionally retains a 128×128 ones
array in the parent scope, has the failing graph consume a value derived from
it (`committed + delta`, allocated in the failed step's scope), and requires
the retained array to read back as ones afterwards. This shows only that a
read-only retained input survives a poisoned step. No cache commit or
promotion is modelled, nothing could write the retained array while its Java
handle is alive, and no memory release is measured.

One enqueue race is structural: the CPU task can store its error before
`async_eval` has queued its final CPU signal, and that queueing call then
throws and clears the error. Such attempts are discarded and retried (at most
four per iteration), and only when the enqueue error is the inverse cause; any
other enqueue failure stops the JVM. The consuming graph includes a first-use steel gemm whose
compile on the calling thread makes the race likely on a fresh JVM's first
iteration. The verifier requires at least one retry somewhere in the four-JVM
suite, not in every JVM, because losing the race is likely rather than
certain.

A raced attempt's drain result is not evidence of recovery. The fence event's
poison is a pointer to the CPU stream's error object, which the enqueue throw
clears, possibly before the GPU buffer completes. The GPU drain then returns
clean although the inverse never wrote its output, and it could instead throw
if the buffer completed earlier. The probe therefore records the number of
raced attempts that drained dirty without asserting it. The output of a raced
attempt is never read.

Schema 14 records iteration, catching Java thread, attempt count (1-4),
boundary (`gpu` only), base64-encoded primary message, the measured GPU-drain
and CPU-drain results, the dirty raced-drain count and, for `failure-cache`,
the retained-input flag. The report's `failed_scope_discarded` and
`cpu_and_gpu_followups` fields are not measured values: a row is printed only
after both steps completed. Schema 13 added `backend/metal/fence.cpp` and
`utils.h` to the identity set (33 files). Schema 12 printed a constant in place
of the GPU-drain result. Schema 14 renames the report's retained-input field to
`retained_input_intact` and comes with the check on the raced enqueue cause. The existing 300-second `shared_other` reservation,
30-second per-JVM timeout, 50% launch/40% in-run memory floors, compiled-byte
pins and finalization rules apply. Command-buffer status errors from device
faults, arbitrary backend failures and a production drain/discard contract
remain unqualified even though this finite slice passes. Native execution is
recorded separately after a clean producer commit.

### Initial launcher attempt

The first launcher attempt from pre-amend producer `4e8df61` (unreachable
after the probe's retry structure was amended in) stopped at iteration 0 of
`tf32-1-failure-metal`: the cold JVM lost the enqueue race. No completed
observation existed. Its report, stdout and stderr remain in the external
archive directory
`wp1-async-metal-failure-initial-attempt-2026-12-28`; they are not committed
evidence. Reservation `9ef9f091fb81487298a006b19e65e186` finalized at
0.28140512499885517 seconds with zero open reservations.

### Metal failure execution — 2026-12-28 (schema 11, superseded)

The [first four-JVM slice](evidence/phase9-1-wp1-async-metal-failure-2026-12-28/README.md)
passed from clean producer `c7443fed5afedb8d39696f863bf293d24cbd6b79` with
256/256 `gpu`-observed rows in both TF32 modes, the unmodified CPU cause
retained, failed scopes discarded unread, exact fresh CPU/GPU follow-ups and
exact committed-state readbacks. Review found two limits in this slice: the
attempt count was not recorded, so whether this passing run exercised its retry
path is unrecorded; and the
`failure-cache` uncommitted update was built lazily but never enqueued or
consumed by the failing graph, so its committed-state check could not fail.
The slice remains valid evidence for the delayed GPU-stream observation, the
retained cause and the discarded-scope recovery, and is retained under its
original anchors. The retry claim rests on the schema-14 run below; the
cache-state contract claim is withdrawn. Reservation `a1fa7f6f0e2e4845abb858857c58aa23`
finalized at 1.1543971250030154 seconds; its receipt's ledger SHA-256 at
inspection is
`538cf4f1bf6e769c5bdbb65dbf2ba6b7401f003cb80d3d0ffb3129fb7e677473`.

### Metal failure execution — 2026-12-28 (schema 12)

The [review-hardened four-JVM evidence](evidence/phase9-1-wp1-async-metal-failure-rerun1-2026-12-28/README.md)
passed from clean producer `df2cd2778785bac8a7f345826959657e7862bdf0`. Every
JVM recorded iteration 0 with `attempts=2` — the gemm-compile race lost at
enqueue, the raced attempt discarded with both drains clean, and the retry
observing the delayed failure at the GPU-stream synchronize — and the
remaining 63 iterations with `attempts=1`; 256/256 rows are `gpu`-observed
with the unmodified `[Inverse::eval_cpu] LU factorization failed with error
code 1` cause and both drain assertions (`cpu_drain_rethrew` true on every
row). All 256 iterations discarded the failed child scope without reading its
outputs and passed the exact fresh CPU identity inverse (length-checked) and
GPU ones-matmul follow-ups; every `failure-cache` iteration read the
parent-retained committed state back as exactly ones after the failed graph
consumed and discarded the would-be update. The catching Java thread was
constant per JVM.

A later review narrowed what this run shows: its wait went through the fence's
event (not pinned by schema 12), its `failure-cache` check covers only a
read-only retained input, its GPU-drain flag was a constant, and the clean
drains of its raced attempts were a timing outcome. The schema-13 run below
replaces it.

Local validation passed `:jmlx-core:check`, formatting and API inventory
checks, and all offline probe tests including the schema-12 parser, suite and
verifier fixture tests plus a schema-11 historical regression (also under
`python -O`). The pre-launch memory reading was 91% and every post-worker
reading was 91%. Reservation `035d890e6e5941f7833343d789dbcbfc` finalized at
1.1900503330034553 seconds in `shared_other`; both inspections found zero open
reservations. The receipt's ledger SHA-256 at inspection is
`af0a396782e854a5467d1e81cac8237974588c9998efee1526ff8779c456e287`.

### Metal failure execution — 2026-12-28 (schema 13)

The [schema-13 four-JVM evidence](evidence/phase9-1-wp1-async-metal-failure-rerun2-2026-12-28/README.md)
passed from clean producer `24c62150e16c4abd0e44daeb5de0817b6db6a165`.
All 256 rows observed the retained cause at the GPU-stream synchronize with a
clean GPU drain and a rethrowing CPU drain. Each JVM retried once, on iteration
0, and no raced attempt drained dirty. `failure-cache` read its retained input
back as ones after every failed step. Pre-launch and post-worker memory
readings were 91%. Reservation `f1b9c7c9eca24100b6fe8fd4af09a508` charged
1.3056571249981062 seconds in `shared_other` with no open reservation;
the ledger SHA-256 at inspection was
`8f7e099802223bdcbb45d879f23ed569c77489488330cb31f51bb9524e68d8e8`.

### Metal failure execution — 2026-12-28 (schema 14)

The [current four-JVM evidence](evidence/phase9-1-wp1-async-metal-failure-rerun3-2026-12-28/README.md)
passed from clean producer `76b091dd98a51a3afe2e22d646fc4a7d5ada9ffe`.
All 256 rows observed the retained cause at the GPU-stream synchronize with a
clean GPU drain and a rethrowing CPU drain. Each JVM retried once, on iteration
0, after an enqueue error carrying the inverse cause, and no raced attempt
drained dirty. `failure-cache` read its retained input back as ones after every
failed step. Pre-launch memory was 92% and post-worker memory 92%.
Reservation `fcad3b7da320443f8b4bb1b0b97616ba` charged
1.237291165998613 seconds in `shared_other` with no open reservation;
the ledger SHA-256 at inspection was
`69f19260dd326309eb8149ae4076cc89612cd9c15af02315e070b0792f126de9`.

## Remaining WP1 work

The next bounded slice is the [shaped compile trace lifecycle procedure](phase9-1-wp1-compile-findings.md). The eight-JVM run passed from clean producer `959eff8a`; it does not qualify production compilation.

Further probes must extend the finite graph/overlap and Cleaner observations,
including additional cascade/race schedules, deeper scope trees and other
graph/backend lifetimes, extend the finite stream-affinity observations as the
production contract requires, and extend completion/failure recovery beyond
the finite CPU scheduler and cross-stream poisoning cases
to genuine Metal command-buffer status errors (not reproducible from public
ops on this platform), compile trace/callback lifetime and specialization/cache behavior,
global mode controls, and pipeline
request-state transitions. Production API/lifetime decisions and the WP1
amendment remain pending until the applicable evidence is complete and reviewed.

## Evidence integrity anchors

WP1 launcher phase9-1-wp1-async-completion-failure-2026-12-18/verify-evidence.py SHA-256: `de56b3b67a8de5933df4ccad11a4031fa498d819c61aaf9b9529dcd31b0b52e7`

phase9-1-wp1-async-completion-failure-2026-12-18/index.json SHA-256: `81597339fd229b7016a77ad18123303e108af1427ab48a4f5775b1623ba2f8a0`

WP1 launcher phase9-1-wp1-async-metal-failure-2026-12-28/verify-evidence.py SHA-256: `70aa6bc8173e23d33231f60da91d0e94e58d867ca1582b813412b9f2802a1483`

phase9-1-wp1-async-metal-failure-2026-12-28/index.json SHA-256: `add12c6f96f93015d8060a4eca85fba988710f6dad05d837a038d7d6226e87f9`

WP1 launcher phase9-1-wp1-async-metal-failure-rerun3-2026-12-28/verify-evidence.py SHA-256: `0c6e3b8b4b8c66292e11f15853cdc297984702c161eab52a99919e1bf1e2910a`

phase9-1-wp1-async-metal-failure-rerun3-2026-12-28/index.json SHA-256: `501533964c95d9cd32f104d2020b536dcca44c98c26ae14052417ce2f452e2cd`

WP1 launcher phase9-1-wp1-async-metal-failure-rerun2-2026-12-28/verify-evidence.py SHA-256: `91a1e7d94c3e32525b2e1f6957f9bde1bed43d364c254df1d0637865ab238d8a`

phase9-1-wp1-async-metal-failure-rerun2-2026-12-28/index.json SHA-256: `4e4d2e238d1e02cee5a592bbf8b953933a643e00a52c49cfe35af1c38e0c7d09`

WP1 launcher phase9-1-wp1-async-metal-failure-rerun1-2026-12-28/verify-evidence.py SHA-256: `e94cbf73d77a8cc622a4e99c749724629a1eb2ddfb79ce241075c35d48e6fd96`

phase9-1-wp1-async-metal-failure-rerun1-2026-12-28/index.json SHA-256: `c39d87d49a86c6766875f7336cacd180937fe7e54749a19e664bbdb0fa5a5f53`

WP1 launcher phase9-1-wp1-async-streams-2026-12-18/verify-evidence.py SHA-256: `456f82e08f55eb6a0bb8c1710aeed14be3d2a11eea581989fd5a785c2a999357`

phase9-1-wp1-async-streams-2026-12-18/index.json SHA-256: `298f1ea1c81f9331b28c3faf008937641e87c30891111e5fc6b0fd3a93217736`

WP1 launcher phase9-1-wp1-async-streams-ownership-control-2026-12-18/verify-evidence.py SHA-256: `456f82e08f55eb6a0bb8c1710aeed14be3d2a11eea581989fd5a785c2a999357`

phase9-1-wp1-async-streams-ownership-control-2026-12-18/index.json SHA-256: `e1ff6d288b773038874e7e955f6cb92580c88b3eaae059913ca22f5d828e6344`

WP1 launcher phase9-1-wp1-async-cleaner-retention-merged-2026-12-18/verify-evidence.py SHA-256: `26a411092b1ed08b038619defab383b2343447bcf2ff265f23333719d71416d8`

phase9-1-wp1-async-cleaner-retention-merged-2026-12-18/index.json SHA-256: `7bb20863825596ad19341f796cbb14d18142df09667759b6c38f09a4801ac685`

WP1 launcher phase9-1-wp1-async-cleaner-retention-final-2026-12-17/verify-evidence.py SHA-256: `e7ea4d09c7ed1538ad97b46ffa680295b8ab6ce32a1674419e3886bf87a246fe`

phase9-1-wp1-async-cleaner-retention-final-2026-12-17/index.json SHA-256: `bb5cbf953d86ad09726567e69987b5f619e819e07fe21d31f0b82ebaad1447ce`

WP1 launcher phase9-1-wp1-async-cleaner-retention-2026-12-17/verify-evidence.py SHA-256: `c9f8369acde5435cc4107a3124b3b65470305b7e148e0f8a006c285895514a6d`

WP1 launcher phase9-1-wp1-async-cleaner-retention-ownership-control-2026-12-17/verify-evidence.py SHA-256: `c9f8369acde5435cc4107a3124b3b65470305b7e148e0f8a006c285895514a6d`

WP1 launcher phase9-1-wp1-async-cleaner-retention-root-control-2026-12-17/verify-evidence.py SHA-256: `c9f8369acde5435cc4107a3124b3b65470305b7e148e0f8a006c285895514a6d`

WP1 launcher phase9-1-wp1-async-cleaner-retention-scopes-control-2026-12-17/verify-evidence.py SHA-256: `c9f8369acde5435cc4107a3124b3b65470305b7e148e0f8a006c285895514a6d`

phase9-1-wp1-async-cleaner-retention-root-control-2026-12-17/index.json SHA-256: `ad590ee96c4de25a84ec457809b3f308ae4d9a3c7f68f43a6c83af6820922dfc`

phase9-1-wp1-async-cleaner-retention-ownership-control-2026-12-17/index.json SHA-256: `c6fd118d107a1e27ab75ea5b76b449959f127aeb53af61bf118f902ae15b6af3`

phase9-1-wp1-async-cleaner-retention-scopes-control-2026-12-17/index.json SHA-256: `0bfba63aff5306d58a1eaa4e35d3dd721d516e4da5773bb76824f8f1e6ba3363`

phase9-1-wp1-async-cleaner-retention-2026-12-17/index.json SHA-256: `80c7e02eec9ed562e0c340cc0bfa9c9e4f03ca3cea5d7a26ae1516ad080aa886`

phase9-1-wp1-async-cleaner-parent-delta-root-control-2026-12-17/index.json SHA-256: `b348a82c342f7e99d86257aa7b241a9b2ff0e834da2412b969149a16255479b2`

phase9-1-wp1-async-cleaner-parent-delta-control-2026-12-17/index.json SHA-256: `3265862acdcb0284c9b3b74b5a93f5d95a593510da1dcc6d4bef4488bcaeb403`

phase9-1-wp1-async-cleaner-parent-delta-2026-12-17/index.json SHA-256: `8b39b8210063df5606407ad8ce6f42174115f8ae29ae84a2fb5dcb2c8cf383b1`

Shared WP1 verifier SHA-256: `e7dd16cac2ea5fca9ebf1f1016fec945b35703d4b0c7fbf7508872747d7925ca`

This digest pins the shared verifier's bytes separately from bundle indexes.
The verifier and an independent CI regression test require exactly one shared
pin, equal to the current file's digest. Keeping a stale pin alongside a new
one fails rather than allowing a reverted verifier to match the older pin.
The independent test still hashes the shared file if its own checks change.
Intentional rule changes require reviewing and replacing this pin. Like the
index anchors, this detects drift relative to the findings, not edits to both
code and anchor.

Each bundle launcher is also pinned below. During manual verification, the
shared verifier requires exactly one current pin for the bundle's own launcher.
An independent CI test additionally compares the complete launcher inventory
and digests, rejecting missing, duplicate, stale or changed scripts. This
protects the producer argument and `require_compiled=True` as well as the rest
of each launcher; removing compiled classpath checks fails both manual bundle
verification and CI. The original 2026-12-15 script is the shared verifier
itself and uses the separate shared pin above.

WP1 launcher phase9-1-wp1-async-cleaner-2026-12-16/verify-evidence.py SHA-256: `d597c468ed29fcf9848a940aa0cf7f4008efe99ae1069605a5d5bdce19587edb`

WP1 launcher phase9-1-wp1-async-cleaner-control-2026-12-16/verify-evidence.py SHA-256: `d597c468ed29fcf9848a940aa0cf7f4008efe99ae1069605a5d5bdce19587edb`

WP1 launcher phase9-1-wp1-async-cleaner-parent-delta-2026-12-17/verify-evidence.py SHA-256: `885bc9d776765eb633b7c2aec26e810946cffcfbd4e04bcc17cee221bfb6f1b8`

WP1 launcher phase9-1-wp1-async-cleaner-parent-delta-control-2026-12-17/verify-evidence.py SHA-256: `885bc9d776765eb633b7c2aec26e810946cffcfbd4e04bcc17cee221bfb6f1b8`

WP1 launcher phase9-1-wp1-async-cleaner-parent-delta-root-control-2026-12-17/verify-evidence.py SHA-256: `885bc9d776765eb633b7c2aec26e810946cffcfbd4e04bcc17cee221bfb6f1b8`

WP1 launcher phase9-1-wp1-async-cleaner-scopes-2026-12-17/verify-evidence.py SHA-256: `4049c095383259a0f9df872887d2a5fa9a3be88794027f0e2de15fdbf7f38204`

WP1 launcher phase9-1-wp1-async-cleaner-scopes-control-2026-12-17/verify-evidence.py SHA-256: `4049c095383259a0f9df872887d2a5fa9a3be88794027f0e2de15fdbf7f38204`

WP1 launcher phase9-1-wp1-async-cleaner-scopes-root-control-2026-12-17/verify-evidence.py SHA-256: `4049c095383259a0f9df872887d2a5fa9a3be88794027f0e2de15fdbf7f38204`

WP1 launcher phase9-1-wp1-async-cleaner-timing-2026-12-16/verify-evidence.py SHA-256: `8b76d6a1e5d48e96dcd8609e3d0451313656c993564fe7634cfcce8631656008`

WP1 launcher phase9-1-wp1-async-cleaner-timing-control-2026-12-16/verify-evidence.py SHA-256: `8b76d6a1e5d48e96dcd8609e3d0451313656c993564fe7634cfcce8631656008`

WP1 launcher phase9-1-wp1-async-overlap-2026-12-16/verify-evidence.py SHA-256: `fc58baeb4cb5144f746656ddc7897ec3c7d8482d3844a0d99472bc51757e321d`

WP1 launcher phase9-1-wp1-async-rerun1-2026-12-15/verify-evidence.py SHA-256: `208822a3a045c4b561b766a9b7ec96aabfec9c8767c87e6971b5dd0e5abba4db`

WP1 launcher phase9-1-wp1-async-varied-fanout-128-2026-12-16/verify-evidence.py SHA-256: `ce879909ef59f14aa0effd0710c8d31f1ccfd4354c410b0084e2113bb07c8669`

WP1 launcher phase9-1-wp1-async-varied-matmul-128-2026-12-16/verify-evidence.py SHA-256: `ce879909ef59f14aa0effd0710c8d31f1ccfd4354c410b0084e2113bb07c8669`

WP1 launcher phase9-1-wp1-async-varied-matmul-16-2026-12-16/verify-evidence.py SHA-256: `ce879909ef59f14aa0effd0710c8d31f1ccfd4354c410b0084e2113bb07c8669`

WP1 launcher phase9-1-wp1-async-varied-matmul-512-2026-12-16/verify-evidence.py SHA-256: `ce879909ef59f14aa0effd0710c8d31f1ccfd4354c410b0084e2113bb07c8669`

WP1 launcher phase9-1-wp1-async-varied-transposed-128-2026-12-16/verify-evidence.py SHA-256: `ce879909ef59f14aa0effd0710c8d31f1ccfd4354c410b0084e2113bb07c8669`

phase9-1-wp1-async-cleaner-scopes-root-control-2026-12-17/index.json SHA-256: `36235b7761ae96a8174a8ff4526eee3cada257f30bfa752c0566925621319a39`

phase9-1-wp1-async-cleaner-scopes-control-2026-12-17/index.json SHA-256: `91fa3574cb4a09a8e630f8d03b8c2fb9d6bd4e1864eaf4863d198aeef4241a91`

phase9-1-wp1-async-cleaner-scopes-2026-12-17/index.json SHA-256: `819e6b5ad08f2954e7cbc6c289f421e9fa963b45e5ad656cd0ce9d6f86cb2a28`

phase9-1-wp1-async-2026-12-15/index.json SHA-256: `46937893591a2d0d8d4ed08d52a0154db68004ab79603c503ca17d7b508bd56e`

phase9-1-wp1-async-rerun1-2026-12-15/index.json SHA-256: `02b1d43934867b1729da597514acd17b4c3e15b2e009a6d66e2adf004cb8a021`

phase9-1-wp1-async-overlap-2026-12-16/index.json SHA-256: `ad1ba7d8837dc0f4552980a23434c6e5c9ed554d1b177b86ce60a59fccdda7b0`

phase9-1-wp1-async-varied-matmul-128-2026-12-16/index.json SHA-256: `9f6c40b25f798f08131511d8cf3c6f6513e3eacda9fd8ed59cd3b79af5f289f1`

phase9-1-wp1-async-varied-matmul-16-2026-12-16/index.json SHA-256: `6e3f77b87803220561a5e2f679a93fbb362828e4745e79baa789b1824e4a6269`

phase9-1-wp1-async-varied-matmul-512-2026-12-16/index.json SHA-256: `6a40701106273e8458de94a1d623808a549683f15997a349874c54a3790b02c9`

phase9-1-wp1-async-varied-transposed-128-2026-12-16/index.json SHA-256: `469093fe22cbf8ce5bb24bdc9bc839de849f31604b0892920c9dd885949e256b`

phase9-1-wp1-async-varied-fanout-128-2026-12-16/index.json SHA-256: `b2c5d8f5bb1020d0cc4c540ed80fcf6770c284257f8068a2b53d03288e582362`

phase9-1-wp1-async-cleaner-2026-12-16/index.json SHA-256: `83a18ace6abfb1dc45d16712f3cc6c3cec5e486962f79ba239cd07f5e115254f`

phase9-1-wp1-async-cleaner-control-2026-12-16/index.json SHA-256: `a632d326c750a20bb3c018d0d82f63d3bfd86dac64525439d5a6ef6eed96aeb9`

The hostname normalization superseded these previously reviewed and merged
schema-1 index anchors (retained for audit, not accepted as current anchors):

- `phase9-1-wp1-async-2026-12-15/index.json`:
  `0a792d1e4874da7c9b25935d17a77f2966c17ba39d4691e17a51c7a9eb814e1b`
- `phase9-1-wp1-async-rerun1-2026-12-15/index.json`:
  `1ed0b016fc13e37a5369e8bee8cbd96bc35714e8ff6442d7a9838d09c9f3acff`

These anchors detect changes relative to this reviewed findings document; they are
not signatures or protection against edits to both the evidence and its trust anchor.
When Git is available, the verifier also compares tracked source bytes to each
recorded producer commit; missing producer history fails with a fetch-history
message. Without Git metadata, successful verification explicitly reports that
the producer-source comparison was skipped. Missing findings anchors fail with
an explicit diagnostic. Native digests still identify recorded bytes only.

The varied-graph bundles pin feature-branch producer
`d48fb6a2d8cb488969e5df5676c8784464ff5f5b`.
Merge their PR with a merge commit so the producer remains reachable from
`main` after branch deletion. Squash/rebase merging would discard that ancestry
and can make the verifier's `git show` producer-source checks fail in a fresh
checkout.

The Cleaner/control bundles likewise pin feature-branch producer
`efa7cdad12d761a625a4630dff38d1c2cecdea60`; preserve it through a merge commit
for the same producer-source verification requirement.

phase9-1-wp1-async-cleaner-timing-2026-12-16/index.json SHA-256: `4089490446e332cf62e5cf1c35d9c0fdf02f7db8e97566b22545445e961bd06c`

phase9-1-wp1-async-cleaner-timing-control-2026-12-16/index.json SHA-256: `8479dca7273e4ab09e08655e683afe91ffcd970cd622eaac4e8d5f09f4ac3ee9`

WP1 launcher phase9-1-wp1-async-compile-lifecycle-2026-12-28/verify-evidence.py SHA-256: `0c94812262282e483f8759e2f0759db5c72c5dc7ea59ea92aa3f713deb77812a`

phase9-1-wp1-async-compile-lifecycle-2026-12-28/index.json SHA-256: `a881116815c61c820b0d3b27582a27990e30d9e5c3c50d69f760e7fccd5e1f4e`

WP1 launcher phase9-1-wp1-async-compile-specialization-2026-12-29/verify-evidence.py SHA-256: `05466d80e9d53766ad5967d9a478ba40421f2eaf0b26f6096d8dd549fcd4377a`

phase9-1-wp1-async-compile-specialization-2026-12-29/index.json SHA-256: `44f721bf5a7f607b3434400317c7476446dae505b7dc12fbcd9e6bd03646259c`

WP1 launcher phase9-1-wp1-async-compile-specialization-strides-2026-12-29/verify-evidence.py SHA-256: `80e926ede63d24a7a143343eb3059ec0a427c74808dba4e8d12828051361a415`

phase9-1-wp1-async-compile-specialization-strides-2026-12-29/index.json SHA-256: `84427e0ee2538897c9da2a9421f2986e43b85572418fde94a818457015a04c35`

WP1 launcher phase9-1-wp1-async-compile-cleanup-2026-12-29/verify-evidence.py SHA-256: `567515757be2664f7f54f5cac0e7cfa95ef3820167c59348afab557851add46c`

phase9-1-wp1-async-compile-cleanup-2026-12-29/index.json SHA-256: `30c11c14c223648670ef20e82184bcebedb5dcd7a0ad53f2dd54624fb02dff64`

phase9-1-wp1-async-compile-modes-2026-12-30/index.json SHA-256: `f05f9e758ab91a47ff1906c75e8bc387e3ca7879bed590a1f05c42823a75c1c9`

WP1 launcher phase9-1-wp1-async-compile-modes-2026-12-30/verify-evidence.py SHA-256: `00beefafec73fcdfc205f615571a462268e6fec19c6ce5effc1506e8f0530d52`

WP1 launcher phase9-1-wp1-async-compile-memory-2026-12-30/verify-evidence.py SHA-256: `866ca302cdac05ca48d8bc6e85f8b2fd7378b6f9f5e842c92f4f03666a965a6d`

phase9-1-wp1-async-compile-memory-2026-12-30/index.json SHA-256: `7f7d8579d6456b79bc27e2a927508066222a9d81aa24a325be004a3571ffd9e1`

WP1 launcher phase9-1-wp1-async-compile-memory-review-2026-12-30/verify-evidence.py SHA-256: `8ff73f8887820e14512de6a02272129b28e1efec1c88dc3f5e175f9ffa1b6162`

phase9-1-wp1-async-compile-memory-review-2026-12-30/index.json SHA-256: `5636bf905851124bfff2faf4a11ad4f2beaefdfa2f78cd78626bc1f019d81c19`

## Model reload evidence anchor — 2026-12-30

The [model-reload results](phase9-1-wp1-compile-memory-findings.md#model-reload-execution--2026-12-30)
are recorded with the compile-memory findings.

phase9-1-wp1-async-compile-reload-2026-12-30/index.json SHA-256: `29156e482db7db1d533b1b77f16917d6b99cd48e55ea6af8cf0212621268d64e`

WP1 launcher phase9-1-wp1-async-compile-reload-2026-12-30/verify-evidence.py SHA-256: `dd77a653d6a60382ca284d95569e78083eceeaf02798d7c627a4e1db20ab2395`

phase9-1-wp1-async-compile-reload-review-2026-12-30/index.json SHA-256: `3fe54960a2f6bce640f72a71c82c8e869dc0f411c2a0334b5ba48ce3dc816de5`

WP1 launcher phase9-1-wp1-async-compile-reload-review-2026-12-30/verify-evidence.py SHA-256: `e0c5b5a5a8c1aa56c5e3babaf28a3a1b5c54754c1e0bb87b362bcec7c2584d80`

## Pipeline request-state evidence anchor — 2026-12-30

The [pipeline request-state results](phase9-1-wp1-pipeline-findings.md) have
their own findings document.

phase9-1-wp1-async-pipeline-2026-12-30/index.json SHA-256: `49a402faa8df9b58631a45d37c698a110a44f86c1f508d23189f900df73f347c`

WP1 launcher phase9-1-wp1-async-pipeline-2026-12-30/verify-evidence.py SHA-256: `fadd66d49a8bc828a3b3c5346a3ca74d83fae300601985dfa40c83d8e0b8284e`

phase9-1-wp1-async-pipeline-overlap-2026-12-30/index.json SHA-256: `87124749165852512e9d4d3f8d90128420cff44233750f03aa169cf88d9290bd`

WP1 launcher phase9-1-wp1-async-pipeline-overlap-2026-12-30/verify-evidence.py SHA-256: `40149c1978998c8de737fa4fc523ebfddbc14e6c23cf9f5b1ccbc49ad7f296f6`
