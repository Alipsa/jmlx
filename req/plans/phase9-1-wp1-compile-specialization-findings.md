# WP1 compile specialization

## Procedure

`async_probe.py --suite compile-specialization` runs four fresh bounded JVMs:
shaped and shapeless compilation in both TF32 modes, 64 repetitions each.
The inherited `MATMUL_128` launcher label is an envelope only; this slice uses
small elementwise arrays, no matmul or model. The same 300-second soft
`shared_other` reservation, 30-second per-worker timeout, process-group cleanup,
50% pre-launch and 40% post-worker memory floors, absent-only
`MLX_DISABLE_COMPILE` gate and clean source/compiled-byte identities apply.

Each repetition creates a new closure for `2 * x + 3`. The scalar is an
immutable Java capture copied into the traced graph, cast to the input dtype.
The source C closure is freed before the first apply; the confined upcall arena
outlives the compiled closure. Inputs use varying small exact integers, allowing
byte-exact numerical checks in both FLOAT32 and FLOAT16. Every output must
preserve input shape/dtype and equal the analytic per-element result.
After `MLX.eval(input)`, the revised probe reads `mlx_array_strides` and requires
`[1,8]` for step 8 and `[16,2]` for step 9 before calling the compiled function.
This probe-only inventory mapping does not expose a production stride API.

| Step | Input | Shaped callbacks, cumulative | Shapeless callbacks, cumulative |
| --- | --- | ---: | ---: |
| 0 | FLOAT32 `[1,8]` | 1 | 1 |
| 1 | Same shape/dtype, different values | 1 | 1 |
| 2 | FLOAT32 `[8,8]` | 2 | 1 |
| 3 | FLOAT32 `[32,8]` | 3 | 1 |
| 4 | Revisit FLOAT32 `[8,8]` | 3 | 1 |
| 5 | FLOAT16 `[1,8]` | 4 | 2 |
| 6 | FLOAT16 `[8,8]` | 5 | 2 |
| 7 | FLOAT32 `[8]` (rank change) | 6 | 3 |
| 8 | Transposed FLOAT32 `[8,8]` view | 6 | 3 |
| 9 | FLOAT32 `[1,8]` sliced from `[1,16]`, column stride 2 | 6 | 3 |

The execution below matched these source-derived expectations. A mismatch
stops the run and retains the partial report rather than changing the table.
The rank-2 lengths represent bounded decode/prefill-like shape changes; they do not establish production sequence-length limits.

After the sequence, an independent compiled callable for `2 * x + 7` must
trace once on the same owner thread and return exact values. Revisiting the
original callable must still return `2 * x + 3` without another callback. This
checks isolated immutable scalar captures, not mutation/invalidation of captured
arrays or MLX's internal constants-key API. All callbacks must use the owner
Java thread; no calls overlap. Each per-call input/output scope closes before
the next call, testing reuse after the earlier wrappers are gone.

Schema 16 records ten ordered `PHASE91_SPECIALIZATION_OBS` lines per repetition:
iteration, step, owner thread, last callback thread at that step, cumulative
callback count. The revised probe snapshots the thread at each step; a reuse
step reports the preceding callback's thread because no new callback occurs.
`Trace.invoke` independently rejects every callback off the owner thread.
Lines print only after the entire repetition, numerical comparisons and
captured-scalar follow-ups pass. The shared standalone verifier owns the case
list and expected counts; the launcher checks its pinned bytes before executing
those exact bytes on compile use. It enforces full stdout/report agreement.
The Java case list and independently written Python fixtures are checked offline.

Build using `./gradlew :jmlx-core:writePhase91ProbeClasspath`; use the
[existing launcher procedure](phase9-1-wp1-async-findings.md#reproduction-and-accounting)
with `--suite compile-specialization` and a new durable external directory.

## Source review

The pinned `mlx/compile.cpp` cache lookup compares default stream, shapeless
flag, input count, rank and dtype. Shapes are compared only for shaped
compilation; strides are not included. `compile_replace` recomputes primitive
output shapes for shapeless reuse. Public `mlx_compile` supplies no explicit
constants key; each capturing C++ callable gets an owned function identity and
its deleter erases that identity from the cache. This slice uses public
`mlx_compile` only, with no global modes or `mlx_detail_compile*` calls.

## Qualification limits

This is finite correctness and callback-count evidence, not Metal fusion,
performance, native-memory plateau or production API qualification. It does
not cover arbitrary operators, unsupported shapeless graphs, all dtype/rank
combinations, mutable captured arrays, large/model-specific shapes, global
modes, cache-memory bounds, Cleaner cleanup, native invalid outputs, or partial
native construction failures. Those gates remain open.

## Execution

The [digest-pinned four-JVM bundle](evidence/phase9-1-wp1-async-compile-specialization-2026-12-29/README.md)
passed from clean producer `36660d8646fa7f9da068c00d7207ecd061555307`.
All 256 repetitions passed all ten boundaries (2,560 observations), exact
analytic values, output shapes/dtypes, owner-thread callbacks and the isolated
captured-scalar follow-ups. Shaped compilation traced six distinct signatures;
shapeless traced three, across the prescribed inputs only. Transpose/slice views
reused prior signatures without another callback. This producer did not assert
the materialized strides; its row thread field repeated the last callback
thread for the iteration. The strengthened run below adds stride assertions
and per-step thread snapshots. The original bundle is retained unchanged.
Neither run qualifies arbitrary strided inputs or shapeless graphs.

Pre-launch and all four post-worker memory readings were 60%. This was a
shared-host correctness run with memory gates, not a quiet-host performance or
memory-plateau measurement. Reservation `c58a958aabba4cc3bfc8accfe5f1ae3f` finalized
at 2.5944526250004856 seconds in `shared_other`, with zero open
reservations at inspection. Ledger SHA-256 at inspection:
`5afd0a310617da6178f9d631e59cba4dfdd59e604c8af69ba114c6b4aa33511b`.
The source checks, both core precision tasks, 143 offline tests and all 32
historical bundles in normal and optimized Python passed before execution.
The new bundle is verified separately in both Python modes.

Cleaner/partial-construction behavior, native invalid outputs, global modes,
mutable captured arrays and cache-memory bounds remain open before a production
compile contract can be proposed.

## Lifecycle regression control

The existing `--suite compile-lifecycle` also passed eight JVMs and 512
observations from clean producer `7487f6a58ea3a768581ef2a684abfefa3cb233b5`, whose Java
probe bytes match the specialization producer. This rechecks unary/binary
reuse, callback failures and closure cleanup through the shared helper after
the specialization refactor. Raw archive:
`~/jmlx-evidence-archive/phase9-1/wp1-compile-specialization-lifecycle-control-2026-12-29`.
Reservation `4a379176c5704ee5b5c254590d21f5b4` finalized at
2.4785877080003047 seconds in `shared_other`, with zero open
reservations at subsequent inspection. Raw report SHA-256:
`da0dd5c8c6cd68f6132da0608c35b55e225013f4b68575db1ca153586fd6c944`.
This control is archived separately and does not replace the historical
committed lifecycle bundle.

## Stride-assertion review run

Pending a bounded native run from the strengthened probe. Steps 8 and 9 must
assert materialized strides before numerical or callback-count checks can pass.
