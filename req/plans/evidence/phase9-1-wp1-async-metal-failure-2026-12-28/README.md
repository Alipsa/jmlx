# WP1 delayed GPU-stream failure run — 2026-12-28

> **Superseded (review round 1).** This schema-11 slice did not record the
> enqueue-race attempt count, so its retry path was unproven, and its
> `failure-cache` uncommitted update was never enqueued or consumed by the
> failing graph, so that check could not fail. It remains valid for the
> delayed GPU-stream observation, the retained cause and the discarded-scope
> recovery. Later
> runs record the retry:
> [schema 12](../phase9-1-wp1-async-metal-failure-rerun1-2026-12-28/README.md),
> [schema 13](../phase9-1-wp1-async-metal-failure-rerun2-2026-12-28/README.md) and
> the current
> [schema 14](../phase9-1-wp1-async-metal-failure-rerun3-2026-12-28/README.md).
> None models a cache commit. See the
> [findings](../../phase9-1-wp1-async-findings.md#metal-failure-procedure--2026-12-28).

All four fresh JVMs passed from clean producer
`c7443fed5afedb8d39696f863bf293d24cbd6b79`, Java 25.0.5+11-LTS, with the
default GPU device and both TF32 modes. The failing primitive executes on the
CPU stream; the delayed observation is on the GPU stream. Schema 11 pins the
executable, the complete compiled classpath bytes and 31 source/native files.
No production API or native pin changed.

| Case | Repetitions across both modes | Observing boundary | Exact fresh follow-ups |
| --- | --- | --- | --- |
| failure-metal | 128 | GPU-stream `mlx_synchronize` (poisoned encoder) | CPU 2×2 identity inverse and GPU 128×128 matmul |
| failure-cache | 128 | GPU-stream `mlx_synchronize` (poisoned encoder) | CPU 2×2 identity inverse, GPU 128×128 matmul, committed state readback |

Each iteration builds a singular 128×128 float32 CPU-stream inverse and a
GPU-stream add that consumes it. The CPU task error poisons the CPU shared
event before signaling it (`scheduler::signal_event`); the GPU command buffer
encodes a wait on that event, so the completion handler poisons the GPU
encoder with the original cause (`error_.store_if_valid(event.load_error())`)
and `Error::check()` throws and clears at the GPU-stream synchronize on the
calling Java thread. All 256 iterations observed the failure at the
GPU-stream synchronize with the unmodified
`[Inverse::eval_cpu] LU factorization failed with error code 1` cause,
discarded the failed child scope without reading its outputs, and passed both
exact fresh follow-ups. `failure-cache` additionally verified on every
iteration that the parent-retained committed 128×128 state is still exactly
ones while the would-be uncommitted update died with the failed step's scope.

A genuine Metal command-buffer *execution* error is not reproducible from
public mlx-c ops on this platform: unmapped device reads silently return
zeros (verified directly with an `as_strided` view at a 2^40-element offset,
which read `0.0` through an add kernel without any command-buffer error), so
the cross-stream event-poisoning path is the reproducible delayed GPU-stream
failure mechanism. An inline enqueue observation race exists: the CPU task
can store its error before `async_eval`'s epilogue signals the CPU event, in
which case the enqueue call itself throws after clearing the error; the probe
discards such attempts and retries, and every recorded iteration observed the
delayed GPU-stream failure. Command-buffer status errors from device faults
remain unobserved here, and a production drain/discard contract remains
unqualified.

`PHASE91_FAILURE_OBS` records iteration, catching Java thread, the observing
boundary (`gpu` for all 256 rows here; the parser also accepts `cpu` and
rejects `enqueue`), base64-encoded primary message and fixed flags marking
that the discard/recovery lines were reached (`1 1`, plus a third flag for
the committed-state check in `failure-cache`). The runner and the offline
verifier each parse all observations; synthetic negative inputs exercise both
copies, including consistent stdout/report tampering under normal Python and
`python -O`. See the
[procedure and source review](../../phase9-1-wp1-async-findings.md#metal-failure-procedure--2026-12-28).

The initial launcher attempt from pre-amend producer `4e8df61` (unreachable
after the amend) stopped at iteration 0 of `tf32-1-failure-metal`: the cold
JVM lost the enqueue race, which this slice did not record or recover (the
retry structure was added afterwards and is proven only by the schema-12
rerun). Its report/stdout/stderr remain in the external archive directory
`wp1-async-metal-failure-initial-attempt-2026-12-28`; they are hash-pinned
diagnostic material, not passing evidence.

The pre-launch memory reading was 90% and every post-worker reading was 90%,
above the 50% launch and 40% in-run floors; no quiet-host or performance
claim follows from this bounded correctness probe. Reservation
`a1fa7f6f0e2e4845abb858857c58aa23` finalized at 1.1543971250030154 seconds in
`shared_other` with zero open reservations at inspection; the receipt's ledger
SHA-256 is recorded with the final execution results in the findings document.
