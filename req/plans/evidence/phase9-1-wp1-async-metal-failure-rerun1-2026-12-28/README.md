# WP1 delayed GPU-stream failure run (schema 12) — 2026-12-28

> **Superseded (review round 2).** Four statements below go further than this
> run shows. The wait goes through the stream fence's event, and schema 12 did
> not pin the fence sources. `failure-cache` covers only a read-only retained
> input, not a cache-state contract. The GPU-drain flag was a printed constant.
> A raced attempt's clean drains were a timing outcome, not recovery. See the
> [current schema-14 run](../phase9-1-wp1-async-metal-failure-rerun3-2026-12-28/README.md).

All four fresh JVMs passed from clean producer
`df2cd2778785bac8a7f345826959657e7862bdf0`, Java 25.0.5+11-LTS, with the
default GPU device and both TF32 modes. The failing primitive executes on the CPU stream; the delayed
observation is on the GPU stream. Schema 12 pins the executable, the complete
compiled classpath bytes and 31 source/native files. No production API or
native pin changed.

| Case | Repetitions across both modes | Observing boundary | Exact fresh follow-ups |
| --- | --- | --- | --- |
| failure-metal | 128 | GPU-stream `mlx_synchronize` (poisoned encoder), after 2 race+retry cycles (one per JVM) | CPU 2×2 identity inverse and GPU 128×128 matmul |
| failure-cache | 128 | GPU-stream `mlx_synchronize` (poisoned encoder), after 2 race+retry cycles (one per JVM) | CPU 2×2 identity inverse, GPU 128×128 matmul, committed state readback |

Each iteration builds a singular 128×128 float32 CPU-stream inverse and a
GPU-stream graph consuming it (plus a first-use steel gemm whose per-JVM
compile on the calling thread deterministically loses the enqueue race on
iteration 0). The CPU task error poisons the CPU shared event before
signaling it (`scheduler::signal_event`); the GPU command buffer encodes a
wait on that event, so the completion handler poisons the GPU encoder with
the original cause and `Error::check()` throws and clears at the GPU-stream
synchronize on the calling Java thread. All 256 iterations observed the
failure at the GPU-stream synchronize with the unmodified
`[Inverse::eval_cpu] LU factorization failed with error code 1` cause.

The enqueue race is real, reproduced and recovered: on iteration 0 of every
JVM the CPU task stored its error before `async_eval`'s epilogue signaled
the CPU event, the enqueue call threw after clearing that error (attempts=2
in every tf32-0/1 × case row's first observation), the probe discarded the
raced attempt — whose GPU drain and CPU drain both completed clean, as the
marker assertions require — and the retry observed the delayed GPU-stream
failure. The remaining 63 iterations per JVM needed one attempt each.

Recovery semantics are asserted, not just exercised: after the GPU observe,
the GPU drain must complete clean (the encoder error was cleared by the
observe) and the CPU drain must rethrow the same cause — the CPU stream
keeps its own copy of the error, and recovery depends on draining it before
the next enqueue. Every recorded row carries both assertions (`1 1`), plus
the committed-state flag for `failure-cache`.

`failure-cache` makes the failing evaluation genuinely touch the cache
state: the would-be uncommitted update (`committed + delta`, allocated in the
failed step's scope through a descendant operand) is consumed by the failing
add, so it is evaluated with the failed step and discarded with its scope;
the parent-retained committed state must then still read back exactly ones
on every iteration. The committed array feeds the failed graph as a read;
nothing writes it.

A genuine Metal command-buffer *execution* error is not reproducible from
public mlx-c ops on this platform: unmapped device reads silently return
zeros (verified directly with an `as_strided` view at a 2^40-element offset,
which read `0.0` through an add kernel without any command-buffer error), so
the cross-stream event-poisoning path is the reproducible delayed GPU-stream
failure mechanism. Draining the GPU stream before any CPU-stream operation is
load-bearing: `Event::set_error` stores a pointer to the CPU stream's error
object, so clearing the CPU error before the GPU command buffer completes
would leave the encoder unpoisoned. Command-buffer status errors from device
faults remain unobserved here, and a production drain/discard contract
remains unqualified.

`PHASE91_FAILURE_OBS` records iteration, catching Java thread, attempt count
(1-4), observing boundary (`gpu` only), base64-encoded primary message, the
CPU-drain rethrow flag and the committed-state flag (`failure-cache` only).
The runner and the offline verifier each parse all observations; synthetic
negative inputs exercise both copies, including consistent stdout/report
tampering under normal Python and `python -O`. See the
[procedure and source review](../../phase9-1-wp1-async-findings.md#metal-failure-procedure--2026-12-28).

This bundle supersedes the schema-11
[first slice](../phase9-1-wp1-async-metal-failure-2026-12-28/README.md), whose
retry path was unrecorded and whose cache check could not fail; the schema-11
bundle is retained as historical material and still verifies.

The pre-launch memory reading was 91% and every post-worker reading was 91%,
above the 50% launch and 40% in-run floors; no quiet-host or performance
claim follows from this bounded correctness probe. Reservation
`035d890e6e5941f7833343d789dbcbfc` finalized at 1.1900503330034553 seconds
in `shared_other` with zero open reservations at inspection; the receipt's
ledger SHA-256 is
`af0a396782e854a5467d1e81cac8237974588c9998efee1526ff8779c456e287`.
