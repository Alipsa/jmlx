# WP1 delayed GPU-stream failure run (schema 13) — 2026-12-28

> **Historical (review round 3).** This run did not check the error of a raced
> enqueue before retrying it. The current run is
> [schema 14](../phase9-1-wp1-async-metal-failure-rerun3-2026-12-28/README.md).

All four fresh JVMs passed from clean producer
`24c62150e16c4abd0e44daeb5de0817b6db6a165`, Java 25.0.5+11-LTS, with the default GPU
device and both TF32 modes. Schema 13 pins the compiled classpath bytes and 33
source/native files, including `backend/metal/fence.cpp` and `utils.h`. No
production API or native pin changed.

## Mechanism

A singular CPU-stream inverse fails in its CPU task. The GPU-stream op that
depends on it, inside the same `async_eval`, waits through a stream fence. With
`MLX_METAL_FAST_SYNCH` off (the default, and required by the runner and the
verifier) that fence is backed by an event: the CPU signal poisons it, the GPU
command buffer inherits the cause when it completes, and the GPU-stream
synchronize throws it on the calling Java thread.

## Observed

- 256 of 256 recorded rows observed the unmodified
  `[Inverse::eval_cpu] LU factorization failed with error code 1` cause at the
  GPU-stream synchronize, then measured a clean GPU drain and a CPU drain that
  rethrew the same cause.
- Iteration 0 of every JVM lost the enqueue race and succeeded on the second
  attempt (4 retried rows, 252 first-attempt rows).
- Raced attempts that drained dirty: 0. This is recorded, not asserted. A
  clean raced drain depends on when the CPU error is cleared relative to the
  GPU buffer completing, and is no evidence of recovery.
- Every row was followed by exact fresh CPU identity-inverse and GPU
  ones-matmul requests after the failed scope was closed unread.
- `failure-cache`: a parent-retained array of ones, read by the failed graph
  through a derived value, was still all ones after each failed step.

## Limits

`failure-cache` shows only that a read-only retained input survives a poisoned
step. No cache commit or promotion is modelled, and no memory release is
measured. Command-buffer status errors from device faults, pipeline
request-state transitions and a production drain/discard contract remain
unqualified. The report's `failed_scope_discarded` and `cpu_and_gpu_followups`
fields are implied by a row being printed, not measured.

## Run record

The pre-launch and every post-worker memory reading was 91%; no quiet-host or
performance claim follows. Reservation `f1b9c7c9eca24100b6fe8fd4af09a508` charged
1.3056571249981062 seconds in `shared_other` with
0 open reservations at inspection. The committed
report has the home path and hostname replaced by placeholders; the original
report's SHA-256 is `40e28fc765f4e7b1ba8f88280622ead176c385e7f3347aae200f1e86a476dc55`.

Earlier bundles: [schema 12](../phase9-1-wp1-async-metal-failure-rerun1-2026-12-28/README.md)
and [schema 11](../phase9-1-wp1-async-metal-failure-2026-12-28/README.md). See the
[procedure and source review](../../phase9-1-wp1-async-findings.md#metal-failure-procedure--2026-12-28).
