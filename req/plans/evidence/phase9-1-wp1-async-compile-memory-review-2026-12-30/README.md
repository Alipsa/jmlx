# Compile-memory heap and eager controls — 2026-12-30

Clean producer: `ae3558fdd97e3a40e61edb966d4586b9956be1aa`. Twelve fresh GPU
JVMs passed: fixed-shape reuse, sixteen signatures and sequential workers,
with a matched eager-control case for each, in both TF32 modes. Each completed
64 cycles, for 768 cycles and 2,304 boundary observations. Warmup uses weight
65 and measured weights run from 1 to 64. Read-only accessors expose trace state.

Every output, shape and dtype was checked exactly. Compiled outputs still
worked after their Java weight scope closed; compiled trace counts were 1 / 16 /
1. Eager controls never called `mlx_compile`, invoked the callback eighteen
times, and retained the Java weight scope through their last call and middle
sample. Only compiled cases measure cache-held buffer retention at that sample.
All final active-byte readings were zero, including after worker join.

After-close RSS increased at every one of the 63 transitions in every JVM,
including all eager controls. The report derives and verifies these growth
flags alongside net RSS and heap changes. Committed heap stayed constant at
2,164,260,864 bytes. Used-heap readings moved up only in 16 MiB steps: once or
twice in each reuse and signature JVM, with no decrease, and with one drop of
about 78 MiB in each worker JVM. They are too coarse to compare compiled with
eager allocation or to attribute RSS growth. These observations show that
compilation is not required for this RSS growth. They do not isolate its
cause, establish a post-GC live set or qualify retained host memory. The 128
MiB cap is a coarse run limit and passed despite steady accumulation. Worker
RSS includes the known never-freed MLX stream cost (roughly 60 KB per new
thread). A joiner sample does not witness completion of native thread-local
destructors.

See the [procedure, comparison and limits](../../phase9-1-wp1-compile-memory-findings.md#schema-20-review-execution--2026-12-30).
Eager and compiled paths have matching inputs/readbacks/result-array sizes but
different callback/intermediate/native graph allocations; RSS subtraction is
not a compiler-cache byte count. No forced GC or allocator/cache flush is used.
All wrappers are created, applied and closed on their owner thread. Native
callable destruction only erases entries from its creating-thread cache.
`MATMUL_128` names the launcher envelope, not the actual 512-wide matrix family.

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-compile-memory-pr166-review-2026-12-30`.
The publication copy normalizes home, checkout, Java and host paths/names.
The index retains raw and normalized file hashes; source/native, executable
and compiled-byte identities are unchanged. The budget receipt is a read-only
snapshot of the canonical ledger. Prelaunch free memory was 59%; post-worker
readings were 59–60%. Reservation `f72658d6a98149c2a33e5a2d596b2447`
finalized at 30.626375874999212 seconds in `shared_other`, with zero open
reservations at inspection. The earlier schema-19 bundle remains unchanged
apart from its explanatory README corrections; none of its payload is rebound.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-compile-memory-review-2026-12-30/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-compile-memory-review-2026-12-30/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry.
