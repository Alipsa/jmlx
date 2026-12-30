# Captured compile-cache memory — 2026-12-30

Clean producer: `77efb512fe29d810965695b65258a3d15f4b1e2e`. Six fresh GPU
JVMs passed: fixed-shape reuse, sixteen shaped signatures and sequential
platform-worker exit after explicit cleanup, each in both TF32 modes.
Each JVM completed 64 close/recreate cycles, for 384 cycles and 1,152 sampled
boundaries. Each cycle used a newly evaluated 1 MiB matrix with different values.

Every output, shape and dtype was checked exactly, including a cached output
after the Java weight scope closed. Callback counts were 1 for reuse/worker
cycles and 16 for signature cycles, with owner-thread callbacks and a cache hit
when returning to the oldest signature. These are assertions in the producer,
not separate output/result payloads in the report. Thread/count fields on
all three boundary rows describe the completed cycle.

Before wrapper close, active native bytes were 1,048,580 for the single-shape
cases and 1,048,640 for sixteen signatures. After every close, including after
worker exit, active bytes were zero. Allocator-cached bytes stayed at the
post-warmup anchor. Process RSS rose by at most 40,534,016 bytes across the
finite cycles, within the predeclared 128 MiB envelope. These observations do
not establish a process-memory plateau or measure graph-cache metadata alone.
The worker case explicitly closes wrappers before exit and transfers no native
handles. See the [procedure, source review and limits](../../phase9-1-wp1-compile-memory-findings.md).

The native source has no eviction bound for unrestricted shaped signatures
within a live wrapper. A finite passing run does not qualify that usage or a
production compile API. Full model reload and arbitrary graph memory remain open.
`MATMUL_128` names the launcher envelope, not the actual 512-wide matrix family.

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-compile-memory-final-2026-12-30`.
The publication copy normalizes home, checkout, Java and host paths/names.
The index retains both raw and normalized file hashes; source/native,
executable and compiled-byte identities are unchanged. The budget receipt is a
read-only derived snapshot of the canonical ledger. Prelaunch and all six
post-worker host memory percentages were 59%. Reservation
`68a094719160403c82109514f965f840` finalized at 15.15877166700011 seconds
in `shared_other`, with zero open reservations at inspection. The earlier failed
and preliminary passing runs remain separate archives, documented in findings.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-compile-memory-2026-12-30/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-compile-memory-2026-12-30/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry.
