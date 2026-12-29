# Stride-asserted compile specialization — 2026-12-29

Clean producer: `54374beffbc6099a67161144860fc9debe1e0d87`. Four fresh GPU JVMs completed:
shaped and shapeless compilation in both TF32 modes, 64 repetitions per JVM.
Each repetition passed ten ordered boundaries, for 2,560 recorded observations.
Shaped callback counts were `[1,1,2,3,3,4,5,6,6,6]`; shapeless counts were
`[1,1,1,1,1,2,2,3,3,3]`.

The producer asserts input strides after evaluation and before compiled apply:
step 8 requires `[1,8]`; step 9 requires `[16,2]`. All 512 stride assertions
passed. These are program assertions bound by the producer-source and compiled
identities, not separate stride fields in schema 16. Exact values, output
shape/dtype, signature reuse and isolated immutable scalar captures also pass.
Each row records the last callback thread observed at that step; reuse steps
inherit the preceding callback's thread. Every callback is independently
required to run on the owner Java thread.

The earlier bundle remains historical. This strengthened run is finite
correctness evidence, not Metal fusion, performance, native-memory plateau or
production API qualification. See the
[procedure and limitations](../../phase9-1-wp1-compile-specialization-findings.md).
`MATMUL_128` names the launcher envelope, not the small elementwise workload.

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-compile-specialization-strides-2026-12-29`.
The publication copy normalizes home, checkout, Java executable and host paths
or names. Raw and normalized digests are retained in the index; native/source,
executable and compiled-byte identities are unchanged. The budget receipt is a
read-only derived snapshot of the canonical ledger. Memory percentages were
`[90, 90, 90, 90, 90]`; this was a shared-host correctness run.
Reservation `1b0269970ace4e74a0356c3dcbdf7d42` finalized at
2.026383459000499 seconds in `shared_other`, with zero open
reservations at subsequent inspection.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-compile-specialization-strides-2026-12-29/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-compile-specialization-strides-2026-12-29/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry.
