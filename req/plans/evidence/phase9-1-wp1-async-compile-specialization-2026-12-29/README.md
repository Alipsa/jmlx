# Compile specialization — 2026-12-29

Clean producer: `36660d8646fa7f9da068c00d7207ecd061555307`. Four fresh GPU JVMs completed:
shaped and shapeless compilation in both TF32 modes, 64 repetitions per JVM.
Each repetition passed ten ordered boundaries, for 2,560 recorded observations.
Shaped callback counts were `[1,1,2,3,3,4,5,6,6,6]`; shapeless counts were
`[1,1,1,1,1,2,2,3,3,3]`. All callbacks used the owner Java thread.
Exact elementwise values, output shape/dtype, signature reuse after
transpose/slice operations and isolated immutable scalar captures passed the
probe's program assertions.
This historical producer did not assert materialized input strides. Each row
repeats the last callback thread for its iteration. See the findings for the
strengthened probe and its separate validation record.

This is finite correctness and callback-count evidence, not Metal fusion,
performance, native-memory plateau or production API qualification. See the
[procedure and limitations](../../phase9-1-wp1-compile-specialization-findings.md).
`MATMUL_128` names the launcher envelope; the graphs are small elementwise ops.

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-compile-specialization-2026-12-29`.
The committed copy normalizes home, checkout, Java executable and host paths/names. The index
preserves raw `producer_sha256` and normalized SHA-256 values; native/source,
executable and compiled-byte identities are unchanged. The budget receipt is a
read-only derived snapshot of the canonical ledger, not the ledger itself.
All five memory readings were 60%; the shared host was not qualified as quiet.
Reservation `c58a958aabba4cc3bfc8accfe5f1ae3f` finalized at
2.5944526250004856 seconds in `shared_other`, with zero open
reservations at subsequent inspection.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-compile-specialization-2026-12-29/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-compile-specialization-2026-12-29/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry for
offline verification after feature-branch deletion.
