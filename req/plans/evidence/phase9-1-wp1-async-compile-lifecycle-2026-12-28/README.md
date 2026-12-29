# Shaped compile lifecycle — 2026-12-28

Clean producer: `959eff8af77da4e857f5a8d114f06774057c3655`. Eight fresh GPU JVMs completed, four cases in
each TF32 mode with 64 observations per JVM. All 512 observations record one
callback on the owner Java thread. The 256 unary/binary observations passed
both exact outputs and same-shaped trace reuse; the second output was read
after explicit closure/arena cleanup. The 256 failure observations preserved
the original callback exception with the native error suppressed. Every
observation passed an independent fresh compiled unary request after cleanup.

This is finite correctness/lifecycle evidence, not a production API, native
memory plateau, Metal fusion proof or performance claim. See the
[procedure and limitations](../../phase9-1-wp1-compile-findings.md).
`MATMUL_128` is the inherited launcher envelope label; these compile graphs
are four-element vectors and do not perform matmul.

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-compile-lifecycle-rerun2-2026-12-28`.
The committed copy normalizes the operator home and hostname in JSON/text;
source/native, executable and compiled-byte digests remain unchanged.
The failed constructor-check attempt and first successful raw run remain
archived separately. Final checks require the injected exception type and message.
Memory readings were 56% before launch and after all workers, with oMLX running.
No quiet-host/performance claim is made. Reservation `deb1486f7aae48e9b9b509ada969b2b3`
finalized at 2.2882898340030806 seconds in `shared_other`, with zero
open reservations at the subsequent ledger inspection.

Verify without native execution:

```sh
python3 req/plans/evidence/phase9-1-wp1-async-compile-lifecycle-2026-12-28/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-compile-lifecycle-2026-12-28/verify-evidence.py
```

Merge this branch with a merge commit so the producer source remains reachable
for offline verification after branch deletion.
