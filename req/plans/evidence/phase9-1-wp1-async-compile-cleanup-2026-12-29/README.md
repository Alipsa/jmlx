# Compile cleanup — 2026-12-29

Clean producer: `604000d82e8ec40da12a53e0554d30fa0d37fd17`. Eight fresh GPU JVMs completed:
four cases in both TF32 modes, 64 iterations each, yielding 1,152 observations.

- 256 Cleaner observations verified wrapper and upcall-target collection,
  off-owner cleanup, one action, and successful compiled/source free calls
  followed by arena closure. Half retained a second, unevaluated output that
  evaluated exactly after cleanup; half never invoked the callback.
- 128 explicit-close observations verified owner-thread cleanup and repeat
  close, followed by exact output evaluation after closure/arena release.
- 768 construction-checkpoint observations covered six injected Java failures
  per partial iteration, preserving exception identity and expected free counts.
  The empty compiled placeholder's no-op free is a successful free call.
- Every iteration passed a fresh independent two-call compiled unary request
  with one callback, exact values and successful explicit cleanup.

Release order and follow-up numerical checks are producer program assertions,
not separate schema fields. Collection proof includes both weak references and
the completion latch. All 256 detection observations took two polls; elapsed
nanoseconds ranged from 26012708 to 31158916. These are owner-side detection
delays, not Cleaner-action latency or duration.

This is finite lifecycle evidence, not native allocation-failure injection,
native-memory plateau or production API qualification. See the
[procedure and limitations](../../phase9-1-wp1-compile-cleanup-findings.md).
`MATMUL_128` names the launcher envelope, not the four-element unary workload.
The owner makes no MLX calls during Cleaner polling.

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-compile-cleanup-final-2026-12-29`.
The publication copy normalizes home, checkout, Java executable and host paths
or names. Raw and normalized digests remain in the index; native/source,
executable and compiled-byte identities are unchanged. The budget receipt is a
read-only derived snapshot of the canonical ledger. Memory percentages were
`[56, 56, 56, 56, 56, 55, 56, 56, 56]`; this was a shared-host correctness run.
Reservation `f71d68d881474e7993e7596e1c3ba60e` finalized at
10.473833000000013 seconds in `shared_other`, with zero open
reservations at subsequent inspection. The earlier unfenced raw pass remains
archived separately; this bundle contains the final-source rerun only.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-compile-cleanup-2026-12-29/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-compile-cleanup-2026-12-29/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry.
