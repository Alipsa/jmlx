# Global compile modes — 2026-12-30

Clean producer: `e5ed3b75b893f8ba8371827653f3a236c5e5111a`. Eight fresh GPU JVMs completed:
four initial compile modes in both TF32 modes, 64 iterations each, yielding
5,120 observations across ten boundaries per iteration.

Each boundary passed two exact float32 elementwise results, with owner-thread
callbacks and expected cumulative trace counts. Mode changes on existing
wrappers retained cached shapes; a disabled-created wrapper remained eager
when subsequently enabled, and an enabled-created wrapper still traced and
reused its graph when disabled before first apply. Fresh wrappers captured a
different scalar, closed twice, and did not corrupt the original wrapper's
cached result. All wrappers were recreated each iteration.

Outputs, shape/dtype, absence of eager callbacks at construction and successful
explicit release are producer program assertions, not separate schema fields.
The mode field records the successfully requested setting, not a native getter.
Callback thread IDs on cache hits retain the most recent callback's ID.
This does not independently measure graph fusion/simplification, performance,
cache-memory bounds, model reload or production API qualification. See the
[procedure and limitations](../../phase9-1-wp1-compile-mode-findings.md).
`MATMUL_128` names the launcher envelope, not the small vector workload.

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-compile-modes-2026-12-30`.
The publication copy normalizes home, checkout, Java executable and host paths
or names. Raw and normalized digests remain in the index; native/source,
executable and compiled-byte identities are unchanged. The budget receipt is a
read-only derived snapshot of the canonical ledger. Pre-launch and all eight
post-worker memory percentages were 95%; no quiet-host or memory-plateau
claim is made. Reservation `4168a27503e2430da586b550802a03b7` finalized at
4.671484834000012 seconds in `shared_other`, with zero open reservations
at subsequent inspection.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-compile-modes-2026-12-30/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-compile-modes-2026-12-30/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry.
