# WP1 async ownership rerun with executable digests — 2026-12-15

Eight fresh GPU JVMs passed all four cases in both TF32 modes, 64 repetitions
per case, from clean producer `9f7de97e7e9057beb053142315768711c45401fe`.
The corrected supervisor records the probe class SHA-256, content digests for
class directories and byte digests for every classpath JAR, including the core
and FFI main JARs. It checks these identities before each worker. An optional
Gradle resource directory absent at execution is recorded as absent. These
digests identify executable bytes, not a proof of source-to-binary equivalence.
The classpath was rebuilt from the clean producer before execution.

This rerun supplements the [original run](../phase9-1-wp1-async-2026-12-15/README.md),
whose report and logs remain historical and lack executable-class digests.
The [findings](../../phase9-1-wp1-async-findings.md) retain all initial WP1
limitations: small matrices may finish before handles close, GC pressure does
not prove Cleaner execution, and compile/failure/pipeline qualification remains
pending. No production API or optimization is qualified by this rerun.

All pre-launch/post-worker memory readings were 96%. The 300 s reservation
finalized 1.5443856670026435 s in `shared_other`, with zero open reservations
at the subsequent ledger inspection. `budget-receipt.json` is a derived ledger
excerpt, not a replacement or replayable journal.

Exact producer bytes remain operator-local under
`~/jmlx-evidence-archive/phase9-1/wp1-async-ownership-rerun1-2026-12-15/`.
Committed text replaces the checkout root with `<checkout>` and the operator's
home with `<operator-home>`. The index records original and committed digests;
the ledger excerpt records the inspected ledger digest and history head.

Verify using the shared verifier, which uses explicit checks in both modes:

```sh
python3 req/plans/evidence/phase9-1-wp1-async-rerun1-2026-12-15/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-rerun1-2026-12-15/verify-evidence.py
```

The committed report also replaces the hostname with `<operator-host>`; the
original report digest remains in `index.json` as `producer_sha256`.
