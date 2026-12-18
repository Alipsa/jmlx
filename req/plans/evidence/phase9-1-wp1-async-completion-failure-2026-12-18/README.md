# WP1 bounded completion/failure run — 2026-12-18

All four fresh JVMs passed from clean producer
`7358156e9625128d76b6bdd770d500c1c8f215d1`, Java 25.0.5+11-LTS,
with default GPU device and both TF32 modes. The failing primitive ran on CPU.
Schema 10 pins the executable, complete compiled classpath bytes and 28
source/native files. No production API or native pin changed.

| Case | Repetitions across both modes | Observing boundary | Exact fresh follow-ups |
| --- | --- | --- | --- |
| nonsquare 2×3 inverse | 128 | native construction | CPU inverse and GPU matmul |
| singular 128×128 inverse | 128 | CPU stream synchronization, after enqueue returned | CPU inverse and GPU matmul |

All 128 queued singular-inverse failures reached `mlx_synchronize` after
`mlx_async_eval` returned successfully. The native cause survived in Java:
`[Inverse::eval_cpu] LU factorization failed with error code 1`.
Construction failures retained the native square-matrix error. The catching
Java thread was 3 in all four JVMs; this is a local observation, not an identity
requirement or evidence of the native scheduler/upcall thread.

Each iteration drains the CPU stream before discarding the failed child scope,
never retries or reads its failed output, and checks a fresh 2×2 identity inverse
on the **same CPU stream** and an exact 128×128 ones-matmul on the GPU stream.
All 256 iterations passed both follow-ups. No cache or request state exists in
this probe. These finite observations qualify neither Metal command-buffer
failure recovery nor arbitrary backend errors or production cache poisoning.

`PHASE91_FAILURE_OBS` records iteration, catching Java thread, actual observing
boundary, base64-encoded primary message and flags printed after scope discard
and both exact result checks. The runner permits a scheduler error racing back
to enqueue but requires at least one synchronization-observed failure in each
delayed-case JVM. Runner and verifier reject wrong causes, observing operations,
boundaries/order, missing recovery/discard flags and enqueue-only traces.
The flags are fixed `1 1` values marking that the line was reached; checking
them validates the trace format, not independent discard or recovery observations.
Negative parser tests exercise both copies. Verifier subprocesses also reject
consistently changed stdout and report, under normal Python and `python -O`.
See the [procedure and source review](../../phase9-1-wp1-async-findings.md#completionfailure-procedure--2026-12-18).

The initial attempt from `15bd287efc1a679152ce31aea5bbec61f51d0ce6`
stopped at a recovery identity assertion in its first JVM, with no completed
observations. Its bit-based float-array comparison distinguished signed zero.
The final exact numeric check has no tolerance and accepts `0.0 == -0.0`;
NaN fails. Each passing JVM printed the first identity result as
`[1.0, 0.0, -0.0, 1.0]`, confirming the explanation. The initial incomplete
report, stdout/stderr and receipt are retained under `initial-attempt/`.
They are hash-pinned diagnostic material, not passing recovery evidence; the
shared verifier's report checks apply to the top-level successful report.

The successful run's five memory readings were 59%, above the 50% launch and
40% in-run floors. Each JVM retained the existing 30-second timeout. Reservation
`541c0b9a421842249d8625e472320769` finalized at 1.0969486249996407 seconds;
the initial attempt `f6ffd0f5afae45fa836210edc516d45c` charged
0.35487695800020447 seconds. Both used soft 300-second `shared_other`
reservations and had zero open reservations at inspection. Combined charge:
1.4518255829998452 seconds. The successful receipt's ledger SHA-256 is
`9ace115a18572b5563de4664ef7c0c4628fc10917f3596b5877f3e5ab4401515`.
The retained prefix extends from
`cda5fb94628e723acf24af27320d40439c94005ed43eb5bb6a110b4b24d13230`,
through failed-attempt head
`175c10684a5ce0874584e93e4dd7ec48a39fd5b0dab98b0a6257af748e3e1a36`,
to final head
`289d316a5e1a4a5c7d1b335d8ff78698958f8f770ac1accda47e5ee80ea9fda5`.
Receipts are derived excerpts, not copies of the ledger.

The successful command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite failures \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-completion-failure-rerun1-2026-12-18
```

Raw logs and receipts remain in the canonical external archive. Publication
normalizes checkout/home paths and hostname to `<checkout>`, `<operator-home>`
and `<operator-host>`. The index retains raw `producer_sha256` and committed
`sha256` digests anchored in the findings. Source and binary hashes do not
attest a reproducible native build. No performance inference is made here.
The production async facade and the remaining WP1 amendment stay unqualified.

Merge with a merge commit to preserve pinned producer ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-completion-failure-2026-12-18/verify-evidence.py
```
