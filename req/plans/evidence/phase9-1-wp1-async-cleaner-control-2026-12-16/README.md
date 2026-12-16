# WP1 schema-4 ownership control — 2026-12-16

All eight fresh GPU JVMs passed, with 64 repetitions per case in both
precision modes, using the original `MATMUL_128` workload. This control
exercises the default ownership suite under schema 4 alongside the separate
Cleaner suite.

| Case | TF32=1 pending/total | TF32=0 pending/total |
| --- | --- | --- |
| inputs | 64/64 | 64/64 |
| output | 64/64 | 64/64 |
| parent | 64/64 | 64/64 |
| vector | Not observed | Not observed |

Vector/inputs cases check every output element; output/parent cases
synchronize and check a separate valid request because their closed output
cannot be read. Every case checks that separate request after each repetition.
Completion can race close. This run does not observe Cleaner execution or
qualify production async APIs.

The clean feature-branch producer is `efa7cdad12d761a625a4630dff38d1c2cecdea60`,
rebuilt with `:jmlx-core:writePhase91ProbeClasspath`; Java is 25.0.5+11-LTS.
All 9 memory readings were 95%. Reservation
`a2546d1f5f1747339b4fb2e68bab097c` reserved a soft 300 s in `shared_other`
and finalized 2.231386790997931 s. The receipt inspection found
zero open reservations; its excerpt is derived evidence, not a ledger.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite ownership \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-2026-12-16-ownership
```

Raw producer files and the derived receipt remain in that operator-local
archive. Publication copies replace checkout/home paths and the hostname with
`<checkout>`, `<operator-home>` and `<operator-host>`. `index.json` records
original `producer_sha256` and committed `sha256` digests; its digest is
anchored in the findings. The report pins the JVM, compiled classpath and
14 source/native files, including the Cleaner holder and memory-counter
fixture. The test resources directory was absent and is recorded as such.
Executable-byte identities do not attest a reproducible build.

Merge this evidence PR with a merge commit to preserve its producer ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-control-2026-12-16/verify-evidence.py
```
