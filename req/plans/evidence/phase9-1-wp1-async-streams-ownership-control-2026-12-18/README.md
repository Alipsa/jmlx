# WP1 stream-affinity ownership control — 2026-12-18

All eight fresh GPU JVMs passed the original vector/input/output/parent cases
in both TF32 modes, 64 repetitions each, from clean producer
`e1a0ad6ee98b27ac0e5a2471f010c4d5854a8307`. The Java 25.0.5+11-LTS classpath
was built with `:jmlx-core:writePhase91ProbeClasspath` before execution.
Each repetition also evaluated a separate valid request. No production API,
native pin, original workload or ownership-case contract changed.

| TF32 | inputs pending | output pending | parent pending |
| --- | --- | --- | --- |
| 1 | 64/64 | 64/64 | 64/64 |
| 0 | 64/64 | 64/64 | 63/64 |

The vector case has no pending-at-close observation. Of the 384 close-order
checks, 383 were pending and one was already complete. Completion can race
the following close; these counts do not prove release before GPU completion
or arbitrary lifetime safety. This is a control for the
[stream-affinity run](../phase9-1-wp1-async-streams-2026-12-18/README.md),
not qualification of production async use, delayed failures or compilation.

The report retains schema 8 and its original 15 source/native identity files,
Java executable and compiled classpath digests. The additional schema-9 stream
observations and six stream/guard sources are required only by the new stream
suite. Existing evidence contracts remain unchanged.

All nine free-memory readings were 95%. Reservation
`07bed3da42fa4dd0a56b1a2610091379` reserved a soft 300 s in `shared_other`
and finalized 2.226882332999594 s. Inspection found zero open reservations
and verified extension of the stream run's trusted history head
`ae78cb268b46f1a59e859c7c9cf589ffeb77042d354477635676dbcb95a5c00d`.
The new head is
`cda5fb94628e723acf24af27320d40439c94005ed43eb5bb6a110b4b24d13230`.
The receipt is a derived excerpt, not a ledger. Worker bounds and memory
gates remain unchanged.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite ownership \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-streams-ownership-control-2026-12-18
```

Raw files and receipts remain in the canonical operator-local archive.
Publication normalizes checkout/home paths and hostname to `<checkout>`,
`<operator-home>` and `<operator-host>`; raw `producer_sha256` and committed
`sha256` digests are indexed and anchored in the findings. The shared verifier
and launcher are separately pinned and CI-checked. Historical bundles and their
producer pins retain their original identities and results.

Merge with a merge commit to preserve pinned producer ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-streams-ownership-control-2026-12-18/verify-evidence.py
```
