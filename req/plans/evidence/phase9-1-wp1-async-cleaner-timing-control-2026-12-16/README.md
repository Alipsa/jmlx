# WP1 schema-5 ownership control — 2026-12-16

All eight fresh GPU JVMs passed 64 repetitions each using `MATMUL_128`, for
512 repetitions total. Inputs, output and parent cases each reported 64/64
pending-at-close in both precision modes; the vector case does not observe
pending-at-close. This is the ownership control for the
[Cleaner timing run](../phase9-1-wp1-async-cleaner-timing-2026-12-16/README.md).
It exercises schema 5 without Cleaner records and does not observe Cleaner
execution or qualify general async lifetime safety.

All 9 host memory readings were 96%. Reservation
`9fa66e7d513244a69a4721c57679eb5d` reserved a soft 300 s in `shared_other`
and finalized 2.206231250005658 s.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-timing-2026-12-16-control
```

The clean producer is `ff00f9312385c417dc370fc1dfcb5f462f497216`, built with
`:jmlx-core:writePhase91ProbeClasspath` using Java 25.0.5+11-LTS. Schema 5
requires the suite and workload identities and, for Cleaner observations,
positive `elapsed_nanos` and nonnegative `polls` matching stdout, with at least
10 ms per completed poll. Plausibility limits cap elapsed time at 21 s (the
20 s deadline plus 1 s slack), polls at 2,000, and zero-poll intervals at 100 ms.
The report pins Java, compiled classpath bytes and 14 source/native files.
The test resources directory was absent and is recorded as such.
Executable-byte identities do not attest a reproducible build.

Raw producer files and derived receipts remain in the canonical operator-local
archive. Publication copies replace checkout/home paths and the hostname with
`<checkout>`, `<operator-home>` and `<operator-host>`. `index.json` records
original `producer_sha256` and committed `sha256` digests; its digest is anchored
in the findings. Budget receipts are derived excerpts, not ledgers. The
post-run inspection found zero open reservations.

Merge this PR with a merge commit to preserve the pinned producer's ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-timing-control-2026-12-16/verify-evidence.py
```
