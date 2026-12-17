# WP1 Schema-7 ownership control — 2026-12-17

All 8 fresh GPU JVMs passed in both TF32 modes, with 64 repetitions
per case (512 total), using `MATMUL_128`.

All vector/input/output/parent cases passed. Inputs/output/parent each
recorded 64/64 pending-at-close in both modes. This verifies the
original ownership contract under schema 7; it does not observe Cleaner
execution or require parent-delta fields.

`collected_scopes` and `parent_verified`, when present, are case identity/
assertion fields, not independent measurements. All expected weak references
must clear; a failed parent check throws before success is printed. Schema 7
requires `pre_parent_bytes` only in the child case, as a nonnegative integer
with `baseline_bytes - pre_parent_bytes >= 65536` and exact stdout agreement.
The child's after-cleanup reading must remain within 16,384 bytes of baseline.
Historical schema-6 records retain their original contract.

Cleaner timing requires positive `elapsed_nanos`, nonnegative `polls`, at
least 10 ms per completed poll (assuming pinned HotSpot JDK 25 sleep behavior),
at most 2,000 polls, at most 21 s elapsed (20 s deadline plus 1 s slack), and
at most 100 ms for zero polls. Long JVM pauses can exceed plausibility caps.

All 9 host memory readings were 96%. Reservation
`259e543d8eb74f20829e430045573210` reserved a soft 300 s in `shared_other`
and finalized 2.2898902910001198 s; post-run inspection found zero open
reservations.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite ownership \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-parent-delta-control-2026-12-17
```

The clean producer is `ba1e2757b7800d36da26b0d86d381ad99c1b97ad`, built with
`:jmlx-core:writePhase91ProbeClasspath` using Java 25.0.5+11-LTS.
Reports pin Java, compiled classpath bytes and 14 source/native files;
these identities do not attest a reproducible build.

Raw evidence and derived budget receipts remain in the canonical operator-local
archive. Publication copies normalize checkout/home paths and the hostname to
`<checkout>`, `<operator-home>` and `<operator-host>`. Indexes retain original
`producer_sha256` and committed `sha256` values, anchored in the findings.
The findings also pin the shared verifier digest, independently checked in CI.
Receipts are derived excerpts, not ledgers.

See the [parent-delta procedure and limits](../../phase9-1-wp1-async-findings.md#parent-allocation-delta-procedure--2026-12-17).

Merge with a merge commit to preserve the pinned producer ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-parent-delta-control-2026-12-17/verify-evidence.py
```
