# WP1 Schema-7 root-Cleaner control — 2026-12-17

All 2 fresh GPU JVMs passed in both TF32 modes, with 64 repetitions
per case (128 total), using `MATMUL_128`.

All 128 root-Cleaner observations passed with zero baseline/after memory
and pending pre-drop checks. The root suite keeps its original timing
field set under schema 7; it does not require parent-delta fields.

| TF32 | Case | Detection min/median/max (ms) | Polls |
| --- | --- | --- | --- |
| 1 | `cleaner` | 12.412042/15.857042/20.171291 | 1 each |
| 0 | `cleaner` | 12.708208/18.003251/20.357209 | 1 each |

Timing includes GC, sleep and checks, with one-poll resolution. It does
not measure Cleaner action duration or locate reclamation within that
window. Owner-thread synchronization and an independent valid request
must pass before each observation is printed.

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

All 3 host memory readings were 96%. Reservation
`13d4f2c5ad104124b0e6d5b77f181b69` reserved a soft 300 s in `shared_other`
and finalized 2.9022389159999875 s; post-run inspection found zero open
reservations.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-parent-delta-root-control-2026-12-17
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
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-parent-delta-root-control-2026-12-17/verify-evidence.py
```
