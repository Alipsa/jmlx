# WP1 Parent allocation delta — 2026-12-17

All 4 fresh GPU JVMs passed in both TF32 modes, with 64 repetitions
per case (256 total), using `MATMUL_128`.

All 256 observations passed the collection and native-memory guards.
Every child observation recorded `pre_parent_bytes=0`, baseline 65,536
bytes and after-cleanup memory 65,536 bytes. This enforces a material
parent allocation increase, rather than accepting an unrelated high
baseline. The original parent input also produced an exact matmul result
after child cleanup. Each repetition then explicitly closed its parent.
Whole-tree observations reclaimed both 4 MB witnesses and returned active
memory to zero. Neither abandoned scope was explicitly closed on success.

| TF32 | Case | Pending before drop | Before-drop bytes |
| --- | --- | --- | --- |
| 1 | `cleaner-child` | 63/64 | 4276232 |
| 1 | `cleaner-tree` | 64/64 | 8224776 |
| 0 | `cleaner-child` | 64/64 | 4407304 |
| 0 | `cleaner-tree` | 64/64 | 8355848 |

One TF32=1 child observation was already complete at its pre-drop check;
the other 255 observations were pending. These checks do not establish
whether work remained pending during cleanup.

Cleaner-closed child holders remain in a live parent's children set until
that parent closes. A long-lived parent can therefore accumulate Java-heap
state. This probe uses a fresh parent per repetition and cannot detect that
retention. A future retained-parent probe needs a child-count test hook.
The tree case cannot distinguish parent-first cascading cleanup from
independent Cleaner actions. General Cleaner safety and production API
qualification remain open.

| TF32 | Case | Detection min/median/max (ms) | Polls |
| --- | --- | --- | --- |
| 1 | `cleaner-child` | 13.356125/16.019604/20.021500 | 1 each |
| 1 | `cleaner-tree` | 13.294375/18.245271/20.480917 | 1 each |
| 0 | `cleaner-child` | 12.904458/17.901395/20.552916 | 1 each |
| 0 | `cleaner-tree` | 14.818125/17.976354/20.060458 | 1 each |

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

All 5 host memory readings were 96%. Reservation
`69c5d49bbc8f46c98bffff26077ef20c` reserved a soft 300 s in `shared_other`
and finalized 6.080572083000334 s; post-run inspection found zero open
reservations.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner-scopes \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-parent-delta-2026-12-17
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
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-parent-delta-2026-12-17/verify-evidence.py
```
