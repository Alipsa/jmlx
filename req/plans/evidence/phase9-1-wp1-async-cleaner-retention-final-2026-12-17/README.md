# WP1 retained-parent final-constructor run — 2026-12-17

Both fresh GPU JVMs passed, with 64 repetitions per TF32 mode under schema 8.
Each JVM retained the same parent and original input throughout its run.
All 128 observations measured one registered child holder before dropping
references and zero after actual Cleaner cleanup, with scope collection,
4 MB witness reclamation and an exact original-parent-input matmul check.
Pre-parent memory was always zero; baseline and after-cleanup readings stayed
at 65,536 bytes. Every pre-drop check was pending and every observation took
one GC/sleep/memory/count poll. Verification outputs were explicitly closed.

| TF32 | Pending before drop | Detection min/median/max (ms) | Holders before/after |
| --- | --- | --- | --- |
| 1 | 64/64 | 12.758042/18.281979/20.161000 | 1/0 each |
| 0 | 64/64 | 14.142375/18.914729/19.881334 | 1/0 each |

The final constructor attaches a child holder before registering its Cleaner,
so an immediately eligible scope cannot clean before insertion. Registration
failure closes the holder and removes its attachment. The callback captures
only holders, cleans the child and releases its monitor before detaching from
the parent. Cascades keep the existing lock order. Full core verification
passed again after this constructor change. The earlier 16-JVM scope/control
run remains separately pinned to its original producer.

Timing still includes GC, sleep and checks and has one-poll resolution. These
runs do not locate reclamation within that window, prove cleanup before GPU
completion, measure total Java heap or establish every possible race/backend
lifetime. General async/Cleaner qualification remains open.

The measured `registered_children` and `remaining_children` fields must be 1
and 0 and agree exactly with stdout. Baseline/pre-parent readings must remain
constant across repetitions. Parent allocation delta must be at least 65,536
bytes, with after-cleanup memory within 16,384 bytes of baseline. Timing
requires positive elapsed nanoseconds, nonnegative polls and at least 10 ms
per completed poll (assuming pinned HotSpot JDK 25 sleep behavior). Caps are
21 s elapsed (20 s deadline plus 1 s slack), 2,000 polls, and 100 ms for zero
polls; long JVM pauses can exceed them. `collected_scopes` and
`parent_verified` remain case identity/assertion fields.

All 3 host memory readings were 96%. Reservation
`7b7025aaf44547039484cdd686d07cbe` reserved a soft 300 s in `shared_other`
and finalized 3.1123332909992314 s. Post-run inspection found zero open
reservations.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner-retention \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-retention-final-2026-12-17
```

The clean producer is `bf66b5e88c4cbee2376ec7097303b6a14b3c3631`, built with
`:jmlx-core:writePhase91ProbeClasspath` using Java 25.0.5+11-LTS. The report
pins Java, compiled classpath bytes and 15 source/native files, including the
test-only count adapter. These identities do not attest a reproducible build.

Raw files and derived receipts remain in the canonical operator-local archive.
Publication normalizes checkout/home paths and the hostname to `<checkout>`,
`<operator-home>` and `<operator-host>`. Indexes retain `producer_sha256` and
committed `sha256` digests, anchored in the findings. The shared verifier and
launcher are separately pinned and checked during verification and in CI.
Budget receipts are derived excerpts, not ledgers.

Merge with a merge commit to preserve pinned producer ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-retention-final-2026-12-17/verify-evidence.py
```
