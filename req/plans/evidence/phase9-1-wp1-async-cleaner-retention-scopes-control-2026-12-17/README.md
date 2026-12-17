# WP1 Scope-tree control — 2026-12-17

All 4 fresh GPU JVMs passed, with 64 repetitions per case in both
TF32 modes (256 total), using `MATMUL_128` under schema 8.

The existing Cleaner cases passed with their original per-case contracts.
Child baselines/after readings were 65,536 bytes; root/tree readings were
zero. Scope-tree cases create a fresh parent per child repetition and do
not test accumulation under one parent. This run uses the production
cleanup fix, while historical evidence remains unchanged.

| TF32 | Case | Pending before drop | Detection min/median/max (ms) | Polls |
| --- | --- | --- | --- | --- |
| 1 | `cleaner-child` | 64/64 | 14.808000/16.414687/17.154917 | 1 each |
| 1 | `cleaner-tree` | 64/64 | 14.023709/16.163542/16.927708 | 1 each |
| 0 | `cleaner-child` | 64/64 | 14.159416/16.346896/16.799166 | 1 each |
| 0 | `cleaner-tree` | 64/64 | 13.288917/16.178604/16.590625 | 1 each |

These intervals have one-poll resolution. Pending-before-drop checks do not
establish whether work was still pending when cleanup ran. Owner-thread
synchronization and an independent valid request pass before success prints.

Schema 8 adds measured `registered_children` and `remaining_children` only
to the retained-parent case, requiring 1 and 0, with exact stdout agreement.
Baseline/pre-parent readings must remain constant within its worker. Parent
allocation delta must be at least 65,536 bytes and the original parent input
must remain usable. Existing `collected_scopes` and `parent_verified` are
case identity/assertion fields. Other suites retain their observation keys.

Cleaner timing requires positive elapsed nanoseconds, nonnegative polls, at
least 10 ms per completed poll (assuming pinned HotSpot JDK 25 sleep behavior),
at most 2,000 polls, at most 21 s elapsed (20 s deadline plus 1 s slack), and
at most 100 ms for zero polls. Long JVM pauses can exceed plausibility caps.

All 5 host memory readings were 96–96%. Reservation
`02a8a943ada6437786c8b9ba2e7aaacc` reserved a soft 300 s in `shared_other`
and finalized 5.637719708000077 s; post-run inspection found zero open
reservations.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner-scopes \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-retention-scopes-control-2026-12-17
```

The clean producer is `57f3c706f6a6660c44e0b11d99a6b78ed92eec2d`, built with
`:jmlx-core:writePhase91ProbeClasspath` using Java 25.0.5+11-LTS.
Reports pin Java, compiled classpath bytes and 15 source/native files, including
the test-only child-count adapter. These identities do not attest a reproducible
build. Production callbacks capture only holders and detach after releasing
the child monitor; parent cascades retain their existing lock order.

Raw files and derived receipts remain in the canonical operator-local archive.
Publication replaces checkout/home paths and the hostname with `<checkout>`,
`<operator-home>` and `<operator-host>`. Indexes retain original `producer_sha256`
and committed `sha256` values, anchored in the findings. The shared verifier
and bundle launcher have separate findings pins, enforced during verification
and independently in CI. Receipts are derived excerpts, not ledgers.

See the [procedure and limitations](../../phase9-1-wp1-async-findings.md#retained-parent-cleanup-procedure--2026-12-17).

Merge with a merge commit to preserve pinned producer ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-retention-scopes-control-2026-12-17/verify-evidence.py
```
