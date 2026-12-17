# WP1 Retained-parent cleanup — 2026-12-17

All 2 fresh GPU JVMs passed, with 64 repetitions per case in both
TF32 modes (128 total), using `MATMUL_128` under schema 8.

Each JVM kept one parent and its original input alive across all 64
repetitions. Every observation recorded one registered child holder before
dropping references and zero after real GC/Cleaner cleanup. Registration
was sampled while the child remained strongly reachable. Polling waited
for detachment as well as weak-reference clearing and native reclamation.
Pre-parent memory was always zero; baseline and after-cleanup memory were
always 65,536 bytes. The parent input produced an exact matmul result after
each cleanup, and the verification result was immediately closed. The
parent itself was closed only after all 64 observations.

This checks the holder collection that previously grew under a live parent.
It does not measure total Java heap or prove all possible cleanup schedules.
General Cleaner/backend safety and cleanup before GPU completion remain
open. Detection timing still includes GC, sleep and checks.

| TF32 | Case | Pending before drop | Detection min/median/max (ms) | Polls |
| --- | --- | --- | --- | --- |
| 1 | `cleaner-retained-parent` | 64/64 | 14.034625/15.894666/16.748250 | 1 each |
| 0 | `cleaner-retained-parent` | 64/64 | 13.471250/16.193979/17.124666 | 1 each |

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

All 3 host memory readings were 96–96%. Reservation
`f902b26783c549418c1121289de0e243` reserved a soft 300 s in `shared_other`
and finalized 2.8080462079960853 s; post-run inspection found zero open
reservations.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner-retention \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-retention-2026-12-17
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
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-retention-2026-12-17/verify-evidence.py
```
