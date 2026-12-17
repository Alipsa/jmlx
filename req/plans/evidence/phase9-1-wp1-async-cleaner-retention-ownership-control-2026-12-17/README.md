# WP1 Ownership control — 2026-12-17

All 8 fresh GPU JVMs passed, with 64 repetitions per case in both
TF32 modes (512 total), using `MATMUL_128` under schema 8.

The original vector/input/output/parent cases passed. Inputs/output/parent
recorded 64/64 pending-at-close in both precision modes. This suite checks
explicit ownership behavior; it does not observe Cleaner execution.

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

All 9 host memory readings were 96–96%. Reservation
`b96e3f0125ce42ee9664052882f16e24` reserved a soft 300 s in `shared_other`
and finalized 2.2033093749996624 s; post-run inspection found zero open
reservations.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite ownership \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-retention-ownership-control-2026-12-17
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
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-retention-ownership-control-2026-12-17/verify-evidence.py
```
