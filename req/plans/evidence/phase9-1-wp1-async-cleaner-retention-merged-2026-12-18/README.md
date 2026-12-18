# WP1 retained-parent merged-code run — 2026-12-18

Both fresh GPU JVMs passed, with 64 repetitions per TF32 mode under schema 8.
The clean producer is merged commit `a9aa159eb906dec139d43319400b31cbb8d0147e`,
including the cleanup hardening from `85e2cdbc`: detachment in `finally`,
suppressed constructor rollback errors, and explicit-close detachment delegated
to the registered action. This supplies GPU evidence for the merged code;
the earlier `bf66b5e8` run remains historical evidence for its own producer.

Each JVM retained the same parent and original input throughout its run.
All 128 observations measured one registered child holder before dropping
references and zero after actual Cleaner cleanup, with scope collection,
4 MB witness reclamation and an exact original-parent-input matmul check.
Pre-parent memory stayed at zero; baseline and after-cleanup readings stayed
at 65,536 bytes. Every pre-drop check was pending and every observation took
one GC/sleep/memory/count poll. Independent follow-up requests passed.

| TF32 | Pending before drop | Detection min/median/max (ms) | Holders before/after |
| --- | --- | --- | --- |
| 1 | 64/64 | 13.508292/16.658250/20.033500 | 1/0 each |
| 0 | 64/64 | 14.778208/17.832084/19.496917 | 1/0 each |

Timing includes GC, sleep and checks and has one-poll resolution. This finite
suite does not establish cleanup before GPU completion, all interleavings,
exception-path behavior, or general backend/Cleaner safety. Stream affinity,
delayed failure, compile and pipeline qualification remain open. No production
async API or default enablement is qualified by this run.

The existing schema-8 contract is unchanged: holder counts 1/0; constant
baseline/pre-parent readings; parent allocation delta at least 65,536 bytes;
after-cleanup memory within 16,384 bytes of baseline; and exact agreement of
stdout with all recorded observations. Timing plausibility caps remain 21 s,
2,000 polls, at least 10 ms per poll, and 100 ms for zero polls. The build-only
`:jmlx-core:writePhase91ProbeClasspath` prepared the Java 25.0.5+11-LTS classpath
before execution. The report pins Java, compiled classpath bytes and all 15
source/native files; these identities do not attest a reproducible build.

All three free-memory readings were 96%. Reservation
`d986974934f3477db7df417394963e1b` reserved a soft 300 s in `shared_other`
and finalized 3.116066332999708 s. Post-run inspection found zero open
reservations and verified extension of the previously trusted history head
`15860df341d488c94ccf1e42ded73e7335bf6b4a3ceea8acfb057ab31748b284`.
The new history head is
`a1abc0db079e05db83832eb29530cecbc32d7e8174273490716847e25f5f093e`.
The receipt is a derived excerpt, not a ledger.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner-retention \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-retention-merged-2026-12-18
```

Raw files and the receipt remain in the canonical operator-local archive.
Publication normalizes checkout/home paths and the hostname to `<checkout>`,
`<operator-home>` and `<operator-host>`. The index retains raw `producer_sha256`
and committed `sha256` digests, anchored in the findings. The shared verifier
and this launcher are separately pinned and checked in CI. Historical bundles,
producer pins and raw results remain unchanged.

Merge with a merge commit to preserve pinned producer ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-retention-merged-2026-12-18/verify-evidence.py
```
