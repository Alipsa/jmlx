# WP1 Schema-6 root-Cleaner control — 2026-12-17

All 2 fresh GPU JVMs passed, with 64 repetitions per case in
both TF32 modes (128 repetitions total), using `MATMUL_128`.

All 128 observations passed the root-scope collection and native-memory
guards. Every baseline and after-cleanup reading was zero; each
pre-drop availability check was pending. This control retains the
schema-5 observation field set under schema 6.

| TF32 | Case | Before-drop bytes | Detection min/median/max (ms) | Polls |
| --- | --- | --- | --- | --- |
| 1 | `cleaner` | 4210696 | 13.540375/16.999021/21.120334 | 1 each |
| 0 | `cleaner` | 4341768 | 13.771500/18.139375/20.219209 | 1 each |

Each interval includes GC, a 10 ms sleep and checks. It measures detection
delay after helper return, with one-poll resolution; it cannot locate
reclamation within that interval or establish cleanup before GPU completion.
The owner thread explicitly synchronizes and runs a separate valid request
before printing each observation. The child case also checks its retained
parent after the detection interval and before synchronization.

All 3 host memory readings were 95–95%. Reservation
`6be29248feef4eb9a27650082c1a5c9c` reserved a soft 300 s in `shared_other`
and finalized 2.945173625000052 s. Post-run inspection found zero
open reservations.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-scopes-root-control-2026-12-17
```

The clean producer is `f0de773b31967041f9b57c1f23eb44019787515f`, built with
`:jmlx-core:writePhase91ProbeClasspath` using Java 25.0.5+11-LTS.
Schema 6 requires suite/workload identities, exact case sets and stdout
agreement. Cleaner timing requires positive `elapsed_nanos`, nonnegative
`polls`, at least 10 ms per completed poll (assuming pinned HotSpot JDK 25
sleep behavior), at most 2,000 polls, at most 21 s elapsed (20 s deadline
plus 1 s slack), and at most 100 ms for zero polls. Long JVM pauses can
exceed these plausibility caps. New child/tree observations additionally
require exact `collected_scopes` and `parent_verified` fields; historical
suites keep their original field sets. The report pins Java, compiled
classpath bytes and 14 source/native files. Executable identities do not
attest a reproducible build.

Raw producer files and derived receipts remain in the canonical operator-local
archive. Publication copies replace checkout/home paths and the hostname with
`<checkout>`, `<operator-home>` and `<operator-host>`. `index.json` records
original `producer_sha256` and committed `sha256` digests; its digest is anchored
in the findings. Budget receipts are derived excerpts, not ledgers.

Merge this PR with a merge commit to preserve the pinned producer ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-scopes-root-control-2026-12-17/verify-evidence.py
```
