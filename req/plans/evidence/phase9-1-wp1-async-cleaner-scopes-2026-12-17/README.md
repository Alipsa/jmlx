# WP1 Child and parent Cleaner observations — 2026-12-17

All 4 fresh GPU JVMs passed, with 64 repetitions per case in
both TF32 modes (256 repetitions total), using `MATMUL_128`.

All 256 observations passed the collection and native-memory guards, with
64/64 pre-drop availability checks pending in each case/precision.
`cleaner-child` observed child collection while retaining the parent:
baseline and after-cleanup memory were always 65,536 bytes, and the original
parent input produced an exact matmul result after cleanup. The parent
was explicitly closed after recording the observation. `cleaner-tree`
observed both root and child collection and reclamation of their two 4 MB
witnesses; baseline and after-cleanup memory were always zero. Neither
abandoned scope was explicitly closed on the success path.

| TF32 | Case | Before-drop bytes | Detection min/median/max (ms) | Polls |
| --- | --- | --- | --- | --- |
| 1 | `cleaner-child` | 4276232 | 13.956000/16.565708/19.996542 | 1 each |
| 1 | `cleaner-tree` | 8224776 | 14.172834/17.821875/20.476208 | 1 each |
| 0 | `cleaner-child` | 4407304 | 13.763875/18.263645/21.332584 | 1 each |
| 0 | `cleaner-tree` | 8355848 | 15.041375/17.910750/20.831792 | 1 each |

Each interval includes GC, a 10 ms sleep and checks. It measures detection
delay after helper return, with one-poll resolution; it cannot locate
reclamation within that interval or establish cleanup before GPU completion.
The owner thread explicitly synchronizes and runs a separate valid request
before printing each observation. The child case also checks its retained
parent after the detection interval and before synchronization.

The whole-tree case cannot distinguish parent-first cascading cleanup from
independent Cleaner actions. A child strongly references its parent, so
a reachable child prevents parent collection. Neither case qualifies
general Cleaner thread safety or a production async API. Cleaner-closed child
holders remain in a live parent's children set until that parent closes, so a
long-lived parent can accumulate Java-heap state. Each repetition here closes
its own parent; this run does not test that accumulation.

`collected_scopes` and `parent_verified` are case identity/assertion fields,
not separately measured counters: all expected weak references must clear, and
failed parent checks throw before printing an observation. This schema-6 run
checks only an absolute parent baseline, which unrelated allocations could
satisfy; it does not record a pre-parent allocation delta. See the
[procedure and limits](../../phase9-1-wp1-async-findings.md#child-and-parent-cleaner-procedure--2026-12-17).

All 5 host memory readings were 95–96%. Reservation
`d3db8314e2e0423fb379a1fa0bc20930` reserved a soft 300 s in `shared_other`
and finalized 6.2667638750001515 s. Post-run inspection found zero
open reservations.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner-scopes \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-scopes-2026-12-17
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
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-scopes-2026-12-17/verify-evidence.py
```
