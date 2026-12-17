# WP1 Cleaner detection timing — 2026-12-16

Both fresh GPU JVMs passed, with 64 repetitions per precision mode, using
`MATMUL_128`. All 128 repetitions passed the scope-collection assertion and
native-memory-drop guard. Baseline and after-cleanup readings were always
zero; every pre-drop availability check was pending and every observation
required one GC/sleep/memory-read poll.

| TF32 | Detection minimum (ms) | Median (ms) | Maximum (ms) | Polls |
| --- | --- | --- | --- | --- |
| 1 | 12.523916 | 16.555479 | 19.472500 | 1 each |
| 0 | 14.909334 | 18.2649795 | 21.373875 | 1 each |

Before-drop active-memory readings were 4,210,696 bytes in TF32=1 and
4,341,768 bytes in TF32=0. The unqueued 4 MB witness remains owned by the
abandoned scope's handle. No scope is explicitly closed on the success path;
collection alone cannot satisfy the memory-drop guard. The owner thread then
synchronizes and checks a separate valid matmul after each observation.

The monotonic interval starts immediately after the helper returns without
strong scope/array references and ends after the polling loop, before stream
synchronization and the follow-up matmul. Each completed GC, 10 ms sleep and
memory read counts as one poll. These intervals include GC, sleep and checks;
they measure detection delay, not Cleaner execution duration or exact time
from last strong reference to reclamation. Neither pending-before-drop nor
this timing establishes that cleanup preceded GPU completion. See the
[procedure and limitations](../../phase9-1-wp1-async-findings.md#cleaner-detection-timing-procedure).

All 3 host memory readings were 96%. Reservation
`5501ccbbda1d4829a8ec6756f4001a17` reserved a soft 300 s in `shared_other`
and finalized 2.9909045829990646 s.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-timing-2026-12-16-cleaner
```

The clean producer is `ff00f9312385c417dc370fc1dfcb5f462f497216`, built with
`:jmlx-core:writePhase91ProbeClasspath` using Java 25.0.5+11-LTS. Schema 5
requires the suite and workload identities and, for Cleaner observations,
positive `elapsed_nanos` and nonnegative `polls` matching stdout, with at least
10 ms per completed poll. Plausibility limits cap elapsed time at 21 s (the
20 s deadline plus 1 s slack), polls at 2,000, and zero-poll intervals at 100 ms.
The report
pins Java, compiled classpath bytes and 14 source/native files. The test
resources directory was absent and is recorded as such. Executable-byte
identities do not attest a reproducible build.

Raw producer files and derived receipts remain in the canonical operator-local
archive. Publication copies replace checkout/home paths and the hostname with
`<checkout>`, `<operator-home>` and `<operator-host>`. `index.json` records
original `producer_sha256` and committed `sha256` digests; its digest is anchored
in the findings. Budget receipts are derived excerpts, not ledgers. The
post-run inspection found zero open reservations.

Merge this PR with a merge commit to preserve the pinned producer's ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-timing-2026-12-16/verify-evidence.py
```
