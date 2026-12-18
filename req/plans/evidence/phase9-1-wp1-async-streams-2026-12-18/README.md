# WP1 stream-affinity run — 2026-12-18

All eight fresh GPU JVMs passed: owner, successive workers, foreign platform
thread and virtual thread, each in both TF32 modes. Clean producer
`e1a0ad6ee98b27ac0e5a2471f010c4d5854a8307` was built with
`:jmlx-core:writePhase91ProbeClasspath` using Java 25.0.5+11-LTS.
The report uses schema 9 and pins the executable, complete compiled classpath
bytes and 21 source/native files. No production Java API or native pin changed.

| Case (per precision mode) | Observations | Rejections | Java owner / native stream |
| --- | --- | --- | --- |
| owner | 64 | 0 | main 3 / 1 |
| successive workers | 128 | 0 | worker 1: 35 / 2; worker 2: 36 / 3 |
| foreign platform thread | 64 | 320 | main 3 / 1; accessing threads differ |
| virtual thread | 64 | 384 | main 3 / 1; accessing threads differ |

The two precision modes recorded the same identities in their separate JVMs;
those numbers are local observations, not a requirement on later JVM launches.
The owner, submission and completion Java IDs match by construction within one
synchronous call chain. They are retained for trace-format consistency, not
independent evidence of affinity. Across all 640 request observations, the probe
verified child/root stream inheritance, explicitly synchronized
and checked every 128×128 FLOAT32 ones-matmul element exactly. Main initialized
and evaluated first and remained usable after both workers exited. Workers
were strictly successive, preserving one MLX-using thread at a time.

The 1,408 expected guard rejections cover enqueue, scope-based synchronization,
synchronous eval, child creation and scope close on another platform or virtual
thread; virtual threads also reject root creation. Counts reflect successfully
observed expected exceptions. No native handle was extracted on these rejected
threads. After every rejection group, the owner evaluated the original graph
and an independent request. The accessing-thread kind was checked in Java.

`PHASE91_STREAM_MAIN` records the main Java thread ID and native stream index.
Each `PHASE91_STREAM_OBS` records iteration, worker, owner/submit/completion/access
Java thread IDs, native stream index, rejection count and virtual-thread flag.
The report must agree with stdout exactly. The verifier rejects missing or
duplicate observations, wrong iteration/worker order, changing identities,
inconsistent owner/submit/completion trace fields, reused worker/main streams,
wrong access-thread identity, rejection count or thread kind. Negative parser
tests exercise both runner and verifier copies. Verifier subprocess tests also
alter stdout and report consistently and require rejection under normal Python
and `python -O`.

Source review is in the [findings](../../phase9-1-wp1-async-findings.md#stream-affinity-procedure--2026-12-18).
Java thread IDs describe caller boundaries, not OS IDs or GPU execution threads.
These finite serialized schedules do not qualify concurrent native callers,
raw FFM guard bypass, arbitrary graphs, delayed-failure recovery, compilation
or pipeline state. The production async facade remains unqualified. Matching
source tags and executable hashes do not attest a reproducible wheel/build.

All nine free-memory readings were 95%. Reservation
`3829741a2c8a46bd908632273b9fd038` reserved a soft 300 s in `shared_other`
and finalized 2.157535958000153 s. Inspection found zero open reservations
and verified extension of trusted history head
`a1abc0db079e05db83832eb29530cecbc32d7e8174273490716847e25f5f093e`.
The new head is
`ae78cb268b46f1a59e859c7c9cf589ffeb77042d354477635676dbcb95a5c00d`.
The receipt is a derived excerpt, not a ledger. The existing worker timeout is
30 s; helper-thread joins share a 20 s deadline per JVM. Memory gates remain
50% pre-launch and 40% after each worker.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite streams \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-streams-2026-12-18
```

An [eight-JVM ownership control](../phase9-1-wp1-async-streams-ownership-control-2026-12-18/README.md)
also passed from the same clean producer. Raw files and receipts remain in the
canonical operator-local archive. Publication normalizes checkout/home paths
and hostname to `<checkout>`, `<operator-home>` and `<operator-host>`; the index
retains raw `producer_sha256` and committed `sha256` digests anchored in the
findings. The shared verifier and launcher are separately pinned and CI-checked.
Historical report contracts and producer pins remain intact.

Merge with a merge commit to preserve pinned producer ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-streams-2026-12-18/verify-evidence.py
```
