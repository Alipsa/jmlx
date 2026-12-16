# WP1 observed Cleaner reclamation — 2026-12-16

Both fresh GPU JVMs passed, with 64 repetitions per precision mode, using
`MATMUL_128`. Each repetition required scope collection, a visible native
witness allocation and active memory returning within 16,384 bytes of its
baseline; it then synchronized on the owner thread and checked a separate
valid matmul. The baseline and after-cleanup readings were zero in every
repetition.

| TF32 | Pending before drop | Before-drop bytes | After-cleanup bytes |
| --- | --- | --- | --- |
| 1 | 64/64 | 4210696 | 0 |
| 0 | 64/64 | 4341768 | 0 |

No scope is explicitly closed on the success path. The probe observes the
real Cleaner through collection plus memory reclamation, rather than a
second Cleaner registration. `scope_collected: true` records the successful
weak-reference-clearing assertion before the marker is printed; it is not an
independent observation at print time. Cleanup elapsed time and GC/sleep poll
counts were not recorded. Those measurements require a follow-up producer/run.
The 4 MB witness is separate from the enqueued graph and remains owned by the
abandoned scope's handle.

Pending-before-drop observations do not establish that the Cleaner freed
anything before GPU completion. These are finite observations of one root
scope and one graph, not general Cleaner thread-safety or production async
qualification. See the [procedure and limitations](../../phase9-1-wp1-async-findings.md#cleaner-observation-procedure).

The clean feature-branch producer is `efa7cdad12d761a625a4630dff38d1c2cecdea60`,
rebuilt with `:jmlx-core:writePhase91ProbeClasspath`; Java is 25.0.5+11-LTS.
All 3 memory readings were 95%. Reservation
`b124bc6eb3b6454da05ad70446e66e60` reserved a soft 300 s in `shared_other`
and finalized 2.90942725000059 s. The receipt inspection found
zero open reservations; its excerpt is derived evidence, not a ledger.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --suite cleaner \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-cleaner-2026-12-16-cleaner
```

Raw producer files and the derived receipt remain in that operator-local
archive. Publication copies replace checkout/home paths and the hostname with
`<checkout>`, `<operator-home>` and `<operator-host>`. `index.json` records
original `producer_sha256` and committed `sha256` digests; its digest is
anchored in the findings. The report pins the JVM, compiled classpath and
14 source/native files, including the Cleaner holder and memory-counter
fixture. The test resources directory was absent and is recorded as such.
Executable-byte identities do not attest a reproducible build.

Merge this evidence PR with a merge commit to preserve its producer ancestry.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-cleaner-2026-12-16/verify-evidence.py
```
