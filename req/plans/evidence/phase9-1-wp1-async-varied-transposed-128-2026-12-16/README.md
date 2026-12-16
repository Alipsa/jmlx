# WP1 async varied graph: `TRANSPOSED_128` — 2026-12-16

All eight fresh GPU JVMs passed from clean feature-branch producer
`d48fb6a2d8cb488969e5df5676c8784464ff5f5b` after rebuilding the probe classpath.
Each case ran 64 repetitions in both TF32 modes with Java 25.0.5+11-LTS.
See the [workload definitions and limitations](../../phase9-1-wp1-async-findings.md#selectable-graph-workloads).

| Case | TF32=1 pending/total | TF32=0 pending/total |
| --- | --- | --- |
| inputs | 64/64 | 64/64 |
| output | 64/64 | 64/64 |
| parent | 64/64 | 64/64 |
| vector | Not observed | Not observed |

Availability is observed immediately before close. Completion may race the
close; these counts do not prove release-before-completion in every repetition.
Vector/inputs cases check every output element; output/parent cases synchronize
and check a separate valid request because their closed output cannot be read.
Every case checks the separate valid request after every repetition.
No production async API or optimization is qualified by this run.

All nine memory readings were 95%. Reservation `f5ddd3c1dd304390915dc90f15948d45`
reserved a soft 300 s in `shared_other` and finalized
2.5516943750008068 s. The receipt inspection found zero open
reservations. Its ledger excerpt is derived evidence, not a replacement ledger.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --workload TRANSPOSED_128 \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-varied-2026-12-16-transposed_128
```

Original producer bytes and the derived receipt remain in that operator-local
archive. Publication copies replace checkout/home paths and the hostname with
`<checkout>`, `<operator-home>` and `<operator-host>`. `index.json` records
original `producer_sha256` and committed `sha256` digests. The findings document
anchors the index digest. The test resources directory was absent and is
recorded as `absent-directory`. Executable-byte identities do not attest a
reproducible build.

Verify without native execution (also supports `python3 -O`):

```sh
python3 req/plans/evidence/phase9-1-wp1-async-varied-transposed-128-2026-12-16/verify-evidence.py
```
