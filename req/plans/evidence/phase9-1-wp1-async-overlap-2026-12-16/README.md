# WP1 async ownership with pending-at-close observations — 2026-12-16

All eight fresh GPU JVMs passed from clean merged producer
`753b25e3cef2f17ec136d4609b51549d1ad8798d`, rebuilt with
`./gradlew :jmlx-core:writePhase91ProbeClasspath`. Each case ran 64 repetitions
on 128×128 float32 matrices, then checked an independent valid request after
each repetition. Both precision modes used Java 25.0.5+11-LTS.

| Case | TF32=1 pending/total | TF32=0 pending/total |
| --- | --- | --- |
| inputs | 64/64 | 64/64 |
| output | 64/64 | 64/64 |
| parent | 64/64 | 64/64 |
| vector | Not observed | Not observed |

The probe observed output unavailability immediately before closing input
handles, the output handle or the parent scope, respectively. All 384 such
observations were pending. Completion can race the subsequent close: these
point-in-time observations do not prove that every release preceded completion.
See the [source review and remaining limitations](../../phase9-1-wp1-async-findings.md).
No production async API or optimization is qualified by this run.

This is the first executed schema-2 evidence bundle. Its report records the
pending/total counts and pins the Java executable, probe class, all classpath
directory files, classpath JARs and ten native/source files. The test
resources directory was absent and is recorded as `absent-directory`. It
records the screened inherited environment and both precision overrides. The verifier requires the counts and their matching stdout markers.
These are executable-byte identities, not a reproducible-build attestation.

All nine memory readings were 95%. Reservation
`3238be6418c84b6c957f4c3dfdaa4c3e` reserved a soft 300 s in `shared_other`
and finalized 2.342147125000338 s. The receipt inspection found zero open
reservations. The ledger excerpt is derived evidence, not a replacement ledger.

The exact command was:

```sh
python3 -I tools/decode-performance/async_probe.py \
  --java <operator-home>/.sdkman/candidates/java/25.0.5.0+11-librca/bin/java \
  --classpath build/phase91-probes/core-test-classpath.txt \
  --output <operator-home>/jmlx-evidence-archive/phase9-1/wp1-async-overlap-2026-12-16
```

The original producer bytes and derived receipt remain in that operator-local
archive. Committed text replaces the checkout and home paths with `<checkout>`
and `<operator-home>`; `index.json` records both original and committed digests.
The findings document outside this bundle anchors the index digest.

Verify without native execution:

```sh
python3 req/plans/evidence/phase9-1-wp1-async-overlap-2026-12-16/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-overlap-2026-12-16/verify-evidence.py
```

The committed report also replaces the hostname with `<operator-host>`; the
original report digest remains in `index.json` as `producer_sha256`.
