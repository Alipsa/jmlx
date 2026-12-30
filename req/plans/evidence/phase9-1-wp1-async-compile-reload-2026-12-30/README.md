# Compile-memory model reload — 2026-12-30

Clean producer: `f5b592721622e7d1d23ea441a20df230f57e10a7`. Eight fresh GPU JVMs
passed: a compiled and an eager case, on the main thread and on a new platform
worker per cycle, in both TF32 modes. Each completed 64 load, generate and
close cycles of the synthetic Mistral checkpoint with a wrapper capturing its
embedding matrix, for 512 cycles and 1,536 samples. The heap was fixed at
512 MiB and pre-touched.

Every cycle produced the sixteen reference tokens and exact wrapper output.
Model weights were active while loaded, and every after-close active-byte sample
was zero. RSS still rose by 9 to 27 MiB between the first and last after-close
samples, in compiled and eager cases alike, and by 16 to 32 MiB from the
pre-measurement anchor. Worker cases were warmed on the main thread; see the
[review rerun](../phase9-1-wp1-async-compile-reload-review-2026-12-30/README.md).
This establishes no host-memory plateau and no bound for a compiled decoder, which
does not exist.

See the [procedure, results and limits](../../phase9-1-wp1-compile-memory-findings.md#model-reload-execution--2026-12-30).

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-compile-reload-2026-12-30`.
The publication copy normalizes home, checkout, Java and host paths/names. The
index retains raw and normalized file hashes.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-compile-reload-2026-12-30/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-compile-reload-2026-12-30/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry.
