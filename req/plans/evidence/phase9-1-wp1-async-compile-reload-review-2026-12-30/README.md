# Compile-memory model reload, review rerun — 2026-12-30

Clean producer: `aaaf3f25739126372efc871ec7d1a2788ae9e01c`. This repeats the
[first reload bundle](../phase9-1-wp1-async-compile-reload-2026-12-30/README.md)
after two probe changes: worker cases now warm up on a worker, and the live
sample must cover the captured embedding as well as the model. Eight fresh GPU
JVMs passed, 512 cycles and 1,536 samples.

RSS rose by 18 to 37 MiB from the pre-measurement anchor to the last
after-close sample, of which 5 to 14 MiB came before the first one. No
host-memory plateau is established.

See the [results and limits](../../phase9-1-wp1-compile-memory-findings.md#model-reload-review-execution--2026-12-30).

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-compile-reload-pr167-review-2026-12-30`.
The publication copy normalizes home, checkout, Java and host paths/names. The
index retains raw and normalized file hashes.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-compile-reload-review-2026-12-30/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-compile-reload-review-2026-12-30/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry.
