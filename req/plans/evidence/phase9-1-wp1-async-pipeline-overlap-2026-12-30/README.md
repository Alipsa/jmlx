# Pipeline request state with the forward in flight — 2026-12-30

Clean producer: `ee78841c68e07671ab86f137201e9789554cc4c2`. Twelve fresh GPU JVMs passed, 768
iterations, in both TF32 modes. The whole successor forward pass was enqueued
asynchronously. In one poisoned iteration per mode the kept step's token was
lost and the request ended with `SPECULATIVE_FAILURE`; every other iteration
matched synchronous generation on the synthetic Mistral checkpoint.

See the [procedure, results and limits](../../phase9-1-wp1-pipeline-findings.md).

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-pipeline-overlap-2026-12-30`.
The publication copy normalizes home, checkout, Java and host paths/names. The
index retains raw and normalized file hashes.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-pipeline-overlap-2026-12-30/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-pipeline-overlap-2026-12-30/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry.
