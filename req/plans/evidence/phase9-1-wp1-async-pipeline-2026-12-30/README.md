# Pipeline request state — 2026-12-30

Clean producer: `57a267381e6122c8d34eb69bfc417268b6c21ac0`. Twelve fresh GPU JVMs passed, 768
iterations: a two-step greedy pipeline ending by token limit, EOS, stop token,
cancellation, listener failure and a poisoned step in flight, in both TF32
modes. Every outcome matched synchronous generation on the synthetic Mistral
checkpoint. No overlap between steps was observed, so this shows the drain and
discard behavior and nothing about speed.

See the [procedure, results and limits](../../phase9-1-wp1-pipeline-findings.md).

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-pipeline-2026-12-30`.
The publication copy normalizes home, checkout, Java and host paths/names. The
index retains raw and normalized file hashes.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-pipeline-2026-12-30/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-pipeline-2026-12-30/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry.
