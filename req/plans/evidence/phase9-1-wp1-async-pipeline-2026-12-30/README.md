# Pipeline request state — 2026-12-30

**Superseded** by the [run with the forward in flight](../phase9-1-wp1-async-pipeline-overlap-2026-12-30/README.md). In
this run the successor's forward pass was evaluated before it was enqueued, so
only token selection was asynchronous and no overlap was possible.

Clean producer: `57a267381e6122c8d34eb69bfc417268b6c21ac0`. Twelve fresh GPU JVMs passed, 768
iterations: a two-step greedy pipeline ending by token limit, EOS, stop token,
cancellation, listener failure and a poisoned step in flight, in both TF32
modes. Every outcome matched synchronous generation on the synthetic Mistral
checkpoint. The absence of overlap follows from that construction.

See the [procedure, results and limits](../../phase9-1-wp1-pipeline-findings.md).

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-pipeline-2026-12-30`.
The publication copy normalizes home, checkout, Java and host paths/names. The
index retains raw and normalized file hashes.

```sh
python3 req/plans/evidence/phase9-1-wp1-async-pipeline-2026-12-30/verify-evidence.py
python3 -O req/plans/evidence/phase9-1-wp1-async-pipeline-2026-12-30/verify-evidence.py
```

Merge this branch with a merge commit to preserve producer-source ancestry.
