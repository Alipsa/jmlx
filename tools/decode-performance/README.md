# Decode performance preparation (Phase 9.1 WP0)

`v1/` is the preparatory workload/environment copy required by WP0 step 2 in
[the plan](../../req/plans/phase9-1-plan.md). It is **unfrozen**. No benchmark worker
or native optimization is launched by this directory's tools.

The workload, requirement locks, distribution list and installed `mlx_lm` source
digests are byte-for-byte copies of the frozen Phase 8.2 inputs. `protocol.json`
records each original path and full SHA-256, including the workload manifest digest
`e8c7730178a2e8f1bf1ace461db14119d2394fff4f60fa90deca34ef4857a270`.
The copied workload retains its original schema, dates, qualification claims and
worker-source pins as **historical** data. Those claims do not qualify 9.1.
Checkpoint revisions, file sizes/hashes/licenses, prompt IDs and digests, lengths,
controlled/stock contracts and request counts are unchanged. No download is needed
for protocol validation. Frozen Phase 8.2 files and its environment are unmodified.

The preparatory Python selection reuses `tools/decode-baseline/.venv`, with MLX and
Metal 0.32.4 and `mlx-lm` 0.32.2. The copied source manifest describes the complete
202-file installed `mlx_lm` Python source set. Reuse requires the historical verifier,
which checks the source set and hashes before importing it. This selection agrees
with the [preparatory runtime record](../../req/plans/evidence/phase9-0-2026-12-06/README.md).
It may change following the final pairing recheck; a changed environment must get a
separate versioned selection rather than altering the historical environment.

Offline verification and tests (Python 3.9+, no MLX or Java required):

```sh
python3 tools/decode-performance/protocol.py
python3 scripts/tests/test_decode_performance_protocol.py
```

Verify the actual selected environment on Apple Silicon macOS before qualification:

```sh
python3 tools/decode-performance/protocol.py && ./tools/decode-baseline/verify.sh
```

This verifies the historical environment in place; it neither installs packages nor
creates an independent venv. The input check alone does not inspect installed packages,
staged libraries, checkpoint bytes or loaded runtime images.

Generate a session plan to stdout (all eight combinations of kind/session/precision
are supported):

```sh
python3 tools/decode-performance/protocol.py --kind baseline --session 1 --precision 1
python3 tools/decode-performance/protocol.py --kind comparison --session 2 --precision 0
```

`jmlx-decode-performance-session-plan-1` is a planning schema, **not an executable
job or worker report schema**. It records the protocol digest, explicit requested
precision, finite worker/cell/session limits, reservation budgets and every planned
worker's arm/block/cell, prompt digest, block order and immediately preceding worker
identity. The predecessor crosses block and cell boundaries and is null only at the
start of a session. These are planned orders; future raw reports must retain actual
execution order and host observations. Generating a plan refuses an inherited
`MLX_DISABLE_COMPILE`, including an empty value. Plans also declare
`required_unset_env: ["MLX_DISABLE_COMPILE"]`; the future launcher and every worker
must enforce that requirement against their own environment before native initialization.
The planner's check alone cannot establish the environment of a later worker.

The baseline plans alternate B/P and P/B across six blocks. Comparison plans retain
the five-worker order from §6. Session 2 reverses cells and each block's workers;
the same schedules apply separately to both precision modes. A complete baseline
session has 108 workers; a comparison session has 270. Both retain nine cells, one
first request, five warmups, twenty measured requests and 128 emitted tokens.
The protocol records the §7 statistical definitions and 160-hour ceiling (48 baseline,
96 comparison, 16 shared). This tool does not enforce elapsed deadlines or account for
device reservations because it executes no measurements.

The statistical definitions remain descriptive text at this preparatory stage. Before
freeze, implement machine-checkable metric definitions with a summary verifier that
recomputes aggregates and tests the §7 acceptance rules; editing text alone cannot qualify
an implementation or change the reviewed measurement contract.

Before baseline collection, WP0 still needs versioned job/report schemas and a launcher
that enforces deadlines and durable cumulative reservation accounting across retries;
dense/quantized/MoE qualification under both requested precision settings; separate stock
divergence records; metric implementations and verification; the slowest-cell pilot;
and the unconditional newly dated pairing recheck immediately before the freeze.
9.0 remains open. Freeze the final identities, schemas and schedules after those gates,
then collect all four no-change baseline sessions before WP3. Preparatory plans and
pilots cannot substitute for acceptance sessions. Reuse compatible historical harness
code only after preserving or explicitly versioning its measurement boundaries.
