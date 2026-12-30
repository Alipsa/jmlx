# WP1 pipeline request state

This is the first bounded slice of the "pipeline state" probe in the
[Phase 9.1 plan](phase9-1-plan.md). It is test-only code and qualifies no
production pipeline.

## Procedure

`async_probe.py --suite pipeline` (schema 23) runs twelve fresh GPU JVMs: six
cases in both TF32 modes, 64 iterations each. Build its classpath with
`./gradlew :jmlx-models:writePhase91ReloadClasspath` and pass
`build/phase91-probes/reload-classpath.txt` to the launcher. The reservation,
timeout, identities and memory floors are those of the earlier WP1 suites.
`MLX_METAL_FAST_SYNCH` must be absent, as for the Metal failure suite.

Each JVM loads the pinned synthetic Mistral checkpoint. The pipeline keeps one
greedy step in flight: it builds step n+1's forward pass from step n's token as
a device array, submits the whole pass with `mlx_async_eval`, then reads token
n on the host and applies the request policy. The public `DecoderModel.forward`
evaluates its logits and caches before returning, so the probe reaches the pass
through a test-only bridge that skips that boundary. Each submission first
checks that none of its outputs has been evaluated. The token limit is 16 after a six-token prompt, the cache
capacity is exactly 21 positions, and no step is scheduled beyond the limit.
When the request ends, the step in flight is drained: its outputs are
evaluated, the stream is synchronized, and nothing from it is emitted.

| Case | How the request ends at generated step k |
| --- | --- |
| `pipeline-max` | token limit |
| `pipeline-eos` | the reference token at k is the EOS token |
| `pipeline-stop` | the reference token at k is a stop token |
| `pipeline-cancel` | the listener cancels on the token at k |
| `pipeline-listener` | the listener throws on the token at k |
| `pipeline-failure` | as `stop`, with the step in flight poisoned |

k cycles through the generated steps. Each iteration requires the same emitted
tokens and finish reason as the synchronous public `generate` (for a listener
failure, the tokens carried by `GenerationAbortedException`). The cache must
hold the committed positions plus the one discarded position, and its committed
prefix must be bit-equal to a synchronously built cache. A following
sixteen-token request must be exact on both paths, and active memory must stay
within 16,384 bytes of the value before the loop.

The poisoned step adds a failing CPU-stream inverse to its token, the mechanism
of the Metal failure suite. The poison is in token selection; the forward pass
itself does not fail. The probe records which boundary raised the original
cause first:

| Boundary | Where the cause was first raised |
| --- | --- |
| `enqueue` | `mlx_async_eval` of the poisoned step |
| `current` | reading the token of the step that was to be kept |
| `eval` | the drain's `MLX.eval` |
| `synchronize` | the drain's GPU stream synchronization |
| `cpu-synchronize` | the drain's CPU stream synchronization |

With `current`, the kept step's token is lost. The request then ends with the
outcome `SPECULATIVE_FAILURE` and the tokens emitted before it; no token is
assumed in its place. After a rejected enqueue the outputs are not evaluated.
If the drain fails while another failure is propagating, it is attached to that
failure as suppressed.

Each iteration also counts submissions where the previous step's token was
still unavailable after the next step had been enqueued. That count is the
measure of overlap.

## Limits

One request, batch size one, FULL retention, greedy selection, a tiny dense
model. Penalties, log probabilities, sampled selection, text decoding,
scheduler membership changes, other cache policies and Metal command-buffer
errors are not covered. `KVCache` has no rollback: the probe discards the whole
request cache, so a cache that outlives a discarded step is not covered either.

## Behavior found while writing the probe

These came from unrecorded local runs and are not part of an evidence bundle.

- `MLX.eval` of a poisoned step's token can return normally. The drain therefore
  synchronizes the stream as well.
- After `mlx_async_eval` had thrown, `MLX.eval` on that step's token blocked in
  `Event::wait` and did not return within ten minutes. The probe was stopped.

## Execution — 2026-12-30

The [twelve-JVM bundle](evidence/phase9-1-wp1-async-pipeline-2026-12-30/README.md) passed from clean producer
`57a267381e6122c8d34eb69bfc417268b6c21ac0`: 768 iterations. Every iteration matched the synchronous
outcome, every follow-up request was exact, and active memory after each
iteration equalled the anchor of 374,016 bytes. Outside the failure case the
committed KV prefix was bit-equal to the synchronous cache.

Submitted and discarded steps per JVM, the same in both TF32 modes:

| Case | Submitted | Discarded |
| --- | ---: | ---: |
| max | 1,024 | 0 |
| eos | 580 | 60 |
| stop | 580 | 60 |
| cancel | 604 | 60 |
| listener | 604 | 60 |
| failure | 530 | 64 |

A request that ends on the sixteenth token has no step in flight. Drains of an
unpoisoned step took 0.019–0.332 ms and of a poisoned step 0.102–0.974 ms.
These are not latency bounds.

In each TF32 mode the injected cause was raised first by the stream
synchronization 61 times, by `MLX.eval` twice and by the enqueue once. The
evaluation therefore returned normally in most poisoned iterations.

**No overlap was observed.** In all 768 iterations the previous step's token was
already available once the next step had been enqueued. On this tiny model the
step finishes before the host has built and enqueued its successor. This run
shows that a step in flight can be drained and discarded without changing
results. It does not show that pipelining saves any time; that needs a model
whose step outlasts graph construction, and remains open.

Consequences for WP3, within these limits:

- A drain has to synchronize the stream. A successful evaluation of the
  discarded token does not show that the step succeeded.
- After a rejected enqueue, do not wait on that step's outputs.
- Without a cache rollback, discarding a step while keeping its request or
  cohort alive needs a new design. Membership changes in the scheduler are not
  probed.

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-pipeline-2026-12-30`.
Report SHA-256:
`44c3a330f3077695be8ae1bc3e7e3c4e3a610fe11b4a8020604643567b512643`.
Prelaunch and post-worker free memory were 60%. Reservation
`871011c302044d1babe90ef5722e2c65` finalized at
27.463930375000928 seconds in `shared_other`, with
0 open reservations at inspection. Ledger SHA-256:
`d682674a29d4b5c65b2efc61a37398713b9e3fec791e9f1af90db9c225843e70`.
