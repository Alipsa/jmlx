# Phase 9.1 WP3 — first pipelined decode slice findings

This record covers WP3's first slice as bounded by
[WP1 amendment, Decision 3](phase9-1-plan.md#decision-3--first-pipeline-scope-and-speculative-failures):
one request, greedy, FULL retention, no penalties or log probabilities, no
scheduler. Production commit for the overlap run below is clean producer
`1f13fe22f4b8d1494bb5ca131c74864cb9e36a70`. The later branch commit adds only a
rejected-successor-enqueue drain guard (`unsafeToEvaluate = true`, a failure path
never reached in these zero-failure runs), a `UnaryOperator` import cleanup and
docs/evidence; the clean-run loop that the probe exercised is unchanged.

## Landed scope and contracts

- **Public options API:** `DecodeExecutionOptions` (immutable, private constructor,
  `defaults()` and `synchronous()` both returning both flags `false` during
  development) and `GenerationRequest.withExecutionOptions` / `executionOptions()`.
  `withImages` and `withCachePolicy` retain `executionOptions`; `GenerationConfig`,
  `GenerationResult` and `BatchSchedulerConfig` are unchanged.
- **Qualified async scope:** a direct `DecoderModel.generate` call (plain decoder
  models) with `asyncDecode == true`, `temperature == 0`, neutral penalties
  (`repetitionPenalty == 1`, `frequencyPenalty == 0`, `presencePenalty == 0`),
  `logProbabilities == false`, FULL non-evicting cache retention, bounded FULL
  capacity `>= prompt length + maxNewTokens - 1` or unbounded FULL,
  `maxNewTokens > 1`, and the default native step boundary. A tighter bounded FULL
  capacity is rejected up front with `IllegalArgumentException` by the shared
  `KVCachePolicy.requireCapacity` check before the branch.
- **Everything else stays synchronous:** on `DecoderModel.generate`, the
  request-level policy/budget/boundary fallbacks in `PipelinedDecode.fallbackReason`
  run synchronously and log one message per call at `System.Logger` `DEBUG` on
  logger `se.alipsa.jmlx.models.DecoderModel` (JUL level `FINE`), e.g.
  `asyncDecode requested but running synchronously: non-neutral penalties`.
  Scheduler cohorts (which always run synchronously here, so every cohort row has
  the same effective options), VLMs, Qwen3.5 (`Qwen35Model` own session) and T5
  ignore `executionOptions` and run synchronously without computing or logging a
  reason. Tests also observe requested/effective options and the reason string
  through the package-private `DecodeExecutionObserver` seam.
- **Loop mechanics:** prefill and each decode forward build lazy `[1,1,V]` logits
  (`stepLogits` / `decode`) without evaluating before return. The selected device
  token (`SamplingPipeline.build` argmax, INT32 `[1,1]`, hoisted to the request
  generation scope) feeds the next forward via `transpose` into the next step's
  activation scope. The speculative successor is built and `MLX.asyncEval`'d
  (token, finite flag, cache K/V arrays) **before** the current token is
  materialized with `MLX.eval`. At most one speculative successor is in flight,
  and no successor is submitted at the token limit (`step + 1 < maxNewTokens`), so
  total forwards are at most `maxNewTokens`.
- **Completion and drain:** request end joins uncommitted in-flight flights (an
  `MLX.eval` on unmaterialized/drained tokens when safe, then always
  `MLX.synchronize(scope)` draining the scope's stream and then the default CPU
  stream). Terminal result and terminal event are built only after the generation
  scope and this drain have succeeded.
- **Speculative failure outcomes (Decision 3):** a lost kept token (`MLXException`
  during materialize) or a failed drain at normal termination raises
  `GenerationAbortedException` with stage `speculative step`, `failingTokenId`
  `null`, the native `MLXException` as cause (later drain `MLXException`s suppressed
  on it), and only the already-emitted prefix in `generatedTokenIds()` — no lost or
  uncommitted token is assumed. After EOS, stop or cancellation it prevents the
  terminal `GenerationEvent` (and cancellation never reports `CANCELLED`). If a
  primary failure such as a listener's `GenerationAbortedException` is already
  propagating, drain still runs and drain failures are attached to that primary
  failure as suppressed. Outputs of a rejected `asyncEval` are never evaluated;
  no CPU-stream op runs between an enqueue and its drain. Only a rejected
  `asyncEval` (marked internally by `EnqueueRejectedException`) or a failed kept-token
  read loses the kept token. A failure while building a successor **before**
  `asyncEval` — native (`MLXException`) or non-native (`IllegalArgumentException`/
  `IllegalStateException`) — means no successor is in flight and follows the
  synchronous order at step `k`: materialize the kept token first (a read failure
  becomes primary with the build failure suppressed and `unsafeToEvaluate` set on
  native read errors), emit it, then finish normally with EOS, `STOP_TOKEN` or
  `CANCELLED` if the kept token is EOS/stop or cancellation was signaled (those
  successors never run in the synchronous loop, so their build failure is not
  raised); otherwise rethrow the original build failure unchanged (a listener or
  decoder emit failure during recovery is primary with the build failure
  suppressed). Cache count and `runStepLoop` both size from `layerCount()`.
- **Cache lifecycle:** every request allocates a fresh `KVCache` set in its own
  generation scope, which is closed before returning or throwing. A discarded
  speculative append's cache is never reused. `GenerationAbortedException` Javadocs
  (class, `generatedTokenIds()`, `failingTokenId()`) and `DecoderModel.generate` /
  `TextGenerationModel.generate` Javadocs are updated.

## Test coverage

`DecodeExecutionOptionsTest` (pure Java, Linux-compatible, not in native inventory)
pins option immutability, defaults and `GenerationRequest` copy propagation.
`PipelinedDecodeTest` (`@EnabledIfNativeAvailable`, ordinary `test`, added to
`tools/release-all/native_suites.py` `suites['jmlx-models']` with no skips) covers:

- Mistral committed checkpoint exact-reference decode (16 tokens, reference from
  `mistral-window.json`) under unbounded FULL, exact capacity 21 and looser
  capacity 37, plus EOS, non-EOS stop, EOS+stop precedence, pre-cancellation,
  cancellation at tokens 0, 4 and 15 (including last-token `MAX_TOKENS` rule).
- Qwen3, Mixtral and tiny Llama (`TinyCheckpoints`) differential equality, plus a
  128-vocab tiny BPE tokenizer request comparing `generatedText` and text-bearing
  events. Tighter capacity 20 rejected with zero loop submissions.
- Every fallback reason (sampling, penalties, log probabilities, sliding cache,
  `maxNewTokens` 0 and 1, non-default step boundary, and synchronous-by-choice)
  with identical output and events to synchronous execution. Both non-native
  successor-build `IllegalArgumentException` and build-time native `MLXException`
  (thrown synchronously from the transform hook via public `MLXException(String)`)
  at successor calls 0 and 1 emit the matching kept-token prefix (`expected[0]`
  or `expected[0..1]`) with no terminal event and rethrow the identical exception
  instance; with kept token `expected[k]` set as EOS, as stop token, or
  listener-cancelling (`k` in {0,1}), the terminal build failure result and
  events match a clean synchronous run exactly. Every failure-injection case
  asserts `calls.get() == failOnCall + 1` so injection cannot pass vacuously.

  Known test-injection gaps (stated explicitly): the `EnqueueRejectedException`
  branch (`asyncEval` itself rejecting natively with `MLXException`) has **no**
  automated injection — native `asyncEval` rejection has no public test-only
  trigger and no production hook was added for it — so its `unsafeToEvaluate`
  path is verified by code inspection only. Likewise, the listener-primary test
  attaches a deterministic listener-enqueued CPU failure in drain; a **real
  poisoned successor's** failure arriving suppressed on a listener failure is
  stream-timing-dependent to arrange reliably (the poisoned cross-stream node
  can fail the kept-token read before the listener runs) and is not asserted as
  a separate deterministic case beyond the shared `drain`/`addSuppressed` path.
- Exact successor loop-step recording (`0..10` for 12 tokens; 12 forwards total).
- Injected native SINGULAR inverse failures (`PipelineFailureFixture` adding zero
  from a CPU-stream `mlx_linalg_inv` to successor token selection): failed drain
  after non-EOS stop, after EOS and after cancellation (no `CANCELLED` result or
  terminal event), and lost kept token. All assert `GenerationAbortedException`
  stage `speculative step`, `MLXException` cause carrying the SINGULAR cause,
  emitted-prefix-only tokens, no terminal event and exact clean follow-up
  requests. Listener primary failure is tested with clean drain (exact sync
  listener abort contract) and deterministically with a pure CPU-stream failing
  `linalg_inv` enqueued inside the token-0 listener (after token 0 materialized)
  so the drain failure is always suppressed on the listener abort. Repeated clean
  and failed pipelined requests assert active
  memory growth `< 1 MiB` over 25 clean + 25 poisoned requests after warmup.

Local evidence: 15 consecutive fresh-JVM `PipelinedDecodeTest` runs passed, plus
full `jmlx-models` `test` and `float32GoldenTest`.

## Overlap diagnostic on pinned text checkpoints — 2026-12-31

### Setup and host conditions

Six fresh JVMs (one per checkpoint and TF32 mode) from clean producer
`1f13fe22f4b8d1494bb5ca131c74864cb9e36a70`, on Apple M5 Max (`Mac17,6`), macOS
27.3 (`26C62`), BellSoft Liberica OpenJDK `25.0.5+11-LTS`, native pair `mlx-c`
`a26f2d584a14ec619ae8db9a09be03becd47598a` (`v0.8.0`) / `mlx-metal==0.32.4`.
`MLX_DISABLE_COMPILE` and `MLX_METAL_FAST_SYNCH` were absent (probe checks
`MLX_DISABLE_COMPILE` before native init), `MLX_ENABLE_TF32` explicitly `1` then `0`.
Prompt IDs are the unchanged frozen manifest's pinned
`prompts.per_length.<L>.ids` (`workloads.json` SHA-256 `e8c77301…`); checkpoints
are the pre-downloaded pinned directories `tools/decode-baseline/artifacts/{qwen3-0.6b,qwen3-8b-4bit,tinymistral-6x248m}`.

This was **not** a quiet-host run and **not** run through the reservation ledger:
`omlx-server` (PID 765) stayed resident with RSS 29.6–43.0 GB and sampled CPU
0.3–65.1% (`host-log.txt`). The runner enforced the >=50% pre-launch free-memory
gate itself: `tinymistral` TF32=1's first launch was refused at 44% free and ran
after recovery to 58%; TF32=0 `qwen3-0.6b` waited through a 47% reading and
launched at 58%; all other launches were 55–58% free. Window from first launch
(18:33:26Z) to last finish (18:42:34Z) was about 9.1 minutes including the refused
launch and gate wait — roughly 0.15 device-hour spent without a ledger reservation.
The ledger was left untouched (no reservation opened or finalized). This is an
explicit deviation from WP1's ledger-charged probe habit, recorded rather than
backfilled.

Reproduction (per checkpoint `CASE` and `TF32` in `{1,0}`; writes outside the tree):

Requires a JDK 25 in `JAVA_HOME` (recorded runtime: BellSoft Liberica OpenJDK
`25.0.5+11-LTS`; on macOS `export JAVA_HOME=$(/usr/libexec/java_home -v 25)`).

```sh
./gradlew :jmlx-models:writePhase91ReloadClasspath
CP=$(cat build/phase91-probes/reload-classpath.txt)
SHA=$(git rev-parse HEAD)
env -u MLX_DISABLE_COMPILE -u MLX_METAL_FAST_SYNCH MLX_ENABLE_TF32=$TF32 \
  "$JAVA_HOME/bin/java" \
  -Djmlx.library.path=$PWD/native/install/lib -cp "$CP" \
  se.alipsa.jmlx.core.Phase91Wp3OverlapProbe \
  "$PWD" "$CASE" "32,512,2048" 64 1 4 "$SHA" /tmp/overlap-${CASE}-tf32${TF32}.json
```

### Overlap measurement definition and step recording

`Phase91Wp3Bridge.runObserved` attaches `DecodeExecutionObserver` for one
`model.generate` call. After each speculative successor's `MLX.asyncEval` returns
and before the current step's token is materialized (`onSuccessorEnqueued`), the
test-only `Phase91AsyncProbe.isAvailable` (internal `_mlx_array_is_available`,
never used by production code) checks `current.token`. A submission is counted as
overlapping when the current token is **not yet available** at that instant; the
recorded step index is `loopStep`, the zero-based loop iteration whose kept token
is the one still unavailable (the successor would produce token `loopStep + 1`).
Production code contains no `isAvailable` call and no `_mlx_array_is_available`
mapping; the existing `sources` restriction in `mlx-api-inventory-overrides.json`
is unchanged.

### Results

`loopStep` `0` corresponds to the first successor after prefill. Every cell had 63
successors per request (`maxNewTokens = 64`), zero overlapping submissions, and
exact token and finish-reason equality with synchronous decode in all four
measured requests. Median wall times below are medians of 4 whole-request times
(prefill + 64 greedy tokens, milliseconds, descriptive only):

| TF32 | Case | Prompt L | Sync median ms | Async median ms | Async/sync ratio | Overlapping loop steps (4 reqs) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | qwen3-0.6b | 32 | 514.5 | 520.0 | 1.0107 | `[]`, `[]`, `[]`, `[]` |
| 1 | qwen3-0.6b | 512 | 661.5 | 694.0 | 1.0491 | `[]`, `[]`, `[]`, `[]` |
| 1 | qwen3-0.6b | 2048 | 1114.0 | 1171.5 | 1.0516 | `[]`, `[]`, `[]`, `[]` |
| 1 | qwen3-8b-4bit | 32 | 1311.5 | 1313.5 | 1.0015 | `[]`, `[]`, `[]`, `[]` |
| 1 | qwen3-8b-4bit | 512 | 1899.0 | 1691.0 | 0.8905 | `[]`, `[]`, `[]`, `[]` |
| 1 | qwen3-8b-4bit | 2048 | 13327.0 | 11551.5 | 0.8668 | `[]`, `[]`, `[]`, `[]` |
| 1 | tinymistral-6x248m | 32 | 299.0 | 295.0 | 0.9866 | `[]`, `[]`, `[]`, `[]` |
| 1 | tinymistral-6x248m | 512 | 321.5 | 321.5 | 1.0000 | `[]`, `[]`, `[]`, `[]` |
| 1 | tinymistral-6x248m | 2048 | 502.0 | 499.0 | 0.9940 | `[]`, `[]`, `[]`, `[]` |
| 0 | qwen3-0.6b | 32 | 286.0 | 287.5 | 1.0052 | `[]`, `[]`, `[]`, `[]` |
| 0 | qwen3-0.6b | 512 | 343.0 | 344.0 | 1.0029 | `[]`, `[]`, `[]`, `[]` |
| 0 | qwen3-0.6b | 2048 | 531.0 | 530.0 | 0.9981 | `[]`, `[]`, `[]`, `[]` |
| 0 | qwen3-8b-4bit | 32 | 719.0 | 720.0 | 1.0014 | `[]`, `[]`, `[]`, `[]` |
| 0 | qwen3-8b-4bit | 512 | 979.0 | 972.5 | 0.9934 | `[]`, `[]`, `[]`, `[]` |
| 0 | qwen3-8b-4bit | 2048 | 4284.5 | 3145.5 | 0.7342 | `[]`, `[]`, `[]`, `[]` |
| 0 | tinymistral-6x248m | 32 | 312.5 | 309.5 | 0.9904 | `[]`, `[]`, `[]`, `[]` |
| 0 | tinymistral-6x248m | 512 | 358.0 | 357.5 | 0.9986 | `[]`, `[]`, `[]`, `[]` |
| 0 | tinymistral-6x248m | 2048 | 605.0 | 616.0 | 1.0182 | `[]`, `[]`, `[]`, `[]` |

### Interpretation and limits

- **Unlike the tiny probe model, no successor submission on these real models found
  the current token still unavailable after enqueue — not even step 0.** In the WP1
  tiny-model probe 662/7,076 successor submissions overlapped (at most one per
  request, possibly always after prefill). On the three real models here the strict
  proxy overlap was 0/4,536 successor submissions (0 in 72 measured requests) across
  all prompt lengths and both TF32 modes. A plausible mechanism (source-consistent
  hypothesis, not separately
  instrumented here): host Java graph construction and FFM/`asyncEval` encoding for
  one decode forward take at least as long as GPU execution of that forward on a
  single stream, and GPU ops on one stream execute in order anyway — so only
  partial host-encoding/GPU-execution overlap during `next` graph building can
  exist, without `next` being enqueued before `current`'s token finishes.
- **Timing ratios are confounded and are not a benefit claim.** Synchronous always
  ran immediately before pipelined within each pair (no reversal or counterbalanced
  blocks), only 4 measured requests and 1 warmup were used, and `omlx-server` had
  active CPU samples (56.9–65.1%) during the early TF32=1 `qwen3-8b-4bit` run, which
  also shows the largest wall times. The TF32=1 `8b-4bit` L=512/2048 and TF32=0
  `8b-4bit` L=2048 async-lower ratios cannot be attributed to pipelining.
- **Decision for defaults:** `asyncDecode` stays `false` by default. Under Decision 3
  and §7, async decode remains opt-in only unless a counterbalanced quiet-host
  comparison establishes a repeatable benefit exceeding the §7 threshold. This
  slice delivers correctness, bounded ownership/drain, failure and opt-out
  contracts — not demonstrated speed.
- **Still open for later WP3/WP5 slices:** counterbalanced quiet-host four-arm
  comparison (WP5, requiring the off-host operator decision), per-step host/graph/
  GPU phase timing if partial overlap diagnosis is wanted, scheduler membership/
  drain probes and cohort execution, non-FULL cache rollback, penalties/log-prob/
  sampled async paths, and speculative failure inside the forward pass itself
  (tests here poison token selection, as WP1's probe did).

Evidence directory: `req/plans/evidence/phase9-1-wp3-overlap-2026-12-31/`
(`SHA256SUMS`-pinned raw JSONs, host log and workload manifest digest), also copied
to an operator-local archive outside the repository (not required to reproduce).
