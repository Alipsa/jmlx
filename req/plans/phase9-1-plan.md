# Phase 9.1 — Decode performance against mlx_lm

- **Status:** proposed implementation plan, 2026-12-05. Source inspection and the 9.0
  upstream queries are recorded; no 9.1 native probes or performance runs have executed.
- **Parent:** [Full roadmap, Phase 9.1][roadmap].
- **Prerequisites:** Phase 8 release completion ([publication report][publication]); review of
  [9.0's runtime decision][runtime], its implementation-time refresh, and any resulting
  dedicated upgrade PR before this plan's baseline or production implementation.
- **Evidence inherited:** [Phase 8.2 report][baseline], especially §9, and
  [the benchmark protocol][protocol]. Inherited measurements remain historical evidence.

## 1. Goal, scope and exit gate

Reduce decode overhead through bounded asynchronous evaluation and compiled elementwise hot
functions, while preserving generation, ownership, cancellation and precision contracts.
Re-baseline on the runtime selected by 9.0 before changing production behavior. Publish
jmlx/`mlx_lm` ratios for the three text families measured in 8.2 and attribute each enabled
optimization separately. Report remaining gaps even if parity is not reached.

The roadmap gate requires the benchmark report, unchanged existing golden/precision/cache
assertions, and independent opt-outs for every optimization. It does not specify a numerical
parity threshold. This plan adds no invented universal speed target: each default-on change
must demonstrate a repeatable benefit in its qualified scope and pass the acceptance policy
in §7. A neutral or harmful experiment remains documented and disabled or is removed. If no
safe optimization qualifies, record that outcome and seek review of the milestone disposition;
do not mark 9.1 delivered merely because unsuccessful probes were completed.

Out of scope: prompt-prefix caching (9.2), serving (9.3), new model families, quantized KV
retention, whole-model compilation, `mlx_detail_compile*`, and a release/publication operation.
Prefill chunking, allocator/cache policy changes and downcall fusion are separate hypotheses
from 8.2, not bundled implementations. Pursue one only through a reviewed plan amendment with
its own correctness contract, opt-out and measurement arm.

## 2. Inspected baseline and unresolved questions

These are source findings at `71e2c5b5d032c66fcc69d6474461da3240a60d9a`, not probe results:

- `GenerationLoop` is synchronous. `GenerationLoop.State.decodeStep` receives a host `int`;
  `SamplingPipeline` materializes the selection through `StepBoundaryEvaluator`. Replacing
  that evaluator with an enqueue call cannot by itself create a correct pipeline.
- `MLXScope` owns array handles, cascades child close, and confines access to its creating
  platform thread. Streams are bound to that OS thread. Virtual threads may submit work to
  a scheduler, but may not own native scopes. Async GPU execution does not relax this rule.
- `MLX.eval` validates every input before building the vector, checks native status, frees
  the vector, and attributes synchronous failures. Delayed async failures need their own
  documented completion boundary; the current attribution strategy cannot be assumed safe.
- `MLXGrad.Fn` already manages upcall arenas, native closures, thread checks, explicit close,
  a Cleaner backstop and original callback-exception recovery. Reuse its reviewed lifecycle
  design; do not assume differentiation's tracing behavior also proves compile behavior.
- The generated bindings include async evaluation, compile and mode controls, but the
  inventory marks those capabilities unplanned. Binding availability is not a safe facade.
- The pinned Python `mlx_lm.models.activations.swiglu` is decorated with
  `mx.compile(shapeless=True)` and uses `nn.silu(gate) * x`. Qwen3 calls that helper.
  Reconfirm the loaded source digests and the MoE activation path during qualification.
- 8.2 observed synchronization windows, page-cache degradation and stock greedy divergence.
  Its calibrated FFM budget is an estimate, not evidence that native transitions dominate
  execution. None of those observations establishes an optimization's benefit on this baseline.

## 3. Proposed Java and native surface

The signatures below are proposals for review. WP1 must validate their lifetime/error
contracts before they are implemented as production API. If a probe invalidates a contract,
amend this plan and review the replacement before consumers land; do not conceal a failed
probe behind an implementation change.

### Core API

```java
// In se.alipsa.jmlx.core.MLX, beside eval:
public static void asyncEval(MLXArray... arrays);

// New se.alipsa.jmlx.core.MLXCompile:
public enum Mode { DISABLED, NO_SIMPLIFY, NO_FUSE, ENABLED }
public static void enable();
public static void disable();
public static void setMode(Mode mode);
public static Fn compile(Function<MLXArray[], MLXArray[]> body, boolean shapeless);
public static final class Fn implements AutoCloseable {
  public MLXArray[] apply(MLXScope target, MLXArray... inputs);
  public void close();
}
```

`asyncEval` enqueues evaluation; it does not promise host-visible values or successful
completion. Empty input is a no-op; null, closed and foreign-thread inputs fail before any
submission. `MLX.eval` of the retained outputs is the explicit completion/error boundary.
The proposal is viable only if WP1 establishes that native submission retains every resource
needed after temporary vector release and ordinary array/scope close. If it does not, block
this signature and design an owned completion object plus scope-close integration in a
reviewed amendment. A caller warning alone does not resolve a use-after-free hazard.

`Fn` is owner-thread confined and reusable, with results owned by the supplied per-call
target. Validate inputs and target before native entry. The callback receives borrowed inputs
whose lifetime is limited to the invocation; returning outputs must transfer native references
without allowing traced wrappers to escape their scope. Handle partial construction, repeated
close, use-after-close, original callback exceptions and cleanup ordering as explicitly as
`MLXGrad.Fn`. Free compiled and source closures before their upcall arena. No global collection
may retain `Fn`, its callback or model weights indefinitely.

Mode controls map directly to the four native enum values. Their process/thread scope and
cache interaction are unknown until WP1. Initially configure them only before model work in
isolated workers; do not implement a scoped restore API because there is no native mode getter.
Per-request opt-out chooses an ordinary function instead of toggling native compilation mode.

### Models API

```java
// New se.alipsa.jmlx.models.DecodeExecutionOptions:
public record DecodeExecutionOptions(boolean asyncDecode, boolean compiledActivations) {
  public static DecodeExecutionOptions defaults();
  public static DecodeExecutionOptions synchronous(); // both flags false
}

// Additive methods in GenerationRequest:
public GenerationRequest withExecutionOptions(DecodeExecutionOptions options);
public DecodeExecutionOptions executionOptions();
```

Do not change the existing `GenerationConfig` or `BatchSchedulerConfig` record constructors.
All existing request constructors/factories retain their signatures and use `defaults()`;
every existing request-copying method must preserve execution options. During implementation,
defaults keep both flags false. The final default decision is part of WP5's reviewed evidence.
Options express a request, not a promise that an unqualified path executes asynchronously.
Document each supported combination and record requested/effective options and fallback reason
in benchmark reports. Tests must assert fallback as well as optimized execution.

Scheduler cohorts must have compatible effective execution options. Keep admission limits,
fairness, cancellation and ordering contracts intact when partitioning incompatible requests.
Existing adapters require no new public API: they continue submitting requests to the scheduler.
Standalone `nn` modules retain their default eager graph-construction behavior; compiled
activation selection must be instance-owned, passed through model construction/execution, and
must not use a process-global flag or a public `ThreadLocal` switch.

### Exact native declarations on the retained pair

From mlx-c v0.8.0 `mlx/c/transforms.h` and `mlx/c/compile.h`:

```c
int mlx_async_eval(const mlx_vector_array outputs);
int mlx_compile(mlx_closure* res, const mlx_closure fun, bool shapeless);
int mlx_disable_compile(void);
int mlx_enable_compile(void);
int mlx_set_compile_mode(mlx_compile_mode mode);
```

Enum members are `MLX_COMPILE_MODE_DISABLED`, `MLX_COMPILE_MODE_NO_SIMPLIFY`,
`MLX_COMPILE_MODE_NO_FUSE`, `MLX_COMPILE_MODE_ENABLED`. Existing closure/vector creation,
application and free helpers supply the rest of the lifecycle. All five calls return status;
the inspected C wrappers catch `std::exception` and route it through `mlx_error`. That proves
only immediate error handling. It proves neither GPU completion nor callback thread affinity.
WP0 rechecks declarations against the runtime chosen by 9.0 and records any delta.

## 4. Ordered work packages and required probes

### WP0 — Freeze and qualify the new baseline

1. Complete 9.0's refresh. Record clean code/tree SHA, native pair, staged/loaded library
   hashes, OS/build, hardware, JDK, precision, Python package versions and installed sources.
2. Create a versioned 9.1 workload/environment copy under `tools/decode-performance/`.
   Reference 8.2's workload manifest digest and preserve its checkpoint revisions, prompt IDs,
   lengths and measurement policy. Reuse harness code where compatible; version changes to
   schemas or timing boundaries explicitly. Do not edit the frozen 8.2 manifest, workers,
   Python environment or recorded raw evidence to make 9.1 run.
3. Lock and verify the Python reference to 9.0's MLX pair and a compatible exact `mlx_lm`
   version, including every installed source digest. If retaining the exact 8.2 environment,
   verify it instead of assuming it is still intact. Isolate any changed reference version as
   a new comparison; do not attribute its effect to Java optimization.
4. Requalify dense, quantized and MoE controlled logits/greedy IDs in both TF32 modes.
   Record stock divergence separately. Freeze warm decode throughput as the primary
   optimization metric, along with the session specs and metric-specific repeatability
   calculation in §7. Capture the full no-optimization baseline before WP3.

### WP1 — Probe native lifetime, scheduling and compilation

Record commands, source/runtime identity, raw results and findings under `req/plans/` with
digest-pinned evidence. Use fresh subprocesses with finite timeouts for crash/hang probes.
Source inspection accompanies execution; passing one small array is not sufficient proof.

- **Async retention:** release temporary vectors after enqueue; close input, output, child
  and parent scopes in varied order; repeat with enqueue and GC/Cleaner pressure. Establish
  native ownership from source and runs before accepting the proposed API.
- **Stream affinity:** same-thread submission/completion, two independent platform workers,
  and prohibited foreign-thread and virtual-thread access. No cross-thread handle transfer.
- **Completion/failure:** immediate invalid input and a reproducible delayed evaluation
  failure, followed by another valid request. Identify the error-observing thread/boundary;
  retain the original cause and poison/discard invalid cache state. If delayed errors cannot
  be handled safely, async production use remains blocked.
- **Trace lifecycle:** unary/binary functions, repeat calls, callback exceptions, invalid
  outputs, partial allocation failure, explicit close and Cleaner. Prove callback thread,
  traced-wrapper ownership and free order.
- **Compile specialization:** shaped versus shapeless calls over prefill/decode sizes,
  dtype/rank changes, strided views and constants. Compare outputs and graph behavior; find
  recompilation boundaries without undocumented cache APIs.
- **Mode/cache scope:** two workers and all four modes; mode changes before/after compile;
  wrapper close/recreate and model reload. Determine mode scope and retained cache memory,
  including after worker exit.
- **Pipeline state:** EOS/stop, max-token boundary, cancellation, listener failure, penalties,
  log probabilities and scheduler membership changes while a step is in flight. Prove a
  bounded drain/discard path and correct committed offsets.

Publish an amendment with actual findings and any API changes before WP2. Do not promote
`mlx_detail_compile*` merely because the public compile API's cache lifetime is inconvenient.
An unbounded cache or unrecoverable async failure blocks that optimization.

### WP2 — Land tested core foundations

Implement the qualified API, common closure lifecycle helpers only where justified, and
inventory mappings before any decoder consumer. Preserve existing `MLXGrad` behavior and
tests when sharing helpers. Tests cover empty/mixed-scope inputs, validation before side
effects, close/confinement, errors and repeated compilation. Keep the unoptimized path intact.

### WP3 — Bounded pipelined decode

Start with greedy text decode without penalties or log probabilities. Carry the selected
token as a device array into the next forward; materialize only at the host event boundary.
Keep at most one future step in flight and retain its outputs, caches and activation scope
until completion. Schedule step n+1 while the GPU evaluates n where the dependency graph
permits it; measure actual overlap rather than inferring it from an enqueue call.

Separate tentative cache updates from committed request state. On EOS, stop, cancellation or
listener failure, join outstanding work, discard the uncommitted step and emit exactly the
existing prefix and terminal event. No speculative token may escape, consume the next
request's random stream or survive in a reused cache. A speculative native failure must be
observed and classified even if the request has stopped; it cannot be silently ignored.

Then qualify scheduler operation: drain before removing/repacking rows or changing cohort
shape, preserve each remaining row's committed position, and bound shutdown while work is
in flight. Keep an unqualified policy, architecture or cache kind on the synchronous path
with an explicit reason. Sampled generation, penalties, VLM and recurrent-cache paths are
not enabled asynchronously until their probes/tests prove the same contracts; their existing
coverage must continue to pass through the fallback. No performance claim covers a fallback.

### WP4 — Compiled hot functions

Implement the verified SiLU/SwiGLU elementwise function first, preserving dtype/promotion,
shape/broadcast and lazy semantics. Preserve dense/quantized projections and MoE routing;
do not silently substitute dense weights or compile data-dependent routing with new semantics.
Compare shaped/shapeless compilation, first trace cost and steady state. Own compiled
functions per model/worker with explicit close; cap specializations or fall back for unseen
shapes if WP1 cannot establish a bounded native cache. Repeated load/generate/close must not
accumulate wrappers, arenas, weights or native cache entries without bound.

### WP5 — Independent evaluation and default decision

Run the four arms in §6, publish raw data and recomputed summary/report, choose qualified
defaults according to §7, and document opt-outs and unsupported combinations. Add examples,
inventory notes and a completion record linking reviewed PRs and evidence. Update the roadmap
only when the gate is met. Preserve negative results and deferred hypotheses.

## 5. Affected code, tests and CI

Expected files (implementation is in later PRs):

- `jmlx-core`: `MLX`, new `MLXCompile`, any shared `MLXGrad` lifecycle helper, and
  instance-owned activation plumbing in `nn/GatedMlp`, quantized/MoE paths where qualified.
- `jmlx-models`: new execution-options record, `GenerationRequest`, `GenerationLoop`,
  `SamplingPipeline`, `StepBoundaryEvaluator`, `DecoderModel` and scheduler cohort/state code.
  Audit every model implementation and request copy for fallback and option propagation.
- `jmlx-benchmarks`, model benchmark adapters and `tools/decode-performance/`: versioned
  orchestration, worker identity, four-arm configuration and summary verifier.
- Inventories/overrides, module READMEs and examples; `tools/release-all/native_suites.py`
  and CI assertions for new native suites. Never hand-edit generated bindings.

Hand-computed core cases include small unary/binary functions, broadcasting, non-contiguous
views and input validation. Differential cases compare compiled/uncompiled functions against
the same hash-locked Python MLX reference in each precision mode. Use tiny synthetic models
for deterministic EOS/stop/seed/cancellation, failure injection, cohort repacking and cache
position assertions, including one-token and zero-token requests. Add native-memory plateaus
for repeated compile/apply/close, model reload and drain-on-failure.

Run existing decoder, cache-equivalence, scheduler lifecycle/failure/memory, sampling,
adapter and golden suites unchanged. `BatchStepEquivalenceTest` and the existing strict
goldens keep their current task/precision selection and tolerances. New strict references
are tagged `full-float32`; add a corresponding ordinary-mode contract test where needed.
Require new native suites to execute without skips in CI's shared inventory. Keep
`concurrentStreamProbe` as evidence only, not an ordinary CI test.

Use the pinned public Tier-B artifacts from 8.2 for dense/quantized/MoE qualification and
both VLMs for regression acceptance. Downloads are an explicit opt-in setup, never ordinary
`check`; validate revision, file digests and licenses before use. Independent HF goldens
are not regenerated. Python MLX references are hash-locked with source/runtime provenance;
test data tier, device and precision must be stated for every comparison.

Expected verification commands include:

```sh
./gradlew check
./gradlew -p buildSrc check
./gradlew verifyMlxApiCallSites verifyMlxApiHeaderCoverage
./tools/release-smoke/run.sh ci --profile all
./tools/release-smoke/run.sh ci --profile pure-java
```

Root `check` already includes the strict precision tasks. Run the selected Tier-B suites and
new probes explicitly with their pinned setup, and archive their commands/results separately.
Hosted macOS 26 checks are regression evidence; supported 27.2+ acceptance is also required.
No Windows/Linux native execution is implied. Pure-Java checks remain cross-platform and
gain no Python MLX or large-checkpoint dependency.

## 6. Measurement protocol

Keep 8.2's controlled and stock contracts distinct. The controlled adapter remains synchronous
for Java/Python re-baselining; it cannot be relabeled pipelined without changing its contract.
Add a separately named production-pipeline comparison with matching token work and observable
timing boundaries. Record `mlx_lm` stock comparisons as stock; if token sequences diverge,
retain them as unmatched workloads rather than matched-generation speed ratios.

Use the same dense `qwen3-0.6b`, quantized `qwen3-8b-4bit` and MoE
`tinymistral-6x248m` inputs at prompt lengths 32/512/2048, float32 KV and 128 emitted tokens.
Retain 1 first request, 5 warmups, 20 measured requests and 6 complete paired forks per
cell; keep finite worker/cell/session limits from 8.2. Freeze the complete ordered session
spec before execution, counterbalance arm order, and run sequential workers on a quiet host.
Any deviation, timeout or shortened session is retained and cannot silently satisfy this policy.

| Java arm | Async decode | Compiled activations |
| --- | --- | --- |
| Baseline | off | off |
| Async only | on where qualified | off |
| Compile only | off | on where qualified |
| Combined | on where qualified | on where qualified |

Pair each Java arm with the frozen Python reference; also compute within-Java comparisons
to isolate each change and its interaction on the same runtime. Run TF32=1 headline sessions
and TF32=0 correctness/precision sessions in fresh processes. Headline timers have no tracing,
binding counter, profiler or per-step diagnostic instrumentation. Diagnostics are separate arms.

Report first-call compilation/load cost, TTFT/prefill, inter-token latency, decode throughput,
full generation time, native active/peak/cache bytes and sampled RSS. Join before end-of-request
timing; enqueue time is not completed work. Preserve type-7 quantiles and paired ratios from
8.2. Retain all raw workers, failures and host observations with code/library/input digests.
New summary verification must recompute aggregates and reject missing or extra evidence files.
Normalize written copies' roots with representation notes while keeping exact producer bytes
durably available. Do not claim a cold OS or shader cache from merely starting a fresh JVM.

The 4-bit 512/2048 cells need explicit page-cache/allocator observations: label I/O-affected,
unstable or incomplete cells and keep them out of attributed optimization claims. Do not warm
or lock weights only for one arm. Any changed cache regime gets a separately named experiment.
Repeat qwen3vl/phi3v first-use and warm regression cases under the applicable opt-outs at the
same pin; these are Java before/after checks, not invented VLM `mlx_lm` ratios or an isolated
pin-effect claim. Preserve the unresolved first-use attribution limits from 8.2.

## 7. Acceptance, defaults and remaining work

A default-on optimization needs six complete paired forks in every cell it claims, in two
independent sessions with counterbalanced order. For warm decode throughput, its median
improvement must exceed the larger of 5% or the no-change baseline repeatability spread
measured in WP0, in both sessions. Freeze that spread calculation in the versioned schema
before runs: `(p90 - p10) / median` over baseline per-fork medians, separately for each
metric and cell. This is a proposed engineering decision threshold, not an inherited
roadmap parity definition.

Within the same qualified scope, a repeatable regression beyond that threshold in TTFT,
full generation time or memory blocks a broad default; narrow the supported scope or keep
the option disabled and report why. Always publish absolute and relative memory/latency
values, including compile startup cost. Unstable/incomplete cells cannot justify enablement
for those workloads. Correctness, bounded ownership and failure handling are hard gates
regardless of speed; no amount of throughput compensates for changed precision assertions.

Completion requires:

- [ ] Reviewed 9.0 refresh and a verified runtime/environment identity.
- [ ] WP0 baseline and WP1 findings, including reviewed API/lifetime decisions.
- [ ] Core foundations and each consumer reviewed separately, with independent opt-outs.
- [ ] Existing assertions unchanged; new lifecycle/error/precision tests execute in CI.
- [ ] Four-arm report with reproducible, digest-verified raw evidence and qualified defaults.
- [ ] Text-family ratios and VLM regression scope stated accurately, including unresolved cells.
- [ ] Documentation, examples and inventory updated; deferred hypotheses and residual gaps named.

Writing this plan closes none of those implementation gates. Subsequent implementation PRs
record results against this list rather than changing the meaning of older evidence.

[roadmap]: ../full-roadmap.md#91--decode-performance-parity-with-mlx_lm
[publication]: ../phase8-4-publication-report.md
[runtime]: phase9-0-plan.md
[baseline]: ../phase8-2-benchmark.md
[protocol]: ../../tools/decode-baseline/README.md
