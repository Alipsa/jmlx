# Phase 9.1 — Decode performance parity with mlx_lm

- **Status:** implementation plan reviewed in PR #127. The 2026-12-06 9.0 refresh
  records a preparatory retained-pair observation, native startup probes and the historical
  Python environment; the 2026-12-11 refresh ([record][refresh-2026-12-11]) is a second
  preparatory observation, and the step-6 unconditional recheck
  ([record][step6-recheck]) ran on 2026-12-11 with no newer tagged pair as a pre-freeze
  recheck candidate. The freeze change carried its own fresh step-6 recheck
  ([record][freeze-recheck], 2026-12-12): resolution succeeded with no newer tagged
  pair, 9.0 completes at the freeze under 9.0 §3's first rule, and the freeze-act PR
  flips `protocol.json`'s status to `frozen` and records the frozen inventory; the
  owner's freeze review is the review and merge of that change. The [versioned WP0
  input copy and session plans][wp0-tools] keep their preparatory tooling and
  `executable: false` session plans; the freeze changes the protocol status, not the
  execution path. The B/P launcher wraps the historical controlled workers with deadline
  and reservation accounting; its checks are offline transport tests.
  A pinned metric contract and offline B/P summary/repeatability verifier now cover descriptive
  baseline statistics, with analytic tests for paired comparison arithmetic. An append-only
  reservation journal and explicit reviewed migration/reconciliation tooling are prepared;
  no actual ledger has been migrated or reconciled. Preparatory full-logit capture/policy
  schemas and an offline comparison verifier now check fixed-context/greedy evidence links
  and numerical boundaries. The two native capture workers (Python reference under the
  frozen venv and Java from the models test classpath) are implemented with offline
  regression tests plus a native-gated end-to-end protocol test against the tiny fixture
  artifact; their job builder, policy/plan binding, artifact verification, producer
  attestation and exclusive capture writes are covered by those tests. Real qualification
  is captured, verified and accepted: the owner accepted step 4's controlled logit/greedy
  requalification on 2026-12-11 (see § Qualification acceptance — 2026-12-11), within
  its documented scope (the inherited 32-token prompt — 33
  fixed-context and 16 greedy rows per case; not 512/2048-prompt or 128-token headline
  qualification). The six tolerance policies are reviewed and approved (PR #139), the
  three text-case checkpoints are the locally present Phase 8.2 artifacts,
  artifact-verified at job build, and the 2026-12-09 run produced 12
  controlled captures (dense/quantized/MoE, both TF32 modes, both runtimes) with six
  offline compare+verify reports, all VERIFIED — fixed logits within tolerance, 33/33
  fixed argmax rows exact, continuation identity and all 16 greedy tokens exact in every
  case (measured maxima 0.0 for qwen3-0.6b and qwen3-8b-4bit in both modes; 1.061e-05
  and 4.609e-03 against the 0.001 and 0.01 tinymistral bounds). Copies of the six
  reports, the policy digests and the archive's 30-entry capture/job/report digest
  manifest are committed under
  `req/plans/evidence/phase9-1-wp0-qualification-2026-12-09/`; the 643 MB captures stay
  in the operator-local archive under `~/jmlx-evidence-archive/phase9-1/`. The quantized
  case's greedy margin gate is false by design on its exact top-2 tie rows, as its
  approved policy reason records; identity rests on the fixed continuation. Stock
  divergence is the separate inherited Phase 8.2 record, accepted as step 4's stock
  record by the dated owner decision below (2026-12-12, scoped: a fresh stock
  capture is a precondition for any later stock comparison, not for the freeze). The
  slowest-cell pilot is recorded and closed on owner decision (two attempts; budget
  review closed without a re-run); the device-hour envelope validation for the eight
  in-scope cells is recorded and closed on the owner-directed slowest-cell pilot of
  2026-12-12 (qwen3-8b-4bit/512: 12/12 workers complete within the frozen budgets
  at precision 1 with no io_affected occurrence; the decision record is below); the
  dated scope amendment below excludes qwen3-8b-4bit/2048, leaving the 8-cell
  baseline scope. WP0 step 7 collection completed on 2026-12-14
  ([record][step7-baseline]): four acceptance sessions, 384/384 workers
  transport-complete, both precision repeatability pairs verified, and zero open
  budget reservations. All launch gates and in-run memory reviews passed.
  Review found competing serving activity in TF32=1 session 2; its affected
  thresholds are contaminated. The owner-authorized verification rerun
  completed; all six qwen3-8b-4bit/512 thresholds in its separate pair are 5%.
  The distinct TF32=1 qwen3-0.6b/32 prefill timing groups are recorded
  separately. Three owner decisions were recorded on 2026-12-14; owner
  re-confirmation of the nine-cell scope under the corrected consequence is
  pending (dated sections below). Step-7 qualification is accepted with an explicit
  disposition — TF32=0 governed by the precision-0 session-1 plus session-2
  pair (maximum threshold 8.134%), TF32=1 by the precision-1 session-1 plus
  rerun1 pair (non-floor thresholds: qwen3-0.6b/32 prefill 70.803%, TTFT
  52.662%; qwen3-0.6b/2048 prefill 12.004%, TTFT 11.886%; qwen3-8b-4bit/32
  inter-token p50 5.464%, p90 5.162%, streaming throughput 5.042%; all other
  thresholds at the 5% floor, including all six qwen3-8b-4bit/512 metrics), the
  original contaminated precision-1 session-2 pair preserved unchanged with
  explicit contamination and not governing the acceptance bars, the
  qwen3-0.6b/32 prefill timing-group limitation recorded, and no further runs
  required or authorized; comparison quiet-host enforcement keeps the operating
  agent off this host before any comparison session spends the 345,600 s
  allowance, with the approved round-1 post-session snapshot audit. Proposed
  client-locality documentation, handoff steps, OpenCode inactivity and a
  pre-launch runbook gate await owner approval (2026-12-15 note below);
  the historical scope decision kept all nine comparison cells, but owner
  re-confirmation under the corrected consequence is pending
  (nine cells; a cold-cache timeout in qwen3-8b-4bit/2048 can end session 2
  before the other eight cells run, leaving all nine cells unable to support
  default-on claims under §7; an unchanged retry repeats that expected failure.
  Recovery needs an owner scope/ordering decision as well as run authorization;
  the 2026-12-15 note below corrects the consequence recorded in PR #149 rounds 1–2).
  **2027-01-01 update:** PR #173 comparison tooling is merged. The owner approved
  eight comparison cells (excluding `qwen3-8b-4bit/2048`), the quiet-host handoff
  proposals, and one TF32=1 `qwen3-8b-4bit/512` five-worker pilot with up to
  28,800 s charged to `shared_other`. The [dated pilot handoff](phase9-1-wp5-pilot-handoff-2027-01-01.md)
  records the amendment and operator checks. Earlier pending statements above
  are historical; full sessions and default decisions remain pending pilot review.
  Remaining pending (historical list, superseded in part by the update above):
  owner re-confirmation of the nine-cell scope under the corrected consequence,
  execution readiness of the [draft comparison runbook](../../tools/decode-performance/COMPARISON-RUNBOOK.md)
  and owner disposition of its proposed requirements,
  comparison workers, memory/startup metrics, default-decision verification,
  and WP1 async/compile probes and performance runs.
- **Parent:** [Full roadmap, Phase 9.1][roadmap].
- **Prerequisites:** Phase 8 release completion ([publication report][publication]);
  [9.0's runtime decision][runtime], its 2026-12-06 preparatory refresh, the 2026-12-11
  refresh ([record][refresh-2026-12-11]), the step-6 recheck ([record][step6-recheck])
  and the freeze change's fresh step-6 recheck ([record][freeze-recheck]) retain the
  released pair, with no upgrade required. The freeze recheck found no newer tagged
  pair, so 9.0 completes at the freeze under its §3 first rule. The complete
  no-optimization baseline sessions follow that merge, were collected
  2026-12-14 and qualified by dated owner decision the same day (below);
  production changes follow the freeze.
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
- The generated bindings include async evaluation, compile and mode controls.
  The initial WP1 async evaluation/synchronization probes now have planned,
  probe-only inventory mappings; compile and mode controls remain unplanned.
  Binding availability is not a safe facade.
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

The [WP1 amendment](#wp1-amendment--2026-12-30-api-and-lifetime-decisions-before-wp2)
proposes changes to the completion boundary, compile use and first pipeline scope.

### Core API

```java
// In se.alipsa.jmlx.core.MLX, beside eval:
public static void asyncEval(MLXArray... arrays);

// New se.alipsa.jmlx.core.MLXCompile:
public static Fn compile(Function<MLXArray[], MLXArray[]> body, boolean shapeless);
public static final class Fn implements AutoCloseable {
  public MLXArray[] apply(MLXScope target, MLXArray... inputs);
  public void close();
}
```

`asyncEval` enqueues evaluation; it does not promise host-visible values or successful
completion. Empty input is a no-op; null, closed and foreign-thread inputs fail before any
submission. `MLX.eval` of the retained outputs is the explicit completion/error boundary.
*(Replaced by the WP1 amendment, decision 1: `eval` is not a sufficient boundary.)*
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

Compilation enable/disable is **documented as global** in the pinned MLX C++ header
`native/scratch/wheel/mlx/include/mlx/compile.h`. The header also documents that
`MLX_DISABLE_COMPILE` disables compilation and that explicit enable overrides it. There is
no native mode getter. Keep all mode controls and their enum package-private or test-only
in 9.1; they are not public `MLXCompile` API. Probe their cache interaction and use them
only before model work in isolated probe workers. Per-request opt-out chooses an ordinary
function instead of changing global mode.

Every Java and Python benchmark worker records the inherited `MLX_DISABLE_COMPILE` value
(including absent versus empty) and refuses to run if the variable is present, even empty.
Check it before native initialization; the launcher checks it before any worker starts.
Do not silently remove it or call enable to override it. The benchmark process must not
load code that toggles compilation globally after preflight. A compile-enabled arm also
requires a qualified compiled-function probe/trace outside headline timing; a requested flag
alone is not proof of effective compilation. Public raw FFM callers can still change global
state, so production reporting cannot guarantee effective compilation in their presence;
document that limitation rather than presenting the requested option as observed behavior.

### Models API

```java
// New se.alipsa.jmlx.models.DecodeExecutionOptions:
public final class DecodeExecutionOptions {
  private DecodeExecutionOptions(boolean asyncDecode, boolean compiledActivations);
  public static DecodeExecutionOptions defaults();
  public static DecodeExecutionOptions synchronous(); // both flags false
  public boolean asyncDecode();
  public boolean compiledActivations();
  public DecodeExecutionOptions withAsyncDecode(boolean enabled);
  public DecodeExecutionOptions withCompiledActivations(boolean enabled);
}

// Additive methods in GenerationRequest:
public GenerationRequest withExecutionOptions(DecodeExecutionOptions options);
public DecodeExecutionOptions executionOptions();
```

Do not change the existing `GenerationConfig` or `BatchSchedulerConfig` record constructors.
The options class is immutable with a private constructor; its `with` methods return new
values. Future options can add accessors and `with` methods while preserving these signatures;
no public record constructor or deconstruction pattern fixes the number of fields.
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

Preparation starts with `tools/decode-performance/v1/`: byte-identical copies of the
historical workload/environment inputs, their full source digests, and the protocol
with baseline/comparison orders and limits (unfrozen through the WP0 preparation; the
freeze act flips its status and records the frozen inventory under step 6's dated
note). Its offline tool emits planning specs only; it does not execute workers or
satisfy the qualification/freeze gates below.
The separate preparatory B/P launcher writes versioned envelopes around unchanged
controlled jobs/reports. It charges the shared pilot/probe budget and cannot produce a
qualified baseline. *(Amended 2026-12-13, owner-approved: the launcher also accepts
`purpose: acceptance`, charging the 48-hour baseline allowance — the step-7 collection
path; see step 7's dated note.)* Its synthetic-worker tests establish orchestration
behavior only.

1. Record the preparatory runtime/environment identity: clean code/tree SHA, native pair,
   staged-file hashes and loaded image paths, OS/build, hardware, JDK, requested precision,
   Python package versions and installed sources. This starts WP0 preparation and does
   not close 9.0; the unconditional pairing recheck occurs in step 6.
2. Create a versioned 9.1 workload/environment copy under `tools/decode-performance/`.
   Reference 8.2's workload manifest digest and preserve its checkpoint revisions, prompt IDs,
   lengths and measurement policy. Reuse harness code where compatible; version changes to
   schemas or timing boundaries explicitly. Do not edit the frozen 8.2 manifest, workers,
   Python environment or recorded raw evidence to make 9.1 run.
3. Lock and verify the Python reference to the preparatory MLX pair and a compatible exact
   `mlx_lm` version, including every installed source digest. If retaining the exact 8.2
   environment, verify it instead of assuming it is still intact. Isolate any changed
   reference version as a new comparison; do not attribute its effect to Java optimization.
4. Requalify dense, quantized and MoE controlled logits/greedy IDs in both TF32 modes.
   Record stock divergence separately. Prepare warm decode throughput as the primary
   optimization metric, along with the session specs and metric-specific repeatability
   calculation in §7; final baseline freeze follows the recheck in step 6.
5. Prepare the block order, direct Java-to-Java statistic and finite time limits in §6/§7
   in the new schema. Pilot the slowest cell to validate the device-hour envelope below,
   without counting that pilot as a complete acceptance session. If the envelope is too
   small, amend the budget before full execution; do not shorten the accepted workload
   (see § Scope amendment — 2026-12-09).
6. **Immediately before the baseline freeze**, rerun the dependency and pairing checks
   unconditionally and retain a newly dated record. Close 9.0 only under its §3 decision
   rule: successful no-newer-pair resolution selects the retained pair; a newer pair
   requires the dedicated reviewed upgrade and affected WP0 requalification first;
   failed resolution blocks the freeze. Refresh the runtime/environment identity for
   that final selection, then freeze the schema, metrics, schedules and environment.

   **Dated note (2026-12-12, PR #144 review round 2).** The 2026-12-11 record under
   [the step-6 evidence directory][step6-recheck] ran this step's procedure while the
   freeze-preceding WP0 gates were still open; it stands as a pre-freeze recheck
   candidate and did not close 9.0. The recheck that satisfies this step is the one the
   freeze change carries: the fresh §3 pairing procedure (the dependency checker,
   `git ls-remote --tags` with every tag's CMakeLists.txt fetched at its peeled commit,
   and the PyPI wheel query) plus the runtime/environment identity refresh, in a newly
   dated record. If that fresh recheck resolves with no newer tagged pair, 9.0 closes
   at the freeze under 9.0 §3's first rule.

   **Dated note (2026-12-12, freeze act).** The freeze change carried this step's
   fresh recheck: the §3 pairing procedure plus the runtime/environment identity
   refresh, in the newly dated record [the freeze-recheck evidence directory][freeze-recheck].
   Resolution succeeded, all 21 tags were fetched and inspected and none pins the newest
   wheel (0.32.5), and the newest tag remains v0.8.0 pinning 0.32.4; 9.0 closes at the
   freeze under 9.0 §3's first rule, effective at the freeze-act PR's merge. The same
   change flips `protocol.json`'s status to
   `frozen` (pre-freeze digest
   `c9ab40d0e46333ad63d3cf3bc47659bf2058f3d6b74a55f1d4f5f6ede035acd1`, frozen digest
   `a402a4f864e4ca47f32aef60da1a6024b2131bacf7ccaed189b50258fb8d86db`) and records the
   frozen inventory — the unchanged metrics/workloads/inherited-input digests, budgets,
   limits, ledger state and the WP0 policies' historical pre-freeze bindings. The
   owner's freeze review is the review and merge of that change.

   **Dated note (2026-12-13, review round 1).** The freeze takes effect at merge, so
   this recheck's "immediately before" boundary is the merge, not the branch head: the
   §3 pairing queries must be re-run immediately before merging, and if a newer tagged
   pair appears first, the freeze act must carry a fresh recheck instead of merging.
   The recheck result (the tag-list comparison, the PyPI latest version, a UTC
   timestamp) is recorded in a PR comment on the freeze-act PR or in the merge commit
   message. Re-confirmed 2026-12-13: the `git ls-remote --tags` response is
   byte-identical to the record's `mlx-c-tags.txt` (41 refs) and PyPI's latest
   `mlx-metal` is still 0.32.5. The same round records that the shipped tools can no
   longer re-verify the archived WP0 qualification evidence from a post-freeze checkout
   (the six policies pin the pre-freeze protocol digest and the comparison reports pin
   the pre-freeze verifier source digests); historical re-verification requires a
   checkout of `bb94a7b` (or `6318c298`), as recorded in the qualification record's
   README and the freeze record's README.
7. Collect the complete no-optimization baseline sessions on the frozen selection before
   WP3. Preparatory qualification or pilot output does not substitute for these sessions.

   **Dated note (2026-12-13, PR #147 review round 1, owner decision).** The four
   sessions launch through `tools/decode-performance` with `purpose: acceptance` and
   the eight-cell `cells` set. Acceptance mode charges the protocol's existing, unused
   48-hour `baseline` allowance — not `shared_other`, whose ~15.2-hour remainder could
   not hold the planned ~17 device-hours — and records the purpose in the session plan
   and summary, with repeatability pairs gated on it. Acceptance mode does not
   self-certify: summaries stay `qualification_status: pending`, and qualification
   remains the separate dated owner acceptance. No frozen artifact changed; the tools
   README records the field and charging rules.

   **Dated note (2026-12-13, PR #147 review round 2).** The acceptance scope is
   enforced, not merely recorded: the launcher and `summarize` both refuse an
   acceptance session whose `cells` do not equal the frozen plan's cells minus the
   amendment's excluded cell, and refuse `pilot_cell` with an acceptance purpose —
   every rejection precedes any budget reservation, so a mistyped spec cannot spend
   baseline hours. The excluded-cell set is restated in both tools (the verifier
   stays independent of the producer) with a test pinning the two restatements
   together.

   **Collection record (2026-12-14).** All four no-optimization acceptance sessions
   completed at frozen capture HEAD `781cc64124c7e58f201ab0244ea551b36aa0b595`:
   two counterbalanced sessions in each TF32 mode, eight cells and 96 workers per
   session. The [digest-pinned evidence record][step7-baseline] includes the four
   verified summaries and both verified repeatability reports. Every launch gate
   read 96%; all 768 worker memory readings and all 32 boundary/end reviews passed
   the in-run floor. Four baseline reservations finished, charging 10,697.125573 s
   (2.971424 h), with zero open reservations. Qualification remains **pending** a
   separate dated owner acceptance. The TF32=1 repeatability thresholds include
   79.921% for qwen3-0.6b/32 prefill and 18.937% for qwen3-8b-4bit/512 warm decode
   throughput; the TF32=0 maximum is 8.134% for qwen3-8b-4bit/32 inter-token p90.
   These are descriptive baseline thresholds under §7, not optimization gains or
   a default-enablement decision. No comparison sessions ran.

   **Dated review correction (2026-12-14).** The original TF32=1 session 2 violated
   the quiet-host condition: archived host snapshots show unrelated `omlx-server`
   PID 837 growing from 513,312 to 11,177,328 KiB RSS with 76–81% sampled CPU
   during the first qwen3-8b-4bit/512 blocks. Java B block 2 is the outlier driving
   the contaminated 18.937% throughput, 35.859% inter-token p90, 30.499%
   inter-token p50 and 28.251% full-generation thresholds. The snapshots establish
   CPU/RSS overlap. Subsequent review preserved the server's own
   [log evidence][step7-server-log]: competing MLX/Metal GPU inference with a
   45.84 GB Qwen4-35B-A3B-oQ6e-mtp model, tool-call completions and aborts, followed
   by a manual admin-interface unload at 14:29:55.860 UTC during the session.
   Thus both inference and manual intervention are established. The owner
   subsequently identified OpenCode as the client using this model through omlx
   and reported shutting it down on realizing it interfered with the test.
   This attribution comes from the owner, not client identifiers in the log.
   Worker 002 (14:28:15.860–14:29:40.243 UTC) was
   entirely within the loaded-model window and overlapped active inference.
   The ≥40% memory floor passed and did not detect the quiet-host deviation;
   transport verification cannot silently satisfy that policy. The owner
   authorized one TF32=1 session-2 verification rerun with new output, preserving
   the original evidence and thresholds. Qualification still requires a separate
   dated owner decision on the deviation and rerun; no replacement is automatic.
   See the [completion review addendum][step7-review].

   Separately, qwen3-0.6b/32 prefill has low/high timing groups in both TF32=1
   sessions (and intermediate values in session 1), versus tightly grouped TF32=0
   medians. A six-point p90–p10 spread spanning groups is not a stable estimate;
   later group switches cannot by themselves establish optimization gains or
   regressions. Its cause is unverified and is not attributed to the serving
   deviation. The four original sessions used 2.971424 device-hours versus the
   roughly 17-hour estimate; this informs comparison planning without changing
   the frozen budgets. Rerun time is additional.

   **Verification rerun (2026-12-14, owner-authorized).** One complete TF32=1
   session-2 rerun finished 96/96 transport-complete, exit 0, at the same frozen
   HEAD and with an identical plan. Its memory gate was 96%, all 192 worker
   readings were ≥83%, and serving-activity observations triggered no operator
   guard. The separate session-1-plus-rerun pair verified against the raw evidence;
   all six qwen3-8b-4bit/512 thresholds are now at the 5% floor. Its six Java B
   throughput medians span 76.798–77.216 tokens/s, with no recurrence of the
   original 47.791 tokens/s outlier. This supports the interference finding;
   the original session and contaminated thresholds remain preserved. The new
   pair still has a 70.803% qwen3-0.6b/32 prefill threshold inherited from session
   1's timing groups; the rerun's prefill medians are all near 13 ms. No baseline
   qualification or replacement is automatic: disposition of both original and
   rerun evidence remains a separate dated owner decision.
   The rerun charged 2,668.651680 s; all five baseline reservations total
   13,365.777253 s (3.712716 h), leaving 159,434.22 s and zero open reservations.

   **Comparison quiet-host enforcement pending (2026-12-14).** The additional
   serving guard applied only to the verification rerun. Before spending the
   345,600 s comparison allowance, obtain a dated owner decision choosing how
   quiet-host compliance will be enforced: carry the guard forward, require the
   server unloaded or stopped, or keep the operating agent off this host. The
   original interference passed both the memory floor and `io_affected: false`;
   those checks alone cannot authorize comparisons. The historical note that an
   operating agent rides on the server makes self-interference possible. The
   retained log does not identify clients; the owner identified OpenCode as the
   client and reported shutting it down. This pending decision authorizes no further
   server/process intervention.

   **Dated owner decisions (2026-12-14).** Three decisions were recorded in
   the session after PR #148 merged; scope re-confirmation under the corrected
   consequence is now pending (2026-12-15 note below): (1)
   step-7 qualification is accepted with an explicit disposition of both the
   contaminated original precision-1 pair and the verification rerun evidence
   (see the dated section "Step 7 baseline qualification acceptance —
   2026-12-14" below; no further runs are required or authorized); (2)
   comparison quiet-host enforcement keeps the operating agent off this host
   before any comparison session runs or spends the comparison allowance
   (section below) — this resolves the pending note above, which authorized no
   further server/process intervention and none was performed. The round-1
   snapshot audit is approved; the 2026-12-15 note separately proposes client
   locality documentation, handoff steps, OpenCode inactivity and a pre-launch
   runbook gate, all pending owner approval; (3) the historical scope decision
   kept all nine comparison cells. Owner re-confirmation of the nine-cell scope
   under the corrected consequence is pending. The separate note below corrects the
   session-level consequence described in PR #149 rounds 1–2: the expected
   timeout prevents default-on claims in all nine cells, and recovery needs a
   scope/ordering decision, not an unchanged retry. No comparison session ran;
   owner re-confirmation of the nine-cell scope under the corrected consequence,
   execution readiness of the draft comparison runbook, owner disposition of its
   proposed requirements,
   comparison workers, memory/startup metrics, default-decision verification
   and WP1 probes remain the pending work.

### WP1 — Probe native lifetime, scheduling and compilation

The [initial async ownership probe record](phase9-1-wp1-async-findings.md)
tracks the first isolated probe slice. It does not complete WP1 or qualify the
proposed production API; compilation and the remaining lifetime/failure gates
still require their own evidence and review.

The 2026-12-16 schema-2 run from merged producer `753b25e` passed all eight
fresh GPU JVMs and recorded 64/64 pending-at-close observations for each of
inputs/output/parent in both TF32 modes. Completion may race the subsequent
close. This adds measured overlap and executable/environment identities;
varied graphs, proven Cleaner execution, stream affinity, failure recovery,
compilation and pipeline qualification remain pending.

The subsequent varied-graph slice from clean feature-branch producer `d48fb6a`
passed 40 fresh JVMs: the original workload, patterned 16×16 and 512×512
matmuls, a transposed-input graph and a duplicated-operand add edge, in both modes.
It records 1,918/1,920 pre-close observations pending (the other two already
complete), 95% memory readings, 13.041699666002387 s charged to `shared_other`
and zero open reservations. The five digest-pinned bundles and their limits
are linked in the [findings](phase9-1-wp1-async-findings.md#varied-graph-execution--2026-12-16).
These finite graph observations do not complete WP1 or qualify production APIs;
Cleaner, stream, failure, compile and pipeline work remains pending.

The Cleaner slice from clean feature-branch producer `efa7cdad` passed two
fresh GPU JVMs. Both precision modes observed 64/64 scope collections and
native active-memory reclamations after async submission, with every baseline
and after-cleanup reading at 0 bytes. All 128 pre-drop observations were
pending; this does not establish that cleanup preceded GPU completion. An
eight-JVM ownership control also passed under schema 4. The two suites charged
5.140814040998521 s in `shared_other`, all 12 memory readings were 95%, and no
reservation remained open. The [Cleaner record and limits](phase9-1-wp1-async-findings.md#cleaner-execution--2026-12-16)
retain the per-repetition evidence. General Cleaner thread safety, other graph
and cascade lifetimes, stream/failure, compile and pipeline gates remain open.

The Cleaner timing follow-up from clean producer `ff00f931` passed two fresh
Cleaner JVMs and an eight-JVM ownership control under schema 5. All 128 Cleaner
observations required one poll, with detection intervals of 12.52–21.37 ms
including the 10 ms sleep. This measures detection delay, not Cleaner action
duration or cleanup before GPU completion. All 12 memory readings were 96%;
the two suites charged 5.197135833004722 s with no open reservations. The
[timing findings and limits](phase9-1-wp1-async-findings.md#cleaner-timing-execution--2026-12-16)
preserve the records. The remaining WP1 qualification gates stay open.

The child/parent Cleaner follow-up from clean producer `f0de773b`
passed four new GPU JVMs under schema 6, plus an eight-JVM ownership control
and two-JVM root-Cleaner control. All 256 child/tree observations passed:
child collection preserved the live parent's 65,536-byte allocation and
original input, and whole-tree collection reclaimed two 4 MB witnesses with
zero active memory afterward. Every pre-drop check was pending and every
Cleaner observation took one poll. The three suites charged 11.436424375000115 s
in `shared_other`; all 17 memory readings were 95–96%, with no open reservation.
The [scope-tree findings and limits](phase9-1-wp1-async-findings.md#child-and-parent-cleaner-execution--2026-12-17)
do not establish cascade order, cleanup before GPU completion or general
Cleaner thread safety. Remaining stream/failure, compile and pipeline gates
stay open.

The schema-7 review follow-up from clean producer `ba1e2757` passed
the same 14-JVM scope/control set. Each child observation now requires a
measured parent allocation increase of at least 65,536 bytes; all 128 recorded
increases were exactly that amount. Of the 256 scope pre-drop checks, 255 were
pending and one was complete. All Cleaner observations still took one poll.
The three suites charged 11.272701290000441 s in `shared_other`, all 17 memory
readings were 96%, and no reservation remained open. The
[parent-delta findings](phase9-1-wp1-async-findings.md#parent-allocation-delta-execution--2026-12-17)
retain the earlier schema-6 evidence and explicitly leave long-lived-parent
retention of Cleaner-closed child holders open. The shared verifier now has
its own findings digest and an independent CI check.

The retained-parent follow-up from clean producer `57f3c706` fixes
Cleaner-path child-holder retention after native cleanup, detaching outside
the child monitor to preserve cascade lock order. The new schema-8 suite keeps
one parent per JVM across 64 repetitions and measured 1 registered holder and
0 remaining after cleanup in every observation, with stable 65,536-byte parent
memory. All two probe JVMs and 14 control JVMs passed; four finalized
reservations charged 13.370313748993794 s, with no open reservations. The
[retention findings](phase9-1-wp1-async-findings.md#retained-parent-cleanup-execution--2026-12-17)
include the old-behavior mutation regression, full core checks, source capture/
lock-order reasoning and bounded callback races. This closes the identified
normal-path holder-retention bug; broader async qualification remains open.

The pre-hardening constructor check, from clean producer `bf66b5e8`, repeats the
retained-parent suite after moving Cleaner registration after attachment and
adding rollback on registration failure. Both GPU JVMs passed all 128 holder/
collection/memory assertions, with unchanged parent memory and one poll each.
The [pre-hardening constructor evidence](phase9-1-wp1-async-findings.md#retained-parent-constructor-gpu-check--2026-12-17)
charged 3.1123332909992314 s and found zero open reservations; full
core checks passed again. The earlier source/control evidence remains intact.

Subsequent cleanup hardening in `85e2cdbc` adds detachment in `finally`, preserves
constructor rollback failures as suppressed exceptions, and delegates explicit-close
detachment to the registered action. Local `:jmlx-core:check` and formatting checks
passed, including all 28 `MLXScopeTest` tests and the new GC-driven child-detachment
regression. Disabling detachment made that new regression fail as expected. CI was
still pending when this follow-up was recorded. The retained-parent GPU suite was
not rerun on `85e2cdbc`; the pinned GPU evidence applies to `bf66b5e8`, and normal-path
equivalence of the later hardening had not yet been verified by that suite.

PR 157 subsequently passed both Java and native CI and merged as `a9aa159e`.
The [merged-code retained-parent run](phase9-1-wp1-async-findings.md#retained-parent-merged-code-check--2026-12-18)
from that clean producer passed two fresh GPU JVMs, 64 observations per TF32
mode. All 128 observations measured holders 1 → 0, with parent memory fixed at
65,536 bytes, zero pre-parent memory, exact original-parent-input results and
successful independent follow-up requests. Every pre-drop check was pending;
each detection took one poll. The reservation finalized 3.116066332999708 s in
`shared_other`, all three memory readings were 96%, and no reservation remained
open. This supplies retained-parent GPU evidence for the merged cleanup hardening;
the earlier producers and their evidence remain unchanged. Stream-affinity,
completion/failure, compile and pipeline gates remain open.

The [stream-affinity slice](phase9-1-wp1-async-findings.md#stream-affinity-execution--2026-12-18)
from clean producer `e1a0ad6e` passed eight stream GPU JVMs and eight ownership
controls, in both TF32 modes. All 640 request observations passed explicit
synchronization, exact-result and child/root stream checks. Owner/submit/completion
Java IDs match by construction and provide trace-format consistency only.
The two successive workers used distinct streams
from main and each other. All 1,408 expected foreign/virtual-thread guard
rejections occurred, followed by successful owner requests. Workers remained
serialized under the existing one-MLX-thread-at-a-time contract. The ownership
control passed 512 repetitions with 383/384 pending-at-close observations.
All 18 memory readings were 95%; two finalized reservations charged
4.384418290999747 s in `shared_other`, with zero open reservations. These finite
observations support the existing confinement boundary, not concurrent native
use, delayed-failure recovery or a production async API. The remaining
completion/failure, compile and pipeline gates stay open.

Record commands, source/runtime identity, raw results and findings under `req/plans/` with
digest-pinned evidence. Use fresh subprocesses with finite timeouts for crash/hang probes.
Source inspection accompanies execution; passing one small array is not sufficient proof.

The [bounded completion/failure slice](evidence/phase9-1-wp1-async-completion-failure-2026-12-18/README.md)
passed four fresh JVMs from clean producer `7358156e`: 128 native construction
errors and 128 queued CPU singular-inverse errors observed at synchronization
after enqueue returned. All 256 iterations discarded the failed graph and
passed exact fresh same-stream CPU and GPU requests. This qualifies the finite
CPU error path only. Native command-buffer status errors (not reproducible
from public ops on this platform — unmapped device reads silently return
zeros), arbitrary backend failures and a production drain/discard contract
remain unqualified even after the cross-stream slice below; the production
async API is unqualified.

The [delayed GPU-stream failure slice](evidence/phase9-1-wp1-async-metal-failure-rerun3-2026-12-28/README.md)
(schema 14) covers one mechanism: a CPU-stream singular inverse poisons the
fence event that a dependent GPU-stream op waits on within the same
`async_eval`, and the GPU-stream synchronize throws the unmodified CPU cause.
It depends on `MLX_METAL_FAST_SYNCH` being off. Fresh exact CPU and GPU
requests pass after the failed scope is discarded, and `failure-cache` shows
that a read-only retained input survives the poisoned step. It does not model
a cache commit or measure memory release. Three earlier bundles (schema
[11](evidence/phase9-1-wp1-async-metal-failure-2026-12-28/README.md),
[12](evidence/phase9-1-wp1-async-metal-failure-rerun1-2026-12-28/README.md) and
[13](evidence/phase9-1-wp1-async-metal-failure-rerun2-2026-12-28/README.md))
are historical. Genuine Metal command-buffer status errors, pipeline
request-state transitions, cache commit on success only, and a production
recovery contract remain open. Draining the GPU stream before any CPU-stream
operation is load-bearing (`Event::set_error` holds a pointer to the CPU
stream's error).

- **Async retention:** release temporary vectors after enqueue; close input, output, child
  and parent scopes in varied order; repeat with enqueue and GC/Cleaner pressure. Establish
  native ownership from source and runs before accepting the proposed API.
- **Stream affinity:** same-thread submission/completion, two independent platform workers,
  and prohibited foreign-thread and virtual-thread access. No cross-thread handle transfer.
  The [stream-affinity procedure](phase9-1-wp1-async-findings.md#stream-affinity-procedure--2026-12-18)
  defines the opt-in eight-JVM slice, with two successive workers preserving
  the one-MLX-thread-at-a-time rule. Its implementation/evidence do not authorize
  concurrent native callers or qualify a production async facade.
- **Completion/failure:** immediate invalid input and a reproducible delayed evaluation
  failure, followed by another valid request. Identify the error-observing thread/boundary;
  retain the original cause and poison/discard invalid cache state. If delayed errors cannot
  be handled safely, async production use remains blocked. The
  [bounded completion/failure procedure](phase9-1-wp1-async-findings.md#completionfailure-procedure--2026-12-18)
  separates a native construction error from a real queued CPU singular-inverse
  failure. Its same-stream CPU and GPU follow-ups do not qualify Metal
  command-buffer failure recovery or request/cache state.
- **Trace lifecycle:** unary/binary functions, repeat calls, callback exceptions, invalid
  outputs, partial allocation failure, explicit close and Cleaner. Prove callback thread,
  traced-wrapper ownership and free order.

  The [shaped compile lifecycle slice](phase9-1-wp1-compile-findings.md)
  passed eight fresh JVMs from clean producer `959eff8a`: 512 observations in
  both precision modes covering unary/binary same-shape reuse, owner-thread
  callbacks, output evaluation after explicit closure cleanup, preserved callback
  exceptions (including Java null-output validation) and independent fresh compiled requests.
  It leaves invalid native outputs, Cleaner, native allocation/partial-construction failure,
  specialization, global modes and memory plateaus open and qualifies no production compile API.
  The [bounded cleanup follow-up](phase9-1-wp1-compile-cleanup-findings.md)
  passed eight fresh JVMs from `604000d8`: 256 wrapper/upcall-target collection
  witnesses with off-owner closure/arena cleanup, 128 explicit-close controls,
  and 768 Java-injected construction-checkpoint observations. Pending outputs
  and independent compiled requests passed exact checks. It does not inject
  native allocation failures or qualify a production cleanup contract.

- **Compile specialization:** shaped versus shapeless calls over prefill/decode sizes,
  dtype/rank changes, strided views and constants. Compare outputs and graph behavior; find
  recompilation boundaries without undocumented cache APIs. The
  [bounded specialization procedure](phase9-1-wp1-compile-specialization-findings.md)
  passed four fresh JVMs from clean producer `36660d86`: 256 ten-boundary
  repetitions (2,560 observations), with exact outputs, dtype/rank changes,
  transpose/slice reuse and immutable captured-scalar isolation. It does not
  qualify arbitrary shapeless graphs, mutable captures, cache-memory bounds or
  production compilation.
  The [stride-assertion review run](phase9-1-wp1-compile-specialization-findings.md#stride-assertion-review-run)
  from `54374bef` additionally passed 512 runtime checks of materialized strides
  `[1,8]` and `[16,2]`, with per-step snapshots of the most recent callback thread.
- **Global mode/cache effects:** isolated workers and all four modes through non-public
  controls; mode changes before/after compile; wrapper close/recreate and model reload.
  Confirm documented global behavior and retained cache memory, including after worker exit.
  Test absent, empty and nonempty `MLX_DISABLE_COMPILE`: benchmark preflight rejects the
  latter two in both runtimes before native initialization.
  The [bounded mode procedure](phase9-1-wp1-compile-mode-findings.md)
  passed eight fresh JVMs from clean producer `e5ed3b75`: 5,120 observations
  covering constructor-time mode selection, existing-wrapper cache reuse,
  close/recreate and mode changes before first apply. Mode toggles preserved
  cached signatures and did not change disabled-created wrappers into compiled
  ones. This does not certify graph fusion/simplification or memory bounds.
  The subsequent
  [bounded cache-memory procedure](phase9-1-wp1-compile-memory-findings.md)
  passed six fresh JVMs from clean producer `77efb512`: 384 close/recreate
  cycles and 1,152 memory boundaries. Captured 1 MiB weights stayed active while
  wrappers were live and released to zero active bytes after every close,
  including worker exit after explicit cleanup. RSS rose within the finite
  envelope, so no process-memory plateau is claimed. Source review finds no
  eviction bound for unrestricted shaped signatures within a live wrapper;
  finite experiments cannot certify that usage. Full model reload and arbitrary
  graph/cache memory bounds remain open. The
  [schema-20 review comparison](phase9-1-wp1-compile-memory-findings.md#schema-20-review-execution--2026-12-30)
  from clean producer `ae3558fd` adds three paired eager controls and used/committed
  heap counters: twelve JVMs passed 768 cycles and 2,304 observations. All twelve
  had strictly increasing after-close RSS, including controls that never
  compiled. Committed heap stayed constant; used heap moved in region-sized
  steps too coarse to compare the cases or attribute RSS. This does not isolate
  the full RSS cause or establish a plateau. Known per-thread stream retention
  remains a worker cost, and `join()` samples do not witness native TLS teardown.
  Retained host-memory qualification therefore remains open.
  The [model reload slice](phase9-1-wp1-compile-memory-findings.md#model-reload-execution--2026-12-30)
  passed eight fresh JVMs (512 load/generate/close cycles with a capturing
  wrapper) from clean producer `f5b59272`. Weights were released on every
  close. With a pre-touched fixed heap RSS still rose by 9–27 MiB after the
  first cycle (16–32 MiB from the anchor). A review rerun with worker-thread
  warmup measured 18–37 MiB from the anchor. No plateau is established, and
  real-size models and a compiled decoder remain unqualified.
- **Pipeline state:** EOS/stop, max-token boundary, cancellation, listener failure, penalties,
  log probabilities and scheduler membership changes while a step is in flight. Prove a
  bounded drain/discard path and correct committed offsets.

  The [first pipeline slice](phase9-1-wp1-pipeline-findings.md) passed twelve
  fresh JVMs with a whole greedy forward pass in flight, drained and discarded at
  token limit, EOS, stop, cancellation, listener failure and injected failure.
  An injected failure in the successor can take the kept step's token with it.
  Penalties, log probabilities, scheduler membership changes and cache rollback
  remain open.

Publish an amendment with actual findings and any API changes before WP2. Do not promote
`mlx_detail_compile*` merely because the public compile API's cache lifetime is inconvenient.
An unbounded cache or unrecoverable async failure blocks that optimization.

### WP2 — Land tested core foundations

Implement the qualified API, common closure lifecycle helpers only where justified, and
inventory mappings before any decoder consumer. Preserve existing `MLXGrad` behavior and
tests when sharing helpers. Tests cover empty/mixed-scope inputs, validation before side
effects, close/confinement, errors and repeated compilation. Keep the unoptimized path intact.

### WP3 — Bounded pipelined decode

Dated slice-1 record (2026-12-31, producer `1f13fe22` before evidence/docs commit): the
Decision 3 first slice is implemented and tested (`DecodeExecutionOptions`, request plumbing,
`PipelinedDecode` in `DecoderModel.generate`, `PipelinedDecodeTest` required by CI, defaults both
`false`). The pinned-checkpoint overlap diagnostic recorded exact token/finish parity in all 18
cell/mode cells (72 measured requests) but 0 strict availability-overlap submissions (0/4,536 checked,
including loop step 0) on a non-quiet host; descriptive timings are confounded by fixed pair order
and `omlx-server` load and support no benefit claim. Details and limits are in
[the WP3 findings](phase9-1-wp3-findings.md) and [evidence](evidence/phase9-1-wp3-overlap-2026-12-31/README.md).
Scheduler membership/drain qualification, non-FULL caches and WP5 comparison arms remain open.

Start with greedy text decode without penalties or log probabilities. Carry the selected
token as a device array into the next forward; materialize only at the host event boundary.
Keep at most one future step in flight and retain its outputs, caches and activation scope
until completion. Schedule step n+1 while the GPU evaluates n where the dependency graph
permits it; measure actual overlap rather than inferring it from an enqueue call.

Separate tentative cache updates from committed request state. On EOS, stop, cancellation or
listener failure, join outstanding work, discard the uncommitted step and emit exactly the
existing prefix and terminal event.
*(Replaced in part by the WP1 amendment, decision 3: a speculative failure fails the request.)*
No speculative token may escape, consume the next request's random stream or survive in a reused
cache. A speculative native failure must be observed and classified even if the request has
stopped; it cannot be silently ignored.

Then qualify scheduler operation: drain before removing/repacking rows or changing cohort
shape, preserve each remaining row's committed position, and bound shutdown while work is
in flight. Keep an unqualified policy, architecture or cache kind on the synchronous path
with an explicit reason. Sampled generation, penalties, VLM and recurrent-cache paths are
not enabled asynchronously until their probes/tests prove the same contracts; their existing
coverage must continue to pass through the fallback. No performance claim covers a fallback.

### WP4 — Compiled hot functions

Dated implementation record (2026-12-31, on branch `phase9-1-wp4-compiled-activations`): the
Decision 2 SiLU/SwiGLU compiled path is implemented as `se.alipsa.jmlx.nn.CompiledSwiGLU` (one
shapeless `MLXCompile.Fn` for `multiply(multiply(gate, sigmoid(gate)), up)`, capturing no weights,
applied on the owner thread into the innermost of `gate.scope()` and `up.scope()` (matching the
uncompiled path and rejecting unrelated scopes identically on both), capped at `MAX_SIGNATURES = 16` distinct traced
`(rank, dtype)` signatures with further signatures and rank/dtype-mismatched inputs running
uncompiled, and explicit idempotent thread-checked `close()` with the underlying `Fn` Cleaner
backstop). `GatedMlp` and `DecoderBlock` add overloads that use it only for `Activation.SILU`
`GatedMlp` layers; projections (`Linear`/`QuantizedLinear`) and `down` are untouched, and MoE
(`MoeMlp`/`SwitchGlu`) and non-SiLU `GatedMlp` paths are unchanged. `DecoderModel` owns at most one
lazily created `CompiledSwiGLU` per model, created after `scope().checkAccess()` verifies the model
scope's owner thread and released by the overridden `DecoderModel.close()` (immediate on the model
thread outside generation; deferred to generation return from a listener; off-thread close drops
the reference for the `Fn` Cleaner so `AutoCloseable.close()` never throws — weights stay
caller-scope-owned). Review round 1 follow-ups: `GatedMlp.forward(x, swiglu)` is `final` (does not
bypass subclass `forward(x)` overrides by contract), `Fn.isReleased()` /
`CompiledSwiGLU.isReleased()` expose actual native closure release for lifecycle assertions instead
of relying on process-wide `activeBytes()`, and `maxNewTokens == 0` reports `effectiveCompiled=false`
with a null reason to `onCompiledDecision`. `compiledActivations` is qualified on direct `DecoderModel.generate`
calls for dense SiLU models on both synchronous and pipelined paths; non-SiLU and MoE models run
uncompiled with a `DEBUG` log on logger `se.alipsa.jmlx.models.DecoderModel` and a
`DecodeExecutionObserver.onCompiledDecision` report, and scheduler cohorts, non-`DecoderModel`
models, public `forward` and internal `runStepLoop` callers ignore it. `CompiledSwiGLUTest` (core)
and `CompiledActivationsTest` (models) are required by CI in both `test` and `float32GoldenTest`,
with bit-exact differential checks over FLOAT32,
FLOAT16 and BFLOAT16 across ranks 2/3/4 (contiguous and strided views) for `Linear` and FLOAT32
`QuantizedLinear` projections, strict HF `mistral.json` logit comparison at unchanged `1e-4f`,
quantized-model parity, combined `asyncDecode`+`compiledActivations` parity, fallback log/reason
checks, signature-cap/thread/close checks and native active-memory plateaus. Both defaults remain
`false`; five-worker `C`/`AC` runner support in `tools/decode-performance` and the quiet-host
off-host-operator comparison remain WP5 work.

Implement the verified SiLU/SwiGLU elementwise function first, preserving dtype/promotion,
shape/broadcast and lazy semantics. Preserve dense/quantized projections and MoE routing;
do not silently substitute dense weights or compile data-dependent routing with new semantics.
Compare shaped/shapeless compilation, first trace cost and steady state.
*(Replaced in part by the WP1 amendment, decision 2: decoder paths compile shapeless only.)*
Own compiled functions per model/worker with explicit close; cap specializations or fall back
for unseen shapes if WP1 cannot establish a bounded native cache. Repeated load/generate/close
must not accumulate wrappers, arenas, weights or native cache entries without bound.

### WP5 — Independent evaluation and default decision

Run the four arms in §6, publish raw data and recomputed summary/report, choose qualified
defaults according to §7, and document opt-outs and unsupported combinations. Add examples,
inventory notes and a completion record linking reviewed PRs and evidence. Update the roadmap
only when the gate is met. Preserve negative results and deferred hypotheses.

Dated tooling record (2026-12-31, on branch `phase9-1-wp5-comparison-tooling`; tooling slice only —
no measurements, pilot or comparison session was run, and §7 completion checkboxes are unchanged):
five-worker comparison tooling is implemented in separate modules so no frozen artifact or WP0
baseline verifier source changes (`protocol.json` sha256 pin and `metrics.json` digest untouched;
WP0 `summarize.py`/`metrics.py` source digests unchanged, so archived baseline `verify` still matches).
New pieces: Java `ComparisonWorker` in `jmlx-models` test sources (adapter `production-pipeline`,
public `DecoderModel.generate` with greedy 128 tokens, empty stop set and FULL retention on prompt-ID
requests without tokenizer detokenization; arms B off/off, A on/off, C off/on, AC on/on; per-request
primed safetensors, `event_s` host listener times, `ttft_s = event_s[0]`, `full_generation_s =
event_s[127]`, join-inclusive `return_s`, native active/peak/cached bytes and post-timer `ps` RSS samples
outside timed spans, `instrumented: false`, and `DecodeExecutionObserver` verification on every request
so A/AC must actually run pipelined and C/AC compiled on non-MoE cases while MoE compiled fallback is
explicitly verified with its reason); `v1/comparison-metrics.json` (separate metric contract pinned by
SHA-256 in `comparison_metrics.CONTRACT_SHA256`; five timing metrics omitting `prefill_s` because
pipelined prefill is not separately observable without instrumenting timers, plus four Java-only memory
metrics with explicit median/max worker statistics and never fabricated P memory); `comparison_worker.py`
envelope (arm P runs frozen Python `worker.py` with `adapter: controlled`); `comparison_launcher.py`
(purposes `comparison` charging `comparison` up to 86,400 s and `pilot` with `pilot_cell` charging
`shared_other` up to 28,800 s; clean-checkout/classpath/contract digests, canonical ledger outside
checkout, predecessor chains and optional whole-cell `cells` on `comparison` marked `full_scope: false`);
and `comparison_summarize.py` (`session`/`verify` with strict duplicate-key/nonfinite/JSON-symlink checks,
exact per-status evidence inventory and pre/post digest snapshots; complete-cell X/B ratios via
`metrics.paired_comparison`, Java-only memory pairing, interaction and AC/A/AC-C ratios, cross-runtime
`X/P` only on matched tokens labeled cross-adapter descriptive context sharing one `P` per block; and
`evaluate`/`verify-evaluate` descriptive §7 arithmetic taking an explicit `thresholds` JSON with provenance
— never silently assigning 5% to `qwen3-8b-4bit/2048` or memory — gating TF32=1 throughput benefit, latency/
memory regressions and TF32=0 slowdown guard, keeping `qualification_status: pending` and
`default_enablement: false` constants).

Two explicit design resolutions are recorded for review, not as frozen-protocol amendments:
(1) **Timeout split:** frozen Python `worker.py` rejects `timeout_s` other than manifest
`run_policy.worker_timeout_s` (1,800 s), so P's inner self-watchdog stays 1,800 s while the launcher's
outer process-group per-worker deadline enforces the comparison limit (3,600 s + 60 s grace, capped by
cell/session/reservation deadlines); Java inner jobs use 3,600 s. P's internal limit is strictly tighter,
never looser, and no frozen file changed. (2) **Non-deadline failure containment:** per the runbook's open
question, exhausted worker/cell/session/reservation deadlines (including supervisor `TimeoutExpired` and
worker timeout exit 3) stop the session (`stop_reason: deadline` / `deadline-after-worker`), whereas
non-deadline worker failures mark that worker `failed` and continue to the next scheduled worker while
deadlines remain; the affected block/cell is labeled `complete: false` with `null` ratios and can never
pass §7, while complete sibling cells remain verifiable. This differs from the B/P baseline launcher's
stop-on-first-failure and is flagged in `COMPARISON-RUNBOOK.md` for reviewer confirmation before execution.

Readiness update (2027-01-01): the owner approved the eight-cell scope, quiet-host handoff,
and a single five-worker pilot, recorded in the [dated handoff](phase9-1-wp5-pilot-handoff-2027-01-01.md).
This supersedes the corresponding pending items in the historical tooling record below.
Pilot execution/review, full-session authorization, memory thresholds and §7 evaluation remain open.

Historical readiness at tooling preparation: owner re-confirmation of nine-cell scope under the
corrected session-2 cold-timeout consequence (or a revised scope/ordering decision recorded in both
repository and operator-local files), owner disposition of quiet-host proposals, owner disposition of
the comparison-envelope pilot vs baseline-coverage proposal and `shared_other` budget allocation, owner
§7 threshold/memory-spread disposition for `qwen3-8b-4bit/2048` and memory metrics, and off-host operator
execution with this agent shut down on the host. `ComparisonWorkerTest` is required in macOS CI (`test`),
`scripts/tests/test_decode_performance_comparison.py` runs in Linux CI, and all baseline Python suites
and root `check` pass unchanged.

WP5 tooling PR review hardening (2026-12-31, same branch, still tooling only — no session or pilot run):
review items 1–15 on the tooling slice were addressed without touching any frozen baseline file.
Early failures are summarizable (`make_job` inside guarded `try`, status `'running'` persisted before
directory creation, pre-created streams opened `'ab'`, failed-worker inventory optional for the 16
known names plus bounded atomic/report temp remnants only); per-worker `make_job` verifies classpath
file SHA-256 against `plan.java_classpath_file_sha256` and the summarizer checks identical
`java_classpath` text. `evaluate` enforces the `0.05` `minimum_relative_threshold` floor on explicit
thresholds, rejects duplicate `(precision, session)` pairs across distinct roots and requires build/
classpath/git/runtime/non-TF32-env identity across precision modes. Memory fields accept zero in
`memory_summary`; a zero baseline (B) memory field gets absolute reporting only (`ratio_available:
false`) and blocks its memory ratio gate without aborting `summarize`. Java worker gates now require
strictly increasing `event_s` at every step and `return_s >= event_s[127]` plus the same memory
invariants as Python; watchdog-visible `Run` fields mutate only under `reportLock` and `model.close()`
runs in `finally`. Java's inner 3,600 s deadline starts at worker entry before checkpoint hashing with
10 s watchdog grace (inside the outer 3,600 + 60 s process-group deadline). Deadline failures use
`DeadlineExhausted` directly; non-deadline continuation is capped at `MAX_CONSECUTIVE_FAILURES = 5`
consecutive failures (`stop_reason: 'consecutive-failures'`). In-process `run` and `validateJob` reject
blank `out_dir`. Coverage now includes real unmodified 26×128 Java worker reports (dense AC and MoE C)
run through Python `worker_metrics`, Java MoE B/A/C/AC runs on the tiny Mixtral checkpoint confirming
MoE async pipelining and compiled fallback with matching greedy tokens (verifying the worker Javadoc's
qualification claim), and 27 offline Python tests (real fixture `scripts/tests/fixtures/
comparison-worker-real-reports.json`).

WP5 tooling review round 2 (2026-12-31, same branch, tooling only — no session or pilot run):
addresses the open single-arm-failure issue and two suggestions on PR #173. (1) Per-arm consecutive
failure tracking `arm_failures[arm]` (reset only when that arm completes) caps consecutive failures of
one arm at `MAX_ARM_CONSECUTIVE_FAILURES = 3` (`stop_reason: 'consecutive-arm-failures'`), so an arm
failing on every attempt while others interleave and succeed (e.g. broken P `.venv`) stops within the
first three attempts of that arm (<20 workers) instead of running the whole schedule; global
`MAX_CONSECUTIVE_FAILURES = 5` still covers mixed-arm runs. (2) Classpath file digest drift raises
`IntegrityError` (subclass of `ValueError`, caught by type before generic worker failures) and stops
immediately with `stop_reason: 'integrity-failure'`, attempting zero further workers. (3) Fresh-report
drift guard: new `ComparisonWorkerTest.freshWorkerReportsMatchFixtureKeysAndPassPythonWorkerMetrics`
generates fresh 26×128 reports (dense AC, MoE C) on every native test run, checks key sets against the
committed fixture and runs them through Python `worker_metrics` via `python3`; README documents full
fixture regeneration steps, and local `/Users/...` strings in the fixture were normalized to `/repo`.
`ComparisonWorkerTest` now has 5 tests (0 skips) and `test_decode_performance_comparison.py` has 29 tests.

WP5 tooling review round 3 (2027-01-01, PR #173, tooling only): comparison workers now record a
failed report for `Throwable` and rethrow real Errors afterward, including native initialization
and synthetic OOM regression cases. JVM agents are refused before reporting `instrumented: false`,
JVM flags participate in runtime identity, and the unmeasured working-set limit is `null`. Git and
sysctl subprocesses redirect output to files and have bounded waits; test subprocesses do likewise,
with Python isolated via `-I`. Comparison plans pin the contents of every classpath directory tree
and jar; `make_job` rehashes them and stops on drift. Evaluation binds thresholds to SHA-256-pinned,
owner-selected WP0 summaries and enforces the larger available session spread plus the 5% floor.
Missing spreads require per-precision/cell/metric owner decisions, explicitly marked in output;
overrides cannot loosen known spreads. Actual selected cell sets and `full_scope` govern pairing,
so reversed launch lists and implicit/explicit full scope pair correctly. Zero-memory flags and
blocking reasons are scoped to precision/session; unused `complete_here` was removed. Regression
coverage now comprises 6 Java worker tests and 35 offline Python tests. Frozen baseline sources and
protocol inputs remain untouched.

WP5 tooling producer-integration review (2027-01-01, PR #173, tooling only): fixes three mismatches
missed by round 3's synthetic fixtures. Raw JVM flags are checked for instrumentation and retained
in worker reports but excluded from the shared runtime identity because the envelope assigns a
unique native-cache path to each worker. Classpath entries missing on disk (including Gradle's
resource-output paths for empty source sets) are pinned as `kind: absent`; later appearance or
disappearance is an integrity failure. WP0 threshold pins accept the frozen producer's actual
`preparatory` and `acceptance` purposes. Both Java and Python reject legacy `-Xrun` agents and
Flight Recorder enable/start flags in addition to the three modern agent flags. All fake Java
reports now derive flags from the real envelope argv. A new Python regression consumes unmodified
frozen `summarize.summarize()` output for both purposes, and a new Java/Python integration test
hashes the exact classpath generated by Gradle (`test` depends on the classpath writer). Coverage
is now 36 comparison Python tests and 7 Java worker tests. Frozen baseline code remains unchanged.

WP5 tooling provenance review (2027-01-01, PR #173, tooling only): absent classpath entries are now
limited to direct Gradle `build/resources/<source-set>` output directories without file suffixes.
Missing jars, class files and other paths fail preparation before budget reservation; later resource
output appearance/disappearance remains an integrity failure. Evaluations publish each WP0 pin's
verified purpose, session and precision and flag `uses_preparatory_wp0`, keeping preparatory evidence
visible for owner review. The metadata comes from the same digest-verified reads as the spreads.
Regression coverage is now 38 comparison Python tests, including no-reservation checks for missing
files, mixed-purpose evaluation provenance, digest tamper rejection and the frozen producer checks
for both purposes. The 7 Java worker tests still include the generated-classpath integration check.

WP5 provenance scope follow-up (2027-01-01, PR #173): WP0 pins covering no evaluated cell are
rejected before provenance is recorded, so irrelevant preparatory summaries cannot set
`uses_preparatory_wp0`. Pins that also contain outside cells remain valid when they cover an
evaluated cell. The 39 comparison Python tests cover both irrelevant purposes and mixed scope.

WP5 comparison pilot completed on 2027-01-02: see the
[findings and evidence receipt](phase9-1-wp5-pilot-findings-2027-01-02.md).
The owner corrected the operating-client assumption and authorized Codex to
launch/monitor without local oMLX inference, confirming other clients idle.
All 30 workers passed in 1,600.76 seconds; all 780 requests match tokens,
all 60 host snapshots show 95–96% memory free, and the budget is finalized
with no open reservations. Timing changes were small and async arms retained
more allocator cache. The reviewed host audit tracks the active Codex client,
launcher and monitor at every CPU level, identifies its other-process 25% cutoff
as a retrospective reporting choice, and maps observations to blocks/arms.
It also states the omitted prelaunch authorization check, the matching post-run
comparison, and the absence of a retained
process list for the historical termination observation. This is one TF32=1 pilot
cell, with qualification pending
and defaults off. Full sessions/retries remain subject to owner authorization
after pilot review; memory thresholds and the other acceptance gates remain open.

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

Use the checkpoints pinned in the 8.2 workload manifest for dense/quantized/MoE
qualification; re-pin both VLMs through their Tier-B manifests for regression acceptance.
The text workload pins do not imply that every text case has a `tools/tier-b` manifest.
Downloads are an explicit opt-in setup, never ordinary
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
Retain 1 first request, 5 warmups, 20 measured requests and 6 complete blocks per cell.
Each comparison block contains five fresh workers: baseline Java (`B`), async Java (`A`),
compile Java (`C`), combined Java (`AC`), and the frozen Python reference (`P`). Each Java
worker is paired with that block's `P` for cross-runtime ratios and with that block's `B`
for direct optimization comparisons. The same Python worker serves all four comparisons;
do not treat those four ratios as independent Python samples.

Freeze this order in the schema and session specs. Enumerate cells by the workload manifest's
text-case order, then prompt lengths 32/512/2048. Within each cell, session 1 uses:

| Block | Worker order |
| --- | --- |
| 1 | B, A, C, AC, P |
| 2 | A, C, AC, P, B |
| 3 | C, AC, P, B, A |
| 4 | AC, P, B, A, C |
| 5 | P, B, A, C, AC |
| 6 | P, AC, C, A, B |

Session 2 reverses each corresponding block's worker order and reverses the cell order.
Use the same two schedules separately in each precision mode. Record block, cell, session
and actual worker order in raw identities; a missing member makes its entire block incomplete.
Also record each worker's immediately preceding worker identity (arm, block and cell), or
null for the first worker of the session, including predecessors across block/cell boundaries.
The reversal counterbalances position across the session pair; predecessor effects are not
balanced within either session, and this is not a Williams carryover-balanced design.
Passing each session separately does not establish that thermal or page-cache carryover
cancelled. Retain per-predecessor host observations and inspect whether the apparent benefit
depends on predecessor/order. If plausible carryover cannot be separated from an optimization
effect, withhold default enablement and review an additional carryover-balanced experiment
and its budget before making that claim. Do not pool sessions to hide the dependence.

WP0's two-worker no-change baseline blocks alternate B, P in odd blocks and P, B in even
blocks within session 1; session 2 reverses each block's order and the cell order. Each
session therefore has three blocks of each order; do not derive it by dropping A/C/AC.
Their B worker uses the same adapter and measurement boundaries as the comparison's B arm;
historical controlled-adapter timings cannot supply a different adapter's repeatability spread.
Run all workers sequentially on a quiet host and retain the complete ordered session spec.
Any deviation, timeout or shortened session is retained and cannot silently satisfy this policy.

| Java arm | Async decode | Compiled activations |
| --- | --- | --- |
| Baseline | off | off |
| Async only | on where qualified | off |
| Compile only | off | on where qualified |
| Combined | on where qualified | on where qualified |

Use direct within-block Java ratios, defined in §7, to isolate each change and its
interaction on the same runtime; do not derive them by dividing Java/Python aggregates.
Run TF32=1 headline sessions and TF32=0 correctness/precision sessions in fresh processes.
Headline timers have no tracing, binding counter, profiler or per-step diagnostic
instrumentation. Diagnostics are separate arms.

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

### Device-hour envelope and timeout policy

The 8.2 findings §7 estimated about 4.7 device-hours for one Java/Python session and
1.83 hours for its slowest 4-bit/2048 cell. These are historical planning inputs, not 9.1
measurements. A linear five-worker versus two-worker estimate is about 11.75 hours per
comparison session and 4.58 hours for that cell, before additional variability or trace cost.
The original four-hour cell limit is therefore not retained for five-worker comparisons.

Freeze these initial limits in WP0; durations are elapsed seconds with sequential workers:

| Run kind | Worker limit | Cell limit | Session limit |
| --- | --- | --- | --- |
| WP0 no-change B/P baseline | 1,800 | 14,400 | 43,200 |
| Five-worker comparison blocks | 3,600 | 28,800 | 86,400 |

Budget four complete baseline sessions (two per precision mode, at most 48 device-hours),
four complete comparison sessions (two per mode, at most 96 device-hours), and a shared
16 device-hours for pilots, probes, controlled-adapter checks, diagnostics and VLM
regressions: **160 device-hours** total ceiling. Linear planning estimates are roughly
19 baseline + 47 comparison hours,
plus the additional work, not a promise that the historical speed will recur. A device-hour
means one hour reserving this host for these sequential measurements, not GPU kernel time.

The launcher enforces worker/cell/session deadlines and tracks the cumulative reservation
budget across sessions and retries. Stop on the first exhausted applicable limit and retain
all partial evidence; retries consume the same budget. If pilots or full runs cannot fit,
review an explicit budget amendment before proceeding. No 9.1 measurements or long-running
host reservation is being executed by this planning PR.

## 7. Acceptance, defaults and remaining work

A default-on optimization needs six complete blocks in every cell it claims, in two
independent sessions with counterbalanced order. For warm decode throughput, its median
improvement must exceed the larger of 5% or the no-change baseline repeatability spread
measured in WP0, in both TF32=1 sessions. TF32=1 decides the performance benefit for defaults;
TF32=0 must pass correctness and need not show a gain, but a throughput slowdown exceeding
its metric-specific threshold in both TF32=0 sessions blocks a default across both modes.
Keep the option disabled unless a separately reviewed TF32=1-only default explicitly retains
the TF32=0 fallback. The latency/memory regression guards below also apply in each mode.
Freeze these definitions beside the block schedule in the versioned schema before measurement:

- For each worker and metric, `m` is its type-7 median of the 20 measured requests;
  first request and warmups are excluded. Peak-only fields use that worker's recorded peak,
  explicitly identified in the schema rather than relabeled a per-request median.
- For cell `c`, block `b` and Java arm `X`, compute the direct ratio
  `r[X,c,b] = m[X,c,b] / m[B,c,b]`. Aggregate only within one session/cell as
  `R[X,c] = type7Median(r[X,c,1..6])`. Never use a ratio of aggregated Java/Python ratios,
  pool sessions, or substitute an unpaired baseline from another block.
- Throughput is higher-is-better: improvement is `R - 1`, regression is `1 - R`.
  Latency and memory are lower-is-better: improvement is `1 - R`, regression is `R - 1`.
  Publish signed values, the raw ratios and absolute measurements, even if they are negative.
- For each metric/cell and each WP0 baseline session, calculate
  `spread = (type7P90(m[B,1..6]) - type7P10(m[B,1..6])) / type7Median(m[B,1..6])`.
  Use the larger spread of the two WP0 sessions in that precision mode and
  `threshold = max(0.05, spread)`. Denominators must be positive and finite; a zero
  baseline memory field gets absolute reporting only and cannot satisfy this ratio gate.
- For interaction, publish `R[AC] / (R[A] * R[C])` per metric/cell/session as a descriptive
  factor, not a substitute for direct combined-versus-baseline acceptance. Also publish
  within-block AC/A and AC/C ratios aggregated by the same median rule.

These are proposed engineering decision thresholds, not a roadmap parity definition.

Within the same qualified scope, a regression exceeding its metric-specific threshold in
both comparison sessions in TTFT, full generation time or memory blocks a broad default;
narrow the supported scope or keep the option disabled and report why. Always publish
absolute and relative memory/latency
values, including compile startup cost. Unstable/incomplete cells cannot justify enablement
for those workloads. Correctness, bounded ownership and failure handling are hard gates
regardless of speed; no amount of throughput compensates for changed precision assertions.

Completion requires:

- [x] Preparatory identity recorded; the 2026-12-11 step-6 record reviewed as a
  pre-freeze recheck candidate, the freeze change's own fresh step-6 recheck (§3
  pairing procedure plus runtime/environment identity refresh) reviewed immediately
  before the baseline freeze, 9.0 closing at the freeze under its §3 rule (effective
  at the freeze-act PR's merge), and the final identity verified.
- [ ] WP0 baseline and WP1 findings, including reviewed API/lifetime decisions.
- [ ] Core foundations and each consumer reviewed separately, with independent opt-outs.
- [ ] Existing assertions unchanged; new lifecycle/error/precision tests execute in CI.
- [ ] Four-arm report with reproducible, digest-verified raw evidence and qualified defaults.
- [ ] Text-family ratios and VLM regression scope stated accurately, including unresolved cells.
- [ ] Documentation, examples and inventory updated; deferred hypotheses and residual gaps named.

Writing this plan closes none of those implementation gates. Subsequent implementation PRs
record results against this list rather than changing the meaning of older evidence.

## Scope amendment — 2026-12-09: exclude `qwen3-8b-4bit/2048` from the baseline acceptance scope

Dated owner scope amendment. The decision of record is the operator-local
`~/jmlx-evidence-archive/phase9-1/scope-amendment-2026-12-09-exclude-4bit-2048.md`
(recorded 2026-12-09 23:19 +0100), remedy option (1) of the slowest-cell pilot budget
review closure; this section is the repository-side record. The pilot's closure record,
attempt outputs and budget ledger live in the same archive.

**Decision.** The cell `qwen3-8b-4bit/2048` is excluded from the Phase 9.1 WP0 baseline
acceptance scope. The baseline acceptance scope is the remaining eight cells:
`qwen3-0.6b` at 32/512/2048, `qwen3-8b-4bit` at 32/512 and `tinymistral-6x248m` at
32/512/2048. Each of the four no-change baseline sessions therefore covers 8 cells × 6
blocks × 2 arms = 96 workers (not 108). Comparison-session scope is not decided here
(see below).

**Basis.** The slowest-cell pilot (`qwen3-8b-4bit/2048`, session 1, precision 1,
2026-12-09) ran the full launcher → wrapper → worker → budget stack and produced a clean
instrumented timeout: worker-000 exhausted the frozen 1,800 s worker wall-clock budget
after 7 of 26 requests (`io_affected: true`). Request [0] (warm page cache) ran 21.5 s;
requests [1]–[6] ran ~277–299 s each as the 4.6 GB (4.3 GiB) mmap'd checkpoint's page
cache was evicted. Cold arithmetic: 26 × ~277 s ≈ 7,200 s ≈ 4× the worker budget
and ~6× the 14,400 s cell budget — the cell fits the frozen budgets only if the checkpoint
page cache stays resident for the entire run, which does not hold under omlx-resident host
conditions. This matches the Phase 8.2 precedent for the cell (controlled 4bit/2048
closed `incomplete`/`unstable`; open item wp3[2] required a dated owner scope amendment).
Step 5's "do not shorten the accepted workload" rule does not apply to this cell: the
remedy is scope exclusion, not workload shortening, and the rule continues to protect the
accepted workload of every in-scope cell, unchanged. Attempt 1 (environmental SIGKILL
under host memory pressure) is retained in the archive as a failed attempt.

**What this amendment does not do.** No frozen artifact is modified: the protocol, the
workload manifest (`tools/decode-baseline/workloads.json`, SHA-256 `e8c77301…`, which
continues to define all nine cells — §6 above is unchanged), the frozen worker sources,
the metric contract, the six run policies and their `code_sha` bindings, and the frozen
budgets (worker 1,800 s / cell 14,400 s / session 43,200 s) are untouched; nothing is
rebound. The cell does not acquire a passing measurement gate: no baseline acceptance,
qualification or ratio is claimed for `qwen3-8b-4bit/2048`, and no historical input,
classification, ratio or sample count changes. Stock `qwen3-8b-4bit/2048` remains blocked
per the 2026-11-14 amendment (`req/phase8-2-benchmark.md`); this amendment decides the
controlled baseline scope only.

**Mechanics.** The launcher's session spec had no cell-filter field when this decision
was recorded (the only optional field was `pilot_cell`), so the exclusion is expressed
at the session job set level: baseline session job sets simply do not include
`qwen3-8b-4bit/2048` jobs. *(Amended 2026-12-13, owner-approved: the launcher gained an
optional `cells` field selecting complete cells of the reconstructed frozen plan, and
the eight-cell job set is expressed through it at launch; the frozen protocol, manifest
and the exclusion itself are unchanged.)* Budget impact:
the baseline linear planning estimate (~19 device-hours for four sessions over nine
cells) scales to roughly ~17 device-hours at eight cells; the 160 device-hour total
ceiling and the baseline allowance (48 device-hours for the four sessions) are
unchanged. These are planning estimates, not promises. The envelope itself is not yet
validated for the eight in-scope cells (the only pilot covered the excluded cell and
timed out); that open item is recorded with the WP0 remaining gates.

**Flagged, not decided here.** The same cold-cache arithmetic applies to the five-worker
comparison blocks (3,600 s worker limit: cold ~7,200 s > 3,600 s). Whether the exclusion
extends to the comparison sessions' scope is not decided by this amendment; it is
deferred to the owner for a decision when comparison sessions enter scope (after the
freeze review).

## Qualification acceptance — 2026-12-11: accept step 4's controlled logit/greedy requalification

Dated owner decision. The decision of record is the operator-local
`~/jmlx-evidence-archive/phase9-1/qualification-acceptance-2026-12-11.md` (recorded
2026-12-11, with the owner's scope clarification of the same date); this section is
the repository-side record.

**Decision.** The owner accepts the Phase 9.1 WP0 step-4 controlled logit/greedy
requalification: the six offline compare+verify reports for `qwen3-0.6b` (dense),
`qwen3-8b-4bit` (quantized) and `tinymistral-6x248m` (MoE) in both TF32 modes and both
runtimes, under the six reviewed and approved tolerance policies (PR #139, bound to
code_sha `6318c298`). The accepted scope is the inherited 32-token prompt per case —
33 fixed-context logit rows and 16 greedy rows — as recorded by the 2026-12-09 capture
run. The quantized case's greedy margin gate is false by design on its exact top-2 tie
rows (greedy rows 6 and 10), as its approved policy reason records.

**What this acceptance does not do.** It does not establish 512/2048-prompt
qualification or the 128-token headline contract. It does not decide the separate
step-4 stock-record question — whether the inherited Phase 8.2 stock-divergence record
satisfies it (stock `qwen3-8b-4bit/2048` is blocked and five of nine stock cells
diverge) — which was open at the time and is decided by the stock-record inheritance
decision below (2026-12-12). It does not validate the device-hour envelope for the
eight in-scope cells (step 5); the owner directed piloting the slowest in-scope cell
on 2026-12-12, the pilot completed the same day, and its record (validated at
precision 1, with the TF32=0 extrapolation and the headroom criterion stated) is the
envelope-pilot section below. It does not decide the comparison-session scope
question the scope amendment above flags. And it does not by itself make any model
baseline-eligible: the four baseline sessions still come after the step-6
unconditional recheck, the freeze review and the freeze, at the eight-cell scope.

**Evidence.** The six comparison reports, the policy digests and the archive's 30-entry
capture/job/report digest manifest are committed under
`req/plans/evidence/phase9-1-wp0-qualification-2026-12-09/` (PR #142, merged
`09b6713`); the 643 MB captures are digest-pinned in the operator-local archive under
`~/jmlx-evidence-archive/phase9-1/`. The reports' `qualification_status: pending` and
`baseline_eligible: false` fields are hardcoded tool constants; the acceptance lives in
this record, not in regenerated reports.

## Stock-record inheritance — 2026-12-12: accept the inherited Phase 8.2 stock record (scoped)

Dated owner decision. The decision of record is the operator-local
`~/jmlx-evidence-archive/phase9-1/stock-record-inheritance-2026-12-12.md`; this
section is the repository-side record.

**Decision.** The owner accepts the inherited Phase 8.2 stock-divergence record as
step 4's separate stock record, scoped: a fresh stock capture is a precondition for
any later comparison that uses stock `mlx_lm` as the reference (including §6's
separately named production-pipeline comparison if its Python side is the stock
loop), not for the freeze. At that point the 8.2 deferral applies directly:
investigate the divergence first, then capture fresh stock IDs on the frozen identity
in both TF32 modes.

**Basis.** Stock is not part of what gets frozen or measured — the baseline arms are
controlled B/P, and the qualification tool refuses stock captures outright; step 4's
stock record only keeps stock timing from being presented as a matched comparison,
which the 8.2 record already does (all five divergent stock ratios stay rejected).
The 2026-11-14 8.2 deferral is tied to a matched-stock performance claim, which the
baseline makes none of. The owner compared the 8.2 stock run's commit (`cc0c603`)
with main; the agent re-verified the claims with `git diff` on 2026-12-12:
`jmlx-core`/`jmlx-ffi`/`jmlx-tokenizer` main sources are byte-identical; in
`jmlx-models` only 12 Phase 8.3 scheduler/adapter/embedding files changed and
`DecoderModel.generate` — the path the stock adapter calls — did not;
`BaselineAdapters.java` and `BaselineWorker.java` are unchanged; the Python worker
sources stay frozen/pinned and the step-6 record re-verified the same 202 `mlx_lm`
source digests. The divergence is a real two-loop difference, not noise (0/120
identical IDs in the same five cells, the other four exact), fitting the documented
`mlx_lm` structural differences; the blocked stock 4bit/2048 cell had identical
greedy IDs (only its timing attribution is blocked) and is outside the 8-cell scope
anyway.

**Gaps this decision states explicitly.** (1) TF32=0 was never recorded for stock —
the 8.2 stock run recorded only `MLX_ENABLE_TF32=1`; step 4's "both TF32 modes" is
read as covering the controlled check, not the inherited stock record. (2) The native
library bytes may differ: the 8.2 stock reports record no native hashes, and
`bootstrap-native.sh` gained compile flags after `cc0c603` (the flag-level change is
confirmed; the byte difference is an inference, not a measurement — a behavioural
change is unlikely but unverified, and the 9.0 records only prove the staged files
unchanged since 2026-12-06). (3) The host moved from macOS 27.2.0 to 27.2.1.

**What this decision does not do.** No frozen artifact changes: worker sources,
protocol, workloads.json (`e8c77301…`), the six policies, budgets and native pins are
untouched. The 2026-12-11 qualification acceptance is unchanged; this closes only the
separate stock-record question. The freeze path is unchanged: the owner's freeze
review, the freeze change's own fresh step-6 recheck (§3 pairing procedure plus the
runtime/environment identity refresh), then the four baseline sessions at the 8-cell
scope. No stock cell is promoted to a passing gate or a matched comparison; the
blocked stock 4bit/2048 cell stays blocked.

## Envelope pilot — 2026-12-12: the slowest in-scope cell validates the device-hour envelope at precision 1 (step 5)

Dated owner decision and same-day pilot run. The decision of record is the
operator-local `~/jmlx-evidence-archive/phase9-1/step5-envelope-pilot-2026-12-12.md`;
this section is the repository-side record.

**Decision.** The owner directed piloting the slowest in-scope cell (rather than
accepting the 4bit/2048 pilot plus the ~17-device-hour linear estimate) to validate
the device-hour envelope for the eight in-scope cells. Per the Phase 8.2 controlled
summary the slowest in-scope cell is `qwen3-8b-4bit/512` — the only unstable
in-scope cell (Java full-generation p10 1.79 s / p90 6.05 s per request; every
other in-scope cell ran 3–10× faster) — and it shares the checkpoint whose page
cache could not stay resident at the excluded /2048, making it the correct envelope
stress target.

**Run.** The pilot ran the established preparatory stack (capture worktree clean at
the policy-bound `6318c298`, classpath regenerated, pre-launch headroom checked:
system memory free 50% at the pre-launch operator check (`memory_pressure -Q`);
during the run, memory free read 54% at session start (the launcher's first host
snapshot) and 40–47% in every reading thereafter, across the 24 per-worker host
snapshots) at session 1, precision 1 (`MLX_ENABLE_TF32=1`),
`pilot_cell: qwen3-8b-4bit/512`. Launcher exit 0 (transport-complete), elapsed
828.9 s. All 12 workers (6 blocks × B/P arms) finished `status: ok` with 26/26
requests each and `io_affected: false` on every request; the io-thrashing regime of
the excluded cell did not reproduce. Worst worker (block 1 B arm, cold page cache):
measured requests 3.04–6.04 s; its measured wall-clock, priming included, was
111.0 s — 6.2% of the frozen 1,800 s worker budget (~16× headroom; the session
report's 111.9 s adds the transport wrapper). A conservative bound only: scaling
the worst single request across all 26 gives ≈157 s ≈ 8.7% (~11×); its near-
equality with the 8.2 p90 (6.05 s) is coincidence, not corroboration (one request
maximum vs a p90 over 11 pair medians). Later blocks settled faster (B arm
~1.8–1.9 s, P arm ~1.5–1.6 s per measured request) as the page cache warmed across
the session — descriptive only; the pilot produces no ratio or baseline claim. The
pilot charged 828.9 s to `shared_other` (ledger: 3 finished entries, 0 open).
Digest anchors: session report SHA-256 `63089d3e…`, plan digest `10a620b0…`,
budget history head `7ef9f752…` (full values in the archive record).

**Envelope verdict.** At precision 1 (`MLX_ENABLE_TF32=1`), the precision this
pilot ran, the device-hour envelope is validated for the eight in-scope cells: the
full-budget worker path completes on the slowest in-scope cell with ~16× headroom
on the measured worst worker, and the frozen budgets need no amendment (worker
1,800 s / cell 14,400 s / session 43,200 s). Precision 0 (`MLX_ENABLE_TF32=0`) is
extrapolated, not measured: no in-scope cell has any TF32=0 timing (the 8.2 timing
runs were TF32=1 only), and the baseline includes two TF32=0 sessions. The owner's
reasoning for the low risk: the slowest float cell in 8.2 had a worker wall of at
most about 42 s (owner statement), far under any budget, and TF32 plausibly
matters little for a 4-bit cell — explicitly an inference, not a measurement. The
TF32=0 sessions still run under the same frozen budgets with the headroom
criterion, so an unexpected slowdown would surface as a budget failure, not a
silent overrun.

**Pre-launch headroom criterion (established here; rounds 5–6 corrected).** No prior
record defined a pass/fail check — the launcher records memory state in per-worker
host snapshots but never gates or floors on them; the practice since the
2026-12-09 attempts is now defined in two parts, because the verified readings
separate cleanly into launch and in-run readings. **Launch gate: system memory
free ≥ 50% once, before launching any multi-worker session.** The gate reading is
the `/usr/bin/memory_pressure -Q` line "System-wide memory free percentage" taken
immediately before launch — the same command and line the launcher's per-worker
host snapshots record — and the operator records that exact value in the session's
archive notes; the launcher's first host-before snapshot is the machine-recorded
confirmation, archived with the session. The gate applies once per session, not
per worker (the later workers' host-before snapshots are in-run readings). The
pilot's readings: the operator's immediately-pre-launch check read exactly 50%
(clears the gate at the boundary), and the launcher's first host snapshot read 54%
at session start; the 2026-12-09 attempt 1 launched at 27% and was killed by the
OS, so the gate would have blocked it. **In-run floor: every per-worker host
snapshot must read ≥ 40%, checked during the session, not only after it.** The
pilot's every reading after the session start was 40–47%, so the floor matches
the condition the envelope was validated under. The launcher records the
snapshots but cannot enforce the floor, and each worker writes its host snapshots
as it finishes, so the operator reviews the floor **after each cell boundary**
(and again after the session) — cell boundaries come from each worker's
`identity.cell` in the session's `plan.json`: a baseline session can run up to
43,200 s with 96 workers across 8 cells, and a breach found only at the end
would spend up to ~12 device-hours on a run then marked condition-breached. A
reading below 40% is a breach of the validated condition and **stops the
session**: stop it by sending **SIGINT, SIGTERM or SIGHUP to the launcher
process — never SIGKILL** (Ctrl-C is SIGINT and stops cleanly; the launcher
catches these signals, kills and reaps the running worker, and finalizes the
budget reservation, so only the elapsed time is charged — unless worker
termination cannot be confirmed within the launcher's 5 s reap window, in which
case the launcher raises `worker termination unconfirmed; full reservation
retained`, keeps the full reservation, and the README's recovery rule applies;
this rare edge is intended launcher behaviour, so the charge statement is not
unconditional; SIGKILL, or killing a worker directly, leaves the reservation
unresolved, which blocks every later launch until recovery with reviewed
termination evidence and accounting reconciliation — see the tools README). The
partial evidence and charged elapsed time are recorded as-is, the breach and the
readings go into the session's archive notes, the session's feasibility conclusion
is marked condition-breached, and the owner decides any re-run. There is no
tolerance band — the floor is the validated condition itself; only the owner may
grant a dated exception.
**Known limit, stated honestly:** the launch gate does not catch the 2026-12-09
attempt 2 — it launched at 53% free and still thrashed (24% after its worker),
because that failure came from the cell's memory footprint (the 4.6 GB
checkpoint's page cache at /2048), not from launch headroom; the in-run review is
what surfaces that regime. On a launch-gate failure: do not launch; wait for
pressure to ease and re-check; if it does not recover, abort and record the
attempt and the readings in the operator-local archive. Stopping the omlx-server
is not an agent action — this agent session rides on it — so that decision
belongs to the owner.

**What this does not do.** The pilot is not an acceptance session and cannot
substitute for the four step-7 baseline sessions. No frozen artifact changed — the
budgets were validated, not amended. The stock-record decision above and the
qualification acceptance are unchanged. The comparison-session scope question stays
deferred to the owner after the freeze review. Remaining before the freeze: the
owner's freeze review and the freeze change's own fresh step-6 recheck (§3 pairing
procedure plus the runtime/environment identity refresh); then the four baseline
sessions at the 8-cell scope.

## Step 7 baseline qualification acceptance — 2026-12-14: the baseline is qualified, with an explicit disposition of the contamination and the rerun

Dated owner decision, given in the recording session after PR #148 merged (the
owner confirmed the disposition after being shown that the rerun is a separate
verified pair — the original stays preserved — and that no further rerun is
required or authorized). The decision of record is the operator-local
`~/jmlx-evidence-archive/phase9-1/step7-qualification-acceptance-2026-12-14.md`;
this section is the repository-side record.

**Decision.** The owner accepts the WP0 step-7 no-optimization baseline as
qualified: the eight in-scope cells in both TF32 modes at frozen capture HEAD
`781cc64124c7e58f201ab0244ea551b36aa0b595` (the four acceptance sessions —
384/384 workers transport-complete — plus the owner-authorized verification
rerun). The acceptance disposes of the 2026-12-14 quiet-host deviation on the
committed record alone:

- TF32=0 is governed by the precision-0 session-1 plus session-2 repeatability
  pair (`repeatability-baseline-precision0-2026-12-14.json`); its maximum
  threshold across the eight cells is 8.134% (qwen3-8b-4bit/32 inter-token
  p90; the same cell also carries 7.134% inter-token p50, 6.970% streaming
  decode throughput and 6.956% full generation — every other cell sits at the
  5% floor).
- TF32=1 is governed by the precision-1 session-1 plus rerun1 pair
  (`verification-rerun1/repeatability-baseline-precision1-rerun1-2026-12-14.json`);
  all six qwen3-8b-4bit/512 thresholds clamp at the 5% floor (Java block
  throughput medians 76.798–77.216 tokens/s, with no recurrence of the
  original 47.791 tokens/s block-2 outlier). The full set of above-floor
  thresholds is qwen3-0.6b/32 prefill 70.803% and TTFT 52.662%;
  qwen3-0.6b/2048 prefill 12.004% and TTFT 11.886%; and qwen3-8b-4bit/32
  inter-token p50 5.464%, inter-token p90 5.162% and streaming decode
  throughput 5.042%. Every other threshold is at the 5% floor.
- The original precision-1 session 2 and its repeatability pair remain
  preserved unchanged as historical evidence with their contamination
  explicitly marked (qwen3-8b-4bit/512: streaming throughput 18.937%,
  inter-token p90 35.859%, inter-token p50 30.499%, full generation 28.251% —
  these four thresholds have the interference attribution established in the
  completion review). That pair also has qwen3-8b-4bit/512 prefill 11.118%
  and TTFT 11.132%, qwen3-0.6b/512 prefill 20.646% and TTFT 18.474%, and
  tinymistral-6x248m/512 prefill 13.925% and TTFT 12.391%. These six additional
  thresholds are classified as session-2-dependent and potentially affected by
  the quiet-host deviation: all fall to 5% when session 2 is replaced by the
  rerun, but interference versus timing-group causation is unverified. The
  original pair as a whole does not govern the acceptance bars; no threshold
  was recalculated or removed.
- The qwen3-0.6b/32 prefill timing-group limitation is recorded with the
  qualification: the governing TF32=1 pair retains the 70.803% prefill and
  52.662% TTFT thresholds inherited from session 1 (the original session 2's
  79.921% stays with the preserved pair). The mechanism is unverified; a
  p90–p10 spread over six medians spanning timing groups is not a stable
  estimate, and a later group switch must not be interpreted by itself as a
  gain or regression.
- No further runs are required or authorized for qualification; the
  completion-review addendum's "no further run is authorized" stands, and this
  acceptance resolves its addenda on the committed record.

The committed step-7 evidence keeps its hardcoded tool constants
(`qualification_status: pending` and `default_enablement: false` in the
summaries and repeatability reports; `baseline_eligible: false` belongs to
the separate step-4 qualification reports); the acceptance lives in this
record and the decision-of-record file, exactly as for the 2026-12-11
qualification-gate acceptance.

**What this does not do.** No removal, recalculation or overwriting of the
original contaminated evidence; no default enablement (§7 still gates every
default on the per-optimization acceptance — the qualifying spreads are that
gate's repeatability inputs, not a result); no comparison session is run or
authorized by it; the qwen3-0.6b/32 timing-group mechanism stays unresolved; no
frozen artifact, budget or ledger change.

## Comparison quiet-host enforcement — 2026-12-14: keep the operating agent off this host

Dated owner decision. The decision of record is the operator-local
`~/jmlx-evidence-archive/phase9-1/comparison-quiet-host-enforcement-2026-12-14.md`;
this section is the repository-side record.

**Decision.** Before any comparison session runs or spends any part of the
345,600 s comparison allowance, quiet-host compliance is enforced by keeping
the operating agent off this host: the agent session served by this host's omlx
server — the inference client the owner identified as the source of the
2026-12-14 interference — must not be active on this host during a comparison
session. The owner operates the comparison launches and monitoring from a
different client with this agent session shut down, following the
2026-12-13 operator-handoff pattern. This eliminates the self-interference
source rather than detecting it: the owner chose this over the two other
enforcement options the plan carried (carrying the rerun's sampled serving
guard forward, or requiring the server unloaded or stopped).

**Basis.** The original interference was this host's own operating agent; the
verified rerun showed the guard passes only with the server present but the
model unloaded (RSS 727,632–727,712 KiB, CPU 0.1%), and a detection-threshold
guard (CPU ≥5% or RSS ≥1 GiB) could block a launch onto an already-busy
server — the rerun's guard ran pre-launch as well as at review points — but
could not prevent interference that starts mid-run. The comparison allowance
is twice the baseline allowance, and the plan already required a dated owner
decision before it is spent, because the memory floor and `io_affected:
false` both missed the original interference.

**What this does not do.** No server stop, model unload, process
reconfiguration or comparison launch by the agent is authorized or implied; the
frozen protocol is unamended (the ≥50% launch gate, the ≥40% in-run floor with
its cell-boundary reviews, and the SIGINT/SIGTERM/SIGHUP stop rule remain in
force for comparison sessions); the rerun's sampled serving guard is not
carried forward as the enforcement mechanism; no comparison session is run or
scheduled by this decision — the comparison runbook and tooling work remains
to be prepared for the off-host operator.

**Owner review addendum (PR #149 round 1, 2026-12-14).** Keeping this agent
off the host removes the known interference source but no longer detects
other clients: omlx-server stays resident, and any client can trigger loading
a model into it. The comparison runbook must therefore include a post-session
audit of the archived per-worker `host-before.json`/`host-after.json`
snapshots — `omlx-server` CPU/RSS, and any process with high CPU or large
RSS — as a recorded check, not an enforcement gate. It gives recurrence
detection at no measurement cost and would catch a recurrence from a client
other than this agent.

**Repository review correction and proposals — 2026-12-15 (not an owner
decision).** The Decision, Basis and round-1 addendum above retain the
2026-12-14 wording as historical records. Their attribution of the interfering
client to the operating agent is not established by the committed evidence:
the owner identified OpenCode, but the record does not show it was this agent's
session. Keeping the operating agent off this host therefore does not establish
that OpenCode or other clients are inactive. The rerun guard **passed with** the
server present and model unloaded (CPU 0.0–0.1%, RSS 727,632–727,712 KiB);
the evidence does not establish that it passes **only** in that state.
The post-session audit detects recurrence, including from OpenCode; it does
not prevent it. These corrections do not revise the owner's recorded decision.

The following are **reviewer proposals pending owner approval**, not binding
conditions or an approved launch gate:

- Document the launch/monitoring client's identity and whether it runs on this
  host or elsewhere, and how it avoids inference through this host's omlx-server.
- Define the handoff: give the owner prepared launch commands and evidence/stop
  instructions, shut down the operating agent before measurement, and keep it
  inactive through session end. The historical "2026-12-13 operator-handoff
  pattern" reference does not define those steps in this repository.
- Require OpenCode to remain inactive against this host's omlx-server during
  measurement, whether or not it is the operating agent. A different client,
  local or remote, can still load a model through that server.
- Make documentation of these checks a pre-launch runbook gate, alongside the
  already approved post-session snapshot audit (which remains a recorded check,
  not an enforcement gate).

The [draft comparison runbook](../../tools/decode-performance/COMPARISON-RUNBOOK.md)
now records the proposed handoff and approved audit. Execution readiness remains
pending, as does owner disposition of these
proposals. No owner approval is recorded for them. The operator-local
`comparison-quiet-host-enforcement-2026-12-14.md` was inspected on 2026-12-15
and still contains the historical decision and round-1 addendum above, not
these proposals. Neither commit `3107f06` nor this follow-up updates any of the
three operator-local decision-of-record files. Repository review corrections
and proposals are recorded separately here; they must not be read as approved
amendments to those files. If the owner adopts an amendment, record that dated
approval in both the repository and the corresponding decision-of-record file.

## Comparison session scope — 2026-12-14: the 4bit/2048 exclusion does not extend to comparisons

Dated owner decision. The decision of record is the operator-local
`~/jmlx-evidence-archive/phase9-1/comparison-scope-2026-12-14.md`; this
section is the repository-side record.

**Decision.** The 2026-12-09 exclusion of `qwen3-8b-4bit/2048` does not extend
to the comparison sessions: comparison sessions cover all nine cells of the
frozen workload manifest, including `qwen3-8b-4bit/2048` (the frozen plan's
270-worker comparison session). This decides the question the scope amendment
above flagged and deferred to the owner "when comparison sessions enter scope".

**Session-level consequence — stated and accepted knowingly (PR #149 review
rounds 1–2, 2026-12-14).** The frozen tools do not confine a failure to its own
cell: in `tools/decode-performance/launcher.py`, a worker failure or an
exhausted worker/cell/session deadline stops the whole session — the worker
loop breaks, every later worker stays `not-started`, and the session closes
incomplete. The frozen plan builds cells in manifest order and reverses them
for session 2, so `qwen3-8b-4bit/2048` runs FIRST in session 2, followed by
`qwen3-8b-4bit/512` and `/32`. If that cell's first worker times out cold —
the 3,600 s worker limit versus the ~7,200 s cold arithmetic this decision
records — session 2 in each precision mode ends before any of the other eight
cells run; those eight cells would then have no counterbalanced
session-1+session-2 comparison pairs, and recovering them needs another
owner-authorized session (budget and wall-clock). The owner, shown this
verified consequence, chose to keep the nine cells and accept it knowingly
rather than extend the exclusion to comparisons or change the frozen
ordering/failure semantics in the not-yet-built comparison tooling (a change
of that kind would itself need a protocol decision). On the recorded
mechanism the timeout is the expected outcome, not an unlikely one: the
envelope-pilot section's "Known limit" records that the 2026-12-09 attempt 2
launched at 53% free and still thrashed because the failure came from the
cell's own memory footprint (the 4.6 GB checkpoint's page cache at /2048),
not from launch headroom, and the Phase 8.2 reference findings (§7.3) record
that the cell's fast first request only inherited resident checkpoint pages
from the preceding cell before the 2048 run's larger KV-cache and
prefill-activation footprint reclaimed them (a dd-primed request still
degraded to ~285 ms/token within the same request; the host's file-cache
trim does not keep 4.6 GB stably resident even with 65% of RAM free).
Quiet-host enforcement changes none of that, so the mechanism predicts the
cold-regime timeout regardless of it; "unverified" remains only in the sense
that the regime is host/cache-state dependent (the same cell measured
4.75–5.89 s per request in the Phase 8.2 Python pilot).

**Basis.** The owner's choice between extending the exclusion (eight cells,
matching the qualified baseline scope) and keeping all nine cells with the
risk stated above at both its cell level and its session level. The same
cold-cache arithmetic that excluded the cell from the baseline applies to the
five-worker comparison blocks, so under non-resident page-cache conditions the
cell is expected to close `io_affected`/unstable/incomplete; such a cell
cannot justify enablement (§7). The Phase 8.2 precedent (the controlled
4bit/2048 cell closing incomplete/unstable) is the recorded context.

**What this does not do.** No change to the frozen workload manifest,
protocol, budgets, session ordering or failure semantics, or the 2026-12-09
baseline exclusion: the baseline acceptance scope remains eight cells, and no
baseline, qualification or ratio is claimed for `qwen3-8b-4bit/2048`. No
comparison launch is authorized by it (the quiet-host decision and the
comparison tooling work gate that). It does not pre-decide the §7 treatment of
a completed comparison measurement for a cell without a qualified baseline
spread — that is resolved when comparison results exist, with owner review if
ambiguous. Stock `qwen3-8b-4bit/2048` stays blocked per the 2026-11-14
amendment in `req/phase8-2-benchmark.md`.

**Repository scope correction — 2026-12-15 (not an owner decision).**
The Session-level consequence and Basis above preserve the 2026-12-14
rounds 1–2 wording as history, including its withdrawn recovery claim. The
following correction is not covered by the owner's historical acceptance.

Section 6 freezes "Stop on the first exhausted applicable limit": an exhausted
worker/cell/session deadline stops the session. The current B/P launcher also
stops on other worker failures, leaving later workers `not-started`, but it
accepts only `preparatory` and `acceptance` purposes and builds baseline plans.
No comparison launcher exists yet; extending its non-deadline failure behavior
to comparisons is an implementation inference, not a frozen comparison rule.

`protocol.session_plan` builds cells in manifest order and reverses them for
session 2, so `qwen3-8b-4bit/2048` runs FIRST in session 2, followed by
`qwen3-8b-4bit/512` and `/32`. If that cell's first worker times out cold —
the 3,600 s worker limit versus the ~7,200 s cold arithmetic from the
2026-12-09 scope amendment — session 2 in each precision mode ends before any
of the other eight cells run. All nine cells then lack complete counterbalanced
session-1+session-2 comparison pairs. Under §7, no cell can support a default-on
claim: every claimed cell needs six complete blocks in each of two independent,
counterbalanced sessions.

An unchanged session-2 retry starts with the same cell and repeats the expected
timeout. Another owner-authorized session alone therefore cannot recover the
pairs. Recovery requires an explicit owner scope or ordering decision, as well
as authorization for the additional budget and wall-clock use. Owner
re-confirmation of the nine-cell scope under the corrected consequence is
pending; no acceptance of that consequence is recorded.

See the historical mechanism paragraph above for the expected timeout and cache-state caveat.

The operator-local decision-of-record file
`~/jmlx-evidence-archive/phase9-1/comparison-scope-2026-12-14.md` was inspected
on 2026-12-15. It still holds the withdrawn claim that another owner-authorized
session recovers the lost pairs and that the owner knowingly accepted that
consequence. Neither the earlier repository correction nor this follow-up
updates that file. The repository correction is separate from the historical
decision; it is not an approved amendment to the decision of record. Any owner
re-confirmation or revised scope/ordering decision must be recorded with its
date in both the repository and the operator-local file. Until then, the
nine-cell scope under the corrected consequence remains pending owner
re-confirmation, rather than a settled acceptance.

[roadmap]: ../full-roadmap.md#91--decode-performance-parity-with-mlx_lm
[publication]: ../phase8-4-publication-report.md
[runtime]: phase9-0-plan.md
[refresh-2026-12-11]: evidence/phase9-0-2026-12-11/README.md
[step6-recheck]: evidence/phase9-0-step6-recheck-2026-12-11/README.md
[freeze-recheck]: evidence/phase9-1-freeze-recheck-2026-12-12/README.md
[step7-baseline]: evidence/phase9-1-wp0-baseline-2026-12-14/README.md
[step7-review]: evidence/phase9-1-wp0-baseline-2026-12-14/completion-review-2026-12-14.md
[step7-server-log]: evidence/phase9-1-wp0-baseline-2026-12-14/server-log-review/omlx-server-2026-12-14T1426-1430Z.log
[baseline]: ../phase8-2-benchmark.md
[protocol]: ../../tools/decode-baseline/README.md
[wp0-tools]: ../../tools/decode-performance/README.md

## WP1 amendment — 2026-12-30: API and lifetime decisions before WP2

This amendment is a proposal until its PR is reviewed and merged. Where it differs from §3 or §4,
it replaces them. It rests on the finite WP1 probes linked in §4; none of them used a real-size
model or a quiet host, and none measured a performance benefit.

### Findings that decide the design

| Area | Observed | Not established |
| --- | --- | --- |
| [Retention, stream affinity, Cleaner][a-async] | Releasing vector, inputs, output or parent scope with work pending stayed correct; existing confinement rejected foreign and virtual threads | All primitives and output buffers; general Cleaner thread safety |
| [Delayed failure][a-async] | A CPU-stream cause reached the GPU-stream synchronize unchanged, and fresh requests passed | Genuine Metal command-buffer errors (no public op reproduces one) |
| [Pipeline][a-pipeline] | A step could be drained and discarded; a successor's failure could cost the kept token | Sustained overlap, saved time, membership changes, cache rollback |
| Compile [lifecycle][a-compile], [cleanup][a-cleanup], [modes][a-modes] | Reuse, callback errors and cleanup behaved; a mode change does not retrace a cached graph | Native allocation or free failures; invalid native outputs |
| Compile [specialization][a-spec] and [memory][a-memory] | Shaped wrappers trace per shape and their cache has no eviction; shapeless does not key on shape | A process-memory plateau, with or without compilation |

### Decision 1 — `asyncEval` stays, with a different completion boundary

No owned completion object is introduced: no probe or inspected source showed a resource that
closing handles or scopes releases too early. This rests on finite runs and a partial source
review.

`MLX.eval` of the retained outputs is **not** a sufficient completion boundary. In 118 of 128
poisoned drains in the overlap bundle it returned normally and the cause was first raised by the
stream synchronization. In a local run, `MLX.eval` after a thrown `asyncEval` blocked and
did not return within ten minutes. WP2 adds a drain modelled on the probes':

```java
// In se.alipsa.jmlx.core.MLX:
public static void synchronize(MLXScope scope); // drains the scope's GPU stream, then CPU
```

`synchronize` drains the scope's stream and then the default CPU stream, in that order. The GPU
drain clears only the encoder error; the CPU stream keeps its own copy of a cause, which would
otherwise surface in a later CPU-stream operation such as `MLXIO`. Both drains are attempted. The
first failure is thrown, and a later one is attached to it as suppressed.

The contract to document and test:

- Success is known only after the outputs are evaluated **and** `synchronize` has returned.
- A pending failure may be raised by any later evaluation on the thread, including the read of an
  earlier, unrelated step.
- After `asyncEval` throws, the caller must not evaluate or read its outputs, or anything built
  from them. A later clean `synchronize` does not show that they were written.
- No CPU-stream operation may run on the thread between an enqueue and its drain. A CPU drain,
  or an enqueue onto the CPU stream from the process's first MLX thread (including one MLX makes
  internally), clears the pending CPU cause. If that happens before the GPU buffer completes, the
  GPU failure can go unreported.

WP2 decides whether the facade can also make rejected outputs fail fast instead of blocking. The
block was one local observation outside the evidence bundles, so the rule above does not depend
on reproducing it.
*(Decided in WP2: it does not. Arrays derived from a rejected output are not tracked, so a check on
the submitted handles would be partial; the rule is documented on `MLX.asyncEval`.)*

### Decision 2 — compile only shapeless elementwise functions

A shaped wrapper has no cache bound for unseen shapes, so no decoder path uses `shapeless=false`.
`MLXCompile` keeps the parameter and documents that a shaped `Fn` grows with each new signature.

WP4 compiles only the SiLU/SwiGLU elementwise function with `shapeless=true`. Its cache keys on
stream, input count, rank, dtype and constants, which form a finite set for one owner thread and
a fixed set of decoder ranks and dtypes. The probes exercised shapeless reuse with one input and
a captured scalar, not this two-input function, so WP2 and WP4 must add differential tests
against uncompiled output over the supported ranks and dtypes in both TF32 modes.

Each `Fn` is applied and closed on its creating thread: an apply elsewhere would leave cache
entries that close does not erase. The §3 lifecycle contract is otherwise unchanged.

### Decision 3 — first pipeline scope and speculative failures

The first WP3 slice is narrower than §4 describes: one request, greedy, FULL retention, no
penalties or log probabilities, no scheduler. Everything else stays synchronous with a recorded
reason. The probe covered only a capacity of exactly prompt length + `maxNewTokens` - 1. WP3 may
enable a looser capacity, unbounded retention included, only after testing it against the
speculative append, and must test how a tighter one is rejected.

The scheduler, which both framework adapters use, therefore gains nothing from the first slice
and needs its own membership and drain probes.

It also needs two internal changes in `jmlx-models`: a forward path that does not evaluate logits
and caches before returning, and a decode step that accepts the previous token as a device array.
No step is scheduled beyond the token limit, and a request's cache is never reused after a
discarded step.

A speculative step is one that synchronous decode might never run. Its native failure therefore
changes outcomes in two ways, both decided here:

- **Lost token.** The failure surfaces while reading the token being kept. The request fails
  after the tokens already emitted, at most one fewer than synchronous decode would have emitted:
  none is missing when the lost token is a stop token.
  Recomputing the token is rejected for the first slice: it needs a cache rollback that does not
  exist.
- **Failed drain.** The failure surfaces after EOS, stop or cancellation, where synchronous decode
  would have finished normally. The request fails instead: no terminal `GenerationEvent` (one with
  a `finishReason`) is sent, and a cancelled request does not report `CANCELLED`. The alternative,
  logging the failure and keeping the terminal result, is rejected because it reports success
  after a failure on the request's own stream. With another failure already propagating, such as a
  listener's, the drain failure is attached to it as suppressed.

Both raise `GenerationAbortedException` with stage `speculative step`, no failing token ID and the
native `MLXException` as its cause, so callers can tell them from a listener failure and keep the
emitted prefix in `generatedTokenIds`. This also differs from synchronous decode, which throws a
native step failure unwrapped. WP3 updates the class Javadoc, which names only output decoding and
listener failures, and the `generatedTokenIds()` Javadoc, which describes only the listener case's
last token.

WP3 must measure overlap on the pinned text checkpoints and record which step each overlapping
submission was. The probe recorded only a count per request, at most one, on a tiny model; that
one may always be the first step after the prompt. Overlap is a diagnostic, not the gate: async
decode stays disabled or is removed unless it shows a repeatable time benefit that passes §7.

### Accepted limits and open items

- Metal command-buffer errors, native allocation and free failures and invalid native outputs
  cannot be provoked through public operations. WP2 covers what it can with defensive checks;
  the rest is a documented limit.
- Retained host memory has no established plateau. It also rose in controls that never compiled,
  so it does not block WP2; WP5 reports memory under §7.
- Compile mode controls remain test-only, as §3 states.

Accepting this amendment closes WP1 as an input to WP2. It does not qualify any production path.

[a-async]: phase9-1-wp1-async-findings.md
[a-pipeline]: phase9-1-wp1-pipeline-findings.md
[a-compile]: phase9-1-wp1-compile-findings.md
[a-cleanup]: phase9-1-wp1-compile-cleanup-findings.md
[a-modes]: phase9-1-wp1-compile-mode-findings.md
[a-spec]: phase9-1-wp1-compile-specialization-findings.md
[a-memory]: phase9-1-wp1-compile-memory-findings.md

## Comparison readiness amendment — 2027-01-01: eight cells and one pilot

After the merge of PR #173, the owner replied "ok go a head" to the prepared
readiness package's three requested decisions: use eight qualified baseline
cells, approve the quiet-host operator handoff, and authorize one
`qwen3-8b-4bit/512` pilot reserving up to eight hours. This is the dated
repository-side record; the [pilot handoff](phase9-1-wp5-pilot-handoff-2027-01-01.md)
records the scope, budget observation, executable inputs and operator checks.

The eight-cell selection excludes `qwen3-8b-4bit/2048`, superseding the
2026-12-14 nine-cell choice and resolving the 2026-12-15 corrected session-2
timeout consequence. Frozen ordering, workload, protocol and budget ceilings
stay unchanged; the comparison tool selects whole cells and labels reduced
scope `full_scope: false`.

The owner adopts the 2026-12-15 quiet-host proposals: document the operator's
client/locality and inference-server use, shut down the operating agent before
measurement, keep OpenCode inactive against this host's omlx server, and record
the checks as a pre-launch gate. The approved post-session snapshot audit is
retained. The owner performs the launch and monitoring with the agent inactive;
this decision records no completed host check or permission to stop other
projects' processes or unload their models.

One session-1 TF32=1 `qwen3-8b-4bit/512` B/A/C/AC/P pilot (30 sequential
workers) is authorized, charged to `shared_other`, reserving at most 28,800 s.
The reviewed balance was 54,591.66 s with no open reservations; a full
reservation leaves 25,791.66 s for further shared work. The owner accepts that
allocation. Actual elapsed time determines the charge; the canonical ledger
must be rechecked immediately before launch. No reservation or worker was
started while recording this decision.

Append this dated amendment to the operator-local scope and quiet-host records,
preserving their historical text; the operator-local pilot authorization is
`~/jmlx-evidence-archive/phase9-1/comparison-pilot-authorization-2027-01-01.md`.
Full comparison sessions need separate authorization after pilot duration,
memory, failures and remaining budget are reviewed. Memory thresholds remain
undecided; no §7 result or default enablement is claimed.
