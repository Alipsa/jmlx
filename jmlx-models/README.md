# jmlx-models

Reference local decoder-model implementations built on jmlx. The module loads Hugging Face
safetensors checkpoints and provides inference-only Llama, Qwen2, Qwen3, Mistral, Gemma v1, Phi-3,
and Mixtral decoders with a pure-Java Hugging Face tokenizer. The native runtime supports macOS on
Apple Silicon. Every supported family has committed Hugging Face tiny-checkpoint references; Qwen3
adds per-head query/key normalization, an explicit head dimension, and tied or untied output heads.

The API supports greedy generation and explicitly seeded sampling, synchronous token/text events,
raw-text and configured-chat requests, penalties, and top-k/top-p/min-p filtering. Additional model
serving infrastructure remains later Phase 6 work; see
the [compatibility matrix](../req/phase6-compatibility.md).

MLX-community affine-quantized checkpoints (`quantization: {group_size, bits}` in `config.json`,
tensors stored as `.weight`/`.scales`/`.biases`) load for Llama, Qwen2, Qwen3, Mistral, Gemma v1
and Phi-3.
The projections stay packed and run through the fused quantized matmul. The input-embedding lookup
stays packed too, but gathers and dequantizes only the selected rows, never expanding the full
table; the same table serves as the tied output head through the fused quantized matmul. Norm
weights and projection biases stay float. Layers without `.scales` remain float, including layers
whose input width is not compatible with the group size. Packing parameters are checked against the
model's configured input dimensions, packed weight columns and scales columns at load time;
inconsistent `group_size` or `bits` values fail with the offending tensor named.

The descriptor validates supported `config.json` capabilities and checkpoint tensor names before
constructing decoder layers. RoPE supports base, linear, dynamic NTK, Llama 3, and YaRN scaling.
Dynamic NTK uses the sequence length at each call; cached keys retain their earlier rotation, so
output can depend on prefill chunking. Every generation request defaults to a FULL cache, including
checkpoints with a sliding attention window. A checkpoint with a non-null `sliding_window` may opt
into post-attention cache eviction with
`request.withCachePolicy(GenerationCachePolicy.slidingWindowFromModel())`; a FULL cache keeps all
keys and still applies the model's attention mask. `GenerationCachePolicy.full(capacity)` rejects
requests that cannot fit before prefill. A sliding request is rejected if the loaded checkpoint has
no window. Mixtral evaluates only the
`num_experts_per_tok` experts selected per token (gathered matmul over expert weights stacked
at load time).

Execution options are requested per request with `request.withExecutionOptions(...)` and read back
with `request.executionOptions()`; `withImages` and `withCachePolicy` retain them. Both flags on
`DecodeExecutionOptions` default to `false`. `asyncDecode` opts a single direct `DecoderModel.generate`
call into bounded pipelined greedy decode (at most one speculative successor step in flight, device
token carried into the next forward, fresh per-request cache never reused after a discarded step).
Its qualified scope is `maxNewTokens() > 1`, `temperature == 0`, neutral penalties, no log
probabilities and FULL non-evicting retention with capacity at least `prompt length + maxNewTokens - 1`
(unbounded FULL included); a tighter bounded FULL capacity is rejected up front with
`IllegalArgumentException`. Every other policy/budget combination on `DecoderModel` — sampling,
penalties, log probabilities, sliding-window retention, `maxNewTokens <= 1` or a non-default step
boundary — runs synchronously and logs its fallback reason once per call at `System.Logger`
`DEBUG` on logger `se.alipsa.jmlx.models.DecoderModel` (JUL level `FINE`). Scheduler cohorts and
non-`DecoderModel` models (VLMs, T5, Qwen3.5) ignore `executionOptions` and run synchronously
without computing a reason. In the pipelined scope a speculative native failure fails the request with
`GenerationAbortedException` (`stage = "speculative step"`, native `MLXException` cause) and no terminal
event, including after EOS, stop or cancellation; a listener failure already propagating keeps
priority and gets any drain failure suppressed on it. `compiledActivations` opts a direct
`DecoderModel.generate` call on a dense SiLU model (Llama, Qwen2, dense Qwen3, Mistral, Phi-3) into
one shapeless compiled `up * silu(gate)` elementwise function per model, independently on the
synchronous or pipelined path (`asyncDecode` and `compiledActivations` compose). Non-SiLU models
(Gemma GELU) and MoE models (Mixtral, preserving routing) run uncompiled and log the fallback reason
once per call at `DEBUG` on logger `se.alipsa.jmlx.models.DecoderModel`. Scheduler cohorts,
non-`DecoderModel` models, public `forward` calls and internal `runStepLoop` callers ignore it and
stay uncompiled. `DecoderModel.close()` releases that lazily created function immediately on the
model thread, defers release until generation returns if called from a listener, or drops the
reference for Cleaner release when called from another thread (weights remain caller-scope-owned
in all cases). Neither default is enabled before the WP5 acceptance gates pass.

| Unsupported input | Load-time result |
| --- | --- |
| GGUF, GPTQ/AWQ and other non-MLX quantization | The checkpoint format or `quant_method` is rejected; only float safetensors and MLX affine quantization are loaded |
| MLX quantization with per-layer overrides, a non-affine `mode`, or on Mixtral | The offending `quantization` key is named |
| `gemma2`, `gemma3`, `qwen3_moe`, Phi-2 `phi` | Unsupported `model_type` named |
| Phi-3 `longrope` | Unsupported `rope_scaling.rope_type` named |
| Unknown checkpoint tensor or forbidden projection bias | Tensor key named by the preflight validator |
| `use_sliding_window=true` (any family) | Config key named |

## Load and generate text

Add `jmlx-models` and the native companion at runtime, then keep the model scope open for the model's
lifetime:

```java
try (MLXScope scope = new MLXScope()) {
  TextGenerationModel model = TextGenerationModels.load(scope, modelDirectory);
  HfTokenizer tokenizer = HfTokenizer.fromDirectory(modelDirectory);
  int eos = tokenizer.eosTokenId(tokenizer.metadata().eosToken().orElseThrow()).orElseThrow();
  GenerationConfig config = GenerationConfig.greedyDefaults(64, Set.of(eos));

  GenerationResult result = model.generate(
      GenerationRequest.text(
          tokenizer, "Hello", PromptSpecialTokens.ADD, config, CancellationToken.NONE),
      event -> {
        if (event.textDelta() != null) {
          System.out.print(event.textDelta());
        }
      });
  System.out.println("\ncomplete: " + result.generatedText());
}
```

For chat, the template owns special tokens and the request enforces omission automatically:

```java
GenerationRequest request = GenerationRequest.chat(
    tokenizer,
    List.of(Map.of("role", "user", "content", "Hello")),
    ChatTemplateOptions.defaults(true),
    config,
    CancellationToken.NONE);
```

Chat message content may also be a structured list of `{"type": "text", "text": ...}` and
`{"type": "image"}` parts (validated by `jmlx-tokenizer`; see its README). Image parts render the
template's image marker only; pixels are attached to the request separately, in order of
appearance. Templates may loop over a message's content and print only structured text parts —
SmolVLM's does — so send text parts, not plain strings, when the text must reach the model:
under such a template, `Map.of("role", "user", "content", "How are you?")` renders an empty user
turn without an error.

```java
GenerationRequest request =
    GenerationRequest.chat(tokenizer, messages, ChatTemplateOptions.defaults(true), config,
        CancellationToken.NONE)
        .withImages(List.of(image)); // RgbImage values, one per image part, in order
```

Requests start image-free; `withImages` copies the caller's list (each `RgbImage` copies its pixel
buffer), so later mutation cannot affect the request. `SmolVlmModel` reports `{TEXT, IMAGE}` and
accepts Idefics3 image-and-text requests. Ordinary decoder and T5 models remain text-only, and
batch-scheduler admission rejects images before native work.

`TextGenerationModels.load` dispatches `model_type=idefics3` before decoder parsing. The loader
composes the existing Llama decoder with the Idefics3 tower/connector, resolves all image markers
from the checkpoint tokenizer, validates the complete tensor plan, and converts floating weights
to FLOAT32. FP16/BF16 checkpoints therefore need roughly twice their source weight storage. The
pinned tiny checkpoint is verified. WP7 also verifies the pinned SmolVLM-256M checkpoint
locally against CPU float32 logits and stable greedy IDs; macOS 26 acceptance remains pending.

Generation expands image placeholders using the processor's tile geometry, runs vision once per
tile during prefill, and merges features with a concatenate/gather. Visual features and activation
scopes close after evaluated prefill logits/KV; cached decode uses ordinary token lookup. Results
and abort reports retain original prompt IDs, while `promptPositions()` counts expanded positions
and penalties use the expanded prompt. A zero-token request validates geometry, markers and context
without pixel processing or native allocation.

Only full and capacity-bounded full KV retention is supported for Idefics3. Sliding retention is
rejected pending image-prefill equivalence evidence. Limits are 16 images, 67,108,864 aggregate
input pixels, 256 tiles, and the checkpoint's context length (including the generation budget).
The model does no remote image fetching. PNG/JPEG decoding and the documented RGB/color/EXIF
policies live in [jmlx-vision](../jmlx-vision/README.md). Evaluated request memory tests cover
visual release, full-cache growth and failure cleanup. Run the opt-in real-artifact check with
the [SmolVLM manifest](../tools/tier-b/smolvlm-256m-instruct.json) using the commands in
[tools/tier-b](../tools/tier-b/README.md). WP8 final capability documentation and macOS 26
acceptance remain pending; see the [implementation report](../req/phase7-3a-implementation-report.md).

Use the existing `GenerationRequest(int[], ...)` constructor for pretokenized input. Its event
`textDelta` and result `generatedText` remain null. Tokenizer-backed requests produce non-null,
possibly empty deltas; the terminal event can carry the decoder's final UTF-8 flush. Concatenating
all token and terminal deltas equals `GenerationResult.generatedText()`.

For sampling, use a positive temperature and explicit request-local seed. Selected-token log
probabilities describe the final filtered and renormalized distribution; greedy log probability is
`0.0` by API convention. Record the jmlx/MLX pins, checkpoint, prompt IDs, complete generation
policy, and seed when reproducibility matters.

`DecoderModel.forward(tokenIds, caches)` now evaluates logits and cache tensors before returning;
an exception after a layer advances poisons the whole cache set until every cache is reset.
`forward(tokenIds, caches, validLengths)` accepts left-padded batched rows and a positive valid
length per row. Dynamic NTK rejects unequal-position batches. Cache quantization is a named
unsupported capability: the pinned runtime rejects packed K/V in SDPA, and full-cache
dequantization raises decode peak memory. `GenerationCachePolicy.quantized(bits, groupSize)` fails
immediately, without a float-cache fallback. The native probe and benchmark contract are documented
in [Phase 6.4 benchmark](../req/phase6-4-benchmark.md).

## Precision in Java and Groovy applications

Choose the precision mode when launching the application's process. MLX's
`MLX_ENABLE_TF32` setting controls reduced-precision paths for float32 matrix
operations on supported hardware; arrays still have the `FLOAT32` dtype.
The pinned MLX runtime defaults to `1` and caches this setting on first use.
See the [MLX precision guide](https://ml-explore.github.io/mlx/build/html/usage/precision.html)
and the [pinned environment implementation](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/utils.h).

For normal inference, start with the default performance mode and validate it
against representative prompts and your quality requirements. For comparisons
with full-float32 reference logits, or applications that need tighter numerical
agreement, launch with `MLX_ENABLE_TF32=0`:

```sh
MLX_ENABLE_TF32=0 java --enable-native-access=ALL-UNNAMED -jar application.jar
MLX_ENABLE_TF32=0 JAVA_OPTS='--enable-native-access=ALL-UNNAMED' groovy inference.groovy
```

These examples assume the application's dependencies and native runtime are
configured. An IDE, service launcher or deployment environment should set the
same environment variable for the application process. A Java or Groovy parent
process can select the mode for a new JVM with `ProcessBuilder`:

```java
ProcessBuilder launcher = new ProcessBuilder(
    "java", "--enable-native-access=ALL-UNNAMED", "-jar", "application.jar");
launcher.environment().put("MLX_ENABLE_TF32", "0");
launcher.inheritIO().start().waitFor();
```

This is a native process setting, not a jmlx per-model option. A JVM `-D` flag
or `System.setProperty("MLX_ENABLE_TF32", "0")` does not change it. Choose the
mode before starting Java/Groovy; use separate processes to compare modes or
serve workloads that need different settings.

Full float32 can cost GPU throughput. The TF32 benchmark measured a 2.73x cost
for a 2048-square float32 matmul on M5 Max, while tiny-Llama timings were similar;
that does not predict the cost for a particular production model. Use
[`jmlx-benchmarks`](../jmlx-benchmarks/README.md) with your checkpoint and workload
to evaluate the tradeoff. Record the precision setting alongside hardware,
native pin, checkpoint, prompt IDs, generation policy, batch shape and seed when
reproducibility matters. Full float32 reduces numerical discrepancies but does
not promise identical logits or generated tokens across hardware or batch shapes.

## Model test precision

`./gradlew :jmlx-models:check` automatically runs the ordinary tests with
`MLX_ENABLE_TF32=1` and the CPU reference suites in a separate JVM with
`MLX_ENABLE_TF32=0`. To run a reference suite alone, use for example:

```sh
./gradlew :jmlx-models:float32GoldenTest --tests '*GemmaModelTest'
```

New strict float32 reference tests use the JUnit tag `full-float32`; Gradle
selects their precision mode automatically. Core attention/MoE reference tests
use the same policy in `:jmlx-core:float32GoldenTest`. Batch-step equivalence
runs in both model tasks. These build settings apply to test
JVMs only; external applications choose their own launch environment.

## Errors, cancellation, and ownership

Prompt tokenization happens before native generation begins. A generated-ID decode failure is
reported as `GenerationAbortedException` with prompt/generated evidence and the failing ID; its token
event and terminal event are not emitted. Listener failures have the same contextual wrapper.
Cancellation is observed before prefill and between decode steps.

Models own checkpoint tensors in their supplied `MLXScope`. Generation owns and closes child scopes,
caches, sampler state, and incremental decoder state; callers do not manage those intermediates.
Only the cancellation token may be changed from another thread.

## Serving many requests: the batch scheduler

`BatchGenerationScheduler` is the opt-in way to serve concurrent callers. One worker thread owns
MLX, builds the model through your factory (so the weights live in a worker-owned scope), and
decodes compatible requests together as a cohort. Any thread may `submit` and `cancel`:

```java
BatchSchedulerConfig config = BatchSchedulerConfig.defaults(); // 4 rows, 16 queued
try (BatchGenerationScheduler scheduler =
    BatchGenerationScheduler.start(config, scope -> TextGenerationModels.load(scope, modelDirectory))) {
  BatchRequestHandle a = scheduler.submit(requestA, eventA -> {});
  BatchRequestHandle b = scheduler.submit(requestB, eventB -> {});
  b.cancel();
  GenerationResult result = a.stage().toCompletableFuture().join();
}
```

MLX is used from **at most one thread at a time per process**, so while a scheduler runs, do not call
the direct `generate` API or any other MLX code on another thread; `start` rejects a second running
scheduler in the same classloader. Always close the scheduler (its threads are non-daemon). Callbacks
run on the worker and must return promptly. See the `BatchGenerationScheduler` Javadoc for failure
semantics, and the `se.alipsa.jmlx.core` package Javadoc for the threading rule and its one known
exception (the `Cleaner` backstops).

Each scheduler worker carries its own scheduler stream (about 60 KB) for the process's life --
mlx-c cannot free streams -- so close-then-restart accumulates one stream per worker thread.
Keep one scheduler running rather than churning them: the per-thread stream cost also makes the
long-lived worker the recommended shape for any direct-`generate` server.

When you need a guaranteed batch shape, start with a cohort gate: `start(config, factory,
waiting -> waiting >= 2, Duration.ofSeconds(30))` holds the worker until two requests are queued
or 30 s elapse, whichever first, so both share one cohort. The gate runs on the worker under the
admission lock: keep it fast and side-effect free. See the `BatchGenerationScheduler` Javadoc for
the full contract.

## Models, downloads, and caching

`jmlx-models` loads **local directories only**; it never downloads anything, and neither do the
required PR checks. You manage the artifacts:

- **Layout.** A model directory holds `config.json`, the float `*.safetensors` shards (and their
  index), and the tokenizer files (`tokenizer.json`, optionally `tokenizer_config.json` and
  `chat_template.jinja`). Pair the checkpoint with *its own* tokenizer from the same revision; a
  mismatched tokenizer fails at the first out-of-range id or produces wrong text.
- **Fetching.** Use any tool you like (for example `huggingface-cli download <repo> --revision <sha>
  --local-dir <dir>`). Pin an exact commit `--revision`, not a branch name, and record the
  resulting file SHA-256s so a re-download can be verified.
- **Licenses.** Many checkpoints are gated or carry use restrictions; accept the license on the
  model's hub page before downloading, and follow it when redistributing. jmlx ships no weights.
- **Size and eviction.** Weights are loaded fully into unified memory (float or MLX affine-quantized; GGUF
  checkpoints are rejected), so budget roughly the safetensors size plus KV cache. Keep downloads in a
  directory you own and delete old revisions yourself; jmlx has no cache manager.
- **Native library cache.** Separately, the packaged native binaries are extracted to a per-pin cache
  directory; override it with `-Djmlx.native.cache.path=<dir>` on slow or shared storage.
- **Real-artifact tests.** The opt-in Tier-B checks that run against real downloaded models are
  listed in [`req/phase6-tier-b-artifacts.md`](../req/phase6-tier-b-artifacts.md).

## BERT encoders and classifiers

```java
try (MLXScope scope = new MLXScope()) {
  HfTokenizer tokenizer = HfTokenizer.fromDirectory(directory);
  TokenizerEncoding input = tokenizer.encode(text, EncodingOptions.unbounded(true));
  TextEncoderModel encoder = TextEncoderModels.load(scope, directory);
  EncoderResult result = encoder.encode(input); // artifact pooling and Normalize defaults
  float[] embedding = result.embedding();
  // Override explicitly: encoder.encode(input, new Pooling(Pooling.Mode.MEAN, true)).
}
```

`SequenceClassifiers.load(scope, directory)` and `TokenClassifiers.load(scope, directory)` select
BertForSequenceClassification and BertForTokenClassification respectively; call `classify(input)`.
Results copy every array on construction/access. Single-label scores use softmax; explicitly
multi-label heads use sigmoid. Regression, decoder/cross-attention BERT variants, non-absolute
positions, pruned heads and quantized checkpoints are rejected. BERT input IDs, type IDs, masks,
column lengths and capacities are checked before native array creation.

Pooling supports CLS (attended index 0), MEAN and MAX plus optional L2 normalization. Mean/max
include attended special tokens and omit padding. Padded hidden-state rows are retained and use
HF's key-only mask. Supported sentence-transformers modules are Transformer, one Pooling mode,
and optional Normalize; unsafe module paths and unsupported modules fail. Without module metadata,
CLS without normalization is the default. Unlike sentence-transformers, over-limit inputs fail
rather than silently truncating: apply explicit tokenizer truncation first.

## T5 and Flan-T5

```java
try (MLXScope scope = new MLXScope()) {
  HfTokenizer tokenizer = HfTokenizer.fromDirectory(directory);
  TextGenerationModel model = TextGenerationModels.load(scope, directory, new T5LoadOptions(512));
  GenerationRequest request = GenerationRequest.text(tokenizer, "translate English to German: Hello",
      PromptSpecialTokens.ADD, GenerationConfig.greedyDefaults(16, Set.of(1)), CancellationToken.NONE);
  GenerationResult result = model.generate(request, event -> {});
}
```

Use ADD for HF-compatible source EOS insertion. OMIT is allowed as an explicit caller deviation.
The source limit defaults to 512; T5 has no absolute-position capacity. Source IDs are attended;
pretokenized requests do not infer padding. Cache capacity counts target decoding positions,
including the decoder start; the source is separately limited. The start token is absent from
results/events. Penalties count decoder start and emitted targets, never source tokens. EOS is
included; explicit non-EOS stop tokens are excluded. Sampling, log probabilities, cancellation
and listeners follow the existing generation API.

Only FULL cache retention is supported; both sliding modes and the batch scheduler reject T5
explicitly. Encoder output and per-layer cross K/V are request-owned, evaluated once, and released
at request completion/failure. Supported FFNs are ReLU and gated-GELU; tied heads rescale hidden
states, untied Flan-T5 heads do not. Beam search, training, quantized weights and decoder prefixes
are outside this release.


Qwen3-VL dense image/text loading also has synthetic lifecycle coverage: request-local multi-axis
positions, sequential image prefill, visual/DeepStack storage released before cached decode, and
FULL or capacity-bounded FULL retention. Sliding retention is rejected for this family.
`Qwen3VlCacheEquivalenceTest` compares cached and fresh full-history logits in both precision
modes, including generated special-token histories; generation/memory suites cover reuse and
failure cleanup. See [WP7 evidence](../req/plans/phase7-3b-reference-findings.md#117-wp7-request-lifecycle-cache-equivalence-and-evaluated-memory-2026-10-25).
Tier-A acceptance is the WP8 independent HF reference: `Qwen3VlGoldenTest` (full float32, strict
`1e-4`) and `Qwen3VlDefaultPrecisionTest` (default TF32 bound `0.0025`) run the pinned tiny WP8
checkpoint's four plan cases and both forced generated-marker continuations against a fresh full
uncached CPU float32 forward, including tower merged/DeepStack rows and per-step DeepStack
injection counts; the measured maxima are recorded in `req/phase6-golden-precision.md`. See
[WP8 evidence](../req/plans/phase7-3b-reference-findings.md#118-wp8-tier-a-acceptance-independent-hf-golden-and-default-mode-bound-2026-10-26).
Tier-B acceptance for the pinned 2B artifact and the manual quantized 8B 4-bit run remain
pending.

## Qwen3.5 hybrid (Qwen3.8) image+text

`Qwen35Model` loads the dense `qwen3_5` hybrid decoder — three of every four layers Gated
DeltaNet linear attention (fixed-size float32 recurrent state) interleaved with gated full
attention (partial interleaved MRoPE) — for text and image+text generation. It dispatches
before the generic architecture mappings via `TextGenerationModels.load`, so a `qwen3_5`
`config.json` always reaches it; `qwen3_vl` and every other family are untouched.

- **Storage layouts.** HF float, mlx-vlm float/affine and mlx-lm float/affine. Float weights
  load as FLOAT32; uniform affine 4-bit group-64 projections stay packed (conv weights,
  norms and the recurrent state are never quantized in the supported artifacts). A header
  shape/type/byte-range preflight runs before any allocation; a selective retention keeps
  only the executed parameters, so recognized MTP data never becomes evaluated parameters.
- **Vision.** A complete vision inventory is TEXT+IMAGE through the shared Qwen3-VL tower
  (no DeepStack levels) and the shared patch-16 processor; a partial tower is rejected.
  A text-only inventory (the mlx-lm layouts) reports TEXT and rejects image requests.
- **Limits.** MTP execution, MoE, video, speculative decoding and sliding retention are
  rejected. `Qwen35Model` is a `TextGenerationModel`, not a `DecoderModel`, so the batch
  scheduler's existing rejection applies: one model instance, one thread at a time.
- **Caches.** The decoder session owns one recurrent cache per linear-attention layer and
  one KV cache per full-attention layer, with atomic position/commit; FULL and
  capacity-bounded FULL retention are supported. At a token boundary the session evaluates
  the logits and every retained state root once before committing its position, and an
  evaluation failure poisons the session before any position advances.

Verification: Tier-A strict `1e-4` CPU float32 goldens in `Qwen35TextGoldenTest`,
`Qwen35PackedGoldenTest` and `Qwen35VisionGoldenTest` (full float32, against independent
HF references; the packed suites run converter-produced affine fixtures against their
independently dequantized references), the separately named default-TF32 bound `0.005`
in `Qwen35DefaultPrecisionTest`, and the ordinary-mode generation, memory, decode-counter
and checkpoint suites — all required by the macOS CI native-suite assertion. Real-artifact
acceptance: the pinned 0.8B Tier-B (`tools/tier-b/qwen35-08b.json`, task
`qwen35-generation`, `TierBQwen35Test`) and the resource-qualified manual 27B 4-bit run
(`tools/tier-b/qwen38-27b-4bit.json`) — see
[`req/phase6-tier-b-artifacts.md`](../req/phase6-tier-b-artifacts.md) and
[`req/plans/phase7-6-plan.md`](../req/plans/phase7-6-plan.md) for the full evidence, and
`req/phase6-golden-precision.md` for the measured maxima.

## Shared framework inference

InferenceClient is the framework-neutral text chat and sentence-embedding
contract. SchedulerInferenceClient owns one BatchGenerationScheduler,
uses the decoder tokenizer's chat template and lazily loads a separate BERT
encoder on that same worker. Encoder weights live in a child of the worker
root; request scratch scopes close after each encode. Embedding inputs use
caller-side tokenization and reject every overlong text before any native
work in the batch. The limit includes sentence-transformers max_seq_length.

[jmlx-spring-ai](../jmlx-spring-ai/README.md) and
[jmlx-langchain4j](../jmlx-langchain4j/README.md) borrow the client. Close it
once all framework consumers are done. Encoder operations share generation's
admission permits and waiting-queue limit and run between cohorts. A worker
operation failure fails its stage; a fatal worker error fails remaining work.
Closing cancels queued encoder operations and releases the encoder and decoder
scopes on their owner thread. Completion observers must return promptly and
must not block on another request's stage.

Text callbacks run on one virtual delivery thread per accepted generation,
with a bounded 64-delta queue. Slow or throwing consumers cancel only their
request. This preserves MLX worker ownership and keeps framework callbacks
from blocking generation. Finish/usage mapping and input limitations are
documented by each adapter; InferenceOptions shares the supported overrides
with future consumers such as the Phase 9.3 server.

Text delivery also has a client-wide admission bound equal to the scheduler's
total admission capacity. A completed native generation keeps its delivery
slot until its consumer finishes, so blocked callbacks cannot create an
unbounded number of delivery threads through repeated submissions.

Review hardening: embedding batches are limited to 128 texts and execute one
forward per worker operation, with cancellation exposed by EmbeddingCall.
Encoder load failure is sticky. BERT sentence-only embed pools natively and
returns [hidden], while encode still returns full states. Framework blocking
methods use interruptible waits and expose unwrapped runtime causes; cancellation
is consistently an error. Text delivery is event-driven and blocking chat
does not allocate a delivery thread. Never-returning callbacks retain their
bounded slot and must cooperate with application timeouts. Sampled requests
reuse the configured seed deliberately.

Embedding admission is reserved once per batch. Its permit and queue slot
remain owned while text operations yield to generation, so a full generation
queue cannot reject a later text. Concurrent batches are capped at
max(1, maxQueuedRequests / 4). Caller validation reuses all of BERT's native
input checks, and null lists/elements produce IllegalArgumentException.
Embedding latency still depends on generation load across all text operations.

InferenceCall.failureSignal is independent of consumer completion and can
wake a framework demand wait during native overflow/cancellation. Its observers
may run on the MLX worker: they must only signal monitors and must never invoke
or block in user code. Spring uses this signal plus a configurable demand
timeout (30 seconds by default, including terminal delivery).

Queued embedding cancellation removes its operation and returns all reserved
capacity under the admission lock before notifying completion observers. A
running operation still releases capacity at its next safe boundary. Repeated
cancellation cannot release the reservation twice.

Streaming failures discard undelivered queued deltas instead of flushing them
before the error. InferenceCall treats a custom client's null generation result
as an explicit IllegalStateException and completes its failure signal promptly.
