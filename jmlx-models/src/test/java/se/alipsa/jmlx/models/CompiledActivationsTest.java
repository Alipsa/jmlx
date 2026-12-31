package se.alipsa.jmlx.models;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalLong;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;
import java.util.logging.Level;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import se.alipsa.jmlx.core.MLX;
import se.alipsa.jmlx.core.MLXArray;
import se.alipsa.jmlx.core.MLXIO;
import se.alipsa.jmlx.core.MLXMemory;
import se.alipsa.jmlx.core.MLXQuant;
import se.alipsa.jmlx.ffi.EnabledIfNativeAvailable;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.nn.CompiledSwiGLU;
import se.alipsa.jmlx.nn.KVCache;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

/** {@link DecodeExecutionOptions#compiledActivations()} production wiring (Phase 9.1 WP4). */
@EnabledIfNativeAvailable
class CompiledActivationsTest {

  private static final int[] PROMPT = {1, 7, 42, 3, 19, 5};

  private static final class RecordingObserver implements DecodeExecutionObserver {
    int decisions;
    boolean requestedAsync;
    boolean effectiveAsync;
    String asyncFallback;
    int compiledDecisions;
    boolean requestedCompiled;
    boolean effectiveCompiled;
    String compiledFallback;

    @Override
    public void onDecision(boolean requestedAsync, boolean effectiveAsync, String fallbackReason) {
      decisions++;
      this.requestedAsync = requestedAsync;
      this.effectiveAsync = effectiveAsync;
      this.asyncFallback = fallbackReason;
    }

    @Override
    public void onCompiledDecision(
        boolean requestedCompiled, boolean effectiveCompiled, String fallbackReason) {
      compiledDecisions++;
      this.requestedCompiled = requestedCompiled;
      this.effectiveCompiled = effectiveCompiled;
      this.compiledFallback = fallbackReason;
    }
  }

  private static final class RecordingHandler extends java.util.logging.Handler {
    private final List<String> messages = new ArrayList<>();

    @Override
    public void publish(java.util.logging.LogRecord record) {
      if (record != null && record.getLevel().intValue() >= Level.FINE.intValue()) {
        messages.add(record.getMessage());
      }
    }

    @Override
    public void flush() {}

    @Override
    public void close() {}
  }

  @Test
  void mistralCompiledMatchesReferenceGreedyAndSyncEvents() throws Exception {
    Path goldens = goldensRoot();
    List<Integer> expected = referenceLongDecode();
    try (MLXScope scope = new MLXScope();
        DecoderModel model = MistralModel.load(scope, goldens.resolve("checkpoints/mistral"))) {
      List<GenerationEvent> syncEvents = new ArrayList<>();
      GenerationResult sync =
          model.generate(
              request(greedyConfig(), DecodeExecutionOptions.defaults()), syncEvents::add);
      RecordingObserver observer = new RecordingObserver();
      model.setDecodeExecutionObserverForTest(observer);
      try {
        List<GenerationEvent> compiledEvents = new ArrayList<>();
        GenerationResult compiled =
            model.generate(
                request(
                    greedyConfig(),
                    DecodeExecutionOptions.defaults().withCompiledActivations(true)),
                compiledEvents::add);

        assertEquals(expected, compiled.generatedTokenIds());
        assertEquals(expected, sync.generatedTokenIds());
        assertEquals(sync, compiled);
        assertEquals(syncEvents, compiledEvents);
        assertEquals(1, observer.compiledDecisions);
        assertTrue(observer.requestedCompiled);
        assertTrue(observer.effectiveCompiled);
        assertNull(observer.compiledFallback);

        CompiledSwiGLU swiglu = model.compiledSwigluForTest();
        assertNotNull(swiglu);
        assertEquals(
            1, swiglu.signatureCount(), "rank-3 FLOAT32 prefill and decode share one trace");
        assertEquals(0, swiglu.fallbackCount());
      } finally {
        model.setDecodeExecutionObserverForTest(null);
      }
    }
  }

  @Test
  void combinedAsyncAndCompiledMatchesReferenceAndSync() throws Exception {
    List<Integer> expected = referenceLongDecode();
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      List<GenerationEvent> syncEvents = new ArrayList<>();
      GenerationResult sync =
          model.generate(
              request(greedyConfig(), DecodeExecutionOptions.defaults()), syncEvents::add);
      RecordingObserver observer = new RecordingObserver();
      model.setDecodeExecutionObserverForTest(observer);
      try {
        DecodeExecutionOptions both =
            DecodeExecutionOptions.defaults().withAsyncDecode(true).withCompiledActivations(true);

        List<GenerationEvent> events = new ArrayList<>();
        GenerationResult result = model.generate(request(greedyConfig(), both), events::add);

        assertEquals(expected, result.generatedTokenIds());
        assertEquals(sync, result);
        assertEquals(syncEvents, events);
        assertTrue(
            observer.requestedAsync && observer.effectiveAsync && observer.asyncFallback == null);
        assertTrue(observer.requestedCompiled && observer.effectiveCompiled);
        assertNull(observer.compiledFallback);
        assertNotNull(model.compiledSwigluForTest());
        assertEquals(1, model.compiledSwigluForTest().signatureCount());
      } finally {
        model.setDecodeExecutionObserverForTest(null);
      }
    }
  }

  @Test
  void samplingPenaltiesAndLogProbsWithBothFlagsMatchSyncAndCompileSwiGLU() throws Exception {
    GenerationConfig policy =
        new GenerationConfig(
            12,
            OptionalLong.of(2026L),
            0.8f,
            20,
            0.9f,
            0.05f,
            1.15f,
            0.1f,
            0.05f,
            Set.of(),
            Set.of(),
            true);
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      GenerationResult sync =
          model.generate(request(policy, DecodeExecutionOptions.defaults()), ignored -> {});
      RecordingObserver observer = new RecordingObserver();
      model.setDecodeExecutionObserverForTest(observer);
      try {
        DecodeExecutionOptions both =
            DecodeExecutionOptions.defaults().withAsyncDecode(true).withCompiledActivations(true);
        GenerationResult actual = model.generate(request(policy, both), ignored -> {});

        assertEquals(sync, actual);
        assertFalse(sync.logProbabilities().isEmpty());
        assertTrue(observer.requestedAsync && !observer.effectiveAsync);
        assertNotNull(observer.asyncFallback, "sampling/penalties must fall back from pipelining");
        assertEquals(1, observer.compiledDecisions);
        assertTrue(observer.requestedCompiled && observer.effectiveCompiled);
        assertNull(observer.compiledFallback);
        assertNotNull(model.compiledSwigluForTest());
      } finally {
        model.setDecodeExecutionObserverForTest(null);
      }
    }
  }

  @Test
  void nonSiluAndMoeFallbacksLogReasonAndRunUncompiled() throws Exception {
    final Path checkpoints = goldensRoot().resolve("checkpoints");
    java.util.logging.Logger jul = java.util.logging.Logger.getLogger(DecoderModel.class.getName());
    final Level originalLevel = jul.getLevel();
    RecordingHandler handler = new RecordingHandler();
    handler.setLevel(Level.ALL);
    jul.addHandler(handler);
    jul.setLevel(Level.FINE);
    try (MLXScope scope = new MLXScope()) {
      try (DecoderModel gemma = GemmaModel.load(scope, checkpoints.resolve("gemma"))) {
        assertCompiledFallback(gemma, "GELU", handler);
      }
      try (DecoderModel mixtral = MixtralModel.load(scope, checkpoints.resolve("mixtral"))) {
        assertCompiledFallback(mixtral, "MoE", handler);
      }
    } finally {
      jul.removeHandler(handler);
      jul.setLevel(originalLevel);
    }
  }

  private static void assertCompiledFallback(
      DecoderModel model, String reasonPart, RecordingHandler handler) {
    GenerationResult uncompiled =
        model.generate(request(greedyConfig(), DecodeExecutionOptions.defaults()), ignored -> {});
    RecordingObserver observer = new RecordingObserver();
    model.setDecodeExecutionObserverForTest(observer);
    try {
      final int before = handler.messages.size();
      GenerationResult requested =
          model.generate(
              request(
                  greedyConfig(), DecodeExecutionOptions.defaults().withCompiledActivations(true)),
              ignored -> {});

      assertEquals(uncompiled, requested);
      assertNull(model.compiledSwigluForTest(), "fallback model must not allocate a compiled Fn");
      assertEquals(1, observer.compiledDecisions);
      assertTrue(observer.requestedCompiled);
      assertFalse(observer.effectiveCompiled);
      assertNotNull(observer.compiledFallback);
      assertTrue(observer.compiledFallback.contains(reasonPart), observer.compiledFallback);
      assertTrue(
          handler.messages.stream()
              .skip(before)
              .anyMatch(
                  m ->
                      m.contains("compiledActivations requested but running uncompiled:")
                          && m.contains(reasonPart)),
          "expected a DEBUG fallback log containing " + reasonPart + " in " + handler.messages);
    } finally {
      model.setDecodeExecutionObserverForTest(null);
    }
  }

  @Test
  void quantizedDenseModelUsesCompiledSwiGLUWithExactParity(@TempDir Path dir) throws Exception {
    Path quantized = buildQuantizedLlama(dir.resolve("work"));
    try (MLXScope scope = new MLXScope();
        DecoderModel model = LlamaModel.load(scope, quantized)) {
      RecordingObserver observer = new RecordingObserver();
      model.setDecodeExecutionObserverForTest(observer);
      try {
        GenerationResult sync =
            model.generate(
                request(greedyConfig(), DecodeExecutionOptions.defaults()), ignored -> {});
        GenerationResult compiled =
            model.generate(
                request(
                    greedyConfig(),
                    DecodeExecutionOptions.defaults().withCompiledActivations(true)),
                ignored -> {});

        assertEquals(sync, compiled);
        assertTrue(observer.requestedCompiled && observer.effectiveCompiled);
        assertNotNull(model.compiledSwigluForTest());
        assertEquals(1, model.compiledSwigluForTest().signatureCount());
      } finally {
        model.setDecodeExecutionObserverForTest(null);
      }
    }
  }

  @Test
  void schedulerForwardAndInternalStepLoopIgnoreCompiledFlag() throws Exception {
    GenerationRequest compiledRequest =
        request(greedyConfig(), DecodeExecutionOptions.defaults().withCompiledActivations(true));
    GenerationResult expected;
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      expected =
          model.generate(request(greedyConfig(), DecodeExecutionOptions.defaults()), ignored -> {});

      // Public forward with a request carrying the option never touches the compiled owner.
      try (MLXScope step = scope.newChild()) {
        List<KVCache> caches = new ArrayList<>();
        for (int i = 0; i < model.layerCount(); i++) {
          caches.add(new KVCache(step));
        }
        MLX.eval(model.forward(MLX.array(step, PROMPT, new int[] {1, PROMPT.length}), caches));
      }
      // Package runStepLoop (the path composing VLMs use) also leaves options untouched.
      GenerationResult loopResult =
          model.runStepLoop(
              compiledRequest,
              greedyConfig(),
              PROMPT,
              PROMPT,
              PROMPT.length,
              model.resolveCachePolicy(GenerationCachePolicy.full()),
              ignored -> {},
              (activation, stepCaches) -> {
                MLXArray ids = MLX.array(activation, PROMPT, new int[] {1, PROMPT.length});
                MLXArray logits =
                    model.stepLogits(ids, stepCaches, new int[] {PROMPT.length}, null);
                return new DecoderModel.FirstStepResult(logits, cs -> {});
              });
      assertEquals(expected, loopResult);
      assertNull(model.compiledSwigluForTest());
      model.close();
    }

    AtomicReference<DecoderModel> schedulerModel = new AtomicReference<>();
    try (BatchGenerationScheduler scheduler =
        BatchGenerationScheduler.start(
            SchedulerFixtures.config(2, 4),
            root -> {
              DecoderModel m =
                  (DecoderModel)
                      TextGenerationModels.load(root, SchedulerFixtures.checkpoint("mistral"));
              schedulerModel.set(m);
              return m;
            })) {
      GenerationResult viaScheduler =
          SchedulerFixtures.await(scheduler.submit(compiledRequest, e -> {}));
      assertEquals(expected, viaScheduler);
      assertNull(
          schedulerModel.get().compiledSwigluForTest(), "scheduler cohort must run uncompiled");
    }
  }

  @Test
  void closeReleasesCompiledFunctionHandlesCrossThreadAndRegeneratesCleanly() throws Exception {
    try (MLXScope scope = new MLXScope()) {
      DecoderModel model = MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"));
      DecodeExecutionOptions compiledOnly =
          DecodeExecutionOptions.defaults().withCompiledActivations(true);
      model.generate(request(greedyConfig(), compiledOnly), ignored -> {});
      CompiledSwiGLU swiglu = model.compiledSwigluForTest();
      assertNotNull(swiglu);
      assertFalse(swiglu.isReleased());

      model.close();
      assertNull(model.compiledSwigluForTest());
      assertTrue(swiglu.isReleased(), "owner-thread close must release native closures directly");
      model.close();
      assertTrue(swiglu.isReleased(), "second close is idempotent");

      // Off-thread close never throws; it drops the reference and leaves native release to Cleaner.
      model.generate(request(greedyConfig(), compiledOnly), ignored -> {});
      CompiledSwiGLU dropped = model.compiledSwigluForTest();
      assertNotNull(dropped);
      AtomicReference<Throwable> crossCloseFailure = new AtomicReference<>();
      Thread other =
          new Thread(
              () -> {
                try {
                  model.close();
                } catch (Throwable t) {
                  crossCloseFailure.set(t);
                }
              });
      other.start();
      other.join();
      assertNull(crossCloseFailure.get(), "off-thread close must not throw");
      assertNull(model.compiledSwigluForTest());
      assertFalse(dropped.isReleased(), "Cleaner release is deferred while reference is held");
      dropped.close(); // On the owner thread: clean up the dropped function deterministically.
      assertTrue(dropped.isReleased());

      // Caller-owned weight scope is untouched: model can still run synchronously and compiled.
      GenerationResult sync =
          model.generate(request(greedyConfig(), DecodeExecutionOptions.defaults()), ignored -> {});
      GenerationResult compiled =
          model.generate(request(greedyConfig(), compiledOnly), ignored -> {});
      assertEquals(sync, compiled);
      assertNotNull(model.compiledSwigluForTest());
      model.close();
    }
  }

  @Test
  void closeFromListenerDefersReleaseUntilGenerationReturns() throws Exception {
    Path mistral = goldensRoot().resolve("checkpoints/mistral");
    try (MLXScope scope = new MLXScope();
        DecoderModel model = MistralModel.load(scope, mistral)) {
      for (boolean async : new boolean[] {false, true}) {
        List<GenerationEvent> baselineEvents = new ArrayList<>();
        GenerationResult baseline =
            model.generate(
                request(greedyConfig(), DecodeExecutionOptions.defaults()), baselineEvents::add);
        DecodeExecutionOptions options =
            DecodeExecutionOptions.defaults().withAsyncDecode(async).withCompiledActivations(true);
        CompiledSwiGLU[] captured = new CompiledSwiGLU[1];
        List<GenerationEvent> events = new ArrayList<>();
        GenerationResult result =
            model.generate(
                request(greedyConfig(), options),
                event -> {
                  events.add(event);
                  model.close();
                  if (captured[0] == null) {
                    captured[0] = model.compiledSwigluForTest();
                    assertNotNull(captured[0], "close inside listener must not drop owner ref");
                    assertFalse(captured[0].isReleased(), "release must be deferred while running");
                  }
                });

        assertEquals(baseline, result, "async=" + async);
        assertEquals(baselineEvents, events, "async=" + async);
        assertNull(model.compiledSwigluForTest());
        assertNotNull(captured[0]);
        assertTrue(captured[0].isReleased(), "deferred close must release once generate returns");
      }
    }
  }

  @Test
  void offThreadCloseDuringGenerationDropsReferenceWithoutBreakingSteps() throws Exception {
    Path mistral = goldensRoot().resolve("checkpoints/mistral");
    try (MLXScope scope = new MLXScope();
        DecoderModel model = MistralModel.load(scope, mistral)) {
      GenerationResult baseline =
          model.generate(request(greedyConfig(), DecodeExecutionOptions.defaults()), ignored -> {});
      CompiledSwiGLU[] captured = new CompiledSwiGLU[1];
      DecodeExecutionOptions options =
          DecodeExecutionOptions.defaults().withCompiledActivations(true);
      GenerationResult result =
          model.generate(
              request(greedyConfig(), options),
              event -> {
                if (captured[0] == null && event.tokenId() != null) {
                  captured[0] = model.compiledSwigluForTest();
                  Thread other = new Thread(model::close);
                  other.start();
                  try {
                    other.join();
                  } catch (InterruptedException e) {
                    throw new IllegalStateException(e);
                  }
                  assertNull(model.compiledSwigluForTest(), "off-thread close drops field ref");
                }
              });

      assertEquals(baseline, result);
      assertNull(model.compiledSwigluForTest());
      assertNotNull(captured[0]);
      assertFalse(captured[0].isReleased(), "in-flight function was not freed under active steps");
      captured[0].close();
      assertTrue(captured[0].isReleased());
    }
  }

  @Test
  void offThreadGenerateIsRejectedBeforeTouchingCloseLifecycle() throws Exception {
    try (MLXScope scope = new MLXScope()) {
      DecoderModel model = MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"));
      try {
        DecodeExecutionOptions compiledOnly =
            DecodeExecutionOptions.defaults().withCompiledActivations(true);
        model.generate(request(greedyConfig(), compiledOnly), ignored -> {});
        CompiledSwiGLU swiglu = model.compiledSwigluForTest();
        assertNotNull(swiglu);

        AtomicReference<Throwable> failure = new AtomicReference<>();
        Thread other =
            new Thread(
                () -> {
                  try {
                    model.generate(request(greedyConfig(), compiledOnly), ignored -> {});
                  } catch (Throwable t) {
                    failure.set(t);
                  }
                });
        other.start();
        other.join();
        assertTrue(failure.get() instanceof IllegalStateException, String.valueOf(failure.get()));
        assertSame(swiglu, model.compiledSwigluForTest());

        // activeGenerations was never touched: owner close releases immediately, not deferred.
        model.close();
        assertTrue(swiglu.isReleased(), "close after off-thread generate must run immediately");
      } finally {
        model.close();
      }
    }
  }

  @Test
  void zeroTokenCompiledRequestReportsNotEffectiveAndCreatesNothing() throws Exception {
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      RecordingObserver observer = new RecordingObserver();
      model.setDecodeExecutionObserverForTest(observer);
      try {
        GenerationConfig zero = GenerationConfig.greedyDefaults(0, Set.of());
        GenerationResult result =
            model.generate(
                request(zero, DecodeExecutionOptions.defaults().withCompiledActivations(true)),
                ignored -> {});
        assertEquals(0, result.generatedTokenIds().size());
        assertNull(model.compiledSwigluForTest(), "zero-token run must not create a compiled Fn");
        assertEquals(1, observer.compiledDecisions);
        assertTrue(observer.requestedCompiled);
        assertFalse(observer.effectiveCompiled);
        assertNull(observer.compiledFallback);
      } finally {
        model.setDecodeExecutionObserverForTest(null);
      }
    }
  }

  @Test
  void qwen2BiasedAndPhi3FusedGateUpUseCompiledSwiGLU() throws Exception {
    Path checkpoints = goldensRoot().resolve("checkpoints");
    try (MLXScope scope = new MLXScope()) {
      for (String family : List.of("qwen2", "phi3")) {
        Path checkpoint = checkpoints.resolve(family);
        try (DecoderModel model = (DecoderModel) TextGenerationModels.load(scope, checkpoint)) {
          JsonNode reference =
              new ObjectMapper().readTree(goldensRoot().resolve(family + ".json").toFile());
          JsonNode promptNode = reference.path("prompt_ids");
          int[] prompt = new int[promptNode.size()];
          for (int i = 0; i < prompt.length; i++) {
            prompt[i] = promptNode.get(i).asInt();
          }
          GenerationConfig policy = GenerationConfig.greedyDefaults(8, Set.of());
          GenerationResult sync =
              model.generate(
                  new GenerationRequest(prompt, policy, CancellationToken.NONE), ignored -> {});
          GenerationResult compiled =
              model.generate(
                  new GenerationRequest(prompt, policy, CancellationToken.NONE)
                      .withExecutionOptions(
                          DecodeExecutionOptions.defaults().withCompiledActivations(true)),
                  ignored -> {});

          assertEquals(sync, compiled, family);
          assertNotNull(model.compiledSwigluForTest(), family);
          assertEquals(1, model.compiledSwigluForTest().signatureCount(), family);
          assertEquals(0, model.compiledSwigluForTest().fallbackCount(), family);
        }
      }
    }
  }

  @Test
  void repeatedModelLoadGenerateCloseDoesNotAccumulateNativeMemory() throws Exception {
    Path mistral = goldensRoot().resolve("checkpoints/mistral");
    long baseline = 0;
    for (int i = 0; i < 16; i++) {
      try (MLXScope scope = new MLXScope();
          DecoderModel model = MistralModel.load(scope, mistral)) {
        model.generate(
            request(
                greedyConfig(), DecodeExecutionOptions.defaults().withCompiledActivations(true)),
            ignored -> {});
        CompiledSwiGLU swiglu = model.compiledSwigluForTest();
        model.close();
        assertTrue(swiglu != null && swiglu.isReleased(), "close must free native closures");
      }
      if (i == 3) {
        baseline = MLXMemory.activeBytes();
      }
    }
    long growth = MLXMemory.activeBytes() - baseline;
    // activeBytes covers tensor buffers only; closure release is asserted directly above.
    assertTrue(growth < (2L << 20), "active memory grew by " + growth + " bytes");
  }

  @Test
  @Tag("full-float32")
  void strictHfGoldenLogitsMatchWithCompiledSwiGLU() throws Exception {
    Path goldens = goldensRoot();
    JsonNode reference = new ObjectMapper().readTree(goldens.resolve("mistral.json").toFile());
    int[] ids = new int[reference.path("prompt_ids").size()];
    for (int i = 0; i < ids.length; i++) {
      ids[i] = reference.path("prompt_ids").get(i).asInt();
    }
    try (MLXScope modelScope = new MLXScope();
        DecoderModel model = MistralModel.load(modelScope, goldens.resolve("checkpoints/mistral"));
        CompiledSwiGLU swiglu = new CompiledSwiGLU()) {
      List<KVCache> uncompiledCaches = new ArrayList<>();
      List<KVCache> compiledCaches = new ArrayList<>();
      for (int i = 0; i < model.layerCount(); i++) {
        uncompiledCaches.add(new KVCache(modelScope));
        compiledCaches.add(new KVCache(modelScope));
      }
      try (MLXScope step = modelScope.newChild()) {
        float[] uncompiled =
            model
                .stepLogits(
                    MLX.array(step, ids, new int[] {1, ids.length}),
                    uncompiledCaches,
                    new int[] {ids.length},
                    null)
                .toFloatArray();
        float[] compiled =
            model
                .stepLogits(
                    MLX.array(step, ids, new int[] {1, ids.length}),
                    compiledCaches,
                    new int[] {ids.length},
                    null,
                    null,
                    null,
                    swiglu)
                .toFloatArray();
        assertArrayEquals(uncompiled, compiled, 0.0f);
        assertArrayEquals(
            flatten(reference.path("prefill_logits").get(ids.length - 1)), compiled, 1e-4f);
      }
      for (JsonNode stepNode : reference.path("decode_steps")) {
        int token = stepNode.path("token_id").asInt();
        try (MLXScope step = modelScope.newChild()) {
          float[] uncompiled =
              model
                  .stepLogits(
                      MLX.array(step, new int[] {token}, new int[] {1, 1}),
                      uncompiledCaches,
                      new int[] {1},
                      null)
                  .toFloatArray();
          float[] compiled =
              model
                  .stepLogits(
                      MLX.array(step, new int[] {token}, new int[] {1, 1}),
                      compiledCaches,
                      new int[] {1},
                      null,
                      null,
                      null,
                      swiglu)
                  .toFloatArray();
          assertArrayEquals(uncompiled, compiled, 0.0f);
          assertArrayEquals(flatten(stepNode.path("logits")), compiled, 1e-4f);
        }
      }
      assertEquals(1, swiglu.signatureCount());
      assertEquals(0, swiglu.fallbackCount());
    }
  }

  private static GenerationConfig greedyConfig() {
    return GenerationConfig.greedyDefaults(16, Set.of());
  }

  private static GenerationRequest request(
      GenerationConfig policy, DecodeExecutionOptions options) {
    return new GenerationRequest(PROMPT, policy, CancellationToken.NONE)
        .withExecutionOptions(options);
  }

  private static Path goldensRoot() {
    return Path.of(System.getProperty("jmlx.repository.root"), "tools", "hf-reference", "goldens");
  }

  private static List<Integer> referenceLongDecode() throws IOException {
    JsonNode node =
        new ObjectMapper().readTree(goldensRoot().resolve("mistral-window.json").toFile());
    List<Integer> out = new ArrayList<>();
    for (JsonNode step : node.path("long_decode")) {
      out.add(step.path("token_id").asInt());
    }
    return out;
  }

  private static float[] flatten(JsonNode values) {
    List<Float> result = new ArrayList<>();
    append(values, result);
    float[] data = new float[result.size()];
    for (int i = 0; i < data.length; i++) {
      data[i] = result.get(i);
    }
    return data;
  }

  private static void append(JsonNode value, List<Float> result) {
    if (value.isArray()) {
      for (JsonNode child : value) {
        append(child, result);
      }
    } else {
      result.add((float) value.asDouble());
    }
  }

  private static Path buildQuantizedLlama(Path root) throws Exception {
    Path source = Files.createDirectories(root.resolve("source"));
    TinyCheckpoints.randomLlama(source, 11L, 2, false, false);
    Path quantized = Files.createDirectories(root.resolve("quantized"));
    String config = Files.readString(source.resolve("config.json"));
    Files.writeString(
        quantized.resolve("config.json"),
        config.substring(0, config.lastIndexOf('}'))
            + ",\"quantization\":{\"group_size\":32,\"bits\":4}}");
    try (MLXScope scope = new MLXScope()) {
      Map<String, MLXArray> floats =
          MLXIO.loadSafetensors(scope, source.resolve("model.safetensors").toString()).tensors();
      Map<String, MLXArray> packed = new LinkedHashMap<>();
      for (var entry : floats.entrySet()) {
        String key = entry.getKey();
        if (!key.endsWith("_proj.weight")) {
          packed.put(key, entry.getValue());
          continue;
        }
        String stem = key.substring(0, key.length() - ".weight".length());
        MLXArray[] q = MLXQuant.quantize(entry.getValue(), 32, 4, "affine", null);
        packed.put(key, q[0]);
        packed.put(stem + ".scales", q[1]);
        packed.put(stem + ".biases", q[2]);
      }
      MLXIO.saveSafetensors(quantized.resolve("model.safetensors").toString(), packed, Map.of());
    }
    return quantized;
  }
}
