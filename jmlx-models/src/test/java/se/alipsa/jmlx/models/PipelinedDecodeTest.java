package se.alipsa.jmlx.models;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.OptionalLong;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import se.alipsa.jmlx.core.MLX;
import se.alipsa.jmlx.core.MLXArray;
import se.alipsa.jmlx.core.MLXException;
import se.alipsa.jmlx.core.MLXMemory;
import se.alipsa.jmlx.core.PipelineFailureFixture;
import se.alipsa.jmlx.ffi.EnabledIfNativeAvailable;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.tokenizer.HfTokenizer;
import tools.jackson.databind.ObjectMapper;

/** {@link DecodeExecutionOptions#asyncDecode()} first pipelined slice and fallbacks. */
@EnabledIfNativeAvailable
class PipelinedDecodeTest {

  private static final int[] PROMPT = {1, 7, 42, 3, 19, 5};

  private static final class RecordingObserver implements DecodeExecutionObserver {
    int decisions;
    boolean requested;
    boolean effective;
    String fallback;
    final List<Integer> successorSteps = new ArrayList<>();

    @Override
    public void onDecision(boolean requestedAsync, boolean effectiveAsync, String fallbackReason) {
      decisions++;
      requested = requestedAsync;
      effective = effectiveAsync;
      fallback = fallbackReason;
    }

    @Override
    public void onSuccessorEnqueued(int loopStep, MLXArray previousToken) {
      successorSteps.add(loopStep);
    }

    void reset() {
      decisions = 0;
      requested = false;
      effective = false;
      fallback = null;
      successorSteps.clear();
    }
  }

  @Test
  void mistralGreedyMatchesSynchronousAcrossCapacitiesAndTerminations() throws Exception {
    Path root = goldensRoot();
    List<Integer> expected = referenceLongDecode(root);
    try (MLXScope scope = new MLXScope()) {
      DecoderModel model = MistralModel.load(scope, root.resolve("checkpoints/mistral"));
      RecordingObserver observer = new RecordingObserver();
      model.setDecodeExecutionObserverForTest(observer);
      try {
        for (GenerationCachePolicy capacity :
            new GenerationCachePolicy[] {
              GenerationCachePolicy.full(),
              GenerationCachePolicy.full(21),
              GenerationCachePolicy.full(37)
            }) {
          GenerationRequest base =
              new GenerationRequest(
                      PROMPT, GenerationConfig.greedyDefaults(16, Set.of()), CancellationToken.NONE)
                  .withCachePolicy(capacity);
          GenerationRequest async = base.withExecutionOptions(asyncOptions());
          GenerationResult pipelined = runPipelined(model, async, observer);
          assertEquals(expected, pipelined.generatedTokenIds());
          assertSameOutcome(model, base, async);
        }

        int mid = expected.get(3);
        assertTerminationMatches(model, GenerationConfig.greedyDefaults(16, Set.of(mid)), observer);
        assertTerminationMatches(
            model,
            new GenerationConfig(
                16,
                OptionalLong.empty(),
                0f,
                0,
                1f,
                0f,
                1f,
                0f,
                0f,
                Set.of(mid),
                Set.of(mid),
                false),
            observer);
        int first = expected.get(0);
        assertTerminationMatches(
            model, GenerationConfig.greedyDefaults(16, Set.of(), Set.of(first)), observer);
        assertTerminationMatches(
            model, GenerationConfig.greedyDefaults(16, Set.of(), Set.of(mid)), observer);

        GenerationRequest preCancelled =
            new GenerationRequest(PROMPT, GenerationConfig.greedyDefaults(16, Set.of()), () -> true)
                .withExecutionOptions(asyncOptions());
        GenerationResult pre = runPipelined(model, preCancelled, observer);
        assertEquals(FinishReason.CANCELLED, pre.finishReason());
        assertTrue(pre.generatedTokenIds().isEmpty());
        List<GenerationEvent> preEvents = new ArrayList<>();
        GenerationResult preSync =
            model.generate(
                preCancelled.withExecutionOptions(DecodeExecutionOptions.synchronous()),
                preEvents::add);
        assertSameFields(preSync, pre);

        for (int cancelAt : new int[] {0, 4, 15}) {
          AtomicBoolean syncFlag = new AtomicBoolean();
          AtomicBoolean asyncFlag = new AtomicBoolean();
          int[] syncIndex = {0};
          int[] asyncIndex = {0};
          List<GenerationEvent> syncEvents = new ArrayList<>();
          List<GenerationEvent> asyncEvents = new ArrayList<>();
          GenerationConfig policy = GenerationConfig.greedyDefaults(16, Set.of());
          GenerationResult sync =
              model.generate(
                  new GenerationRequest(PROMPT, policy, syncFlag::get),
                  event -> {
                    syncEvents.add(event);
                    countAndCancel(event, syncIndex, cancelAt, syncFlag);
                  });
          observer.reset();
          GenerationResult async =
              model.generate(
                  new GenerationRequest(PROMPT, policy, asyncFlag::get)
                      .withExecutionOptions(asyncOptions()),
                  event -> {
                    asyncEvents.add(event);
                    countAndCancel(event, asyncIndex, cancelAt, asyncFlag);
                  });
          assertTrue(observer.effective);
          assertSameFields(sync, async);
          assertEquals(syncEvents, asyncEvents);
          if (cancelAt < 15) {
            assertEquals(FinishReason.CANCELLED, async.finishReason());
          } else {
            assertEquals(FinishReason.MAX_TOKENS, async.finishReason());
          }
        }
      } finally {
        model.setDecodeExecutionObserverForTest(null);
      }
    }
  }

  @Test
  void matchesAcrossArchitecturesAndTokenizerBackedOutput(@TempDir Path dir) throws Exception {
    Path root = goldensRoot();
    try (MLXScope scope = new MLXScope()) {
      MistralModel mistral = MistralModel.load(scope, root.resolve("checkpoints/mistral"));
      assertPipelinedEqualsSync(mistral, PROMPT, 14, GenerationCachePolicy.full());
      assertPipelinedEqualsSync(
          (DecoderModel) TextGenerationModels.load(scope, root.resolve("checkpoints/qwen3")),
          PROMPT,
          14,
          GenerationCachePolicy.full());
      assertPipelinedEqualsSync(
          (DecoderModel) TextGenerationModels.load(scope, root.resolve("checkpoints/mixtral")),
          PROMPT,
          14,
          GenerationCachePolicy.full());

      Path llamaDir = dir.resolve("llama");
      TinyCheckpoints.randomLlama(llamaDir, 7L, 2, false, false);
      DecoderModel llama = LlamaModel.load(scope, llamaDir);
      GenerationRequest llamaBase =
          new GenerationRequest(
                  new int[] {1, 7, 42},
                  GenerationConfig.greedyDefaults(12, Set.of()),
                  CancellationToken.NONE)
              .withCachePolicy(GenerationCachePolicy.full(14));
      assertSameOutcome(llama, llamaBase, llamaBase.withExecutionOptions(asyncOptions()));

      Files.writeString(llamaDir.resolve("tokenizer.json"), tinyTokenizerJson(128));
      HfTokenizer tokenizer = HfTokenizer.fromFile(llamaDir.resolve("tokenizer.json"));
      GenerationConfig policy = GenerationConfig.greedyDefaults(12, Set.of());
      GenerationRequest plain =
          GenerationRequest.pretokenized(
              tokenizer, new int[] {1, 7, 42}, policy, CancellationToken.NONE);
      List<GenerationEvent> syncEvents = new ArrayList<>();
      List<GenerationEvent> asyncEvents = new ArrayList<>();
      GenerationResult sync = llama.generate(plain, syncEvents::add);
      GenerationResult async =
          llama.generate(plain.withExecutionOptions(asyncOptions()), asyncEvents::add);
      assertSameFields(sync, async);
      assertNotNull(async.generatedText());
      assertEquals(syncEvents, asyncEvents);
    }
  }

  @Test
  void tighterCapacityIsRejectedAndLoopNeverRuns() throws Exception {
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      RecordingObserver observer = new RecordingObserver();
      model.setDecodeExecutionObserverForTest(observer);
      GenerationRequest tight =
          new GenerationRequest(
                  PROMPT, GenerationConfig.greedyDefaults(16, Set.of()), CancellationToken.NONE)
              .withCachePolicy(GenerationCachePolicy.full(20))
              .withExecutionOptions(asyncOptions());
      assertThrows(IllegalArgumentException.class, () -> model.generate(tight, ignored -> {}));
      assertEquals(0, observer.decisions);
      assertTrue(observer.successorSteps.isEmpty());
    }
  }

  @Test
  void unsupportedCombinationsFallBackSynchronouslyWithRecordedReasons() throws Exception {
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      RecordingObserver observer = new RecordingObserver();
      model.setDecodeExecutionObserverForTest(observer);

      GenerationConfig sampled =
          new GenerationConfig(
              12, OptionalLong.of(42L), 0.8f, 0, 1f, 0f, 1f, 0f, 0f, Set.of(2), Set.of(), false);
      GenerationConfig penalized =
          new GenerationConfig(
              12, OptionalLong.empty(), 0f, 0, 1f, 0f, 1.2f, 0f, 0f, Set.of(2), Set.of(), false);
      GenerationConfig logProbs =
          new GenerationConfig(
              12, OptionalLong.empty(), 0f, 0, 1f, 0f, 1f, 0f, 0f, Set.of(2), Set.of(), true);

      assertFallback(
          model,
          new GenerationRequest(PROMPT, sampled, CancellationToken.NONE)
              .withExecutionOptions(asyncOptions()),
          PipelinedDecode.FALLBACK_SAMPLING,
          observer);
      assertFallback(
          model,
          new GenerationRequest(PROMPT, penalized, CancellationToken.NONE)
              .withExecutionOptions(asyncOptions()),
          PipelinedDecode.FALLBACK_PENALTIES,
          observer);
      assertFallback(
          model,
          new GenerationRequest(PROMPT, logProbs, CancellationToken.NONE)
              .withExecutionOptions(asyncOptions()),
          PipelinedDecode.FALLBACK_LOG_PROBABILITIES,
          observer);
      assertFallback(
          model,
          new GenerationRequest(
                  PROMPT, GenerationConfig.greedyDefaults(12, Set.of()), CancellationToken.NONE)
              .withCachePolicy(GenerationCachePolicy.slidingWindowFromModel())
              .withExecutionOptions(asyncOptions()),
          PipelinedDecode.FALLBACK_CACHE_POLICY,
          observer);
      assertFallback(
          model,
          new GenerationRequest(
                  PROMPT, GenerationConfig.greedyDefaults(1, Set.of()), CancellationToken.NONE)
              .withExecutionOptions(asyncOptions()),
          PipelinedDecode.FALLBACK_TOKEN_BUDGET,
          observer);
      assertFallback(
          model,
          new GenerationRequest(
                  PROMPT, GenerationConfig.greedyDefaults(0, Set.of()), CancellationToken.NONE)
              .withExecutionOptions(asyncOptions()),
          PipelinedDecode.FALLBACK_TOKEN_BUDGET,
          observer);

      model.setStepBoundaryEvaluatorForTest(arrays -> MLX.eval(arrays));
      try {
        assertFallback(
            model,
            new GenerationRequest(
                    PROMPT, GenerationConfig.greedyDefaults(12, Set.of()), CancellationToken.NONE)
                .withExecutionOptions(asyncOptions()),
            PipelinedDecode.FALLBACK_STEP_BOUNDARY,
            observer);
      } finally {
        model.setStepBoundaryEvaluatorForTest(StepBoundaryEvaluator.NATIVE);
      }

      observer.reset();
      GenerationRequest syncByChoice =
          new GenerationRequest(
              PROMPT, GenerationConfig.greedyDefaults(12, Set.of()), CancellationToken.NONE);
      model.generate(syncByChoice, ignored -> {});
      assertEquals(1, observer.decisions);
      assertFalse(observer.requested);
      assertFalse(observer.effective);
      assertNull(observer.fallback);
    }
  }

  @Test
  void successorStepIndicesAndForwardBudgetAreRecordedExactly() throws Exception {
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      RecordingObserver observer = new RecordingObserver();
      model.setDecodeExecutionObserverForTest(observer);
      GenerationRequest request =
          new GenerationRequest(
                  PROMPT, GenerationConfig.greedyDefaults(12, Set.of()), CancellationToken.NONE)
              .withExecutionOptions(asyncOptions());
      GenerationResult result = model.generate(request, ignored -> {});
      assertEquals(12, result.generatedTokenIds().size());
      assertEquals(IntStream.range(0, 11).boxed().toList(), observer.successorSteps);
      assertEquals(12, 1 + observer.successorSteps.size());
    }
  }

  @Test
  void failedDrainAfterStopTokenFailsRequestWithoutTerminalEvent() throws Exception {
    List<Integer> expected = referenceLongDecode(goldensRoot());
    GenerationConfig stop = GenerationConfig.greedyDefaults(16, Set.of(), Set.of(expected.get(0)));
    assertSpeculativeFailureAtTermination(stop, List.of());
  }

  @Test
  void failedDrainAfterEosFailsRequestWithoutTerminalEvent() throws Exception {
    List<Integer> expected = referenceLongDecode(goldensRoot());
    GenerationConfig eos = GenerationConfig.greedyDefaults(16, Set.of(expected.get(0)));
    assertSpeculativeFailureAtTermination(eos, List.of(expected.get(0)));
  }

  @Test
  void failedDrainAfterCancellationDoesNotReportCancelled() throws Exception {
    List<Integer> expected = referenceLongDecode(goldensRoot());
    AtomicBoolean cancelled = new AtomicBoolean();
    List<GenerationEvent> events = new ArrayList<>();
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      AtomicInteger calls = new AtomicInteger();
      model.setSpeculativeTokenTransformForTest(
          token -> calls.getAndIncrement() == 0 ? PipelineFailureFixture.poison(token) : token);
      GenerationRequest request =
          new GenerationRequest(
                  PROMPT, GenerationConfig.greedyDefaults(16, Set.of()), cancelled::get)
              .withExecutionOptions(asyncOptions());
      GenerationAbortedException abort =
          assertThrows(
              GenerationAbortedException.class,
              () ->
                  model.generate(
                      request,
                      event -> {
                        events.add(event);
                        if (event.tokenId() != null) {
                          cancelled.set(true);
                        }
                      }));
      assertSpeculativeAbortCommon(abort, expected);
      assertTrue(events.stream().noneMatch(e -> e.finishReason() != null));
      assertEquals(
          abort.generatedTokenIds(),
          events.stream().filter(e -> e.tokenId() != null).map(GenerationEvent::tokenId).toList());
      assertTrue(events.stream().noneMatch(e -> FinishReason.CANCELLED == e.finishReason()));
      assertCleanFollowUp(model, expected);
    }
  }

  @Test
  void lostKeptTokenAbortsWithEmittedPrefixAndNativeCause() throws Exception {
    List<Integer> expected = referenceLongDecode(goldensRoot());
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      AtomicInteger calls = new AtomicInteger();
      model.setSpeculativeTokenTransformForTest(
          token -> calls.getAndIncrement() == 0 ? PipelineFailureFixture.poison(token) : token);
      GenerationRequest request =
          new GenerationRequest(
                  PROMPT, GenerationConfig.greedyDefaults(16, Set.of()), CancellationToken.NONE)
              .withExecutionOptions(asyncOptions());
      GenerationAbortedException abort =
          assertThrows(
              GenerationAbortedException.class, () -> model.generate(request, ignored -> {}));
      assertSpeculativeAbortCommon(abort, expected);
      assertTrue(abort.generatedTokenIds().size() <= 1, abort.generatedTokenIds().toString());
      assertCleanFollowUp(model, expected);
    }
  }

  @Test
  void listenerFailureKeepsListenerPrimaryAndAttachesDrainFailureWhenPresent() throws Exception {
    List<Integer> expected = referenceLongDecode(goldensRoot());
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      List<GenerationEvent> cleanEvents = new ArrayList<>();
      GenerationRequest request =
          new GenerationRequest(
                  PROMPT, GenerationConfig.greedyDefaults(16, Set.of()), CancellationToken.NONE)
              .withExecutionOptions(asyncOptions());
      GenerationAbortedException cleanAbort =
          assertThrows(
              GenerationAbortedException.class,
              () ->
                  model.generate(
                      request,
                      event -> {
                        cleanEvents.add(event);
                        if (expected.get(0).equals(event.tokenId())) {
                          throw new IllegalStateException("listener boom");
                        }
                      }));
      assertEquals("listener", cleanAbort.stage());
      assertNull(cleanAbort.failingTokenId());
      assertEquals(List.of(expected.get(0)), cleanAbort.generatedTokenIds());
      assertEquals(0, cleanAbort.getSuppressed().length);
      assertTrue(cleanEvents.stream().noneMatch(e -> e.finishReason() != null));
      assertCleanFollowUp(model, expected);

      // Enqueue a pure CPU-stream failure inside the token-0 listener (after token 0 materialized),
      // so drain joins it deterministically after the listener failure is already primary.
      try (MLXScope poisonScope = scope.newChild()) {
        GenerationAbortedException abort =
            assertThrows(
                GenerationAbortedException.class,
                () ->
                    model.generate(
                        request,
                        event -> {
                          if (expected.get(0).equals(event.tokenId())) {
                            PipelineFailureFixture.enqueueCpuFailure(poisonScope);
                            throw new IllegalStateException("listener boom");
                          }
                        }));
        assertEquals("listener", abort.stage());
        assertNull(abort.failingTokenId());
        assertEquals(List.of(expected.get(0)), abort.generatedTokenIds());
        assertTrue(
            abort.getSuppressed().length > 0,
            "drain failure must be suppressed on listener failure");
        assertSingularChainInSuppressed(abort);
      }
      assertCleanFollowUp(model, expected);
    }
  }

  @Test
  void nonNativeBuildFailureFollowsSynchronousPrefixAndTermination() throws Exception {
    assertBuildFailurePrefixAndTerminal("build boom at call ", IllegalArgumentException::new);
  }

  @Test
  void nativeBuildFailureFollowsSynchronousPrefixAndTermination() throws Exception {
    assertBuildFailurePrefixAndTerminal("native build boom at call ", MLXException::new);
  }

  private void assertBuildFailurePrefixAndTerminal(
      String messagePrefix, Function<String, RuntimeException> failureFactory) throws Exception {
    List<Integer> expected = referenceLongDecode(goldensRoot());
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      for (int failOnCall : new int[] {0, 1}) {
        RuntimeException injected = failureFactory.apply(messagePrefix + failOnCall);
        AtomicInteger calls = new AtomicInteger();
        model.setSpeculativeTokenTransformForTest(
            token -> {
              if (calls.getAndIncrement() == failOnCall) {
                throw injected;
              }
              return token;
            });
        List<GenerationEvent> events = new ArrayList<>();
        GenerationRequest request =
            new GenerationRequest(
                    PROMPT, GenerationConfig.greedyDefaults(16, Set.of()), CancellationToken.NONE)
                .withExecutionOptions(asyncOptions());
        try {
          RuntimeException thrown =
              assertThrows(RuntimeException.class, () -> model.generate(request, events::add));
          assertSame(injected, thrown);
        } finally {
          model.setSpeculativeTokenTransformForTest(null);
        }
        assertEquals(failOnCall + 1, calls.get(), "injection call count");
        assertEquals(
            expected.subList(0, failOnCall + 1),
            events.stream()
                .filter(e -> e.tokenId() != null)
                .map(GenerationEvent::tokenId)
                .toList());
        assertTrue(events.stream().noneMatch(e -> e.finishReason() != null));
        assertCleanFollowUp(model, expected);
      }

      for (int k : new int[] {0, 1}) {
        GenerationConfig eosPolicy = GenerationConfig.greedyDefaults(16, Set.of(expected.get(k)));
        GenerationRequest eosBase =
            new GenerationRequest(PROMPT, eosPolicy, CancellationToken.NONE);
        List<GenerationEvent> eosSyncEvents = new ArrayList<>();
        List<GenerationEvent> eosAsyncEvents = new ArrayList<>();
        GenerationResult eosSync = model.generate(eosBase, eosSyncEvents::add);
        GenerationResult eosAsync =
            runPipelinedFailingAtSuccessor(
                model,
                eosBase.withExecutionOptions(asyncOptions()),
                k,
                failureFactory.apply(messagePrefix + k),
                eosAsyncEvents::add);
        assertSameFields(eosSync, eosAsync);
        assertEquals(eosSyncEvents, eosAsyncEvents);
        assertEquals(FinishReason.EOS, eosAsync.finishReason());
        assertCleanFollowUp(model, expected);

        GenerationConfig stopPolicy =
            GenerationConfig.greedyDefaults(16, Set.of(), Set.of(expected.get(k)));
        GenerationRequest stopBase =
            new GenerationRequest(PROMPT, stopPolicy, CancellationToken.NONE);
        List<GenerationEvent> stopSyncEvents = new ArrayList<>();
        List<GenerationEvent> stopAsyncEvents = new ArrayList<>();
        GenerationResult stopSync = model.generate(stopBase, stopSyncEvents::add);
        GenerationResult stopAsync =
            runPipelinedFailingAtSuccessor(
                model,
                stopBase.withExecutionOptions(asyncOptions()),
                k,
                failureFactory.apply(messagePrefix + k),
                stopAsyncEvents::add);
        assertSameFields(stopSync, stopAsync);
        assertEquals(stopSyncEvents, stopAsyncEvents);
        assertEquals(FinishReason.STOP_TOKEN, stopAsync.finishReason());
        assertCleanFollowUp(model, expected);

        AtomicBoolean syncCancel = new AtomicBoolean();
        AtomicBoolean asyncCancel = new AtomicBoolean();
        GenerationConfig cancelPolicy = GenerationConfig.greedyDefaults(16, Set.of());
        List<GenerationEvent> cancelSyncEvents = new ArrayList<>();
        List<GenerationEvent> cancelAsyncEvents = new ArrayList<>();
        GenerationResult cancelSync =
            model.generate(
                new GenerationRequest(PROMPT, cancelPolicy, syncCancel::get),
                e -> {
                  cancelSyncEvents.add(e);
                  if (expected.get(k).equals(e.tokenId())) {
                    syncCancel.set(true);
                  }
                });
        GenerationResult cancelAsync =
            runPipelinedFailingAtSuccessor(
                model,
                new GenerationRequest(PROMPT, cancelPolicy, asyncCancel::get)
                    .withExecutionOptions(asyncOptions()),
                k,
                failureFactory.apply(messagePrefix + k),
                e -> {
                  cancelAsyncEvents.add(e);
                  if (expected.get(k).equals(e.tokenId())) {
                    asyncCancel.set(true);
                  }
                });
        assertSameFields(cancelSync, cancelAsync);
        assertEquals(cancelSyncEvents, cancelAsyncEvents);
        assertEquals(FinishReason.CANCELLED, cancelAsync.finishReason());
        assertCleanFollowUp(model, expected);
      }
    }
  }

  private static GenerationResult runPipelinedFailingAtSuccessor(
      DecoderModel model,
      GenerationRequest request,
      int failOnCall,
      RuntimeException injected,
      Consumer<GenerationEvent> listener) {
    AtomicInteger calls = new AtomicInteger();
    model.setSpeculativeTokenTransformForTest(
        token -> {
          if (calls.getAndIncrement() == failOnCall) {
            throw injected;
          }
          return token;
        });
    try {
      GenerationResult result = model.generate(request, listener);
      assertEquals(failOnCall + 1, calls.get(), "injection call count");
      return result;
    } finally {
      model.setSpeculativeTokenTransformForTest(null);
    }
  }

  @Test
  void cleanAndFailedPipelinedRequestsDoNotAccumulateActiveMemory() throws Exception {
    List<Integer> expected = referenceLongDecode(goldensRoot());
    try (MLXScope modelScope = new MLXScope()) {
      DecoderModel model =
          MistralModel.load(modelScope, goldensRoot().resolve("checkpoints/mistral"));
      GenerationRequest clean =
          new GenerationRequest(
                  PROMPT, GenerationConfig.greedyDefaults(12, Set.of()), CancellationToken.NONE)
              .withExecutionOptions(asyncOptions());
      GenerationRequest poisonedStop =
          new GenerationRequest(
                  PROMPT,
                  GenerationConfig.greedyDefaults(12, Set.of(), Set.of(expected.get(0))),
                  CancellationToken.NONE)
              .withExecutionOptions(asyncOptions());

      for (int i = 0; i < 4; i++) {
        model.generate(clean, ignored -> {});
        model.setSpeculativeTokenTransformForTest(PipelineFailureFixture::poison);
        try {
          GenerationAbortedException warmupAbort =
              assertThrows(
                  GenerationAbortedException.class,
                  () -> model.generate(poisonedStop, ignored -> {}));
          assertEquals("speculative step", warmupAbort.stage());
        } finally {
          model.setSpeculativeTokenTransformForTest(null);
        }
      }
      long anchor = MLXMemory.activeBytes();
      for (int i = 0; i < 25; i++) {
        assertEquals(12, model.generate(clean, ignored -> {}).generatedTokenIds().size());
        model.setSpeculativeTokenTransformForTest(PipelineFailureFixture::poison);
        try {
          model.generate(poisonedStop, ignored -> {});
          throw new AssertionError("poisoned speculative step unexpectedly succeeded");
        } catch (GenerationAbortedException expectedAbort) {
          assertEquals("speculative step", expectedAbort.stage());
        } finally {
          model.setSpeculativeTokenTransformForTest(null);
        }
      }
      long growth = MLXMemory.activeBytes() - anchor;
      assertTrue(growth < (1 << 20), "active memory grew by " + growth);
      assertCleanFollowUp(model, expected);
    }
  }

  private static GenerationResult runPipelined(
      DecoderModel model, GenerationRequest request, RecordingObserver observer) {
    observer.reset();
    final GenerationResult result = model.generate(request, ignored -> {});
    assertTrue(observer.requested);
    assertTrue(observer.effective, observer.fallback);
    assertNull(observer.fallback);
    assertEquals(1, observer.decisions);
    return result;
  }

  private static void assertTerminationMatches(
      DecoderModel model, GenerationConfig policy, RecordingObserver observer) {
    GenerationRequest base = new GenerationRequest(PROMPT, policy, CancellationToken.NONE);
    GenerationResult pipelined =
        runPipelined(model, base.withExecutionOptions(asyncOptions()), observer);
    GenerationResult sync = model.generate(base, ignored -> {});
    assertSameFields(sync, pipelined);
  }

  private static void assertSpeculativeFailureAtTermination(
      GenerationConfig policy, List<Integer> expectedEmitted) throws Exception {
    List<Integer> expected = referenceLongDecode(goldensRoot());
    try (MLXScope scope = new MLXScope();
        DecoderModel model =
            MistralModel.load(scope, goldensRoot().resolve("checkpoints/mistral"))) {
      AtomicInteger calls = new AtomicInteger();
      List<GenerationEvent> events = new ArrayList<>();
      model.setSpeculativeTokenTransformForTest(
          token -> calls.getAndIncrement() == 0 ? PipelineFailureFixture.poison(token) : token);
      GenerationRequest request =
          new GenerationRequest(PROMPT, policy, CancellationToken.NONE)
              .withExecutionOptions(asyncOptions());
      GenerationAbortedException abort =
          assertThrows(
              GenerationAbortedException.class, () -> model.generate(request, events::add));
      assertSpeculativeAbortCommon(abort, expected);
      assertTrue(events.stream().noneMatch(e -> e.finishReason() != null));
      assertEquals(
          abort.generatedTokenIds(),
          events.stream().filter(e -> e.tokenId() != null).map(GenerationEvent::tokenId).toList());
      assertTrue(
          abort.generatedTokenIds().equals(expectedEmitted)
              || (abort.generatedTokenIds().isEmpty() && !expectedEmitted.isEmpty()),
          abort.generatedTokenIds() + " vs " + expectedEmitted);
      assertCleanFollowUp(model, expected);
    }
  }

  private static void assertSpeculativeAbortCommon(
      GenerationAbortedException abort, List<Integer> expectedTokens) {
    assertEquals("speculative step", abort.stage());
    assertNull(abort.failingTokenId());
    assertInstanceOf(MLXException.class, abort.getCause());
    assertSingularChain(abort);
    assertTrue(
        abort.generatedTokenIds().size() <= expectedTokens.size()
            && expectedTokens
                .subList(0, abort.generatedTokenIds().size())
                .equals(abort.generatedTokenIds()),
        abort.generatedTokenIds() + " not a prefix of " + expectedTokens);
  }

  private static void assertSingularChain(Throwable root) {
    assertSingularIn(root, false);
  }

  private static void assertSingularChainInSuppressed(Throwable root) {
    assertSingularIn(root, true);
  }

  private static void assertSingularIn(Throwable root, boolean skipRoot) {
    Set<Throwable> seen = Collections.newSetFromMap(new IdentityHashMap<>());
    List<Throwable> stack = new ArrayList<>();
    if (skipRoot) {
      Collections.addAll(stack, root.getSuppressed());
    } else {
      stack.add(root);
    }
    boolean found = false;
    while (!stack.isEmpty()) {
      Throwable t = stack.remove(stack.size() - 1);
      if (t == null || !seen.add(t)) {
        continue;
      }
      if (t instanceof MLXException
          && t.getMessage() != null
          && t.getMessage().contains(PipelineFailureFixture.SINGULAR)) {
        found = true;
      }
      stack.add(t.getCause());
      Collections.addAll(stack, t.getSuppressed());
    }
    assertTrue(found, "no SINGULAR MLXException found from " + root);
  }

  private static void assertCleanFollowUp(DecoderModel model, List<Integer> expected) {
    GenerationRequest sync =
        new GenerationRequest(
            PROMPT, GenerationConfig.greedyDefaults(16, Set.of()), CancellationToken.NONE);
    GenerationResult follow = model.generate(sync, ignored -> {});
    assertEquals(expected, follow.generatedTokenIds());
    assertSameOutcome(model, sync, sync.withExecutionOptions(asyncOptions()));
  }

  private static void assertFallback(
      DecoderModel model,
      GenerationRequest async,
      String expectedReason,
      RecordingObserver observer) {
    GenerationRequest syncRequest =
        async.withExecutionOptions(DecodeExecutionOptions.synchronous());
    List<GenerationEvent> syncEvents = new ArrayList<>();
    List<GenerationEvent> fallbackEvents = new ArrayList<>();
    GenerationResult sync = model.generate(syncRequest, syncEvents::add);
    observer.reset();
    GenerationResult fallback = model.generate(async, fallbackEvents::add);
    assertSameFields(sync, fallback);
    assertEquals(syncEvents, fallbackEvents);
    assertEquals(1, observer.decisions);
    assertTrue(observer.requested);
    assertFalse(observer.effective);
    assertEquals(expectedReason, observer.fallback);
  }

  private static void assertPipelinedEqualsSync(
      DecoderModel model, int[] prompt, int maxNewTokens, GenerationCachePolicy capacity) {
    GenerationRequest base =
        new GenerationRequest(
                prompt,
                GenerationConfig.greedyDefaults(maxNewTokens, Set.of()),
                CancellationToken.NONE)
            .withCachePolicy(capacity);
    assertSameOutcome(model, base, base.withExecutionOptions(asyncOptions()));
  }

  private static void assertSameOutcome(
      DecoderModel model, GenerationRequest syncRequest, GenerationRequest asyncRequest) {
    List<GenerationEvent> syncEvents = new ArrayList<>();
    List<GenerationEvent> asyncEvents = new ArrayList<>();
    GenerationResult sync = model.generate(syncRequest, syncEvents::add);
    GenerationResult async = model.generate(asyncRequest, asyncEvents::add);
    assertSameFields(sync, async);
    assertEquals(syncEvents, asyncEvents);
  }

  private static void assertSameFields(GenerationResult expected, GenerationResult actual) {
    assertEquals(expected.promptTokenIds(), actual.promptTokenIds());
    assertEquals(expected.generatedTokenIds(), actual.generatedTokenIds());
    assertEquals(expected.finishReason(), actual.finishReason());
    assertEquals(expected.logProbabilities(), actual.logProbabilities());
    assertEquals(expected.generatedText(), actual.generatedText());
    assertEquals(expected.promptPositions(), actual.promptPositions());
  }

  private static void countAndCancel(
      GenerationEvent event, int[] tokenIndex, int cancelAt, AtomicBoolean flag) {
    if (event.tokenId() != null) {
      if (tokenIndex[0]++ == cancelAt) {
        flag.set(true);
      }
    }
  }

  private static DecodeExecutionOptions asyncOptions() {
    return DecodeExecutionOptions.defaults().withAsyncDecode(true);
  }

  private static Path goldensRoot() {
    return Path.of(System.getProperty("jmlx.repository.root"), "tools", "hf-reference", "goldens");
  }

  private static List<Integer> referenceLongDecode(Path root) throws Exception {
    var node = new ObjectMapper().readTree(root.resolve("mistral-window.json").toFile());
    List<Integer> out = new ArrayList<>();
    for (var step : node.path("long_decode")) {
      out.add(step.path("token_id").asInt());
    }
    return out;
  }

  private static String tinyTokenizerJson(int vocab) {
    StringBuilder sb = new StringBuilder();
    sb.append("{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],");
    sb.append("\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"ByteLevel\",");
    sb.append("\"add_prefix_space\":false,");
    sb.append("\"trim_offsets\":true,\"use_regex\":false},\"post_processor\":null,");
    sb.append("\"decoder\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"dropout\":null,");
    sb.append("\"unk_token\":null,\"continuing_subword_prefix\":\"\",\"end_of_word_suffix\":\"\",");
    sb.append("\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":{");
    for (int i = 0; i < vocab; i++) {
      if (i > 0) {
        sb.append(',');
      }
      sb.append("\"t").append(i).append("\":").append(i);
    }
    sb.append("},\"merges\":[]}}");
    return sb.toString();
  }
}
