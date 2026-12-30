package se.alipsa.jmlx.core;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Collectors;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.models.CancellationToken;
import se.alipsa.jmlx.models.DecoderModel;
import se.alipsa.jmlx.models.GenerationAbortedException;
import se.alipsa.jmlx.models.GenerationCachePolicy;
import se.alipsa.jmlx.models.GenerationConfig;
import se.alipsa.jmlx.models.GenerationRequest;
import se.alipsa.jmlx.models.GenerationResult;
import se.alipsa.jmlx.models.Phase91DeferredForward;
import se.alipsa.jmlx.models.TextGenerationModels;
import se.alipsa.jmlx.nn.KVCache;
import se.alipsa.jmlx.nn.KVCachePolicy;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

/**
 * Finite two-step greedy pipeline experiment: one speculative decode step is kept in flight and
 * drained and discarded when the request ends. Every outcome is compared with the synchronous
 * {@code generate} path. Invoked only by the bounded WP1 launcher through {@code
 * Phase91AsyncProbe}.
 */
final class Phase91PipelineProbe {
  private static final int MAX_TOKENS = 16;
  private static final int[] PROMPT = {1, 7, 42, 3, 19, 5};
  // Exactly the positions a pipeline that never schedules beyond the token limit needs.
  private static final int CAPACITY = PROMPT.length + MAX_TOKENS - 1;
  private static final long SLACK = 16_384;
  private static final String SPECULATIVE_FAILURE = "SPECULATIVE_FAILURE";

  private Phase91PipelineProbe() {}

  /** How one request ends, with the zero-based generated step the scenario refers to. */
  private record Plan(String kind, int step, int[] expected) {
    Set<Integer> eos() {
      return kind.equals("eos") ? Set.of(expected[step]) : Set.of();
    }

    Set<Integer> stop() {
      return kind.equals("stop") || kind.equals("failure") ? Set.of(expected[step]) : Set.of();
    }

    /** The first step at which the stop or EOS token occurs, or -1 without one. */
    int terminalStep() {
      if (eos().isEmpty() && stop().isEmpty()) {
        return -1;
      }
      int index = 0;
      while (expected[index] != expected[step]) {
        index++;
      }
      return index;
    }
  }

  private record Outcome(List<Integer> tokens, String reason) {}

  private static final class Stats {
    int submitted;
    int discarded;
    int pending;
    int committed;
    int cacheLength;
    long drainNanos;
    String boundary = "none";
  }

  /** One scheduled step: its activation scope and the selected token as a device array. */
  private static final class Flight {
    final MLXScope activation;
    MLXArray token;

    Flight(MLXScope activation) {
      this.activation = activation;
    }

    void close() {
      if (token != null) {
        token.close();
      }
      activation.close();
    }
  }

  static void run(String mode, int repetitions) {
    String kind = mode.substring("pipeline-".length());
    Path goldens =
        Path.of(System.getProperty("jmlx.phase91.repository"), "tools", "hf-reference", "goldens");
    int[] expected = reference(goldens);
    try (MLXScope modelScope = new MLXScope()) {
      DecoderModel model =
          (DecoderModel)
              TextGenerationModels.load(modelScope, goldens.resolve("checkpoints/mistral"));
      KVCachePolicy policy = model.resolveCachePolicy(GenerationCachePolicy.full(CAPACITY));
      try (MLXScope referenceScope = modelScope.newChild()) {
        List<KVCache> referenceCaches = referenceCaches(model, referenceScope, policy, expected);
        // Warm both paths before the memory anchor.
        verifyFollowUp(model, modelScope, policy, expected, referenceCaches);
        long anchor = MLXMemory.activeBytes();
        System.out.println("PHASE91_PIPE_ANCHOR " + join(expected) + " " + anchor);
        for (int iteration = 0; iteration < repetitions; iteration++) {
          // The speculative failure needs a step to poison, so it never ends on the last one.
          int step = iteration % (kind.equals("failure") ? MAX_TOKENS - 1 : MAX_TOKENS);
          Plan plan = new Plan(kind, step, expected);
          Outcome synchronous = synchronous(model, plan);
          Stats stats = new Stats();
          Outcome pipelined = pipelined(model, modelScope, policy, plan, stats, referenceCaches);
          if (pipelined.reason().equals(SPECULATIVE_FAILURE)) {
            // Only the poisoned case can end this way, with the same tokens already emitted.
            synchronous = new Outcome(synchronous.tokens(), SPECULATIVE_FAILURE);
          }
          if (!pipelined.equals(synchronous)) {
            throw new IllegalStateException(
                "Pipelined outcome " + pipelined + " differs from " + synchronous);
          }
          verifyFollowUp(model, modelScope, policy, expected, referenceCaches);
          long active = MLXMemory.activeBytes();
          if (active > anchor + SLACK) {
            throw new IllegalStateException("Request memory retained: " + (active - anchor));
          }
          System.out.println(
              "PHASE91_PIPE_OBS "
                  + iteration
                  + " "
                  + step
                  + " "
                  + pipelined.reason()
                  + " "
                  + pipelined.tokens().size()
                  + " "
                  + stats.submitted
                  + " "
                  + stats.discarded
                  + " "
                  + stats.committed
                  + " "
                  + stats.cacheLength
                  + " "
                  + stats.pending
                  + " "
                  + stats.boundary
                  + " "
                  + stats.drainNanos
                  + " "
                  + active);
        }
      }
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  private static int[] reference(Path goldens) {
    try {
      JsonNode reference =
          new ObjectMapper().readTree(Files.readString(goldens.resolve("mistral-window.json")));
      List<Integer> expected = new ArrayList<>();
      for (JsonNode step : reference.path("long_decode")) {
        expected.add(step.path("token_id").asInt());
      }
      if (expected.size() != MAX_TOKENS) {
        throw new IllegalStateException("Expected sixteen reference tokens");
      }
      return expected.stream().mapToInt(Integer::intValue).toArray();
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  private static Outcome synchronous(DecoderModel model, Plan plan) {
    AtomicBoolean cancelled = new AtomicBoolean();
    CancellationToken token = cancelled::get;
    GenerationRequest request =
        new GenerationRequest(
                PROMPT.clone(),
                GenerationConfig.greedyDefaults(MAX_TOKENS, plan.eos(), plan.stop()),
                token)
            .withCachePolicy(GenerationCachePolicy.full(CAPACITY));
    int[] emitted = new int[1];
    try {
      GenerationResult result =
          model.generate(
              request,
              event -> {
                if (event.tokenId() != null) {
                  listener(plan, emitted[0]++, cancelled);
                }
              });
      return new Outcome(result.generatedTokenIds(), result.finishReason().name());
    } catch (GenerationAbortedException aborted) {
      return new Outcome(aborted.generatedTokenIds(), "ABORTED");
    }
  }

  /** The scenario's host-side listener behavior, shared by both paths. */
  private static void listener(Plan plan, int index, AtomicBoolean cancelled) {
    if (index == plan.step() && plan.kind().equals("cancel")) {
      cancelled.set(true);
    }
    if (index == plan.step() && plan.kind().equals("listener")) {
      throw new IllegalStateException("probe listener failure");
    }
  }

  private static Outcome pipelined(
      DecoderModel model,
      MLXScope modelScope,
      KVCachePolicy policy,
      Plan plan,
      Stats stats,
      List<KVCache> referenceCaches) {
    List<Integer> emitted = new ArrayList<>();
    AtomicBoolean cancelled = new AtomicBoolean();
    String reason = "MAX_TOKENS";
    try (MLXScope generation = modelScope.newChild()) {
      List<KVCache> caches = caches(model, generation, policy);
      Flight current = submit(model, generation, caches, null, false, stats);
      Flight next = null;
      Throwable primary = null;
      try {
        for (int step = 0; step < MAX_TOKENS; step++) {
          stats.committed = PROMPT.length + step;
          if (step + 1 < MAX_TOKENS) {
            boolean poison = plan.kind().equals("failure") && step == plan.terminalStep();
            next = submit(model, generation, caches, current, poison, stats);
          }
          int value;
          try {
            value = materialize(current);
          } catch (MLXException failure) {
            if (!plan.kind().equals("failure") || step != plan.terminalStep()) {
              throw failure;
            }
            // The poisoned successor took this kept step's read down with it. Its token is lost:
            // the request ends without it rather than with an assumed value.
            requireInjected(failure);
            if (stats.boundary.equals("none")) {
              stats.boundary = "current";
            }
            reason = SPECULATIVE_FAILURE;
            break;
          }
          boolean eos = plan.eos().contains(value);
          if (!eos && plan.stop().contains(value)) {
            reason = "STOP_TOKEN";
            break;
          }
          emitted.add(value);
          try {
            listener(plan, step, cancelled);
          } catch (IllegalStateException failure) {
            reason = "ABORTED";
            break;
          }
          if (eos) {
            reason = "EOS";
            break;
          }
          if (next != null && cancelled.get()) {
            reason = "CANCELLED";
            break;
          }
          if (next != null) {
            current.close();
            current = next;
            next = null;
          }
        }
      } catch (RuntimeException | Error failure) {
        primary = failure;
        throw failure;
      } finally {
        try {
          if (next != null) {
            drain(next, caches, generation, plan, stats);
          }
        } catch (RuntimeException | Error failure) {
          if (primary == null) {
            throw failure;
          }
          primary.addSuppressed(failure);
        } finally {
          if (next != null) {
            next.close();
          }
          current.close();
        }
      }
      stats.cacheLength = caches.getFirst().length();
      if (!plan.kind().equals("failure")) {
        verifyCommittedPrefix(caches, referenceCaches, stats);
      } else if (stats.boundary.equals("none")) {
        // A poisoned step's caches are disposed with the request and never read.
        throw new IllegalStateException("Injected speculative failure was not observed");
      }
    }
    return new Outcome(List.copyOf(emitted), reason);
  }

  private static Flight submit(
      DecoderModel model,
      MLXScope generation,
      List<KVCache> caches,
      Flight previous,
      boolean poison,
      Stats stats) {
    Flight flight = new Flight(generation.newChild());
    boolean submitted = false;
    try {
      MLXScope scope = flight.activation;
      MLXArray ids =
          previous == null
              ? MLX.array(scope, PROMPT.clone(), new int[] {1, PROMPT.length})
              : MLXShape.transpose(previous.token, scope);
      MLXArray logits = Phase91DeferredForward.forward(model, ids, caches);
      int[] shape = logits.shape();
      MLXArray last =
          MLXShape.slice(logits, new int[] {0, shape[1] - 1, 0}, new int[] {1, shape[1], shape[2]});
      MLXArray selected = MLXOps.argmaxAxis(last, -1, false);
      if (poison) {
        MLXArray bad =
            Phase91AsyncProbe.inverse(MLX.array(scope, new float[128 * 128], new int[] {128, 128}));
        MLXArray zero =
            MLXOps.multiply(MLXOps.sum(bad), MLX.full(scope, new int[] {}, 0, DType.FLOAT32));
        selected = MLXOps.add(selected, MLX.astype(zero, DType.INT32));
      }
      flight.token = MLX.hoist(selected, generation);
      stats.submitted++;
      List<MLXArray> outputs = new ArrayList<>();
      outputs.add(flight.token);
      for (KVCache cache : caches) {
        outputs.add(cache.keys());
        outputs.add(cache.values());
      }
      for (MLXArray output : outputs) {
        if (Phase91AsyncProbe.isAvailable(output)) {
          throw new IllegalStateException("Step was evaluated before it was enqueued");
        }
      }
      try {
        Phase91AsyncProbe.enqueue(outputs.toArray(MLXArray[]::new));
      } catch (MLXException failure) {
        if (!poison) {
          throw failure;
        }
        // The CPU task can fail before enqueue returns; that is an observation too.
        requireInjected(failure);
        stats.boundary = "enqueue";
      }
      if (previous != null && !Phase91AsyncProbe.isAvailable(previous.token)) {
        stats.pending++;
      }
      submitted = true;
      return flight;
    } finally {
      if (!submitted) {
        flight.close();
      }
    }
  }

  private static int materialize(Flight flight) {
    MLX.eval(flight.token);
    return flight.token.toIntArray()[0];
  }

  /**
   * Joins the speculative step so that its failure is observed, then leaves it uncommitted. An
   * evaluation of the poisoned output can return normally, so the drain also synchronizes. An
   * evaluation after a rejected enqueue has been seen to block without returning.
   */
  private static void drain(
      Flight next, List<KVCache> caches, MLXScope generation, Plan plan, Stats stats) {
    stats.discarded++;
    boolean failing = plan.kind().equals("failure");
    final long started = System.nanoTime();
    // Outputs of a rejected enqueue are never evaluated: nothing signals them and the wait hangs.
    if (!stats.boundary.equals("enqueue")) {
      try {
        MLX.eval(next.token);
        if (!failing) {
          for (KVCache cache : caches) {
            MLX.eval(cache.keys(), cache.values());
          }
        }
      } catch (MLXException failure) {
        observe(failure, failing, "eval", stats);
      }
    }
    // The GPU stream goes first: it observes a poisoned encoder before the CPU drain clears the
    // error that the event's poison pointer refers to.
    try {
      Phase91AsyncProbe.synchronize(generation.stream());
    } catch (MLXException failure) {
      observe(failure, failing, "synchronize", stats);
    }
    if (failing) {
      try {
        Phase91AsyncProbe.synchronize(NativeOps.DEFAULT_CPU_STREAM);
      } catch (MLXException failure) {
        observe(failure, true, "cpu-synchronize", stats);
      }
    }
    stats.drainNanos = System.nanoTime() - started;
  }

  /** Classifies an injected failure by the first boundary that raised it; others propagate. */
  private static void observe(
      MLXException failure, boolean injected, String boundary, Stats stats) {
    if (!injected) {
      throw failure;
    }
    requireInjected(failure);
    if (stats.boundary.equals("none")) {
      stats.boundary = boundary;
    }
  }

  private static void requireInjected(MLXException failure) {
    if (!failure.getMessage().contains(Phase91AsyncProbe.SINGULAR_INVERSE_CAUSE)) {
      throw new IllegalStateException("Unexpected pipeline failure", failure);
    }
  }

  private static List<KVCache> caches(DecoderModel model, MLXScope scope, KVCachePolicy policy) {
    List<KVCache> caches = new ArrayList<>();
    for (int layer = 0; layer < model.config().numHiddenLayers(); layer++) {
      caches.add(new KVCache(scope, policy));
    }
    return caches;
  }

  /** Synchronous caches over the whole reference decode; prefixes are each step's committed KV. */
  private static List<KVCache> referenceCaches(
      DecoderModel model, MLXScope scope, KVCachePolicy policy, int[] expected) {
    List<KVCache> caches = caches(model, scope, policy);
    int[] ids = PROMPT;
    for (int step = 0; step < MAX_TOKENS; step++) {
      try (MLXScope activation = scope.newChild()) {
        model.forward(MLX.array(activation, ids, new int[] {1, ids.length}), caches);
        for (KVCache cache : caches) {
          MLX.eval(cache.keys(), cache.values());
        }
      }
      ids = new int[] {expected[step]};
    }
    return caches;
  }

  /** The speculative cache's committed prefix must be bit-equal to the synchronous cache. */
  private static void verifyCommittedPrefix(
      List<KVCache> caches, List<KVCache> reference, Stats stats) {
    if (stats.cacheLength != stats.committed + stats.discarded) {
      throw new IllegalStateException("Unexpected cache length " + stats.cacheLength);
    }
    for (int layer = 0; layer < caches.size(); layer++) {
      KVCache actual = caches.get(layer);
      KVCache expected = reference.get(layer);
      requireEqualPrefix(actual.keys(), expected.keys(), stats.committed);
      requireEqualPrefix(actual.values(), expected.values(), stats.committed);
    }
  }

  private static void requireEqualPrefix(MLXArray actual, MLXArray expected, int length) {
    if (!java.util.Arrays.equals(prefix(actual, length), prefix(expected, length))) {
      throw new IllegalStateException("Committed KV prefix differs from the synchronous cache");
    }
  }

  private static float[] prefix(MLXArray array, int length) {
    // Each side is sliced below its own scope: the two caches live in unrelated scopes.
    try (MLXScope scope = array.scope().newChild()) {
      // [B, H, T, D] reversed by the transpose into the child: the sequence is axis one.
      MLXArray local = MLXShape.transpose(array, scope);
      int[] stop = local.shape();
      stop[1] = length;
      return MLXShape.slice(local, new int[stop.length], stop).toFloatArray();
    }
  }

  /** A following request on the same model is exact on both paths. */
  private static void verifyFollowUp(
      DecoderModel model,
      MLXScope modelScope,
      KVCachePolicy policy,
      int[] expected,
      List<KVCache> referenceCaches) {
    Plan plan = new Plan("max", 0, expected);
    List<Integer> tokens = java.util.Arrays.stream(expected).boxed().collect(Collectors.toList());
    Outcome reference = new Outcome(tokens, "MAX_TOKENS");
    if (!synchronous(model, plan).equals(reference)
        || !pipelined(model, modelScope, policy, plan, new Stats(), referenceCaches)
            .equals(reference)) {
      throw new IllegalStateException("Follow-up request differs from the reference");
    }
  }

  private static String join(int[] values) {
    return java.util.Arrays.stream(values)
        .mapToObj(Integer::toString)
        .collect(Collectors.joining(","));
  }
}
