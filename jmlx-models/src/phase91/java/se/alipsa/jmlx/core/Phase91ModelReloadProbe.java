package se.alipsa.jmlx.core;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryUsage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.models.CancellationToken;
import se.alipsa.jmlx.models.GenerationCachePolicy;
import se.alipsa.jmlx.models.GenerationConfig;
import se.alipsa.jmlx.models.GenerationRequest;
import se.alipsa.jmlx.models.TextGenerationModel;
import se.alipsa.jmlx.models.TextGenerationModels;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

/**
 * Finite model load/generate/close/reload experiment with a per-model compiled wrapper, invoked
 * only by the bounded WP1 launcher through {@code Phase91AsyncProbe}.
 */
final class Phase91ModelReloadProbe {
  private static final String WEIGHT = "model.embed_tokens.weight";
  private static final int ROWS = 128;
  private static final int COLUMNS = 64;
  private static final int BATCH = 4;
  private static final long SLACK = 16_384;
  // Sum of the pinned checkpoint's float32 tensor bytes; all are evaluated by generation.
  private static final long MODEL_BYTES = 361_728;

  private Phase91ModelReloadProbe() {}

  private record Sample(
      long active,
      long cached,
      long peak,
      long rss,
      long heapUsed,
      long heapCommitted,
      long collections,
      long allocated) {
    String fields() {
      return active
          + " "
          + cached
          + " "
          + peak
          + " "
          + rss
          + " "
          + heapUsed
          + " "
          + heapCommitted
          + " "
          + collections
          + " "
          + allocated;
    }
  }

  private record Cycle(long owner, long callback, int traces, Sample[] samples) {}

  private record Fixture(Path checkpoint, int[] prompt, List<Integer> expected) {}

  static void run(String mode, int repetitions) throws InterruptedException {
    Fixture fixture = fixture();
    // Warm the device, kernels and loader classes before the anchor, on the case's kind of thread.
    runCycle(mode, fixture);
    Sample anchor = sample(Long.MAX_VALUE);
    System.out.println("PHASE91_RELOAD_ANCHOR " + anchor.fields());
    for (int iteration = 0; iteration < repetitions; iteration++) {
      Cycle result = runCycle(mode, fixture);
      if (mode.endsWith("-worker")) {
        // Sample again after the joined worker has terminated.
        result.samples()[2] = sample(result.samples()[0].active() + SLACK);
      }
      Sample closed = result.samples()[2];
      if (closed.active() > anchor.active() + SLACK
          || closed.cached() > anchor.cached() + 32L * 1024 * 1024
          || closed.rss() > anchor.rss() + 128L * 1024 * 1024) {
        throw new IllegalStateException("Model-reload finite envelope exceeded");
      }
      for (int step = 0; step < result.samples().length; step++) {
        System.out.println(
            "PHASE91_RELOAD_OBS "
                + iteration
                + " "
                + step
                + " "
                + result.owner()
                + " "
                + result.callback()
                + " "
                + result.traces()
                + " "
                + result.samples()[step].fields());
      }
    }
  }

  private static Cycle runCycle(String mode, Fixture fixture) throws InterruptedException {
    if (!mode.endsWith("-worker")) {
      return cycle(mode, fixture);
    }
    AtomicReference<Cycle> completed = new AtomicReference<>();
    AtomicReference<Throwable> failed = new AtomicReference<>();
    Thread worker =
        Thread.ofPlatform()
            .unstarted(
                () -> {
                  try {
                    completed.set(cycle(mode, fixture));
                  } catch (Throwable failure) {
                    failed.set(failure);
                  }
                });
    // Only scalar observations leave the worker; no native handles cross threads.
    worker.start();
    worker.join();
    if (failed.get() != null) {
      throw new IllegalStateException("Model-reload worker failed", failed.get());
    }
    return completed.get();
  }

  private static Fixture fixture() {
    Path goldens =
        Path.of(System.getProperty("jmlx.phase91.repository"), "tools", "hf-reference", "goldens");
    try {
      JsonNode reference =
          new ObjectMapper().readTree(Files.readString(goldens.resolve("mistral-window.json")));
      List<Integer> expected = new ArrayList<>();
      for (JsonNode step : reference.path("long_decode")) {
        expected.add(step.path("token_id").asInt());
      }
      if (expected.size() != 16) {
        throw new IllegalStateException("Expected sixteen reference tokens");
      }
      return new Fixture(
          goldens.resolve("checkpoints/mistral"),
          new int[] {1, 7, 42, 3, 19, 5},
          List.copyOf(expected));
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  private static Cycle cycle(String mode, Fixture fixture) throws InterruptedException {
    boolean compile = !mode.contains("-eager");
    Sample[] samples = new Sample[3];
    samples[0] = sample(Long.MAX_VALUE);
    int traces;
    long callback;
    try (MLXScope modelScope = new MLXScope()) {
      TextGenerationModel model = load(modelScope, fixture);
      try (MLXScope captured = new MLXScope()) {
        MLXArray weights =
            MLXIO
                .loadSafetensors(
                    captured,
                    fixture.checkpoint().resolve("model.safetensors").toString(),
                    Set.of(WEIGHT))
                .tensors()
                .get(WEIGHT);
        if (!Arrays.equals(weights.shape(), new int[] {ROWS, COLUMNS})
            || weights.dtype() != DType.FLOAT32) {
          throw new IllegalStateException("Unexpected captured checkpoint tensor");
        }
        MLX.eval(weights);
        try (Phase91CompileProbe.Trace trace = new Phase91CompileProbe.Trace(weights, 7, compile)) {
          if (trace.calls() != 0) {
            throw new IllegalStateException("Compilation invoked the callback eagerly");
          }
          compare(trace, captured, 1);
          generate(model, fixture);
          compare(trace, captured, 2);
          traces = trace.calls();
          callback = trace.callbackThread();
          if (traces != (compile ? 1 : 2) || callback != Thread.currentThread().threadId()) {
            throw new IllegalStateException("Unexpected model-reload callbacks");
          }
          samples[1] = sample(Long.MAX_VALUE);
          // The separately loaded embedding is live too, so it is counted on top of the model.
          long capturedBytes = (long) ROWS * COLUMNS * Float.BYTES;
          if (samples[1].active() < samples[0].active() + MODEL_BYTES + capturedBytes) {
            throw new IllegalStateException("Model weight retention witness missing");
          }
        }
      }
    }
    samples[2] = sample(samples[0].active() + SLACK);
    return new Cycle(Thread.currentThread().threadId(), callback, traces, samples);
  }

  private static TextGenerationModel load(MLXScope scope, Fixture fixture) {
    try {
      return TextGenerationModels.load(scope, fixture.checkpoint());
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  private static void generate(TextGenerationModel model, Fixture fixture) {
    GenerationRequest request =
        new GenerationRequest(
                fixture.prompt().clone(),
                GenerationConfig.greedyDefaults(fixture.expected().size(), Set.of()),
                CancellationToken.NONE)
            .withCachePolicy(GenerationCachePolicy.full(21));
    int[] actual =
        model.generate(request, ignored -> {}).generatedTokenIds().stream()
            .mapToInt(Integer::intValue)
            .toArray();
    if (!Arrays.equals(actual, fixture.expected().stream().mapToInt(Integer::intValue).toArray())) {
      throw new IllegalStateException("Generated tokens differ from the reference");
    }
  }

  private static void compare(Phase91CompileProbe.Trace trace, MLXScope captured, float value) {
    try (MLXScope scope = captured.newChild()) {
      MLXArray input = MLX.full(scope, new int[] {BATCH, ROWS}, value, DType.FLOAT32);
      MLXArray expected =
          MLXOps.add(
              MLXOps.matmul(input, trace.weights()),
              MLX.full(scope, new int[] {}, 7, DType.FLOAT32));
      MLXArray actual = trace.applyArray(scope, input);
      if (!Arrays.equals(actual.shape(), new int[] {BATCH, COLUMNS})
          || !Arrays.equals(actual.toFloatArray(), expected.toFloatArray())) {
        throw new IllegalStateException("Wrapper output differs from eager result");
      }
    }
  }

  private static Sample sample(long ceiling) throws InterruptedException {
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(1);
    long previous = -1;
    int stable = 0;
    do {
      long active = MLXMemory.activeBytes();
      stable = active == previous && active <= ceiling ? stable + 1 : 0;
      previous = active;
      if (stable >= 3) {
        MemoryUsage heap = ManagementFactory.getMemoryMXBean().getHeapMemoryUsage();
        long collections =
            ManagementFactory.getGarbageCollectorMXBeans().stream()
                .mapToLong(GarbageCollectorMXBean::getCollectionCount)
                .sum();
        long allocated =
            ((com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean())
                .getTotalThreadAllocatedBytes();
        return new Sample(
            active,
            MLXMemory.cachedBytes(),
            MLXMemory.peakBytes(),
            Phase91CompileMemoryProbe.rss(),
            heap.getUsed(),
            heap.getCommitted(),
            collections,
            allocated);
      }
      Thread.sleep(1);
    } while (System.nanoTime() < deadline);
    throw new IllegalStateException("Native active memory did not settle below " + ceiling);
  }
}
