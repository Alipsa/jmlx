package se.alipsa.jmlx.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.Reference;
import java.lang.ref.WeakReference;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import se.alipsa.jmlx.ffi.NativeMemoryProbe;
import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.memory.ScopeProbeAccess;

/** Opt-in WP1 ownership probe; run each case in a fresh, externally bounded JVM. */
public final class Phase91AsyncProbe {
  private static final int CLEANER_WITNESS_ELEMENTS = 1_000_000;
  private static final long CLEANER_SLACK_BYTES = 16_384;

  private record Detached(
      List<WeakReference<MLXScope>> scopes,
      MemorySegment stream,
      boolean pending,
      long beforeDropBytes,
      int registeredChildren) {
    boolean collected() {
      return scopes.stream().allMatch(reference -> reference.refersTo(null));
    }
  }

  private static final String WORKLOAD_PROPERTY = "jmlx.phase91.workload";

  private enum Workload {
    MATMUL_128(128, false, false, false),
    MATMUL_16(16, true, false, false),
    MATMUL_512(512, true, false, false),
    TRANSPOSED_128(128, true, true, false),
    FANOUT_128(128, true, false, true);

    final int size;
    final boolean patterned;
    final boolean transposed;
    final boolean duplicatedOperand;

    Workload(int size, boolean patterned, boolean transposed, boolean duplicatedOperand) {
      this.size = size;
      this.patterned = patterned;
      this.transposed = transposed;
      this.duplicatedOperand = duplicatedOperand;
    }
  }

  private Phase91AsyncProbe() {}

  private static final List<String> PIPELINE_CASES =
      List.of(
          "pipeline-max",
          "pipeline-eos",
          "pipeline-stop",
          "pipeline-cancel",
          "pipeline-listener",
          "pipeline-failure");

  /**
   * Runs one ownership case without introducing a production async facade.
   *
   * @throws InterruptedException if interrupted while waiting for the Cleaner
   */
  public static void main(String[] args) throws InterruptedException {
    if (System.getenv().containsKey("MLX_DISABLE_COMPILE")) {
      throw new IllegalStateException("MLX_DISABLE_COMPILE is present (even empty)");
    }
    if (args.length != 2) {
      throw new IllegalArgumentException("Expected ownership case and positive repetition count");
    }
    int repetitions = Integer.parseInt(args[1]);
    if (repetitions <= 0) {
      throw new IllegalArgumentException("Repetitions must be positive");
    }
    Workload workload = Workload.valueOf(System.getProperty(WORKLOAD_PROPERTY, "MATMUL_128"));
    String mode = args[0];
    if (!mode.equals("vector")
        && !mode.equals("inputs")
        && !mode.equals("output")
        && !mode.equals("parent")
        && !mode.equals("cleaner")
        && !mode.equals("cleaner-child")
        && !mode.equals("cleaner-tree")
        && !mode.equals("cleaner-retained-parent")
        && !List.of(
                "compile-unary",
                "compile-binary",
                "compile-throw",
                "compile-invalid",
                "compile-shaped",
                "compile-shapeless",
                "compile-mode-disabled",
                "compile-mode-no-simplify",
                "compile-mode-no-fuse",
                "compile-mode-enabled",
                "compile-memory-reuse",
                "compile-memory-signatures",
                "compile-memory-worker",
                "compile-memory-eager-reuse",
                "compile-memory-eager-signatures",
                "compile-memory-eager-worker",
                "compile-reload",
                "compile-reload-eager",
                "compile-reload-worker",
                "compile-reload-eager-worker",
                "compile-cleanup-traced",
                "compile-cleanup-untraced",
                "compile-cleanup-explicit",
                "compile-cleanup-partial")
            .contains(mode)
        && !PIPELINE_CASES.contains(mode)
        && !List.of("failure-input", "failure-async").contains(mode)
        && !List.of("failure-metal", "failure-cache").contains(mode)
        && !List.of("stream-owner", "stream-workers", "stream-foreign", "stream-virtual")
            .contains(mode)) {
      throw new IllegalArgumentException("Unknown ownership case: " + mode);
    }
    boolean cleaner = mode.startsWith("cleaner");
    if ((cleaner
            || mode.startsWith("stream-")
            || mode.startsWith("failure-")
            || mode.startsWith("pipeline-")
            || mode.startsWith("compile-"))
        && workload != Workload.MATMUL_128) {
      throw new IllegalArgumentException(
          "Cleaner/stream/failure/pipeline/compile case requires MATMUL_128");
    }
    try (Arena temporary = Arena.ofConfined()) {
      MemorySegment type = temporary.allocate(ValueLayout.JAVA_INT);
      NativeOps.checked(() -> mlx_h.mlx_device_get_type(type, MLX.defaultDevice()));
      if (type.get(ValueLayout.JAVA_INT, 0) != mlx_h.MLX_GPU()) {
        throw new IllegalStateException("Probe requires the default GPU device");
      }
    }
    System.out.println(
        "Java "
            + System.getProperty("java.runtime.version")
            + "; TF32="
            + System.getenv("MLX_ENABLE_TF32")
            + "; default device GPU; matrix size "
            + workload.size);
    System.out.println("PHASE91_WORKLOAD " + workload.name());
    if (mode.startsWith("compile-")) {
      if (mode.startsWith("compile-reload")) {
        runModelProbe("Phase91ModelReloadProbe", mode, repetitions);
      } else if (mode.startsWith("compile-memory-")) {
        Phase91CompileMemoryProbe.run(mode, repetitions);
      } else if (mode.startsWith("compile-mode-")) {
        Phase91CompileProbe.modes(mode, repetitions);
      } else if (mode.startsWith("compile-cleanup-")) {
        Phase91CompileCleanupProbe.run(mode, repetitions);
      } else if (mode.equals("compile-shaped") || mode.equals("compile-shapeless")) {
        Phase91CompileProbe.specialize(mode, repetitions);
      } else {
        Phase91CompileProbe.run(mode, repetitions);
      }
      System.out.println("PHASE91_ASYNC_OK " + mode + " " + repetitions);
      return;
    }
    if (mode.startsWith("pipeline-")) {
      runModelProbe("Phase91PipelineProbe", mode, repetitions);
      System.out.println("PHASE91_ASYNC_OK " + mode + " " + repetitions);
      return;
    }
    if (mode.startsWith("failure-")) {
      if (mode.equals("failure-metal") || mode.equals("failure-cache")) {
        runMetalFailureCase(mode, repetitions);
      } else {
        runFailureCase(mode, repetitions);
      }
      System.out.println("PHASE91_ASYNC_OK " + mode + " " + repetitions);
      return;
    }
    if (mode.startsWith("stream-")) {
      runStreamCase(mode, repetitions);
      System.out.println("PHASE91_ASYNC_OK " + mode + " " + repetitions);
      return;
    }
    if (cleaner) {
      // Warm the device, kernels, stream and witness allocation before taking baselines.
      runCase("vector", workload);
      try (MLXScope warmup = new MLXScope()) {
        MLX.array(
            warmup, new float[CLEANER_WITNESS_ELEMENTS], new int[] {CLEANER_WITNESS_ELEMENTS});
      }
    }
    long cleanerDeadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(20);
    if (mode.equals("cleaner-retained-parent")) {
      try (MLXScope parent = new MLXScope()) {
        long preParentBytes = NativeMemoryProbe.activeMemoryBytes();
        MLXArray retained = retainedInput(parent);
        for (int i = 0; i < repetitions; i++) {
          runCleanerCase(i, cleanerDeadline, mode, parent, retained, preParentBytes);
        }
      }
      System.out.println("PHASE91_ASYNC_OK " + mode + " " + repetitions);
      return;
    }
    int pendingAtClose = 0;
    for (int i = 0; i < repetitions; i++) {
      if (cleaner) {
        if (mode.equals("cleaner-child")) {
          try (MLXScope parent = new MLXScope()) {
            // A material parent allocation remains live across the child's Cleaner observation.
            long preParentBytes = NativeMemoryProbe.activeMemoryBytes();
            MLXArray retained = retainedInput(parent);
            runCleanerCase(i, cleanerDeadline, mode, parent, retained, preParentBytes);
          }
        } else {
          runCleanerCase(i, cleanerDeadline, mode, null, null, 0);
        }
        continue;
      }
      if (runCase(mode, workload)) {
        pendingAtClose++;
      }
      if (i % 8 == 0) {
        // Pressure only: this does not establish that the scope Cleaner ran.
        System.gc();
      }
    }
    if (!mode.equals("vector") && !cleaner) {
      System.out.println(
          "PHASE91_PENDING_AT_CLOSE " + mode + " " + pendingAtClose + "/" + repetitions);
    }
    System.out.println("PHASE91_ASYNC_OK " + mode + " " + repetitions);
  }

  static MLXArray inverse(MLXArray input) {
    MLXScope scope = input.scope();
    MemorySegment result = mlx_h.mlx_array_new(scope);
    // The scope allocator tracks this handle, including the construction-failure path.
    NativeOps.checked(
        "probe inverse build",
        () -> mlx_h.mlx_linalg_inv(result, input.handle(), NativeOps.DEFAULT_CPU_STREAM));
    return new MLXArray(scope, result);
  }

  // A singular CPU-stream inverse fails in the dispatched CPU task. Within one async_eval
  // the dependent GPU-stream op waits through a Fence, which with MLX_METAL_FAST_SYNCH off
  // is backed by an Event: the CPU signal poisons it, and the GPU encoder is poisoned with
  // the original cause when its command buffer completes.
  static final String SINGULAR_INVERSE_CAUSE =
      "[Inverse::eval_cpu] LU factorization failed with error code 1";

  private static MLXArray poisonedGpuAdd(MLXScope scope, MLXArray derived) {
    MLXArray cpuBad = inverse(MLX.array(scope, new float[128 * 128], new int[] {128, 128}));
    MLXArray gpuOnes = MLX.ones(scope, new int[] {128, 128}, DType.FLOAT32);
    // A first-use steel gemm compile runs on the calling thread inside async_eval, which
    // makes a fresh JVM's first iteration likely to lose the enqueue race against the CPU
    // inverse; the retry then observes the delayed GPU-stream failure.
    MLXArray heavy =
        MLXOps.matmul(
            MLX.ones(scope, new int[] {128, 2048}, DType.FLOAT32),
            MLX.ones(scope, new int[] {2048, 128}, DType.FLOAT32));
    MLXArray mixed = MLXOps.add(MLXOps.add(cpuBad, gpuOnes), heavy);
    // The cache case also makes the failing step consume a value derived from a retained
    // parent input. That input is only read; no cache commit is modelled.
    return derived == null ? mixed : MLXOps.add(mixed, derived);
  }

  private static void runMetalFailureCase(String mode, int repetitions) {
    boolean cache = mode.equals("failure-cache");
    try (MLXScope parent = new MLXScope()) {
      MLXArray retained = cache ? retainedInput(parent) : null;
      for (int i = 0; i < repetitions; i++) {
        // The CPU task can store its error before async_eval's epilogue signals the
        // CPU event, in which case enqueue itself throws after clearing that error;
        // such attempts are discarded and retried. Once enqueue returns, the GPU
        // command buffer always encodes the event wait before the event is signaled,
        // so the GPU-stream synchronize is guaranteed to observe the poisoned error.
        MLXException failure = null;
        long observingThread = -1;
        int attempts = 0;
        int racedDirtyDrains = 0;
        boolean observedGpuDrainClean = false;
        boolean observedCpuDrainRethrew = false;
        String observedBoundary = "none";
        for (int attempt = 0; attempt < 4 && failure == null; attempt++) {
          attempts++;
          // Failed step state is disposable: never read its potentially unwritten outputs.
          try (MLXScope failed = parent.newChild()) {
            MLXArray derived = null;
            if (cache) {
              // The derived value lands in the failed step's scope through the descendant
              // operand, so it is discarded with the step.
              MLXArray delta = MLX.ones(failed, new int[] {128, 128}, DType.FLOAT32);
              derived = MLXOps.add(retained, delta);
            }
            MLXArray bad = poisonedGpuAdd(failed, derived);
            String boundary = "enqueue";
            try {
              enqueue(bad);
              boundary = "gpu";
              synchronize(failed.stream());
              throw new IllegalStateException("Expected delayed failure was not observed");
            } catch (MLXException exc) {
              observingThread = Thread.currentThread().threadId();
              // Only the lost enqueue race may be retried. Any other enqueue failure, such
              // as a kernel compile error, must not be hidden by a later attempt.
              if (boundary.equals("enqueue")
                  && !(exc.getMessage().startsWith("probe async enqueue: ")
                      && exc.getMessage().contains(SINGULAR_INVERSE_CAUSE))) {
                throw new IllegalStateException("Unexpected enqueue failure", exc);
              }
              // Draining the GPU stream first is load-bearing: it observes the
              // poisoned encoder before anything can clear the CPU-stream error the
              // event's poison pointer refers to.
              boolean gpuDrainedClean;
              try {
                synchronize(failed.stream());
                gpuDrainedClean = true;
              } catch (MLXException gpuDrain) {
                gpuDrainedClean = false;
                exc.addSuppressed(gpuDrain);
              }
              boolean cpuDrainRethrew;
              try {
                synchronize(NativeOps.DEFAULT_CPU_STREAM);
                cpuDrainRethrew = false;
              } catch (MLXException cpuDrain) {
                // The CPU stream keeps its own copy of the cause; draining must
                // rethrow and clear it or the next enqueue would fail.
                cpuDrainRethrew = cpuDrain.getMessage().contains(SINGULAR_INVERSE_CAUSE);
                exc.addSuppressed(cpuDrain);
              }
              if (boundary.equals("gpu")) {
                failure = exc;
                observedBoundary = boundary;
                observedGpuDrainClean = gpuDrainedClean;
                observedCpuDrainRethrew = cpuDrainRethrew;
                if (!gpuDrainedClean) {
                  throw new IllegalStateException(
                      "GPU drain rethrew after the observe cleared the encoder", exc);
                }
                if (!cpuDrainRethrew) {
                  throw new IllegalStateException(
                      "CPU drain did not rethrow the original cause", exc);
                }
              } else if (!gpuDrainedClean || cpuDrainRethrew) {
                // Recorded, not asserted. The enqueue throw already cleared the CPU error
                // that the fence event's poison points to, so whether the raced GPU buffer
                // reports it depends on when that buffer completes. A clean raced drain is
                // no evidence of recovery, and its output is never read.
                racedDirtyDrains++;
              }
            }
          }
        }
        if (failure == null) {
          throw new IllegalStateException("No GPU-observed failure within four attempts");
        }
        if (!failure.getMessage().contains(SINGULAR_INVERSE_CAUSE)) {
          throw new IllegalStateException("Unexpected failure cause", failure);
        }
        if (cache) {
          // A read-only retained input must still be intact after the poisoned step.
          float[] values = retained.toFloatArray();
          if (values.length != 128 * 128) {
            throw new IllegalStateException("Retained input has wrong length");
          }
          for (float value : values) {
            if (value != 1.0f) {
              throw new IllegalStateException("Retained input changed after a failed step");
            }
          }
        }
        // Fresh exact requests on BOTH streams must run after observing the error.
        try (MLXScope recovered = parent.newChild()) {
          MLXArray input = MLX.array(recovered, new float[] {1, 0, 0, 1}, new int[] {2, 2});
          MLXArray output = inverse(input);
          enqueue(output);
          synchronize(NativeOps.DEFAULT_CPU_STREAM);
          float[] actual = output.toFloatArray();
          if (actual.length != 4) {
            throw new IllegalStateException("CPU recovery result has wrong length");
          }
          if (actual[0] != 1 || actual[1] != 0 || actual[2] != 0 || actual[3] != 1) {
            throw new IllegalStateException(
                "CPU recovery result differs from identity: " + Arrays.toString(actual));
          }
        }
        streamRequest(parent);
        String message =
            Base64.getEncoder()
                .encodeToString(failure.getMessage().getBytes(StandardCharsets.UTF_8));
        System.out.println(
            "PHASE91_FAILURE_OBS "
                + i
                + " "
                + observingThread
                + " "
                + attempts
                + " "
                + observedBoundary
                + " "
                + message
                + " "
                + (observedGpuDrainClean ? 1 : 0)
                + " "
                + (observedCpuDrainRethrew ? 1 : 0)
                + " "
                + racedDirtyDrains
                + (cache ? " 1" : ""));
      }
    }
  }

  private static void runFailureCase(String mode, int repetitions) {
    try (MLXScope parent = new MLXScope()) {
      for (int i = 0; i < repetitions; i++) {
        String boundary = "build";
        MLXException failure;
        long observingThread;
        // Failed graph state is disposable: never retry/read its potentially unwritten output.
        try (MLXScope failed = parent.newChild()) {
          boolean immediate = mode.equals("failure-input");
          MLXArray input =
              MLX.array(
                  failed,
                  new float[immediate ? 6 : 128 * 128],
                  immediate ? new int[] {2, 3} : new int[] {128, 128});
          try {
            MLXArray output = inverse(input);
            boundary = "enqueue";
            enqueue(output);
            boundary = "synchronize";
            synchronize(NativeOps.DEFAULT_CPU_STREAM);
            throw new IllegalStateException("Expected inverse failure was not observed");
          } catch (MLXException exc) {
            failure = exc;
            observingThread = Thread.currentThread().threadId();
            // Drain even if enqueue observed a racing scheduler failure. Keep the first cause.
            try {
              synchronize(NativeOps.DEFAULT_CPU_STREAM);
            } catch (MLXException drainFailure) {
              failure.addSuppressed(drainFailure);
            }
          }
        }
        String expected =
            mode.equals("failure-input")
                ? "[linalg::inv] Inverses are only defined for square matrices."
                : "[Inverse::eval_cpu] LU factorization failed with error code 1";
        if (!failure.getMessage().contains(expected)
            || (mode.equals("failure-input") != boundary.equals("build"))) {
          throw new IllegalStateException("Unexpected failure at " + boundary, failure);
        }
        // A fresh graph on the SAME CPU stream must run after observing the error.
        try (MLXScope recovered = parent.newChild()) {
          MLXArray input = MLX.array(recovered, new float[] {1, 0, 0, 1}, new int[] {2, 2});
          MLXArray output = inverse(input);
          enqueue(output);
          synchronize(NativeOps.DEFAULT_CPU_STREAM);
          float[] actual = output.toFloatArray();
          float[] expectedIdentity = {1, 0, 0, 1};
          if (actual.length != expectedIdentity.length) {
            throw new IllegalStateException("CPU recovery result has wrong length");
          }
          for (int j = 0; j < actual.length; j++) {
            // LAPACK may produce negative zero; require exact numeric equality, not bit equality.
            if (actual[j] != expectedIdentity[j]) {
              throw new IllegalStateException(
                  "CPU recovery result differs from identity: " + Arrays.toString(actual));
            }
          }
          if (i == 0) {
            System.out.println(
                "CPU inverse identity (first repetition) " + Arrays.toString(actual));
          }
        }
        // The default GPU stream must remain usable too.
        streamRequest(parent);
        String message =
            Base64.getEncoder()
                .encodeToString(failure.getMessage().getBytes(StandardCharsets.UTF_8));
        System.out.println(
            "PHASE91_FAILURE_OBS "
                + i
                + " "
                + observingThread
                + " "
                + boundary
                + " "
                + message
                + " 1 1");
      }
    }
  }

  private record StreamWorker(long threadId, int streamIndex) {}

  private record StreamAccess(long threadId, boolean virtual, int rejections) {}

  private static void runStreamCase(String mode, int repetitions) throws InterruptedException {
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(20);
    try (MLXScope main = new MLXScope()) {
      int mainStream = streamIndex(main.stream());
      System.out.println(
          "PHASE91_STREAM_MAIN " + Thread.currentThread().threadId() + " " + mainStream);
      // Initialize and evaluate on main first; neither worker may assume it owns stream zero.
      streamRequest(main);
      if (mode.equals("stream-workers")) {
        StreamWorker first = streamWorker(1, repetitions, deadline);
        StreamWorker second = streamWorker(2, repetitions, deadline);
        if (first.threadId() == second.threadId()
            || first.streamIndex() == second.streamIndex()
            || first.streamIndex() == mainStream
            || second.streamIndex() == mainStream) {
          throw new AssertionError("Independent workers did not receive distinct threads/streams");
        }
      } else {
        for (int i = 0; i < repetitions; i++) {
          long accessThread = Thread.currentThread().threadId();
          int rejected = 0;
          boolean virtual = mode.equals("stream-virtual");
          if (!mode.equals("stream-owner")) {
            // These Java objects are passed only to exercise rejection. The other thread must
            // never extract their native handles or use a retained MemorySegment directly.
            MLXArray input = MLX.ones(main, new int[] {128, 128}, DType.FLOAT32);
            MLXArray output = MLXOps.matmul(input, input);
            AtomicReference<StreamAccess> attemptedBy = new AtomicReference<>();
            AtomicReference<Throwable> failure = new AtomicReference<>();
            Runnable attempt =
                () -> {
                  try {
                    int count = 0;
                    if (virtual) {
                      count +=
                          expectThreadRejection(
                              () -> {
                                try (MLXScope unexpected = new MLXScope()) {
                                  throw new AssertionError("Virtual thread created a root scope");
                                }
                              },
                              "virtual thread");
                    }
                    count += expectThreadRejection(() -> enqueue(output), "is confined to");
                    count +=
                        expectThreadRejection(() -> synchronize(main.stream()), "is confined to");
                    count += expectThreadRejection(() -> MLX.eval(output), "is confined to");
                    count += expectThreadRejection(main::newChild, "is confined to");
                    count += expectThreadRejection(main::close, "is confined to");
                    attemptedBy.set(
                        new StreamAccess(
                            Thread.currentThread().threadId(),
                            Thread.currentThread().isVirtual(),
                            count));
                  } catch (Throwable exc) {
                    failure.set(exc);
                  }
                };
            Thread other =
                virtual
                    ? Thread.ofVirtual().start(attempt)
                    : Thread.ofPlatform().daemon(true).start(attempt);
            awaitProbeThread(other, failure, deadline);
            accessThread = attemptedBy.get().threadId();
            rejected = attemptedBy.get().rejections();
            if (attemptedBy.get().virtual() != virtual) {
              throw new AssertionError("Unexpected accessing thread kind");
            }
            // Every rejected attempt must leave the owner's original graph and stream usable.
            enqueue(output);
            synchronize(main.stream());
            verify(output, Workload.MATMUL_128);
            output.close();
            input.close();
          }
          streamObservation(i, 0, main, accessThread, rejected, virtual);
        }
      }
      // Return to the original owner after either worker or rejection schedule.
      streamRequest(main);
    }
  }

  private static StreamWorker streamWorker(int worker, int repetitions, long deadline)
      throws InterruptedException {
    AtomicReference<StreamWorker> result = new AtomicReference<>();
    AtomicReference<Throwable> failure = new AtomicReference<>();
    Thread thread =
        Thread.ofPlatform()
            .daemon(true)
            .start(
                () -> {
                  try (MLXScope scope = new MLXScope()) {
                    for (int i = 0; i < repetitions; i++) {
                      streamObservation(
                          i, worker, scope, Thread.currentThread().threadId(), 0, false);
                    }
                    result.set(
                        new StreamWorker(
                            Thread.currentThread().threadId(), streamIndex(scope.stream())));
                  } catch (Throwable exc) {
                    failure.set(exc);
                  }
                });
    // Deliberately serialize workers; this does not relax one-MLX-thread-at-a-time.
    awaitProbeThread(thread, failure, deadline);
    return result.get();
  }

  private static void awaitProbeThread(
      Thread thread, AtomicReference<Throwable> failure, long deadline)
      throws InterruptedException {
    long remaining = deadline - System.nanoTime();
    if (remaining <= 0 || !thread.join(Duration.ofNanos(remaining))) {
      throw new AssertionError("Stream probe thread did not finish before shared deadline");
    }
    if (failure.get() != null) {
      throw new AssertionError("Stream probe thread failed", failure.get());
    }
  }

  private static int expectThreadRejection(Runnable action, String message) {
    try {
      action.run();
    } catch (IllegalStateException exc) {
      if (exc.getMessage().contains(message)) {
        return 1;
      }
      throw new AssertionError("Unexpected rejection reason", exc);
    }
    throw new AssertionError("Foreign/virtual thread access was accepted");
  }

  private static void streamObservation(
      int iteration, int worker, MLXScope scope, long accessThread, int rejected, boolean virtual) {
    long owner = Thread.currentThread().threadId();
    long[] boundaries = streamRequest(scope);
    System.out.println(
        "PHASE91_STREAM_OBS "
            + iteration
            + " "
            + worker
            + " "
            + owner
            + " "
            + boundaries[0]
            + " "
            + boundaries[1]
            + " "
            + accessThread
            + " "
            + streamIndex(scope.stream())
            + " "
            + rejected
            + " "
            + (virtual ? 1 : 0));
  }

  private static long[] streamRequest(MLXScope root) {
    try (MLXScope scope = root.newChild()) {
      if (streamIndex(scope.stream()) != streamIndex(root.stream())) {
        throw new AssertionError("Child did not inherit owner stream");
      }
      MLXArray input = MLX.ones(scope, new int[] {128, 128}, DType.FLOAT32);
      MLXArray output = MLXOps.matmul(input, input);
      final long submittedBy = Thread.currentThread().threadId();
      enqueue(output);
      synchronize(scope.stream());
      long completedBy = Thread.currentThread().threadId();
      verify(output, Workload.MATMUL_128);
      return new long[] {submittedBy, completedBy};
    }
  }

  private static int streamIndex(MemorySegment stream) {
    try (Arena temporary = Arena.ofConfined()) {
      MemorySegment index = temporary.allocate(ValueLayout.JAVA_INT);
      NativeOps.checked("probe stream index", () -> mlx_h.mlx_stream_get_index(index, stream));
      return index.get(ValueLayout.JAVA_INT, 0);
    }
  }

  private static boolean runCase(String mode, Workload workload) {
    boolean pending = false;
    try (MLXScope parent = new MLXScope();
        MLXScope child = parent.newChild()) {
      List<MLXArray> inputs = new ArrayList<>();
      MLXArray left = operand(child, workload, true);
      MLXArray right = operand(child, workload, false);
      inputs.add(left);
      inputs.add(right);
      if (workload.transposed) {
        right = MLXShape.transpose(right);
        inputs.add(right);
      }
      MLXArray output = MLXOps.matmul(left, right);
      if (workload.duplicatedOperand) {
        // Duplicate edges into one Add node, not distinct consumer nodes.
        // Close the matmul intermediate as well as the original inputs.
        inputs.add(output);
        output = MLXOps.add(output, output);
      }
      MemorySegment stream = child.stream();
      enqueue(output);
      switch (mode) {
        case "vector" -> verify(output, workload);
        case "inputs" -> {
          pending = !isAvailable(output);
          for (MLXArray input : inputs.reversed()) {
            input.close();
          }
          verify(output, workload);
        }
        case "output" -> {
          pending = !isAvailable(output);
          output.close();
          synchronize(stream);
        }
        case "parent" -> {
          pending = !isAvailable(output);
          parent.close();
          synchronize(stream);
        }
        default -> throw new AssertionError(mode);
      }
    }
    // A separate valid request must still complete after every close-order case.
    try (MLXScope next = new MLXScope()) {
      MLXArray x = MLX.ones(next, new int[] {128, 128}, DType.FLOAT32);
      verify(MLXOps.matmul(x, x), Workload.MATMUL_128);
    }
    return pending;
  }

  private static void runCleanerCase(
      int iteration,
      long deadline,
      String mode,
      MLXScope parent,
      MLXArray retained,
      long preParentBytes)
      throws InterruptedException {
    long baseline = NativeMemoryProbe.activeMemoryBytes();
    if (retained != null && baseline - preParentBytes < 128L * 128 * Float.BYTES) {
      throw new AssertionError("Parent allocation not visible above pre-parent memory");
    }
    boolean retainedParent = mode.equals("cleaner-retained-parent");
    if (retainedParent && ScopeProbeAccess.childCount(parent) != 0) {
      throw new AssertionError("Child holders accumulated under the retained parent");
    }
    Detached detached = createDetachedAsyncScope(mode, parent);
    // Detection interval starts after the helper releases its strong references.
    final long observationStart = System.nanoTime();
    int polls = 0;
    int collectedScopes = detached.scopes().size();
    int registeredChildren = detached.registeredChildren();
    if (retainedParent && registeredChildren != 1) {
      throw new AssertionError("Child holder registration not observed");
    }
    if (detached.beforeDropBytes() - baseline
        < (long) collectedScopes * CLEANER_WITNESS_ELEMENTS * Float.BYTES) {
      throw new AssertionError("Cleaner witness allocation not visible above baseline");
    }
    long after = NativeMemoryProbe.activeMemoryBytes();
    while ((!detached.collected()
            || after > baseline + CLEANER_SLACK_BYTES
            || (retainedParent && ScopeProbeAccess.childCount(parent) != 0))
        && System.nanoTime() < deadline) {
      System.gc();
      Thread.sleep(10);
      after = NativeMemoryProbe.activeMemoryBytes();
      polls++;
    }
    // Capture before synchronization; final permits the required distance to its first use.
    final long elapsedNanos = System.nanoTime() - observationStart;
    int remainingChildren = retainedParent ? ScopeProbeAccess.childCount(parent) : 0;
    if (!detached.collected() || after > baseline + CLEANER_SLACK_BYTES || remainingChildren != 0) {
      throw new AssertionError("Scope collection/native memory reclamation not observed in time");
    }
    if (retained != null) {
      if (after < baseline - CLEANER_SLACK_BYTES) {
        throw new AssertionError("Retained parent's allocation disappeared");
      }
      // Check the original parent-owned input and a new graph after child cleanup.
      try (MLXArray result = MLXOps.matmul(retained, retained)) {
        verify(result, Workload.MATMUL_128);
      }
    }
    // Owner-thread completion is explicit, even when the memory observation suggests completion.
    synchronize(detached.stream());
    try (MLXScope next = new MLXScope()) {
      MLXArray x = MLX.ones(next, new int[] {128, 128}, DType.FLOAT32);
      verify(MLXOps.matmul(x, x), Workload.MATMUL_128);
    }
    System.out.println(
        "PHASE91_CLEANER_OBS "
            + iteration
            + " "
            + (detached.pending() ? 1 : 0)
            + " 1 "
            + baseline
            + " "
            + detached.beforeDropBytes()
            + " "
            + after
            + " "
            + elapsedNanos
            + " "
            + polls
            + (mode.equals("cleaner") ? "" : " " + collectedScopes + " " + (parent != null ? 1 : 0))
            + (retained == null ? "" : " " + preParentBytes)
            + (retainedParent ? " " + registeredChildren + " " + remainingChildren : ""));
  }

  private static MLXArray retainedInput(MLXScope parent) {
    float[] values = new float[128 * 128];
    Arrays.fill(values, 1);
    return MLX.array(parent, values, new int[] {128, 128});
  }

  private static Detached createDetachedAsyncScope(String mode, MLXScope parent) {
    MLXScope root = parent == null ? new MLXScope() : parent.newChild();
    MLXScope scope = root;
    try {
      if (mode.equals("cleaner-tree")) {
        scope = root.newChild();
      }
      // A real, large allocation distinguishes native cleanup from mere weak-reference clearing.
      MLX.array(scope, new float[CLEANER_WITNESS_ELEMENTS], new int[] {CLEANER_WITNESS_ELEMENTS});
      if (scope != root) {
        MLX.array(root, new float[CLEANER_WITNESS_ELEMENTS], new int[] {CLEANER_WITNESS_ELEMENTS});
      }
      MLXArray left = MLX.ones(scope, new int[] {128, 128}, DType.FLOAT32);
      MLXArray right = MLX.ones(scope, new int[] {128, 128}, DType.FLOAT32);
      MLXArray output = MLXOps.matmul(left, right);
      MemorySegment stream = scope.stream();
      enqueue(output);
      long beforeDrop = NativeMemoryProbe.activeMemoryBytes();
      List<WeakReference<MLXScope>> references =
          scope == root
              ? List.of(new WeakReference<>(scope))
              : List.of(new WeakReference<>(root), new WeakReference<>(scope));
      boolean pending = !isAvailable(output);
      int registeredChildren = parent == null ? 0 : ScopeProbeAccess.childCount(parent);
      return new Detached(references, stream, pending, beforeDrop, registeredChildren);
    } catch (RuntimeException | Error exc) {
      root.close();
      throw exc;
    } finally {
      // Keep the scope alive through submission/measurement, then let its real backstop reclaim it.
      Reference.reachabilityFence(scope);
      Reference.reachabilityFence(root);
    }
  }

  private static MLXArray operand(MLXScope scope, Workload workload, boolean left) {
    int size = workload.size;
    if (!workload.patterned) {
      return MLX.ones(scope, new int[] {size, size}, DType.FLOAT32);
    }
    float[] values = new float[size * size];
    for (int row = 0; row < size; row++) {
      for (int col = 0; col < size; col++) {
        values[row * size + col] = left ? row % 7 + 1 : (workload.transposed ? row : col) % 5 + 1;
      }
    }
    return MLX.array(scope, values, new int[] {size, size});
  }

  static boolean isAvailable(MLXArray output) {
    try (Arena temporary = Arena.ofConfined()) {
      MemorySegment available = temporary.allocate(ValueLayout.JAVA_BOOLEAN);
      NativeOps.checked(() -> mlx_h._mlx_array_is_available(available, output.handle()));
      return available.get(ValueLayout.JAVA_BOOLEAN, 0);
    }
  }

  static void enqueue(MLXArray... outputs) {
    MemorySegment[] handles = new MemorySegment[outputs.length];
    for (int i = 0; i < outputs.length; i++) {
      handles[i] = outputs[i].handle();
    }
    try (Arena temporary = Arena.ofConfined()) {
      MemorySegment vector = MLX.newVectorArray(handles, temporary);
      try {
        NativeOps.checked("probe async enqueue", () -> mlx_h.mlx_async_eval(vector));
      } finally {
        NativeOps.checked("probe free vector", () -> mlx_h.mlx_vector_array_free(vector));
      }
    }
  }

  static void synchronize(MemorySegment stream) {
    NativeOps.checked("probe synchronize", () -> mlx_h.mlx_synchronize(stream));
  }

  private static void verify(MLXArray output, Workload workload) {
    int size = workload.size;
    MLX.eval(output);
    float[] values = output.toFloatArray();
    if (values.length != size * size) {
      throw new AssertionError("Unexpected output size: " + values.length);
    }
    for (int i = 0; i < values.length; i++) {
      // Small integral factors make every result exact in both TF32 modes.
      float expected = workload.patterned ? size * (i / size % 7 + 1) * (i % size % 5 + 1) : size;
      if (workload.duplicatedOperand) {
        expected *= 2;
      }
      if (values[i] != expected) {
        throw new AssertionError("At " + i + ": expected " + expected + ", got " + values[i]);
      }
    }
  }

  private static void runModelProbe(String probe, String mode, int repetitions)
      throws InterruptedException {
    try {
      // These probes need jmlx-models, so that module's opt-in phase91 source set compiles them.
      var method =
          Class.forName("se.alipsa.jmlx.core." + probe)
              .getDeclaredMethod("run", String.class, int.class);
      method.setAccessible(true);
      method.invoke(null, mode, repetitions);
    } catch (java.lang.reflect.InvocationTargetException failure) {
      throw new IllegalStateException(probe + " failed", failure.getCause());
    } catch (ReflectiveOperationException failure) {
      throw new IllegalStateException(probe + " classpath is missing", failure);
    }
  }
}
