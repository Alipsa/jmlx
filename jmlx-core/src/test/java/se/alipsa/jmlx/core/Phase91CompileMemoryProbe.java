package se.alipsa.jmlx.core;

import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryUsage;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import se.alipsa.jmlx.memory.MLXScope;

/** Finite captured-weight retention experiment, invoked only by the bounded WP1 launcher. */
final class Phase91CompileMemoryProbe {
  private static final int WIDTH = 512;
  private static final int CALLS = 16;
  private static final long SLACK = 16_384;

  private Phase91CompileMemoryProbe() {}

  private record Sample(
      long active, long cached, long peak, long rss, long heapUsed, long heapCommitted) {
    String fields() {
      return active + " " + cached + " " + peak + " " + rss + " " + heapUsed + " " + heapCommitted;
    }
  }

  private record Cycle(long owner, long callback, int traces, Sample[] samples) {}

  static void run(String mode, int repetitions) throws InterruptedException {
    // Prime the exact matrix family and all sixteen signatures before measuring cycles.
    cycle(
        mode.contains("-eager-") ? "compile-memory-eager-signatures" : "compile-memory-signatures",
        64);
    Sample anchor = sample(Long.MAX_VALUE);
    System.out.println("PHASE91_MEMORY_ANCHOR " + anchor.fields());
    for (int iteration = 0; iteration < repetitions; iteration++) {
      Cycle result;
      if (mode.endsWith("-worker")) {
        AtomicReference<Cycle> completed = new AtomicReference<>();
        AtomicReference<Throwable> failed = new AtomicReference<>();
        int cycleIteration = iteration;
        Thread worker =
            Thread.ofPlatform()
                .unstarted(
                    () -> {
                      try {
                        completed.set(cycle(mode, cycleIteration));
                      } catch (Throwable failure) {
                        failed.set(failure);
                      }
                    });
        // Only scalar observations leave the worker; no native handles cross threads.
        worker.start();
        worker.join();
        if (failed.get() != null) {
          throw new IllegalStateException("Compile-memory worker failed", failed.get());
        }
        result = completed.get();
        result.samples()[2] = sample(result.samples()[0].active() + SLACK);
      } else {
        result = cycle(mode, iteration);
      }
      Sample closed = result.samples()[2];
      if (closed.active() > anchor.active() + SLACK
          || closed.cached() > anchor.cached() + 32L * 1024 * 1024
          || closed.rss() > anchor.rss() + 128L * 1024 * 1024) {
        throw new IllegalStateException("Compile-memory finite envelope exceeded");
      }
      for (int step = 0; step < result.samples().length; step++) {
        System.out.println(
            "PHASE91_MEMORY_OBS "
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

  private static Cycle cycle(String mode, int iteration) throws InterruptedException {
    boolean compile = !mode.contains("-eager-");
    Sample[] samples = new Sample[3];
    samples[0] = sample(Long.MAX_VALUE);
    int traces;
    long callback;
    try (MLXScope captured = new MLXScope()) {
      float weight = iteration + 1;
      MLXArray weights = MLX.full(captured, new int[] {WIDTH, WIDTH}, weight, DType.FLOAT32);
      MLX.eval(weights);
      try (Phase91CompileProbe.Trace trace = new Phase91CompileProbe.Trace(weights, 7, compile)) {
        if (trace.calls() != 0) {
          throw new IllegalStateException("Compilation invoked the callback eagerly");
        }
        for (int call = 0; call < CALLS; call++) {
          int batch = mode.endsWith("-signatures") ? call + 1 : 1;
          exact(trace, batch, call + 1, weight);
        }
        // The oldest signature must still hit after all newer signatures were traced.
        exact(trace, 1, 23, weight);
        if (compile) {
          // Only a compiled cache hit may outlive the Java weight handle.
          captured.close();
        }
        exact(trace, 1, 29, weight);
        traces = trace.calls();
        callback = trace.callbackThread();
        int expected = compile ? (mode.endsWith("-signatures") ? CALLS : 1) : CALLS + 2;
        if (traces != expected || callback != Thread.currentThread().threadId()) {
          throw new IllegalStateException("Unexpected compile-memory callbacks");
        }
        samples[1] = sample(Long.MAX_VALUE);
        if (samples[1].active() < samples[0].active() + (long) WIDTH * WIDTH * Float.BYTES) {
          throw new IllegalStateException("Captured weight retention witness missing");
        }
        trace.close();
        trace.close();
      }
    }
    samples[2] = sample(samples[0].active() + SLACK);
    return new Cycle(Thread.currentThread().threadId(), callback, traces, samples);
  }

  private static void exact(Phase91CompileProbe.Trace trace, int batch, float value, float weight) {
    try (MLXScope scope = new MLXScope()) {
      MLXArray input = MLX.full(scope, new int[] {batch, WIDTH}, value, DType.FLOAT32);
      MLXArray result = trace.applyArray(scope, input);
      if (!Arrays.equals(result.shape(), new int[] {batch, WIDTH})
          || result.dtype() != DType.FLOAT32) {
        throw new IllegalStateException("Compiled matrix shape/dtype mismatch");
      }
      float[] actual = result.toFloatArray();
      if (actual.length != batch * WIDTH) {
        throw new IllegalStateException("Compiled matrix length mismatch");
      }
      for (float element : actual) {
        if (element != WIDTH * value * weight + 7) {
          throw new IllegalStateException("Compiled matrix value mismatch");
        }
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
        return new Sample(
            active,
            MLXMemory.cachedBytes(),
            MLXMemory.peakBytes(),
            rss(),
            heap.getUsed(),
            heap.getCommitted());
      }
      Thread.sleep(1);
    } while (System.nanoTime() < deadline);
    throw new IllegalStateException("Native active memory did not settle below " + ceiling);
  }

  private static long rss() throws InterruptedException {
    try {
      Process reader =
          new ProcessBuilder(
                  "/bin/ps", "-o", "rss=", "-p", Long.toString(ProcessHandle.current().pid()))
              .redirectErrorStream(true)
              .start();
      try {
        if (!reader.waitFor(1, TimeUnit.SECONDS) || reader.exitValue() != 0) {
          throw new IllegalStateException("Process RSS observation failed");
        }
        return Long.parseLong(
                new String(reader.getInputStream().readAllBytes(), StandardCharsets.US_ASCII)
                    .trim())
            * 1024;
      } finally {
        reader.destroyForcibly();
      }
    } catch (IOException failure) {
      throw new IllegalStateException("Process RSS observation failed", failure);
    }
  }
}
