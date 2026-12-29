package se.alipsa.jmlx.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.lang.ref.WeakReference;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import se.alipsa.jmlx.ffi.NativeLoader;
import se.alipsa.jmlx.ffi.mlx_closure_;
import se.alipsa.jmlx.ffi.mlx_closure_new_func$fun;
import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.memory.MLXScope;

/** Bounded probe only: compiled-closure cleanup, never a production lifecycle API. */
final class Phase91CompileCleanupProbe {
  private static final Cleaner CLEANER = Cleaner.create();
  private static final long WAIT_NANOS = TimeUnit.SECONDS.toNanos(20);

  private Phase91CompileCleanupProbe() {}

  static void run(String mode, int repetitions) throws InterruptedException {
    long deadline = System.nanoTime() + WAIT_NANOS;
    for (int iteration = 0; iteration < repetitions; iteration++) {
      boolean partial = mode.equals("compile-cleanup-partial");
      boolean explicit = mode.equals("compile-cleanup-explicit");
      boolean traced = !mode.equals("compile-cleanup-untraced");
      Witness[] observations = new Witness[partial ? 6 : 1];
      try (MLXScope scope = new MLXScope()) {
        if (partial) {
          for (int stage = 1; stage <= 6; stage++) {
            Witness witness = new Witness();
            RuntimeException sentinel =
                new IllegalStateException("construction checkpoint " + stage);
            boolean failed = false;
            try (Trace ignored = new Trace(witness, stage, sentinel)) {
              // Successful construction must be reported outside the catch below.
            } catch (RuntimeException failure) {
              if (failure != sentinel || failure.getSuppressed().length != 0) {
                throw new IllegalStateException(
                    "Construction failure identity/cleanup lost", failure);
              }
              failed = true;
            }
            if (!failed) {
              throw new IllegalStateException("Expected construction failure at " + stage);
            }
            witness.verify(stage, 0, false);
            observations[stage - 1] = witness;
          }
        } else if (explicit) {
          Witness witness = new Witness();
          try (Trace trace = new Trace(witness, 0, null)) {
            exact(trace.apply(scope, iteration + 2), 2 * (iteration + 2));
            final MLXArray pending = trace.apply(scope, iteration + 1);
            trace.close();
            trace.close();
            witness.verify(0, 1, false);
            exact(pending, 2 * (iteration + 1));
          }
          observations[0] = witness;
        } else {
          Abandoned abandoned = abandon(scope, iteration + 1, traced);
          long start = System.nanoTime();
          while (!abandoned.witness.completed.await(0, TimeUnit.NANOSECONDS)
              || abandoned.wrapper.get() != null
              || abandoned.upcall.get() != null) {
            if (System.nanoTime() >= deadline) {
              throw new IllegalStateException("Compile Cleaner/collection deadline exceeded");
            }
            // No owner-thread MLX calls until cleanup and both weak-reference checks complete.
            System.gc();
            Thread.sleep(10);
            abandoned.witness.polls++;
          }
          Witness witness = abandoned.witness;
          witness.elapsed = System.nanoTime() - start;
          witness.gcVerified = true;
          witness.verify(0, traced ? 1 : 0, true);
          if (traced) {
            exact(abandoned.pending, 2 * (iteration + 1));
          }
          observations[0] = witness;
        }
        // Independent source callable, traced only after cleanup has completed.
        Witness freshWitness = new Witness();
        try (Trace fresh = new Trace(freshWitness, 0, null)) {
          exact(fresh.apply(scope, 3), 6);
          exact(fresh.apply(scope, 5), 10);
        }
        freshWitness.verify(0, 1, false);
      }
      for (int index = 0; index < observations.length; index++) {
        Witness witness = observations[index];
        System.out.println(
            "PHASE91_CLEANUP_OBS "
                + iteration
                + " "
                + (partial ? index + 1 : 0)
                + " "
                + witness.owner
                + " "
                + witness.cleanupThread
                + " "
                + witness.callbacks
                + " "
                + witness.sourceFrees
                + " "
                + witness.compiledFrees
                + " "
                + witness.arenaCloses
                + " "
                + witness.cleanupRuns
                + " "
                + (witness.gcVerified ? 1 : 0)
                + " "
                + witness.polls
                + " "
                + witness.elapsed);
      }
    }
  }

  private static Abandoned abandon(MLXScope scope, float value, boolean traced) {
    Witness witness = new Witness();
    Trace trace = new Trace(witness, 0, null);
    if (traced) {
      exact(trace.apply(scope, value + 1), 2 * (value + 1));
    }
    MLXArray pending = traced ? trace.apply(scope, value) : null;
    return new Abandoned(
        new WeakReference<>(trace), new WeakReference<>(trace.upcall), witness, pending);
  }

  private record Abandoned(
      WeakReference<Trace> wrapper,
      WeakReference<Upcall> upcall,
      Witness witness,
      MLXArray pending) {}

  private static void exact(MLXArray result, float expected) {
    float[] values = result.toFloatArray();
    if (values.length != 4) {
      throw new IllegalStateException("Wrong cleanup follow-up length");
    }
    for (float value : values) {
      if (value != expected) {
        throw new IllegalStateException("Wrong cleanup follow-up value");
      }
    }
  }

  private static final class Witness {
    private final long owner = Thread.currentThread().threadId();
    private final CountDownLatch completed = new CountDownLatch(1);
    private int callbacks;
    private long callbackThread;
    private long cleanupThread;
    private int sourceFrees;
    private int compiledFrees;
    private int arenaCloses;
    private int cleanupRuns;
    private String order = "";
    private Throwable failure;
    private boolean gcVerified;
    private int polls;
    private long elapsed;

    void verify(int stage, int expectedCallbacks, boolean cleaner) throws InterruptedException {
      int expectedSource = stage == 1 || stage == 2 ? 0 : 1;
      int expectedCompiled = stage >= 1 && stage <= 3 ? 0 : 1;
      String expectedOrder =
          (expectedCompiled == 1 ? "c" : "") + (expectedSource == 1 ? "s" : "") + "a";
      if (!completed.await(0, TimeUnit.NANOSECONDS)
          || failure != null
          || cleanupThread <= 0
          || cleanupRuns != 1
          || sourceFrees != expectedSource
          || compiledFrees != expectedCompiled
          || arenaCloses != 1
          || !order.equals(expectedOrder)
          || callbacks != expectedCallbacks
          || (callbacks > 0 && callbackThread != owner)
          || (cleaner ? cleanupThread == owner : cleanupThread != owner)) {
        throw new IllegalStateException(
            "Compile cleanup witness mismatch at stage " + stage, failure);
      }
    }
  }

  /** No reference path from the cleanup action or upcall target back to Trace. */
  private static final class Holder implements Runnable {
    private final Arena arena = Arena.ofShared();
    private final Witness witness;
    private MemorySegment source;
    private MemorySegment compiled;
    private volatile boolean closed;

    Holder(Witness witness) {
      this.witness = witness;
    }

    private void recordFailure(Throwable failure) {
      if (witness.failure == null) {
        witness.failure = failure;
      } else if (witness.failure != failure) {
        witness.failure.addSuppressed(failure);
      }
    }

    @Override
    public synchronized void run() {
      if (closed) {
        return;
      }
      closed = true;
      witness.cleanupRuns++;
      witness.cleanupThread = Thread.currentThread().threadId();
      try {
        if (compiled != null) {
          MemorySegment owned = compiled;
          compiled = null;
          try {
            NativeOps.checked("probe cleanup compiled", () -> mlx_h.mlx_closure_free(owned));
            witness.compiledFrees++;
            witness.order += "c";
          } catch (Throwable failure) {
            recordFailure(failure);
          }
        }
        if (source != null) {
          MemorySegment owned = source;
          source = null;
          try {
            NativeOps.checked("probe cleanup source", () -> mlx_h.mlx_closure_free(owned));
            witness.sourceFrees++;
            witness.order += "s";
          } catch (Throwable failure) {
            recordFailure(failure);
          }
        }
        try {
          arena.close();
          witness.arenaCloses++;
          witness.order += "a";
        } catch (Throwable failure) {
          recordFailure(failure);
        }
      } finally {
        witness.completed.countDown();
      }
    }
  }

  private static final class Upcall {
    private final Witness witness;
    private RuntimeException escaped;

    Upcall(Witness witness) {
      this.witness = witness;
    }

    int invoke(MemorySegment output, MemorySegment input) {
      try {
        witness.callbackThread = Thread.currentThread().threadId();
        if (witness.callbackThread != witness.owner) {
          throw new IllegalStateException("Cleanup trace callback left owner thread");
        }
        witness.callbacks++;
        try (MLXScope scope = new MLXScope();
            Arena temporary = Arena.ofConfined()) {
          MLXArray left = unpack(input, scope);
          MLXArray result = MLXOps.add(left, left);
          MemorySegment handles =
              NativeOps.copyHandlesInto(new MemorySegment[] {result.handle()}, temporary);
          NativeOps.checked(
              "probe cleanup output", () -> mlx_h.mlx_vector_array_set_data(output, handles, 1));
        }
        return 0;
      } catch (Throwable failure) {
        escaped =
            failure instanceof RuntimeException runtime
                ? runtime
                : new IllegalStateException(failure);
        return 1;
      }
    }
  }

  private static final class Trace implements AutoCloseable {
    private final Thread owner = Thread.currentThread();
    private final Upcall upcall;
    private final Holder holder;
    private Cleaner.Cleanable cleanable;

    Trace(Witness witness, int fault, RuntimeException sentinel) {
      upcall = new Upcall(witness);
      holder = new Holder(witness);
      try {
        checkpoint(fault, 1, sentinel);
        MemorySegment stub = mlx_closure_new_func$fun.allocate(upcall::invoke, holder.arena);
        checkpoint(fault, 2, sentinel);
        NativeLoader.clearLastNativeError();
        holder.source = mlx_h.mlx_closure_new_func(holder.arena, stub);
        if (mlx_closure_.ctx(holder.source).address() == 0) {
          throw NativeOps.nativeFailure("probe cleanup source");
        }
        checkpoint(fault, 3, sentinel);
        holder.compiled = mlx_h.mlx_closure_new(holder.arena);
        checkpoint(fault, 4, sentinel);
        NativeOps.checked(
            "probe cleanup compile",
            () -> mlx_h.mlx_compile(holder.compiled, holder.source, false));
        if (mlx_closure_.ctx(holder.compiled).address() == 0) {
          throw new IllegalStateException("Cleanup compile returned empty closure");
        }
        checkpoint(fault, 5, sentinel);
        cleanable = CLEANER.register(this, holder);
        checkpoint(fault, 6, sentinel);
      } catch (Throwable failure) {
        if (cleanable != null) {
          cleanable.clean();
        }
        holder.run();
        if (witness.failure != null) {
          failure.addSuppressed(witness.failure);
        }
        throw failure;
      } finally {
        Reference.reachabilityFence(this);
      }
    }

    private static void checkpoint(int requested, int stage, RuntimeException sentinel) {
      if (requested == stage) {
        throw sentinel;
      }
    }

    MLXArray apply(MLXScope target, float value) {
      ensureOpen();
      upcall.escaped = null;
      MLXArray input = MLX.array(target, new float[] {value, value, value, value}, new int[] {4});
      try (Arena temporary = Arena.ofConfined()) {
        MemorySegment inputs = MLX.newVectorArray(new MemorySegment[] {input.handle()}, temporary);
        try {
          MemorySegment outputs = mlx_h.mlx_vector_array_new(temporary);
          try {
            NativeOps.checked(
                "probe cleanup apply",
                () -> mlx_h.mlx_closure_apply(outputs, holder.compiled, inputs));
            if (mlx_h.mlx_vector_array_size(outputs) != 1) {
              throw new IllegalStateException("Wrong cleanup output count");
            }
            return unpack(outputs, target);
          } catch (MLXException failure) {
            if (upcall.escaped != null) {
              upcall.escaped.addSuppressed(failure);
              throw upcall.escaped;
            }
            throw failure;
          } finally {
            mlx_h.mlx_vector_array_free(outputs);
          }
        } finally {
          mlx_h.mlx_vector_array_free(inputs);
        }
      } finally {
        Reference.reachabilityFence(this);
      }
    }

    private void ensureOpen() {
      if (holder.closed || Thread.currentThread() != owner) {
        throw new IllegalStateException("Closed or foreign-thread cleanup trace");
      }
    }

    @Override
    public void close() {
      if (Thread.currentThread() != owner) {
        throw new IllegalStateException("Foreign-thread cleanup trace close");
      }
      try {
        cleanable.clean();
        if (holder.witness.failure != null) {
          throw new IllegalStateException("Compile cleanup failed", holder.witness.failure);
        }
      } finally {
        Reference.reachabilityFence(this);
      }
    }
  }

  private static MLXArray unpack(MemorySegment vector, MLXScope target) {
    MemorySegment handle = mlx_h.mlx_array_new(target);
    MLXArray result = new MLXArray(target, handle);
    NativeOps.checked("probe cleanup unpack", () -> mlx_h.mlx_vector_array_get(handle, vector, 0));
    return result;
  }
}
