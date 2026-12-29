package se.alipsa.jmlx.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.util.Arrays;
import se.alipsa.jmlx.ffi.NativeLoader;
import se.alipsa.jmlx.ffi.mlx_closure_;
import se.alipsa.jmlx.ffi.mlx_closure_new_func$fun;
import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.memory.MLXScope;

/** Probe-only shaped compilation; invoked by the bounded WP1 launcher, never by ordinary tests. */
final class Phase91CompileProbe {
  private Phase91CompileProbe() {}

  static void run(String mode, int repetitions) {
    for (int i = 0; i < repetitions; i++) {
      boolean binary = mode.equals("compile-binary");
      boolean throwing = mode.equals("compile-throw");
      boolean invalid = mode.equals("compile-invalid");
      int callbacks;
      long callbackThread;
      int failures = 0;
      try (MLXScope scope = new MLXScope();
          Trace trace = new Trace(binary, throwing, invalid)) {
        if (trace.calls != 0) {
          throw new IllegalStateException("Compilation invoked the callback eagerly");
        }
        if (throwing || invalid) {
          boolean failed = false;
          try {
            trace.apply(scope, 2);
          } catch (RuntimeException failure) {
            Class<?> expectedType =
                throwing ? IllegalStateException.class : IllegalArgumentException.class;
            String expectedMessage =
                throwing ? "probe callback sentinel" : "probe callback returned null";
            if (failure != trace.escaped
                || failure.getClass() != expectedType
                || !expectedMessage.equals(failure.getMessage())
                || failure.getSuppressed().length != 1
                || !(failure.getSuppressed()[0] instanceof MLXException)) {
              throw new IllegalStateException(
                  "Callback failure identity/native cause lost", failure);
            }
            failed = true;
            failures++;
          }
          if (!failed) {
            throw new IllegalStateException("Expected callback failure");
          }
        } else {
          exact(trace.apply(scope, 2), binary ? 5 : 4);
          final MLXArray pending = trace.apply(scope, 4);
          if (trace.calls != 1) {
            throw new IllegalStateException("Same-shaped second call retraced");
          }
          // Keep the unevaluated output alive past compiled/source closure and stub cleanup.
          trace.close();
          trace.close();
          exact(pending, binary ? 9 : 8);
        }
        callbacks = trace.calls;
        callbackThread = trace.callbackThread;
        if (callbacks != 1 || callbackThread != Thread.currentThread().threadId()) {
          throw new IllegalStateException("Unexpected trace count or callback thread");
        }
      }
      // Independent compiled request after every closed or failed trace.
      try (MLXScope scope = new MLXScope();
          Trace fresh = new Trace(false, false, false)) {
        exact(fresh.apply(scope, 3), 6);
        if (fresh.calls != 1 || fresh.callbackThread != Thread.currentThread().threadId()) {
          throw new IllegalStateException("Unexpected fresh trace count or callback thread");
        }
      }
      System.out.println(
          "PHASE91_COMPILE_OBS "
              + i
              + " "
              + Thread.currentThread().threadId()
              + " "
              + callbackThread
              + " "
              + callbacks
              + " "
              + failures);
    }
  }

  private static void exact(MLXArray result, float expected) {
    float[] actual = result.toFloatArray();
    if (actual.length != 4) {
      throw new IllegalStateException("Wrong compiled result length");
    }
    for (float value : actual) {
      if (value != expected) {
        throw new IllegalStateException("Wrong compiled result: " + Arrays.toString(actual));
      }
    }
  }

  /** Explicit-close experiment only; this deliberately supplies no production lifecycle API. */
  private static final class Trace implements AutoCloseable {
    private final Arena arena = Arena.ofConfined();
    private final Thread owner = Thread.currentThread();
    private final boolean binary;
    private final boolean throwing;
    private final boolean invalid;
    private MemorySegment source;
    private MemorySegment compiled;
    private int calls;
    private long callbackThread;
    private RuntimeException escaped;
    private boolean closed;

    Trace(boolean binary, boolean throwing, boolean invalid) {
      this.binary = binary;
      this.throwing = throwing;
      this.invalid = invalid;
      try {
        MemorySegment stub = mlx_closure_new_func$fun.allocate(this::invoke, arena);
        NativeLoader.clearLastNativeError();
        source = mlx_h.mlx_closure_new_func(arena, stub);
        if (mlx_closure_.ctx(source).address() == 0) {
          throw NativeOps.nativeFailure("probe source closure");
        }
        compiled = mlx_h.mlx_closure_new(arena);
        // mlx_closure_new intentionally returns an empty placeholder; compile fills its ctx.
        NativeOps.checked("probe compile", () -> mlx_h.mlx_compile(compiled, source, false));
        if (mlx_closure_.ctx(compiled).address() == 0) {
          throw new IllegalStateException("Successful compile returned an empty closure");
        }
        // The compiled std::function must retain the source callable after its C handle is freed.
        MemorySegment releasedSource = source;
        source = null;
        NativeOps.checked("probe source free", () -> mlx_h.mlx_closure_free(releasedSource));
      } catch (Throwable failure) {
        try {
          close();
        } catch (Throwable cleanup) {
          failure.addSuppressed(cleanup);
        }
        throw failure;
      }
    }

    private int invoke(MemorySegment output, MemorySegment input) {
      try {
        callbackThread = Thread.currentThread().threadId();
        if (Thread.currentThread() != owner) {
          throw new IllegalStateException("Callback left the owner thread");
        }
        calls++;
        try (MLXScope traced = new MLXScope();
            Arena temporary = Arena.ofConfined()) {
          MLXArray left = unpack(input, 0, traced);
          // Allocate an intermediate before injected failures, exercising scope cleanup.
          MLXArray value = MLXOps.add(left, left);
          if (throwing) {
            throw new IllegalStateException("probe callback sentinel");
          }
          // compile-invalid injects a Java validation error, not an invalid native output.
          MLXArray result =
              invalid ? null : binary ? MLXOps.add(left, unpack(input, 1, traced)) : value;
          if (result == null) {
            throw new IllegalArgumentException("probe callback returned null");
          }
          MemorySegment handles =
              NativeOps.copyHandlesInto(new MemorySegment[] {result.handle()}, temporary);
          NativeOps.checked(
              "probe trace output", () -> mlx_h.mlx_vector_array_set_data(output, handles, 1));
        }
        return 0;
      } catch (Throwable failure) {
        // No Throwable may cross the FFM upcall boundary, including Errors.
        escaped =
            failure instanceof RuntimeException runtime
                ? runtime
                : new IllegalStateException(failure);
        return 1;
      }
    }

    MLXArray apply(MLXScope target, float value) {
      if (closed || Thread.currentThread() != owner) {
        throw new IllegalStateException("Closed or foreign-thread trace");
      }
      MLXArray left = MLX.array(target, new float[] {value, value, value, value}, new int[] {4});
      MLXArray right =
          binary
              ? MLX.array(
                  target, new float[] {value + 1, value + 1, value + 1, value + 1}, new int[] {4})
              : null;
      try (Arena temporary = Arena.ofConfined()) {
        MemorySegment inputs =
            MLX.newVectorArray(
                binary
                    ? new MemorySegment[] {left.handle(), right.handle()}
                    : new MemorySegment[] {left.handle()},
                temporary);
        try {
          MemorySegment outputs = mlx_h.mlx_vector_array_new(temporary);
          try {
            escaped = null;
            NativeOps.checked(
                "probe compiled apply", () -> mlx_h.mlx_closure_apply(outputs, compiled, inputs));
            if (mlx_h.mlx_vector_array_size(outputs) != 1) {
              throw new IllegalStateException("Wrong compiled output count");
            }
            return unpack(outputs, 0, target);
          } catch (MLXException failure) {
            if (escaped != null) {
              escaped.addSuppressed(failure);
              throw escaped;
            }
            throw failure;
          } finally {
            mlx_h.mlx_vector_array_free(outputs);
          }
        } finally {
          mlx_h.mlx_vector_array_free(inputs);
          Reference.reachabilityFence(this);
        }
      }
    }

    private static MLXArray unpack(MemorySegment vector, int index, MLXScope target) {
      MemorySegment handle = mlx_h.mlx_array_new(target);
      MLXArray result = new MLXArray(target, handle);
      NativeOps.checked("probe unpack", () -> mlx_h.mlx_vector_array_get(handle, vector, index));
      return result;
    }

    @Override
    public void close() {
      if (closed) {
        return;
      }
      closed = true;
      try {
        if (compiled != null) {
          NativeOps.checked("probe compiled free", () -> mlx_h.mlx_closure_free(compiled));
        }
      } finally {
        try {
          if (source != null) {
            NativeOps.checked("probe source free", () -> mlx_h.mlx_closure_free(source));
          }
        } finally {
          arena.close();
        }
      }
    }
  }
}
