package se.alipsa.jmlx.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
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

  static void modes(String mode, int repetitions) {
    int initial =
        switch (mode) {
          case "compile-mode-disabled" -> mlx_h.MLX_COMPILE_MODE_DISABLED();
          case "compile-mode-no-simplify" -> mlx_h.MLX_COMPILE_MODE_NO_SIMPLIFY();
          case "compile-mode-no-fuse" -> mlx_h.MLX_COMPILE_MODE_NO_FUSE();
          case "compile-mode-enabled" -> mlx_h.MLX_COMPILE_MODE_ENABLED();
          default -> throw new IllegalArgumentException("Unknown compile mode case: " + mode);
        };
    int disabled = mlx_h.MLX_COMPILE_MODE_DISABLED();
    int enabled = mlx_h.MLX_COMPILE_MODE_ENABLED();
    int[] modes = {
      initial,
      disabled,
      enabled,
      mlx_h.MLX_COMPILE_MODE_NO_SIMPLIFY(),
      mlx_h.MLX_COMPILE_MODE_NO_FUSE(),
      enabled,
      initial,
      enabled,
      disabled,
      enabled
    };
    int[] expected =
        initial == disabled
            ? new int[] {2, 4, 6, 8, 10, 12, 2, 14, 1, 2}
            : new int[] {1, 1, 1, 2, 2, 3, 1, 3, 1, 2};
    Throwable primary = null;
    try {
      for (int iteration = 0; iteration < repetitions; iteration++) {
        int[] counts = new int[modes.length];
        long[] threads = new long[modes.length];
        setMode(initial);
        try (MLXScope scope = new MLXScope();
            Trace original = new Trace(false, false, false, false, 3)) {
          if (original.calls != 0) {
            throw new IllegalStateException("Compilation invoked the callback eagerly");
          }
          for (int step = 0; step < modes.length; step++) {
            if (step == 1) {
              NativeOps.checked("probe disable compile", mlx_h::mlx_disable_compile);
            } else if (step == 2) {
              NativeOps.checked("probe enable compile", mlx_h::mlx_enable_compile);
            } else if (step > 0 && step < 8) {
              setMode(modes[step]);
            }
            boolean fresh = step == 6 || step >= 8;
            // At steps 8/9, switch modes between wrapper creation and its first application.
            if (step >= 8) {
              setMode(step == 8 ? enabled : disabled);
            }
            try (Trace freshTrace = fresh ? new Trace(false, false, false, false, 7) : null) {
              Trace selected = fresh ? freshTrace : original;
              if (fresh && selected.calls != 0) {
                throw new IllegalStateException("Compilation invoked the callback eagerly");
              }
              if (fresh && step >= 8) {
                setMode(modes[step]);
              }
              int size = step == 3 || step == 4 ? 8 : step == 5 ? 16 : 4;
              modePair(selected, size, iteration, fresh ? 7 : 3);
              counts[step] = selected.calls;
              threads[step] = selected.callbackThread;
              if (counts[step] != expected[step]
                  || threads[step] != Thread.currentThread().threadId()) {
                throw new IllegalStateException("Unexpected compile mode trace at step " + step);
              }
              if (fresh) {
                selected.close();
                selected.close();
              }
            }
          }
        }
        // Print only after every exact result, callback and explicit release has passed.
        for (int step = 0; step < modes.length; step++) {
          System.out.println(
              "PHASE91_MODE_OBS "
                  + iteration
                  + " "
                  + step
                  + " "
                  + modes[step]
                  + " "
                  + Thread.currentThread().threadId()
                  + " "
                  + threads[step]
                  + " "
                  + counts[step]);
        }
      }
    } catch (RuntimeException | Error failure) {
      primary = failure;
      throw failure;
    } finally {
      try {
        NativeOps.checked("probe restore compile", mlx_h::mlx_enable_compile);
      } catch (RuntimeException | Error cleanup) {
        if (primary != null) {
          primary.addSuppressed(cleanup);
        } else {
          throw cleanup;
        }
      }
    }
  }

  private static void setMode(int mode) {
    NativeOps.checked("probe set compile mode", () -> mlx_h.mlx_set_compile_mode(mode));
  }

  private static void modePair(Trace trace, int size, int iteration, float bias) {
    for (int call = 0; call < 2; call++) {
      try (MLXScope inputs = new MLXScope()) {
        float[] values = new float[size];
        for (int i = 0; i < size; i++) {
          values[i] = (iteration + call + i) % 16;
        }
        MLXArray input = MLX.array(inputs, values, new int[] {size});
        exactSpecialization(trace.applyArray(inputs, input), input, bias);
      }
    }
  }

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

  static void specialize(String mode, int repetitions) {
    boolean shapeless = mode.equals("compile-shapeless");
    int[] expectedCounts =
        shapeless
            ? new int[] {1, 1, 1, 1, 1, 2, 2, 3, 3, 3}
            : new int[] {1, 1, 2, 3, 3, 4, 5, 6, 6, 6};
    for (int iteration = 0; iteration < repetitions; iteration++) {
      int[] counts = new int[expectedCounts.length];
      long[] callbackThreads = new long[expectedCounts.length];
      try (MLXScope scope = new MLXScope();
          Trace trace = new Trace(false, false, false, shapeless, 3)) {
        if (trace.calls != 0) {
          throw new IllegalStateException("Compilation invoked the callback eagerly");
        }
        for (int step = 0; step < counts.length; step++) {
          try (MLXScope call = new MLXScope()) {
            MLXArray input = specializationInput(call, step, iteration);
            exactSpecialization(trace.applyArray(call, input), input, 3);
          }
          counts[step] = trace.calls;
          callbackThreads[step] = trace.callbackThread;
          if (callbackThreads[step] != Thread.currentThread().threadId()) {
            throw new IllegalStateException("Specialization callback left owner thread");
          }
          if (counts[step] != expectedCounts[step]) {
            throw new IllegalStateException(
                "Unexpected specialization count at step "
                    + step
                    + ": "
                    + counts[step]
                    + ", expected "
                    + expectedCounts[step]);
          }
        }
        // Independent source callable with a different immutable captured scalar.
        try (Trace alternate = new Trace(false, false, false, shapeless, 7)) {
          MLXArray input = specializationInput(scope, 0, iteration);
          exactSpecialization(alternate.applyArray(scope, input), input, 7);
          if (alternate.calls != 1
              || alternate.callbackThread != callbackThreads[callbackThreads.length - 1]) {
            throw new IllegalStateException("Unexpected captured-constant trace or thread");
          }
          // Revisit the original signature to detect captured constants crossing wrappers.
          exactSpecialization(trace.applyArray(scope, input), input, 3);
          if (trace.calls != expectedCounts[expectedCounts.length - 1]) {
            throw new IllegalStateException("Captured-constant follow-up retraced");
          }
        }
      }
      for (int step = 0; step < counts.length; step++) {
        System.out.println(
            "PHASE91_SPECIALIZATION_OBS "
                + iteration
                + " "
                + step
                + " "
                + Thread.currentThread().threadId()
                + " "
                + callbackThreads[step]
                + " "
                + counts[step]);
      }
    }
  }

  private static MLXArray specializationInput(MLXScope scope, int step, int iteration) {
    int[] shape =
        switch (step) {
          case 2, 4, 6, 8 -> new int[] {8, 8};
          case 3 -> new int[] {32, 8};
          case 7 -> new int[] {8};
          default -> new int[] {1, 8};
        };
    int size = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
    // Small exact integers remain exactly representable even after FLOAT16 arithmetic.
    float[] values = new float[step == 9 ? size * 2 : size];
    for (int i = 0; i < values.length; i++) {
      values[i] = (iteration + step + i) % 16;
    }
    MLXArray input = MLX.array(scope, values, step == 9 ? new int[] {1, 16} : shape);
    if (step == 5 || step == 6) {
      input = MLX.astype(input, DType.FLOAT16);
    } else if (step == 8) {
      input = MLXShape.transpose(input);
    } else if (step == 9) {
      input = MLXShape.slice(input, new int[] {0, 0}, new int[] {1, 16}, new int[] {1, 2});
    }
    MLX.eval(input);
    if (step == 8 || step == 9) {
      NativeLoader.clearLastNativeError();
      MemorySegment strides = mlx_h.mlx_array_strides(input.handle());
      if (strides.address() == 0) {
        throw NativeOps.nativeFailure("probe input strides");
      }
      // This probe runs on macOS ARM64, where size_t is an unsigned 64-bit integer.
      long[] actual =
          strides.reinterpret((long) input.ndim() * Long.BYTES).toArray(ValueLayout.JAVA_LONG);
      long[] expected = step == 8 ? new long[] {1, 8} : new long[] {16, 2};
      if (!Arrays.equals(actual, expected)) {
        throw new IllegalStateException(
            "Unexpected materialized strides at step " + step + ": " + Arrays.toString(actual));
      }
    }
    return input;
  }

  private static void exactSpecialization(MLXArray result, MLXArray input, float bias) {
    if (!Arrays.equals(result.shape(), input.shape()) || result.dtype() != input.dtype()) {
      throw new IllegalStateException("Compiled specialization shape/dtype mismatch");
    }
    float[] expected = input.toFloatArray();
    float[] actual = result.toFloatArray();
    if (actual.length != expected.length) {
      throw new IllegalStateException("Compiled specialization length mismatch");
    }
    for (int i = 0; i < actual.length; i++) {
      if (actual[i] != 2 * expected[i] + bias) {
        throw new IllegalStateException("Compiled specialization value mismatch at " + i);
      }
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
  static final class Trace implements AutoCloseable {
    private final Arena arena = Arena.ofConfined();
    private final Thread owner = Thread.currentThread();
    private final boolean binary;
    private final boolean throwing;
    private final boolean invalid;
    private final float bias;
    private final MLXArray weights;
    private MemorySegment source;
    private MemorySegment compiled;
    private int calls;
    private long callbackThread;
    private RuntimeException escaped;
    private boolean closed;

    Trace(boolean binary, boolean throwing, boolean invalid) {
      this(binary, throwing, invalid, false, 0);
    }

    Trace(boolean binary, boolean throwing, boolean invalid, boolean shapeless, float bias) {
      this(binary, throwing, invalid, shapeless, bias, null, true);
    }

    Trace(MLXArray weights, float bias, boolean compile) {
      this(false, false, false, false, bias, weights, compile);
    }

    private Trace(
        boolean binary,
        boolean throwing,
        boolean invalid,
        boolean shapeless,
        float bias,
        MLXArray weights,
        boolean compile) {
      this.bias = bias;
      this.weights = weights;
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
        if (!compile) {
          // Eager control: retain the source closure directly and never call mlx_compile.
          compiled = source;
          source = null;
          return;
        }
        compiled = mlx_h.mlx_closure_new(arena);
        // mlx_closure_new intentionally returns an empty placeholder; compile fills its ctx.
        NativeOps.checked("probe compile", () -> mlx_h.mlx_compile(compiled, source, shapeless));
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

    MLXArray weights() {
      return weights;
    }

    int calls() {
      return calls;
    }

    long callbackThread() {
      return callbackThread;
    }

    private int invoke(MemorySegment output, MemorySegment input) {
      try {
        callbackThread = Thread.currentThread().threadId();
        if (Thread.currentThread() != owner) {
          throw new IllegalStateException("Callback left the owner thread");
        }
        calls++;
        try (MLXScope traced = weights == null ? new MLXScope() : weights.scope().newChild();
            Arena temporary = Arena.ofConfined()) {
          MLXArray left = unpack(input, 0, traced);
          // Allocate an intermediate before injected failures, exercising scope cleanup.
          MLXArray value = weights == null ? MLXOps.add(left, left) : MLXOps.matmul(left, weights);
          if (bias != 0) {
            value = MLXOps.add(value, MLX.full(traced, new int[] {}, bias, left.dtype()));
          }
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
      return applyArrays(target, left, right);
    }

    MLXArray applyArray(MLXScope target, MLXArray left) {
      return applyArrays(target, left, null);
    }

    private MLXArray applyArrays(MLXScope target, MLXArray left, MLXArray right) {
      if (closed || Thread.currentThread() != owner) {
        throw new IllegalStateException("Closed or foreign-thread trace");
      }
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
