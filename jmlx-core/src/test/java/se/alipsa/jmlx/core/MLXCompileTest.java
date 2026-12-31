package se.alipsa.jmlx.core;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.Arena;
import java.lang.ref.Reference;
import java.lang.ref.WeakReference;
import java.lang.reflect.Field;
import java.util.Arrays;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import se.alipsa.jmlx.ffi.EnabledIfNativeAvailable;
import se.alipsa.jmlx.memory.MLXScope;

/** {@link MLXCompile}. */
@EnabledIfNativeAvailable
class MLXCompileTest {

  private static final Function<MLXArray[], MLXArray[]> DOUBLE =
      in -> new MLXArray[] {MLXOps.add(in[0], in[0])};

  private static final Function<MLXArray[], MLXArray[]> GATED =
      in -> new MLXArray[] {MLXOps.multiply(MLXOps.multiply(in[0], MLXOps.sigmoid(in[0])), in[1])};

  @Test
  void shapedTracesOncePerShape() {
    AtomicInteger traces = new AtomicInteger();
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn fn = MLXCompile.compile(counting(traces, DOUBLE), false)) {
      assertEquals(0, traces.get());
      assertDoubles(scope, fn, 4);
      assertDoubles(scope, fn, 4);
      assertEquals(1, traces.get());
      assertDoubles(scope, fn, 8);
      assertEquals(2, traces.get());
    }
  }

  @Test
  void shapelessDoesNotRetraceForANewSize() {
    AtomicInteger traces = new AtomicInteger();
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn fn = MLXCompile.compile(counting(traces, DOUBLE), true)) {
      assertDoubles(scope, fn, 4);
      assertDoubles(scope, fn, 8);
      assertEquals(1, traces.get());
    }
  }

  @Test
  void shapelessMatchesUncompiledOutputInDefaultPrecision() {
    assertShapelessMatchesUncompiled();
  }

  @Test
  @Tag("full-float32")
  void shapelessMatchesUncompiledOutputInFullPrecision() {
    assertShapelessMatchesUncompiled();
  }

  @Test
  void capturedArraysInputsFromAnotherScopeAndUnchangedOutputsWork() {
    try (MLXScope model = new MLXScope();
        MLXScope elsewhere = new MLXScope()) {
      MLXArray bias = MLX.array(model, new float[] {10, 20}, new int[] {2});
      try (MLXScope step = model.newChild();
          MLXCompile.Fn fn =
              MLXCompile.compile(in -> new MLXArray[] {MLXOps.add(in[0], bias), in[0]}, false)) {
        MLXArray input = MLX.array(elsewhere, new float[] {1, 2}, new int[] {2});
        MLXArray[] out = fn.apply(step, input);
        assertEquals(2, out.length);
        assertArrayEquals(new float[] {11, 22}, out[0].toFloatArray());
        assertArrayEquals(new float[] {1, 2}, out[1].toFloatArray());
        assertSame(step, out[0].scope());
        assertSame(step, out[1].scope());
      }
    }
  }

  @Test
  void noInputsAndNoOutputsAreAllowed() {
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn empty = MLXCompile.compile(in -> new MLXArray[0], false)) {
      assertEquals(0, empty.apply(scope).length);
    }
  }

  @Test
  void pendingOutputsSurviveClosingTheFunction() {
    try (MLXScope scope = new MLXScope()) {
      MLXCompile.Fn fn = MLXCompile.compile(DOUBLE, false);
      MLXArray out = fn.apply(scope, values(scope, 4))[0];
      fn.close();
      fn.close();
      assertArrayEquals(new float[] {0, 2, 4, 6}, out.toFloatArray());
      assertThrows(IllegalStateException.class, () -> fn.apply(scope, values(scope, 4)));
    }
  }

  @Test
  void bodyFailureIsRethrownUnchangedAndTheFunctionStaysUsable() {
    AtomicReference<RuntimeException> injected = new AtomicReference<>(new RuntimeException("x"));
    RuntimeException expected = injected.get();
    Function<MLXArray[], MLXArray[]> body =
        in -> {
          MLXArray[] out = DOUBLE.apply(in);
          RuntimeException failure = injected.getAndSet(null);
          if (failure != null) {
            throw failure;
          }
          return out;
        };
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn fn = MLXCompile.compile(body, false)) {
      RuntimeException thrown =
          assertThrows(RuntimeException.class, () -> fn.apply(scope, values(scope, 4)));
      assertSame(expected, thrown);
      assertTrue(thrown.getSuppressed()[0] instanceof MLXException);
      assertDoubles(scope, fn, 4);
    }
  }

  @Test
  void invalidBodyResultsAreRejected() {
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn nothing = MLXCompile.compile(in -> null, false);
        MLXCompile.Fn hole = MLXCompile.compile(in -> new MLXArray[] {null}, false)) {
      assertThrows(IllegalArgumentException.class, () -> nothing.apply(scope, values(scope, 2)));
      assertThrows(IllegalArgumentException.class, () -> hole.apply(scope, values(scope, 2)));
    }
  }

  @Test
  void borrowedInputsAreClosedAfterTheTrace() {
    AtomicReference<MLXArray> escaped = new AtomicReference<>();
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn fn =
            MLXCompile.compile(
                in -> {
                  escaped.set(in[0]);
                  return DOUBLE.apply(in);
                },
                false)) {
      assertDoubles(scope, fn, 4);
      assertThrows(IllegalStateException.class, () -> escaped.get().shape());
    }
  }

  @Test
  void reentrantApplyAndCloseAreRejected() {
    AtomicReference<MLXCompile.Fn> self = new AtomicReference<>();
    AtomicInteger rejected = new AtomicInteger();
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn fn =
            MLXCompile.compile(
                in -> {
                  assertThrows(IllegalStateException.class, () -> self.get().apply(scope, in));
                  assertThrows(IllegalStateException.class, () -> self.get().close());
                  rejected.incrementAndGet();
                  return DOUBLE.apply(in);
                },
                false)) {
      self.set(fn);
      assertDoubles(scope, fn, 4);
      assertEquals(1, rejected.get());
    }
  }

  @Test
  void invalidArgumentsFailBeforeTheBodyRuns() {
    AtomicInteger traces = new AtomicInteger();
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn fn = MLXCompile.compile(counting(traces, DOUBLE), false)) {
      MLXArray input = values(scope, 2);
      final MLXScope closedScope = scope.newChild();
      final MLXArray closed = values(closedScope, 2);
      closedScope.close();
      assertThrows(IllegalArgumentException.class, () -> fn.apply(null, input));
      assertThrows(IllegalArgumentException.class, () -> fn.apply(scope, (MLXArray[]) null));
      assertThrows(IllegalArgumentException.class, () -> fn.apply(scope, input, null));
      assertThrows(IllegalStateException.class, () -> fn.apply(scope, closed));
      assertThrows(IllegalStateException.class, () -> fn.apply(closedScope, input));
      assertThrows(IllegalArgumentException.class, () -> MLXCompile.compile(null, false));
      assertEquals(0, traces.get());
    }
  }

  @Test
  void compileOnAVirtualThreadIsRejected() throws InterruptedException {
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn warmup = MLXCompile.compile(DOUBLE, false)) {
      assertDoubles(scope, warmup, 2);
    }
    AtomicReference<Throwable> caught = new AtomicReference<>();
    Thread virtual =
        Thread.ofVirtual()
            .start(
                () -> {
                  try {
                    MLXCompile.compile(DOUBLE, false);
                  } catch (Throwable t) {
                    caught.set(t);
                  }
                });
    virtual.join();
    assertTrue(caught.get() instanceof IllegalStateException, String.valueOf(caught.get()));
  }

  @Test
  void anotherThreadCanNeitherApplyNorClose() throws InterruptedException {
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn fn = MLXCompile.compile(DOUBLE, false)) {
      AtomicInteger rejected = new AtomicInteger();
      Thread other =
          new Thread(
              () -> {
                try (MLXScope foreign = new MLXScope()) {
                  assertThrows(IllegalStateException.class, () -> fn.apply(foreign));
                  rejected.incrementAndGet();
                  assertThrows(IllegalStateException.class, fn::close);
                  rejected.incrementAndGet();
                }
              });
      other.start();
      other.join();
      assertEquals(2, rejected.get());
      assertDoubles(scope, fn, 4);
    }
  }

  @Test
  void repeatedCompileApplyCloseDoesNotAccumulateNativeMemory() {
    try (MLXScope model = new MLXScope()) {
      long baseline = 0;
      for (int i = 0; i < 60; i++) {
        try (MLXScope request = model.newChild()) {
          // Host data, not MLX.ones: that is a broadcast view of one value, with nothing to retain.
          MLXArray weight = MLX.array(request, new float[256 * 256], new int[] {256, 256});
          try (MLXCompile.Fn fn =
              MLXCompile.compile(in -> new MLXArray[] {MLXOps.add(in[0], weight)}, false)) {
            MLXArray input = MLX.ones(request, new int[] {256, 256}, DType.FLOAT32);
            MLX.eval(fn.apply(request, input)[0]);
          }
        }
        if (i == 9) {
          baseline = MLXMemory.activeBytes();
        }
      }
      // One retained 256x256 weight per iteration would be 256 KiB each, over 12 MiB in total.
      long growth = MLXMemory.activeBytes() - baseline;
      assertTrue(growth < 1 << 20, "active memory grew by " + growth);
    }
  }

  @Test
  void anAbandonedFunctionIsCollectable() throws InterruptedException {
    WeakReference<MLXCompile.Fn> abandoned = abandon();
    for (int i = 0; i < 500 && abandoned.get() != null; i++) {
      System.gc();
      Thread.sleep(10);
    }
    assertEquals(null, abandoned.get());
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn fn = MLXCompile.compile(DOUBLE, false)) {
      assertDoesNotThrow(() -> assertDoubles(scope, fn, 4));
    }
  }

  private static WeakReference<MLXCompile.Fn> abandon() {
    try (MLXScope scope = new MLXScope()) {
      MLXCompile.Fn fn = MLXCompile.compile(DOUBLE, false);
      assertDoubles(scope, fn, 4);
      return new WeakReference<>(fn);
    }
  }

  private record AbandonedFn(WeakReference<MLXCompile.Fn> fn, Arena arena) {}

  @Test
  @Timeout(value = 30, unit = TimeUnit.SECONDS)
  void cleanerBackstopClosesAnAbandonedFunction() throws Exception {
    AbandonedFn abandoned = abandonWithWeight(512);
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(20);
    while ((abandoned.fn().get() != null || !isArenaClosed(abandoned.arena()))
        && System.nanoTime() < deadline) {
      System.gc();
      Thread.sleep(50);
    }
    assertEquals(null, abandoned.fn().get(), "abandoned function was not collected");
    assertTrue(
        isArenaClosed(abandoned.arena()),
        "Holder.closeAll() did not run: the Cleaner left the function's arena open");
  }

  private static boolean isArenaClosed(Arena arena) {
    try {
      arena.allocate(1);
      return false;
    } catch (IllegalStateException closed) {
      return true;
    }
  }

  /**
   * Holding {@code arena} strongly in the test does not retain {@code fn} or {@code Holder} (both
   * point to it, never back), and only {@code Holder.closeAll()} closes it. Unlike a process-wide
   * {@code activeBytes} reading, whether this arena is closed cannot be changed by another test
   * class's Cleaners.
   */
  private static AbandonedFn abandonWithWeight(int n) throws Exception {
    try (MLXScope scope = new MLXScope()) {
      float[] host = new float[n * n];
      for (int i = 0; i < host.length; i++) {
        host[i] = i % 7;
      }
      MLXArray weight = MLX.array(scope, host, new int[] {n, n});
      MLXCompile.Fn fn =
          MLXCompile.compile(in -> new MLXArray[] {MLXOps.add(in[0], weight)}, false);
      MLXArray input = MLX.ones(scope, new int[] {n, n}, DType.FLOAT32);
      MLX.eval(fn.apply(scope, input)[0]);
      Field holderField = MLXCompile.Fn.class.getDeclaredField("holder");
      holderField.setAccessible(true);
      Object holder = holderField.get(fn);
      Field arenaField = holder.getClass().getDeclaredField("arena");
      arenaField.setAccessible(true);
      Arena arena = (Arena) arenaField.get(holder);
      assertFalse(isArenaClosed(arena), "arena closed while the function was still live");
      Reference.reachabilityFence(fn);
      return new AbandonedFn(new WeakReference<>(fn), arena);
    }
  }

  /** The two-input gated function over the ranks and dtypes the decoders use. */
  private static void assertShapelessMatchesUncompiled() {
    int[][] shapes = {{1, 8}, {2, 16}, {1, 1, 32}, {2, 3, 8}, {1, 4, 64}};
    try (MLXScope scope = new MLXScope();
        MLXCompile.Fn fn = MLXCompile.compile(GATED, true)) {
      for (DType dtype : new DType[] {DType.FLOAT32, DType.FLOAT16, DType.BFLOAT16}) {
        for (int[] shape : shapes) {
          MLXArray gate = MLX.astype(MLX.array(scope, data(shape), shape), dtype);
          MLXArray x = MLXOps.add(gate, MLX.full(scope, new int[] {}, 0.5f, dtype));
          assertGateMatches(scope, fn, dtype, gate, x);
        }

        // A transposed (strided, non-contiguous) input view.
        int[] storageShape = {8, 4};
        MLXArray transposedGate =
            MLX.astype(
                MLXShape.transpose(MLX.array(scope, data(storageShape), storageShape)), dtype);
        MLXArray transposedX =
            MLXOps.add(transposedGate, MLX.full(scope, new int[] {}, 0.25f, dtype));
        assertGateMatches(scope, fn, dtype, transposedGate, transposedX);

        // Shapeless trace cache keys on rank and dtype: replay one trace over different
        // broadcast patterns, including one whose output shape changes.
        assertGateMatches(scope, fn, dtype, view(scope, dtype, 2, 1), view(scope, dtype, 1, 3));
        assertGateMatches(scope, fn, dtype, view(scope, dtype, 2, 3), view(scope, dtype, 1, 3));
        assertGateMatches(scope, fn, dtype, view(scope, dtype, 3, 1), view(scope, dtype, 1, 4));
      }
    }
  }

  private static MLXArray view(MLXScope scope, DType dtype, int rows, int columns) {
    int[] shape = {rows, columns};
    return MLX.astype(MLX.array(scope, data(shape), shape), dtype);
  }

  private static float[] data(int[] shape) {
    float[] data = new float[Arrays.stream(shape).reduce(1, (a, b) -> a * b)];
    for (int i = 0; i < data.length; i++) {
      data[i] = (i - data.length / 2) * 0.37f;
    }
    return data;
  }

  private static void assertGateMatches(
      MLXScope scope, MLXCompile.Fn fn, DType dtype, MLXArray gate, MLXArray x) {
    MLXArray expected = GATED.apply(new MLXArray[] {gate, x})[0];
    MLXArray actual = fn.apply(scope, gate, x)[0];
    assertEquals(dtype, actual.dtype());
    assertArrayEquals(expected.shape(), actual.shape());
    assertArrayEquals(
        MLX.astype(expected, DType.FLOAT32).toFloatArray(),
        MLX.astype(actual, DType.FLOAT32).toFloatArray(),
        dtype + " " + Arrays.toString(gate.shape()) + " " + Arrays.toString(x.shape()));
  }

  private static Function<MLXArray[], MLXArray[]> counting(
      AtomicInteger traces, Function<MLXArray[], MLXArray[]> body) {
    return in -> {
      traces.incrementAndGet();
      return body.apply(in);
    };
  }

  private static MLXArray values(MLXScope scope, int size) {
    float[] data = new float[size];
    for (int i = 0; i < size; i++) {
      data[i] = i;
    }
    return MLX.array(scope, data, new int[] {size});
  }

  private static void assertDoubles(MLXScope scope, MLXCompile.Fn fn, int size) {
    MLXArray input = values(scope, size);
    float[] expected = input.toFloatArray();
    for (int i = 0; i < expected.length; i++) {
      expected[i] *= 2;
    }
    assertArrayEquals(expected, fn.apply(scope, input)[0].toFloatArray());
  }
}
