package se.alipsa.jmlx.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import se.alipsa.jmlx.core.DType;
import se.alipsa.jmlx.core.MLX;
import se.alipsa.jmlx.core.MLXArray;
import se.alipsa.jmlx.core.MLXMemory;
import se.alipsa.jmlx.core.MLXOps;
import se.alipsa.jmlx.core.MLXQuant;
import se.alipsa.jmlx.core.MLXShape;
import se.alipsa.jmlx.ffi.EnabledIfNativeAvailable;
import se.alipsa.jmlx.memory.MLXScope;

/** {@link CompiledSwiGLU} and the optional compiled path in {@link GatedMlp}. */
@EnabledIfNativeAvailable
class CompiledSwiGLUTest {

  private static final int IN = 32;
  private static final int OUT = 64;

  @Test
  void shapelessGatedMlpMatchesUncompiledInDefaultPrecision() {
    assertDenseGatedMlpMatchesUncompiled();
  }

  @Test
  @Tag("full-float32")
  void shapelessGatedMlpMatchesUncompiledInFullPrecision() {
    assertDenseGatedMlpMatchesUncompiled();
  }

  private static void assertDenseGatedMlpMatchesUncompiled() {
    for (DType dtype : new DType[] {DType.FLOAT32, DType.FLOAT16, DType.BFLOAT16}) {
      try (MLXScope model = new MLXScope();
          CompiledSwiGLU swiglu = new CompiledSwiGLU()) {
        GatedMlp mlp = denseMlp(model);
        int[][] shapes = {{3, IN}, {2, 4, IN}, {1, 2, 3, IN}};
        for (int[] shape : shapes) {
          assertCase(mlp, swiglu, model, dtype, shape, false);
          assertCase(mlp, swiglu, model, dtype, shape, true);
        }
        assertEquals(3, swiglu.signatureCount(), "one rank/dtype trace per rank for " + dtype);
        assertEquals(0, swiglu.fallbackCount());
      }
    }
  }

  @Test
  void quantizedProjectionsAreUnchangedUnderCompiledSwiGLU() {
    try (MLXScope model = new MLXScope();
        CompiledSwiGLU swiglu = new CompiledSwiGLU()) {
      GatedMlp mlp = quantizedMlp(model);
      for (int[] shape : new int[][] {{3, IN}, {2, 4, IN}}) {
        assertCase(mlp, swiglu, model, DType.FLOAT32, shape, false);
      }
      assertEquals(2, swiglu.signatureCount());
      assertEquals(0, swiglu.fallbackCount());
    }
  }

  private static void assertCase(
      GatedMlp mlp, CompiledSwiGLU swiglu, MLXScope scope, DType dtype, int[] shape, boolean view) {
    try (MLXScope step = scope.newChild()) {
      int[] allocatedShape = shape.clone();
      if (view) {
        allocatedShape[0] = shape[shape.length - 1];
        allocatedShape[shape.length - 1] = shape[0];
      }
      float[] values = new float[product(allocatedShape)];
      for (int i = 0; i < values.length; i++) {
        values[i] = (float) Math.sin(i * 0.37 + shape.length) * 2.0f;
      }
      MLXArray base = MLX.astype(MLX.array(step, values, allocatedShape), dtype);
      MLXArray x = view ? MLXShape.swapaxes(base, 0, shape.length - 1) : base;
      MLXArray expected = mlp.forward(x);
      MLXArray actual = mlp.forward(x, swiglu);
      MLX.eval(expected, actual);
      assertEquals(expected.dtype(), actual.dtype());
      assertArrayEquals(shape, actual.shape());
      assertArrayEquals(expected.toFloatArray(), actual.toFloatArray(), 0.0f);
    }
  }

  private static int product(int[] shape) {
    int p = 1;
    for (int s : shape) {
      p *= s;
    }
    return p;
  }

  @Test
  void signatureCapBoundsTracesAndFallsBackUncompiled() {
    try (MLXScope scope = new MLXScope();
        CompiledSwiGLU swiglu = new CompiledSwiGLU()) {
      // Ranks 2 .. MAX_SIGNATURES + 6 inclusive give MAX_SIGNATURES + 5 distinct signatures.
      int lastRank = CompiledSwiGLU.MAX_SIGNATURES + 6;
      for (int rank = 2; rank <= lastRank; rank++) {
        int[] shape = new int[rank];
        java.util.Arrays.fill(shape, 1);
        shape[rank - 1] = 4;
        try (MLXScope step = scope.newChild()) {
          MLXArray gate =
              MLXShape.reshape(
                  MLX.array(step, new float[] {1, -2, 0.5f, 3}, new int[] {1, 1, 4}), shape);
          MLXArray up =
              MLXShape.reshape(
                  MLX.array(step, new float[] {0.5f, 2, -1, 1}, new int[] {1, 1, 4}), shape);
          MLXArray expected = MLXOps.multiply(MLXOps.multiply(gate, MLXOps.sigmoid(gate)), up);
          MLXArray actual = swiglu.apply(gate, up);
          MLX.eval(expected, actual);
          assertArrayEquals(expected.toFloatArray(), actual.toFloatArray(), 0.0f);
        }
      }
      assertEquals(CompiledSwiGLU.MAX_SIGNATURES, swiglu.signatureCount());
      assertEquals(5, swiglu.fallbackCount());

      // Mismatched rank/dtype pairs also run uncompiled without creating a trace.
      try (MLXScope step = scope.newChild()) {
        MLXArray gate = MLX.array(step, new float[] {1, 2, 3, 4}, new int[] {2, 2});
        MLXArray up =
            MLX.astype(MLX.array(step, new float[] {1, 2, 3, 4}, new int[] {2, 2}), DType.FLOAT16);
        MLXArray expected = MLXOps.multiply(MLXOps.multiply(gate, MLXOps.sigmoid(gate)), up);
        MLXArray actual = swiglu.apply(gate, up);
        assertArrayEquals(expected.toFloatArray(), actual.toFloatArray(), 0.0f);
        assertThrows(IllegalArgumentException.class, () -> swiglu.apply(null, up));
        assertThrows(IllegalArgumentException.class, () -> swiglu.apply(gate, null));
      }
      assertEquals(CompiledSwiGLU.MAX_SIGNATURES, swiglu.signatureCount());
      assertEquals(6, swiglu.fallbackCount());
    }
  }

  @Test
  void nonSiluMlpAndNullOwnerStayUncompiled() {
    try (MLXScope model = new MLXScope();
        CompiledSwiGLU swiglu = new CompiledSwiGLU()) {
      UnaryLayer gate =
          new Linear(model, MLX.array(model, new float[IN * OUT], new int[] {OUT, IN}), null);
      UnaryLayer up =
          new Linear(model, MLX.array(model, new float[IN * OUT], new int[] {OUT, IN}), null);
      UnaryLayer down =
          new Linear(model, MLX.array(model, new float[OUT * IN], new int[] {IN, OUT}), null);
      GatedMlp gelu = new GatedMlp(model, gate, up, down, Activation.GELU_TANH);
      try (MLXScope step = model.newChild()) {
        MLXArray x = MLX.ones(step, new int[] {1, IN}, DType.FLOAT32);
        MLXArray expected = gelu.forward(x);
        MLXArray withOwner = gelu.forward(x, swiglu);
        MLXArray withoutOwner = gelu.forward(x, null);
        MLX.eval(expected, withOwner, withoutOwner);
        assertArrayEquals(expected.toFloatArray(), withOwner.toFloatArray(), 0.0f);
        assertArrayEquals(expected.toFloatArray(), withoutOwner.toFloatArray(), 0.0f);
      }
      assertEquals(0, swiglu.signatureCount());
    }
  }

  @Test
  void pendingOutputsSurviveClosingTheOwner() {
    MLXArray pending;
    float[] expected;
    try (MLXScope scope = new MLXScope()) {
      try (CompiledSwiGLU swiglu = new CompiledSwiGLU()) {
        GatedMlp mlp = denseMlp(scope);
        MLXArray x = MLX.ones(scope, new int[] {1, 3, IN}, DType.FLOAT32);
        pending = mlp.forward(x, swiglu);
        expected = mlp.forward(x).toFloatArray();
      }
      assertArrayEquals(expected, pending.toFloatArray(), 0.0f);
    }
  }

  @Test
  void closedOwnerRejectsApplyAndSecondCloseIsIdempotent() {
    try (MLXScope scope = new MLXScope()) {
      CompiledSwiGLU swiglu = new CompiledSwiGLU();
      assertFalse(swiglu.isReleased());
      swiglu.close();
      assertTrue(swiglu.isReleased(), "close must release native closures synchronously");
      swiglu.close();
      assertTrue(swiglu.isReleased());
      MLXArray a = MLX.ones(scope, new int[] {2, 4}, DType.FLOAT32);
      assertThrows(IllegalStateException.class, () -> swiglu.apply(a, a));
    }
  }

  @Test
  void scopeAllocationMatchesUncompiledAndRejectsUnrelatedScopesOnBothPaths() {
    try (MLXScope scope = new MLXScope();
        MLXScope child = scope.newChild();
        MLXScope sibling = scope.newChild();
        CompiledSwiGLU swiglu = new CompiledSwiGLU()) {
      float[] vals = {0.5f, -1.2f, 2.0f, 0.25f, -0.7f, 1.4f};
      MLXArray outerGate = MLX.array(scope, vals, new int[] {2, 3});
      MLXArray innerUp = MLX.array(child, vals, new int[] {2, 3});

      // Traced rank-2 compiled path with gate in parent and up in child scope.
      MLXArray compiled = swiglu.apply(outerGate, innerUp);
      MLXArray expected =
          MLXOps.multiply(MLXOps.multiply(outerGate, MLXOps.sigmoid(outerGate)), innerUp);
      assertSame(child, compiled.scope(), "compiled output must use innermost scope");
      assertSame(compiled.scope(), expected.scope(), "uncompiled output uses same innermost scope");
      assertArrayEquals(expected.toFloatArray(), compiled.toFloatArray(), 0.0f);

      // Reversed nesting direction (gate deeper than up).
      MLXArray innerGate = MLX.array(child, vals, new int[] {2, 3});
      MLXArray outerUp = MLX.array(scope, vals, new int[] {2, 3});
      MLXArray reversed = swiglu.apply(innerGate, outerUp);
      assertSame(child, reversed.scope());

      // Fallback path (dtype mismatch forces uncompiled even before the cap) also uses innermost.
      MLXArray halfUp = MLX.astype(innerUp, DType.FLOAT16);
      MLXArray fallback = swiglu.apply(outerGate, halfUp);
      assertSame(child, fallback.scope(), "fallback output must use innermost scope");
      assertEquals(1, swiglu.fallbackCount());

      // Unrelated scopes are rejected identically whether the signature is traced, new or fallback.
      assertThrows(
          IllegalArgumentException.class,
          () -> swiglu.apply(innerGate, MLX.array(sibling, vals, new int[] {2, 3})));
      MLXArray rank3Inner = MLX.array(child, new float[12], new int[] {2, 2, 3});
      MLXArray rank3Sibling = MLX.array(sibling, new float[12], new int[] {2, 2, 3});
      assertThrows(IllegalArgumentException.class, () -> swiglu.apply(rank3Inner, rank3Sibling));
      MLXArray halfSiblingUp =
          MLX.astype(MLX.array(sibling, vals, new int[] {2, 3}), DType.FLOAT16);
      assertThrows(IllegalArgumentException.class, () -> swiglu.apply(innerGate, halfSiblingUp));
      assertEquals(
          1, swiglu.fallbackCount(), "rejected unrelated calls must not count as fallback");
    }
  }

  @Test
  void virtualThreadCreationAndCrossThreadApplyCloseAreRejected() throws Exception {
    AtomicReference<Throwable> virtualFailure = new AtomicReference<>();
    Thread virtual =
        Thread.ofVirtual()
            .start(
                () -> {
                  try {
                    new CompiledSwiGLU().close();
                  } catch (Throwable t) {
                    virtualFailure.set(t);
                  }
                });
    virtual.join();
    assertTrue(
        virtualFailure.get() instanceof IllegalStateException,
        String.valueOf(virtualFailure.get()));

    try (MLXScope scope = new MLXScope();
        CompiledSwiGLU swiglu = new CompiledSwiGLU()) {
      MLXArray a = MLX.ones(scope, new int[] {2, 4}, DType.FLOAT32);
      AtomicReference<Throwable> crossThread = new AtomicReference<>();
      Thread other =
          new Thread(
              () -> {
                try {
                  swiglu.apply(a, a);
                } catch (Throwable t) {
                  crossThread.set(t);
                }
                try {
                  swiglu.close();
                } catch (Throwable t) {
                  crossThread.set(t);
                }
              });
      other.start();
      other.join();
      assertTrue(
          crossThread.get() instanceof IllegalStateException, String.valueOf(crossThread.get()));
      // Owner thread can still use and close it cleanly.
      MLX.eval(swiglu.apply(a, a));
    }
  }

  @Test
  void repeatedCreateApplyCloseDoesNotAccumulateNativeMemory() {
    try (MLXScope model = new MLXScope()) {
      long baseline = 0;
      for (int i = 0; i < 40; i++) {
        CompiledSwiGLU swiglu = new CompiledSwiGLU();
        try (MLXScope request = model.newChild()) {
          GatedMlp mlp = denseMlp(request);
          MLXArray x = MLX.ones(request, new int[] {1, 4, IN}, DType.FLOAT32);
          MLXArray out = mlp.forward(x, swiglu);
          MLX.eval(out);
        }
        swiglu.close();
        assertTrue(swiglu.isReleased(), "iteration " + i + " must release native closures");
        if (i == 9) {
          baseline = MLXMemory.activeBytes();
        }
      }
      long growth = MLXMemory.activeBytes() - baseline;
      // activeBytes tracks tensor buffers (closures hold no Metal buffers); direct closure
      // release is asserted by isReleased() above, and this bounds any buffer accumulation.
      assertTrue(growth < (1 << 20), "active memory grew by " + growth);
    }
  }

  private static GatedMlp denseMlp(MLXScope scope) {
    return new GatedMlp(
        scope,
        new Linear(scope, weight(scope, OUT, IN, 0.13f), null),
        new Linear(scope, weight(scope, OUT, IN, 0.29f), null),
        new Linear(scope, weight(scope, IN, OUT, 0.07f), null),
        Activation.SILU);
  }

  private static GatedMlp quantizedMlp(MLXScope scope) {
    return new GatedMlp(
        scope,
        quantizedLinear(scope, OUT, IN, 0.13f),
        quantizedLinear(scope, OUT, IN, 0.29f),
        quantizedLinear(scope, IN, OUT, 0.07f),
        Activation.SILU);
  }

  private static QuantizedLinear quantizedLinear(
      MLXScope scope, int outFeatures, int inFeatures, float seed) {
    MLXArray w = weight(scope, outFeatures, inFeatures, seed);
    MLXArray[] q = MLXQuant.quantize(w, 32, 4, "affine", null);
    return new QuantizedLinear(scope, q[0], q[1], q[2], null, 32, 4);
  }

  private static MLXArray weight(MLXScope scope, int rows, int cols, float seed) {
    float[] values = new float[rows * cols];
    for (int i = 0; i < values.length; i++) {
      values[i] = (float) Math.sin(i * 0.013 + seed * 100) * 0.5f;
    }
    return MLX.array(scope, values, new int[] {rows, cols});
  }
}
