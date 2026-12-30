package se.alipsa.jmlx.core;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;
import se.alipsa.jmlx.ffi.EnabledIfNativeAvailable;
import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.memory.MLXScope;

/** {@link MLX#asyncEval} and {@link MLX#synchronize}. */
@EnabledIfNativeAvailable
class MLXAsyncEvalTest {

  private static final String SINGULAR =
      "[Inverse::eval_cpu] LU factorization failed with error code 1";

  @Test
  void enqueuedValuesAreReadableAfterSynchronize() {
    try (MLXScope scope = new MLXScope()) {
      MLXArray a = MLX.array(scope, new float[] {1, 2, 3}, new int[] {3});
      MLXArray sum = MLXOps.add(a, a);
      MLXArray product = MLXOps.multiply(a, a);
      MLX.asyncEval(sum, product);
      MLX.synchronize(scope);
      assertArrayEquals(new float[] {2, 4, 6}, sum.toFloatArray());
      assertArrayEquals(new float[] {1, 4, 9}, product.toFloatArray());
    }
  }

  @Test
  void outputOutlivesItsClosedInputsWhileEnqueued() {
    try (MLXScope parent = new MLXScope()) {
      MLXArray output;
      try (MLXScope inputs = parent.newChild()) {
        MLXArray ones = MLX.ones(inputs, new int[] {256, 256}, DType.FLOAT32);
        output = MLX.hoist(MLXOps.matmul(ones, ones), parent);
        MLX.asyncEval(output);
      }
      MLX.synchronize(parent);
      float[] values = output.toFloatArray();
      assertEquals(256f, values[0]);
      assertEquals(256f, values[values.length - 1]);
    }
  }

  @Test
  void emptyInputIsANoOp() {
    assertDoesNotThrow(() -> MLX.asyncEval());
  }

  @Test
  void invalidInputsFailBeforeSubmission() throws InterruptedException {
    try (MLXScope scope = new MLXScope()) {
      MLXArray open = MLX.ones(scope, new int[] {2}, DType.FLOAT32);
      MLXArray closed;
      try (MLXScope child = scope.newChild()) {
        closed = MLX.ones(child, new int[] {2}, DType.FLOAT32);
      }
      assertThrows(IllegalArgumentException.class, () -> MLX.asyncEval(open, null));
      assertThrows(IllegalStateException.class, () -> MLX.asyncEval(open, closed));
      assertThrows(IllegalArgumentException.class, () -> MLX.synchronize(null));
      AtomicReference<Throwable> enqueue = new AtomicReference<>();
      AtomicReference<Throwable> drain = new AtomicReference<>();
      Thread other =
          new Thread(
              () -> {
                try {
                  MLX.asyncEval(open);
                } catch (Throwable t) {
                  enqueue.set(t);
                }
                try {
                  MLX.synchronize(scope);
                } catch (Throwable t) {
                  drain.set(t);
                }
              });
      other.start();
      other.join();
      assertTrue(enqueue.get() instanceof IllegalStateException);
      assertTrue(drain.get() instanceof IllegalStateException);
    }
  }

  @Test
  void synchronizeRaisesACpuStreamFailureAndLeavesBothStreamsUsable() {
    try (MLXScope scope = new MLXScope()) {
      MLXException failure;
      try (MLXScope failed = scope.newChild()) {
        MLXArray bad = singularInverse(failed);
        failure =
            assertThrows(
                MLXException.class,
                () -> {
                  try {
                    MLX.asyncEval(bad);
                  } finally {
                    MLX.synchronize(failed);
                  }
                });
      }
      assertTrue(failure.getMessage().contains(SINGULAR), failure.getMessage());
      assertBothStreamsRun(scope);
    }
  }

  /**
   * The GPU drain observes the poisoned command buffer and the CPU drain its own copy of the cause:
   * the first is thrown and the second suppressed. The CPU task can fail before the enqueue
   * finishes, in which case the enqueue itself throws; such attempts are retried.
   */
  @Test
  void synchronizeThrowsTheGpuFailureAndSuppressesTheCpuOne() {
    try (MLXScope scope = new MLXScope()) {
      MLXException failure = null;
      for (int attempt = 0; attempt < 8 && failure == null; attempt++) {
        try (MLXScope failed = scope.newChild()) {
          MLXArray onGpu = MLXOps.add(singularInverse(failed), square(failed, 128, 128));
          // Keeps the calling thread busy in the enqueue, so it usually wins the race.
          MLXArray heavy = MLXOps.matmul(square(failed, 128, 2048), square(failed, 2048, 128));
          try {
            MLX.asyncEval(MLXOps.add(onGpu, heavy));
          } catch (MLXException raced) {
            try {
              MLX.synchronize(failed);
            } catch (MLXException drained) {
              // Cleared; try again.
            }
            continue;
          }
          failure = assertThrows(MLXException.class, () -> MLX.synchronize(failed));
        }
      }
      assertTrue(failure != null, "every attempt lost the enqueue race");
      assertTrue(failure.getMessage().contains(SINGULAR), failure.getMessage());
      assertTrue(
          Arrays.stream(failure.getSuppressed()).anyMatch(s -> s.getMessage().contains(SINGULAR)),
          Arrays.toString(failure.getSuppressed()));
      assertBothStreamsRun(scope);
    }
  }

  private static MLXArray square(MLXScope scope, int rows, int columns) {
    return MLX.ones(scope, new int[] {rows, columns}, DType.FLOAT32);
  }

  private static MLXArray singularInverse(MLXScope scope) {
    MLXArray input = MLX.array(scope, new float[128 * 128], new int[] {128, 128});
    return inverse(scope, input);
  }

  private static MLXArray inverse(MLXScope scope, MLXArray input) {
    var result = mlx_h.mlx_array_new(scope);
    NativeOps.checked(
        "inverse",
        () -> mlx_h.mlx_linalg_inv(result, input.handle(), NativeOps.DEFAULT_CPU_STREAM));
    return new MLXArray(scope, result);
  }

  private static void assertBothStreamsRun(MLXScope scope) {
    try (MLXScope fresh = scope.newChild()) {
      float[] identity = {1, 0, 0, 1};
      MLXArray cpu = inverse(fresh, MLX.array(fresh, identity, new int[] {2, 2}));
      MLXArray gpu = MLXOps.add(square(fresh, 2, 2), square(fresh, 2, 2));
      MLX.asyncEval(cpu, gpu);
      MLX.synchronize(fresh);
      float[] inverted = cpu.toFloatArray();
      for (int i = 0; i < identity.length; i++) {
        assertEquals(identity[i], inverted[i], 0f);
      }
      assertArrayEquals(new float[] {2, 2, 2, 2}, gpu.toFloatArray());
    }
  }
}
