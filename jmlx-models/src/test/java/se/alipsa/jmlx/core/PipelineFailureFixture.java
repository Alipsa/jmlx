package se.alipsa.jmlx.core;

import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.memory.MLXScope;

/**
 * Test-only native failure fixture for pipelined decode tests: a zero constant derived from a
 * CPU-stream singular inverse poisons a successor token's evaluation with the reproducible LU
 * failure, matching the WP1 pipeline probe mechanism.
 */
public final class PipelineFailureFixture {
  public static final String SINGULAR = "LU factorization failed";

  private PipelineFailureFixture() {}

  /**
   * Asynchronously enqueues a failing CPU-stream inverse with no graph nodes on the calling
   * thread's scope stream, so the failure is observed only when a later drain joins the CPU stream.
   */
  public static void enqueueCpuFailure(MLXScope scope) {
    var handle = mlx_h.mlx_array_new(scope);
    MLXArray input = MLX.array(scope, new float[128 * 128], new int[] {128, 128});
    NativeOps.checked(
        "inverse",
        () -> mlx_h.mlx_linalg_inv(handle, input.handle(), NativeOps.DEFAULT_CPU_STREAM));
    MLXArray inverse = new MLXArray(scope, handle);
    MLX.asyncEval(inverse);
  }

  /** Returns {@code token} plus zero derived from a failing CPU-stream inverse. */
  public static MLXArray poison(MLXArray token) {
    MLXScope scope = token.scope();
    var handle = mlx_h.mlx_array_new(scope);
    MLXArray input = MLX.array(scope, new float[128 * 128], new int[] {128, 128});
    NativeOps.checked(
        "inverse",
        () -> mlx_h.mlx_linalg_inv(handle, input.handle(), NativeOps.DEFAULT_CPU_STREAM));
    MLXArray inverse = new MLXArray(scope, handle);
    MLXArray zero =
        MLXOps.multiply(MLXOps.sum(inverse), MLX.full(scope, new int[] {}, 0, DType.FLOAT32));
    return MLXOps.add(token, MLX.astype(zero, DType.INT32));
  }
}
