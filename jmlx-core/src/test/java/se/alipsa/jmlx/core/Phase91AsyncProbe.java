package se.alipsa.jmlx.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.memory.MLXScope;

/** Opt-in WP1 ownership probe; run each case in a fresh, externally bounded JVM. */
public final class Phase91AsyncProbe {
  private static final int SIZE = 128;

  private Phase91AsyncProbe() {}

  /** Runs one ownership case without introducing a production async facade. */
  public static void main(String[] args) {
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
    String mode = args[0];
    if (!mode.equals("vector")
        && !mode.equals("inputs")
        && !mode.equals("output")
        && !mode.equals("parent")) {
      throw new IllegalArgumentException("Unknown ownership case: " + mode);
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
            + SIZE);
    int pendingAtClose = 0;
    for (int i = 0; i < repetitions; i++) {
      if (runCase(mode)) {
        pendingAtClose++;
      }
      if (i % 8 == 0) {
        // Pressure only: this does not establish that the scope Cleaner ran.
        System.gc();
      }
    }
    if (!mode.equals("vector")) {
      System.out.println(
          "PHASE91_PENDING_AT_CLOSE " + mode + " " + pendingAtClose + "/" + repetitions);
    }
    System.out.println("PHASE91_ASYNC_OK " + mode + " " + repetitions);
  }

  private static boolean runCase(String mode) {
    boolean pending = false;
    try (MLXScope parent = new MLXScope();
        MLXScope child = parent.newChild()) {
      MLXArray left = MLX.ones(child, new int[] {SIZE, SIZE}, DType.FLOAT32);
      MLXArray right = MLX.ones(child, new int[] {SIZE, SIZE}, DType.FLOAT32);
      MLXArray output = MLXOps.matmul(left, right);
      MemorySegment stream = child.stream();
      enqueue(output);
      switch (mode) {
        case "vector" -> verify(output);
        case "inputs" -> {
          pending = !isAvailable(output);
          left.close();
          right.close();
          verify(output);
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
      MLXArray x = MLX.ones(next, new int[] {SIZE, SIZE}, DType.FLOAT32);
      verify(MLXOps.matmul(x, x));
    }
    return pending;
  }

  private static boolean isAvailable(MLXArray output) {
    try (Arena temporary = Arena.ofConfined()) {
      MemorySegment available = temporary.allocate(ValueLayout.JAVA_BOOLEAN);
      NativeOps.checked(() -> mlx_h._mlx_array_is_available(available, output.handle()));
      return available.get(ValueLayout.JAVA_BOOLEAN, 0);
    }
  }

  private static void enqueue(MLXArray output) {
    MemorySegment handle = output.handle();
    try (Arena temporary = Arena.ofConfined()) {
      MemorySegment vector = MLX.newVectorArray(new MemorySegment[] {handle}, temporary);
      try {
        NativeOps.checked("probe async enqueue", () -> mlx_h.mlx_async_eval(vector));
      } finally {
        NativeOps.checked("probe free vector", () -> mlx_h.mlx_vector_array_free(vector));
      }
    }
  }

  private static void synchronize(MemorySegment stream) {
    NativeOps.checked("probe synchronize", () -> mlx_h.mlx_synchronize(stream));
  }

  private static void verify(MLXArray output) {
    MLX.eval(output);
    float[] values = output.toFloatArray();
    if (values.length != SIZE * SIZE) {
      throw new AssertionError("Unexpected output size: " + values.length);
    }
    for (float value : values) {
      if (value != SIZE) {
        throw new AssertionError("Expected " + SIZE + ", got " + value);
      }
    }
  }
}
