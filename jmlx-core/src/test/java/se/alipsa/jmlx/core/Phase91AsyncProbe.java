package se.alipsa.jmlx.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.memory.MLXScope;

/** Opt-in WP1 ownership probe; run each case in a fresh, externally bounded JVM. */
public final class Phase91AsyncProbe {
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
    Workload workload = Workload.valueOf(System.getProperty(WORKLOAD_PROPERTY, "MATMUL_128"));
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
            + workload.size);
    System.out.println("PHASE91_WORKLOAD " + workload.name());
    int pendingAtClose = 0;
    for (int i = 0; i < repetitions; i++) {
      if (runCase(mode, workload)) {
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
}
