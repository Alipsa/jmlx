package se.alipsa.jmlx.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.Reference;
import java.lang.ref.WeakReference;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.TimeUnit;
import se.alipsa.jmlx.ffi.NativeMemoryProbe;
import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.memory.ScopeProbeAccess;

/** Opt-in WP1 ownership probe; run each case in a fresh, externally bounded JVM. */
public final class Phase91AsyncProbe {
  private static final int CLEANER_WITNESS_ELEMENTS = 1_000_000;
  private static final long CLEANER_SLACK_BYTES = 16_384;

  private record Detached(
      List<WeakReference<MLXScope>> scopes,
      MemorySegment stream,
      boolean pending,
      long beforeDropBytes,
      int registeredChildren) {
    boolean collected() {
      return scopes.stream().allMatch(reference -> reference.refersTo(null));
    }
  }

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

  /**
   * Runs one ownership case without introducing a production async facade.
   *
   * @throws InterruptedException if interrupted while waiting for the Cleaner
   */
  public static void main(String[] args) throws InterruptedException {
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
        && !mode.equals("parent")
        && !mode.equals("cleaner")
        && !mode.equals("cleaner-child")
        && !mode.equals("cleaner-tree")
        && !mode.equals("cleaner-retained-parent")) {
      throw new IllegalArgumentException("Unknown ownership case: " + mode);
    }
    boolean cleaner = mode.startsWith("cleaner");
    if (cleaner && workload != Workload.MATMUL_128) {
      throw new IllegalArgumentException("Cleaner case requires MATMUL_128");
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
    if (cleaner) {
      // Warm the device, kernels, stream and witness allocation before taking baselines.
      runCase("vector", workload);
      try (MLXScope warmup = new MLXScope()) {
        MLX.array(
            warmup, new float[CLEANER_WITNESS_ELEMENTS], new int[] {CLEANER_WITNESS_ELEMENTS});
      }
    }
    long cleanerDeadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(20);
    if (mode.equals("cleaner-retained-parent")) {
      try (MLXScope parent = new MLXScope()) {
        long preParentBytes = NativeMemoryProbe.activeMemoryBytes();
        MLXArray retained = retainedInput(parent);
        for (int i = 0; i < repetitions; i++) {
          runCleanerCase(i, cleanerDeadline, mode, parent, retained, preParentBytes);
        }
      }
      System.out.println("PHASE91_ASYNC_OK " + mode + " " + repetitions);
      return;
    }
    int pendingAtClose = 0;
    for (int i = 0; i < repetitions; i++) {
      if (cleaner) {
        if (mode.equals("cleaner-child")) {
          try (MLXScope parent = new MLXScope()) {
            // A material parent allocation remains live across the child's Cleaner observation.
            long preParentBytes = NativeMemoryProbe.activeMemoryBytes();
            MLXArray retained = retainedInput(parent);
            runCleanerCase(i, cleanerDeadline, mode, parent, retained, preParentBytes);
          }
        } else {
          runCleanerCase(i, cleanerDeadline, mode, null, null, 0);
        }
        continue;
      }
      if (runCase(mode, workload)) {
        pendingAtClose++;
      }
      if (i % 8 == 0) {
        // Pressure only: this does not establish that the scope Cleaner ran.
        System.gc();
      }
    }
    if (!mode.equals("vector") && !cleaner) {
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

  private static void runCleanerCase(
      int iteration,
      long deadline,
      String mode,
      MLXScope parent,
      MLXArray retained,
      long preParentBytes)
      throws InterruptedException {
    long baseline = NativeMemoryProbe.activeMemoryBytes();
    if (retained != null && baseline - preParentBytes < 128L * 128 * Float.BYTES) {
      throw new AssertionError("Parent allocation not visible above pre-parent memory");
    }
    boolean retainedParent = mode.equals("cleaner-retained-parent");
    if (retainedParent && ScopeProbeAccess.childCount(parent) != 0) {
      throw new AssertionError("Child holders accumulated under the retained parent");
    }
    Detached detached = createDetachedAsyncScope(mode, parent);
    // Detection interval starts after the helper releases its strong references.
    final long observationStart = System.nanoTime();
    int polls = 0;
    int collectedScopes = detached.scopes().size();
    int registeredChildren = detached.registeredChildren();
    if (retainedParent && registeredChildren != 1) {
      throw new AssertionError("Child holder registration not observed");
    }
    if (detached.beforeDropBytes() - baseline
        < (long) collectedScopes * CLEANER_WITNESS_ELEMENTS * Float.BYTES) {
      throw new AssertionError("Cleaner witness allocation not visible above baseline");
    }
    long after = NativeMemoryProbe.activeMemoryBytes();
    while ((!detached.collected()
            || after > baseline + CLEANER_SLACK_BYTES
            || (retainedParent && ScopeProbeAccess.childCount(parent) != 0))
        && System.nanoTime() < deadline) {
      System.gc();
      Thread.sleep(10);
      after = NativeMemoryProbe.activeMemoryBytes();
      polls++;
    }
    // Capture before synchronization; final permits the required distance to its first use.
    final long elapsedNanos = System.nanoTime() - observationStart;
    int remainingChildren = retainedParent ? ScopeProbeAccess.childCount(parent) : 0;
    if (!detached.collected() || after > baseline + CLEANER_SLACK_BYTES || remainingChildren != 0) {
      throw new AssertionError("Scope collection/native memory reclamation not observed in time");
    }
    if (retained != null) {
      if (after < baseline - CLEANER_SLACK_BYTES) {
        throw new AssertionError("Retained parent's allocation disappeared");
      }
      // Check the original parent-owned input and a new graph after child cleanup.
      try (MLXArray result = MLXOps.matmul(retained, retained)) {
        verify(result, Workload.MATMUL_128);
      }
    }
    // Owner-thread completion is explicit, even when the memory observation suggests completion.
    synchronize(detached.stream());
    try (MLXScope next = new MLXScope()) {
      MLXArray x = MLX.ones(next, new int[] {128, 128}, DType.FLOAT32);
      verify(MLXOps.matmul(x, x), Workload.MATMUL_128);
    }
    System.out.println(
        "PHASE91_CLEANER_OBS "
            + iteration
            + " "
            + (detached.pending() ? 1 : 0)
            + " 1 "
            + baseline
            + " "
            + detached.beforeDropBytes()
            + " "
            + after
            + " "
            + elapsedNanos
            + " "
            + polls
            + (mode.equals("cleaner") ? "" : " " + collectedScopes + " " + (parent != null ? 1 : 0))
            + (retained == null ? "" : " " + preParentBytes)
            + (retainedParent ? " " + registeredChildren + " " + remainingChildren : ""));
  }

  private static MLXArray retainedInput(MLXScope parent) {
    float[] values = new float[128 * 128];
    Arrays.fill(values, 1);
    return MLX.array(parent, values, new int[] {128, 128});
  }

  private static Detached createDetachedAsyncScope(String mode, MLXScope parent) {
    MLXScope root = parent == null ? new MLXScope() : parent.newChild();
    MLXScope scope = root;
    try {
      if (mode.equals("cleaner-tree")) {
        scope = root.newChild();
      }
      // A real, large allocation distinguishes native cleanup from mere weak-reference clearing.
      MLX.array(scope, new float[CLEANER_WITNESS_ELEMENTS], new int[] {CLEANER_WITNESS_ELEMENTS});
      if (scope != root) {
        MLX.array(root, new float[CLEANER_WITNESS_ELEMENTS], new int[] {CLEANER_WITNESS_ELEMENTS});
      }
      MLXArray left = MLX.ones(scope, new int[] {128, 128}, DType.FLOAT32);
      MLXArray right = MLX.ones(scope, new int[] {128, 128}, DType.FLOAT32);
      MLXArray output = MLXOps.matmul(left, right);
      MemorySegment stream = scope.stream();
      enqueue(output);
      long beforeDrop = NativeMemoryProbe.activeMemoryBytes();
      List<WeakReference<MLXScope>> references =
          scope == root
              ? List.of(new WeakReference<>(scope))
              : List.of(new WeakReference<>(root), new WeakReference<>(scope));
      boolean pending = !isAvailable(output);
      int registeredChildren = parent == null ? 0 : ScopeProbeAccess.childCount(parent);
      return new Detached(references, stream, pending, beforeDrop, registeredChildren);
    } catch (RuntimeException | Error exc) {
      root.close();
      throw exc;
    } finally {
      // Keep the scope alive through submission/measurement, then let its real backstop reclaim it.
      Reference.reachabilityFence(scope);
      Reference.reachabilityFence(root);
    }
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
