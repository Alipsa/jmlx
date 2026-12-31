package se.alipsa.jmlx.nn;

import java.util.HashSet;
import java.util.Set;
import se.alipsa.jmlx.core.DType;
import se.alipsa.jmlx.core.MLXArray;
import se.alipsa.jmlx.core.MLXCompile;
import se.alipsa.jmlx.core.MLXOps;
import se.alipsa.jmlx.memory.MLXScope;

/**
 * Thread-confined owner of one shapeless {@code up * silu(gate)} compiled elementwise function
 * (Phase 9.1 WP4, WP1 amendment Decision 2).
 *
 * <p>The compiled body is {@code multiply(multiply(gate, sigmoid(gate)), up)}, the same graph
 * expression {@link GatedMlp} builds for {@code Activation#SILU} uncompiled. It captures no weights
 * or constants and only builds lazy arrays, allocating outputs into the innermost of {@code
 * gate.scope()} and {@code up.scope()} on both the compiled and uncompiled paths.
 *
 * <p>Shapeless compilation traces once per {@code (rank, dtype)} signature on this thread's stream
 * and reuses that trace across input shapes. The number of traced signatures per instance is capped
 * at {@link #MAX_SIGNATURES}; calls beyond the cap run uncompiled and increment {@link
 * #fallbackCount()}, so the native compile cache of this function cannot grow without bound.
 *
 * <p>Instances are created, applied and closed on one platform thread (the thread owning the {@code
 * MLXScope}s passed to them). {@link #close()} releases the native closures and their compile-cache
 * entries; arrays already produced stay valid, evaluated or not. An abandoned instance's underlying
 * {@link MLXCompile.Fn} is also covered by that function's JVM Cleaner backstop.
 */
public final class CompiledSwiGLU implements AutoCloseable {

  /** Maximum number of distinct {@code (rank, dtype)} signatures traced per owner. */
  public static final int MAX_SIGNATURES = 16;

  private record Signature(int rank, DType dtype) {}

  private final Thread owner = Thread.currentThread();
  private final MLXCompile.Fn fn;
  private final Set<Signature> signatures = new HashSet<>();
  private int fallbackCount;
  private boolean closed;

  /**
   * Compiles the shapeless wrapper on the calling thread. The body is traced on the first {@link
   * #apply} for each signature, not here.
   *
   * @throws IllegalStateException if called on a virtual thread
   */
  public CompiledSwiGLU() {
    fn = MLXCompile.compile(in -> new MLXArray[] {uncompiled(in[0], in[1])}, true);
  }

  /**
   * Applies {@code up * silu(gate)}, reusing this owner's shapeless trace. If {@code gate} and
   * {@code up} differ in rank or dtype, or their signature is new and the signature cap is already
   * reached, runs uncompiled instead.
   *
   * @param gate gate projection output
   * @param up up projection output
   * @return the lazy gated product allocated in the innermost of {@code gate.scope()} and {@code
   *     up.scope()} (both paths)
   * @throws IllegalArgumentException if {@code gate} or {@code up} is null, or their scopes are
   *     unrelated (neither is an ancestor of the other)
   * @throws IllegalStateException if this owner is closed or called from another thread
   * @throws se.alipsa.jmlx.core.MLXException if tracing or applying fails natively
   */
  public MLXArray apply(MLXArray gate, MLXArray up) {
    checkThread();
    if (closed) {
      throw new IllegalStateException("CompiledSwiGLU is closed");
    }
    if (gate == null || up == null) {
      throw new IllegalArgumentException("CompiledSwiGLU.apply: gate and up must not be null");
    }
    MLXScope target = MLXScope.innermost(gate.scope(), up.scope());
    Signature signature = new Signature(gate.ndim(), gate.dtype());
    boolean sameSignatureInputs = gate.ndim() == up.ndim() && gate.dtype() == up.dtype();
    if (!sameSignatureInputs
        || (!signatures.contains(signature) && signatures.size() >= MAX_SIGNATURES)) {
      fallbackCount++;
      return uncompiled(gate, up);
    }
    MLXArray result = fn.apply(target, gate, up)[0];
    signatures.add(signature);
    return result;
  }

  /** Returns how many distinct {@code (rank, dtype)} signatures this owner has traced. */
  public int signatureCount() {
    return signatures.size();
  }

  /** Returns how many calls ran uncompiled because of a signature mismatch or the signature cap. */
  public int fallbackCount() {
    return fallbackCount;
  }

  /**
   * Returns whether the native compiled closures and cache entries have been released, either by
   * {@link #close()} or by the underlying function's Cleaner. Safe to read from any thread; a
   * {@code true} result means the native frees have completed.
   */
  public boolean isReleased() {
    return fn.isReleased();
  }

  /**
   * Releases the native compiled function and its cache entries on its owner thread. Idempotent;
   * arrays produced earlier stay valid.
   *
   * @throws IllegalStateException if called from another thread
   */
  @Override
  public void close() {
    checkThread();
    if (closed) {
      return;
    }
    closed = true;
    fn.close();
  }

  private void checkThread() {
    Thread current = Thread.currentThread();
    if (current != owner) {
      throw new IllegalStateException(
          "CompiledSwiGLU is confined to " + owner + " but was accessed from " + current);
    }
  }

  private static MLXArray uncompiled(MLXArray gate, MLXArray up) {
    return MLXOps.multiply(MLXOps.multiply(gate, MLXOps.sigmoid(gate)), up);
  }
}
