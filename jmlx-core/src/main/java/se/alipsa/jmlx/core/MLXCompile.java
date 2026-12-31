package se.alipsa.jmlx.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.util.function.Function;
import se.alipsa.jmlx.ffi.NativeLoader;
import se.alipsa.jmlx.ffi.mlx_closure_;
import se.alipsa.jmlx.ffi.mlx_closure_new_func$fun;
import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.memory.MLXScope;

/**
 * Function compilation: {@code mlx_compile} wrapped as a reusable, closeable Java function. A
 * compiled function traces its body once per input signature and then replays the recorded graph.
 *
 * <p>Compilation can be disabled process-wide (the {@code MLX_DISABLE_COMPILE} environment
 * variable). The body then runs on every {@link Fn#apply}, so it must be valid to run eagerly.
 */
public final class MLXCompile {

  private MLXCompile() {}

  static {
    NativeLoader.ensureLoaded();
  }

  /**
   * Compiles {@code body}. The body is not invoked until the first {@link Fn#apply}.
   *
   * <p>The body receives borrowed inputs that are valid only during the invocation: it must not
   * retain them or anything it builds from them, and it cannot evaluate or read them. It may
   * capture arrays from the scope later passed to {@code apply}, or an ancestor of it; a captured
   * array is a constant of the trace, so a later change of which array the body reads is not
   * observed until the body is traced again.
   *
   * <p>With {@code shapeless=false} the body is traced, and a graph retained, for every new input
   * shape, and nothing evicts them: the function grows with each new signature until closed. With
   * {@code shapeless=true} the trace does not depend on the shapes, which is correct only for
   * bodies whose graph is shape-independent, such as elementwise functions.
   *
   * <p>{@code body} must not strongly reference the returned {@link Fn}, directly or through an
   * enclosing object, or neither can ever be collected.
   *
   * @throws IllegalArgumentException if {@code body} is null
   * @throws IllegalStateException if called on a virtual thread (which cannot own an {@link
   *     MLXScope} or its stream; use a platform thread)
   */
  public static Fn compile(Function<MLXArray[], MLXArray[]> body, boolean shapeless) {
    if (body == null) {
      throw new IllegalArgumentException("compile: body must not be null");
    }
    if (Thread.currentThread().isVirtual()) {
      throw new IllegalStateException(
          "compile: the current thread is a virtual thread, which cannot own an MLXScope or its "
              + "stream; use a platform thread (see the se.alipsa.jmlx.core package Javadoc)");
    }
    return new Fn(body, shapeless);
  }

  /**
   * A compiled function, confined to the thread that created it. Close it on that thread; a {@link
   * Cleaner} releases an abandoned one.
   */
  public static final class Fn implements AutoCloseable {

    private static final Cleaner CLEANER = Cleaner.create();

    /**
     * Owns the native closures and the arena behind the upcall stub. It is what the {@link Cleaner}
     * holds, so it must have no reference path back to the {@code Fn}. Releasing from the Cleaner
     * thread is safe for the compile cache: MLX erases the function's entry from the cache of the
     * thread that compiled it, under that cache's mutex.
     */
    private static final class Holder {
      private final Arena arena;
      private final MemorySegment source;
      private final MemorySegment compiled;
      private boolean closed;

      Holder(Arena arena, MemorySegment source, MemorySegment compiled) {
        this.arena = arena;
        this.source = source;
        this.compiled = compiled;
      }

      /** Both closures hold the raw stub pointer, so they are freed before the arena. */
      synchronized void closeAll() {
        if (closed) {
          return;
        }
        try {
          NativeOps.checked("compile.close", () -> mlx_h.mlx_closure_free(compiled));
        } finally {
          try {
            NativeOps.checked("compile.close", () -> mlx_h.mlx_closure_free(source));
          } finally {
            arena.close();
          }
        }
        // Marked only after every free completed, so isClosed() never reports a partial free.
        closed = true;
      }

      /** Synchronized with closeAll(), so a true return means every free has completed. */
      synchronized boolean isClosed() {
        return closed;
      }
    }

    /**
     * The upcall target. It references the body and the current call's state, never the {@code Fn}:
     * the arena keeps the stub and therefore this object alive.
     */
    private static final class Upcall {
      private final Function<MLXArray[], MLXArray[]> body;
      private final Thread owner = Thread.currentThread();
      private MLXScope target;
      private Throwable escaped;

      Upcall(Function<MLXArray[], MLXArray[]> body) {
        this.body = body;
      }

      /** {@code int fun(mlx_vector_array* res, const mlx_vector_array in)}; nothing may escape. */
      int invoke(MemorySegment res, MemorySegment in) {
        try {
          if (Thread.currentThread() != owner) {
            throw new IllegalStateException("compile: the body was invoked off its owner thread");
          }
          // Closed before returning: the output vector holds its own references to the results.
          try (MLXScope traced = target.newChild();
              Arena tmp = Arena.ofConfined()) {
            MLXArray[] result = body.apply(unpack(in, traced));
            if (result == null) {
              throw new IllegalArgumentException("compile: body returned null");
            }
            MemorySegment[] handles = new MemorySegment[result.length];
            for (int i = 0; i < result.length; i++) {
              if (result[i] == null) {
                throw new IllegalArgumentException(
                    "compile: body's returned array[" + i + "] is null");
              }
              handles[i] = result[i].handle();
            }
            MemorySegment buf = NativeOps.copyHandlesInto(handles, tmp);
            NativeOps.checked(
                "compile", () -> mlx_h.mlx_vector_array_set_data(res, buf, handles.length));
          }
          return 0;
        } catch (Throwable t) {
          escaped = t;
          return 1;
        }
      }
    }

    private final Thread owner = Thread.currentThread();
    private final Upcall upcall;
    private final Holder holder;
    private final Cleaner.Cleanable cleanable;
    private boolean applying;
    private boolean closed;

    private Fn(Function<MLXArray[], MLXArray[]> body, boolean shapeless) {
      this.upcall = new Upcall(body);
      // Shared, not confined: the Cleaner thread must be able to free and close.
      Arena arena = Arena.ofShared();
      MemorySegment source = null;
      MemorySegment compiled = null;
      try {
        mlx_closure_new_func$fun.Function upcallFn = upcall::invoke;
        MemorySegment funcPtr = mlx_closure_new_func$fun.allocate(upcallFn, arena);
        // Statusless: failure shows only as a null ctx plus the error handler's message.
        NativeLoader.clearLastNativeError();
        source = mlx_h.mlx_closure_new_func(arena, funcPtr);
        if (mlx_closure_.ctx(source).address() == 0) {
          throw NativeOps.nativeFailure("mlx_closure_new_func");
        }
        // An empty placeholder by design; mlx_compile fills its ctx.
        compiled = mlx_h.mlx_closure_new(arena);
        MemorySegment out = compiled;
        MemorySegment in = source;
        NativeOps.checked("compile", () -> mlx_h.mlx_compile(out, in, shapeless));
        if (mlx_closure_.ctx(compiled).address() == 0) {
          throw new MLXException("compile: mlx_compile returned an empty closure");
        }
        this.holder = new Holder(arena, source, compiled);
        this.cleanable = CLEANER.register(this, holder::closeAll);
      } catch (Throwable t) {
        // The holder is registered last, so nothing else owns these yet. Compiled first, for the
        // same reason as Holder.closeAll().
        try {
          if (compiled != null) {
            mlx_h.mlx_closure_free(compiled);
          }
          if (source != null) {
            mlx_h.mlx_closure_free(source);
          }
          arena.close();
        } catch (Throwable cleanup) {
          t.addSuppressed(cleanup);
        }
        throw t;
      }
    }

    /**
     * Applies the function, allocating the outputs in {@code target}. Like any op, the outputs are
     * lazy. The inputs may belong to any open scope of this thread.
     *
     * <p>An exception thrown by the body during a trace is rethrown here unchanged, with the native
     * failure attached as suppressed; the function stays usable.
     *
     * @throws IllegalArgumentException if {@code target}, {@code inputs} or an input is null
     * @throws IllegalStateException if this function, {@code target} or an input is closed or
     *     belongs to another thread, or if called from within the function's own body
     * @throws MLXException if tracing or applying fails natively
     */
    public MLXArray[] apply(MLXScope target, MLXArray... inputs) {
      ensureIdle();
      if (target == null) {
        throw new IllegalArgumentException("compile.apply: target must not be null");
      }
      target.checkAccess();
      if (inputs == null) {
        throw new IllegalArgumentException("compile.apply: inputs must not be null");
      }
      MemorySegment[] handles = new MemorySegment[inputs.length];
      for (int i = 0; i < inputs.length; i++) {
        if (inputs[i] == null) {
          throw new IllegalArgumentException("compile.apply: inputs[" + i + "] is null");
        }
        handles[i] = inputs[i].handle();
      }
      applying = true;
      upcall.target = target;
      try (Arena tmp = Arena.ofConfined()) {
        MemorySegment in = MLX.newVectorArray(handles, tmp);
        MemorySegment out = mlx_h.mlx_vector_array_new(tmp);
        try {
          NativeOps.checked(
              "compile.apply", () -> mlx_h.mlx_closure_apply(out, holder.compiled, in));
          return unpack(out, target);
        } catch (MLXException nativeFailure) {
          rethrowEscaped(nativeFailure);
          throw nativeFailure;
        } finally {
          mlx_h.mlx_vector_array_free(in);
          mlx_h.mlx_vector_array_free(out);
        }
      } finally {
        applying = false;
        upcall.target = null;
        upcall.escaped = null;
        Reference.reachabilityFence(this);
      }
    }

    private void rethrowEscaped(MLXException nativeFailure) {
      Throwable escaped = upcall.escaped;
      if (escaped == null) {
        return;
      }
      escaped.addSuppressed(nativeFailure);
      if (escaped instanceof RuntimeException re) {
        throw re;
      }
      if (escaped instanceof Error e) {
        throw e;
      }
      throw new MLXException("compile: body threw a checked exception", escaped);
    }

    private static MLXArray[] unpack(MemorySegment vector, MLXScope target) {
      MLXArray[] out = new MLXArray[Math.toIntExact(mlx_h.mlx_vector_array_size(vector))];
      for (int i = 0; i < out.length; i++) {
        MemorySegment handle = mlx_h.mlx_array_new(target);
        final long index = i;
        NativeOps.checked("compile", () -> mlx_h.mlx_vector_array_get(handle, vector, index));
        out[i] = new MLXArray(target, handle);
      }
      return out;
    }

    /**
     * Releases the compiled function and its cache entries. Idempotent. Arrays it produced stay
     * valid, evaluated or not.
     *
     * @throws IllegalStateException if called from another thread or from within the body
     */
    @Override
    public void close() {
      checkThread();
      if (closed) {
        return;
      }
      if (applying) {
        throw new IllegalStateException("MLXCompile.Fn cannot be closed from within its own body");
      }
      closed = true;
      cleanable.clean();
    }

    /**
     * Returns whether the native closures and compile-cache entries have been released, either by
     * {@link #close()} or by the Cleaner. Safe to read from any thread; a {@code true} result means
     * the native frees have completed.
     */
    public boolean isReleased() {
      return holder.isClosed();
    }

    private void ensureIdle() {
      checkThread();
      if (closed) {
        throw new IllegalStateException("MLXCompile.Fn is closed");
      }
      if (applying) {
        throw new IllegalStateException("MLXCompile.Fn cannot be applied from within its own body");
      }
    }

    private void checkThread() {
      Thread current = Thread.currentThread();
      if (current != owner) {
        throw new IllegalStateException(
            "MLXCompile.Fn is confined to " + owner + " but was accessed from " + current);
      }
    }
  }
}
