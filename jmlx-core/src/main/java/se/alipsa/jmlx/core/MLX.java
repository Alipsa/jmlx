package se.alipsa.jmlx.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import se.alipsa.jmlx.ffi.NativeLoader;
import se.alipsa.jmlx.ffi.mlx_array_;
import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.ffi.mlx_vector_array_;
import se.alipsa.jmlx.memory.MLXScope;

/**
 * Static facade over the mlx-c ops used by this slice. Every op here only builds the lazy
 * computation graph; nothing runs on the GPU/CPU until {@link #eval}, {@link #asyncEval} (or the
 * implicit eval inside {@link MLXArray#toFloatArray()}) triggers it. See req/plans/initial-plan.md
 * §7, req/plans/phase3-plan.md and req/plans/phase4-plan.md §1.
 *
 * <p>req/plans/phase4-plan.md M0a split this class: it keeps array creation ({@code array}; {@code
 * zeros}/{@code ones}/ {@code full}/{@code arange} added in M0d), {@code eval}, {@code astype}
 * (added in M0c) and the default device/stream accessors; every other op moved to a sibling in this
 * package, split by kind -- {@link MLXOps} (elementwise/comparisons/reductions/{@code
 * matmul}/{@code inner}/{@code outer}), {@link MLXShape} ({@code reshape}/{@code
 * broadcastTo}/{@code squeeze}/{@code transpose}/{@code slice}), {@link MLXFast} (the {@code
 * fast.h} family: {@code rmsNorm}/{@code layerNorm}/{@code rope}/SDPA), {@link MLXQuant} ({@code
 * quantize}/{@code dequantize}/{@code quantizedMatmul}), {@link MLXRandom} ({@code seed}/{@code
 * normal}/{@code uniform}), {@link MLXGrad} (primitive-only autograd, {@code mlx_value_and_grad})
 * and {@link MLXIO} (req/plans/phase5-m1-plan.md: safetensors/GGUF checkpoint {@code load}/{@code
 * save}). This class does not delegate to them -- duplicating their javadoc here would double the
 * evidence base and let one copy go stale.
 *
 * <p>Every op's result is allocated in the innermost scope among every non-null {@code MLXArray}
 * operand it's given, not just its first ({@link NativeOps#scopeOf}, req/plans/phase4-plan.md §2)
 * -- superseding this class's own earlier "same scope as its first operand" rule as of M0b/M1. This
 * rule only applies to ops that compute a result from one or more {@code MLXArray} operands; two
 * other categories take a scope directly instead, and are not exceptions to it so much as outside
 * its premise or purpose:
 *
 * <ul>
 *   <li>Ops with no {@code MLXArray} operand to infer a scope from at all: the creation ops ({@link
 *       #array}, {@link #zeros}, {@link #ones}, {@link #full}, {@link #arange}), {@link
 *       MLXRandom#normal} and {@link MLXRandom#uniform}, {@link MLXGrad.Fn#apply}, and {@link
 *       MLXIO#loadSafetensors}/{@link MLXIO#loadGguf}, whose {@code target} is where the traced
 *       primals/grads (or loaded tensors) themselves land, not a result derived from an existing
 *       operand.
 *   <li>Explicit-target overloads that override {@code scopeOf}'s own answer for an operand that
 *       DOES exist: {@link #hoist}, {@link MLXShape#transpose(MLXArray, MLXScope)}, and {@link
 *       MLXQuant#quantizedMatmul(MLXArray, MLXArray, MLXArray, MLXArray, boolean, Integer, Integer,
 *       String, MLXScope)}, which let a caller push a result toward an ancestor or descendant scope
 *       instead (req/plans/phase4-plan.md §2 mitigation 1 -- see {@code Linear.forward}'s {@code
 *       transpose(W, x.scope())} for why; {@code QuantizedLinear.forward}'s own {@code
 *       quantizedMatmul(..., x.scope())} call is the same mitigation for a multi-operand op, added
 *       after the innermost-of-all-operands rule was found to leak on an "inverted" scope layout --
 *       req/plans/phase4-m4-plan.md's Amendment).
 * </ul>
 *
 * <p>{@link #defaultDevice()} is resolved once, lazily, from whatever mlx-c's own default device is
 * at first use, and cached for the process lifetime -- this slice does not expose device switching,
 * so there is no stale-cache hazard in practice. It lives in {@link NativeOps}, which every op
 * class (including this one, for {@code eval}) needs direct access to; this method is the public
 * read of that shared state, not a delegated op body.
 *
 * <p>Streams are <em>not</em> process-wide: MLX streams are thread-bound, so every op runs on the
 * stream of the {@link MLXScope} its result is allocated in, which is its owner thread's own stream
 * (see {@link MLXScope#stream()}).
 */
public final class MLX {

  private MLX() {}

  // Must run before any field below touches mlx_h: jextract binds each
  // downcall's method handle lazily, in a private per-function holder
  // class, the first time that function is actually called -- and that
  // first call fails unless the dylib is already loaded by then.
  // @EnabledIfNativeAvailable covers this for tests by construction; a
  // plain main() has nothing else that would call it first.
  static {
    NativeLoader.ensureLoaded();
  }

  /** Opaque {@code mlx_device} handle; valid for the process lifetime. */
  public static MemorySegment defaultDevice() {
    return NativeOps.defaultDevice();
  }

  /**
   * Creates a FLOAT32 array in {@code scope} from row-major {@code data} laid out as {@code shape}.
   */
  public static MLXArray array(MLXScope scope, float[] data, int[] shape) {
    return array(scope, data, 0, data.length, shape);
  }

  /**
   * Creates a FLOAT32 array in {@code scope} from the {@code length} elements of {@code data}
   * starting at {@code offset} (a contiguous prefix view, copied without building an intermediate
   * Java array), laid out as {@code shape}.
   */
  public static MLXArray array(MLXScope scope, float[] data, int offset, int length, int[] shape) {
    long expected = 1;
    for (int dim : shape) {
      expected *= dim;
    }
    if (expected != length) {
      throw new IllegalArgumentException(
          "shape "
              + java.util.Arrays.toString(shape)
              + " (size "
              + expected
              + ") does not match data length "
              + length);
    }
    java.util.Objects.checkFromIndexSize(offset, length, data.length);
    try (Arena tmp = Arena.ofConfined()) {
      // The element-layout allocation guarantees the alignment the JAVA_FLOAT copy requires.
      MemorySegment nativeData = tmp.allocate(ValueLayout.JAVA_FLOAT, length);
      MemorySegment.copy(data, offset, nativeData, ValueLayout.JAVA_FLOAT, 0, length);
      MemorySegment nativeShape = tmp.allocateFrom(ValueLayout.JAVA_INT, shape);
      // mlx_array_new_data has no status return: on failure it calls
      // the error handler and hands back a struct with a null ctx
      // (native/scratch/mlx-c/mlx/c/array.cpp:238-251), instead of
      // anything checked() can see. Detect that explicitly rather than
      // letting the failure surface far from its cause, the first time
      // something dereferences the empty handle.
      NativeLoader.clearLastNativeError();
      MemorySegment handle =
          mlx_h.mlx_array_new_data(
              scope, nativeData, nativeShape, shape.length, mlx_h.MLX_FLOAT32());
      if (mlx_array_.ctx(handle).address() == 0) {
        throw NativeOps.nativeFailure("mlx_array_new_data");
      }
      return new MLXArray(scope, handle);
    }
  }

  /**
   * Creates an INT32 array in {@code scope} from row-major {@code data} laid out as {@code shape}.
   */
  public static MLXArray array(MLXScope scope, int[] data, int[] shape) {
    long expected = 1;
    for (int dim : shape) {
      expected *= dim;
    }
    if (expected != data.length) {
      throw new IllegalArgumentException(
          "shape "
              + java.util.Arrays.toString(shape)
              + " (size "
              + expected
              + ") does not match data length "
              + data.length);
    }
    try (Arena tmp = Arena.ofConfined()) {
      MemorySegment nativeData = tmp.allocateFrom(ValueLayout.JAVA_INT, data);
      MemorySegment nativeShape = tmp.allocateFrom(ValueLayout.JAVA_INT, shape);
      // Same statusless-failure hazard as the float[] overload above.
      NativeLoader.clearLastNativeError();
      MemorySegment handle =
          mlx_h.mlx_array_new_data(scope, nativeData, nativeShape, shape.length, mlx_h.MLX_INT32());
      if (mlx_array_.ctx(handle).address() == 0) {
        throw NativeOps.nativeFailure("mlx_array_new_data");
      }
      return new MLXArray(scope, handle);
    }
  }

  /** Creates a {@code shape}-shaped {@code dtype} array of zeros in {@code scope}. */
  public static MLXArray zeros(MLXScope scope, int[] shape, DType dtype) {
    MemorySegment res = mlx_h.mlx_array_new(scope);
    try (Arena tmp = Arena.ofConfined()) {
      MemorySegment nativeShape = tmp.allocateFrom(ValueLayout.JAVA_INT, shape);
      NativeOps.checked(
          "zeros",
          () ->
              mlx_h.mlx_zeros(res, nativeShape, shape.length, dtype.nativeValue(), scope.stream()));
    }
    return new MLXArray(scope, res);
  }

  /** Creates a {@code shape}-shaped {@code dtype} array of ones in {@code scope}. */
  public static MLXArray ones(MLXScope scope, int[] shape, DType dtype) {
    MemorySegment res = mlx_h.mlx_array_new(scope);
    try (Arena tmp = Arena.ofConfined()) {
      MemorySegment nativeShape = tmp.allocateFrom(ValueLayout.JAVA_INT, shape);
      NativeOps.checked(
          "ones",
          () ->
              mlx_h.mlx_ones(res, nativeShape, shape.length, dtype.nativeValue(), scope.stream()));
    }
    return new MLXArray(scope, res);
  }

  /**
   * Creates a {@code shape}-shaped {@code dtype} array filled with {@code value}, in {@code scope}.
   * Not a pure creation op (req/plans/phase4-plan.md §3): {@code mlx_full}'s fill value is itself
   * an {@code mlx_array} (upstream {@code ops.h:437-443}), so {@code value} first becomes a
   * throwaway scalar via mlx-c's own statusless {@code mlx_array_new_bool}/{@code _int}/{@code
   * _float32} (picked by {@code dtype}) -- the same null-ctx-on-failure hazard {@link #array}
   * already handles -- and that scalar is freed in a {@code finally}, since {@code mlx_full} only
   * reads it, it does not adopt it.
   *
   * <p>Rejects a {@code value} unrepresentable in {@code dtype} when {@code dtype == UINT32}: that
   * branch funnels through {@code mlx_array_new_float32} and lets mlx narrow the float32 scalar to
   * {@code uint32_t} itself, and per [conv.fpint]/1 a float-to-integer conversion is undefined
   * behaviour whenever the truncated value does not fit the target type -- not only for negatives,
   * but also for {@code NaN} and any value {@code >= 2^32}. {@code INT32} has no equivalent hole:
   * its branch narrows via Java's own {@code (int) value} cast first, which JLS 5.1.3 defines as
   * saturating with {@code NaN -> 0}, before the value ever reaches native.
   */
  public static MLXArray full(MLXScope scope, int[] shape, float value, DType dtype) {
    if (dtype == DType.UINT32 && !(value >= 0 && value < 4294967296f)) {
      throw new IllegalArgumentException("full: value " + value + " cannot fill a UINT32 array");
    }
    try (Arena tmp = Arena.ofConfined()) {
      // Same statusless-failure hazard as MLX.array's overloads: these
      // constructors signal failure only via the error handler plus a
      // null-ctx return, not a status checked() can see.
      NativeLoader.clearLastNativeError();
      MemorySegment scalar =
          switch (dtype) {
            case BOOL -> mlx_h.mlx_array_new_bool(tmp, value != 0f);
            case INT32 -> mlx_h.mlx_array_new_int(tmp, (int) value);
            default -> mlx_h.mlx_array_new_float32(tmp, value);
          };
      if (mlx_array_.ctx(scalar).address() == 0) {
        throw NativeOps.nativeFailure("full: mlx_array_new_" + dtype);
      }
      try {
        MemorySegment nativeShape = tmp.allocateFrom(ValueLayout.JAVA_INT, shape);
        MemorySegment res = mlx_h.mlx_array_new(scope);
        NativeOps.checked(
            "full",
            () ->
                mlx_h.mlx_full(
                    res, nativeShape, shape.length, scalar, dtype.nativeValue(), scope.stream()));
        return new MLXArray(scope, res);
      } finally {
        mlx_h.mlx_array_free(scalar);
      }
    }
  }

  /**
   * Creates a {@code dtype} array in {@code scope} counting from {@code start} to {@code stop}
   * (exclusive) by {@code step}.
   *
   * <p>Rejects {@code step == 0} in Java with {@link IllegalArgumentException}: the pinned MLX
   * 0.32.4 rejects the same case ({@code "[arange] step must be nonzero."}), but only after its
   * bool-dtype, NaN and infinite-{@code start}/{@code stop} checks, and through the native error
   * path as {@link MLXException} rather than as a typed Java rejection.
   */
  public static MLXArray arange(
      MLXScope scope, double start, double stop, double step, DType dtype) {
    if (step == 0) {
      throw new IllegalArgumentException("arange: step must not be 0");
    }
    MemorySegment res = mlx_h.mlx_array_new(scope);
    NativeOps.checked(
        "arange",
        () -> mlx_h.mlx_arange(res, start, stop, step, dtype.nativeValue(), scope.stream()));
    return new MLXArray(scope, res);
  }

  /**
   * Lifts {@code a} into {@code target}, which must be {@code a}'s own scope or an ancestor of it.
   * Copy, not move: after the scope that owns {@code a} closes, use the returned array and never
   * {@code a} again.
   *
   * <p>Safe even though {@code a}'s scope may close immediately after: an mlx {@code ArrayDesc}
   * owns its graph inputs <em>by value</em>, and each {@code array} is a {@code
   * shared_ptr<ArrayDesc>}, so the returned array holds a refcount on every input's descriptor.
   * Freeing {@code a}'s own handle only decrements a refcount; it cannot touch the graph the lifted
   * output still references (req/plans/phase4-plan.md §2, Research findings).
   *
   * <p>{@code target == a.scope()} is legal and returns {@code a} itself -- {@code isAncestorOf} is
   * reflexive. Deliberately identity, not a copy, in that case: source and target are the same
   * scope, so both handles would die together anyway, and an unconditional hoist in a loop would
   * otherwise accumulate one fresh handle per iteration in the target scope. Consequence: in the
   * reflexive case the result <em>aliases</em> the argument, so closing one closes the other.
   */
  public static MLXArray hoist(MLXArray a, MLXScope target) {
    MLXScope source = a.scope();
    if (!target.isAncestorOf(source)) {
      throw new IllegalArgumentException(
          "hoist: target must be a's own scope or an ancestor of it");
    }
    if (target == source) {
      return a;
    }
    MemorySegment lifted = mlx_h.mlx_array_new(target);
    NativeOps.checked("hoist", () -> mlx_h.mlx_array_set(lifted, a.handle()));
    return new MLXArray(target, lifted);
  }

  /**
   * Casts {@code a} to {@code dtype} (mlx-c's {@code mlx_astype}), allocating the result into
   * {@code a}'s own scope. See req/plans/phase4-plan.md §4: this is what lets {@link
   * MLXArray#toFloatArray()} read back {@code FLOAT16}/ {@code BFLOAT16} arrays, and what makes a
   * mixed inexact/exact {@link MLXOps#matmul} pair reachable rather than a case this facade could
   * only assert was impossible.
   */
  public static MLXArray astype(MLXArray a, DType dtype) {
    MLXScope scope = a.scope();
    MemorySegment res = mlx_h.mlx_array_new(scope);
    NativeOps.checked(
        "astype", () -> mlx_h.mlx_astype(res, a.handle(), dtype.nativeValue(), scope.stream()));
    return new MLXArray(scope, res);
  }

  /**
   * {@code hoist(a, a.scope().parent())}. Throws {@link IllegalStateException} for an array in a
   * root scope -- deliberately not a {@link NullPointerException} from an unchecked {@code
   * parent()} dereference.
   */
  public static MLXArray keep(MLXArray a) {
    MLXScope parent = a.scope().parent();
    if (parent == null) {
      throw new IllegalStateException("MLXScope has no parent");
    }
    return hoist(a, parent);
  }

  // Not code evaluation: mirrors mlx-c's mlx_eval, which forces every
  // lazily-built computation graph reachable from `arrays` to actually run
  // on device, in a single scheduling pass rather than one pass per array.
  /**
   * Explicitly triggers computation for the given arrays, via a single {@code mlx_eval} over an
   * {@code mlx_vector_array} rather than one {@code mlx_array_eval} per array. This schedules all N
   * graphs before waiting on any of them, so all N sets of intermediates are live simultaneously,
   * in principle at the cost of peak memory relative to evaluating one array at a time (which would
   * let each graph's temporaries be released before the next begins). In practice, per
   * req/plans/phase3-plan.md §4, that effect was measured as unobservable through this facade's
   * ownership model: every op result -- intermediate or final -- is registered with its {@link
   * MLXScope} the instant the op is invoked and is only freed at scope close, regardless of eval
   * strategy, so nothing this facade builds is ever eligible for differential early free. Two
   * rounds of measurement (single-op and multi-op lazy chains, 6 trials total) found a delta of
   * exactly 0 bytes. The underlying native-level tradeoff remains real in principle for mlx-c
   * graphs whose intermediates are <em>not</em> independently referenced by anything outside the
   * graph, but that case wasn't -- and structurally couldn't be -- exercised by this facade's
   * measurement.
   *
   * <p>There is deliberately no same-scope check here (unlike {@code binaryOp}): {@code eval}
   * allocates no result, so there is no "which scope owns the output" question to settle, and
   * evaluating arrays from two scopes on one thread is legitimate.
   *
   * <p>On failure, re-runs the per-array {@code mlx_array_eval} loop to identify the first array
   * whose own evaluation reproduces the failure -- the one diagnostic the joint form loses -- and
   * rethrows with that array's index; if the re-run cannot reproduce the failure, the original
   * exception is rethrown unchanged rather than masked.
   */
  public static void eval(MLXArray... arrays) {
    int n = arrays.length;
    if (n == 0) {
      return;
    }
    // Pass 1 CAPTURES; it does not merely touch. handle() is thread-checked
    // (MLXArray.ensureOpen() -> MLXScope.checkAccess()), so this both
    // validates every array up front and yields the segments the copy loop
    // below uses -- the "cannot throw mid-build" invariant then holds by
    // construction rather than by reading each handle a second time.
    MemorySegment[] handles = new MemorySegment[n];
    for (int i = 0; i < n; i++) {
      handles[i] = arrays[i].handle();
    }
    try (Arena tmp = Arena.ofConfined()) {
      MemorySegment vec = newVectorArray(handles, tmp);
      try {
        NativeOps.checked("eval", () -> mlx_h.mlx_eval(vec));
      } catch (MLXException e) {
        // Restores the per-array attribution the joint eval loses, by
        // re-evaluating the INDIVIDUAL handles via mlx_array_eval, not the
        // vector (which is exactly what failed). Its position relative to
        // the finally below is immaterial: it only touches `handles`, which
        // are segments owned by each array's own MLXScope, not `vec` or
        // `tmp` -- it would be equally correct after either was released.
        throw attributeEvalFailure(e, handles);
      } finally {
        mlx_h.mlx_vector_array_free(vec);
      }
    }
  }

  /**
   * Enqueues evaluation of {@code arrays} and returns without waiting for it. It promises neither
   * host-visible values nor successful completion. Empty input is a no-op. The inputs, outputs and
   * their scopes may be closed while the work is pending.
   *
   * <p>Success is known only after the outputs have been evaluated (for example by {@link #eval})
   * <em>and</em> {@link #synchronize} has returned; {@code eval} alone can return normally after a
   * failure. The contract for a caller:
   *
   * <ul>
   *   <li>A pending failure may be raised by any later evaluation on this thread, including the
   *       read of an earlier, unrelated array.
   *   <li>After this method throws, never evaluate or read {@code arrays}, or anything built from
   *       them: doing so can block indefinitely. A later clean {@code synchronize} does not show
   *       that they were written.
   *   <li>Run no CPU-stream operation (such as {@link MLXIO}) on this thread between an enqueue and
   *       its {@code synchronize}: it can clear the pending cause, and the failure can then go
   *       unreported.
   * </ul>
   *
   * @throws IllegalArgumentException if {@code arrays} or an element is null; nothing is submitted
   * @throws IllegalStateException if an array is closed or belongs to another thread; nothing is
   *     submitted
   * @throws MLXException if submission fails, or an earlier pending failure surfaces
   */
  public static void asyncEval(MLXArray... arrays) {
    if (arrays == null) {
      throw new IllegalArgumentException("asyncEval: arrays must not be null");
    }
    MemorySegment[] handles = new MemorySegment[arrays.length];
    for (int i = 0; i < arrays.length; i++) {
      if (arrays[i] == null) {
        throw new IllegalArgumentException("asyncEval: arrays[" + i + "] is null");
      }
      handles[i] = arrays[i].handle();
    }
    if (handles.length == 0) {
      return;
    }
    try (Arena tmp = Arena.ofConfined()) {
      MemorySegment vec = newVectorArray(handles, tmp);
      try {
        NativeOps.checked("asyncEval", () -> mlx_h.mlx_async_eval(vec));
      } finally {
        mlx_h.mlx_vector_array_free(vec);
      }
    }
  }

  /**
   * Waits for the work submitted on {@code scope}'s stream, then on the default CPU stream, and
   * raises any failure of it. Both streams are drained even if the first drain fails; the first
   * failure is thrown, and a later one is attached to it as suppressed. See {@link #asyncEval} for
   * the completion contract.
   *
   * @throws IllegalArgumentException if {@code scope} is null
   * @throws IllegalStateException if {@code scope} is closed or belongs to another thread
   * @throws MLXException if submitted work failed
   */
  public static void synchronize(MLXScope scope) {
    if (scope == null) {
      throw new IllegalArgumentException("synchronize: scope must not be null");
    }
    MemorySegment stream = scope.stream();
    MLXException failure = null;
    // The scope's stream first: its drain must observe a failed command buffer before the CPU drain
    // clears the cause that buffer refers to.
    for (MemorySegment s : new MemorySegment[] {stream, NativeOps.DEFAULT_CPU_STREAM}) {
      try {
        NativeOps.checked("synchronize", () -> mlx_h.mlx_synchronize(s));
      } catch (MLXException e) {
        if (failure == null) {
          failure = e;
        } else {
          failure.addSuppressed(e);
        }
      }
    }
    if (failure != null) {
      throw failure;
    }
  }

  /**
   * Builds an {@code mlx_vector_array} over {@code handles}, backed by a raw struct-array copy
   * allocated from {@code allocator}. Shared by {@link #eval} and {@link #asyncEval};
   * package-private (not {@code private}) since {@link MLXGrad} and {@link MLXCompile} build the
   * same shape of input vector for their closure applications (req/plans/phase4-plan.md §6).
   *
   * <p>{@code allocator} MUST be a confined {@link Arena} (never an {@link MLXScope}): the vector's
   * backing struct array is not an {@code mlx_array} this method's caller will ever hand to {@code
   * mlx_array_free}, so allocating it through a scope would corrupt that scope's handle-tracking
   * invariant -- a wrong-type delete, not a caught exception.
   */
  static MemorySegment newVectorArray(MemorySegment[] handles, Arena allocator) {
    MemorySegment buf = NativeOps.copyHandlesInto(handles, allocator);
    // mlx_vector_array_new_data is statusless and returns a null-ctx struct
    // on failure (vector.cpp:41-54), the same hazard class MLX.array already
    // handles above. clearLastNativeError() must run immediately before this
    // call, not just before mlx_eval below, for the reason given in
    // NativeOps.checked's javadoc: some entry points fire the error handler
    // without a status for checked() to see.
    NativeLoader.clearLastNativeError();
    MemorySegment vec = mlx_h.mlx_vector_array_new_data(allocator, buf, handles.length);
    // size == 0 returns a non-null ctx (vector.cpp:45 heap-allocates an
    // empty std::vector), so this check will not misfire on eval()'s empty
    // varargs case -- but eval() never reaches here for n == 0 regardless,
    // since it returns before capturing handles.
    if (mlx_vector_array_.ctx(vec).address() == 0) {
      throw NativeOps.nativeFailure("mlx_vector_array_new_data");
    }
    return vec;
  }

  /**
   * Re-runs the per-array {@code mlx_array_eval} loop to name the offender after the joint {@code
   * mlx_eval} above failed; rethrows {@code original} unchanged if the re-run cannot reproduce the
   * failure, so this never masks the error it is trying to describe. When the re-run does reproduce
   * it, the returned exception's message folds in the per-array native text (not just its index) so
   * it is visible from {@code getMessage()} without navigating {@code getCause()}, and {@code
   * original} -- the joint failure that triggered this re-run -- is attached as a suppressed
   * exception rather than discarded.
   */
  private static MLXException attributeEvalFailure(MLXException original, MemorySegment[] handles) {
    for (int i = 0; i < handles.length; i++) {
      // `h`, not handles[i], inside the lambda: checked() takes an
      // IntSupplier, and the loop counter is mutated each iteration, so
      // capturing it directly is "local variables referenced from a lambda
      // expression must be final or effectively final". `i` in the message
      // below is fine -- string concatenation is not a capture.
      final MemorySegment h = handles[i];
      try {
        NativeOps.checked(() -> mlx_h.mlx_array_eval(h));
      } catch (MLXException perArray) {
        MLXException attributed =
            new MLXException("eval: array[" + i + "] failed: " + perArray.getMessage(), perArray);
        attributed.addSuppressed(original);
        return attributed;
      }
    }
    return original;
  }
}
