package se.alipsa.jmlx.models;

import java.util.Objects;

/**
 * Per-request execution preferences for optional decode optimizations. Both options default to
 * {@code false} until their benchmark acceptance gates pass (Phase 9.1 WP5).
 *
 * <p>Options express a request, not a promise that an unqualified path executes the optimized mode.
 * The qualified scope of {@code asyncDecode} in this milestone slice is a direct {@link
 * DecoderModel#generate} call on a plain decoder model with {@code maxNewTokens() > 1}, greedy
 * selection ({@code temperature == 0}), neutral penalties ({@code repetitionPenalty == 1}, {@code
 * frequencyPenalty == 0}, {@code presencePenalty == 0}), no log probabilities, FULL (non-evicting)
 * cache retention and a cache capacity of at least {@code prompt length + maxNewTokens - 1}
 * (unbounded FULL is allowed), and the model's default native step boundary. A tighter bounded FULL
 * capacity is rejected up front with {@link IllegalArgumentException}, just as for synchronous
 * decode.
 *
 * <p>On a direct {@link DecoderModel#generate} call with {@code asyncDecode} requested, every other
 * policy or budget combination stays on its synchronous path and logs one fallback message per call
 * at {@link System.Logger.Level#DEBUG} on logger {@code se.alipsa.jmlx.models.DecoderModel} (under
 * {@link java.util.logging} that is level {@code FINE}): sampled generation, non-neutral penalties,
 * log probabilities, sliding-window retention, {@code maxNewTokens() <= 1} and non-default step
 * boundaries. Scheduler cohorts (which always run synchronously here and therefore have one
 * effective option set per cohort) and the non-{@link DecoderModel} implementations
 * (vision-language models, T5 and Qwen3.5) ignore these options entirely: they run synchronously
 * without computing or logging a fallback reason. An explicitly requested pipelined step is never
 * reused in a cache after it is discarded: each pipelined request owns a fresh cache set that
 * closes with the request.
 *
 * <p>{@code compiledActivations} requests Phase 9.1 WP4's shapeless compiled SiLU gate-and-up
 * elementwise function on a direct {@link DecoderModel#generate} call. Its qualified scope is a
 * dense (non-MoE) model whose MLP activation is {@code Activation.SILU} (Llama, Qwen2, dense Qwen3,
 * Mistral, Phi-3); it applies on both the synchronous and the pipelined path (so {@code
 * asyncDecode} and {@code compiledActivations} can be combined independently). A non-SiLU
 * activation (such as Gemma's GELU) or an MoE model (Mixtral, preserving MoE routing) runs
 * uncompiled and logs one fallback message per call at {@link System.Logger.Level#DEBUG} on logger
 * {@code se.alipsa.jmlx.models.DecoderModel}. Each compiled model owns one shapeless {@link
 * se.alipsa.jmlx.nn.CompiledSwiGLU} created on its scope's thread with a bounded signature set and
 * released by {@link DecoderModel#close()} (or its Cleaner backstop). A {@code maxNewTokens() == 0}
 * request has no activation step, so it runs without creating or applying the function. Scheduler
 * cohorts, non-{@code DecoderModel} implementations, public {@code forward} calls and internal
 * {@code runStepLoop} callers ignore {@code compiledActivations} and stay uncompiled. Instances are
 * immutable.
 */
public final class DecodeExecutionOptions {
  private static final DecodeExecutionOptions DEFAULTS = new DecodeExecutionOptions(false, false);

  private final boolean asyncDecode;
  private final boolean compiledActivations;

  private DecodeExecutionOptions(boolean asyncDecode, boolean compiledActivations) {
    this.asyncDecode = asyncDecode;
    this.compiledActivations = compiledActivations;
  }

  /** Returns the default options (both flags {@code false} during Phase 9.1 development). */
  public static DecodeExecutionOptions defaults() {
    return DEFAULTS;
  }

  /** Returns options with both optimizations disabled. */
  public static DecodeExecutionOptions synchronous() {
    return DEFAULTS;
  }

  /** Returns whether asynchronous pipelined decode is requested. */
  public boolean asyncDecode() {
    return asyncDecode;
  }

  /** Returns whether compiled activation functions are requested. */
  public boolean compiledActivations() {
    return compiledActivations;
  }

  /** Returns a copy of these options with {@code asyncDecode} set to {@code enabled}. */
  public DecodeExecutionOptions withAsyncDecode(boolean enabled) {
    return new DecodeExecutionOptions(enabled, compiledActivations);
  }

  /** Returns a copy of these options with {@code compiledActivations} set to {@code enabled}. */
  public DecodeExecutionOptions withCompiledActivations(boolean enabled) {
    return new DecodeExecutionOptions(asyncDecode, enabled);
  }

  @Override
  public boolean equals(Object other) {
    return other instanceof DecodeExecutionOptions that
        && asyncDecode == that.asyncDecode
        && compiledActivations == that.compiledActivations;
  }

  @Override
  public int hashCode() {
    return Objects.hash(asyncDecode, compiledActivations);
  }

  @Override
  public String toString() {
    return "DecodeExecutionOptions[asyncDecode="
        + asyncDecode
        + ", compiledActivations="
        + compiledActivations
        + "]";
  }
}
