package se.alipsa.jmlx.models;

import se.alipsa.jmlx.core.MLXArray;

/** Package test and diagnostic observation seam for execution decisions and speculative overlap. */
@FunctionalInterface
interface DecodeExecutionObserver {

  /**
   * Reports the requested and effective {@code asyncDecode} flags once per generation call. {@code
   * fallbackReason} is null when async decode was not requested or when it ran effectively.
   */
  void onDecision(boolean requestedAsync, boolean effectiveAsync, String fallbackReason);

  /**
   * Called immediately after a speculative successor has been enqueued, before the current step's
   * token is materialized. {@code loopStep} is the zero-based loop iteration whose kept token is
   * {@code previousToken}; the successor produces token index {@code loopStep + 1}.
   */
  default void onSuccessorEnqueued(int loopStep, MLXArray previousToken) {}

  /**
   * Reports the requested and effective {@code compiledActivations} flags once per generation call.
   * {@code fallbackReason} is null when compiled activations were not requested or when the model
   * qualifies; {@code effectiveCompiled} is true only when a compiled function is actually used, so
   * a qualified {@code maxNewTokens() == 0} request reports {@code (true, false, null)}. Paths that
   * ignore request execution options altogether do not call this.
   */
  default void onCompiledDecision(
      boolean requestedCompiled, boolean effectiveCompiled, String fallbackReason) {}
}
