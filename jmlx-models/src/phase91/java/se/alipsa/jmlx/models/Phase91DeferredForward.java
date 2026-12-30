package se.alipsa.jmlx.models;

import java.util.List;
import se.alipsa.jmlx.core.MLXArray;
import se.alipsa.jmlx.nn.KVCache;

/**
 * Probe-only access to a forward pass without its step-boundary evaluation, so that the WP1
 * pipeline probe can enqueue the whole pass asynchronously.
 */
public final class Phase91DeferredForward {
  private Phase91DeferredForward() {}

  /**
   * Builds the logits and cache updates without evaluating them. The caller must evaluate or
   * discard both. The model's evaluating boundary is restored before this returns.
   */
  public static MLXArray forward(DecoderModel model, MLXArray tokenIds, List<KVCache> caches) {
    model.setStepBoundaryEvaluatorForTest(arrays -> {});
    try {
      return model.forward(tokenIds, caches);
    } finally {
      model.setStepBoundaryEvaluatorForTest(StepBoundaryEvaluator.NATIVE);
    }
  }
}
