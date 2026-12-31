package se.alipsa.jmlx.models;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;
import se.alipsa.jmlx.core.MLXArray;

/** Test-only bridge exposing package-private decode execution observation to WP3 probes. */
public final class Phase91Wp3Bridge {
  private Phase91Wp3Bridge() {}

  /** Outcome of one observed generation: result, overlap steps and submission counters. */
  public record Observation(
      GenerationResult result,
      List<Integer> overlapLoopSteps,
      int successorsSubmitted,
      boolean effectiveAsync,
      String fallbackReason) {}

  /** Runs one generation with temporary observation hooks and restores no-observer state. */
  public static Observation runObserved(
      DecoderModel model, GenerationRequest request, Function<MLXArray, Boolean> tokenAvailable) {
    List<Integer> overlapSteps = new ArrayList<>();
    int[] successors = {0};
    boolean[] effective = {false};
    String[] fallback = {null};
    model.setDecodeExecutionObserverForTest(
        new DecodeExecutionObserver() {
          @Override
          public void onDecision(boolean requestedAsync, boolean effectiveAsync, String reason) {
            effective[0] = effectiveAsync;
            fallback[0] = reason;
          }

          @Override
          public void onSuccessorEnqueued(int loopStep, MLXArray previousToken) {
            successors[0]++;
            if (!tokenAvailable.apply(previousToken)) {
              overlapSteps.add(loopStep);
            }
          }
        });
    try {
      GenerationResult result = model.generate(request, ignored -> {});
      return new Observation(
          result, List.copyOf(overlapSteps), successors[0], effective[0], fallback[0]);
    } finally {
      model.setDecodeExecutionObserverForTest(null);
    }
  }
}
