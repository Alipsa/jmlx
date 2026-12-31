package se.alipsa.jmlx.models;

import java.util.List;
import java.util.Objects;

/**
 * Generation aborted after it started because output decoding, a token listener or a speculative
 * pipeline step failed. Stages are {@code "listener"}, {@code "output decoder"}, {@code "output
 * decoder finish"} and {@code "speculative step"} (the last carrying a native {@link
 * se.alipsa.jmlx.core.MLXException} cause for a lost kept token or a failed drain after EOS, stop
 * or cancellation).
 */
public final class GenerationAbortedException extends IllegalStateException {
  private final List<Integer> promptTokenIds;
  private final List<Integer> generatedTokenIds;
  private final String stage;
  private final Integer failingTokenId;

  GenerationAbortedException(
      List<Integer> promptTokenIds, List<Integer> generatedTokenIds, RuntimeException cause) {
    this(promptTokenIds, generatedTokenIds, "listener", null, cause);
  }

  GenerationAbortedException(
      List<Integer> promptTokenIds,
      List<Integer> generatedTokenIds,
      String stage,
      Integer failingTokenId,
      RuntimeException cause) {
    super(
        "generation "
            + stage
            + " aborted after prompt length "
            + promptTokenIds.size()
            + " and "
            + generatedTokenIds.size()
            + " generated token(s)"
            + (failingTokenId == null ? "" : "; failing token " + failingTokenId),
        cause);
    this.promptTokenIds = List.copyOf(Objects.requireNonNull(promptTokenIds, "promptTokenIds"));
    this.generatedTokenIds =
        List.copyOf(Objects.requireNonNull(generatedTokenIds, "generatedTokenIds"));
    this.stage = Objects.requireNonNull(stage, "stage");
    this.failingTokenId = failingTokenId;
  }

  /**
   * Prompt token IDs for the aborted generation — always the original, unexpanded prompt IDs (see
   * {@link GenerationResult#promptTokenIds()}), never a vision model's expanded marker sequence.
   */
  public List<Integer> promptTokenIds() {
    return promptTokenIds;
  }

  /**
   * Generated token IDs emitted before the abort: for listener failures this includes the selected
   * token whose listener callback may have failed; for {@code "speculative step"} failures it is
   * the prefix already emitted (no lost kept token or uncommitted speculative token is assumed).
   */
  public List<Integer> generatedTokenIds() {
    return generatedTokenIds;
  }

  /** Stage that failed after generation started. */
  public String stage() {
    return stage;
  }

  /** Token whose decoding failed, or null for listener and speculative-step failures. */
  public Integer failingTokenId() {
    return failingTokenId;
  }
}
