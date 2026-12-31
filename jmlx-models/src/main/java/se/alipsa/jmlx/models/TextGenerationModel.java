package se.alipsa.jmlx.models;

import java.util.function.Consumer;

/**
 * Public local text-generation API. Native work runs only on the generation scope's owner thread.
 */
public interface TextGenerationModel extends AutoCloseable {
  /** Returns stable metadata without exposing an architecture-specific configuration type. */
  ModelMetadata metadata();

  /**
   * Generates tokens and synchronously sends token events followed by one terminal event to {@code
   * listener}. EOS has precedence when a token belongs to both EOS and stop sets. For legacy
   * compatibility, an EOS ID remains in {@link GenerationResult#generatedTokenIds()} and is sent as
   * a token event; an explicit stop-token ID is excluded from both. If a token listener throws,
   * generation aborts, its native scopes are closed, and a {@link GenerationAbortedException}
   * exposes the partial token sequence; no terminal event is sent after that listener failure. A
   * terminal-listener exception is logged because generation has already completed and its result
   * remains available. Sampling is request-local and requires an explicit seed; when requested,
   * token-event and result log probabilities describe the selected token after every policy filter.
   *
   * <p>{@link DecodeExecutionOptions#asyncDecode()} requests bounded pipelined decode only for its
   * qualified single-request scope; all other callers and combinations run synchronously. In that
   * pipelined scope a speculative native failure fails the request with {@link
   * GenerationAbortedException} (stage {@code "speculative step"}) and no terminal event, including
   * after EOS, stop or cancellation. Implementations outside that scope ignore the request flags
   * and run synchronously. {@link DecodeExecutionOptions#compiledActivations()} is qualified only
   * for direct {@link DecoderModel#generate} calls on dense SiLU models and runs uncompiled on
   * non-SiLU or MoE models (logged at DEBUG); other implementations ignore it.
   */
  GenerationResult generate(GenerationRequest request, Consumer<GenerationEvent> listener);

  /**
   * Closes resources owned directly by this model. Checkpoint weights stay owned by the
   * caller-owned scope. Implementations without owned native closures have a no-op {@code close()};
   * {@link DecoderModel} also releases any lazily created compiled activation function: immediately
   * on the model's thread, deferred until generation returns if called from a listener inside
   * generation, or via the Cleaner backstop (by dropping its reference) when called from another
   * thread. {@code DecoderModel.close()} does not throw.
   */
  @Override
  default void close() {}
}
