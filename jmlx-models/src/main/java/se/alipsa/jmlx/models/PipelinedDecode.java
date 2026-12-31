package se.alipsa.jmlx.models;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.function.Consumer;
import java.util.function.UnaryOperator;
import se.alipsa.jmlx.core.MLX;
import se.alipsa.jmlx.core.MLXArray;
import se.alipsa.jmlx.core.MLXException;
import se.alipsa.jmlx.core.MLXShape;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.nn.CompiledSwiGLU;
import se.alipsa.jmlx.nn.KVCache;
import se.alipsa.jmlx.nn.KVCachePolicy;
import se.alipsa.jmlx.tokenizer.HfTokenizer;
import se.alipsa.jmlx.tokenizer.IncrementalTokenDecoder;
import se.alipsa.jmlx.tokenizer.TokenizerException;

/**
 * Single-request bounded pipelined greedy decode (Phase 9.1 WP3 first slice). Keeps at most one
 * speculative successor forward in flight ahead of the token being read on the host, carrying the
 * device token array into the next forward. Every request builds a fresh cache set in its own
 * generation scope: a discarded speculative append is never reused. No CPU-stream operation runs
 * between an enqueue and its stream drain. Only a rejected {@code asyncEval} (or a failed read of
 * the kept token after it) loses the kept token and aborts with {@code "speculative step"}. A
 * failure building a successor before {@code asyncEval} — native or non-native — means no successor
 * was submitted: the kept token is materialized first (a read failure there is primary), emitted,
 * and if it stops the loop (EOS, stop or cancellation) the request finishes normally as the
 * synchronous loop would without ever building that successor; otherwise the original build failure
 * is rethrown unchanged.
 */
final class PipelinedDecode {
  static final String FALLBACK_SAMPLING = "sampling temperature > 0";
  static final String FALLBACK_PENALTIES = "non-neutral penalties";
  static final String FALLBACK_LOG_PROBABILITIES = "log probabilities requested";
  static final String FALLBACK_CACHE_POLICY = "non-FULL cache retention";
  static final String FALLBACK_TOKEN_BUDGET = "maxNewTokens <= 1";
  static final String FALLBACK_STEP_BOUNDARY = "non-default step boundary evaluator";
  static final String SPECULATIVE_STAGE = "speculative step";

  private static final System.Logger LOGGER = System.getLogger(DecoderModel.class.getName());
  private static final PenaltyInputs NO_PENALTIES = new PenaltyInputs(new int[0], new float[0]);

  private PipelinedDecode() {}

  /**
   * Returns the reason pipelined decode cannot run for this call, or null when eligible or when
   * {@code asyncDecode} was not requested (no fallback). Tighter bounded cache capacity is not a
   * fallback case: {@code DecoderModel.generate} already rejected it before this check.
   */
  static String fallbackReason(
      GenerationRequest request,
      GenerationConfig policy,
      KVCachePolicy cachePolicy,
      StepBoundaryEvaluator evaluator) {
    if (!request.executionOptions().asyncDecode()) {
      return null;
    }
    if (policy.temperature() != 0f) {
      return FALLBACK_SAMPLING;
    }
    if (policy.repetitionPenalty() != 1f
        || policy.frequencyPenalty() != 0f
        || policy.presencePenalty() != 0f) {
      return FALLBACK_PENALTIES;
    }
    if (policy.logProbabilities()) {
      return FALLBACK_LOG_PROBABILITIES;
    }
    if (cachePolicy.evicts()) {
      return FALLBACK_CACHE_POLICY;
    }
    if (policy.maxNewTokens() <= 1) {
      return FALLBACK_TOKEN_BUDGET;
    }
    if (evaluator != StepBoundaryEvaluator.NATIVE) {
      return FALLBACK_STEP_BOUNDARY;
    }
    return null;
  }

  /**
   * Marks an {@code asyncEval} rejection inside {@code submit}, distinct from graph-build failures.
   */
  private static final class EnqueueRejectedException extends RuntimeException {
    private final MLXException nativeFailure;

    EnqueueRejectedException(MLXException nativeFailure) {
      super(nativeFailure);
      this.nativeFailure = nativeFailure;
    }
  }

  private static final class Flight {
    private final MLXScope activation;
    private final MLXArray token;
    private final MLXArray finite;
    private boolean materialized;
    private boolean closed;

    Flight(MLXScope activation, MLXArray token, MLXArray finite) {
      this.activation = activation;
      this.token = token;
      this.finite = finite;
    }

    void close() {
      if (closed) {
        return;
      }
      closed = true;
      token.close();
      activation.close();
    }
  }

  static GenerationResult run(
      MLXScope owner,
      DecoderModel model,
      GenerationRequest request,
      GenerationConfig policy,
      int[] prompt,
      KVCachePolicy cachePolicy,
      Consumer<GenerationEvent> listener,
      DecodeExecutionObserver observer,
      UnaryOperator<MLXArray> tokenTransformForTest,
      CompiledSwiGLU swiglu) {
    HfTokenizer tokenizer = request.tokenizer();
    List<Integer> generated = new ArrayList<>();
    StringBuilder generatedText = tokenizer == null ? null : new StringBuilder();
    IncrementalTokenDecoder decoder = null;
    FinishReason reason = FinishReason.MAX_TOKENS;
    if (!request.cancellationToken().isCancelled()) {
      decoder = tokenizer == null ? null : tokenizer.newIncrementalDecoder(true);
    }
    try (MLXScope generation = owner.newChild();
        SamplingPipeline sampler =
            new SamplingPipeline(generation, policy, model.config().vocabSize())) {
      Flight current = null;
      Flight next = null;
      Throwable primary = null;
      boolean unsafeToEvaluate = false;
      try {
        if (request.cancellationToken().isCancelled()) {
          reason = FinishReason.CANCELLED;
        } else {
          List<KVCache> caches = new ArrayList<>();
          for (int i = 0; i < model.layerCount(); i++) {
            caches.add(new KVCache(generation, cachePolicy));
          }
          try {
            current = submit(model, generation, caches, null, prompt, sampler, null, swiglu);
          } catch (EnqueueRejectedException rejected) {
            throw rejected.nativeFailure;
          }
          for (int step = 0; step < policy.maxNewTokens(); step++) {
            if (request.cancellationToken().isCancelled()) {
              reason = FinishReason.CANCELLED;
              break;
            }
            if (step + 1 < policy.maxNewTokens()) {
              try {
                next =
                    submit(
                        model,
                        generation,
                        caches,
                        current.token,
                        prompt,
                        sampler,
                        tokenTransformForTest,
                        swiglu);
              } catch (EnqueueRejectedException rejected) {
                unsafeToEvaluate = true;
                throw new GenerationAbortedException(
                    toList(prompt), generated, SPECULATIVE_STAGE, null, rejected.nativeFailure);
              } catch (RuntimeException failure) {
                // Graph build failed before asyncEval, so no successor is in flight. Handle the
                // kept token exactly as the synchronous loop would at step k before step k+1.
                int kept;
                try {
                  kept = materializeCurrent(current, step);
                } catch (RuntimeException readFailure) {
                  if (readFailure instanceof MLXException) {
                    unsafeToEvaluate = true;
                  }
                  readFailure.addSuppressed(failure);
                  throw readFailure;
                }
                FinishReason stop;
                try {
                  stop =
                      emitToken(policy, kept, generated, generatedText, decoder, listener, prompt);
                } catch (RuntimeException emitFailure) {
                  emitFailure.addSuppressed(failure);
                  throw emitFailure;
                }
                if (stop != null) {
                  reason = stop;
                  break;
                }
                if (request.cancellationToken().isCancelled()) {
                  reason = FinishReason.CANCELLED;
                  break;
                }
                throw failure;
              }
              if (observer != null) {
                observer.onSuccessorEnqueued(step, current.token);
              }
            }
            int nextToken;
            try {
              nextToken = materializeCurrent(current, step);
            } catch (MLXException failure) {
              // A failed read may have been caused by the successor in flight. Never read again.
              unsafeToEvaluate = true;
              throw new GenerationAbortedException(
                  toList(prompt), generated, SPECULATIVE_STAGE, null, failure);
            }
            FinishReason tokenStop =
                emitToken(policy, nextToken, generated, generatedText, decoder, listener, prompt);
            if (tokenStop != null) {
              reason = tokenStop;
              break;
            }
            if (next != null) {
              current.close();
              current = next;
              next = null;
            }
          }
        }
      } catch (RuntimeException | Error failure) {
        primary = failure;
        throw failure;
      } finally {
        try {
          MLXException drainFailure = drain(generation, current, next, !unsafeToEvaluate);
          if (drainFailure != null) {
            if (primary != null) {
              primary.addSuppressed(drainFailure);
            } else {
              throw new GenerationAbortedException(
                  toList(prompt), generated, SPECULATIVE_STAGE, null, drainFailure);
            }
          }
        } finally {
          if (next != null) {
            next.close();
          }
          if (current != null) {
            current.close();
          }
        }
      }
    }
    String terminalDelta = null;
    if (tokenizer != null) {
      terminalDelta = "";
      if (decoder != null) {
        try {
          terminalDelta = decoder.finish();
        } catch (TokenizerException e) {
          throw new GenerationAbortedException(
              toList(prompt), generated, "output decoder finish", null, e);
        }
      }
      generatedText.append(terminalDelta);
    }
    GenerationResult result =
        new GenerationResult(
            toList(prompt),
            generated,
            reason,
            List.of(),
            generatedText == null ? null : generatedText.toString(),
            prompt.length);
    try {
      listener.accept(
          terminalDelta == null
              ? GenerationEvent.finished(reason)
              : GenerationEvent.finished(reason, terminalDelta));
    } catch (RuntimeException e) {
      LOGGER.log(System.Logger.Level.WARNING, "generation terminal listener failed", e);
    }
    return result;
  }

  private static int materializeCurrent(Flight current, int step) {
    MLX.eval(current.token, current.finite);
    current.materialized = true;
    if (current.finite.toIntArray()[0] == 0) {
      throw SamplingPipeline.nonFiniteLogits(step);
    }
    return current.token.toIntArray()[0];
  }

  /** Emits one materialized token (or stops on a stop token); non-null means stop the loop. */
  private static FinishReason emitToken(
      GenerationConfig policy,
      int nextToken,
      List<Integer> generated,
      StringBuilder generatedText,
      IncrementalTokenDecoder decoder,
      Consumer<GenerationEvent> listener,
      int[] prompt) {
    boolean eos = policy.eosTokenIds().contains(nextToken);
    if (!eos && policy.stopTokenIds().contains(nextToken)) {
      return FinishReason.STOP_TOKEN;
    }
    generated.add(nextToken);
    String textDelta = null;
    if (decoder != null) {
      try {
        textDelta = decoder.append(nextToken);
        generatedText.append(textDelta);
      } catch (TokenizerException e) {
        throw new GenerationAbortedException(
            toList(prompt), generated, "output decoder", nextToken, e);
      }
    }
    try {
      listener.accept(GenerationLoop.tokenEvent(nextToken, textDelta, null));
    } catch (RuntimeException e) {
      throw new GenerationAbortedException(toList(prompt), generated, e);
    }
    return eos ? FinishReason.EOS : null;
  }

  private static Flight submit(
      DecoderModel model,
      MLXScope generation,
      List<KVCache> caches,
      MLXArray previousToken,
      int[] prompt,
      SamplingPipeline sampler,
      UnaryOperator<MLXArray> tokenTransformForTest,
      CompiledSwiGLU swiglu) {
    MLXScope activation = generation.newChild();
    MLXArray token = null;
    boolean enqueued = false;
    try {
      MLXArray logits;
      if (previousToken == null) {
        MLXArray ids = MLX.array(activation, prompt, new int[] {1, prompt.length});
        logits =
            swiglu == null
                ? model.stepLogits(ids, caches, new int[] {prompt.length}, null)
                : model.stepLogits(
                    ids, caches, new int[] {prompt.length}, null, null, null, swiglu);
      } else {
        MLXArray ids = MLXShape.transpose(previousToken, activation);
        model.preflight(ids, caches);
        logits =
            swiglu == null
                ? model.decode(ids, caches)
                : model.decode(ids, caches, null, null, swiglu);
      }
      SamplingPipeline.Built built = sampler.build(logits, NO_PENALTIES);
      MLXArray selected = built.selected();
      if (tokenTransformForTest != null && previousToken != null) {
        selected = Objects.requireNonNull(tokenTransformForTest.apply(selected));
      }
      token = MLX.hoist(selected, generation);
      MLXArray[] cacheArrays = new MLXArray[2 * caches.size()];
      for (int i = 0; i < caches.size(); i++) {
        cacheArrays[2 * i] = caches.get(i).keys();
        cacheArrays[2 * i + 1] = caches.get(i).values();
      }
      MLXArray[] outputs = new MLXArray[cacheArrays.length + 2];
      outputs[0] = token;
      outputs[1] = built.finite();
      System.arraycopy(cacheArrays, 0, outputs, 2, cacheArrays.length);
      try {
        MLX.asyncEval(outputs);
      } catch (MLXException failure) {
        // Outputs of a rejected enqueue are never evaluated: their wait can hang forever.
        MLXException drainFailure = synchronizeQuietly(generation);
        if (drainFailure != null) {
          failure.addSuppressed(drainFailure);
        }
        throw new EnqueueRejectedException(failure);
      }
      enqueued = true;
      return new Flight(activation, token, built.finite());
    } finally {
      if (!enqueued) {
        if (token != null) {
          token.close();
        }
        activation.close();
      }
    }
  }

  /**
   * Joins every uncommitted in-flight flight and drains the scope stream and then the CPU stream.
   * On a safe exit their tokens are evaluated first (the stream drain also runs and catches
   * failures {@code eval} misses); after an unsafe failure no output is evaluated again.
   */
  private static MLXException drain(
      MLXScope generation, Flight current, Flight next, boolean evalOutputs) {
    MLXException failure = null;
    if (evalOutputs) {
      if (current != null && !current.materialized) {
        try {
          MLX.eval(current.token, current.finite);
        } catch (MLXException e) {
          failure = e;
        }
      }
      if (next != null) {
        try {
          MLX.eval(next.token, next.finite);
        } catch (MLXException e) {
          if (failure == null) {
            failure = e;
          } else {
            failure.addSuppressed(e);
          }
        }
      }
    }
    MLXException syncFailure = synchronizeQuietly(generation);
    if (failure == null) {
      failure = syncFailure;
    } else if (syncFailure != null) {
      failure.addSuppressed(syncFailure);
    }
    return failure;
  }

  private static MLXException synchronizeQuietly(MLXScope generation) {
    try {
      MLX.synchronize(generation);
      return null;
    } catch (MLXException failure) {
      return failure;
    }
  }

  private static List<Integer> toList(int[] ids) {
    return Arrays.stream(ids).boxed().toList();
  }
}
