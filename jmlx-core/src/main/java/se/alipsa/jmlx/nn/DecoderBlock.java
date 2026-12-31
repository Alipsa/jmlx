package se.alipsa.jmlx.nn;

import java.util.Objects;
import se.alipsa.jmlx.core.MLXArray;
import se.alipsa.jmlx.core.MLXOps;
import se.alipsa.jmlx.memory.MLXScope;

/**
 * A pre-normalized causal decoder block: attention and SwiGLU MLP, each followed by a residual
 * addition. Its parameter names are deliberately architecture-neutral; model loaders translate the
 * Hugging Face checkpoint names when constructing the block.
 */
public final class DecoderBlock extends Module {

  private final RMSNorm inputNorm;
  private final CachedAttention attention;
  private final RMSNorm postAttentionNorm;
  private final UnaryLayer mlp;

  /** Creates a decoder block from its already-constructed checkpoint-compatible components. */
  public DecoderBlock(
      MLXScope scope,
      RMSNorm inputNorm,
      GroupedQueryAttention attention,
      RMSNorm postAttentionNorm,
      SwiGLU mlp) {
    this(scope, inputNorm, (CachedAttention) attention, postAttentionNorm, (UnaryLayer) mlp);
  }

  /** Creates a decoder block from interchangeable registered components. */
  public DecoderBlock(
      MLXScope scope,
      RMSNorm inputNorm,
      CachedAttention attention,
      RMSNorm postAttentionNorm,
      UnaryLayer mlp) {
    super(scope);
    this.inputNorm =
        child(
            "inputNorm",
            Objects.requireNonNull(inputNorm, "DecoderBlock: inputNorm must not be null"));
    this.attention =
        child(
            "attention",
            Objects.requireNonNull(attention, "DecoderBlock: attention must not be null"));
    this.postAttentionNorm =
        child(
            "postAttentionNorm",
            Objects.requireNonNull(
                postAttentionNorm, "DecoderBlock: postAttentionNorm must not be null"));
    this.mlp = child("mlp", Objects.requireNonNull(mlp, "DecoderBlock: mlp must not be null"));
  }

  /** Applies the block to {@code x}, using {@code cache} for this block's attention state. */
  public MLXArray forward(MLXArray x, KVCache cache) {
    return forward(x, cache, null);
  }

  /** Applies the block with a mask shared by decoder layers in this forward step. */
  public MLXArray forward(MLXArray x, KVCache cache, MLXArray attentionMask) {
    return forward(x, cache, attentionMask, null);
  }

  /** Applies the block with a mask and dynamic rotary frequencies shared across layers. */
  public MLXArray forward(
      MLXArray x, KVCache cache, MLXArray attentionMask, MLXArray stepFrequencies) {
    Objects.requireNonNull(x, "DecoderBlock.forward: x must not be null");
    MLXArray afterAttention =
        MLXOps.add(
            x, attention.forward(inputNorm.forward(x), cache, attentionMask, stepFrequencies));
    return MLXOps.add(afterAttention, mlp.forward(postAttentionNorm.forward(afterAttention)));
  }

  /** Applies this block to a left-padded batch with one valid length per row. */
  public MLXArray forward(
      MLXArray x,
      KVCache cache,
      MLXArray attentionMask,
      MLXArray stepFrequencies,
      int[] validLengths) {
    Objects.requireNonNull(x, "DecoderBlock.forward: x must not be null");
    MLXArray afterAttention =
        MLXOps.add(
            x,
            attention.forward(
                inputNorm.forward(x), cache, attentionMask, stepFrequencies, validLengths));
    return MLXOps.add(afterAttention, mlp.forward(postAttentionNorm.forward(afterAttention)));
  }

  /**
   * Applies this block to a left-padded batch, rotating the attention heads from a request-supplied
   * {@link MultiAxisRotation} instead of the block's rotary spec. Same residual structure as the
   * batch overload: input plus the rotated attention output, plus the MLP of the post-attention
   * normalization. The attention child must be a {@link DecoderAttention}, the only cached
   * attention with the rotation overload; blocks built from another {@link CachedAttention}
   * subclass are rejected before any array is written.
   */
  public MLXArray forward(
      MLXArray x,
      KVCache cache,
      MLXArray attentionMask,
      int[] validLengths,
      MultiAxisRotation rotation) {
    Objects.requireNonNull(x, "DecoderBlock.forward: x must not be null");
    if (rotation == null) {
      throw new IllegalArgumentException("DecoderBlock.forward: rotation must not be null");
    }
    if (!(attention instanceof DecoderAttention decoderAttention)) {
      throw new IllegalArgumentException(
          "DecoderBlock.forward with a MultiAxisRotation requires a DecoderAttention child");
    }
    MLXArray afterAttention =
        MLXOps.add(
            x,
            decoderAttention.forward(
                inputNorm.forward(x), cache, attentionMask, validLengths, rotation));
    return MLXOps.add(afterAttention, mlp.forward(postAttentionNorm.forward(afterAttention)));
  }

  /**
   * Like {@link #forward(MLXArray, KVCache, MLXArray, MLXArray)} with an optional compiled SwiGLU
   * owner for a {@link GatedMlp} SiLU MLP; a null {@code swiglu} or non-SiLU/non-gated MLP is
   * uncompiled.
   */
  public MLXArray forward(
      MLXArray x,
      KVCache cache,
      MLXArray attentionMask,
      MLXArray stepFrequencies,
      CompiledSwiGLU swiglu) {
    Objects.requireNonNull(x, "DecoderBlock.forward: x must not be null");
    MLXArray afterAttention =
        MLXOps.add(
            x, attention.forward(inputNorm.forward(x), cache, attentionMask, stepFrequencies));
    return MLXOps.add(afterAttention, mlp(afterAttention, swiglu));
  }

  /**
   * Like {@link #forward(MLXArray, KVCache, MLXArray, MLXArray, int[])} with an optional compiled
   * SwiGLU owner for a {@link GatedMlp} SiLU MLP; a null {@code swiglu} or non-SiLU/non-gated MLP
   * is uncompiled.
   */
  public MLXArray forward(
      MLXArray x,
      KVCache cache,
      MLXArray attentionMask,
      MLXArray stepFrequencies,
      int[] validLengths,
      CompiledSwiGLU swiglu) {
    Objects.requireNonNull(x, "DecoderBlock.forward: x must not be null");
    MLXArray afterAttention =
        MLXOps.add(
            x,
            attention.forward(
                inputNorm.forward(x), cache, attentionMask, stepFrequencies, validLengths));
    return MLXOps.add(afterAttention, mlp(afterAttention, swiglu));
  }

  /**
   * Like {@link #forward(MLXArray, KVCache, MLXArray, int[], MultiAxisRotation)} with an optional
   * compiled SwiGLU owner for a {@link GatedMlp} SiLU MLP; a null {@code swiglu} or
   * non-SiLU/non-gated MLP is uncompiled.
   */
  public MLXArray forward(
      MLXArray x,
      KVCache cache,
      MLXArray attentionMask,
      int[] validLengths,
      MultiAxisRotation rotation,
      CompiledSwiGLU swiglu) {
    Objects.requireNonNull(x, "DecoderBlock.forward: x must not be null");
    if (rotation == null) {
      throw new IllegalArgumentException("DecoderBlock.forward: rotation must not be null");
    }
    if (!(attention instanceof DecoderAttention decoderAttention)) {
      throw new IllegalArgumentException(
          "DecoderBlock.forward with a MultiAxisRotation requires a DecoderAttention child");
    }
    MLXArray afterAttention =
        MLXOps.add(
            x,
            decoderAttention.forward(
                inputNorm.forward(x), cache, attentionMask, validLengths, rotation));
    return MLXOps.add(afterAttention, mlp(afterAttention, swiglu));
  }

  private MLXArray mlp(MLXArray afterAttention, CompiledSwiGLU swiglu) {
    MLXArray hidden = postAttentionNorm.forward(afterAttention);
    return mlp instanceof GatedMlp gated ? gated.forward(hidden, swiglu) : mlp.forward(hidden);
  }
}
