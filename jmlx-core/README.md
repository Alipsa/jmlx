# jmlx-core

## Core inference layers (Phase 7.1)

Convolution inputs are channels-last NLC/NHWC/NDHWC. Checkpoint weights, including transpose
convolution, are `[out, kernel..., in/groups]`; constructors copy spatial options and read registered
weights fresh on every forward. `MLXConv` exposes strides, padding, dilation, groups and transpose
output padding; `convGeneral` uses low/high padding and input/kernel dilation. Pinned MLX does not
support grouped 3-D convolution, and grouped transpose2d with non-unit stride is rejected because
its GPU results disagree with CPU. Grouped 2-D `convGeneral` with non-unit input dilation
is rejected for the same defect. See [probe findings](../req/plans/phase7-1-probe-findings.md).

`Sequential` applies fixed unary children; `ModuleList` stores arbitrary fixed modules. Both use
ordered decimal parameter paths. Modules default to eval. `train(boolean)` propagates recursively
and newly registered children inherit the mode. Mode is independent of `freeze()`. Dropout is
identity in eval; Dropout and BatchNorm training throw until Phase 13. Cycles/shared-parent trees
retain the existing unsupported behavior.

```java
try (MLXScope model = new MLXScope()) {
  Conv2d conv = new Conv2d(model, checkpointWeight, checkpointBias);
  Sequential encoder = new Sequential(model, conv, new ReLU(model),
      new AvgPool2d(model, new int[] {2, 2}));
  try (MLXScope step = model.newChild()) {
    MLXArray features = encoder.forward(imageInStepScope);
    MLX.eval(features);
  }
}
```

GroupNorm defaults to MLX interleaved grouping. PyTorch checkpoint loaders must explicitly select
`pytorchCompatible=true`. InstanceNorm reduces spatial axes per example/channel. BatchNorm accepts
ranks 2–4 and loaded running statistics, or computes batch statistics in eval when tracking is
false. Optional affine parameters are a weight/bias pair. Running mean/variance are registered
floating parameters: `ModuleGrad` differentiates them even after freezing; non-trainable buffers
are deferred to Phase 13.

Pool sizes use floor division. Negative extents are rejected before creating windows; max pooling
preserves the native error for empty outputs. Average padding counts zero-padded samples in its
window denominator. Upsample supports nearest and linear over spatial axes, clips indices before
gather, and rejects single-element aligned linear outputs (the pinned denominator is undefined). Pad modes are CONSTANT and EDGE;
PadSymmetric means equal widths, not reflection. `asStrided` always normalizes row contiguity and
checks every reachable element address, with checked arithmetic and no unchecked variant.

ReLU, LeakyReLU, ELU, SELU, Tanh, Sigmoid, Softplus, Mish, HardSwish and QuickGELU are parameter-free.
Softplus is stable at large magnitudes; QuickGELU is HF's `x * sigmoid(1.702*x)`.
`logSoftmax` is composed from log-sum-exp and subtraction. SinusoidalPositionalEncoding returns
features rather than adding to embeddings; odd or non-positive dims are rejected, and dims == 2
uses MLX 0.32.4's single maximum-frequency pair.
ALiBi builds its bias with device operations, preserves the scores' dtype, and adds MLX's symmetric
negative absolute-distance bias, with a query offset for cached scores.
Position-sized temporaries are allocated in the input scope.

`Losses` provides CE, BCE, NLL, MSE, L1, smooth-L1, KL and cosine similarity for evaluation.
Reductions are NONE/MEAN/SUM. CE/NLL/KL/cosine default NONE; BCE/MSE/L1/smooth-L1 default MEAN.
CE accepts class labels or same-shaped probabilities, smoothing in [0,1), and exact output-shaped
weights. Label validation synchronizes INT32 tensors before gathering; invalid indices never reach
native. BCE accepts logits (default) or probabilities, same-shaped targets/weights, and clips
probability logarithms at -100. MSE/L1/smooth-L1 require equal shapes. KL takes **log probabilities
for both inputs and targets**. Cosine returns similarity, axis 1 by default, clipping the product
of norms by epsilon. These compositions have no Phase 13 gradient guarantee.

Strict CPU oracle references run against Java GPU in `float32GoldenTest`, with separate default-mode
coverage. The reader is an internal Gradle test fixture; both fixture publication variants are
skipped and POM/module metadata dependencies are checked by `verifyPublishedDependencies`.


## Encoder and cross attention

`AttentionMask.bidirectional(scope, paddingMask, queryLength)` expands a binary key mask to
`[batch,1,queryLength,sourceLength]`. Padded queries retain valid-key attention; all-masked sources
fail. `BidirectionalAttention` accepts explicit heads, headDim, scale and registered projections,
with BOOL masks and optional additive score bias. Rectangular projections do not require RoPE.
`EncoderBlock` selects BERT post-norm or T5 pre-norm residual ordering.

`CrossAttention.initialize(encoderOutput, staticCache)` projects and evaluates source K/V once.
`StaticKVCache` belongs to a caller-selected request scope, rejects reinitialization and enforces
thread/lifetime guards. Validate batch/head/source/headDim before decoder use; it never appends.
Existing MultiHeadAttention/DecoderAttention constructors retain default scale; their additive
explicit-scale overloads remain independent of T5's no-RoPE attention implementation.

## Asynchronous evaluation and compilation

`MLX.asyncEval(arrays)` enqueues evaluation and returns at once. Success is known only after the
outputs are evaluated and `MLX.synchronize(scope)` has returned; `MLX.eval` alone can return
normally after a failure. After `asyncEval` throws, do not evaluate or read its outputs. Run no
CPU-stream operation, such as `MLXIO`, between an enqueue and its `synchronize`.

`MLXCompile.compile(body, shapeless)` returns a function to apply and close on one thread. A shaped
function retains a graph for every new input shape until it is closed. Use `shapeless=true` only for
shape-independent bodies such as elementwise functions.

Decoder consumers are opt-in and disabled by default. `DecodeExecutionOptions.asyncDecode` uses
`asyncEval`/`synchronize` on qualified pipelined `DecoderModel.generate` calls.
`DecodeExecutionOptions.compiledActivations` uses `nn.CompiledSwiGLU`, which wraps one shapeless
`MLXCompile.Fn` for `up * silu(gate)` owned per decoder model and applied on the
model's scope thread, allocating outputs into the innermost input scope on both compiled and
fallback paths. Its native cache keys on
`(stream, input count, rank, dtype)`, and `CompiledSwiGLU` also caps traced `(rank, dtype)`
signatures at `MAX_SIGNATURES` (16), running further signatures uncompiled. `GatedMlp` uses it only
for `Activation.SILU` dense MLPs; projections (dense or quantized), MoE routing and all non-SiLU
activations stay on their existing uncompiled path.
