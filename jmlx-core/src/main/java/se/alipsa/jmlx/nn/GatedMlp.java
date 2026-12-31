package se.alipsa.jmlx.nn;

import java.util.Objects;
import se.alipsa.jmlx.core.MLXArray;
import se.alipsa.jmlx.core.MLXOps;
import se.alipsa.jmlx.memory.MLXScope;

/** Gated decoder MLP: {@code down(activation(gate(x)) * up(x))}. */
public class GatedMlp extends UnaryLayer {

  private final UnaryLayer gateProj;
  private final UnaryLayer upProj;
  private final UnaryLayer downProj;
  private final Activation activation;
  private final UnaryModule activationLayer;

  /** Registers the three projections under the legacy SwiGLU child names. */
  public GatedMlp(
      MLXScope scope, UnaryLayer gate, UnaryLayer up, UnaryLayer down, Activation activation) {
    super(scope);
    gateProj = child("gateProj", Objects.requireNonNull(gate, "gate"));
    upProj = child("upProj", Objects.requireNonNull(up, "up"));
    downProj = child("downProj", Objects.requireNonNull(down, "down"));
    this.activation = Objects.requireNonNull(activation, "activation");
    activationLayer = activation.layer(scope);
  }

  @Override
  public MLXArray forward(MLXArray x) {
    Objects.requireNonNull(x, "x");
    MLXArray activated = activationLayer.forward(gateProj.forward(x));
    return downProj.forward(MLXOps.multiply(activated, upProj.forward(x)));
  }

  /**
   * Applies the MLP, running the SiLU gate-and-up elementwise step through {@code swiglu} when this
   * layer's activation is {@link Activation#SILU} and {@code swiglu} is non-null. All projections
   * (dense or quantized) and {@code downProj} are unchanged; non-SiLU layers fall back to {@link
   * #forward(MLXArray)}. This overload is final and reads this layer's own projections directly; it
   * does not delegate to overridden {@link #forward(MLXArray)} implementations on subclasses.
   */
  public final MLXArray forward(MLXArray x, CompiledSwiGLU swiglu) {
    if (swiglu == null || activation != Activation.SILU) {
      return forward(x);
    }
    Objects.requireNonNull(x, "x");
    MLXArray gate = gateProj.forward(x);
    MLXArray up = upProj.forward(x);
    return downProj.forward(swiglu.apply(gate, up));
  }
}
