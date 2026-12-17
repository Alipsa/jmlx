package se.alipsa.jmlx.memory;

/** Test-only access to scope bookkeeping for the opt-in WP1 probes. */
public final class ScopeProbeAccess {
  private ScopeProbeAccess() {}

  /** Returns the direct-child holder count of an open, owner-thread scope. */
  public static int childCount(MLXScope scope) {
    return scope.childCount();
  }
}
