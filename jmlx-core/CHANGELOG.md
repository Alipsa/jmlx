# Changelog

## [Unreleased]

- Add `MLX.asyncEval` and `MLX.synchronize`. Submitted work has succeeded only once its outputs are
  evaluated and `synchronize` has returned.
- Add `MLXCompile`, a closeable, thread-confined wrapper for `mlx_compile`, including
  `Fn.isReleased()` for thread-safe observation that native closure release has completed.
- Add `CompiledSwiGLU`, a thread-confined, bounded-signature shapeless owner for the compiled
  `up * silu(gate)` elementwise function, plus opt-in `GatedMlp` and `DecoderBlock` forward
  overloads that apply it only to `Activation.SILU` `GatedMlp` layers. Existing `forward` methods
  stay uncompiled.

## [0.5.0] - 2026-11-23

Date denotes the version cut, not publication to Maven Central.

Initial Central release; the entries below cover changes tracked since changelog adoption,
not the full public API.

- Add key-only bidirectional masks, explicit-scale bidirectional/cross attention, pre/post-norm
  encoder blocks and request-owned, non-appending `StaticKVCache`.
- Add scale constructor overloads while retaining existing default scales.
- Add `MLXMemory.clearCache()`, which releases the Metal allocator's pooled device buffers
  back to the OS without affecting live arrays (wraps `mlx_clear_cache`).
