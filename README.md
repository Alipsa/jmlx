# jmlx
A pure, idiomatic Java 25 framework for Apple Silicon GPU tensor operations and LLM inference—wrapping Apple's native MLX core with zero-copy FFM bindings.

The core (`req/plans/initial-plan.md`) is a v0.1 vertical slice — native bootstrap, generated bindings, memory management, and a handful of tensor ops — proven end to end on real Apple Silicon GPU hardware. `se.alipsa.jmlx.nn` (`req/plans/phase4-plan.md`) builds a small neural-network module system on top of it: `Module`/`Linear`/normalization/activation layers, `QuantizedLinear` for low-bit quantized weights, reverse-mode autograd (`MLXGrad`), and multi-head self-attention with RoPE and an incremental KV cache for decoding.

## Requirements

- Native runtime supported on Apple Silicon macOS 27.2 or later. Binaries retain a 26.2
  deployment target and may load on older systems; versions below 27.2 are unsupported.
- Java 25 (JDK 25 toolchain; Gradle's toolchain support will provision it if you don't already have one).
- Xcode Command Line Tools (`xcode-select --install`), which provide `git`, `cc` (clang) and `otool`.
- `cmake`: `brew install cmake` (or the cmake.org installer).
- `curl`, `unzip`, `shasum` and `codesign` ship with macOS; nothing to install.

## One-time native bootstrap

The native runtime (mlx-c compiled against a pinned `mlx-metal` wheel) is not checked in. Build it once with:

```sh
./scripts/bootstrap-native.sh
```

This downloads and verifies (trust-on-first-use, pinned SHA-256) a pinned `mlx-metal` wheel and jextract build, clones `mlx-c` at a pinned commit, builds it against the wheel's MLX, and stages the result as a flat directory at `native/install/lib/` (`libmlxc.dylib`, `libmlx.dylib`, `libjaccl.dylib`, `mlx.metallib`). The script is idempotent — re-running it is safe and fast once everything is already staged.

The Java bindings in `jmlx-ffi/src/main/generated` are committed, not generated on the fly, but they were produced from the same headers by:

```sh
./scripts/regen-bindings.sh
```

Re-run this only if you change the pinned mlx-c commit; `git diff --exit-code jmlx-ffi/src/main/generated/java` should then be clean.

## Build, test, run

```sh
./gradlew build          # compiles and verifies all modules
./gradlew :jmlx-core:test  # memory lifecycle, numeric correctness, layers/autograd/attention -- against real hardware
./gradlew :jmlx-examples:run  # runs HelloMLX
```

`jmlx-ffi`'s `loaderGuardTest` (wired into `check`, so it runs as part of `build`) exercises the native-loader's missing-`mlx.metallib` failure path in its own JVM against a disposable copy of the native directory — it's excluded from the regular `test` task since `NativeLoader.ensureLoaded()` caches its outcome and would otherwise race every other native test over the real staging directory.

`HelloMLX` builds two small matrices, adds and matrix-multiplies them, evaluates on the GPU, and prints the results:

```
a + b      = [2, 2] [6.0, 8.0, 10.0, 12.0]
a matmul b = [2, 2] [19.0, 22.0, 43.0, 50.0]
```

Every module's tests are skipped automatically (not failed) if `native/install/lib/mlx.metallib` isn't present — see `@EnabledIfNativeAvailable` in `jmlx-ffi`.

## Threading

Use MLX from **at most one thread at a time per process**. MLX's native state (default stream, Metal
device) is process-wide and its streams are bound to the OS thread that created them, so each
`MLXScope` carries its owner thread's stream and an `MLXScope` plus its arrays are confined to that
thread. To serve concurrent callers, funnel them through one MLX-owning worker
(`BatchGenerationScheduler` in `jmlx-models`). The only known exception is the JVM `Cleaner` backstop,
which frees native handles from its own thread if a scope or autograd function was never closed;
whether that is safe is still an open question (`req/plans/initial-plan.md`, Open questions), so always
close scopes. See the `se.alipsa.jmlx.core` package Javadoc for the full contract.

Every MLX-using thread carries one scheduler stream (about 60 KB measured), created by its first
root `MLXScope` and never freed: mlx-c has no call that removes a stream from the scheduler.
Thread-per-request servers that call direct `generate`, and scheduler close-then-restart,
therefore accumulate one stream per thread for the process's life — prefer one long-lived
MLX-owning thread (the scheduler's worker) over many short-lived ones. Virtual threads cannot be
MLX threads: the stream binding is to the OS thread (a C++ `thread_local` in the pinned
mlx-metal 0.32.4) while a virtual thread migrates between carriers, so a root `MLXScope` created
on a virtual thread is rejected.

## Code style

Hand-written sources are Google Java Style with 2-space indentation and a 100-column width, enforced by running `google-java-format` directly via Spotless (see `build.gradle`'s `spotless` block and `config/checkstyle/checkstyle.xml`, which derives from Google's own upstream artifact; see its comments for the one remaining documented deviation). Any checkstyle violation fails `check` (`maxWarnings = 0`), even though the config reports it at `warning` severity. The generated jextract bindings under `jmlx-ffi/src/main/generated/java` are exempt from both, since they must stay byte-identical to `scripts/regen-bindings.sh`'s output.

```sh
./gradlew spotlessCheck   # verify formatting
./gradlew spotlessApply   # reformat in place
./gradlew checkstyleMain checkstyleTest checkstyleTestFixtures  # style/lint (part of `build`/`check`)
```

## Running a distributed build

`./gradlew :jmlx-examples:installDist` / `distZip` produce a standalone `jmlx-examples` launcher, but its start script does *not* embed this build machine's `native/install/lib` path — that path is only wired up for the `run` task's own convenience. To run the distributed launcher elsewhere, set `JMLX_LIBRARY_PATH` to wherever `bootstrap-native.sh` staged the native runtime on that machine:

```sh
JMLX_LIBRARY_PATH=/path/to/native/install/lib ./bin/jmlx-examples
```

## Performance benchmarks

[`jmlx-benchmarks`](jmlx-benchmarks/README.md) hosts opt-in performance experiments.
Its first benchmark compares float32 matrix multiplication, prefill and cached
decode with TF32 enabled and disabled in separate JVMs:

```sh
./gradlew :jmlx-benchmarks:benchmarkTf32 --args='tools/hf-reference/goldens/checkpoints/llama build/benchmarks/tf32-llama'
```

For external Java/Groovy applications, choose precision at process startup; see
[model precision guidance](jmlx-models/README.md#precision-in-java-and-groovy-applications).
Gradle verification enforces the golden tests' precision independently of application defaults.

Pinned real-artifact downloads are opt-in and use Java:

```sh
./gradlew downloadTierBArtifact \
  -PtierBManifest=tools/tier-b/qwen3-0.6b.json -PtierBTarget=.tier-b/qwen3
```

See [Tier-B tooling](tools/tier-b/README.md) for hash/size verification and test commands.


## BERT and T5 text tasks

Phase 7.2 adds `TextEncoderModels`, `SequenceClassifiers` and `TokenClassifiers` for BERT,
including MiniLM pooling/Normalize, and T5/Flan-T5 through `TextGenerationModels.load`.
See [model API examples](jmlx-models/README.md) and [implementation evidence](req/phase7-2-implementation-report.md).
Pair tokenization and SentencePiece charsmap normalization are pure Java; model execution retains
its existing native runtime requirements. Python reference/oracle execution remains opt-in.

## SmolVLM image+text

Phase 7.3a adds the published pure-Java `jmlx-vision` module (PNG/JPEG decode, Pillow-exact
bilinear/bicubic/LANCZOS resampling, normalization, Idefics3 image processor) and `SmolVlmModel`
in `jmlx-models`: structured chat content with image parts, `GenerationRequest.withImages`,
placeholder expansion, tower/connector prefill and cached image+text generation through
`TextGenerationModels.load` (`model_type=idefics3`, verified against the pinned
SmolVLM-256M-Instruct artifact). See [model API examples](jmlx-models/README.md),
[jmlx-vision](jmlx-vision/README.md) and
[capability evidence](req/phase7-3a-implementation-report.md). Image preprocessing is pure Java;
model execution retains the existing native runtime requirements, and Python oracle execution
remains opt-in.

## Framework adapters

Java 25 applications can use the [Spring AI adapter](jmlx-spring-ai/README.md)
or [LangChain4j adapter](jmlx-langchain4j/README.md) for local chat, streaming
and BERT sentence embeddings. Both borrow one shared scheduler client so
virtual-thread callers never perform native work themselves. These modules
are available on Maven Central at version `0.1.0`. See the
[Phase 8.4 publication report](req/phase8-4-publication-report.md) for all nine coordinates.
