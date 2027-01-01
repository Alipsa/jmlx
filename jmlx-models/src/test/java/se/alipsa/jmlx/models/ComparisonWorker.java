package se.alipsa.jmlx.models;

import java.io.IOException;
import java.io.InputStream;
import java.lang.management.ManagementFactory;
import java.net.URISyntaxException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;
import se.alipsa.jmlx.core.MLXMemory;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.nn.BindingCounterAgent;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

/**
 * Phase 9.1 WP5 fresh-process Java worker for the production-pipeline comparison arms B, A, C and
 * AC (plan §6 table: B off/off, A async on/compile off, C async off/compile on, AC both on).
 *
 * <p>Uses a separately named adapter, {@code production-pipeline}: the public {@link
 * DecoderModel#generate(GenerationRequest, java.util.function.Consumer)} entry on greedy 128-token
 * policy with an empty stop set ({@code FinishReason.MAX_TOKENS}, exact fixed token work on every
 * arm) and FULL cache retention. The WP0 controlled adapter and {@link BaselineWorker} are
 * untouched, and Python arm P continues to run the frozen Python controlled worker. B/A/C/AC all
 * run this identical adapter, so within-block X/B ratios isolate the two execution flags rather
 * than adapter overhead.
 *
 * <p>Timing and resource boundaries:
 *
 * <ul>
 *   <li>Checkpoint digest set and safetensors names are verified against the manifest before model
 *       load; every request primes all safetensors files sequentially and records {@code prime_s}
 *       with {@code prime_excluded = true}, matching the manifest's {@code primed-per-request}
 *       cache regime on all Java arms.
 *   <li>{@code t0} starts after priming and before {@code generate}; {@code event_s[i]} is the
 *       listener's token-event time relative to {@code t0}; {@code ttft_s = event_s[0]} and {@code
 *       full_generation_s = event_s[127]} follow the frozen {@code metrics.json} formulas, and
 *       {@code return_s} records wall time until {@code generate} returns (all work
 *       joined/drained).
 *   <li>Peak counters are reset before {@code t0}; native active/peak/cached bytes and RSS ({@code
 *       ps} fork) are sampled after {@code return_s} is taken, so neither native counter reads nor
 *       the RSS fork land inside the measured span. There is no tracer, binding agent or profiler
 *       ({@code instrumented = false}).
 *   <li>Every request's {@link DecodeExecutionObserver} decisions are verified: requested flags
 *       must match the arm, async must actually be effective exactly when requested (all three
 *       pinned text cases — dense Qwen3, MoE Mixtral and 4-bit Qwen3 — qualify for greedy FULL
 *       pipelining because {@code PipelinedDecode.fallbackReason} has no MoE or quantization branch
 *       and this job uses temperature 0, neutral penalties, no log probabilities, unbounded FULL
 *       cache, maxNewTokens=128 and the native step boundary), and compiled must be effective
 *       exactly on non-MoE models when requested (MoE stays uncompiled with its reason recorded).
 *       Silent fallback on a benchmarked request fails the worker instead of publishing a
 *       mislabeled arm.
 * </ul>
 *
 * <p>Job schema {@code jmlx-decode-comparison-job-1}, report schema {@code
 * jmlx-decode-comparison-1}. Exit codes: 0 ok, 1 failed, 3 timeout. Benchmark-only test source,
 * never published API.
 */
public final class ComparisonWorker {
  public static final String JOB_SCHEMA = "jmlx-decode-comparison-job-1";
  public static final String REPORT_SCHEMA = "jmlx-decode-comparison-1";
  public static final String ADAPTER = "production-pipeline";
  public static final int EXIT_OK = 0;
  public static final int EXIT_FAILED = 1;
  public static final int EXIT_TIMEOUT = 3;

  private static final ObjectMapper MAPPER = new ObjectMapper();
  private static final int PRIME_CHUNK = 1 << 20;
  private static final long WATCHDOG_GRACE_MS = 10_000L;

  /**
   * Canonical paths the job is anchored to; code-source derived in production, injected in tests.
   */
  record Anchors(Path canonicalManifest, Path canonicalRepo, Path metricContract) {
    static Anchors ofRepo(Path repoRoot) {
      Path repo = repoRoot.toAbsolutePath().normalize();
      return new Anchors(
          repo.resolve("tools/decode-baseline/workloads.json"),
          repo,
          repo.resolve("tools/decode-performance/v1/comparison-metrics.json"));
    }
  }

  /** Validated job fields (package-visible for direct unit tests). */
  record Job(
      String arm,
      DecodeExecutionOptions options,
      String caseName,
      String role,
      int promptLength,
      int first,
      int warmups,
      int measured,
      int emittedTokens,
      int timeoutS,
      String precisionEnv,
      Path artifactDir,
      String manifestSha,
      Path outDir,
      List<Integer> prompt,
      String promptSha,
      String contractSha,
      boolean ioAffected) {
    int totalRequests() {
      return first + warmups + measured;
    }

    boolean expectedCompiledEffective() {
      return options.compiledActivations() && !"moe".equals(role);
    }
  }

  /** Per-run state only: a new Run per invocation keeps in-process test runs independent. */
  private static final class Run {
    final Path outDir;
    final Consumer<Integer> exitHook;
    final AtomicBoolean timedOut = new AtomicBoolean();
    final AtomicBoolean done = new AtomicBoolean();
    final Object reportLock = new Object();
    volatile boolean reportWritten;
    String status = "failed";
    String failureReason;
    Map<String, Object> identity = Map.of();
    String caseName;
    Integer promptLength;
    String arm;
    Map<String, Object> optionsBlock = Map.of();
    Double loadS;
    String loadState;
    Map<String, Object> loadMemory;
    final List<Map<String, Object>> requests = new ArrayList<>();
    final String utcStart = utcNow();
    String utcEnd;

    Run(Path outDir, Consumer<Integer> exitHook) {
      this.outDir = outDir;
      this.exitHook = exitHook;
    }
  }

  private static final class ExecutionCapture implements DecodeExecutionObserver {
    int asyncCalls;
    int compiledCalls;
    boolean requestedAsync;
    boolean effectiveAsync;
    String asyncFallback;
    boolean requestedCompiled;
    boolean effectiveCompiled;
    String compiledFallback;

    void reset() {
      asyncCalls = 0;
      compiledCalls = 0;
    }

    @Override
    public void onDecision(boolean requestedAsync, boolean effectiveAsync, String fallbackReason) {
      this.asyncCalls++;
      this.requestedAsync = requestedAsync;
      this.effectiveAsync = effectiveAsync;
      this.asyncFallback = fallbackReason;
    }

    @Override
    public void onCompiledDecision(
        boolean requestedCompiled, boolean effectiveCompiled, String fallbackReason) {
      this.compiledCalls++;
      this.requestedCompiled = requestedCompiled;
      this.effectiveCompiled = effectiveCompiled;
      this.compiledFallback = fallbackReason;
    }
  }

  private ComparisonWorker() {}

  /** Runs one fresh-process comparison worker job and exits with its status code. */
  public static void main(String[] args) {
    long startedNanos = System.nanoTime();
    if (args.length != 1) {
      System.err.println("usage: ComparisonWorker <job.json>");
      System.exit(EXIT_FAILED);
    }
    Path outDir = null;
    try {
      JsonNode job = MAPPER.readTree(Files.readString(Path.of(args[0]), StandardCharsets.UTF_8));
      String rawOutDir = job.path("out_dir").asText("");
      if (rawOutDir.isBlank()) {
        throw new IllegalArgumentException("out_dir missing");
      }
      outDir = Path.of(rawOutDir);
    } catch (Exception e) {
      System.err.println("failure_reason: unreadable job file: " + e);
      System.exit(EXIT_FAILED);
    }
    Run run = new Run(outDir, Runtime.getRuntime()::exit);
    int code =
        runWithAnchors(run, Path.of(args[0]), canonicalAnchors(), true, startedNanos, () -> {});
    System.exit(code);
  }

  /** In-process entry for unit tests; never calls {@code System.exit} itself. */
  static int run(Path jobPath, Anchors anchors) throws IOException {
    return run(jobPath, anchors, () -> {});
  }

  static int run(Path jobPath, Anchors anchors, Runnable beforeLoad) throws IOException {
    long startedNanos = System.nanoTime();
    JsonNode job = MAPPER.readTree(Files.readString(jobPath, StandardCharsets.UTF_8));
    String rawOutDir = job.path("out_dir").asText("");
    if (rawOutDir.isBlank()) {
      return EXIT_FAILED;
    }
    Run run = new Run(Path.of(rawOutDir), code -> {});
    return runWithAnchors(run, jobPath, anchors, false, startedNanos, beforeLoad);
  }

  private static int runWithAnchors(
      Run run,
      Path jobPath,
      Anchors anchors,
      boolean enforceGit,
      long startedNanos,
      Runnable beforeLoad) {
    if (run.outDir.toString().isBlank()) {
      return EXIT_FAILED;
    }
    try {
      claim(run.outDir);
    } catch (Exception e) {
      System.err.println("failure_reason: " + e.getMessage());
      return EXIT_FAILED;
    }

    Error fatal = null;
    Thread watchdog = null;
    try {
      JsonNode json = MAPPER.readTree(Files.readString(jobPath, StandardCharsets.UTF_8));
      Job v = validateJob(json, anchors);
      require(
          System.getenv("MLX_DISABLE_COMPILE") == null,
          "MLX_DISABLE_COMPILE must be unset (even empty) before native initialization");
      String actualTf32 = System.getenv("MLX_ENABLE_TF32");
      require(
          v.precisionEnv().equals(actualTf32),
          "MLX_ENABLE_TF32 process environment differs from job precision_env");

      writeMarker(
          run.outDir.resolve("worker-ready"),
          Map.of(
              "pid",
              ProcessHandle.current().pid(),
              "utc",
              utcNow(),
              "adapter",
              ADAPTER,
              "case",
              v.caseName()));
      // Anchor the inner deadline at worker entry (before validateJob's checkpoint digest
      // hashing) so inner work + watchdog grace finish strictly inside the launcher's outer
      // timeout_s + WORKER_GRACE_SECONDS process-group kill.
      long deadlineNanos = startedNanos + v.timeoutS() * 1_000_000_000L;
      watchdog = new Thread(() -> watchdog(run, deadlineNanos), "comparison-worker-watchdog");
      watchdog.setDaemon(true);
      watchdog.start();
      checkDeadline(run, deadlineNanos, "after job validation and startup");

      requireUninstrumented(ManagementFactory.getRuntimeMXBean().getInputArguments());
      Map<String, Object> identity =
          identity(v, anchors, json.path("git_sha").asText(""), enforceGit);
      synchronized (run.reportLock) {
        run.caseName = v.caseName();
        run.promptLength = v.promptLength();
        run.arm = v.arm();
        run.optionsBlock =
            Map.of(
                "async_decode",
                v.options().asyncDecode(),
                "compiled_activations",
                v.options().compiledActivations());
        run.identity = identity;
      }

      beforeLoad.run();
      ExecutionCapture capture = new ExecutionCapture();
      try (MLXScope scope = new MLXScope()) {
        long loadStart = System.nanoTime();
        TextGenerationModel loaded = TextGenerationModels.load(scope, v.artifactDir());
        double loadS = (System.nanoTime() - loadStart) / 1_000_000_000d;
        require(loaded instanceof DecoderModel, "text case must load a DecoderModel");
        Map<String, Object> loadMemory = memorySnapshot(MLXMemory.peakBytes());
        synchronized (run.reportLock) {
          run.loadS = loadS;
          run.loadState = "materialized";
          run.loadMemory = loadMemory;
        }
        DecoderModel model = (DecoderModel) loaded;

        model.setDecodeExecutionObserverForTest(capture);
        try {
          List<String> kinds = new ArrayList<>();
          for (int i = 0; i < v.first(); i++) {
            kinds.add("first");
          }
          for (int i = 0; i < v.warmups(); i++) {
            kinds.add("warmup");
          }
          for (int i = 0; i < v.measured(); i++) {
            kinds.add("measured");
          }
          int[] prompt = v.prompt().stream().mapToInt(Integer::intValue).toArray();
          for (int index = 0; index < kinds.size(); index++) {
            checkDeadline(run, deadlineNanos, "before request " + index);
            double primeS = prime(v.artifactDir());
            Map<String, Object> record =
                requestRecord(model, v, prompt, index, kinds.get(index), primeS, capture);
            synchronized (run.reportLock) {
              run.requests.add(record);
            }
          }
          checkDeadline(run, deadlineNanos, "after final request");
        } finally {
          try {
            model.close();
          } finally {
            model.setDecodeExecutionObserverForTest(null);
          }
        }
      }
      synchronized (run.reportLock) {
        run.status = "ok";
        run.failureReason = null;
      }
    } catch (Throwable e) {
      if (e instanceof Error error) {
        fatal = error;
      }
      synchronized (run.reportLock) {
        run.status = run.timedOut.get() ? "timeout" : "failed";
        run.failureReason = e.getClass().getSimpleName() + ": " + e.getMessage();
      }
    } finally {
      run.done.set(true);
    }

    boolean written = writeReport(run);
    if (fatal != null) {
      throw fatal;
    }
    if (run.status.equals("ok") && !written) {
      System.err.println("failure_reason: report write refused; results not recorded");
      return EXIT_FAILED;
    }
    return exitCodeFor(run.status);
  }

  private static void checkDeadline(Run run, long deadlineNanos, String stage) {
    if (run.timedOut.get() || System.nanoTime() >= deadlineNanos) {
      run.timedOut.set(true);
      throw new IllegalStateException("worker wall-clock timeout exceeded " + stage);
    }
  }

  private static int exitCodeFor(String status) {
    return switch (status) {
      case "ok" -> EXIT_OK;
      case "timeout" -> EXIT_TIMEOUT;
      default -> EXIT_FAILED;
    };
  }

  private static Map<String, Object> requestRecord(
      DecoderModel model,
      Job v,
      int[] prompt,
      int index,
      String kind,
      double primeS,
      ExecutionCapture capture) {
    capture.reset();
    MLXMemory.resetPeak();
    long t0 = System.nanoTime();
    double[] eventS = new double[v.emittedTokens()];
    List<Integer> eventTokens = new ArrayList<>(v.emittedTokens());
    int[] count = {0};
    GenerationConfig policy = GenerationConfig.greedyDefaults(v.emittedTokens(), Set.of());
    GenerationRequest request =
        new GenerationRequest(prompt, policy, CancellationToken.NONE)
            .withCachePolicy(GenerationCachePolicy.full())
            .withExecutionOptions(v.options());
    final GenerationResult result =
        model.generate(
            request,
            event -> {
              if (event.tokenId() != null) {
                double at = (System.nanoTime() - t0) / 1_000_000_000d;
                if (count[0] < eventS.length) {
                  eventS[count[0]] = at;
                  eventTokens.add(event.tokenId());
                }
                count[0]++;
              }
            });
    final long returnedNanos = System.nanoTime();

    require(
        capture.asyncCalls == 1 && capture.compiledCalls == 1,
        "expected exactly one execution decision per flag per generate call");
    boolean asyncExpected = v.options().asyncDecode();
    require(
        capture.requestedAsync == asyncExpected
            && capture.effectiveAsync == asyncExpected
            && capture.asyncFallback == null,
        "asyncDecode effective decision mismatch for arm "
            + v.arm()
            + ": fallback="
            + capture.asyncFallback);
    boolean compiledExpected = v.expectedCompiledEffective();
    require(
        capture.requestedCompiled == v.options().compiledActivations()
            && capture.effectiveCompiled == compiledExpected
            && (capture.compiledFallback == null)
                == (compiledExpected || !v.options().compiledActivations()),
        "compiledActivations effective decision mismatch for arm "
            + v.arm()
            + ": fallback="
            + capture.compiledFallback);

    int n = v.emittedTokens();
    double returnS = (returnedNanos - t0) / 1_000_000_000d;
    boolean increasing = eventS[0] > 0;
    for (int i = 1; i < n; i++) {
      increasing &= eventS[i] > eventS[i - 1];
    }
    require(
        count[0] == n
            && eventTokens.size() == n
            && result.generatedTokenIds().equals(eventTokens)
            && result.finishReason() == FinishReason.MAX_TOKENS
            && increasing
            && returnS >= eventS[n - 1],
        "request token/event contract violated (events=" + count[0] + ")");

    Map<String, Object> record = new LinkedHashMap<>();
    record.put("index", index);
    record.put("kind", kind);
    record.put("prime_s", primeS);
    record.put("prime_excluded", true);
    record.put("ttft_s", eventS[0]);
    record.put("prefill_s", null);
    record.put("streaming_decode_tps", (n - 1) / (eventS[n - 1] - eventS[0]));
    record.put("event_s", toBoxed(eventS));
    record.put("tokens", List.copyOf(eventTokens));
    record.put("full_generation_s", eventS[n - 1]);
    record.put("return_s", returnS);
    record.put("emitted", n);
    record.put("finish_reason", "max-tokens");
    record.put("io_affected", v.ioAffected());
    record.put("memory", memorySnapshot(MLXMemory.peakBytes()));
    Map<String, Object> execution = new LinkedHashMap<>();
    execution.put("requested_async", capture.requestedAsync);
    execution.put("effective_async", capture.effectiveAsync);
    execution.put("async_fallback", capture.asyncFallback);
    execution.put("requested_compiled", capture.requestedCompiled);
    execution.put("effective_compiled", capture.effectiveCompiled);
    execution.put("compiled_fallback", capture.compiledFallback);
    record.put("execution", execution);
    return record;
  }

  private static List<Double> toBoxed(double[] values) {
    List<Double> out = new ArrayList<>(values.length);
    for (double value : values) {
      out.add(value);
    }
    return out;
  }

  private static Map<String, Object> memorySnapshot(long peakBytes) {
    long rss = currentRssBytes();
    long active = MLXMemory.activeBytes();
    long cached = MLXMemory.cachedBytes();
    require(
        rss > 0 && active >= 0 && cached >= 0 && peakBytes >= active,
        "memory sample contract violated (active="
            + active
            + ", cached="
            + cached
            + ", peak="
            + peakBytes
            + ", rss="
            + rss
            + ")");
    Map<String, Object> memory = new LinkedHashMap<>();
    memory.put("active_bytes", active);
    memory.put("peak_active_bytes", peakBytes);
    memory.put("cached_bytes", cached);
    memory.put("rss_bytes", rss);
    return memory;
  }

  private static double prime(Path artifactDir) throws IOException {
    final long start = System.nanoTime();
    List<Path> files;
    try (var stream = Files.list(artifactDir)) {
      files =
          stream
              .filter(f -> f.getFileName().toString().endsWith(".safetensors"))
              .sorted(Comparator.comparing(p -> p.getFileName().toString()))
              .toList();
    }
    byte[] chunk = new byte[PRIME_CHUNK];
    long total = 0;
    for (Path file : files) {
      try (InputStream in = Files.newInputStream(file)) {
        int read;
        while ((read = in.read(chunk)) >= 0) {
          total += read;
        }
      }
    }
    require(total > 0, "safetensors prime read no bytes");
    return (System.nanoTime() - start) / 1_000_000_000d;
  }

  private static long currentRssBytes() {
    try {
      Process process =
          new ProcessBuilder("ps", "-o", "rss=", "-p", Long.toString(ProcessHandle.current().pid()))
              .redirectErrorStream(true)
              .start();
      if (!process.waitFor(10, TimeUnit.SECONDS)) {
        process.destroyForcibly();
        throw new IllegalStateException("ps RSS sample timed out");
      }
      String out =
          new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8).strip();
      long bytes = process.exitValue() == 0 && !out.isEmpty() ? Long.parseLong(out) * 1024L : 0L;
      require(bytes > 0, "RSS sample must be positive");
      return bytes;
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new IllegalStateException("interrupted during ps RSS sample", e);
    } catch (IOException | NumberFormatException e) {
      throw new IllegalStateException("ps RSS sample failed", e);
    }
  }

  private static void watchdog(Run run, long deadlineNanos) {
    try {
      while (!run.done.get()) {
        Thread.sleep(200L);
        if (run.done.get() || System.nanoTime() < deadlineNanos) {
          continue;
        }
        run.timedOut.set(true);
        Thread.sleep(WATCHDOG_GRACE_MS);
        if (run.done.get()) {
          return;
        }
        synchronized (run.reportLock) {
          if (run.done.get()) {
            return;
          }
          run.status = "timeout";
          run.failureReason = "worker wall-clock timeout exceeded (watchdog backstop)";
          run.done.set(true);
          writeReport(run);
        }
        run.exitHook.accept(EXIT_TIMEOUT);
        return;
      }
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
    } catch (Exception e) {
      System.err.println("watchdog failure: " + e);
      run.exitHook.accept(EXIT_TIMEOUT);
    }
  }

  /** Validates schema, arm mapping, manifest/prompt/contract digests and artifact file digests. */
  static Job validateJob(JsonNode job, Anchors anchors) {
    require(job != null && job.isObject(), "job must be a JSON object");
    require(JOB_SCHEMA.equals(job.path("schema").asText(null)), "worker job schema");
    require(
        ADAPTER.equals(job.path("adapter").asText(null)),
        "adapter must be production-pipeline (controlled is synchronous and never relabeled)");
    require("headline".equals(job.path("mode").asText(null)), "mode must be headline");
    String arm = job.path("arm").asText(null);
    final DecodeExecutionOptions options = optionsForArm(arm);

    Path manifestPath = anchors.canonicalManifest();
    Path jobManifest = Path.of(job.path("manifest_path").asText("")).toAbsolutePath().normalize();
    require(
        jobManifest.equals(manifestPath.toAbsolutePath().normalize()),
        "manifest_path must be canonical workloads.json");
    byte[] manifestBytes;
    JsonNode manifest;
    try {
      manifestBytes = Files.readAllBytes(manifestPath);
      manifest = MAPPER.readTree(manifestBytes);
    } catch (IOException e) {
      throw new IllegalArgumentException("cannot read canonical manifest: " + e.getMessage());
    }
    String manifestSha = sha256Bytes(manifestBytes);
    require(manifestSha.equals(job.path("manifest_sha256").asText(null)), "manifest sha256");

    Path repoDir = Path.of(job.path("repo_dir").asText("")).toAbsolutePath().normalize();
    require(
        repoDir.equals(anchors.canonicalRepo().toAbsolutePath().normalize()),
        "repo_dir must equal the canonical repository root");

    byte[] contractBytes;
    try {
      contractBytes = Files.readAllBytes(anchors.metricContract());
    } catch (IOException e) {
      throw new IllegalArgumentException("cannot read comparison metric contract: " + e);
    }
    String contractSha = sha256Bytes(contractBytes);
    require(
        contractSha.equals(job.path("metric_contract_sha256").asText(null)),
        "comparison metric contract digest mismatch");

    String caseName = job.path("case").asText(null);
    Integer promptLength = intOrNull(job.get("prompt_length"));
    JsonNode caseNode = null;
    for (JsonNode c : manifest.path("text_cases")) {
      if (caseName != null && caseName.equals(c.path("name").asText(null))) {
        caseNode = c;
      }
    }
    require(caseNode != null, "case is not a manifest text case: " + caseName);
    final String role = caseNode.path("role").asText(null);
    boolean frozenLength = false;
    for (JsonNode length : manifest.path("controlled_generation").path("prompt_lengths")) {
      if (promptLength != null && length.asInt() == promptLength) {
        frozenLength = true;
      }
    }
    require(frozenLength, "prompt_length is not a frozen manifest length");

    JsonNode policy = manifest.path("run_policy");
    JsonNode requestsNode = job.path("requests");
    Integer first = intOrNull(requestsNode.get("first"));
    Integer warmups = intOrNull(requestsNode.get("warmups"));
    Integer measured = intOrNull(requestsNode.get("measured"));
    require(
        first != null
            && warmups != null
            && measured != null
            && first.equals(intOrNull(policy.path("first_requests")))
            && warmups.equals(intOrNull(policy.path("warmups")))
            && measured.equals(intOrNull(policy.path("measured_requests"))),
        "requests must match manifest run_policy counts");
    Integer emittedTokens = intOrNull(job.get("emitted_tokens"));
    require(
        emittedTokens != null
            && emittedTokens >= 2
            && emittedTokens.equals(intOrNull(policy.path("emitted_tokens"))),
        "emitted_tokens must equal manifest run_policy.emitted_tokens");
    Integer timeoutS = intOrNull(job.get("timeout_s"));
    require(timeoutS != null && timeoutS > 0 && timeoutS <= 86400, "timeout_s must be in 1..86400");
    String precisionEnv = job.path("precision_env").asText(null);
    require(
        "0".equals(precisionEnv) || "1".equals(precisionEnv), "precision_env must be '0' or '1'");

    Path artifactDir = Path.of(job.path("artifact_dir").asText(""));
    require(Files.isDirectory(artifactDir), "artifact_dir does not exist");
    for (var entry : caseNode.path("files").properties()) {
      Path file = artifactDir.resolve(entry.getKey());
      require(Files.isRegularFile(file), "checkpoint file missing: " + entry.getKey());
      require(
          sha256File(file).equals(entry.getValue().path("sha256").asText(null)),
          "checkpoint digest mismatch for " + entry.getKey());
    }
    Set<String> pinnedSt = new TreeSet<>();
    for (String name : caseNode.path("files").propertyNames()) {
      if (name.endsWith(".safetensors")) {
        pinnedSt.add(name);
      }
    }
    Set<String> presentSt = new TreeSet<>();
    try (var stream = Files.list(artifactDir)) {
      stream
          .filter(f -> f.getFileName().toString().endsWith(".safetensors"))
          .forEach(f -> presentSt.add(f.getFileName().toString()));
    } catch (IOException e) {
      throw new IllegalArgumentException("unreadable artifact_dir: " + e.getMessage());
    }
    require(presentSt.equals(pinnedSt), "artifact_dir safetensors set differs from pinned set");

    JsonNode promptEntry =
        caseNode.path("prompts").path("per_length").path(String.valueOf(promptLength));
    JsonNode ids = promptEntry.path("ids");
    require(promptEntry.isObject() && ids.isArray(), "frozen prompt entry missing ids");
    List<Integer> prompt = new ArrayList<>();
    ids.forEach(i -> prompt.add(i.asInt()));
    require(prompt.size() == promptLength, "frozen prompt length mismatch");
    String promptSha = promptEntry.path("sha256").asText(null);
    require(promptSha.equals(job.path("prompt_sha256").asText(null)), "job prompt sha mismatch");
    StringBuilder canonical = new StringBuilder("[");
    for (int i = 0; i < prompt.size(); i++) {
      if (i > 0) {
        canonical.append(',');
      }
      canonical.append(prompt.get(i));
    }
    canonical.append(']');
    require(
        sha256Bytes(canonical.toString().getBytes(StandardCharsets.UTF_8)).equals(promptSha),
        "frozen prompt canonical sha256 mismatch");

    String rawOutDir = job.path("out_dir").asText("");
    require(!rawOutDir.isBlank(), "out_dir must be a non-blank path");
    Path outDir = Path.of(rawOutDir);
    require(Files.isDirectory(outDir), "out_dir must exist (created by launcher)");
    require(!Files.exists(outDir.resolve("report.json")), "out_dir already has report.json");

    boolean ioAffected = false;
    for (JsonNode cell : policy.path("io_affected_cells")) {
      if ((caseName + "/" + promptLength).equals(cell.asText(""))) {
        ioAffected = true;
      }
    }
    return new Job(
        arm,
        options,
        caseName,
        role,
        promptLength,
        first,
        warmups,
        measured,
        emittedTokens,
        timeoutS,
        precisionEnv,
        artifactDir,
        manifestSha,
        outDir,
        List.copyOf(prompt),
        promptSha,
        contractSha,
        ioAffected);
  }

  /**
   * Arm-to-flag table from plan §6: B off/off, A on/off, C off/on, AC on/on; P is not a Java arm.
   */
  static DecodeExecutionOptions optionsForArm(String arm) {
    return switch (arm == null ? "" : arm) {
      case "B" -> DecodeExecutionOptions.defaults();
      case "A" -> DecodeExecutionOptions.defaults().withAsyncDecode(true);
      case "C" -> DecodeExecutionOptions.defaults().withCompiledActivations(true);
      case "AC" ->
          DecodeExecutionOptions.defaults().withAsyncDecode(true).withCompiledActivations(true);
      default ->
          throw new IllegalArgumentException(
              "Java comparison worker arm must be B, A, C or AC: " + arm);
    };
  }

  private static Map<String, Object> identity(
      Job v, Anchors anchors, String expectedGitSha, boolean enforceGit) {
    final Map<String, Object> map = new LinkedHashMap<>();
    String sha = git(anchors.canonicalRepo(), "rev-parse", "HEAD");
    String status = git(anchors.canonicalRepo(), "status", "--porcelain");
    boolean dirty = status == null || !status.isEmpty();
    if (enforceGit) {
      require(
          !dirty && sha != null && sha.equals(expectedGitSha),
          "checkout must be clean and match launcher git_sha");
    }
    Map<String, Object> code = new LinkedHashMap<>();
    code.put("sha", sha == null ? "" : sha);
    code.put("dirty", dirty);
    map.put("code", code);
    map.put("manifest_sha256", v.manifestSha());
    map.put("precision_env", "MLX_ENABLE_TF32=" + v.precisionEnv());
    map.put(
        "java",
        Map.of(
            "version",
            System.getProperty("java.version", ""),
            "vendor",
            System.getProperty("java.vendor", ""),
            "flags",
            String.join(
                " ",
                java.lang.management.ManagementFactory.getRuntimeMXBean().getInputArguments())));
    Map<String, Object> device = new LinkedHashMap<>();
    device.put("device_name", hostSysctl("hw.model", "unknown"));
    device.put("memory_size_bytes", hostSysctlLong("hw.memsize", 0L));
    device.put("max_recommended_working_set_bytes", null);
    map.put("device", device);
    map.put("cache_regime", "primed-per-request");
    map.put("io_affected", v.ioAffected());
    map.put("instrumented", false);
    map.put("adapter", ADAPTER);
    return map;
  }

  static void requireUninstrumented(List<String> arguments) {
    require(!BindingCounterAgent.isInstalled(), "binding counter agent is installed");
    require(
        arguments.stream()
            .noneMatch(
                arg ->
                    arg.startsWith("-javaagent")
                        || arg.startsWith("-agentlib")
                        || arg.startsWith("-agentpath")
                        || arg.startsWith("-Xrun")
                        || arg.startsWith("-XX:StartFlightRecording")
                        || arg.startsWith("-XX:+FlightRecorder")),
        "comparison worker requires a JVM without agents or flight recording");
  }

  private static String hostSysctl(String key, String fallback) {
    String value = commandOutput(List.of("sysctl", "-n", key), 5);
    return value == null || value.isEmpty() ? fallback : value;
  }

  private static long hostSysctlLong(String key, long fallback) {
    try {
      return Long.parseLong(hostSysctl(key, ""));
    } catch (NumberFormatException e) {
      return fallback;
    }
  }

  private static String git(Path dir, String... args) {
    List<String> command = new ArrayList<>(List.of("git", "-C", dir.toString()));
    command.addAll(Arrays.asList(args));
    return commandOutput(command, 30);
  }

  private static String commandOutput(List<String> command, long timeoutSeconds) {
    Path output = null;
    Process process = null;
    try {
      output = Files.createTempFile("comparison-command-", ".txt");
      process =
          new ProcessBuilder(command)
              .redirectError(ProcessBuilder.Redirect.DISCARD)
              .redirectOutput(output.toFile())
              .start();
      if (!process.waitFor(timeoutSeconds, TimeUnit.SECONDS)) {
        return null;
      }
      return process.exitValue() == 0 ? Files.readString(output).strip() : null;
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      return null;
    } catch (IOException e) {
      return null;
    } finally {
      if (process != null && process.isAlive()) {
        process.destroyForcibly();
      }
      if (output != null) {
        try {
          Files.deleteIfExists(output);
        } catch (IOException ignored) {
          // Best-effort cleanup of the subprocess output.
        }
      }
    }
  }

  private static void claim(Path outDir) throws IOException {
    require(Files.isDirectory(outDir), "out_dir must exist before claim");
    try {
      Files.writeString(
          outDir.resolve("worker-claim"),
          MAPPER.writeValueAsString(Map.of("pid", ProcessHandle.current().pid(), "utc", utcNow())),
          StandardCharsets.UTF_8,
          StandardOpenOption.CREATE_NEW);
    } catch (FileAlreadyExistsException e) {
      throw new IOException("output folder already claimed by another worker", e);
    }
  }

  private static void writeMarker(Path path, Map<String, Object> fields) throws IOException {
    Files.writeString(
        path,
        MAPPER.writeValueAsString(fields),
        StandardCharsets.UTF_8,
        StandardOpenOption.CREATE_NEW);
  }

  private static boolean writeReport(Run run) {
    synchronized (run.reportLock) {
      if (run.reportWritten) {
        return false;
      }
      Path target = run.outDir.resolve("report.json");
      if (Files.exists(target)) {
        return false;
      }
      run.reportWritten = true;
      run.utcEnd = utcNow();
      Map<String, Object> worker = new LinkedHashMap<>();
      worker.put("runtime", "java");
      worker.put("pid", ProcessHandle.current().pid());
      worker.put("adapter", ADAPTER);
      worker.put("case", run.caseName);
      worker.put("prompt_length", run.promptLength);
      worker.put("mode", "headline");
      worker.put("arm", run.arm);
      worker.put("execution_options", run.optionsBlock);
      worker.put("instrumentation", "none");
      worker.put("status", run.status);
      worker.put("failure_reason", run.failureReason);
      worker.put("utc_start", run.utcStart);
      worker.put("utc_end", run.utcEnd);
      worker.put("identity", run.identity);
      worker.put("load_s", run.loadS);
      worker.put("load_state", run.loadState);
      worker.put("load_memory", run.loadMemory);
      worker.put("requests", List.copyOf(run.requests));
      Map<String, Object> root = Map.of("schema", REPORT_SCHEMA, "worker", worker);
      Path tmp = run.outDir.resolve(".report-" + ProcessHandle.current().pid() + ".tmp");
      try {
        Files.writeString(
            tmp,
            MAPPER.writeValueAsString(root),
            StandardCharsets.UTF_8,
            StandardOpenOption.CREATE,
            StandardOpenOption.TRUNCATE_EXISTING);
        try {
          Files.move(tmp, target, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException e) {
          Files.move(tmp, target);
        }
        return true;
      } catch (Exception e) {
        try {
          Files.deleteIfExists(tmp);
        } catch (IOException ignored) {
          // Keep the original write failure.
        }
        return false;
      }
    }
  }

  private static Anchors canonicalAnchors() {
    try {
      Path location =
          Path.of(
                  ComparisonWorker.class
                      .getProtectionDomain()
                      .getCodeSource()
                      .getLocation()
                      .toURI())
              .toAbsolutePath()
              .normalize();
      for (Path dir = location; dir != null; dir = dir.getParent()) {
        if (Files.isRegularFile(dir.resolve("tools/decode-baseline/workloads.json"))
            && Files.isRegularFile(dir.resolve("settings.gradle"))) {
          return Anchors.ofRepo(dir);
        }
      }
      throw new IllegalStateException("cannot locate repository root from " + location);
    } catch (URISyntaxException e) {
      throw new IllegalStateException("cannot resolve code source URI", e);
    }
  }

  private static String utcNow() {
    return Instant.now().toString();
  }

  private static Integer intOrNull(JsonNode node) {
    return node != null && node.isIntegralNumber() && node.canConvertToInt() ? node.asInt() : null;
  }

  private static String sha256File(Path path) {
    try (InputStream in = Files.newInputStream(path)) {
      MessageDigest digest = MessageDigest.getInstance("SHA-256");
      byte[] chunk = new byte[1 << 20];
      int read;
      while ((read = in.read(chunk)) >= 0) {
        digest.update(chunk, 0, read);
      }
      return HexFormat.of().formatHex(digest.digest());
    } catch (Exception e) {
      throw new IllegalArgumentException("cannot hash " + path + ": " + e.getMessage());
    }
  }

  private static String sha256Bytes(byte[] bytes) {
    try {
      return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
    } catch (NoSuchAlgorithmException e) {
      throw new IllegalStateException("SHA-256 unavailable", e);
    }
  }

  private static void require(boolean condition, String reason) {
    if (!condition) {
      throw new IllegalArgumentException(reason);
    }
  }
}
