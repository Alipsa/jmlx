package se.alipsa.jmlx.models;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import se.alipsa.jmlx.ffi.EnabledIfNativeAvailable;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.node.ObjectNode;

/**
 * Contract and tiny-model execution tests for the WP5 production-pipeline {@link ComparisonWorker}.
 */
@EnabledIfNativeAvailable
class ComparisonWorkerTest {
  private static final ObjectMapper MAPPER = new ObjectMapper();

  @Test
  void armFlagTableMatchesPlanSix() {
    assertFlags("B", false, false);
    assertFlags("A", true, false);
    assertFlags("C", false, true);
    assertFlags("AC", true, true);
    for (String bad : new String[] {"P", "b", "", null}) {
      assertThrows(IllegalArgumentException.class, () -> ComparisonWorker.optionsForArm(bad));
    }
  }

  private static void assertFlags(String arm, boolean async, boolean compiled) {
    DecodeExecutionOptions options = ComparisonWorker.optionsForArm(arm);
    assertEquals(async, options.asyncDecode());
    assertEquals(compiled, options.compiledActivations());
  }

  @Test
  void validateJobEnforcesSchemaDigestsAndWorkloadContract(@TempDir Path temp) throws Exception {
    Fixture fixture = fixture(temp, "dense-unquantized");
    ComparisonWorker.Job job = ComparisonWorker.validateJob(fixture.job, fixture.anchors);
    assertEquals(4, job.totalRequests());
    assertFalse(job.expectedCompiledEffective(), "arm B never requests compiled activation");
    assertEquals(12, job.prompt().size());

    fixture.job.put("arm", "C");
    assertTrue(
        ComparisonWorker.validateJob(fixture.job, fixture.anchors).expectedCompiledEffective());

    Map<String, Object> moeManifest = fixture.manifestMap("moe");
    writeJson(fixture.repo.resolve("tools/decode-baseline/workloads.json"), moeManifest);
    fixture.job.put(
        "manifest_sha256", sha256(fixture.repo.resolve("tools/decode-baseline/workloads.json")));
    ComparisonWorker.Job moeJob = ComparisonWorker.validateJob(fixture.job, fixture.anchors);
    assertFalse(moeJob.expectedCompiledEffective());
    assertTrue(moeJob.options().compiledActivations(), "arm C requests compiled even on MoE");
    fixture.job.put("arm", "B");

    assertRejected(fixture, "schema", "other-schema");
    assertRejected(fixture, "adapter", "controlled");
    assertRejected(fixture, "arm", "P");
    assertRejected(fixture, "emitted_tokens", 8);
    assertRejected(fixture, "timeout_s", 0);
    assertRejected(fixture, "timeout_s", 90000);
    assertRejected(fixture, "precision_env", "true");
    assertRejected(fixture, "metric_contract_sha256", "0".repeat(64));
    assertRejected(fixture, "manifest_sha256", "0".repeat(64));
    assertRejected(fixture, "prompt_sha256", "0".repeat(64));
    assertRejected(fixture, "repo_dir", temp.getParent().toString());
    assertRejected(fixture, "out_dir", "");
    assertRejected(fixture, "out_dir", "   ");

    ObjectNode blankOut = fixture.job.deepCopy();
    blankOut.put("out_dir", "");
    Path blankPath = temp.resolve("blank-out-job.json");
    writeJson(blankPath, blankOut);
    assertEquals(ComparisonWorker.EXIT_FAILED, ComparisonWorker.run(blankPath, fixture.anchors));
    assertFalse(Files.exists(Path.of("worker-claim")), "blank out_dir must not claim cwd");

    ObjectNode wrongRequests = fixture.job.deepCopy();
    ((ObjectNode) wrongRequests.get("requests")).put("measured", 3);
    Path badJob = temp.resolve("bad-requests-job.json");
    writeJson(badJob, wrongRequests);
    assertThrows(
        IllegalArgumentException.class,
        () ->
            ComparisonWorker.validateJob(
                MAPPER.readTree(Files.readString(badJob)), fixture.anchors));

    Files.writeString(fixture.artifact.resolve("extra.safetensors"), "extra");
    assertThrows(
        IllegalArgumentException.class,
        () -> ComparisonWorker.validateJob(fixture.job, fixture.anchors));
    Files.delete(fixture.artifact.resolve("extra.safetensors"));

    Files.writeString(fixture.outDir.resolve("report.json"), "{}");
    assertThrows(
        IllegalArgumentException.class,
        () -> ComparisonWorker.validateJob(fixture.job, fixture.anchors));
  }

  @Test
  void errorsAreReportedBeforeRethrowAndAgentsAreRejected(@TempDir Path temp) throws Exception {
    for (Error error :
        List.of(
            new ExceptionInInitializerError("native load"),
            new NoClassDefFoundError("native holder"),
            new OutOfMemoryError("synthetic OOM"))) {
      Path directory = Files.createDirectory(temp.resolve(error.getClass().getSimpleName()));
      Fixture fixture = fixture(directory, "dense-unquantized");
      Path job = directory.resolve("job.json");
      writeJson(job, fixture.job);
      assertEquals(
          error,
          assertThrows(
              Error.class,
              () ->
                  ComparisonWorker.run(
                      job,
                      fixture.anchors,
                      () -> {
                        throw error;
                      })));
      JsonNode worker =
          MAPPER.readTree(Files.readString(fixture.outDir.resolve("report.json"))).path("worker");
      assertEquals("failed", worker.path("status").asText());
      assertTrue(worker.path("failure_reason").asText().contains(error.getClass().getSimpleName()));
    }
    ComparisonWorker.requireUninstrumented(List.of("-Xmx512m"));
    for (String flag :
        List.of(
            "-javaagent:counter.jar",
            "-agentlib:jdwp",
            "-agentpath:/profiler",
            "-Xrunjdwp:transport=dt_socket",
            "-XX:StartFlightRecording=filename=profile.jfr",
            "-XX:+FlightRecorder")) {
      assertThrows(
          IllegalArgumentException.class,
          () -> ComparisonWorker.requireUninstrumented(List.of(flag)));
    }
  }

  @Test
  void launcherAcceptsClasspathProducedByGradle(@TempDir Path temp) throws Exception {
    Path repo = Path.of(System.getProperty("jmlx.repository.root"));
    Path classpath = repo.resolve("build/decode-performance/models-test-classpath.txt");
    assertTrue(Files.isRegularFile(classpath), "Gradle must write the real worker classpath");
    String script =
        """
        import os, sys
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        from comparison_launcher import classpath_entries
        text = Path(sys.argv[2]).read_text()
        entries = classpath_entries(text)
        paths = [Path(p).resolve() for p in text.strip().split(os.pathsep)]
        assert len(entries) == len(paths)
        assert any(p.name == 'main' and p.parent.name == 'resources' for p in paths)
        for path, entry in zip(paths, entries):
            assert entry['path'] == str(path)
            if not path.exists():
                assert entry == {'path': str(path), 'kind': 'absent'}
            else:
                assert entry['kind'] in ('file', 'directory') and len(entry['sha256']) == 64
        assert entries == classpath_entries(text)
        print('Gradle classpath OK')
        """;
    Path output = temp.resolve("classpath-check.txt");
    Process process =
        new ProcessBuilder(
                "python3",
                "-I",
                "-c",
                script,
                repo.resolve("tools/decode-performance").toString(),
                classpath.toString())
            .redirectErrorStream(true)
            .redirectOutput(output.toFile())
            .start();
    try {
      assertTrue(process.waitFor(30, TimeUnit.SECONDS), "classpath check timed out");
      String text = Files.readString(output);
      assertEquals(0, process.exitValue(), text);
      assertTrue(text.contains("Gradle classpath OK"));
    } finally {
      if (process.isAlive()) {
        process.destroyForcibly();
      }
    }
  }

  @Test
  void allFourArmsRunEndToEndOnTinyLlamaWithIdenticalTokensAndObservedFlags(@TempDir Path temp)
      throws Exception {
    Path checkpoint = temp.resolve("checkpoint");
    TinyCheckpoints.randomLlama(checkpoint, 17L, 2, false, false);

    // Fixture manifest lists exactly the checkpoint's files for validateJob's digest loop.
    Path artifact = temp.resolve("artifact");
    Files.createDirectories(artifact);
    Files.copy(checkpoint.resolve("config.json"), artifact.resolve("config.json"));
    Files.copy(checkpoint.resolve("model.safetensors"), artifact.resolve("model.safetensors"));

    int promptLength = 12;
    final int emitted = 12;
    List<Integer> prompt = new ArrayList<>();
    for (int i = 0; i < promptLength; i++) {
      prompt.add(i % 8);
    }

    Map<String, Object> files = new LinkedHashMap<>();
    for (String name : List.of("config.json", "model.safetensors")) {
      files.put(name, Map.of("sha256", sha256(artifact.resolve(name))));
    }
    String promptSha = sha256Bytes(canonicalIds(prompt).getBytes(StandardCharsets.UTF_8));
    Map<String, Object> manifest = new LinkedHashMap<>();
    manifest.put(
        "text_cases",
        List.of(
            Map.of(
                "name",
                "tiny-llama",
                "role",
                "dense-unquantized",
                "files",
                files,
                "prompts",
                Map.of("per_length", Map.of("12", Map.of("ids", prompt, "sha256", promptSha))))));
    manifest.put("controlled_generation", Map.of("prompt_lengths", List.of(12)));
    manifest.put(
        "run_policy",
        Map.of(
            "first_requests",
            1,
            "warmups",
            1,
            "measured_requests",
            2,
            "emitted_tokens",
            emitted,
            "worker_timeout_s",
            1800,
            "cache_regime",
            "primed-per-request",
            "io_affected_cells",
            List.of()));
    Path repo = temp.resolve("repo");
    Path manifestPath = repo.resolve("tools/decode-baseline/workloads.json");
    writeJson(manifestPath, manifest);
    Path contractPath = repo.resolve("tools/decode-performance/v1/comparison-metrics.json");
    writeJson(
        contractPath,
        Map.of(
            "schema",
            "jmlx-decode-performance-comparison-metric-contract-1",
            "adapter",
            "production-pipeline"));
    Path outRoot = temp.resolve("runs");
    Files.createDirectories(outRoot);

    List<List<List<Integer>>> tokensByArm = new ArrayList<>();
    Map<String, List<Integer>> firstTokens = new LinkedHashMap<>();
    for (String arm : List.of("B", "A", "C", "AC")) {
      Path outDir = Files.createDirectories(outRoot.resolve(arm));
      Map<String, Object> job = baseJob(artifact, manifestPath, repo, outDir, contractPath);
      job.put("arm", arm);
      job.put("case", "tiny-llama");
      job.put("prompt_length", promptLength);
      job.put("requests", Map.of("first", 1, "warmups", 1, "measured", 2));
      job.put("emitted_tokens", emitted);
      job.put("timeout_s", 1800);
      job.put("precision_env", System.getenv().getOrDefault("MLX_ENABLE_TF32", "1"));
      job.put("prompt_sha256", promptSha);
      job.put("manifest_sha256", sha256(manifestPath));
      Path jobPath = outDir.resolve("job.json");
      writeJson(jobPath, job);

      ComparisonWorker.Anchors anchors =
          new ComparisonWorker.Anchors(manifestPath, repo, contractPath);
      int exit = ComparisonWorker.run(jobPath, anchors);
      String failure =
          Files.exists(outDir.resolve("report.json"))
              ? MAPPER
                  .readTree(Files.readString(outDir.resolve("report.json")))
                  .path("worker")
                  .path("failure_reason")
                  .asText("")
              : "no report.json";
      assertEquals(0, exit, arm + " exit; failure=" + failure);
      assertTrue(Files.exists(outDir.resolve("worker-claim")));
      assertTrue(Files.exists(outDir.resolve("worker-ready")));

      JsonNode report = MAPPER.readTree(Files.readString(outDir.resolve("report.json")));
      JsonNode worker = report.path("worker");
      assertEquals("jmlx-decode-comparison-1", report.path("schema").asText());
      assertEquals("ok", worker.path("status").asText());
      assertEquals("production-pipeline", worker.path("adapter").asText());
      assertEquals(arm, worker.path("arm").asText());
      assertEquals(4, worker.path("requests").size());
      List<List<Integer>> armTokens = new ArrayList<>();
      boolean expectedAsync = arm.equals("A") || arm.equals("AC");
      boolean expectedCompiled = arm.equals("C") || arm.equals("AC");
      for (JsonNode request : worker.path("requests")) {
        assertEquals(12, request.path("tokens").size());
        assertEquals("max-tokens", request.path("finish_reason").asText());
        assertTrue(request.path("prime_excluded").asBoolean());
        assertTrue(request.path("memory").path("active_bytes").asLong() > 0);
        assertTrue(
            request.path("memory").path("peak_active_bytes").asLong()
                >= request.path("memory").path("active_bytes").asLong());
        assertTrue(request.path("memory").path("rss_bytes").asLong() > 0);
        JsonNode execution = request.path("execution");
        assertEquals(expectedAsync, execution.path("effective_async").asBoolean());
        assertEquals(expectedCompiled, execution.path("effective_compiled").asBoolean());
        List<Integer> ids = new ArrayList<>();
        request.path("tokens").forEach(t -> ids.add(t.asInt()));
        armTokens.add(ids);
      }
      tokensByArm.add(armTokens);
      firstTokens.put(arm, armTokens.get(0));

      // Sticky claim: a second invocation into the same directory is refused.
      assertEquals(ComparisonWorker.EXIT_FAILED, ComparisonWorker.run(jobPath, anchors));
    }

    for (int i = 1; i < tokensByArm.size(); i++) {
      for (int request = 0; request < tokensByArm.get(0).size(); request++) {
        assertArrayEquals(
            tokensByArm.get(0).get(request).stream().mapToInt(Integer::intValue).toArray(),
            tokensByArm.get(i).get(request).stream().mapToInt(Integer::intValue).toArray(),
            "greedy tokens must match across arms");
      }
    }
    assertNotNull(firstTokens.get("AC"));
  }

  @Test
  void moeArmsRecordCompiledFallbackAndPipelinedAsyncWithMatchingTokens(@TempDir Path temp)
      throws Exception {
    Path repoRoot = Path.of(System.getProperty("jmlx.repository.root"));
    Path mixtral = repoRoot.resolve("tools/hf-reference/goldens/checkpoints/mixtral");
    assertTrue(Files.isDirectory(mixtral), "committed tiny mixtral checkpoint present");

    Map<String, Object> files = new LinkedHashMap<>();
    List<String> names = new ArrayList<>();
    try (var stream = Files.list(mixtral)) {
      stream
          .filter(Files::isRegularFile)
          .sorted()
          .forEach(f -> names.add(f.getFileName().toString()));
    }
    for (String name : names) {
      files.put(name, Map.of("sha256", sha256(mixtral.resolve(name))));
    }
    int promptLength = 12;
    final int emitted = 12;
    List<Integer> prompt = new ArrayList<>();
    for (int i = 0; i < promptLength; i++) {
      prompt.add((7 * i + 3) % 120 + 1);
    }
    String promptSha = sha256Bytes(canonicalIds(prompt).getBytes(StandardCharsets.UTF_8));
    Map<String, Object> manifest = new LinkedHashMap<>();
    manifest.put(
        "text_cases",
        List.of(
            Map.of(
                "name",
                "tiny-moe",
                "role",
                "moe",
                "files",
                files,
                "prompts",
                Map.of("per_length", Map.of("12", Map.of("ids", prompt, "sha256", promptSha))))));
    manifest.put("controlled_generation", Map.of("prompt_lengths", List.of(12)));
    manifest.put(
        "run_policy",
        Map.of(
            "first_requests",
            1,
            "warmups",
            1,
            "measured_requests",
            2,
            "emitted_tokens",
            emitted,
            "worker_timeout_s",
            1800,
            "cache_regime",
            "primed-per-request",
            "io_affected_cells",
            List.of()));
    Path repo = temp.resolve("repo");
    Path manifestPath = repo.resolve("tools/decode-baseline/workloads.json");
    writeJson(manifestPath, manifest);
    Path contractPath = repo.resolve("tools/decode-performance/v1/comparison-metrics.json");
    writeJson(
        contractPath,
        Map.of(
            "schema",
            "jmlx-decode-performance-comparison-metric-contract-1",
            "adapter",
            "production-pipeline"));
    ComparisonWorker.Anchors anchors =
        new ComparisonWorker.Anchors(manifestPath, repo, contractPath);

    List<List<List<Integer>>> tokensByArm = new ArrayList<>();
    for (String arm : List.of("B", "A", "C", "AC")) {
      Path outDir = Files.createDirectories(temp.resolve("runs").resolve(arm));
      Map<String, Object> job = baseJob(mixtral, manifestPath, repo, outDir, contractPath);
      job.put("arm", arm);
      job.put("case", "tiny-moe");
      job.put("prompt_length", promptLength);
      job.put("requests", Map.of("first", 1, "warmups", 1, "measured", 2));
      job.put("emitted_tokens", emitted);
      job.put("timeout_s", 1800);
      job.put("precision_env", System.getenv().getOrDefault("MLX_ENABLE_TF32", "1"));
      job.put("prompt_sha256", promptSha);
      job.put("manifest_sha256", sha256(manifestPath));
      Path jobPath = outDir.resolve("job.json");
      writeJson(jobPath, job);

      int exit = ComparisonWorker.run(jobPath, anchors);
      assertEquals(0, exit, arm + " MoE worker exit");
      JsonNode report = MAPPER.readTree(Files.readString(outDir.resolve("report.json")));
      JsonNode worker = report.path("worker");
      assertEquals("ok", worker.path("status").asText(), worker.path("failure_reason").asText());
      boolean expectedAsync = arm.equals("A") || arm.equals("AC");
      boolean requestedCompiled = arm.equals("C") || arm.equals("AC");
      List<List<Integer>> armTokens = new ArrayList<>();
      for (JsonNode request : worker.path("requests")) {
        JsonNode execution = request.path("execution");
        assertEquals(expectedAsync, execution.path("requested_async").asBoolean());
        assertEquals(expectedAsync, execution.path("effective_async").asBoolean());
        assertTrue(execution.path("async_fallback").isNull());
        assertEquals(requestedCompiled, execution.path("requested_compiled").asBoolean());
        assertFalse(execution.path("effective_compiled").asBoolean(), "MoE never compiles SwiGLU");
        if (requestedCompiled) {
          assertFalse(execution.path("compiled_fallback").asText("").isBlank());
        } else {
          assertTrue(execution.path("compiled_fallback").isNull());
        }
        List<Integer> ids = new ArrayList<>();
        request.path("tokens").forEach(t -> ids.add(t.asInt()));
        armTokens.add(ids);
      }
      tokensByArm.add(armTokens);
    }
    for (int a = 1; a < tokensByArm.size(); a++) {
      assertEquals(tokensByArm.get(0), tokensByArm.get(a), "MoE greedy tokens match across arms");
    }
  }

  /**
   * Guards against fixture drift: runs fresh 26x128 Java worker reports through Python {@code
   * worker_metrics} and requires report/worker/request/execution/memory key sets to match the
   * committed real-report fixture.
   */
  @Test
  void freshWorkerReportsMatchFixtureKeysAndPassPythonWorkerMetrics(@TempDir Path temp)
      throws Exception {
    final Path repoRoot = Path.of(System.getProperty("jmlx.repository.root"));
    Path work = temp.resolve("fresh");
    Path cleanRepo = Files.createDirectories(work.resolve("clean-repo"));
    git(cleanRepo, "init", "-q");
    git(
        cleanRepo,
        "-c",
        "user.email=test@test",
        "-c",
        "user.name=test",
        "commit",
        "--allow-empty",
        "-qm",
        "init");
    String gitSha = git(cleanRepo, "rev-parse", "HEAD").trim();

    Path llama = work.resolve("llama-checkpoint");
    TinyCheckpoints.randomLlama(llama, 17L, 2, false, false);
    Path mixtral = repoRoot.resolve("tools/hf-reference/goldens/checkpoints/mixtral");
    Path contract = repoRoot.resolve("tools/decode-performance/v1/comparison-metrics.json");

    Path fixturePath =
        repoRoot.resolve("scripts/tests/fixtures/comparison-worker-real-reports.json");
    assertTrue(Files.isRegularFile(fixturePath), "committed real-report fixture present");
    JsonNode fixture = MAPPER.readTree(Files.readString(fixturePath, StandardCharsets.UTF_8));

    String[] arms = {"AC", "C"};
    String[] keys = {"dense_ac", "moe_c"};
    boolean[] moeFlags = {false, true};
    String[] roles = {"dense-unquantized", "moe"};
    int[] lengths = {12, 1};
    Path[] artifacts = {llama, mixtral};
    String[] caseNames = {"tiny-dense", "tiny-moe"};

    for (int c = 0; c < keys.length; c++) {
      Path artifact = artifacts[c];
      int promptLength = lengths[c];
      final String caseName = caseNames[c];
      Map<String, Object> files = new LinkedHashMap<>();
      List<String> names = new ArrayList<>();
      try (var stream = Files.list(artifact)) {
        stream
            .filter(Files::isRegularFile)
            .sorted()
            .forEach(f -> names.add(f.getFileName().toString()));
      }
      for (String name : names) {
        files.put(name, Map.of("sha256", sha256(artifact.resolve(name))));
      }
      List<Integer> ids = new ArrayList<>();
      for (int i = 0; i < promptLength; i++) {
        ids.add((i % 8) + 1);
      }
      String promptSha = sha256Bytes(canonicalIds(ids).getBytes(StandardCharsets.UTF_8));
      Map<String, Object> manifest = new LinkedHashMap<>();
      manifest.put(
          "text_cases",
          List.of(
              Map.of(
                  "name",
                  caseName,
                  "role",
                  roles[c],
                  "files",
                  files,
                  "prompts",
                  Map.of(
                      "per_length",
                      Map.of(
                          String.valueOf(promptLength),
                          Map.of("ids", ids, "sha256", promptSha))))));
      manifest.put("controlled_generation", Map.of("prompt_lengths", List.of(promptLength)));
      manifest.put(
          "run_policy",
          Map.of(
              "first_requests",
              1,
              "warmups",
              5,
              "measured_requests",
              20,
              "emitted_tokens",
              128,
              "worker_timeout_s",
              1800,
              "cache_regime",
              "primed-per-request",
              "io_affected_cells",
              List.of()));
      Path manifestPath = work.resolve("manifest-" + keys[c] + ".json");
      writeJson(manifestPath, manifest);

      Path outDir = Files.createDirectories(work.resolve("runs").resolve(keys[c]));
      Map<String, Object> job = baseJob(artifact, manifestPath, cleanRepo, outDir, contract);
      job.put("arm", arms[c]);
      job.put("case", caseName);
      job.put("prompt_length", promptLength);
      job.put("requests", Map.of("first", 1, "warmups", 5, "measured", 20));
      job.put("emitted_tokens", 128);
      job.put("timeout_s", 3600);
      String tf32 = System.getenv("MLX_ENABLE_TF32");
      job.put("precision_env", tf32 == null ? "1" : tf32);
      job.put("prompt_sha256", promptSha);
      job.put("manifest_sha256", sha256(manifestPath));
      job.put("git_sha", gitSha);
      Path jobPath = outDir.resolve("job.json");
      writeJson(jobPath, job);

      ComparisonWorker.Anchors anchors =
          new ComparisonWorker.Anchors(manifestPath, cleanRepo, contract);
      int exit = ComparisonWorker.run(jobPath, anchors);
      assertEquals(0, exit, keys[c] + " fresh worker run must exit 0");

      Path rawPath = outDir.resolve("report.json");
      JsonNode raw = MAPPER.readTree(Files.readString(rawPath, StandardCharsets.UTF_8));
      JsonNode fixtureRaw = fixture.path(keys[c]).path("raw");
      assertEquals(fixtureRaw.propertyNames(), raw.propertyNames(), "report top-level keys");
      assertEquals(
          fixtureRaw.path("worker").propertyNames(),
          raw.path("worker").propertyNames(),
          "report worker keys");
      assertEquals(
          fixtureRaw.path("worker").path("requests").get(0).propertyNames(),
          raw.path("worker").path("requests").get(0).propertyNames(),
          "request keys");
      assertEquals(
          fixtureRaw.path("worker").path("requests").get(0).path("memory").propertyNames(),
          raw.path("worker").path("requests").get(0).path("memory").propertyNames(),
          "memory keys");

      Map<String, Object> outer = new LinkedHashMap<>();
      outer.put("identity", Map.of("arm", arms[c]));
      outer.put("git_sha", gitSha);
      outer.put("inner_job", job);
      outer.put("moe_cell", moeFlags[c]);
      Path outerPath = outDir.resolve("python-check-outer.json");
      writeJson(outerPath, outer);

      String script =
          """
          import json, sys
          sys.path.insert(0, sys.argv[1])
          from comparison_metrics import worker_metrics
          with open(sys.argv[2]) as f:
              raw = json.load(f)
          with open(sys.argv[3]) as f:
              outer = json.load(f)
          m = worker_metrics(raw, outer, outer['moe_cell'])
          assert len(m['tokens']) == 26 and all(len(t) == 128 for t in m['tokens'])
          assert set(m['m']) == {
              'streaming_decode_tps', 'ttft_s', 'full_generation_s', 'inter_token_p50_s',
              'inter_token_p90_s', 'active_bytes', 'cached_bytes', 'peak_active_bytes',
              'sampled_rss_max_bytes'}
          print('worker_metrics OK')
          """;
      Path pythonOutput = outDir.resolve("python-check-output.txt");
      Process process =
          new ProcessBuilder(
                  "python3",
                  "-I",
                  "-c",
                  script,
                  repoRoot.resolve("tools/decode-performance").toString(),
                  rawPath.toString(),
                  outerPath.toString())
              .redirectErrorStream(true)
              .redirectOutput(pythonOutput.toFile())
              .start();
      try {
        assertTrue(process.waitFor(120, TimeUnit.SECONDS), "python worker_metrics check timed out");
      } finally {
        if (process.isAlive()) {
          process.destroyForcibly();
        }
      }
      String output = Files.readString(pythonOutput);
      assertEquals(
          0, process.exitValue(), "python worker_metrics rejected fresh report: " + output);
      assertTrue(output.contains("worker_metrics OK"));
    }
  }

  private static String git(Path dir, String... args) throws Exception {
    List<String> command = new ArrayList<>(List.of("git", "-C", dir.toString()));
    for (String arg : args) {
      command.add(arg);
    }
    Path output = Files.createTempFile("comparison-test-git-", ".txt");
    Process process = null;
    try {
      process =
          new ProcessBuilder(command)
              .redirectErrorStream(true)
              .redirectOutput(output.toFile())
              .start();
      assertTrue(process.waitFor(30, TimeUnit.SECONDS), "git timed out");
      String out = Files.readString(output);
      assertEquals(0, process.exitValue(), "git failed: " + out);
      return out;
    } finally {
      if (process != null && process.isAlive()) {
        process.destroyForcibly();
      }
      Files.deleteIfExists(output);
    }
  }

  private static void assertRejected(Fixture fixture, String field, Object value) {
    ObjectNode copy = fixture.job.deepCopy();
    copy.putPOJO(field, value);
    Path path = fixture.outDir.resolve("invalid-" + field + "-" + System.nanoTime() + ".json");
    writeJson(path, copy);
    assertThrows(
        IllegalArgumentException.class,
        () ->
            ComparisonWorker.validateJob(MAPPER.readTree(Files.readString(path)), fixture.anchors),
        field);
  }

  private static final class Fixture {
    final Path repo;
    final Path artifact;
    final Path outDir;
    final Path contract;
    final ComparisonWorker.Anchors anchors;
    final Map<String, Object> manifest;
    final ObjectNode job;

    Fixture(
        Path repo,
        Path artifact,
        Path outDir,
        Path contract,
        ComparisonWorker.Anchors anchors,
        Map<String, Object> manifest,
        ObjectNode job) {
      this.repo = repo;
      this.artifact = artifact;
      this.outDir = outDir;
      this.contract = contract;
      this.anchors = anchors;
      this.manifest = manifest;
      this.job = job;
    }

    Map<String, Object> manifestMap(String role) {
      @SuppressWarnings("unchecked")
      Map<String, Object> m = new LinkedHashMap<>(manifest);
      List<Map<String, Object>> cases = new ArrayList<>();
      for (Map<String, Object> c : (List<Map<String, Object>>) manifest.get("text_cases")) {
        Map<String, Object> copy = new LinkedHashMap<>(c);
        copy.put("role", role);
        cases.add(copy);
      }
      m.put("text_cases", cases);
      return m;
    }
  }

  private static Fixture fixture(Path temp, String role) throws Exception {
    Path repo = Files.createDirectories(temp.resolve("repo"));
    Path artifact = Files.createDirectories(temp.resolve("artifact"));
    final Path outDir = Files.createDirectories(temp.resolve("out"));
    Path contract = repo.resolve("tools/decode-performance/v1/comparison-metrics.json");
    writeJson(
        contract,
        Map.of(
            "schema",
            "jmlx-decode-performance-comparison-metric-contract-1",
            "adapter",
            "production-pipeline"));

    Files.writeString(artifact.resolve("config.json"), "{\"model_type\":\"llama\"}");
    Files.writeString(artifact.resolve("model.safetensors"), "fake-weights-for-digest-check");
    Map<String, Object> files = new LinkedHashMap<>();
    files.put("config.json", Map.of("sha256", sha256(artifact.resolve("config.json"))));
    files.put("model.safetensors", Map.of("sha256", sha256(artifact.resolve("model.safetensors"))));
    List<Integer> ids = new ArrayList<>();
    for (int i = 0; i < 12; i++) {
      ids.add(i);
    }
    String promptSha = sha256Bytes(canonicalIds(ids).getBytes(StandardCharsets.UTF_8));
    Map<String, Object> manifest = new LinkedHashMap<>();
    manifest.put(
        "text_cases",
        List.of(
            Map.of(
                "name",
                "tiny",
                "role",
                role,
                "files",
                files,
                "prompts",
                Map.of("per_length", Map.of("12", Map.of("ids", ids, "sha256", promptSha))))));
    manifest.put("controlled_generation", Map.of("prompt_lengths", List.of(12)));
    manifest.put(
        "run_policy",
        Map.of(
            "first_requests",
            1,
            "warmups",
            1,
            "measured_requests",
            2,
            "emitted_tokens",
            12,
            "worker_timeout_s",
            1800,
            "cache_regime",
            "primed-per-request",
            "io_affected_cells",
            List.of()));
    Path manifestPath = repo.resolve("tools/decode-baseline/workloads.json");
    writeJson(manifestPath, manifest);

    final ComparisonWorker.Anchors anchors =
        new ComparisonWorker.Anchors(manifestPath, repo, contract);
    Map<String, Object> job = baseJob(artifact, manifestPath, repo, outDir, contract);
    job.put("arm", "B");
    job.put("case", "tiny");
    job.put("prompt_length", 12);
    job.put("requests", Map.of("first", 1, "warmups", 1, "measured", 2));
    job.put("emitted_tokens", 12);
    job.put("timeout_s", 3600);
    job.put("precision_env", "1");
    job.put("prompt_sha256", promptSha);
    job.put("manifest_sha256", sha256(manifestPath));
    return new Fixture(
        repo, artifact, outDir, contract, anchors, manifest, MAPPER.valueToTree(job));
  }

  private static Map<String, Object> baseJob(
      Path artifact, Path manifestPath, Path repo, Path outDir, Path contract) throws Exception {
    Map<String, Object> job = new LinkedHashMap<>();
    job.put("schema", ComparisonWorker.JOB_SCHEMA);
    job.put("adapter", ComparisonWorker.ADAPTER);
    job.put("mode", "headline");
    job.put("artifact_dir", artifact.toString());
    job.put("manifest_path", manifestPath.toString());
    job.put("repo_dir", repo.toString());
    job.put("out_dir", outDir.toString());
    job.put("metric_contract_sha256", sha256(contract));
    return job;
  }

  private static String canonicalIds(List<Integer> ids) {
    StringBuilder sb = new StringBuilder("[");
    for (int i = 0; i < ids.size(); i++) {
      if (i > 0) {
        sb.append(',');
      }
      sb.append(ids.get(i));
    }
    return sb.append(']').toString();
  }

  private static void writeJson(Path path, Object value) {
    try {
      Files.createDirectories(path.getParent());
      Files.writeString(path, MAPPER.writeValueAsString(value), StandardCharsets.UTF_8);
    } catch (Exception e) {
      throw new RuntimeException(e);
    }
  }

  private static String sha256(Path path) throws Exception {
    return sha256Bytes(Files.readAllBytes(path));
  }

  private static String sha256Bytes(byte[] bytes) throws Exception {
    return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
  }
}
