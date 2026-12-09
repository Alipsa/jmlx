package se.alipsa.jmlx.models;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import se.alipsa.jmlx.core.MLX;
import se.alipsa.jmlx.core.MLXArray;
import se.alipsa.jmlx.ffi.EnabledIfNativeAvailable;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.nn.KVCache;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.node.ObjectNode;

/**
 * Phase 9.1 WP0 native gate: runs the Java capture worker end to end in-process against the tiny
 * llama artifact. The all-zero artifact (vocab 4 — every logit is 0.0, so every greedy selection is
 * token 0, first-maximum tie-break) pins the frozen shape and the tie-break rule; a seeded,
 * non-degenerate variant of the same checkpoint pins the capture's semantics against an independent
 * fresh-cache replay, which an all-zero artifact cannot do (every row is 0.0 either way). The plan
 * binding, repository identity and process environment are seam-injected so the run is
 * deterministic on any native host; the offline validation matrix lives in {@link
 * LogitCaptureWorkerTest}.
 */
@EnabledIfNativeAvailable
class LogitCaptureWorkerProtocolTest {
  private static final ObjectMapper MAPPER = new ObjectMapper();
  private static final String CODE_SHA = "a".repeat(40);
  private static final String[] ARTIFACT_FILES = {
    "config.json", "generation_config.json", "model.safetensors", "tokenizer.json"
  };

  /** The tiny checkpoint stores exactly these tensors, all FLOAT32. */
  private static final int TINY_TENSOR_COUNT = 11;

  @AfterEach
  void resetSeams() {
    LogitCaptureWorker.resetTestSeams();
  }

  /** The job for a tiny-artifact workspace with the seams installed; returns the job node. */
  private ObjectNode job(Path temp, Path artifact) throws Exception {
    final Path policyPath = temp.resolve("policy.json");
    ObjectNode policy = MAPPER.createObjectNode();
    policy.put("schema", LogitCaptureWorker.POLICY_SCHEMA);
    policy.put("case", "tiny-llama");
    policy.put("precision", 1);
    policy.put("code_sha", CODE_SHA);
    policy.put("protocol_sha256", "3".repeat(64));
    policy.put("workloads_sha256", "4".repeat(64));
    policy.put("absolute_tolerance", 0.125);
    policy.put("relative_tolerance", 0);
    policy.put("minimum_greedy_margin", 0.05);
    policy.put("reviewed_by", "fixture reviewer");
    policy.put("reason", "analytic test policy, not a model tolerance");
    Files.write(policyPath, MAPPER.writeValueAsBytes(policy));

    ObjectNode modelFiles = MAPPER.createObjectNode();
    for (String name : ARTIFACT_FILES) {
      modelFiles
          .putObject(name)
          .put("sha256", LogitCaptureWorker.sha256File(artifact.resolve(name)));
    }
    ObjectNode expectedHistogram = MAPPER.createObjectNode().put("F32", TINY_TENSOR_COUNT);

    ObjectNode job = MAPPER.createObjectNode();
    job.put("schema", LogitCaptureWorker.JOB_SCHEMA);
    job.put("runtime", "java");
    job.put("case", "tiny-llama");
    job.put("precision", 1);
    job.put("policy_path", policyPath.toString());
    job.put("policy_sha256", LogitCaptureWorker.sha256File(policyPath));
    job.put("code_sha", CODE_SHA);
    job.put("protocol_sha256", "3".repeat(64));
    job.put("workloads_sha256", "4".repeat(64));
    job.put("model_revision", "c".repeat(40));
    job.set("model_files", modelFiles);
    job.set("expected_dtype_histogram", expectedHistogram);
    job.put("vocab_size", 4);
    int[] promptIds = BaselineWorkerTestSupport.promptIds(32);
    int[] continuation = Arrays.copyOfRange(BaselineWorkerTestSupport.promptIds(512), 32, 64);
    for (int id : promptIds) {
      job.withArray("prompt_ids").add(id);
    }
    for (int id : continuation) {
      job.withArray("fixed_continuation_ids").add(id);
    }
    job.put("artifact_dir", artifact.toString());
    job.put("output_path", temp.resolve("capture.json").toString());
    job.put("producer_source_path", LogitCaptureWorker.PRODUCER_SOURCE_PATH);
    job.put(
        "producer_source_sha256",
        LogitCaptureWorker.sha256File(repoRoot().resolve(LogitCaptureWorker.PRODUCER_SOURCE_PATH)));

    LogitCaptureWorker.setPlanBindingForTest(
        new LogitCaptureWorker.PlanBinding(
            "tiny-llama",
            "c".repeat(40),
            modelFiles,
            expectedHistogram,
            4,
            promptIds,
            continuation));
    LogitCaptureWorker.setRepoIdentityForTest(Map.of("sha", CODE_SHA, "dirty", false));
    LogitCaptureWorker.setProcessEnvironmentForTest(Map.of("MLX_ENABLE_TF32", "1"));
    return job;
  }

  /** The repository root resolved from this test class's own compiled location. */
  private static Path repoRoot() throws Exception {
    Path dir =
        Path.of(
                LogitCaptureWorkerProtocolTest.class
                    .getResource("LogitCaptureWorkerProtocolTest.class")
                    .toURI())
            .toAbsolutePath()
            .getParent();
    while (dir != null && !Files.isRegularFile(dir.resolve("settings.gradle"))) {
      dir = dir.getParent();
    }
    assertNotNull(dir, "repository root not found");
    return dir;
  }

  @Test
  void runsTheSharedPrefillCaptureAgainstTheTinyArtifact(@TempDir Path temp) throws Exception {
    Path artifact = temp.resolve("artifact");
    BaselineWorkerTestSupport.writeTinyArtifact(artifact);
    ObjectNode job = job(temp, artifact);

    assertEquals(LogitCaptureWorker.EXIT_OK, LogitCaptureWorker.run(job));

    Path capturePath = temp.resolve("capture.json");
    assertTrue(Files.isRegularFile(capturePath));
    JsonNode capture = MAPPER.readTree(capturePath.toFile());
    assertEquals(LogitCaptureWorker.CAPTURE_FIELDS.size(), capture.size());
    assertEquals(LogitCaptureWorker.CAPTURE_SCHEMA, capture.path("schema").asString(null));
    assertEquals("java", capture.path("runtime").asString(null));
    assertEquals("historical-controlled", capture.path("adapter").asString(null));
    assertEquals("tiny-llama", capture.path("case").asString(null));
    assertEquals(1, capture.path("precision").asInt());
    assertEquals(CODE_SHA, capture.path("code_sha").asString(null));
    assertEquals(false, capture.path("dirty").asBoolean());
    assertEquals("3".repeat(64), capture.path("protocol_sha256").asString(null));
    assertEquals("4".repeat(64), capture.path("workloads_sha256").asString(null));
    assertEquals(
        LogitCaptureWorker.sha256File(temp.resolve("policy.json")),
        capture.path("policy_sha256").asString(null));
    assertEquals("c".repeat(40), capture.path("model_revision").asString(null));
    assertEquals(TINY_TENSOR_COUNT, capture.path("stored_dtype_histogram").path("F32").asInt());
    assertTrue(capture.path("runtime_version").asString("").startsWith("java "));
    assertTrue(capture.path("runtime_version").asString("").contains("native mlxMetal="));
    // The compile environment the job attests: absent, with a null value.
    JsonNode compileEnvironment = capture.path("compile_environment");
    assertEquals(2, compileEnvironment.size());
    assertTrue(compileEnvironment.path("present").isBoolean());
    assertEquals(false, compileEnvironment.path("present").asBoolean());
    assertTrue(compileEnvironment.path("value").isNull());

    // The frozen shape: 33 fixed rows, 16 greedy rows, full 4-entry vocabulary rows.
    JsonNode fixed = capture.path("fixed_logits");
    JsonNode greedy = capture.path("greedy_logits");
    assertEquals(LogitCaptureWorker.FIXED_LOGIT_ROWS, fixed.size());
    assertEquals(LogitCaptureWorker.GREEDY_LOGIT_ROWS, greedy.size());
    for (JsonNode row : fixed) {
      assertEquals(4, row.size());
      for (JsonNode value : row) {
        // All-zero weights: every projection is exactly 0.0 on both sequences.
        assertEquals(0.0, value.asDouble());
      }
    }
    for (JsonNode row : greedy) {
      assertEquals(4, row.size());
      for (JsonNode value : row) {
        assertEquals(0.0, value.asDouble());
      }
    }
    // One evaluated prefill shared by both sequences.
    assertEquals(fixed.get(0), greedy.get(0));
    // The first-maximum rule over the all-zero rows selects token 0 everywhere.
    JsonNode tokens = capture.path("greedy_tokens");
    assertEquals(16, tokens.size());
    for (JsonNode token : tokens) {
      assertEquals(0, token.asInt());
    }
    // The context is the planned one, id for id.
    for (int index = 0; index < 32; index++) {
      assertEquals(index % 4, capture.path("prompt_ids").get(index).asInt());
      assertEquals((32 + index) % 4, capture.path("fixed_continuation_ids").get(index).asInt());
    }
    // No temp file survives the exclusive write.
    try (var listing = Files.list(temp)) {
      for (Path path : listing.toList()) {
        assertTrue(
            !path.getFileName().toString().startsWith(".capture.json.tmp."),
            "temp file survived: " + path);
      }
    }

    // A second run refuses the existing capture and leaves the first one untouched, byte for
    // byte.
    byte[] before = Files.readAllBytes(capturePath);
    assertThrows(
        LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.run(job.deepCopy()));
    assertArrayEquals(before, Files.readAllBytes(capturePath));
  }

  /**
   * The seeded artifact produces position-dependent, non-zero logits, so this is the capture's
   * semantic gate: every captured row must equal a row of an independent fresh-cache replay fed the
   * same tokens (a second model load, the test's own copy of the projection contract, no shared
   * cache state whatsoever). A fork-aliased cache, a never-advanced cache or swapped sequences all
   * diverge here, and none of them is detectable with the all-zero artifact, where every row is 0.0
   * either way.
   */
  @Test
  void theSeededArtifactCaptureMatchesAnIndependentFreshCacheReplay(@TempDir Path temp)
      throws Exception {
    Path artifact = temp.resolve("artifact");
    BaselineWorkerTestSupport.writeSeededTinyArtifact(artifact, 20261209L);
    ObjectNode job = job(temp, artifact);
    assertEquals(LogitCaptureWorker.EXIT_OK, LogitCaptureWorker.run(job));
    JsonNode capture = MAPPER.readTree(temp.resolve("capture.json").toFile());
    JsonNode fixed = capture.path("fixed_logits");
    JsonNode greedy = capture.path("greedy_logits");
    final JsonNode tokens = capture.path("greedy_tokens");
    assertEquals(LogitCaptureWorker.FIXED_LOGIT_ROWS, fixed.size());
    assertEquals(LogitCaptureWorker.GREEDY_LOGIT_ROWS, greedy.size());

    // The capture's own non-degeneracy: the seeded weights produce non-zero logits, the two
    // sequences diverge after the shared prefill, and the fixed rows are not one repeated row
    // (a cache that never advanced would repeat rows).
    double[] prefill = row(fixed.get(0));
    assertTrue(anyNonZero(prefill), "the seeded artifact produced an all-zero prefill row");
    Set<List<Double>> distinctFixed = new HashSet<>();
    for (int index = 1; index < fixed.size(); index++) {
      distinctFixed.add(boxed(row(fixed.get(index))));
    }
    assertTrue(
        distinctFixed.size() > 1, "every fixed row is identical: the cache may never advance");
    // Seed-dependent: the fixed sequence's first continuation token is
    // promptIds[32] = 32 % 4 = 0, so this divergence assertion holds only while
    // argmax(prefill) != 0 for seed 20261209 — if a future seed made the greedy
    // continuation feed the same token 0 first, both rows would coincide without
    // any worker bug. The replay comparisons below are seed-independent.
    assertFalse(
        Arrays.equals(row(fixed.get(1)), row(greedy.get(1))),
        "the two sequences did not diverge after the shared prefill");

    // Independent replays: fresh caches, a second model load, the same tokens. The greedy replay
    // is fed the capture's own recorded tokens, so it proves the captured rows are what a clean
    // loop produces — not merely self-consistent.
    int[] promptIds = BaselineWorkerTestSupport.promptIds(LogitCaptureWorker.PROMPT_LENGTH);
    int[] continuation =
        Arrays.copyOfRange(
            BaselineWorkerTestSupport.promptIds(512),
            LogitCaptureWorker.PROMPT_LENGTH,
            LogitCaptureWorker.PROMPT_LENGTH + LogitCaptureWorker.FIXED_LOGIT_ROWS - 1);
    List<double[]> oracleFixed = replayFixed(artifact, promptIds, continuation);
    List<Integer> capturedTokens = new ArrayList<>();
    for (JsonNode token : tokens) {
      capturedTokens.add(token.asInt());
    }
    List<double[]> oracleGreedy =
        replayGreedy(
            artifact, promptIds, capturedTokens.subList(0, LogitCaptureWorker.GREEDY_STEPS));

    // Both sequences share the single evaluated prefill row...
    assertArrayEquals(oracleFixed.get(0), prefill);
    assertArrayEquals(oracleGreedy.get(0), row(greedy.get(0)));
    // ...and every post-prefill row equals its fresh-cache replay, bit for bit.
    for (int index = 0; index < continuation.length; index++) {
      assertArrayEquals(
          oracleFixed.get(index + 1),
          row(fixed.get(index + 1)),
          "fixed row " + (index + 1) + " differs from the fresh-cache replay");
    }
    for (int index = 0; index < LogitCaptureWorker.GREEDY_STEPS; index++) {
      assertArrayEquals(
          oracleGreedy.get(index + 1),
          row(greedy.get(index + 1)),
          "greedy row " + (index + 1) + " differs from the fresh-cache replay");
    }
    // The recorded greedy tokens are the first-maximum rule over the recorded rows, recomputed
    // with the test's own argmax.
    assertEquals(LogitCaptureWorker.GREEDY_LOGIT_ROWS, tokens.size());
    for (int index = 0; index < greedy.size(); index++) {
      assertEquals(
          firstMaximum(row(greedy.get(index))), tokens.get(index).asInt(), "greedy token " + index);
    }
  }

  // --- The replay side of the oracle: the test's own copy of the projection contract. ---

  /** A fresh-cache replay of the fixed sequence: the prefill, then the continuation steps. */
  private static List<double[]> replayFixed(Path artifact, int[] promptIds, int[] continuation)
      throws Exception {
    try (MLXScope scope = new MLXScope()) {
      DecoderModel model = loadDecoder(scope, artifact);
      MLXScope request = scope.newChild();
      try {
        List<KVCache> caches = BaselineAdapters.freshCaches(model, request);
        List<double[]> rows = new ArrayList<>();
        rows.add(prefillRow(model, caches, request, promptIds));
        for (int fed : continuation) {
          rows.add(stepRow(model, caches, request, fed));
        }
        return rows;
      } finally {
        request.close();
      }
    }
  }

  /**
   * A fresh-cache replay of the greedy sequence: the prefill, then one step per fed token. The
   * tokens come from the capture itself, so this proves the captured rows are what a clean loop
   * produces.
   */
  private static List<double[]> replayGreedy(
      Path artifact, int[] promptIds, List<Integer> fedTokens) throws Exception {
    try (MLXScope scope = new MLXScope()) {
      DecoderModel model = loadDecoder(scope, artifact);
      MLXScope request = scope.newChild();
      try {
        List<KVCache> caches = BaselineAdapters.freshCaches(model, request);
        List<double[]> rows = new ArrayList<>();
        rows.add(prefillRow(model, caches, request, promptIds));
        for (int fed : fedTokens) {
          rows.add(stepRow(model, caches, request, fed));
        }
        return rows;
      } finally {
        request.close();
      }
    }
  }

  private static DecoderModel loadDecoder(MLXScope scope, Path artifact) throws Exception {
    TextGenerationModel loaded = TextGenerationModels.load(scope, artifact);
    assertTrue(loaded instanceof DecoderModel, "the tiny artifact must load as a DecoderModel");
    return (DecoderModel) loaded;
  }

  /** The prefill projection: the evaluated last-position row over the whole prompt. */
  private static double[] prefillRow(
      DecoderModel model, List<KVCache> caches, MLXScope request, int[] ids) {
    MLXScope activation = request.newChild();
    try {
      MLXArray tokens = MLX.array(activation, ids, new int[] {1, ids.length});
      MLXArray logits = model.stepLogits(tokens, caches, new int[] {ids.length}, null);
      evaluate(logits, caches);
      return toDoubleRow(logits.toFloatArray());
    } finally {
      activation.close();
    }
  }

  /** One cached one-token step; the evaluated last-position row read back. */
  private static double[] stepRow(
      DecoderModel model, List<KVCache> caches, MLXScope request, int fed) {
    MLXScope activation = request.newChild();
    try {
      MLXArray tokens = MLX.array(activation, new int[] {fed}, new int[] {1, 1});
      MLXArray logits = model.decode(tokens, caches, null, null);
      evaluate(logits, caches);
      return toDoubleRow(logits.toFloatArray());
    } finally {
      activation.close();
    }
  }

  /** Evaluates the lazy logits together with the cache arrays the step advanced. */
  private static void evaluate(MLXArray logits, List<KVCache> caches) {
    MLXArray[] cacheArrays = DecoderModel.stepCacheArrays(caches);
    MLXArray[] all = new MLXArray[cacheArrays.length + 1];
    all[0] = logits;
    System.arraycopy(cacheArrays, 0, all, 1, cacheArrays.length);
    MLX.eval(all);
  }

  private static double[] row(JsonNode node) {
    double[] out = new double[node.size()];
    for (int index = 0; index < node.size(); index++) {
      out[index] = node.get(index).asDouble();
    }
    return out;
  }

  private static List<Double> boxed(double[] values) {
    List<Double> out = new ArrayList<>(values.length);
    for (double value : values) {
      out.add(value);
    }
    return out;
  }

  private static double[] toDoubleRow(float[] values) {
    double[] out = new double[values.length];
    for (int index = 0; index < values.length; index++) {
      out[index] = values[index];
    }
    return out;
  }

  private static boolean anyNonZero(double[] row) {
    for (double value : row) {
      if (value != 0.0) {
        return true;
      }
    }
    return false;
  }

  /** The first-maximum rule with lowest-index ties, the test's own copy. */
  private static int firstMaximum(double[] row) {
    int best = 0;
    for (int index = 1; index < row.length; index++) {
      if (row[index] > row[best]) {
        best = index;
      }
    }
    return best;
  }

  @Test
  void tamperedArtifactFailsBeforeAnyCaptureExists(@TempDir Path temp) throws Exception {
    Path artifact = temp.resolve("artifact");
    BaselineWorkerTestSupport.writeTinyArtifact(artifact);
    ObjectNode job = job(temp, artifact);
    Path weights = artifact.resolve("model.safetensors");
    byte[] original = Files.readAllBytes(weights);
    Files.write(weights, new byte[] {(byte) (original[0] ^ 0xFF)});
    LogitCaptureWorker.WorkerError error =
        assertThrows(
            LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.run(job.deepCopy()));
    assertTrue(error.getMessage().contains("digest mismatch"), error.getMessage());
    assertTrue(!Files.exists(temp.resolve("capture.json")));
  }

  @Test
  void dirtyCheckoutFailsBeforeAnyCaptureExists(@TempDir Path temp) throws Exception {
    Path artifact = temp.resolve("artifact");
    BaselineWorkerTestSupport.writeTinyArtifact(artifact);
    ObjectNode job = job(temp, artifact);
    LogitCaptureWorker.setRepoIdentityForTest(Map.of("sha", CODE_SHA, "dirty", true));
    LogitCaptureWorker.WorkerError error =
        assertThrows(
            LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.run(job.deepCopy()));
    assertTrue(error.getMessage().contains("clean tree"), error.getMessage());
    assertTrue(!Files.exists(temp.resolve("capture.json")));
  }

  @Test
  void theProducerAttestationNamesThisWorkersOwnSource(@TempDir Path temp) throws Exception {
    // The job builder pins this class's real source digest; the worker re-hashes it from the
    // anchored checkout. A mismatch names the producer coordinate.
    Path artifact = temp.resolve("artifact");
    BaselineWorkerTestSupport.writeTinyArtifact(artifact);
    ObjectNode job = job(temp, artifact);
    job.put("producer_source_sha256", "0".repeat(64));
    LogitCaptureWorker.WorkerError error =
        assertThrows(
            LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.run(job.deepCopy()));
    assertTrue(error.getMessage().contains("producer source SHA-256"), error.getMessage());
    assertTrue(!Files.exists(temp.resolve("capture.json")));
  }

  /** The tiny artifact's stored-dtype histogram, recomputed from the real safetensors header. */
  @Test
  void theTinyArtifactHistogramMatchesThePinnedExpectation(@TempDir Path temp) throws Exception {
    Path artifact = temp.resolve("artifact");
    BaselineWorkerTestSupport.writeTinyArtifact(artifact);
    ObjectNode job = job(temp, artifact);
    // Validation alone recomputes the histogram from the real safetensors header; no capture is
    // written by validate().
    LogitCaptureWorker.Validated validated = LogitCaptureWorker.validate(job);
    Map<String, Integer> histogram = validated.storedHistogram();
    assertEquals(Map.of("F32", TINY_TENSOR_COUNT), histogram);
    assertTrue(!Files.exists(temp.resolve("capture.json")));
  }
}
