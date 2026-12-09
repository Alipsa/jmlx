package se.alipsa.jmlx.models;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import se.alipsa.jmlx.ffi.EnabledIfNativeAvailable;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.node.ObjectNode;

/**
 * Phase 9.1 WP0 native gate: runs the Java capture worker end to end in-process against the tiny
 * all-zero llama artifact (vocab 4 — every logit is 0.0, so every greedy selection is token 0,
 * first-maximum tie-break). The plan binding, repository identity and process environment are
 * seam-injected so the run is deterministic on any native host; the offline validation matrix lives
 * in {@link LogitCaptureWorkerTest}.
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

    // A second run refuses the existing capture and leaves the first one untouched.
    byte[] before = Files.readAllBytes(capturePath);
    assertThrows(
        LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.run(job.deepCopy()));
    assertEquals(before.length, Files.readAllBytes(capturePath).length);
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
