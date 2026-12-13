package se.alipsa.jmlx.models;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.node.ObjectNode;

/**
 * Phase 9.1 WP0 offline gate for the Java capture worker: the job shape, the policy binding, the
 * plan re-derivation (against the repository's own pinned v1 copies), the artifact inventory, the
 * producer attestation, the capture assembly and the exclusive write — all without a native runtime
 * or a real checkpoint. The seam-injected identity/environment fixtures keep this class runnable on
 * hosts without native bootstrap; the end-to-end capture run lives in {@link
 * LogitCaptureWorkerProtocolTest}.
 */
class LogitCaptureWorkerTest {
  private static final ObjectMapper MAPPER = new ObjectMapper();
  private static final String CODE_SHA = "a".repeat(40);

  @AfterEach
  void resetSeams() {
    LogitCaptureWorker.resetTestSeams();
    System.clearProperty("jmlx.library.path");
  }

  // --- Fixture construction. ---

  /**
   * A fake safetensors file: u64-LE header length plus the JSON header, like the Python fixture.
   */
  private static byte[] safetensorsBytes(String dtype) {
    ObjectNode header = MAPPER.createObjectNode();
    ObjectNode entry = header.putObject("layer.0.weight");
    entry.put("dtype", dtype);
    entry.putArray("shape").add(2);
    entry.putArray("data_offsets").add(0).add(8);
    header.putObject("__metadata__").put("format", "pt");
    byte[] payload = MAPPER.writeValueAsBytes(header);
    byte[] out = new byte[8 + payload.length];
    long length = payload.length;
    for (int index = 0; index < 8; index++) {
      out[index] = (byte) (length & 0xFF);
      length >>>= 8;
    }
    System.arraycopy(payload, 0, out, 8, payload.length);
    return out;
  }

  private record Workspace(
      Path repo, Path artifact, Path policyPath, String policySha, Path outputPath) {}

  /**
   * A self-consistent synthetic workspace: fake v1 plan copies, a producer file, a policy file and
   * an artifact whose safetensors header carries one F32 tensor. The job is built mechanically from
   * these, exactly like {@code tools/decode-performance/capture.py} builds it from the real plan —
   * nothing plan-derived is retyped. The anchors and repository identity are seam-injected at the
   * fake checkout.
   */
  private Workspace buildWorkspace(Path temp) throws Exception {
    Path repo = temp.resolve("repo");
    Path v1 = repo.resolve("tools/decode-performance/v1");
    Files.createDirectories(v1);
    // The artifact: one fake safetensors file with a single F32 tensor.
    Path artifact = temp.resolve("artifact");
    Files.createDirectories(artifact);
    final byte[] payload = safetensorsBytes("F32");
    Files.write(artifact.resolve("model.safetensors"), payload);
    final String artifactSha = LogitCaptureWorker.sha256File(artifact.resolve("model.safetensors"));
    // The workloads document: a synthetic vocab-4 case with the real plan's shape.
    ObjectNode workloads = MAPPER.createObjectNode();
    ObjectNode caseNode = workloads.putArray("text_cases").addObject();
    caseNode.put("name", "synthetic");
    caseNode.put("role", "dense-unquantized");
    caseNode.put("revision", "b".repeat(40));
    ObjectNode files = caseNode.putObject("files");
    files.putObject("model.safetensors").put("bytes", payload.length).put("sha256", artifactSha);
    caseNode.putObject("expected_dtype_histogram").put("F32", 1);
    ObjectNode prompts = caseNode.putObject("prompts");
    prompts.put("vocab_size", 4);
    ObjectNode perLength = prompts.putObject("per_length");
    var ids32 = perLength.putObject("32").putArray("ids");
    for (int index = 0; index < 32; index++) {
      ids32.add(index % 4);
    }
    var ids512 = perLength.putObject("512").putArray("ids");
    for (int index = 0; index < 512; index++) {
      ids512.add(index % 4);
    }
    Path workloadsPath = v1.resolve("workloads.json");
    Files.write(workloadsPath, MAPPER.writeValueAsBytes(workloads));
    final String workloadsSha = LogitCaptureWorker.sha256File(workloadsPath);
    // The protocol document pins the workloads digest, like the real one, and carries the
    // frozen lifecycle status the plan binding now requires.
    ObjectNode protocol = MAPPER.createObjectNode();
    protocol.put("schema", "jmlx-decode-performance-protocol-1");
    protocol.put("status", "frozen");
    protocol.putArray("precision_modes").add(1).add(0);
    protocol
        .putObject("inherited_inputs")
        .putObject("workloads.json")
        .put("source", "tools/decode-baseline/workloads.json")
        .put("sha256", workloadsSha);
    Path protocolPath = v1.resolve("protocol.json");
    Files.write(protocolPath, MAPPER.writeValueAsBytes(protocol));
    final String protocolSha = LogitCaptureWorker.sha256File(protocolPath);
    // The producer file stands in for this class's own source in the fake checkout.
    Path producer =
        repo.resolve("jmlx-models/src/test/java/se/alipsa/jmlx/models/LogitCaptureWorker.java");
    Files.createDirectories(producer.getParent());
    Files.writeString(producer, "fixture producer", StandardCharsets.UTF_8);
    final String producerSha = LogitCaptureWorker.sha256File(producer);
    // The reviewed policy file.
    ObjectNode policy = MAPPER.createObjectNode();
    policy.put("schema", "jmlx-decode-performance-qualification-policy-1");
    policy.put("case", "synthetic");
    policy.put("precision", 1);
    policy.put("code_sha", CODE_SHA);
    policy.put("protocol_sha256", protocolSha);
    policy.put("workloads_sha256", workloadsSha);
    policy.put("absolute_tolerance", 0.125);
    policy.put("relative_tolerance", 0);
    policy.put("minimum_greedy_margin", 0.05);
    policy.put("reviewed_by", "fixture reviewer");
    policy.put("reason", "analytic test policy, not a model tolerance");
    Path policyPath = temp.resolve("policy.json");
    Files.write(policyPath, MAPPER.writeValueAsBytes(policy));
    String policySha = LogitCaptureWorker.sha256File(policyPath);
    // The job, built mechanically from the workspace.
    ObjectNode job = MAPPER.createObjectNode();
    job.put("schema", LogitCaptureWorker.JOB_SCHEMA);
    job.put("runtime", "java");
    job.put("case", "synthetic");
    job.put("precision", 1);
    job.put("policy_path", policyPath.toString());
    job.put("policy_sha256", policySha);
    job.put("code_sha", CODE_SHA);
    job.put("protocol_sha256", protocolSha);
    job.put("workloads_sha256", workloadsSha);
    job.put("model_revision", "b".repeat(40));
    job.set("model_files", files.deepCopy());
    job.set("expected_dtype_histogram", caseNode.get("expected_dtype_histogram").deepCopy());
    job.put("vocab_size", 4);
    var promptIds = job.putArray("prompt_ids");
    for (int index = 0; index < 32; index++) {
      promptIds.add(index % 4);
    }
    var continuation = job.putArray("fixed_continuation_ids");
    for (int index = 32; index < 64; index++) {
      continuation.add(index % 4);
    }
    job.put("artifact_dir", artifact.toString());
    Path outputPath = temp.resolve("capture.json");
    job.put("output_path", outputPath.toString());
    job.put("producer_source_path", LogitCaptureWorker.PRODUCER_SOURCE_PATH);
    job.put("producer_source_sha256", producerSha);
    Files.write(temp.resolve("job.json"), MAPPER.writeValueAsBytes(job));
    // The seams: the fake checkout's identity, a clean tree at the policy code SHA, and the
    // synthetic protocol digest standing in for the frozen-digest pin. Only this fixture
    // overrides the pin; production keeps the real constant, like every other seam.
    LogitCaptureWorker.setAnchorsForTest(repo);
    LogitCaptureWorker.setRepoIdentityForTest(Map.of("sha", CODE_SHA, "dirty", false));
    LogitCaptureWorker.setFrozenProtocolShaForTest(protocolSha);
    return new Workspace(repo, artifact, policyPath, policySha, outputPath);
  }

  private JsonNode job(Path temp) throws Exception {
    return MAPPER.readTree(temp.resolve("job.json").toFile());
  }

  // --- Validation. ---

  @Test
  void validateAcceptsAConsistentSyntheticJob(@TempDir Path temp) throws Exception {
    final Workspace workspace = buildWorkspace(temp);
    LogitCaptureWorker.Validated validated = LogitCaptureWorker.validate(job(temp));
    assertEquals("synthetic", validated.caseName());
    assertEquals(1, validated.precision());
    assertEquals(CODE_SHA, validated.codeSha());
    assertEquals("b".repeat(40), validated.modelRevision());
    assertEquals(4, validated.vocabSize());
    assertEquals(32, validated.promptIds().length);
    assertEquals(32, validated.continuationIds().length);
    assertEquals(0, validated.continuationIds()[0]);
    assertEquals(Map.of("F32", 1), validated.storedHistogram());
    assertEquals(workspace.policySha(), validated.policySha());
    assertEquals(workspace.outputPath(), validated.outputPath());
  }

  @Test
  void validateRefusesEveryFieldMutation(@TempDir Path temp) throws Exception {
    buildWorkspace(temp);
    ObjectNode original = (ObjectNode) job(temp);
    List<Consumer<ObjectNode>> mutations =
        List.of(
            job -> job.put("schema", "other"),
            job -> job.put("runtime", "python"),
            job -> job.remove("output_path"),
            job -> job.put("extra", 1),
            job -> job.put("precision", true),
            job -> job.put("precision", 2),
            job -> job.put("case", ""),
            job -> job.put("vocab_size", 0),
            job -> job.withArray("prompt_ids").set(0, MAPPER.valueToTree(4)),
            job -> job.withArray("prompt_ids").set(0, MAPPER.valueToTree(true)),
            job -> job.withArray("fixed_continuation_ids").remove(0),
            job -> job.putObject("model_files").removeAll(),
            job -> job.putObject("expected_dtype_histogram").put("F32", true),
            job -> job.putObject("expected_dtype_histogram").put("U32", 1),
            job -> job.put("policy_sha256", "0".repeat(64)),
            job -> job.put("code_sha", "0".repeat(40)),
            job -> job.put("protocol_sha256", "0".repeat(64)),
            job -> job.put("workloads_sha256", "0".repeat(64)),
            job -> job.put("model_revision", "0".repeat(40)),
            job -> job.withArray("prompt_ids").set(0, MAPPER.valueToTree(2)),
            job -> job.put("producer_source_path", "elsewhere.java"),
            job -> job.put("producer_source_sha256", "0".repeat(64)),
            job -> job.put("output_path", "relative.json"));
    for (Consumer<ObjectNode> mutation : mutations) {
      ObjectNode mutated = original.deepCopy();
      mutation.accept(mutated);
      assertThrows(
          LogitCaptureWorker.WorkerError.class,
          () -> LogitCaptureWorker.validate(mutated),
          "mutation must be refused: " + mutation);
    }
  }

  @Test
  void validateRefusesADirtyOrForeignCheckout(@TempDir Path temp) throws Exception {
    buildWorkspace(temp);
    ObjectNode valid = (ObjectNode) job(temp);
    LogitCaptureWorker.setRepoIdentityForTest(Map.of("sha", CODE_SHA, "dirty", true));
    LogitCaptureWorker.WorkerError dirty =
        assertThrows(
            LogitCaptureWorker.WorkerError.class,
            () -> LogitCaptureWorker.validate(valid.deepCopy()));
    assertTrue(dirty.getMessage().contains("clean tree"), dirty.getMessage());
    LogitCaptureWorker.setRepoIdentityForTest(Map.of("sha", "0".repeat(40), "dirty", false));
    LogitCaptureWorker.WorkerError foreign =
        assertThrows(
            LogitCaptureWorker.WorkerError.class,
            () -> LogitCaptureWorker.validate(valid.deepCopy()));
    assertTrue(foreign.getMessage().contains("code SHA"), foreign.getMessage());
  }

  @Test
  void validateRefusesAnExistingOutputCapture(@TempDir Path temp) throws Exception {
    buildWorkspace(temp);
    Files.writeString(temp.resolve("capture.json"), "{}", StandardCharsets.UTF_8);
    LogitCaptureWorker.WorkerError error =
        assertThrows(
            LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.validate(job(temp)));
    assertTrue(error.getMessage().contains("refusing to overwrite"), error.getMessage());
  }

  @Test
  void validateRefusesArtifactDrift(@TempDir Path temp) throws Exception {
    Workspace workspace = buildWorkspace(temp);
    ObjectNode valid = (ObjectNode) job(temp);
    // A tampered weight byte fails the digest pin.
    Path weights = workspace.artifact().resolve("model.safetensors");
    byte[] original = Files.readAllBytes(weights);
    Files.write(weights, new byte[] {(byte) (original[0] ^ 0xFF)});
    LogitCaptureWorker.WorkerError digest =
        assertThrows(
            LogitCaptureWorker.WorkerError.class,
            () -> LogitCaptureWorker.validate(valid.deepCopy()));
    assertTrue(digest.getMessage().contains("digest mismatch"), digest.getMessage());
    Files.write(weights, original);
    // An unpinned weight file would be loaded unverified.
    Files.write(workspace.artifact().resolve("extra.safetensors"), safetensorsBytes("F32"));
    LogitCaptureWorker.WorkerError extra =
        assertThrows(
            LogitCaptureWorker.WorkerError.class,
            () -> LogitCaptureWorker.validate(valid.deepCopy()));
    assertTrue(extra.getMessage().contains("safetensors set differs"), extra.getMessage());
    Files.delete(workspace.artifact().resolve("extra.safetensors"));
    // A job whose expected histogram disagrees with the pinned plan is refused at plan binding
    // (the recomputation side against the real safetensors headers is exercised positively by
    // the protocol test's tiny artifact and negatively by the Python suite).
    ObjectNode mutated = valid.deepCopy();
    mutated.putObject("expected_dtype_histogram").put("U32", 1);
    LogitCaptureWorker.WorkerError histogram =
        assertThrows(
            LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.validate(mutated));
    assertTrue(histogram.getMessage().contains("dtype histogram"), histogram.getMessage());
  }

  @Test
  void validateRefusesANonIntegerPolicyPrecision(@TempDir Path temp) throws Exception {
    Workspace workspace = buildWorkspace(temp);
    ObjectNode valid = (ObjectNode) job(temp);
    // The frozen validate_policy requires a true integer precision; the old asInt(-1)
    // coercion accepted a string "1" or 1.9 as precision 1. The policy file is rewritten
    // and its digest pin updated so the refusal can only come from the precision check.
    List<JsonNode> coerced =
        List.of(MAPPER.getNodeFactory().textNode("1"), MAPPER.getNodeFactory().numberNode(1.9));
    for (JsonNode precision : coerced) {
      ObjectNode policy = (ObjectNode) MAPPER.readTree(workspace.policyPath().toFile());
      policy.set("precision", precision);
      Files.write(workspace.policyPath(), MAPPER.writeValueAsBytes(policy));
      valid.put("policy_sha256", LogitCaptureWorker.sha256File(workspace.policyPath()));
      LogitCaptureWorker.WorkerError error =
          assertThrows(
              LogitCaptureWorker.WorkerError.class,
              () -> LogitCaptureWorker.validate(valid),
              "coerced precision must be refused: " + precision);
      assertTrue(
          error.getMessage().contains("policy precision must be an integer"), error.getMessage());
    }
  }

  @Test
  void validateRefusesADraftPolicyAttestation(@TempDir Path temp) throws Exception {
    Workspace workspace = buildWorkspace(temp);
    ObjectNode valid = (ObjectNode) job(temp);
    // The frozen validate_policy only requires non-empty reviewed_by/reason text, so a draft
    // policy would otherwise build jobs and captures. The draft markers are enforced by the
    // worker's own policy binding; the policy file is rewritten and its digest pin updated so
    // the refusal can only come from the draft guard.
    ObjectNode policy = (ObjectNode) MAPPER.readTree(workspace.policyPath().toFile());
    policy.put("reviewed_by", "pending - someone attests in the approval commit");
    Files.write(workspace.policyPath(), MAPPER.writeValueAsBytes(policy));
    valid.put("policy_sha256", LogitCaptureWorker.sha256File(workspace.policyPath()));
    LogitCaptureWorker.WorkerError error =
        assertThrows(
            LogitCaptureWorker.WorkerError.class,
            () -> LogitCaptureWorker.validate(valid),
            "a draft reviewed_by must be refused");
    assertTrue(error.getMessage().contains("draft attestation"), error.getMessage());

    ObjectNode draftReason = (ObjectNode) MAPPER.readTree(workspace.policyPath().toFile());
    draftReason.put("reviewed_by", "fixture reviewer");
    draftReason.put("reason", "Draft for review - not yet human-reviewed");
    Files.write(workspace.policyPath(), MAPPER.writeValueAsBytes(draftReason));
    valid.put("policy_sha256", LogitCaptureWorker.sha256File(workspace.policyPath()));
    error =
        assertThrows(
            LogitCaptureWorker.WorkerError.class,
            () -> LogitCaptureWorker.validate(valid),
            "a draft reason must be refused");
    assertTrue(error.getMessage().contains("draft marker"), error.getMessage());

    // The guard trims and ignores case, and strips exactly Python's str.strip() character set,
    // so capitalized, padded and no-break-space-prefixed variants are refused too.
    ObjectNode padded = (ObjectNode) MAPPER.readTree(workspace.policyPath().toFile());
    padded.put("reviewed_by", " \u00a0PENDING - late attestation");
    padded.put("reason", "fixture reason");
    Files.write(workspace.policyPath(), MAPPER.writeValueAsBytes(padded));
    valid.put("policy_sha256", LogitCaptureWorker.sha256File(workspace.policyPath()));
    error =
        assertThrows(
            LogitCaptureWorker.WorkerError.class,
            () -> LogitCaptureWorker.validate(valid),
            "a padded, capitalized draft reviewed_by must be refused");
    assertTrue(error.getMessage().contains("draft attestation"), error.getMessage());

    // Every character Python's str.strip() removes but Java's trim()/isWhitespace() alone
    // would not must be refused too: U+00A0 (no-break space), U+0085 (next line),
    // U+2007 (figure space) and U+202F (narrow no-break space).
    for (char c : new char[] {'\u00a0', '\u0085', '\u2007', '\u202f'}) {
      ObjectNode exotic = (ObjectNode) MAPPER.readTree(workspace.policyPath().toFile());
      exotic.put("reviewed_by", c + "pending - late attestation");
      exotic.put("reason", "fixture reason");
      Files.write(workspace.policyPath(), MAPPER.writeValueAsBytes(exotic));
      valid.put("policy_sha256", LogitCaptureWorker.sha256File(workspace.policyPath()));
      LogitCaptureWorker.WorkerError exoticError =
          assertThrows(
              LogitCaptureWorker.WorkerError.class,
              () -> LogitCaptureWorker.validate(valid),
              "a U+" + Integer.toHexString(c) + "-prefixed draft reviewed_by must be refused");
      assertTrue(exoticError.getMessage().contains("draft attestation"), exoticError.getMessage());
    }
  }

  @Test
  void validateRefusesAnUnknownProtocolStatus(@TempDir Path temp) throws Exception {
    Workspace workspace = buildWorkspace(temp);
    ObjectNode valid = (ObjectNode) job(temp);
    // The plan binding requires the frozen status, mirroring protocol.py: the synthetic
    // fixture pins frozen acceptance with a seam-injected digest and the real-plan test pins
    // acceptance of the real frozen bytes. The fake repository's protocol is rewritten with a
    // non-frozen status and the protocol digest is mechanically re-pinned in the policy and
    // the job, so the refusal can only come from the status check. A revert to the historical
    // preparatory-unfrozen is refused like any unknown value: historical capture checkouts run
    // the worker committed at their own code_sha (which required preparatory-unfrozen itself),
    // never this branch's.
    Path protocolPath = workspace.repo().resolve("tools/decode-performance/v1/protocol.json");
    for (String status : new String[] {"draft", "", "FROZEN", "preparatory-unfrozen", null}) {
      ObjectNode protocol = (ObjectNode) MAPPER.readTree(protocolPath.toFile());
      if (status == null) {
        protocol.remove("status");
      } else {
        protocol.put("status", status);
      }
      Files.write(protocolPath, MAPPER.writeValueAsBytes(protocol));
      String protocolSha = LogitCaptureWorker.sha256File(protocolPath);
      ObjectNode policy = (ObjectNode) MAPPER.readTree(workspace.policyPath().toFile());
      policy.put("protocol_sha256", protocolSha);
      Files.write(workspace.policyPath(), MAPPER.writeValueAsBytes(policy));
      valid.put("protocol_sha256", protocolSha);
      valid.put("policy_sha256", LogitCaptureWorker.sha256File(workspace.policyPath()));
      LogitCaptureWorker.WorkerError error =
          assertThrows(
              LogitCaptureWorker.WorkerError.class,
              () -> LogitCaptureWorker.validate(valid),
              "an unknown protocol status must be refused: " + status);
      assertTrue(error.getMessage().contains("protocol status"), error.getMessage());
    }
  }

  @Test
  void validateRefusesProtocolByteDriftThatPassesEverySemanticCheck(@TempDir Path temp)
      throws Exception {
    Workspace workspace = buildWorkspace(temp);
    // The frozen-digest backstop must refuse a byte edit the semantic checks cannot see: an
    // extra field keeps the schema, the frozen status, the precision modes and the workloads pin
    // all valid, and the job/policy digests are re-pinned to the drifted bytes, so the only check
    // that can refuse it is the frozen-digest pin. The seam still holds buildWorkspace's original
    // synthetic digest, which the drifted file no longer equals.
    Path protocolPath = workspace.repo().resolve("tools/decode-performance/v1/protocol.json");
    ObjectNode protocol = (ObjectNode) MAPPER.readTree(protocolPath.toFile());
    protocol.put("drift_note", "an edit no semantic check reads");
    Files.write(protocolPath, MAPPER.writeValueAsBytes(protocol));
    String driftedSha = LogitCaptureWorker.sha256File(protocolPath);
    ObjectNode policy = (ObjectNode) MAPPER.readTree(workspace.policyPath().toFile());
    policy.put("protocol_sha256", driftedSha);
    Files.write(workspace.policyPath(), MAPPER.writeValueAsBytes(policy));
    ObjectNode valid = (ObjectNode) job(temp);
    valid.put("protocol_sha256", driftedSha);
    valid.put("policy_sha256", LogitCaptureWorker.sha256File(workspace.policyPath()));
    LogitCaptureWorker.WorkerError error =
        assertThrows(
            LogitCaptureWorker.WorkerError.class,
            () -> LogitCaptureWorker.validate(valid),
            "protocol byte drift must be refused even with the frozen status kept");
    assertTrue(error.getMessage().contains("frozen protocol digest"), error.getMessage());
  }

  @Test
  void checkArtifactComparesEveryIntegerSizePin(@TempDir Path temp) throws Exception {
    Path artifact = temp.resolve("artifact");
    Files.createDirectories(artifact);
    final byte[] payload = safetensorsBytes("F32");
    Files.write(artifact.resolve("model.safetensors"), payload);
    ObjectNode job = MAPPER.createObjectNode();
    job.put("artifact_dir", artifact.toString());
    ObjectNode entry =
        job.putObject("model_files")
            .putObject("model.safetensors")
            .put("sha256", LogitCaptureWorker.sha256File(artifact.resolve("model.safetensors")));
    job.putObject("expected_dtype_histogram").put("F32", 1);
    // The real plans pin multi-gigabyte safetensors files whose byte counts exceed an int;
    // the old isInt() gate silently skipped exactly those pins. A long-valued pin is now
    // compared against the real size, so a mismatch is refused instead of ignored.
    entry.put("bytes", 4_012_327_872L);
    LogitCaptureWorker.WorkerError mismatch =
        assertThrows(
            LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.checkArtifact(job));
    assertTrue(mismatch.getMessage().contains("checkpoint size mismatch"), mismatch.getMessage());
    // A matching long-valued pin passes.
    entry.put("bytes", (long) payload.length);
    assertEquals(Map.of("F32", 1), LogitCaptureWorker.checkArtifact(job));
    // A non-integer pin is refused rather than ignored.
    entry.put("bytes", "123");
    LogitCaptureWorker.WorkerError nonInteger =
        assertThrows(
            LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.checkArtifact(job));
    assertTrue(
        nonInteger.getMessage().contains("checkpoint size pin must be an integer"),
        nonInteger.getMessage());
    // A missing size pin stays allowed: the digest pin carries the verification.
    entry.remove("bytes");
    assertEquals(Map.of("F32", 1), LogitCaptureWorker.checkArtifact(job));
  }

  @Test
  void duplicateJsonKeysAreRefusedWhereverADocumentIsRead(@TempDir Path temp) throws Exception {
    final Workspace workspace = buildWorkspace(temp);
    // The job document itself, read through the worker's main entry: a duplicated key must
    // fail the strict evidence mapper instead of silently keeping the last duplicate (the
    // frozen journal.decode rule), which could bind the run to fields the verifier rejects.
    String jobJson = Files.readString(temp.resolve("job.json"), StandardCharsets.UTF_8);
    Path duplicateJob = temp.resolve("duplicate-job.json");
    Files.writeString(
        duplicateJob,
        jobJson.substring(0, jobJson.lastIndexOf('}')) + ",\"case\":\"synthetic\"}",
        StandardCharsets.UTF_8);
    List<Integer> codes = new ArrayList<>();
    LogitCaptureWorker.setExitHookForTest(codes::add);
    ByteArrayOutputStream err = new ByteArrayOutputStream();
    PrintStream originalErr = System.err;
    try {
      System.setErr(new PrintStream(err, true, StandardCharsets.UTF_8));
      LogitCaptureWorker.main(new String[] {duplicateJob.toString()});
    } finally {
      System.setErr(originalErr);
    }
    assertEquals(List.of(LogitCaptureWorker.EXIT_FAILED), codes);
    assertTrue(
        err.toString(StandardCharsets.UTF_8).contains("worker validation failed"),
        err.toString(StandardCharsets.UTF_8));
    // The same strictness applies inside the worker's own reads: a policy file with a
    // duplicated key is refused at parse time, before its digest pin is even consulted.
    String policyJson = Files.readString(workspace.policyPath(), StandardCharsets.UTF_8);
    Files.writeString(
        workspace.policyPath(),
        policyJson.substring(0, policyJson.lastIndexOf('}')) + ",\"case\":\"synthetic\"}",
        StandardCharsets.UTF_8);
    LogitCaptureWorker.WorkerError policyError =
        assertThrows(
            LogitCaptureWorker.WorkerError.class,
            () -> LogitCaptureWorker.validate((ObjectNode) job(temp)));
    assertTrue(policyError.getMessage().contains("unreadable JSON"), policyError.getMessage());
  }

  @Test
  void checkEnvironmentBindsTheProcessToTheJobPrecision() {
    LogitCaptureWorker.setProcessEnvironmentForTest(Map.of("MLX_ENABLE_TF32", "1"));
    LogitCaptureWorker.checkEnvironment(1);
    assertThrows(
        LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.checkEnvironment(0));
    LogitCaptureWorker.setProcessEnvironmentForTest(Map.of());
    assertThrows(
        LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.checkEnvironment(1));
    LogitCaptureWorker.setProcessEnvironmentForTest(
        Map.of("MLX_ENABLE_TF32", "1", "MLX_DISABLE_COMPILE", ""));
    assertThrows(
        LogitCaptureWorker.WorkerError.class, () -> LogitCaptureWorker.checkEnvironment(1));
  }

  @Test
  void checkPlanBindingAcceptsTheRealPinnedPlan() throws Exception {
    // No seam: the repository's own v1 copies, read through the worker's own anchors. The job is
    // built mechanically from case 0, so the test follows the plan if its content is ever revised.
    Path classDir =
        Path.of(LogitCaptureWorker.class.getResource("LogitCaptureWorker.class").toURI())
            .toAbsolutePath()
            .getParent();
    Path repo = classDir;
    while (repo != null && !Files.isRegularFile(repo.resolve("settings.gradle"))) {
      repo = repo.getParent();
    }
    assertNotNull(repo, "repository root not found");
    Path v1 = repo.resolve("tools/decode-performance/v1");
    String protocolSha = LogitCaptureWorker.sha256File(v1.resolve("protocol.json"));
    String workloadsSha = LogitCaptureWorker.sha256File(v1.resolve("workloads.json"));
    JsonNode workloads = MAPPER.readTree(v1.resolve("workloads.json").toFile());
    JsonNode caseNode = workloads.path("text_cases").get(0);
    ObjectNode job = MAPPER.createObjectNode();
    job.put("schema", LogitCaptureWorker.JOB_SCHEMA);
    job.put("runtime", "java");
    job.put("case", caseNode.path("name").asText());
    job.put("precision", 1);
    job.put("protocol_sha256", protocolSha);
    job.put("workloads_sha256", workloadsSha);
    job.put("model_revision", caseNode.path("revision").asText());
    job.set("model_files", caseNode.path("files").deepCopy());
    job.set("expected_dtype_histogram", caseNode.path("expected_dtype_histogram").deepCopy());
    job.put("vocab_size", caseNode.path("prompts").path("vocab_size").asInt());
    job.set(
        "prompt_ids",
        caseNode.path("prompts").path("per_length").path("32").path("ids").deepCopy());
    // The frozen continuation: the 512-ids slice 32 through 63.
    var continuation = job.putArray("fixed_continuation_ids");
    JsonNode ids512 = caseNode.path("prompts").path("per_length").path("512").path("ids");
    for (int index = 32; index < 64; index++) {
      continuation.add(ids512.get(index).asInt());
    }
    LogitCaptureWorker.PlanBinding binding = LogitCaptureWorker.checkPlanBinding(job);
    assertEquals(caseNode.path("name").asText(), binding.caseName());
    assertEquals(caseNode.path("revision").asText(), binding.modelRevision());
    assertEquals(32, binding.promptIds().length);
    assertEquals(32, binding.continuationIds().length);
    // Every plan-derived mutation is refused.
    List<Consumer<ObjectNode>> mutations =
        List.of(
            node -> node.put("protocol_sha256", "0".repeat(64)),
            node -> node.put("workloads_sha256", "0".repeat(64)),
            node -> node.put("model_revision", "0".repeat(40)),
            node -> node.putObject("expected_dtype_histogram").put("U32", 1),
            node -> node.putObject("model_files").removeAll(),
            node -> node.withArray("prompt_ids").set(0, MAPPER.valueToTree(999)),
            node -> node.put("vocab_size", 999));
    for (Consumer<ObjectNode> mutation : mutations) {
      ObjectNode mutated = job.deepCopy();
      mutation.accept(mutated);
      assertThrows(
          LogitCaptureWorker.WorkerError.class,
          () -> LogitCaptureWorker.checkPlanBinding(mutated),
          "mutation must be refused: " + mutation);
    }
  }

  // --- Assembly and writing. ---

  @Test
  void assembleCaptureSharesThePrefillRowAndRecomputesGreedyTokens(@TempDir Path temp)
      throws Exception {
    buildWorkspace(temp);
    Path fakeNative = temp.resolve("native");
    Files.createDirectories(fakeNative);
    Files.writeString(
        fakeNative.resolve("native-pin.properties"),
        "mlxMetalVersion=0.32.4\nmlxcCommit=" + "f".repeat(40) + "\n",
        StandardCharsets.UTF_8);
    System.setProperty("jmlx.library.path", fakeNative.toString());
    LogitCaptureWorker.Validated validated =
        new LogitCaptureWorker.Validated(
            "synthetic",
            1,
            CODE_SHA,
            "3".repeat(64),
            "4".repeat(64),
            "5".repeat(64),
            "b".repeat(40),
            MAPPER.createObjectNode(),
            4,
            new int[32],
            new int[32],
            temp.resolve("artifact"),
            temp.resolve("out.json"),
            Map.of("F32", 1));
    double[] prefill = {1.0, -1.0, -1.0, -1.0};
    List<double[]> fixedRows = new ArrayList<>();
    List<double[]> greedyRows = new ArrayList<>();
    for (int index = 0; index < 32; index++) {
      fixedRows.add(new double[] {-1.0, 1.0, -1.0, -1.0});
    }
    for (int index = 0; index < 15; index++) {
      greedyRows.add(new double[] {-1.0, -1.0, 1.0, -1.0});
    }
    Map<String, Object> capture =
        LogitCaptureWorker.assembleCapture(validated, prefill, fixedRows, greedyRows);
    assertEquals(LogitCaptureWorker.CAPTURE_FIELDS, capture.keySet());
    assertEquals("java", capture.get("runtime"));
    assertEquals("historical-controlled", capture.get("adapter"));
    assertEquals(false, capture.get("dirty"));
    Map<String, Object> expectedCompile = new LinkedHashMap<>();
    expectedCompile.put("present", false);
    expectedCompile.put("value", null);
    assertEquals(expectedCompile, asMap(capture.get("compile_environment")));
    double[][] fixed = (double[][]) capture.get("fixed_logits");
    double[][] greedy = (double[][]) capture.get("greedy_logits");
    assertEquals(33, fixed.length);
    assertEquals(16, greedy.length);
    // The same host row feeds both sequences' row 0, so they cannot differ.
    assertArrayEquals(fixed[0], greedy[0]);
    @SuppressWarnings("unchecked")
    List<Integer> tokens = (List<Integer>) capture.get("greedy_tokens");
    assertEquals(16, tokens.size());
    assertEquals(0, tokens.get(0));
    for (int index = 1; index < 16; index++) {
      assertEquals(2, tokens.get(index));
    }
    assertTrue(capture.get("runtime_version").toString().startsWith("java "));
    assertTrue(capture.get("runtime_version").toString().contains("mlxMetal=0.32.4"));
    // Wrong shapes and non-finite rows are refused before anything is written.
    assertThrows(
        LogitCaptureWorker.WorkerError.class,
        () ->
            LogitCaptureWorker.assembleCapture(
                validated, prefill, fixedRows.subList(0, 31), greedyRows));
    assertThrows(
        LogitCaptureWorker.WorkerError.class,
        () ->
            LogitCaptureWorker.assembleCapture(
                validated, prefill, fixedRows, greedyRows.subList(0, 14)));
    List<double[]> shortRow = new ArrayList<>(fixedRows);
    shortRow.set(0, new double[] {1.0, -1.0, -1.0});
    assertThrows(
        LogitCaptureWorker.WorkerError.class,
        () -> LogitCaptureWorker.assembleCapture(validated, prefill, shortRow, greedyRows));
    List<double[]> nanRow = new ArrayList<>(fixedRows);
    nanRow.set(0, new double[] {1.0, Double.NaN, -1.0, -1.0});
    assertThrows(
        LogitCaptureWorker.WorkerError.class,
        () -> LogitCaptureWorker.assembleCapture(validated, prefill, nanRow, greedyRows));
  }

  @SuppressWarnings("unchecked")
  private static Map<String, Object> asMap(Object value) {
    return (Map<String, Object>) value;
  }

  @Test
  void writeCaptureIsExclusiveAndLeavesNoTempFile(@TempDir Path temp) throws Exception {
    Map<String, Object> capture = new LinkedHashMap<>();
    capture.put("schema", LogitCaptureWorker.CAPTURE_SCHEMA);
    Path output = temp.resolve("capture.json");
    LogitCaptureWorker.writeCapture(capture, output);
    assertTrue(Files.exists(output));
    byte[] before = Files.readAllBytes(output);
    assertThrows(
        LogitCaptureWorker.WorkerError.class,
        () -> LogitCaptureWorker.writeCapture(capture, output));
    assertArrayEquals(before, Files.readAllBytes(output));
    try (var listing = Files.list(temp)) {
      assertEquals(
          List.of("capture.json"),
          listing.map(path -> path.getFileName().toString()).sorted().toList());
    }
  }

  @Test
  void writeCaptureRefusesAPrePlacedTempFileAndLeavesItIntact(@TempDir Path temp) throws Exception {
    Map<String, Object> capture = new LinkedHashMap<>();
    capture.put("schema", LogitCaptureWorker.CAPTURE_SCHEMA);
    Path output = temp.resolve("capture.json");
    // The temp name is PID-based and therefore predictable; a refused call
    // must neither write through a pre-placed file or symlink at it nor
    // delete it — only this call's own temp file is ever removed.
    Path tmp = temp.resolve(".capture.json.tmp." + ProcessHandle.current().pid());
    Path target = temp.resolve("symlink-target.json");
    Files.writeString(target, "sentinel");
    Files.createSymbolicLink(tmp, target);
    LogitCaptureWorker.WorkerError symlinkRefusal =
        assertThrows(
            LogitCaptureWorker.WorkerError.class,
            () -> LogitCaptureWorker.writeCapture(capture, output));
    assertTrue(
        symlinkRefusal.getMessage().contains("refusing to write through an existing temp path"),
        symlinkRefusal.getMessage());
    assertTrue(Files.isSymbolicLink(tmp));
    assertEquals(target, Files.readSymbolicLink(tmp));
    assertEquals("sentinel", Files.readString(target));
    assertFalse(Files.exists(output));
    Files.delete(tmp);
    Files.writeString(tmp, "preplaced");
    assertThrows(
        LogitCaptureWorker.WorkerError.class,
        () -> LogitCaptureWorker.writeCapture(capture, output));
    assertEquals("preplaced", Files.readString(tmp));
    assertFalse(Files.exists(output));
    // The rerun to the same output path is still possible once the temp name
    // is free again.
    Files.delete(tmp);
    LogitCaptureWorker.writeCapture(capture, output);
    assertTrue(Files.exists(output));
    assertFalse(Files.exists(tmp));
  }

  @Test
  void firstMaximumKeepsTheLowestIndexOnExactTies() {
    assertEquals(0, LogitCaptureWorker.firstMaximum(new double[] {4, 1, -1, 0}));
    assertEquals(1, LogitCaptureWorker.firstMaximum(new double[] {1, 4, 4, 0}));
    assertEquals(0, LogitCaptureWorker.firstMaximum(new double[] {-2, -2}));
    assertEquals(2, LogitCaptureWorker.firstMaximum(new double[] {-1, -1, 3, -1}));
    // The exact float32-to-double widening preserves order and ties.
    double[] widened = LogitCaptureWorker.toDoubleRow(new float[] {1.5f, 2.5f, 2.5f, 2.4f});
    assertEquals(1, LogitCaptureWorker.firstMaximum(widened));
    assertEquals(2.5, widened[1]);
  }
}
