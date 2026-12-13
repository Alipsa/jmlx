package se.alipsa.jmlx.models;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.function.IntConsumer;
import se.alipsa.jmlx.core.MLX;
import se.alipsa.jmlx.core.MLXArray;
import se.alipsa.jmlx.ffi.mlx_h;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.nn.KVCache;
import tools.jackson.core.JacksonException;
import tools.jackson.core.StreamReadFeature;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import tools.jackson.databind.json.JsonMapper;

/**
 * Phase 9.1 WP0 native logit-capture worker (Java runtime side).
 *
 * <p>Consumes a {@code tools/decode-performance/capture.py}-built job file (schema {@code
 * jmlx-decode-performance-capture-job-1}) and writes one {@code
 * jmlx-decode-performance-logit-capture-1} capture for the Java side of the WP0 requalification
 * (req/plans/ phase9-1-plan.md WP0 step 4). Launched with the models test classpath (the root
 * build's {@code writeDecodePerformanceClasspath} task), {@code --enable-native-access=ALL-UNNAMED}
 * and {@code jmlx.library.path} pointing at the staged native runtime, and with {@code
 * MLX_ENABLE_TF32} set on the process environment to the job's precision (JDK 25 removed {@code
 * System.setenv}, so the launcher owns the worker environment and this class only verifies it, like
 * {@link BaselineWorker}).
 *
 * <p>Rules enforced here mirror {@code tools/decode-performance/logit_capture_worker.py}:
 *
 * <ul>
 *   <li>the historical-controlled adapter shape: one full-prompt forward with last-position-only
 *       projection through the model's own output head (the {@link DecoderModel#stepLogits} /
 *       {@link DecoderModel#decode} seam entries, which already implement the own-head rule), then
 *       cached one-token steps; no lookahead, no async pipeline, no periodic cache clearing;
 *   <li>one evaluated prefill shared by both sequences: the fixed and greedy row 0 are the same
 *       host readback, so the capture's two prefill rows are bit-identical by construction ({@code
 *       qualification.py} refuses any capture whose prefill rows differ);
 *   <li>the greedy sequence runs on a fresh per-request cache forked from the post-prefill state
 *       ({@link KVCache#fork(MLXScope)} materializes gathered copies and preserves the per-row
 *       positions), forked before the fixed steps advance the original cache;
 *   <li>every step evaluates its logits and cache state ({@link DecoderModel#stepCacheArrays})
 *       before the row is read back; the fed greedy token is the first-maximum (lowest index) of
 *       the read-back host row — the verifier's own tie-break — so {@code greedy_tokens} cannot
 *       disagree with the recomputed argmax facts;
 *   <li>the job is re-bound field for field to the reviewed policy file and to the plan re-derived
 *       from the repository's own {@code tools/decode-performance/v1} copies (protocol and workload
 *       digests, case revision, file inventory, expected dtype histogram, prompt and continuation
 *       ids, vocabulary size); the artifact's pinned files are digest- and size-verified, its
 *       safetensors set must equal the pinned set exactly, and the stored dtype histogram is
 *       recomputed from the real safetensors headers; the checkout must be clean at the policy's
 *       code SHA, and this worker's own source must hash to the job's {@code
 *       producer_source_sha256};
 *   <li>{@code MLX_DISABLE_COMPILE} must be absent and {@code MLX_ENABLE_TF32} must equal the job
 *       precision before any native initialization;
 *   <li>the process default device must be the GPU, mirroring the Python worker's {@code
 *       mx.default_device() == mx.gpu} requirement, so both runtimes' evidence is GPU-comparable;
 *   <li>the capture write is exclusive: fully serialized to a per-process temp file created
 *       exclusively (refusing an existing name or a pre-placed symlink) and fsynced before it is
 *       hard-linked into place ({@link Files#createLink} fails on an existing target, so no capture
 *       is ever overwritten), temp removed afterwards — a killed worker leaves no capture and a
 *       partial capture cannot exist.
 * </ul>
 *
 * <p>One documented asymmetry against the Python worker: the producer attestation hashes this
 * worker's <em>source</em> in the pinned checkout, while the JVM runs compiled classes from the
 * build output. The documented launcher flow recompiles from the same clean checkout, but a stale
 * build directory from a foreign checkout is not detectable from source hashes alone — the
 * attestation is source provenance, not a binary hash. The Python worker runs its source directly
 * and has no such gap.
 *
 * <p>The Python worker re-validates its assembled capture with the frozen {@code
 * qualification.validate_capture} before writing; this worker runs the mirror structural checks
 * (field set, row counts, vocabulary width, finiteness, prefill identity, first-maximum
 * recomputation, attestation bindings), and the frozen verifier re-validates every capture again at
 * comparison time ({@code qualification.compare_files}), so neither side's self-check is the
 * binding gate.
 *
 * <p>The capture is producer attestation evidence, not WP0 acceptance: every downstream output
 * keeps {@code qualification_status: pending}.
 *
 * <p>Benchmark-only test source: this class is never published as API. The package-visible seams
 * ({@code setAnchorsForTest}, {@code setPlanBindingForTest}, {@code setRepoIdentityForTest}, {@code
 * setProcessEnvironmentForTest}, {@code setFrozenProtocolShaForTest}, {@code setExitHookForTest},
 * {@code resetTestSeams}) exist only so the offline unit tests can execute validation without a git
 * checkout or a native runtime; the launcher never sets them.
 */
public final class LogitCaptureWorker {
  public static final String JOB_SCHEMA = "jmlx-decode-performance-capture-job-1";
  public static final String CAPTURE_SCHEMA = "jmlx-decode-performance-logit-capture-1";
  public static final String POLICY_SCHEMA = "jmlx-decode-performance-qualification-policy-1";
  public static final String PRODUCER_SOURCE_PATH =
      "jmlx-models/src/test/java/se/alipsa/jmlx/models/LogitCaptureWorker.java";
  public static final int EXIT_OK = 0;
  public static final int EXIT_FAILED = 1;

  /** The prompt length and step counts the frozen qualification contract fixes. */
  static final int PROMPT_LENGTH = 32;

  static final int FIXED_LOGIT_ROWS = 33;
  static final int GREEDY_LOGIT_ROWS = 16;
  static final int GREEDY_STEPS = GREEDY_LOGIT_ROWS - 1;

  /**
   * The 2026-12-12 freeze act froze v1/protocol.json at this digest; this mirrors {@code
   * protocol.py}'s FROZEN_PROTOCOL_SHA256, so both sides enforce the same freeze. A future protocol
   * change is a new dated owner amendment that bumps both constants deliberately, together with the
   * plan/record syncs.
   */
  static final String FROZEN_PROTOCOL_SHA256 =
      "a402a4f864e4ca47f32aef60da1a6024b2131bacf7ccaed189b50258fb8d86db";

  /** The exact job field set; both workers refuse any other field set. */
  static final Set<String> JOB_FIELDS =
      Set.of(
          "schema",
          "runtime",
          "case",
          "precision",
          "policy_path",
          "policy_sha256",
          "code_sha",
          "protocol_sha256",
          "workloads_sha256",
          "model_revision",
          "model_files",
          "expected_dtype_histogram",
          "vocab_size",
          "prompt_ids",
          "fixed_continuation_ids",
          "artifact_dir",
          "output_path",
          "producer_source_path",
          "producer_source_sha256");

  /** The exact capture field set, mirroring qualification.validate_capture. */
  static final Set<String> CAPTURE_FIELDS =
      Set.of(
          "schema",
          "runtime",
          "adapter",
          "case",
          "precision",
          "code_sha",
          "dirty",
          "protocol_sha256",
          "workloads_sha256",
          "policy_sha256",
          "model_revision",
          "model_files",
          "stored_dtype_histogram",
          "runtime_version",
          "producer_source_sha256",
          "compile_environment",
          "prompt_ids",
          "fixed_continuation_ids",
          "fixed_logits",
          "greedy_tokens",
          "greedy_logits");

  /** The exact reviewed-policy field set, mirroring qualification.validate_policy. */
  static final Set<String> POLICY_FIELDS =
      Set.of(
          "schema",
          "case",
          "precision",
          "code_sha",
          "protocol_sha256",
          "workloads_sha256",
          "absolute_tolerance",
          "relative_tolerance",
          "minimum_greedy_margin",
          "reviewed_by",
          "reason");

  /**
   * Strict evidence-document mapper: duplicate JSON keys are refused, mirroring the frozen {@code
   * journal.decode} rule the Python worker's documents pass through. Without it, a document like
   * {@code {"case": "a", "case": "b"}} would silently keep the last duplicate and could bind the
   * job to fields the verifier later rejects.
   */
  private static final ObjectMapper MAPPER =
      JsonMapper.builder().enable(StreamReadFeature.STRICT_DUPLICATE_DETECTION).build();

  /** Plan facts re-derived from the repository's own v1 copies (seam-overridable for tests). */
  record PlanBinding(
      String caseName,
      String modelRevision,
      JsonNode modelFiles,
      JsonNode expectedHistogram,
      int vocabSize,
      int[] promptIds,
      int[] continuationIds) {}

  /** Parsed and validated job, before any model work. */
  record Validated(
      String caseName,
      int precision,
      String codeSha,
      String protocolSha,
      String workloadsSha,
      String policySha,
      String modelRevision,
      JsonNode modelFiles,
      int vocabSize,
      int[] promptIds,
      int[] continuationIds,
      Path artifactDir,
      Path outputPath,
      Map<String, Integer> storedHistogram) {}

  /** Anchors the plan/producer/identity checks on the worker's own location. */
  record Anchors(Path canonicalRepo) {}

  private static Anchors anchors;
  private static PlanBinding planBinding;
  private static Map<String, Object> repoIdentity;
  private static Map<String, String> processEnvironment;
  private static String frozenProtocolSha = FROZEN_PROTOCOL_SHA256;
  private static IntConsumer exitHook = System::exit;

  private LogitCaptureWorker() {}

  /** Worker entry point: one argument, the launcher-written job file. */
  public static void main(String[] args) {
    int code;
    try {
      if (args.length != 1 || !Files.isRegularFile(Path.of(args[0]))) {
        throw new WorkerError("usage: LogitCaptureWorker <job.json>");
      }
      code = run(readJson(Path.of(args[0])));
    } catch (WorkerError e) {
      System.err.println("worker validation failed: " + e.getMessage());
      code = EXIT_FAILED;
    } catch (Exception e) {
      System.err.println("worker failed: " + e.getClass().getSimpleName() + ": " + e.getMessage());
      code = EXIT_FAILED;
    }
    exitHook.accept(code);
  }

  /**
   * Runs one worker job to completion and returns the exit code without exiting the process, so the
   * in-process protocol tests can execute it. Production reaches it through {@link #main} only.
   */
  static int run(JsonNode job) {
    Validated v = validate(job);
    checkEnvironment(v.precision());
    captureAndWrite(v);
    return EXIT_OK;
  }

  // --- Validation: every check below runs before any native initialization. ---

  /** Field-set and basic type checks; no plan, policy or filesystem access. */
  static int checkJobShape(JsonNode job) {
    require(
        JOB_SCHEMA.equals(job.path("schema").asString(null)), "job schema must be " + JOB_SCHEMA);
    require(
        "java".equals(job.path("runtime").asString(null)),
        "this worker produces java captures only");
    require(JOB_FIELDS.equals(fieldSet(job)), "job field set");
    String caseName = job.path("case").asString(null);
    require(caseName != null && !caseName.isEmpty(), "case is required");
    JsonNode precisionNode = job.path("precision");
    require(precisionNode.isInt(), "precision must be an integer");
    int precision = precisionNode.asInt();
    require(precision == 0 || precision == 1, "precision must be integer 0 or 1");
    for (String key :
        new String[] {
          "policy_path",
          "artifact_dir",
          "output_path",
          "producer_source_path",
          "model_revision",
          "code_sha",
          "policy_sha256",
          "protocol_sha256",
          "workloads_sha256",
          "producer_source_sha256"
        }) {
      String value = job.path(key).asString(null);
      require(value != null && !value.isEmpty(), key + " is required");
    }
    int vocabSize = intOrZero(job.path("vocab_size"));
    require(vocabSize > 0, "vocab_size must be a positive integer");
    for (String key : new String[] {"prompt_ids", "fixed_continuation_ids"}) {
      JsonNode ids = job.path(key);
      require(ids.isArray() && ids.size() == PROMPT_LENGTH, key + " must be 32 token ids");
      for (JsonNode id : ids) {
        require(
            id.isInt() && id.asInt() >= 0 && id.asInt() < vocabSize,
            key + " must carry in-range token ids");
      }
    }
    JsonNode files = job.path("model_files");
    require(files.isObject() && !files.isEmpty(), "model_files is required");
    JsonNode histogram = job.path("expected_dtype_histogram");
    require(
        histogram.isObject() && !histogram.isEmpty(),
        "expected_dtype_histogram must carry positive integer counts");
    for (JsonNode count : histogram) {
      require(
          count.isInt() && count.asInt() > 0,
          "expected_dtype_histogram must carry positive integer counts");
    }
    return precision;
  }

  /** The job must equal the reviewed policy file field for field, plus the plan pins. */
  static String checkPolicyFile(JsonNode job) {
    Path policyPath = Path.of(job.path("policy_path").asString());
    // Hash and parse the same bytes: a document whose digest was verified but whose fields were
    // read from a swapped file can never bind this run.
    SourceDocument source = readSource(policyPath);
    require(
        source.sha256().equals(job.path("policy_sha256").asString()),
        "policy SHA-256 differs from the job pin");
    JsonNode policy = source.document();
    require(POLICY_FIELDS.equals(fieldSet(policy)), "qualification policy fields");
    require(
        POLICY_SCHEMA.equals(policy.path("schema").asString(null)), "qualification policy schema");
    // The frozen validate_policy requires a true integer precision; the lax asInt coercion would
    // have accepted a string "1" or 1.9 as precision 1.
    require(policy.path("precision").isInt(), "policy precision must be an integer");
    String policyCase = policy.path("case").asString(null);
    require(
        policyCase != null
            && policyCase.equals(job.path("case").asString(null))
            && policy.path("precision").asInt() == job.path("precision").asInt()
            && job.path("code_sha").asString(null).equals(policy.path("code_sha").asString(null)),
        "job differs from the reviewed policy");
    for (String key : new String[] {"protocol_sha256", "workloads_sha256"}) {
      String policyValue = policy.path(key).asString(null);
      require(
          policyValue != null && policyValue.equals(job.path(key).asString(null)),
          "job " + key + " differs from the reviewed policy");
    }
    require(policy.path("code_sha").asString("").matches("[0-9a-f]{40}"), "policy code SHA");
    for (String key :
        new String[] {"absolute_tolerance", "relative_tolerance", "minimum_greedy_margin"}) {
      JsonNode value = policy.path(key);
      require(value.isNumber(), "policy " + key);
      require(Double.isFinite(value.asDouble()) && value.asDouble() >= 0, "policy " + key);
    }
    require(
        policy.path("minimum_greedy_margin").asDouble() >= 0.05,
        "greedy margin below inherited 0.05 bound");
    for (String key : new String[] {"reviewed_by", "reason"}) {
      String value = policy.path(key).asString(null);
      require(value != null && !value.isBlank(), "policy " + key);
    }
    // Draft-attestation guard, mirroring capture.require_reviewed_attestation: the field rules
    // above only require non-empty text, so without this a job could be built for a draft
    // policy. Approval is its own commit that rewrites both fields, changing the bytes and
    // therefore the policy_sha256 every capture binds. The comparison strips the same
    // characters Python's str.strip() removes (stripForGuard) and ignores case (regionMatches
    // with ignoreCase, locale-independent), so " Pending", "DRAFT ..." and a no-break-space
    // prefixed marker are refused like the exact markers, identically on both sides.
    require(
        !stripForGuard(policy.path("reviewed_by").asString(""))
            .regionMatches(true, 0, "pending", 0, "pending".length()),
        "policy reviewed_by still carries the draft attestation; no job may be built until "
            + "the approval commit replaces it");
    require(
        !stripForGuard(policy.path("reason").asString(""))
            .regionMatches(true, 0, "draft", 0, "draft".length()),
        "policy reason still carries the draft marker; no job may be built until the approval "
            + "commit rewrites it");
    return source.sha256();
  }

  /**
   * Strips exactly the characters Python's {@code str.strip()} removes, so the Java and Python
   * guards agree character for character. Java's {@link String#trim()} stops at U+0020, and {@link
   * Character#isWhitespace(char)} misses four of Python's whitespace characters — U+00A0 (no-break
   * space), U+0085 (next line), U+2007 (figure space) and U+202F (narrow no-break space) — as
   * confirmed by a full Basic Multilingual Plane comparison in review; the union in {@link
   * #isPythonWhitespace(char)} is Python's {@code str.isspace()} set. No astral character is
   * whitespace in either language, so the char-wise comparison is complete.
   */
  private static String stripForGuard(String value) {
    int start = 0;
    int end = value.length();
    while (start < end && isPythonWhitespace(value.charAt(start))) {
      start++;
    }
    while (end > start && isPythonWhitespace(value.charAt(end - 1))) {
      end--;
    }
    return value.substring(start, end);
  }

  private static boolean isPythonWhitespace(char c) {
    return Character.isWhitespace(c)
        || c == '\u00a0' // no-break space
        || c == '\u0085' // next line
        || c == '\u2007' // figure space
        || c == '\u202f'; // narrow no-break space
  }

  /**
   * The plan context is re-derived from the repository's own pinned v1 copies, never trusted from
   * the job: protocol and workload digests, case revision, file inventory, expected histogram,
   * prompt/continuation ids and vocabulary size must all equal the planned values.
   */
  static PlanBinding checkPlanBinding(JsonNode job) {
    if (planBinding != null) {
      checkJobMatchesPlan(job, planBinding);
      return planBinding;
    }
    Path repoRoot = currentAnchors().canonicalRepo();
    Path protocolPath = repoRoot.resolve("tools/decode-performance/v1/protocol.json");
    final Path workloadsPath = repoRoot.resolve("tools/decode-performance/v1/workloads.json");
    // Both plan documents are hashed and parsed from the same bytes, like the policy file.
    SourceDocument protocolSource = readSource(protocolPath);
    require(
        protocolSource.sha256().equals(job.path("protocol_sha256").asString(null)),
        "job protocol_sha256 differs from the repository plan");
    JsonNode protocol = protocolSource.document();
    require(
        "jmlx-decode-performance-protocol-1".equals(protocol.path("schema").asString(null)),
        "protocol schema");
    String protocolStatus = protocol.path("status").asString(null);
    require(
        "frozen".equals(protocolStatus),
        "protocol status must be frozen; the 2026-12-12 freeze act does not unfreeze "
            + "by a status edit (a change requires a new dated amendment)");
    JsonNode precisionModes = protocol.path("precision_modes");
    boolean precisionKnown = false;
    for (JsonNode mode : precisionModes) {
      precisionKnown |= mode.asInt() == job.path("precision").asInt();
    }
    require(precisionKnown, "job precision is not a plan precision mode");
    String inheritedSha =
        protocol.path("inherited_inputs").path("workloads.json").path("sha256").asString(null);
    require(inheritedSha != null, "protocol inherited workloads pin missing");
    SourceDocument workloadsSource = readSource(workloadsPath);
    require(
        workloadsSource.sha256().equals(inheritedSha)
            && workloadsSource.sha256().equals(job.path("workloads_sha256").asString(null)),
        "job workloads_sha256 differs from the repository plan");
    JsonNode workloads = workloadsSource.document();
    String caseName = job.path("case").asString(null);
    JsonNode caseNode = null;
    for (JsonNode candidate : workloads.path("text_cases")) {
      if (caseName.equals(candidate.path("name").asString(null))) {
        require(caseNode == null, "case '" + caseName + "' is not uniquely named in the plan");
        caseNode = candidate;
      }
    }
    require(caseNode != null, "case '" + caseName + "' is not a text case");
    String revision = caseNode.path("revision").asString(null);
    require(revision != null, "plan case '" + caseName + "' carries no revision");
    JsonNode modelFiles = caseNode.path("files");
    JsonNode expectedHistogram = caseNode.path("expected_dtype_histogram");
    require(
        modelFiles.isObject() && !modelFiles.isEmpty(),
        "plan case '" + caseName + "' carries no file inventory");
    require(
        expectedHistogram.isObject() && !expectedHistogram.isEmpty(),
        "plan case '" + caseName + "' carries no expected dtype histogram");
    int vocabSize = intOrZero(caseNode.path("prompts").path("vocab_size"));
    require(vocabSize > 0, "plan case '" + caseName + "' carries no vocabulary size");
    JsonNode ids32 = caseNode.path("prompts").path("per_length").path("32").path("ids");
    require(
        ids32.isArray() && ids32.size() == PROMPT_LENGTH,
        "plan case '" + caseName + "' carries no " + PROMPT_LENGTH + "-id prompt");
    // The frozen-digest backstop runs last, mirroring protocol.py: every semantic check above
    // still reports its own message for a mutated structure, and this pin catches any byte
    // drift the semantic checks do not cover (the whole point of the freeze).
    require(frozenProtocolSha.equals(protocolSource.sha256()), "frozen protocol digest");
    PlanBinding binding =
        new PlanBinding(
            caseName,
            revision,
            modelFiles,
            expectedHistogram,
            vocabSize,
            intArray(ids32),
            continuation(caseNode.path("prompts").path("per_length").path("512").path("ids")));
    checkJobMatchesPlan(job, binding);
    return binding;
  }

  private static void checkJobMatchesPlan(JsonNode job, PlanBinding binding) {
    require(
        binding.caseName().equals(job.path("case").asString(null)),
        "job case differs from the pinned plan");
    require(
        Arrays.equals(binding.promptIds(), intArray(job.path("prompt_ids")))
            && Arrays.equals(
                binding.continuationIds(), intArray(job.path("fixed_continuation_ids")))
            && binding.vocabSize() == job.path("vocab_size").asInt(),
        "job context differs from the pinned plan");
    require(
        binding.modelRevision().equals(job.path("model_revision").asString(null)),
        "job model revision differs from the plan");
    require(
        binding.modelFiles().equals(job.path("model_files")),
        "job model file inventory differs from the plan");
    require(
        binding.expectedHistogram().equals(job.path("expected_dtype_histogram")),
        "job expected dtype histogram differs from the plan");
  }

  /**
   * The producer attestation names this worker's own source, re-hashed from the anchored checkout.
   */
  static void checkProducerAttestation(JsonNode job) {
    String producerRel = job.path("producer_source_path").asString(null);
    require(
        PRODUCER_SOURCE_PATH.equals(producerRel),
        "producer source path must be " + PRODUCER_SOURCE_PATH);
    Path producer = currentAnchors().canonicalRepo().resolve(producerRel);
    require(Files.isRegularFile(producer), "producer source missing: " + producer);
    require(
        sha256File(producer).equals(job.path("producer_source_sha256").asString(null)),
        "producer source SHA-256 differs from the job pin");
  }

  /** The checkout must be clean at the policy's code SHA (seam-overridable for tests). */
  static void checkRepositoryIdentity(JsonNode job) {
    Map<String, Object> identity =
        repoIdentity != null ? repoIdentity : repoIdentity(currentAnchors().canonicalRepo());
    require(
        job.path("code_sha").asString(null).equals(identity.get("sha")),
        "checkout HEAD "
            + identity.get("sha")
            + " differs from the policy code SHA "
            + job.path("code_sha").asString(null));
    require(
        Boolean.FALSE.equals(identity.get("dirty")),
        "checkout is dirty; the capture must run from a clean tree");
  }

  /** {@code MLX_DISABLE_COMPILE} absent and {@code MLX_ENABLE_TF32} equal to the job precision. */
  static void checkEnvironment(int precision) {
    Map<String, String> env = processEnvironment != null ? processEnvironment : System.getenv();
    require(
        env.get("MLX_DISABLE_COMPILE") == null,
        "MLX_DISABLE_COMPILE is present (even empty); unset it before capturing");
    String actual = env.get("MLX_ENABLE_TF32");
    require(
        String.valueOf(precision).equals(actual),
        "MLX_ENABLE_TF32 process environment "
            + (actual == null ? "(unset)" : "'" + actual + "'")
            + " differs from the job precision '"
            + precision
            + "'; the launcher must set the worker process environment");
  }

  /**
   * Verifies a candidate artifact against the job's pinned inventory: every pinned file exists with
   * the pinned SHA-256 and (when pinned) size, the directory's safetensors set equals the pinned
   * set exactly, and the stored dtype histogram recomputed from the real safetensors headers equals
   * the planned expectation. Returns the recomputed histogram.
   */
  static Map<String, Integer> checkArtifact(JsonNode job) {
    Path artifactDir = Path.of(job.path("artifact_dir").asString(null));
    require(Files.isDirectory(artifactDir), "artifact_dir does not exist: " + artifactDir);
    JsonNode files = job.path("model_files");
    Set<String> presentSt = new TreeSet<>();
    for (Map.Entry<String, JsonNode> entry : files.properties()) {
      Path file = artifactDir.resolve(entry.getKey());
      require(Files.isRegularFile(file), "checkpoint file missing: " + entry.getKey());
      require(
          sha256File(file).equals(entry.getValue().path("sha256").asString(null)),
          "checkpoint digest mismatch for " + entry.getKey());
      // The size pin is compared whenever present: the real plans carry multi-gigabyte
      // safetensors files whose byte counts exceed an int, so an isInt() gate here silently
      // skipped exactly those two cases. A non-integer pin (string, float, null) is refused
      // rather than ignored.
      JsonNode bytes = entry.getValue().path("bytes");
      if (!bytes.isMissingNode()) {
        require(
            bytes.isIntegralNumber() && bytes.canConvertToLong(),
            "checkpoint size pin must be an integer: " + entry.getKey());
        long actual;
        try {
          actual = Files.size(file);
        } catch (IOException e) {
          throw new WorkerError(
              "checkpoint size unreadable for " + entry.getKey() + ": " + e.getMessage());
        }
        require(actual == bytes.asLong(), "checkpoint size mismatch for " + entry.getKey());
      }
      if (entry.getKey().endsWith(".safetensors")) {
        presentSt.add(entry.getKey());
      }
    }
    Set<String> pinnedSt = new TreeSet<>(presentSt);
    Set<String> onDisk = new TreeSet<>();
    try (var stream = Files.list(artifactDir)) {
      for (Path path :
          stream.filter(f -> f.getFileName().toString().endsWith(".safetensors")).toList()) {
        onDisk.add(path.getFileName().toString());
      }
    } catch (IOException e) {
      throw new WorkerError("unreadable artifact_dir: " + e.getMessage());
    }
    require(
        pinnedSt.equals(onDisk),
        "artifact_dir safetensors set differs from the pinned set (extra="
            + new TreeSet<>(setDiff(onDisk, pinnedSt))
            + ", missing="
            + new TreeSet<>(setDiff(pinnedSt, onDisk))
            + "); unpinned weight files would be loaded unverified");
    Map<String, Integer> histogram = new TreeMap<>();
    for (String name : presentSt) {
      for (String dtype : safetensorsDtypes(artifactDir.resolve(name))) {
        histogram.merge(dtype, 1, Integer::sum);
      }
    }
    JsonNode expected = job.path("expected_dtype_histogram");
    Map<String, Integer> expectedMap = new TreeMap<>();
    for (Map.Entry<String, JsonNode> entry : expected.properties()) {
      expectedMap.put(entry.getKey(), entry.getValue().asInt());
    }
    require(
        histogram.equals(expectedMap),
        "recomputed stored dtype histogram differs from the planned expectation");
    return histogram;
  }

  /** Every pre-native check, in order; returns the validated run coordinates. */
  static Validated validate(JsonNode job) {
    final int precision = checkJobShape(job);
    final String policySha = checkPolicyFile(job);
    final PlanBinding binding = checkPlanBinding(job);
    checkProducerAttestation(job);
    checkRepositoryIdentity(job);
    final Map<String, Integer> histogram = checkArtifact(job);
    Path outputPath = Path.of(job.path("output_path").asString(null));
    require(outputPath.isAbsolute(), "output_path must be absolute");
    Path parent = outputPath.getParent();
    require(
        parent != null && Files.isDirectory(parent), "output parent directory missing: " + parent);
    require(!Files.exists(outputPath), "refusing to overwrite an existing capture: " + outputPath);
    return new Validated(
        job.path("case").asString(null),
        precision,
        job.path("code_sha").asString(null),
        job.path("protocol_sha256").asString(null),
        job.path("workloads_sha256").asString(null),
        policySha,
        binding.modelRevision(),
        binding.modelFiles(),
        binding.vocabSize(),
        binding.promptIds(),
        binding.continuationIds(),
        Path.of(job.path("artifact_dir").asString(null)),
        outputPath,
        histogram);
  }

  // --- The native capture loop. ---

  private static void captureAndWrite(Validated v) {
    try (MLXScope scope = new MLXScope()) {
      checkDefaultDeviceIsGpu();
      TextGenerationModel loaded;
      try {
        loaded = TextGenerationModels.load(scope, v.artifactDir());
      } catch (IOException e) {
        throw new WorkerError("model load failed for " + v.artifactDir() + ": " + e.getMessage());
      }
      require(
          loaded instanceof DecoderModel,
          "the capture worker drives the DecoderModel seam entries; the loaded model is not a "
              + "DecoderModel");
      DecoderModel model = (DecoderModel) loaded;
      MLXScope request = scope.newChild();
      try {
        List<KVCache> caches = BaselineAdapters.freshCaches(model, request);
        double[] prefillRow;
        MLXScope activation = request.newChild();
        try {
          MLXArray ids = MLX.array(activation, v.promptIds(), new int[] {1, PROMPT_LENGTH});
          MLXArray logits = model.stepLogits(ids, caches, new int[] {PROMPT_LENGTH}, null);
          evalStep(logits, caches);
          prefillRow = toDoubleRow(logits.toFloatArray());
        } finally {
          activation.close();
        }
        // The greedy fork: independent, bit-preserving copies of the post-prefill state, owned by
        // the request scope and materialized by fork() before either sequence advances (the fixed
        // steps write their slot buffers in place).
        List<KVCache> forked = new ArrayList<>();
        for (KVCache cache : caches) {
          forked.add(cache.fork(request));
        }
        List<double[]> fixedRows = new ArrayList<>(FIXED_LOGIT_ROWS - 1);
        for (int fed : v.continuationIds()) {
          fixedRows.add(stepRow(model, caches, request, fed));
        }
        List<double[]> greedyRows = new ArrayList<>(GREEDY_STEPS);
        int fed = firstMaximum(prefillRow);
        for (int step = 0; step < GREEDY_STEPS; step++) {
          double[] row = stepRow(model, forked, request, fed);
          greedyRows.add(row);
          fed = firstMaximum(row);
        }
        Map<String, Object> capture = assembleCapture(v, prefillRow, fixedRows, greedyRows);
        writeCapture(capture, v.outputPath());
      } finally {
        request.close();
      }
    }
    System.out.println(
        "WROTE capture "
            + v.outputPath()
            + " for case "
            + v.caseName()
            + " precision "
            + v.precision()
            + " runtime java");
  }

  /**
   * Asserts the process default device is the GPU, mirroring the Python worker's {@code
   * mx.default_device() == mx.gpu} requirement: capture evidence is only comparable across runtimes
   * when both ran on the same device class. The Java slice exposes no device switching, so this can
   * only fail if the native runtime itself defaults elsewhere — and then the capture must be
   * refused rather than silently recorded as GPU evidence.
   */
  private static void checkDefaultDeviceIsGpu() {
    try (Arena arena = Arena.ofConfined()) {
      MemorySegment type = arena.allocate(ValueLayout.JAVA_INT);
      int status;
      try {
        status = (int) mlx_h.mlx_device_get_type$handle().invoke(type, MLX.defaultDevice());
      } catch (Throwable t) {
        // Only the native invoke is wrapped here: the checks below throw WorkerError directly, and
        // re-wrapping that would double the message and swallow Errors like OOM.
        throw new WorkerError("default device check failed: " + t);
      }
      require(status == 0, "mlx_device_get_type failed for the default device");
      require(
          type.get(ValueLayout.JAVA_INT, 0) == mlx_h.MLX_GPU(),
          "the default device is not the GPU; the capture would not be GPU-comparable");
    }
  }

  /** One cached one-token step on the given caches; the evaluated last-position row read back. */
  private static double[] stepRow(
      DecoderModel model, List<KVCache> caches, MLXScope request, int fed) {
    MLXScope activation = request.newChild();
    try {
      MLXArray ids = MLX.array(activation, new int[] {fed}, new int[] {1, 1});
      MLXArray logits = model.decode(ids, caches, null, null);
      evalStep(logits, caches);
      return toDoubleRow(logits.toFloatArray());
    } finally {
      activation.close();
    }
  }

  /**
   * Evaluates a step's lazy logits together with the cache arrays the step advanced — the required
   * logits/cache state before the readback, the same frozen boundary as {@link BaselineAdapters}.
   */
  private static void evalStep(MLXArray logits, List<KVCache> caches) {
    MLXArray[] cacheArrays = DecoderModel.stepCacheArrays(caches);
    MLXArray[] all = new MLXArray[cacheArrays.length + 1];
    all[0] = logits;
    System.arraycopy(cacheArrays, 0, all, 1, cacheArrays.length);
    MLX.eval(all);
  }

  /**
   * Assembles the capture document from the worker's evaluated rows, with the mirror structural
   * checks. {@code prefillRow} is the single evaluated prefill projection, shared by both sequences
   * (the same array object feeds both row 0s, so they cannot differ). {@code fixedRows} and {@code
   * greedyRows} are the 32 and 15 post-prefill rows in feed order.
   */
  static Map<String, Object> assembleCapture(
      Validated v, double[] prefillRow, List<double[]> fixedRows, List<double[]> greedyRows) {
    require(
        fixedRows.size() == FIXED_LOGIT_ROWS - 1,
        "fixed sequence must supply " + (FIXED_LOGIT_ROWS - 1) + " post-prefill rows");
    require(
        greedyRows.size() == GREEDY_STEPS,
        "greedy sequence must supply " + GREEDY_STEPS + " post-prefill rows");
    List<double[]> allGreedy = new ArrayList<>(GREEDY_LOGIT_ROWS);
    allGreedy.add(prefillRow);
    allGreedy.addAll(greedyRows);
    List<double[]> allFixed = new ArrayList<>(FIXED_LOGIT_ROWS);
    allFixed.add(prefillRow);
    allFixed.addAll(fixedRows);
    for (int index = 0; index < allFixed.size(); index++) {
      requireFiniteRow(allFixed.get(index), v.vocabSize(), "fixed[" + index + "]");
    }
    for (int index = 0; index < allGreedy.size(); index++) {
      requireFiniteRow(allGreedy.get(index), v.vocabSize(), "greedy[" + index + "]");
    }
    require(
        Arrays.equals(allFixed.get(0), allGreedy.get(0)), "fixed and greedy prefill logits differ");
    List<Integer> greedyTokens = new ArrayList<>(GREEDY_LOGIT_ROWS);
    for (double[] row : allGreedy) {
      greedyTokens.add(firstMaximum(row));
    }
    Map<String, Object> compileEnvironment = new LinkedHashMap<>();
    compileEnvironment.put("present", false);
    compileEnvironment.put("value", null);
    Map<String, Object> capture = new LinkedHashMap<>();
    capture.put("schema", CAPTURE_SCHEMA);
    capture.put("runtime", "java");
    capture.put("adapter", "historical-controlled");
    capture.put("case", v.caseName());
    capture.put("precision", v.precision());
    capture.put("code_sha", v.codeSha());
    capture.put("dirty", false);
    capture.put("protocol_sha256", v.protocolSha());
    capture.put("workloads_sha256", v.workloadsSha());
    capture.put("policy_sha256", v.policySha());
    capture.put("model_revision", v.modelRevision());
    capture.put("model_files", v.modelFiles());
    capture.put("stored_dtype_histogram", v.storedHistogram());
    capture.put("runtime_version", runtimeVersion());
    capture.put("producer_source_sha256", producerSourceSha());
    capture.put("compile_environment", compileEnvironment);
    capture.put("prompt_ids", boxed(v.promptIds()));
    capture.put("fixed_continuation_ids", boxed(v.continuationIds()));
    capture.put("fixed_logits", matrix(allFixed));
    capture.put("greedy_tokens", greedyTokens);
    capture.put("greedy_logits", matrix(allGreedy));
    require(CAPTURE_FIELDS.equals(fieldSet(capture)), "capture field set");
    return capture;
  }

  private static void requireFiniteRow(double[] row, int vocabSize, String label) {
    require(row.length == vocabSize, label + ": full " + vocabSize + "-entry vocabulary row");
    for (double value : row) {
      require(Double.isFinite(value), label + ": non-finite logit " + value);
    }
  }

  /** Index of the row's first maximum — the verifier's own tie-break rule over the host row. */
  static int firstMaximum(double[] row) {
    int best = 0;
    for (int index = 1; index < row.length; index++) {
      if (row[index] > row[best]) {
        best = index;
      }
    }
    return best;
  }

  /** Exact float32-to-double widening; every float32 value survives the widening injectively. */
  static double[] toDoubleRow(float[] row) {
    double[] out = new double[row.length];
    for (int index = 0; index < row.length; index++) {
      out[index] = row[index];
    }
    return out;
  }

  /**
   * The runtime identity: the JVM release plus the staged native pin this process actually runs
   * against, resolved exactly like {@code NativeLoader} ({@code jmlx.library.path} first, then
   * {@code JMLX_LIBRARY_PATH}).
   */
  static String runtimeVersion() {
    String libraryPath = System.getProperty("jmlx.library.path");
    if (libraryPath == null || libraryPath.isBlank()) {
      libraryPath = System.getenv("JMLX_LIBRARY_PATH");
    }
    require(
        libraryPath != null && !libraryPath.isBlank(),
        "native library directory unresolved; cannot attest the native runtime identity");
    Path pinFile = Path.of(libraryPath).resolve("native-pin.properties");
    require(Files.isRegularFile(pinFile), "native pin file missing: " + pinFile);
    Properties pin = new Properties();
    try (var in = Files.newInputStream(pinFile)) {
      pin.load(in);
    } catch (IOException e) {
      throw new WorkerError("native pin unreadable: " + pinFile + ": " + e.getMessage());
    }
    return "java "
        + Runtime.version()
        + " / native mlxMetal="
        + pin.getProperty("mlxMetalVersion", "?")
        + " mlxc="
        + pin.getProperty("mlxcCommit", "?");
  }

  /** This worker's own source digest, re-read from the anchored checkout at assembly time. */
  private static String producerSourceSha() {
    Path producer = currentAnchors().canonicalRepo().resolve(PRODUCER_SOURCE_PATH);
    require(Files.isRegularFile(producer), "producer source missing: " + producer);
    return sha256File(producer);
  }

  /**
   * Writes the capture exclusively: fully serialized to a per-process temp file created exclusively
   * ({@code CREATE_NEW} fails on any existing temp name, {@code NOFOLLOW_LINKS} refuses to write
   * through a pre-placed symlink) and fsynced before it is hard-linked into place ({@code
   * createLink} fails on an existing target, so an existing capture is never overwritten). Only
   * this call's own temp file is ever removed — a pre-placed file or symlink at the temp name
   * survives a refused call untouched — and the link's directory entry is fsynced afterwards (best
   * effort). A plain fsync does not flush the drive's write cache on macOS (that would need
   * F_FULLFSYNC), so the guarantee is flush-to-the-OS, not flush-to-the-drive. A failed or
   * interrupted write leaves the partial temp removed and no capture at the final path; a SIGKILL
   * skips the cleanup, leaving a stale temp file that is safe to delete.
   */
  static void writeCapture(Map<String, Object> capture, Path outputPath) {
    byte[] payload;
    try {
      payload = MAPPER.writeValueAsBytes(capture);
    } catch (JacksonException e) {
      throw new WorkerError("capture serialization failed: " + e.getMessage());
    }
    Path tmp =
        outputPath.resolveSibling(
            "." + outputPath.getFileName() + ".tmp." + ProcessHandle.current().pid());
    boolean created = false;
    try {
      try (FileChannel channel =
          FileChannel.open(
              tmp,
              StandardOpenOption.WRITE,
              StandardOpenOption.CREATE_NEW,
              LinkOption.NOFOLLOW_LINKS)) {
        created = true;
        channel.write(ByteBuffer.wrap(payload));
        // fsync before the link: the bytes are flushed to the OS before the link exists.
        channel.force(true);
      }
      try {
        Files.createLink(outputPath, tmp);
      } catch (FileAlreadyExistsException e) {
        throw new WorkerError("refusing to overwrite an existing capture: " + outputPath);
      }
      // Best effort: persist the link's directory entry after a system crash. The capture is
      // already linked and readable if a filesystem refuses the directory fsync.
      try (FileChannel directory =
          FileChannel.open(outputPath.getParent(), StandardOpenOption.READ)) {
        directory.force(true);
      } catch (IOException ignored) {
        // best effort, as above
      }
    } catch (FileAlreadyExistsException e) {
      throw new WorkerError("refusing to write through an existing temp path: " + tmp);
    } catch (IOException e) {
      throw new UncheckedIOException("capture write failed for " + outputPath, e);
    } finally {
      // Only this call's own temp file is ever removed; a pre-placed file or
      // symlink at the temp name survives a refused call untouched.
      if (created) {
        try {
          Files.deleteIfExists(tmp);
        } catch (IOException ignored) {
          // the link consumed the temp file's second name
        }
      }
    }
  }

  // --- Small helpers, mirroring BaselineWorker's. ---

  private static Set<String> fieldSet(JsonNode node) {
    Set<String> fields = new LinkedHashSet<>();
    for (String name : node.propertyNames()) {
      fields.add(name);
    }
    return fields;
  }

  private static Set<String> fieldSet(Map<String, Object> map) {
    return new LinkedHashSet<>(map.keySet());
  }

  private static int intOrZero(JsonNode node) {
    return node.isInt() ? node.asInt() : 0;
  }

  private static int[] intArray(JsonNode node) {
    require(node.isArray(), "token id array required");
    int[] out = new int[node.size()];
    for (int index = 0; index < node.size(); index++) {
      require(node.get(index).isInt(), "token id array must carry integers");
      out[index] = node.get(index).asInt();
    }
    return out;
  }

  /** The frozen continuation ids: prompt-length-512 ids, entries 32 through 63. */
  private static int[] continuation(JsonNode ids512) {
    int[] all = intArray(ids512);
    require(all.length >= PROMPT_LENGTH * 2, "continuation source must carry 512 ids");
    return Arrays.copyOfRange(all, PROMPT_LENGTH, PROMPT_LENGTH * 2);
  }

  private static List<Integer> boxed(int[] ids) {
    List<Integer> out = new ArrayList<>(ids.length);
    for (int id : ids) {
      out.add(id);
    }
    return out;
  }

  /**
   * The captured rows as primitive arrays: Jackson serializes {@code double[][]} without boxing,
   * which matters at a 151,936-entry vocabulary where 49 rows boxed into {@code Double} objects
   * would cost hundreds of megabytes of heap.
   */
  private static double[][] matrix(List<double[]> rows) {
    return rows.toArray(new double[rows.size()][]);
  }

  private static Set<String> setDiff(Set<String> a, Set<String> b) {
    Set<String> diff = new LinkedHashSet<>(a);
    diff.removeAll(b);
    return diff;
  }

  private static Map<String, Object> repoIdentity(Path repoDir) {
    String sha = git(repoDir, "rev-parse", "HEAD");
    require(
        sha != null,
        "cannot resolve the checkout HEAD; the capture must run from a git "
            + "checkout at the policy code SHA");
    String status = git(repoDir, "status", "--porcelain");
    // A failed git status must never read as a clean tree: only an empty status proves it.
    require(status != null, "cannot run git status; the checkout identity is unverified");
    boolean dirty = !status.isEmpty();
    return Map.of("sha", sha, "dirty", dirty);
  }

  private static String git(Path dir, String... args) {
    try {
      List<String> command = new ArrayList<>(List.of("git", "-C", dir.toString()));
      command.addAll(Arrays.asList(args));
      // stderr is drained (discarded) so a chatty git failure can never block the worker; the
      // caller turns any non-zero exit (null result) into a refusal.
      Process process =
          new ProcessBuilder(command).redirectError(ProcessBuilder.Redirect.DISCARD).start();
      String out = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
      if (process.waitFor() != 0) {
        return null;
      }
      return out.strip();
    } catch (Exception e) {
      return null;
    }
  }

  /** Parses the safetensors header (u64-LE length plus JSON) into its tensor dtypes. */
  private static List<String> safetensorsDtypes(Path file) {
    List<String> dtypes = new ArrayList<>();
    try (var in = Files.newInputStream(file)) {
      byte[] lengthBytes = new byte[8];
      require(in.readNBytes(lengthBytes, 0, 8) == 8, "safetensors header length missing: " + file);
      long headerLength = 0;
      for (int index = 7; index >= 0; index--) {
        headerLength = (headerLength << 8) | (lengthBytes[index] & 0xFFL);
      }
      require(
          headerLength > 0 && headerLength < 64L * 1024 * 1024,
          "implausible safetensors header length: " + file);
      JsonNode header = MAPPER.readTree(in.readNBytes((int) headerLength));
      require(header.isObject(), "safetensors header is not an object: " + file);
      for (Map.Entry<String, JsonNode> entry : header.properties()) {
        if (entry.getKey().startsWith("__")) {
          continue;
        }
        String dtype = entry.getValue().path("dtype").asString(null);
        require(dtype != null && !dtype.isEmpty(), "safetensors entry without dtype: " + file);
        dtypes.add(dtype);
      }
    } catch (IOException | JacksonException e) {
      throw new WorkerError("safetensors header unreadable: " + file + ": " + e.getMessage());
    }
    return dtypes;
  }

  private static Anchors currentAnchors() {
    if (anchors != null) {
      return anchors;
    }
    Path classDir;
    try {
      classDir =
          Path.of(LogitCaptureWorker.class.getResource("LogitCaptureWorker.class").toURI())
              .toAbsolutePath()
              .normalize();
    } catch (java.net.URISyntaxException e) {
      throw new WorkerError("cannot anchor the worker from its class location: " + e);
    }
    Path repoRoot = classDir;
    while (repoRoot != null
        && !Files.isDirectory(repoRoot.resolve(".git"))
        && !Files.isRegularFile(repoRoot.resolve("settings.gradle"))) {
      repoRoot = repoRoot.getParent();
    }
    if (repoRoot == null) {
      throw new WorkerError("cannot find the repository root from " + classDir);
    }
    anchors = new Anchors(repoRoot);
    return anchors;
  }

  static String sha256File(Path path) {
    try {
      MessageDigest digest = MessageDigest.getInstance("SHA-256");
      try (var in = Files.newInputStream(path)) {
        byte[] chunk = new byte[8 * 1024 * 1024];
        int read;
        while ((read = in.read(chunk)) >= 0) {
          digest.update(chunk, 0, read);
        }
      }
      return HexFormat.of().formatHex(digest.digest());
    } catch (IOException | NoSuchAlgorithmException e) {
      throw new WorkerError("sha256 failed for " + path + ": " + e.getMessage());
    }
  }

  private static JsonNode readJson(Path path) {
    try {
      JsonNode node = MAPPER.readTree(path.toFile());
      if (node == null || !node.isObject()) {
        throw new WorkerError("JSON document is not an object: " + path);
      }
      return node;
    } catch (JacksonException e) {
      throw new WorkerError("unreadable JSON " + path + ": " + e.getMessage());
    }
  }

  /** A document read exactly once: the digest and the parsed fields come from the same bytes. */
  private record SourceDocument(JsonNode document, String sha256) {}

  /**
   * Reads an evidence document exactly once, the way the frozen {@code qualification.read_source}
   * does on the Python side: symlink-checked, opened without following symlinks, and the SHA-256
   * and the parsed JSON derived from those same bytes, so a file cannot change between the digest
   * check and the field checks.
   */
  private static SourceDocument readSource(Path path) {
    require(Files.isRegularFile(path), "input file missing: " + path);
    require(!Files.isSymbolicLink(path), "evidence symlink: " + path.getFileName());
    byte[] bytes;
    try (var in = Files.newInputStream(path, LinkOption.NOFOLLOW_LINKS)) {
      bytes = in.readAllBytes();
    } catch (IOException e) {
      throw new WorkerError("unreadable input " + path + ": " + e.getMessage());
    }
    String sha;
    try {
      MessageDigest digest = MessageDigest.getInstance("SHA-256");
      digest.update(bytes);
      sha = HexFormat.of().formatHex(digest.digest());
    } catch (NoSuchAlgorithmException e) {
      throw new WorkerError("SHA-256 unavailable: " + e);
    }
    JsonNode document;
    try {
      document = MAPPER.readTree(bytes);
    } catch (JacksonException e) {
      throw new WorkerError("unreadable JSON " + path + ": " + e.getMessage());
    }
    require(document != null && document.isObject(), "JSON document is not an object: " + path);
    return new SourceDocument(document, sha);
  }

  private static void require(boolean condition, String reason) {
    if (!condition) {
      throw new WorkerError(reason);
    }
  }

  /** Validation and contract failure. */
  static final class WorkerError extends RuntimeException {
    WorkerError(String message) {
      super(message);
    }
  }

  // --- Test-only seams. The launcher never sets any of these. ---

  static void setAnchorsForTest(Path canonicalRepo) {
    anchors = new Anchors(canonicalRepo);
  }

  static void setPlanBindingForTest(PlanBinding binding) {
    planBinding = binding;
  }

  static void setRepoIdentityForTest(Map<String, Object> identity) {
    repoIdentity = identity;
  }

  static void setProcessEnvironmentForTest(Map<String, String> environment) {
    processEnvironment = environment;
  }

  static void setFrozenProtocolShaForTest(String sha) {
    frozenProtocolSha = sha;
  }

  static void setExitHookForTest(IntConsumer hook) {
    exitHook = hook;
  }

  static void resetTestSeams() {
    anchors = null;
    planBinding = null;
    repoIdentity = null;
    processEnvironment = null;
    frozenProtocolSha = FROZEN_PROTOCOL_SHA256;
    exitHook = System::exit;
  }
}
