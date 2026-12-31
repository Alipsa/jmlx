package se.alipsa.jmlx.core;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import se.alipsa.jmlx.memory.MLXScope;
import se.alipsa.jmlx.models.CancellationToken;
import se.alipsa.jmlx.models.DecodeExecutionOptions;
import se.alipsa.jmlx.models.DecoderModel;
import se.alipsa.jmlx.models.GenerationConfig;
import se.alipsa.jmlx.models.GenerationRequest;
import se.alipsa.jmlx.models.Phase91Wp3Bridge;
import se.alipsa.jmlx.models.TextGenerationModel;
import se.alipsa.jmlx.models.TextGenerationModels;
import tools.jackson.databind.ObjectMapper;

/**
 * Opt-in WP3 overlap diagnostic on one pinned text checkpoint per fresh JVM. Records which loop
 * step indices still had their token unavailable right after the successor was enqueued, checks
 * exact token equality with synchronous generate, and records descriptive request wall times. Not a
 * section 7 acceptance run and never wired into check.
 */
public final class Phase91Wp3OverlapProbe {
  private Phase91Wp3OverlapProbe() {}

  /**
   * Runs one pinned text checkpoint overlap diagnostic; arguments are positional paths and sizes.
   */
  public static void main(String[] args) throws Exception {
    if (System.getenv("MLX_DISABLE_COMPILE") != null) {
      throw new IllegalStateException("MLX_DISABLE_COMPILE must be absent for overlap probe");
    }
    final String repoRoot = args[0];
    final String caseName = args[1];
    final String[] lengths = args[2].split(",");
    final int maxNewTokens = Integer.parseInt(args[3]);
    final int warmups = Integer.parseInt(args[4]);
    final int repetitions = Integer.parseInt(args[5]);
    final String gitSha = args[6];
    final Path output = Path.of(args[7]);

    Path manifestPath = Path.of(repoRoot, "tools", "decode-baseline", "workloads.json");
    ObjectMapper mapper = new ObjectMapper();
    var manifest = mapper.readTree(Files.readString(manifestPath));
    tools.jackson.databind.JsonNode targetCase = null;
    for (tools.jackson.databind.JsonNode node : manifest.path("text_cases")) {
      if (node.path("name").asString().equals(caseName)) {
        targetCase = node;
      }
    }
    if (targetCase == null) {
      throw new IllegalArgumentException("Unknown case in manifest: " + caseName);
    }
    final Path modelDir = Path.of(repoRoot, "tools", "decode-baseline", "artifacts", caseName);

    Map<String, Object> report = new LinkedHashMap<>();
    report.put("case", caseName);
    report.put("repository", targetCase.path("repository").asString());
    report.put("revision", targetCase.path("revision").asString());
    report.put("git_sha", gitSha);
    report.put("mlx_enable_tf32", System.getenv("MLX_ENABLE_TF32"));
    report.put("mlx_metal_fast_synch", System.getenv("MLX_METAL_FAST_SYNCH"));
    report.put("mlx_disable_compile_present", false);
    report.put("max_new_tokens", maxNewTokens);
    report.put("warmups", warmups);
    report.put("repetitions", repetitions);

    List<Map<String, Object>> cells = new ArrayList<>();
    try (MLXScope modelScope = new MLXScope()) {
      TextGenerationModel loaded = TextGenerationModels.load(modelScope, modelDir);
      if (!(loaded instanceof DecoderModel model)) {
        throw new IllegalStateException(caseName + " did not load a DecoderModel: " + loaded);
      }
      for (String lengthText : lengths) {
        int length = Integer.parseInt(lengthText);
        List<Integer> ids = new ArrayList<>();
        for (var id : targetCase.path("prompts").path("per_length").path(lengthText).path("ids")) {
          ids.add(id.asInt());
        }
        if (ids.size() != length) {
          throw new IllegalStateException(
              "Prompt length mismatch: " + ids.size() + " != " + length);
        }
        int[] prompt = ids.stream().mapToInt(Integer::intValue).toArray();
        GenerationConfig policy = GenerationConfig.greedyDefaults(maxNewTokens, Set.of());
        GenerationRequest syncRequest =
            new GenerationRequest(prompt, policy, CancellationToken.NONE)
                .withExecutionOptions(DecodeExecutionOptions.synchronous());
        GenerationRequest asyncRequest =
            new GenerationRequest(prompt, policy, CancellationToken.NONE)
                .withExecutionOptions(DecodeExecutionOptions.defaults().withAsyncDecode(true));

        for (int i = 0; i < warmups; i++) {
          var syncWarm = model.generate(syncRequest, ignored -> {});
          var asyncWarm =
              Phase91Wp3Bridge.runObserved(model, asyncRequest, Phase91AsyncProbe::isAvailable);
          if (!syncWarm.generatedTokenIds().equals(asyncWarm.result().generatedTokenIds())) {
            throw new IllegalStateException(
                "Warmup tokens diverged for " + caseName + "/" + length);
          }
        }

        List<Long> syncMs = new ArrayList<>();
        List<Long> asyncMs = new ArrayList<>();
        List<List<Integer>> overlapPerRequest = new ArrayList<>();
        List<Integer> successorsPerRequest = new ArrayList<>();
        Map<Integer, Integer> overlapHistogram = new TreeMap<>();
        boolean allExact = true;
        boolean allEffective = true;
        for (int r = 0; r < repetitions; r++) {
          long t0 = System.nanoTime();
          var syncResult = model.generate(syncRequest, ignored -> {});
          long syncNanos = System.nanoTime() - t0;
          var observed =
              Phase91Wp3Bridge.runObserved(model, asyncRequest, Phase91AsyncProbe::isAvailable);
          long asyncNanos = System.nanoTime() - t0 - syncNanos;
          syncMs.add(syncNanos / 1_000_000L);
          asyncMs.add(asyncNanos / 1_000_000L);
          if (!syncResult.generatedTokenIds().equals(observed.result().generatedTokenIds())
              || syncResult.finishReason() != observed.result().finishReason()) {
            allExact = false;
          }
          allEffective &= observed.effectiveAsync();
          overlapPerRequest.add(observed.overlapLoopSteps());
          successorsPerRequest.add(observed.successorsSubmitted());
          for (int step : observed.overlapLoopSteps()) {
            overlapHistogram.merge(step, 1, Integer::sum);
          }
        }
        if (!allExact || !allEffective) {
          throw new IllegalStateException("Differential mismatch for " + caseName + "/" + length);
        }
        Map<String, Object> cell = new LinkedHashMap<>();
        cell.put("prompt_length", length);
        cell.put("tokens_exact_match", allExact);
        cell.put("effective_async_all_requests", allEffective);
        cell.put("sync_request_wall_ms", syncMs);
        cell.put("async_request_wall_ms", asyncMs);
        cell.put("overlap_steps_per_request", overlapPerRequest);
        cell.put("successors_submitted_per_request", successorsPerRequest);
        cell.put("overlap_histogram_by_loop_step", overlapHistogram);
        cells.add(cell);
      }
    }
    report.put("cells", cells);
    Files.createDirectories(output.getParent());
    mapper.writerWithDefaultPrettyPrinter().writeValue(output.toFile(), report);
    System.out.println("WROTE " + output);
  }
}
