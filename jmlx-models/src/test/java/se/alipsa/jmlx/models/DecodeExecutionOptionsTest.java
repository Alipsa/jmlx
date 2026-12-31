package se.alipsa.jmlx.models;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;

/** Pure-Java contract tests for {@link DecodeExecutionOptions} and request plumbing. */
class DecodeExecutionOptionsTest {

  @Test
  void defaultsAndSynchronousDisableBothFlags() {
    DecodeExecutionOptions defaults = DecodeExecutionOptions.defaults();
    assertFalse(defaults.asyncDecode());
    assertFalse(defaults.compiledActivations());
    assertEquals(defaults, DecodeExecutionOptions.synchronous());
    assertSame(defaults, DecodeExecutionOptions.defaults());
  }

  @Test
  void withMethodsAreImmutableAndPreserveTheOtherFlag() {
    DecodeExecutionOptions base = DecodeExecutionOptions.defaults();
    DecodeExecutionOptions async = base.withAsyncDecode(true);
    assertTrue(async.asyncDecode());
    assertFalse(async.compiledActivations());
    assertFalse(base.asyncDecode());

    DecodeExecutionOptions both = async.withCompiledActivations(true);
    assertTrue(both.asyncDecode());
    assertTrue(both.compiledActivations());
    assertFalse(async.compiledActivations());
    assertNotEquals(base, both);
    assertEquals(both, both.withAsyncDecode(true));
    assertEquals(both.hashCode(), both.withAsyncDecode(true).hashCode());
    assertTrue(both.toString().contains("asyncDecode=true"));
  }

  @Test
  void requestDefaultsToDefaultsAndWithExecutionOptionsPreservesOtherFields() {
    GenerationConfig config = GenerationConfig.greedyDefaults(8, Set.of(2), Set.of(9));
    int[] prompt = {3, 4, 5};
    GenerationRequest request = new GenerationRequest(prompt, config, CancellationToken.NONE);
    assertEquals(DecodeExecutionOptions.defaults(), request.executionOptions());

    DecodeExecutionOptions options =
        DecodeExecutionOptions.defaults().withAsyncDecode(true).withCompiledActivations(true);
    GenerationRequest base = request.withExecutionOptions(options);

    GenerationRequest policyCopy = base.withCachePolicy(GenerationCachePolicy.full(64));
    assertEquals(options, policyCopy.executionOptions());
    assertEquals(GenerationCachePolicy.full(64), policyCopy.cachePolicy());

    GenerationRequest imageCopy = base.withImages(List.of());
    assertEquals(options, imageCopy.executionOptions());
    assertEquals(base.cachePolicy(), imageCopy.cachePolicy());

    GenerationRequest copy = base.withExecutionOptions(options);
    assertArrayEquals(prompt, copy.promptTokenIds());
    assertEquals(config, copy.config());
    assertEquals(CancellationToken.NONE, copy.cancellationToken());
    assertEquals(PromptSpecialTokens.PRETOKENIZED, copy.promptSpecialTokens());
    assertEquals(GenerationCachePolicy.full(), copy.cachePolicy());
    assertEquals(DecodeExecutionOptions.defaults(), request.executionOptions());
    assertThrows(NullPointerException.class, () -> base.withExecutionOptions(null));
  }
}
