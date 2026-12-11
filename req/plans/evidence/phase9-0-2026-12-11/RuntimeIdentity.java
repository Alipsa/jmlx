import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import se.alipsa.jmlx.core.MLX;
import se.alipsa.jmlx.core.MLXOps;
import se.alipsa.jmlx.memory.MLXScope;

/** A small identity probe, not a model benchmark or compatibility suite. */
public class RuntimeIdentity {
  public static void main(String[] args) throws Throwable {
    System.out.println("java.version=" + System.getProperty("java.version"));
    System.out.println("java.vendor=" + System.getProperty("java.vendor"));
    System.out.println("java.home=" + System.getProperty("java.home"));
    System.out.println("MLX_ENABLE_TF32=" + System.getenv("MLX_ENABLE_TF32"));
    System.out.println("MLX_DISABLE_COMPILE=" + System.getenv("MLX_DISABLE_COMPILE"));
    try (var scope = new MLXScope()) {
      var input = MLX.array(scope, new float[] {1, 2, 3}, new int[] {3});
      var result = MLXOps.add(input, input);
      MLX.eval(result);
      var actual = result.toFloatArray();
      if (!Arrays.equals(actual, new float[] {2, 4, 6})) {
        throw new AssertionError(Arrays.toString(actual));
      }
      System.out.println("probe.result=" + Arrays.toString(actual));
    }
    var linker = Linker.nativeLinker();
    var lookup = linker.defaultLookup();
    var count = linker.downcallHandle(lookup.find("_dyld_image_count").orElseThrow(),
        FunctionDescriptor.of(ValueLayout.JAVA_INT));
    var name = linker.downcallHandle(lookup.find("_dyld_get_image_name").orElseThrow(),
        FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
    int size = (int) count.invokeExact();
    int found = 0;
    for (int i = 0; i < size; i++) {
      var pointer = (MemorySegment) name.invokeExact(i);
      String path = pointer.reinterpret(4096).getString(0);
      if (path.endsWith("/libmlxc.dylib") || path.endsWith("/libmlx.dylib")
          || path.endsWith("/libjaccl.dylib")) {
        System.out.println("loaded.image=" + path);
        found++;
      }
    }
    if (found != 3) {
      throw new AssertionError("Expected three native images, found " + found);
    }
  }
}
