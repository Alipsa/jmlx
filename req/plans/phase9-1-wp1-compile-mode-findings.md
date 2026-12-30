# WP1 global compile modes and wrapper recreation

## Procedure

`async_probe.py --suite compile-modes` runs eight fresh JVMs: four initial
compile modes in both TF32 modes, 64 repetitions each. It retains the
`MATMUL_128` launcher envelope identity, soft 300-second `shared_other`
reservation, 30-second worker timeout, process-group cleanup, memory floors
(50% before launch, 40% after each worker), absent-only `MLX_DISABLE_COMPILE`
gate and source/compiled-byte identities. The actual graphs are small
elementwise vectors of 4, 8 or 16 float32 elements, not matmuls or models.
The controls live only in test sources. No production API is added.

Each repetition creates an original shaped wrapper under its case's initial
mode (`disabled`, `no_simplify`, `no_fuse` or `enabled`). Each step below makes
two calls with different exact values, checking every output's shape, dtype
and value against `2*x+bias`. Original wrappers capture bias 3; fresh wrappers
capture bias 7. All callbacks must stay on the owner thread. Construction must
invoke no callback. Every fresh wrapper is explicitly closed twice, and the
original closes at iteration end. The next iteration recreates all wrappers.

| Step | Mode at apply | Wrapper | Vector length | Expected cumulative callbacks: initially disabled / other |
| --- | --- | --- | ---: | --- |
| 0 | Initial | Original | 4 | 2 / 1 |
| 1 | Disabled via `mlx_disable_compile` | Original | 4 | 4 / 1 |
| 2 | Enabled via `mlx_enable_compile` | Original | 4 | 6 / 1 |
| 3 | No simplify | Original | 8 | 8 / 2 |
| 4 | No fuse | Original | 8 | 10 / 2 |
| 5 | Enabled | Original | 16 | 12 / 3 |
| 6 | Initial | New, created under initial mode | 4 | 2 / 1 |
| 7 | Enabled | Original, after fresh wrapper close | 4 | 14 / 3 |
| 8 | Disabled | New, created enabled then disabled before first apply | 4 | 1 / 1 |
| 9 | Enabled | New, created disabled then enabled before first apply | 4 | 2 / 2 |

All mode selections except steps 1/2 use `mlx_set_compile_mode`. The worker
restores enabled mode in `finally`; each case still gets its own fresh process.
The step-8 cached trace is first built while disabled, after enabled creation.
This explicitly tests the construction-versus-first-apply distinction.

Schema 18 prints `PHASE91_MODE_OBS` followed by iteration, step, mode's pinned
C enum value (0–3), owner Java thread, most recent callback Java thread and
cumulative callback count for the selected wrapper. Ten rows print only after
all exact results and wrapper closes in that iteration pass. There are 512
iterations and 5,120 rows across the eight JVMs. Callback fields on cache hits
are snapshots of the most recent callback, not a callback on that call.
The reported mode is the requested successful control setting; there is no
native mode getter or separately measured graph-transformation field.

The shared standalone verifier owns the case list and parser; compile helpers
load only its pinned bytes. Every report row must agree exactly with stdout.
Build with `./gradlew :jmlx-core:writePhase91ProbeClasspath`, then follow the
[existing launcher procedure](phase9-1-wp1-async-findings.md#reproduction-and-accounting)
using `--suite compile-modes` and a new durable external output directory.
Absent `MLX_DISABLE_COMPILE` is required; launcher tests reject both empty and
nonempty values before budget reservation or native launch. This suite does
not override that gate to test native environment-variable precedence.

## Source review

The pinned C++ `compile.cpp` stores mode in a process-global atomic. Presence
of `MLX_DISABLE_COMPILE`, including an empty value, initializes it disabled;
`enable_compile` assigns enabled regardless of the variable. The public
capturing-callable overload checks `skip_compile` at wrapper creation and
returns the original callable unchanged when disabled. Its compiled apply
lambda does not recheck `skip_compile`. It reads the current mode when filling
a missing cache entry: `no_simplify` omits simplification; `no_fuse` omits
fusion. Neither the cache lookup nor its signature includes compile mode.
Therefore toggling a mode does not imply retracing an existing shape or
changing a previously compiled graph. Under this source, even `disabled` at
first apply of an enabled-created wrapper follows the compiled path.

The C wrapper forwards all three controls and converts exceptions to status
codes. `compile.h` defines the mode values in the order reported above.
The public capturing-callable deleter erases its originating cache's function
identity. Small repeated close/recreate checks can detect wrong outputs or
stale callable reuse; they cannot establish a memory bound. No
`mlx_detail_compile*` API is invoked.

## Limits

This finite slice does not qualify production compilation, certify fusion or
simplification, measure performance, or establish cache-memory plateaus. It
does not cover model load/reload, arbitrary graphs or shapeless mode changes,
cross-thread controls, concurrent native callers, invalid native outputs,
native allocation/free failure recovery, or async pipeline state. Retained
cache memory and model reload remain open WP1 work. The native source's global
atomic is not authorization for a public per-model mode toggle.

## Execution

Pending a clean-producer bounded native run. The procedure and source findings
above are not passing execution evidence.
