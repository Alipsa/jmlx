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
| 4 | No fuse | Original; cache hit from step 3 when compiled | 8 | 10 / 2 |
| 5 | Enabled | Original | 16 | 12 / 3 |
| 6 | Initial | New, created under initial mode | 4 | 2 / 1 |
| 7 | Enabled | Original, after fresh wrapper close | 4 | 14 / 3 |
| 8 | Disabled | New, created enabled then disabled before first apply | 4 | 1 / 1 |
| 9 | Enabled | New, created disabled then enabled before first apply | 4 | 2 / 2 |

Step 4 tests a mode change on a cached shape; it builds no new compiled graph.
Actual tracing under `no_fuse` occurs at steps 0 and 6 of the
`compile-mode-no-fuse` case. Disabled-created wrappers remain eager throughout.

All mode selections except steps 1/2 use `mlx_set_compile_mode`. The worker
restores enabled mode in `finally`; each case still gets its own fresh process.
Fresh wrappers use try-with-resources, with the two explicit closes inside the
try body. A cleanup or mode-restoration failure is suppressed onto an existing
step failure, preserving the original diagnostic.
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
first apply of an enabled-created wrapper follows the compiled path. Because
`disabled` matches neither `no_simplify` nor `no_fuse`, that first trace runs
both simplification and fusion, just as under `enabled`.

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

The [digest-pinned eight-JVM bundle](evidence/phase9-1-wp1-async-compile-modes-2026-12-30/README.md)
passed from clean producer `e5ed3b75b893f8ba8371827653f3a236c5e5111a`.
All 512 iterations and 5,120 boundary observations passed in both TF32 modes,
including exact outputs, owner-thread callbacks and the table's cumulative
trace counts. Existing shape entries survived mode changes without retracing;
disabled-created wrappers remained eager after enable, while enabled-created
wrappers traced and reused their graph even when disabled before first apply.
Fresh captured-scalar wrappers and returning to the original cached signature
passed, with explicit close/recreate throughout.

Both native source checkouts were clean at their recorded pins: MLX
`36969c094354086e15d2a327a9c50feb20b9cf11` and mlx-c
`a26f2d584a14ec619ae8db9a09be03becd47598a`. Matching source provenance is
not a reproducible-build claim for the wheel.

Raw archive: `~/jmlx-evidence-archive/phase9-1/wp1-compile-modes-2026-12-30`.
Pre-launch and all eight post-worker memory readings were 95%; this establishes
neither a quiet host nor a memory plateau. Reservation
`4168a27503e2430da586b550802a03b7` finalized at 4.671484834000012 seconds in
`shared_other`, with zero open reservations at inspection. Ledger SHA-256:
`abdd67063e8fa78884ebe101709a9b6e8de190d507f2b53bb6934ea8175c7347`.
Validation includes all 172 Phase 9 offline tests and core/root checks. The
final bundle and all 35 historical bundles pass verification in normal and
optimized Python. The qualification limits above remain open. The next
global-mode/cache slice must address retained cache memory and model reload
before a production contract can be proposed.

## Review validation — 2026-12-30

The revised probe preserves a failing step's primary exception when fresh
wrapper cleanup or mode restoration also fails. The two explicit closes are
inside a try-with-resources body, and restoration adds its failure as a
suppressed exception. Redundant mode settings at step 0 and before creation at
steps 8/9 are removed. The verifier uses an explicit case-to-enum map, with a
regression that reverses case order. The procedure and source review above
clarify step 4's cache hit and step 8's simplification/fusion passes.

Eight fresh JVMs passed all 5,120 observations from clean producer
`8914f5f35b348c2186361cd15f0a68d92667debb`. Raw archive:
`~/jmlx-evidence-archive/phase9-1/wp1-compile-modes-pr165-review-2026-12-30`.
Report SHA-256:
`bede269bebd6beb20dce523ab4431366fef5eef1c82c1430961b6474211e165a`.
This rerun is separate from the original committed evidence bundle; it does
not replace that bundle or inject native cleanup failures.

Pre-launch and all eight post-worker memory readings were 59%. Reservation
`f829ac37a6ee48d08c85eb614f03cfd3` finalized at 4.842800083999919 seconds in
`shared_other`, with zero open reservations at inspection. Ledger SHA-256:
`2e4db24faeb3493e9768db9ce812b668fbbcbeab218991abda83c2e357ed8ad1`.
Core/root checks, offline tests (including the case-order regression and the
173-test optimized suite), and all 36 bundles in both Python modes passed.
The qualification limits remain open.
