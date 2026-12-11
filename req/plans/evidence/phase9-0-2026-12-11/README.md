# Phase 9.0 preparatory pairing refresh — 2026-12-11

Observation: retain **mlx-metal 0.32.4 / mlx-c v0.8.0**
(`a26f2d584a14ec619ae8db9a09be03becd47598a`) for WP0 preparation. All 21 tag
CMake queries succeeded; none pins the latest wheel, 0.32.5. The newest tag remains
v0.8.0, which pins 0.32.4. Matching main-branch source is unreleased and is outside
the tagged-pair selection policy.

**This is a second preparatory refresh; 9.0 remains open.** Resolution succeeded and no
newer tagged pair exists, but the WP0 model-qualification gate is not yet accepted (a
reviewed tolerance policy and completed qualification evidence are still required), so
the baseline freeze is not imminent. Per phase9-0-plan.md §3, 9.0 closes only when this
unconditional pairing recheck is rerun immediately before the actual baseline freeze.
This refresh records the observation and the runtime identity for WP0 preparation; it
does not waive WP0's compatibility or measurement gates, and the qualification gate, the
freeze and the complete no-optimization baseline sessions still follow under the Phase
9.1 plan.

## Capture identities and limits

The pairing query and the runtime identity were both captured from the same clean tree:
commit `32d5e91e46a69d8015a515e15b3e3d271e1f8d71` (= `origin/main`), tree
`f2c79f01bf441f4a7a5e520a5a6fcca959788d66`. `pairing-check.json` therefore shares its
`repositoryBaseline` with `runtime-identity.json`'s `pairingRepositoryBaseline`; unlike
the 2026-12-06 two-commit recapture there is a single durable source identity. The
pairing query is read-only (checker, `git ls-remote`, PyPI, raw.githubusercontent.com)
and wrote nothing into the checkout, so its clean start is recorded as
`checkoutCleanAtStart` rather than by a retained status file. The upstream query ran
from 2026-12-11T13:13:16Z; `pairing-check.json` records its tree and exact intervals.

The runtime identity retained empty `git status --porcelain=v1 --untracked-files=all`
outputs before the rebuild and before each native probe. The rebuild log and a manifest
of **953** compiled class hashes (`build/classes/java/main` scope only, matching the
probe classpath) identify the executed class files. The JDK release file and the libjvm
hash complement the printed version/vendor and launcher hash. These identify local files;
they do not prove build reproducibility.

The staged native hashes, the java executable hash (`83c9c531…`), the libjvm hash
(`c0c9cc84…`) and the JDK release hash (`e5e50f3c…`) are byte-identical to the
2026-12-06 capture: macOS **27.2.1 / 26B131**, Apple M5 Max / 128 GiB, **Java
25.0.4.1** (Eclipse Adoptium). The runtime is unchanged since the preparatory refresh.

Fresh Java processes ran the tiny add `[1, 2, 3] + [1, 2, 3] = [2, 4, 6]` under
`MLX_ENABLE_TF32=0` and `1`. This establishes startup and a simple add under each
setting, **not TF32 arithmetic behavior**. dyld image names identify staged library
paths. The library hashes are hashes of files at those paths, **not hashes of mapped
process memory**. The metallib hash identifies a staged shader resource; dyld does not
enumerate it.

The unchanged Phase 8.2 Python environment passed `tools/decode-baseline/verify.sh`:
MLX/Metal 0.32.4, mlx-lm 0.32.2, all pinned dependency versions and **202** mlx_lm
source digests matched, with the GPU selected. This verifies an available reference
environment; it does not declare the versioned 9.1 environment or workload complete.

## Retained evidence

- `dependency-report.txt`: combined checker stdout/stderr, exit 0 without warnings; its
  timing is in `pairing-check.json`. The operator tee-appended exit-code line was removed
  from the committed copy (documented in `normalization.json`); other dependency updates
  are reported (Spotless, Checkstyle, Gradle wrapper).
- `pypi-mlx-metal.json`: verbatim PyPI response with wheel metadata and advertised hashes.
- `mlx-c-tags.txt`, `mlx-c-main-ref.txt`: verbatim `git ls-remote` responses.
- `tag-cmake/`: every tag's CMake file fetched at its immutable peeled commit.
- `mlx-c-main-CMakeLists.txt`: source at the observed immutable main commit
  (`3a6834635226a4c3d72135ade8a5cbc8fd2cfd76`, pinning the unreleased 0.32.5).
- `runtime-identity.json`: identity, build command, JDK identity, staged file hashes,
  native commands/results, and historical Python verification result.
- `RuntimeIdentity.java`, `native-identity-tf32-{0,1}.txt`: probe source and normalized
  output copies. The probe requires the three expected dyld image paths.
- `git-status-before-*.txt`, `identity-build.txt`, `compiled-classes.json`: clean-tree
  observations, rebuild output and a manifest of the executed compiled classes.
- `jdk-release.txt`, `native-pin.properties`: copied JDK release and staged pin metadata.
- `historical-python-environment-verification.txt`: normalized output from the unchanged
  `tools/decode-baseline/verify.sh`, exit 0; all 202 mlx_lm source digests matched.
- `normalization.json`: original/normalized byte pins and representation notes.

## Path representation and integrity

Committed text copies replace local path prefixes with `<repo>`, `<jdk-home>` and
`<user-home>`. All text is UTF-8. `normalization.json` pins both original and normalized
bytes; the dependency report's line strip and the reworded runtime-identity.json note field
each carry their own note. The unmodified outputs reside outside the checkout in an
operator-local archive:

- `~/jmlx-evidence-archive/phase9-0-2026-12-11/raw/`: original capture bytes.

These bytes are not published or committed; manual deletion or loss of the archive can
still make original pins unverifiable. The portable offline verifier needs only committed
normalized copies and cannot establish that an unavailable external archive still exists.
Upstream network responses contain no local paths and remain byte-for-byte copies; the
dependency report is the sole retained exception, dropping its operator-appended
exit-code line (pinned in `normalization.json`).

`SHA256SUMS` pins every retained file except itself. The verifier rejects any unlisted
file, including a nested `SHA256SUMS`. A root `.gitattributes` rule scoped to this
directory disables line-ending conversion, preserving pinned bytes in Windows checkouts
too. Checks remain active under Python `-O` and `PYTHONOPTIMIZE=1`; UTF-8 decoding and
POSIX evidence names are explicit on all hosts. Hashes establish evidence consistency,
not upstream authenticity or signatures.

From the repository root, verify this capture with Python 3.9+:

```sh
python3 req/plans/evidence/phase9-0-2026-12-11/verify-evidence.py
python3 scripts/tests/test_phase9_evidence.py
```

The verifier is platform-neutral: it needs no native binaries, Java, Python MLX, network
access, or original checkout path. The Linux `java` CI job runs the evidence regression
suite, covering normal and optimized Python, ASCII locale, relocation, and rejected file
mutations. It can also be run directly with the command above; ordinary Gradle builds gain
no Python dependency. Historical external input hashes are retained but not compared
against a future source tree or its installed runtime.

## Reproduction

Repeat live availability queries into **new dated evidence**:

```sh
./scripts/checkDependencies.zsh
git ls-remote --tags https://github.com/ml-explore/mlx-c.git
git ls-remote https://github.com/ml-explore/mlx-c.git refs/heads/main
curl --fail --silent --show-error https://pypi.org/pypi/mlx-metal/json
```

For every tag, use its `^{}` peeled ref when present, fetching
`https://raw.githubusercontent.com/ml-explore/mlx-c/<commit>/CMakeLists.txt`. Compare the
MLX `GIT_TAG` with the latest wheel. Every query must succeed before a no-newer-pair
conclusion; a failed fetch leaves the result unknown.

To repeat identity checks, first record clean `git status --porcelain=v1
--untracked-files=all`, the commit/tree SHA, then run `./gradlew :jmlx-core:classes
--rerun-tasks` and hash the compiled classes (`build/classes/java/main` scope). Record
clean status before each probe; write retained outputs after all probes so evidence
creation does not dirty the tree. Use Java 25 with the staged native runtime in separate
processes:

```sh
MLX_ENABLE_TF32=0 "$JDK25/bin/java" --enable-native-access=ALL-UNNAMED \
  -Djmlx.library.path="$PWD/native/install/lib" \
  --class-path 'jmlx-core/build/classes/java/main:jmlx-ffi/build/classes/java/main' \
  req/plans/evidence/phase9-0-2026-12-11/RuntimeIdentity.java
# Repeat with MLX_ENABLE_TF32=1; do not overwrite retained historical outputs.
./tools/decode-baseline/verify.sh
```

`JDK25` denotes the selected JDK home. Exact arguments are retained with normalized
prefixes. Host metadata came from `sw_vers` and
`sysctl -n machdep.cpu.brand_string hw.memsize`.

9.0 remains open on the retained pair. WP0 must still complete the model-qualification
gate, then rerun this unconditional pairing recheck immediately before the owner-reviewed
baseline freeze; the complete no-optimization baseline sessions follow the freeze under
the Phase 9.1 plan. No model qualification, async/compile probe or performance session was
run here; the existing device-hour envelope and timeout policy are unchanged.
