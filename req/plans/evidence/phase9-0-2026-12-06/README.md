# Phase 9.0 preparatory refresh — 2026-12-06

Observation: retain **mlx-metal 0.32.4 / mlx-c v0.8.0**
(`a26f2d584a14ec619ae8db9a09be03becd47598a`) for WP0 preparation. All 21 tag
CMake queries succeeded; none pins the latest wheel, 0.32.5. Matching main-branch
source is unreleased and is outside the tagged-pair selection policy.

**9.0 remains open.** WP0 must rerun the pairing check unconditionally immediately
before the baseline freeze. A successful no-newer-pair result then closes 9.0;
a newer pair requires its dedicated reviewed upgrade first. Failed resolution
blocks the freeze. This preparatory observation does not satisfy the timing gate.

## Capture identities and limits

The upstream capture starts from clean commit
`4c30e2c70fcc340999c6d99789d1c933ede0bd7b`, after PRs #127 and #129 merged.
`pairing-check.json` records its tree and exact query intervals.

The runtime evidence was recaptured during review from clean PR commit
`0fc97518df80d54fdfed74edd969b5d6aa9b0837`. Its tree SHA and empty Git status
outputs before the rebuild and each native probe are retained. The rebuild log
and a manifest of 953 compiled class hashes identify the executed class files.
The JDK release file and libjvm hash complement the printed version/vendor and
launcher hash. These identify local files; they do not prove build reproducibility.
Commit `0fc9751` was a pre-squash PR commit; its non-`req/` tree is identical to
`4c30e2c70fcc340999c6d99789d1c933ede0bd7b` on main, the durable source identity.
The recorded commit and full-tree SHA remain unchanged as historical capture values.

Fresh Java processes ran the tiny add under `MLX_ENABLE_TF32=0` and `1`.
This establishes startup and a simple add under each setting, **not TF32 arithmetic
behavior**. dyld image names identify staged library paths. The library hashes
are hashes of files at those paths, **not hashes of mapped process memory**.
The metallib hash identifies a staged shader resource; dyld does not enumerate it.

The initial dirty-tree identity observation is superseded by this recapture.
Its original bytes remain in the external local archive named below; no clean-tree
claim is made about that initial observation. Historical upstream evidence stays intact.

## Retained evidence

- `dependency-report.txt`: combined checker stdout/stderr, exit 0 without warnings;
  its timing is in `pairing-check.json`. Other dependency updates are reported.
- `pypi-mlx-metal.json`: verbatim PyPI response with wheel metadata and advertised hashes.
- `mlx-c-tags.txt`, `mlx-c-main-ref.txt`: verbatim `git ls-remote` responses.
- `tag-cmake/`: every tag's CMake file fetched at its immutable peeled commit.
- `mlx-c-main-CMakeLists.txt`: source at the observed immutable main commit.
- `runtime-identity.json`: recapture identity, build command, JDK identity, staged
  file hashes, native commands/results, and historical Python verification result.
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
`<user-home>`. All text is UTF-8. `normalization.json` pins both original and
normalized bytes; its metadata entry documents the added cross-capture baseline link.
The unmodified outputs reside outside the checkout in an operator-local archive:

- `~/jmlx-evidence-archive/phase9-0-2026-12-06/initial/`: initial evidence before review fixes.
- `~/jmlx-evidence-archive/phase9-0-2026-12-06/recapture/`: follow-up original output bytes.

All 46 files were copied and byte-verified, including every recapture original pin and
the initial manifest, before removing the old `build/` copy. Gradle `clean` and checkout
cleanup cannot delete the external archive. These bytes are not published or committed;
manual deletion or loss of the archive can still make original pins unverifiable.
The portable offline verifier needs only committed normalized copies and cannot establish
that an unavailable external archive still exists.
Upstream responses contain no local paths and remain byte-for-byte copies.

`SHA256SUMS` pins every retained file except itself. The verifier rejects any unlisted
file, including a nested `SHA256SUMS`. The directory's `.gitattributes` rule disables
line-ending conversion, preserving pinned bytes in Windows checkouts too.
Checks remain active under Python `-O` and
`PYTHONOPTIMIZE=1`; UTF-8 decoding and POSIX evidence names are explicit on all hosts.
Hashes establish evidence consistency, not upstream authenticity or signatures.

From the repository root, verify this historical capture with Python 3.9+:

```sh
python3 req/plans/evidence/phase9-0-2026-12-06/verify-evidence.py
python3 scripts/tests/test_phase9_evidence.py
```

The verifier is platform-neutral: it needs no native binaries, Java, Python MLX,
network access, or original checkout path. The Linux `java` CI job runs the evidence
regression suite, covering normal and optimized Python, ASCII locale, relocation,
and rejected file mutations. It can also be run directly with the command above;
ordinary Gradle builds gain no Python dependency.
Historical external input hashes are retained but not compared against a future
source tree or its installed runtime.

## Reproduction

Repeat live availability queries into **new dated evidence**:

```sh
./scripts/checkDependencies.zsh
git ls-remote --tags https://github.com/ml-explore/mlx-c.git
git ls-remote https://github.com/ml-explore/mlx-c.git refs/heads/main
curl --fail --silent --show-error https://pypi.org/pypi/mlx-metal/json
```

For every tag, use its `^{}` peeled ref when present, fetching
`https://raw.githubusercontent.com/ml-explore/mlx-c/<commit>/CMakeLists.txt`.
Compare the MLX `GIT_TAG` with the latest wheel. Every query must succeed before
a no-newer-pair conclusion; a failed fetch leaves the result unknown.

To repeat identity checks, first record clean `git status --porcelain=v1
--untracked-files=all`, the commit/tree SHA, then run `./gradlew :jmlx-core:classes
--rerun-tasks` and hash the compiled classes. Record clean status before each probe;
write retained outputs after all probes so evidence creation does not dirty the tree.
Use Java 25 with the staged native runtime in separate processes:

```sh
MLX_ENABLE_TF32=0 "$JDK25/bin/java" --enable-native-access=ALL-UNNAMED \
  -Djmlx.library.path="$PWD/native/install/lib" \
  --class-path 'jmlx-core/build/classes/java/main:jmlx-ffi/build/classes/java/main' \
  req/plans/evidence/phase9-0-2026-12-06/RuntimeIdentity.java
# Repeat with MLX_ENABLE_TF32=1; do not overwrite retained historical outputs.
./tools/decode-baseline/verify.sh
```

`JDK25` denotes the selected JDK home. Exact arguments are retained with normalized
prefixes. Host metadata came from `sw_vers` and
`sysctl -n machdep.cpu.brand_string hw.memsize`.

Continue with WP0's versioned environment/schema, model qualification, pilots and
baseline work, performing the unconditional pairing recheck immediately before the
freeze. No model qualification, async/compile probe or performance session was run
here; the existing 160 device-hour envelope and timeout policy are unchanged.
