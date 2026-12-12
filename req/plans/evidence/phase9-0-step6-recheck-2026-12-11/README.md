# Phase 9.0 step-6 recheck (pre-freeze candidate) — 2026-12-11

Observation: retain **mlx-metal 0.32.4 / mlx-c v0.8.0**
(`a26f2d584a14ec619ae8db9a09be03becd47598a`) as the retained runtime selection. All 21
tag CMake queries succeeded; none pins the latest wheel, 0.32.5. The newest tag remains
v0.8.0, which pins 0.32.4. Matching main-branch source (`3a683463…`) is unreleased and
is outside the tagged-pair selection policy.

**This record captures the phase9-0-plan.md §3 procedure**, rerun unconditionally and
freshly dated on 2026-12-11, as Phase 9.1 WP0 step 6 requires. The two earlier
observations (2026-12-06 and the first 2026-12-11 capture) were preparatory refreshes.
Resolution succeeded and no newer tagged pair exists, so the record stands as the
**pre-freeze recheck candidate** for the retained pair: §3 places the closing check
immediately before the freeze, and the WP0 gates that precede the freeze (including the
stock-record inheritance decision and the device-hour envelope validation) remain open,
so this record does not close 9.0 by itself. The freeze change must carry its own
fresh step-6 recheck — the §3 queries (the dependency checker, `git ls-remote --tags`
with every tag's CMakeLists.txt fetched at its peeled commit, and the PyPI wheel
query) plus a refreshed runtime/environment identity — and retain a newly dated
record; if that fresh recheck shows no newer tagged pair, 9.0 completes at the freeze
under §3's first rule. This does not waive WP0's compatibility or
measurement gates: the baseline freeze (schema, metrics, schedules and environment)
follows the owner's freeze review of this record together with that fresh recheck, and
the complete no-optimization baseline sessions follow the freeze under the Phase 9.1
plan. The timestamps below make the record's age visible.

## Capture identities and limits

The pairing query and the runtime identity were both captured from the same clean tree:
commit `e49e23c2652d378b61b28b1527edb3d22940c365` (= `origin/main` at capture time),
tree `327e2ea8141c6278b4f9241fc18b6c8a4015560d`. `pairing-check.json` therefore shares
its `repositoryBaseline` with `runtime-identity.json`'s `pairingRepositoryBaseline`;
like the first 2026-12-11 capture there is a single durable source identity. The
pairing query is read-only (checker, `git ls-remote`, PyPI, raw.githubusercontent.com)
and wrote nothing into the checkout, so its clean start is recorded as
`checkoutCleanAtStart` rather than by a retained status file; the raw capture's
`capture-baseline.txt` retains the empty status and the commit/tree identity. The
upstream query window ran 2026-12-11T22:18:05Z to 2026-12-11T22:18:53Z; the dependency
check sub-interval was 22:18:16Z to 22:18:25Z. `pairing-check.json` records the tree
and exact intervals.

**Superseded label (review round 2, 2026-12-12).** `pairing-check.json`'s `purpose`
field and representation sentence are kept as generated but are superseded by this
record's pre-freeze-candidate label: the 2026-12-11 run did execute the step-6
closing-recheck procedure, but the recheck that satisfies step 6's closing requirement
is the fresh one the freeze change carries (§3 pairing procedure plus the
runtime/environment identity refresh). The pinned evidence files stay byte-identical.

The runtime identity retained empty `git status --porcelain=v1 --untracked-files=all`
outputs before the rebuild and before each native probe, and a final empty status after
all probes (the raw capture retains it as `git-status-after-capture.txt`; it is not part
of the committed set). The rebuild log and a manifest of **953** compiled class hashes
(`build/classes/java/main` scope only, matching the probe classpath) identify the
executed class files. The JDK release file and the libjvm hash complement the printed
version/vendor and launcher hash. These identify local files; they do not prove build
reproducibility.

The probe source was executed from a byte-identical staging copy in the operator-local
archive, so evidence creation could not dirty the tree between the clean-status
boundary and the probes. The commands recorded in `runtime-identity.json` name that
executed staging path with the operator home normalized (`<user-home>`); the digest
pins bind the committed evidence-directory copy of the same bytes. Review round 1
(2026-12-12) corrected these command fields: they originally named the committed
evidence-directory copy, which did not exist at run time.

The staged native hashes, the java executable hash (`83c9c531…`), the libjvm hash
(`c0c9cc84…`) and the JDK release hash (`e5e50f3c…`) are byte-identical to the
2026-12-06 and the earlier 2026-12-11 captures: macOS **27.2.1 / 26B131**, Apple M5 Max
/ 128 GiB, **Java 25.0.4.1** (Eclipse Adoptium). The runtime is unchanged across all
three captures.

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

- `dependency-report.txt`: combined checker stdout/stderr, exit 0 without warnings;
  byte-identical to the raw capture (this capture recorded the exit code in a separate
  raw file instead of a tee-appended line). Its timing is in `pairing-check.json`. Other
  dependency updates are reported (Spotless, Checkstyle, Gradle wrapper).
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
bytes. Unlike the prior record, no file needed a transformation beyond path-prefix
replacement; the dependency report is byte-identical to the raw capture. The generated
`runtime-identity.json` is the one file whose original and normalized pins differ:
review round 1 corrected its probe command fields, a content correction recorded in its
own note. The unmodified outputs reside outside the checkout in an operator-local
archive:

- `~/jmlx-evidence-archive/phase9-0-step6-recheck-2026-12-11/raw/`: original capture
  bytes, the capture scripts and the timestamp records.

These bytes are not published or committed; manual deletion or loss of the archive can
still make original pins unverifiable. The portable offline verifier needs only committed
normalized copies and cannot establish that an unavailable external archive still exists.
Upstream network responses contain no local paths and remain byte-for-byte copies.

`SHA256SUMS` pins every retained file except itself. The verifier rejects any unlisted
file, including a nested `SHA256SUMS`. A root `.gitattributes` rule scoped to this
directory disables line-ending conversion, preserving pinned bytes in Windows checkouts
too. Checks remain active under Python `-O` and `PYTHONOPTIMIZE=1`; UTF-8 decoding and
POSIX evidence names are explicit on all hosts. Hashes establish evidence consistency,
not upstream authenticity or signatures.

From the repository root, verify this capture with Python 3.9+:

```sh
python3 req/plans/evidence/phase9-0-step6-recheck-2026-12-11/verify-evidence.py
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
  req/plans/evidence/phase9-0-step6-recheck-2026-12-11/RuntimeIdentity.java
# Repeat with MLX_ENABLE_TF32=1; do not overwrite retained historical outputs.
./tools/decode-baseline/verify.sh
```

`JDK25` denotes the selected JDK home. Exact arguments are retained with normalized
prefixes. Host metadata came from `sw_vers` and
`sysctl -n machdep.cpu.brand_string hw.memsize`.

This record is the pre-freeze recheck candidate: 9.0 remains open until the freeze
change carries its own fresh step-6 recheck (the §3 pairing procedure plus the
runtime/environment identity refresh), which completes 9.0 at the freeze under §3's
first rule if no newer tagged pair appears. The owner's freeze review of the baseline
freeze inventory (schema, metrics, schedules and environment) follows that recheck,
then the freeze, then the complete no-optimization baseline sessions under the Phase
9.1 plan. No model qualification, async/compile probe or performance session was run
here; the existing device-hour envelope and timeout policy are unchanged.
