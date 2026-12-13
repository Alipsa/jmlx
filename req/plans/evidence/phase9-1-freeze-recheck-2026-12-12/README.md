# Phase 9.1 freeze recheck — 2026-12-12

Observation: retain **mlx-metal 0.32.4 / mlx-c v0.8.0**
(`a26f2d584a14ec619ae8db9a09be03becd47598a`) as the retained runtime selection. All 21
tag CMake queries succeeded; none pins the latest wheel, 0.32.5. The newest tag remains
v0.8.0, which pins 0.32.4. Main-branch source (`3a683463…`) is unchanged since the
2026-12-11 recheck and pins the unreleased 0.32.5; it is outside the tagged-pair
selection policy.

**This record carries the freeze change's own fresh step-6 recheck**, required by
phase9-0-plan.md §3 and the Phase 9.1 plan step 6 dated note (2026-12-12,
PR #144 review round 2): the §3 queries (the dependency checker, `git ls-remote --tags`
with every tag's CMakeLists.txt fetched at its peeled commit, and the PyPI wheel query)
plus a refreshed runtime/environment identity, rerun unconditionally and freshly dated
2026-12-12, immediately before the baseline freeze. Resolution succeeded and no newer
tagged pair exists, so **9.0 completes at the freeze under §3's first rule**, and the
baseline — schema, metrics, schedules and environment — freezes with this change: the
freeze-act PR flips `tools/decode-performance/v1/protocol.json`'s `status` from
`preparatory-unfrozen` to `frozen` and records the frozen inventory below. The owner's
freeze review is the review and merge of that change. The complete no-optimization
baseline sessions (step 7, the eight-cell scope of the 2026-12-09 scope amendment)
follow the freeze. This does not waive WP0's compatibility or measurement gates.

**Freshness at merge (re-confirmed 2026-12-13, PR #146 review round 1).** The freeze
takes effect at merge, so this recheck's "immediately before" boundary is the merge,
not this branch's head. The pairing queries were re-run on 2026-12-13: the
`git ls-remote --tags` response is byte-identical to `mlx-c-tags.txt` (41 refs) and
PyPI's latest `mlx-metal` is still 0.32.5, so the retained-pair conclusion still
holds. The merge procedure must re-run the §3 pairing queries immediately before
merging; if a newer tagged pair appears first, this freeze act must carry a fresh
recheck instead of merging. The recheck result — the tag-list comparison against this
record's `mlx-c-tags.txt`, the PyPI latest `mlx-metal` version, and a UTC timestamp —
must be recorded in a comment on the freeze-act PR (agent-recorded when the coding
agent writes it) or in the merge commit message, so the requirement can be checked
afterwards (PR #146 review round 2).

The 2026-12-11 record under
`req/plans/evidence/phase9-0-step6-recheck-2026-12-11/` stands as the pre-freeze recheck
candidate this record supersedes for the step-6 closing requirement; it ran the same
procedure while the freeze-preceding WP0 gates were still open.

## Frozen inventory (at the freeze)

The freeze freezes the bytes below. Digests are SHA-256 of the committed files at the
freeze-act PR head; the pre-freeze protocol digest is retained for the record.

- `tools/decode-performance/v1/protocol.json`: pre-freeze
  `c9ab40d0e46333ad63d3cf3bc47659bf2058f3d6b74a55f1d4f5f6ede035acd1` → frozen
  `a402a4f864e4ca47f32aef60da1a6024b2131bacf7ccaed189b50258fb8d86db`. The only byte
  change is the `status` line (`preparatory-unfrozen` → `frozen`); every other byte,
  including `remaining_gates`, is identical.
- `tools/decode-performance/v1/metrics.json`:
  `028995b4cc5fe642edb0a03eb3b44ce9dfb893f8e927f1d2822c2931d00b6c99`, unchanged. Its
  `status` field keeps the value `preparatory-unfrozen`: that label is the metric
  contract's own lifecycle gate, enforced by `metrics.py`'s contract check, and is not
  part of the approved protocol status flip. The contract's frozen state is recorded by
  this digest and by `protocol.json`'s `metric_contract` pin.
- `tools/decode-performance/v1/workloads.json`:
  `e8c7730178a2e8f1bf1ace461db14119d2394fff4f60fa90deca34ef4857a270`, unchanged; its
  `worker_sources` pin the historical worker sources
  `tools/decode-baseline/worker.py`
  `8f002eac18565d5dab879cf86a237b2bbc34b3cf02f1995b35052f13fcc782fd` and
  `tools/decode-baseline/controlled.py`
  `1c5e32daa4ad96c613dbfd178ea9bb7c5f261be07cb8d749a3f6a1ba75335f32`.
- Inherited inputs (protocol.json `inherited_inputs`), unchanged:
  `tools/decode-baseline/requirements.in`
  `02d4045e2db76688875aece4ab83ac0faec96b4d17a67e62e20f76e0ec62968f`,
  `requirements.lock`
  `8e56ac47ec41cd837905d72b2e780ef3138ef2e28a72b5ad92af100acb2c8ea3`,
  `installed-distributions.txt`
  `ca1ee5cae448d42093d7bdfa8dc267051b966d30335d7d50c02078ee2a692d7a`,
  `installed-source-digests.json`
  `6d56adcfe9f3434e343e4c403fa0240ce44d26974a31eb5341fd00f33c13fd9d`, and the
  environment verifier `tools/decode-baseline/verify.sh`
  `61343400359f1be1d8147eb2ac49b10db4fdbda04a7ad4a065ab216001fbc9d0`.
- Schedules and limits (protocol.json, unchanged): precision modes `[1, 0]`; prompt
  lengths `[32, 512, 2048]`; 6 blocks; 2 sessions per mode; the six baseline and six
  comparison orders; baseline limits worker 1,800 s / cell 14,400 s / session 43,200 s;
  comparison limits worker 3,600 s / cell 28,800 s / session 86,400 s; request policy
  first 1 / warmup 5 / measured 20 / 128 emitted tokens; statistics policy as written.
- Reservation budgets (protocol.json `reservation_budget_seconds`, unchanged): baseline
  172,800 s, comparison 345,600 s, shared_other 57,600 s, total 576,000 s (= 160
  device-hours). The baseline reservation covers four complete 43,200 s sessions.
- Budget ledger state at the freeze (`jmlx-phase9-1-budget-1`,
  `~/jmlx-evidence-archive/phase9-1/reservation-budget.json`, operator-local):
  `history_head` `7ef9f752506c91087880cbd33446e817552a6ac2eae1839d2fde0129522032b8`;
  three finished entries, all charged to `shared_other` (44.40640470800281 s +
  1833.1990195830003 s + 828.9365810829986 s = 2706.5420053740017 s total); no open
  reservations; shared_other remaining 54,893.457994626 s of 57,600 s. The ledger's own
  `limits_seconds` mirror the protocol budgets.
- WP0 qualification bindings (unchanged): the six qualification policies under
  `tools/decode-performance/policies/` and the WP0 capture reports remain bound to the
  **pre-freeze** protocol digest `c9ab40d0…` and `code_sha`
  `6318c298e8a00a40a167974c2c50c628cfaa8358`, as historical qualification facts. The
  freeze does not re-pin them; post-freeze sessions bind to the frozen protocol digest
  `a402a4f8…` recorded above. Qualifying changed code requires new policies by design.
  One consequence, recorded in PR #146 review round 1 (2026-12-13): the shipped tools
  can no longer re-verify that archived evidence from a post-freeze checkout — the
  policies pin the pre-freeze protocol digest, and the committed comparison reports pin
  the verifier source digests (`protocol.py` `b656d455…`) that this freeze act's tool
  edits supersede — so `qualification.py verify` and `capture.py job` refuse the
  archived policies here, and re-summarizing the archived pilot session fails on the
  plan's protocol/status pins. Historical re-verification requires a checkout of
  `bb94a7b` (or `6318c298`; at both, the verifier sources and the pre-freeze protocol
  are byte-identical); see
  `req/plans/evidence/phase9-1-wp0-qualification-2026-12-09/README.md`.
- Native pins (unchanged): `native-pin.properties` mlx-metal 0.32.4 / mlx-c
  `a26f2d584a14ec619ae8db9a09be03becd47598a`; staged hashes in `runtime-identity.json`.

The status flip's consumers change with it in the same PR: `protocol.py` requires the
frozen lifecycle status and pins the frozen digest (review round 1), and every emitted
session plan echoes the protocol's status (still `executable: false`; the qualified
execution path for step-7 sessions is separate work). `LogitCaptureWorker`'s plan
binding mirrors the Python side — the status must be `frozen` and the protocol bytes
must equal the frozen digest (review round 2; the freeze act's first version accepted
both statuses on a rationale the review rejected: a historical capture checkout runs
the worker committed at its own `code_sha` — which at 6318c298 required
`preparatory-unfrozen` itself — so this branch's worker is never used for historical
runs). The real-plan test pins frozen acceptance of the real bytes. The launcher's
preparatory-only purpose gate is unchanged.

## Capture identities and limits

The pairing query and the runtime identity were both captured from the same clean tree:
commit `bb94a7bb9d1676c1cb7ca260b8452dc80aaee682` (= `origin/main` at capture time),
tree `8b10795f2cffaca671ba2706a1c1f3d5f226469d`. `pairing-check.json` therefore shares
its `repositoryBaseline` with `runtime-identity.json`'s `pairingRepositoryBaseline`;
there is a single durable source identity. The pairing query is read-only (checker,
`git ls-remote`, PyPI, raw.githubusercontent.com) and wrote nothing into the checkout,
so its clean start is recorded as `checkoutCleanAtStart` rather than by a retained
status file; the raw capture's `capture-baseline.txt` retains the empty status and the
commit/tree identity. The upstream query window ran 2026-12-12T21:34:20Z to
2026-12-12T21:34:29Z; the dependency check sub-interval was 21:34:20Z to 21:34:28Z.
`pairing-check.json` records the tree and exact intervals.

The runtime identity retained empty `git status --porcelain=v1 --untracked-files=all`
outputs before the rebuild and before each native probe, and a final empty status after
all probes (the raw capture retains it as `git-status-after-capture.txt`; it is not part
of the committed set). The rebuild log and a manifest of **953** compiled class hashes
(`build/classes/java/main` scope only, matching the probe classpath) identify the
executed class files. The JDK release file and the libjvm hash complement the printed
version/vendor and launcher hash. These identify local files; they do not prove build
reproducibility.

The probe source was executed from a byte-identical staging copy in the operator-local
archive, so evidence creation could not dirty the tree between the clean-status boundary
and the probes. The commands recorded in `runtime-identity.json` name that executed
staging path with the operator home normalized; the digest pins bind the committed
evidence-directory copy of the same bytes.

The staged native hashes, the java executable hash (`83c9c531…`), the libjvm hash
(`c0c9cc84…`) and the JDK release hash (`e5e50f3c…`) are byte-identical to the
2026-12-06, the first 2026-12-11 and the 2026-12-11 step-6 recheck captures: macOS
**27.2.1 / 26B131**, Apple M5 Max / 128 GiB, **Java 25.0.4.1** (Eclipse Adoptium). The
runtime is unchanged across all four captures; the identity script asserts this against
the committed step-6 record before the record is written.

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
bytes. As in the step-6 record, no file needed a transformation beyond path-prefix
replacement; the dependency report is byte-identical to the raw capture. The generated
`runtime-identity.json` is generated directly in normalized form and carries no separate
raw copy. The unmodified outputs reside outside the checkout in an operator-local
archive:

- `~/jmlx-evidence-archive/phase9-1-freeze-recheck-2026-12-12/raw/`: original capture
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
python3 req/plans/evidence/phase9-1-freeze-recheck-2026-12-12/verify-evidence.py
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
  req/plans/evidence/phase9-1-freeze-recheck-2026-12-12/RuntimeIdentity.java
# Repeat with MLX_ENABLE_TF32=1; do not overwrite retained historical outputs.
./tools/decode-baseline/verify.sh
```

`JDK25` denotes the selected JDK home. Exact arguments are retained with normalized
prefixes. Host metadata came from `sw_vers` and
`sysctl -n machdep.cpu.brand_string hw.memsize`.

This record is the freeze recheck: it carries the step-6 closing requirement into the
baseline freeze. With no newer tagged pair, 9.0 completes at the freeze under §3's first
rule, the protocol freezes at the recorded digest, and the owner's freeze review of this
record together with the frozen inventory above is the review of the freeze change. The
complete no-optimization baseline sessions under the Phase 9.1 plan (eight cells per the
2026-12-09 scope amendment) follow the freeze. No model qualification, async/compile
probe or performance session was run here; the existing device-hour envelope and timeout
policy are unchanged.
