# Phase 9.0 — Runtime baseline decision

- **Status:** 9.0 **completes at the freeze** on the retained pair (mlx-metal 0.32.4 /
  mlx-c v0.8.0). The freeze change carries its own fresh step-6 recheck — the §3 queries
  plus a refreshed runtime/environment identity — in the newly dated record
  ([record][freeze-recheck], captured 2026-12-12 from clean commit `bb94a7b` =
  `origin/main`): resolution succeeded, all 21 advertised mlx-c tags were fetched and
  inspected successfully, none pins the newest wheel (0.32.5), and the newest tag remains
  v0.8.0, which pins 0.32.4. Under §3's first rule, 9.0 completes at the freeze; the
  freeze-act PR flips `tools/decode-performance/v1/protocol.json`'s `status` to
  `frozen` and records the frozen inventory, and the owner's freeze review is the review
  and merge of that change. The 2026-12-11 step-6 recheck ([record][step6-recheck]) ran
  the same procedure earlier from clean commit `e49e23c` and stands as the **pre-freeze
  recheck candidate** this record supersedes for the step-6 closing requirement; the
  2026-12-05 initial query, the 2026-12-06 preparatory refresh (PR #130) and the first
  2026-12-11 refresh ([record][refresh-2026-12-11]) remain earlier preparatory
  observations. The initial plan merged in PR #127 and its checker prerequisite in PR #129.
- **Parent:** [Phase 9 and the upgrade policy][roadmap].
- **Prerequisite:** Phase 8 publication, verification and development-version updates are
  complete in [the publication report][publication], merged through PR #126.
- **Next:** [Phase 9.1 WP0][decode]: version the workload/environment and qualify the
  no-optimization baseline before production changes. The runtime selection stands on
  the retained pair with the fresh step-6 recheck the freeze change carries recorded;
  the freeze-act PR merged 2026-12-13 (the owner's freeze review was that
  merge), the complete no-optimization baseline sessions were collected
  2026-12-14 and qualified by dated owner decision the same day, and the
  comparison measurements and WP1 probes remain outstanding.

## 1. Retained runtime decision

Retain the released pair used by Phase 8.4:

| Component | Baseline |
| --- | --- |
| `mlx-metal` | `0.32.4` |
| mlx-c tag | `v0.8.0` |
| mlx-c peeled commit | `a26f2d584a14ec619ae8db9a09be03becd47598a` |
| Pin source | `scripts/bootstrap-native.sh` |
| Repository baseline examined | `71e2c5b5d032c66fcc69d6474461da3240a60d9a` |

The roadmap selects the newest **pairing reported by `scripts/checkDependencies.zsh`**,
and permits a dated no-newer-pair record when no upgrade is available. The checker searches
mlx-c tags for the newest Metal wheel's MLX version. A newer wheel alone cannot replace a
pair: bootstrap checks mlx-c's own MLX dependency against the wheel version.

On 2026-12-05, the checker reported Metal **0.32.5**, but found no matching mlx-c tag.
An independent query checked the CMake files of all **21** advertised tags successfully;
none names MLX `v0.32.5`. The newest tag remains v0.8.0, which names `v0.32.4`.
The unreleased mlx-c main commit `663004b70284a9b0dae055bd7e6391224446d7d9`
does name `v0.32.5`. This is a distinction between an available wheel, a tagged pairing and
an unreleased pairing; it is not a claim that upstream has no matching source code.

Selecting that unreleased commit would require a separately reviewed change to this
decision and its compatibility scope. This proposal keeps the pair selected by the existing
policy. It changes no pin, generated binding, oracle fixture, release tag or published artifact.

## 2. Evidence and limits

[The query record][query] retains the query interval, repository baseline, PyPI wheel
metadata, complete mlx-c tag/peeled-commit matrix and each queried CMake file's digest.
Its `retainedFiles` pins these four byte-for-byte copies:

- [Dependency report][dependencies]: combined stdout/stderr of
  `./scripts/checkDependencies.zsh`, exit 0. The execution date is known; its exact
  start/end times were not captured. The independent query interval is recorded separately.
- [Tag refs][tags]: `git ls-remote --tags https://github.com/ml-explore/mlx-c.git`,
  including annotated tag objects and peeled commits.
- [Main CMake file][main-cmake]: fetched at the immutable main commit named above.
- [Main ref][main-ref]: raw `git ls-remote` output from a separately dated follow-up query.
  The original main-ref lookup output was not retained. This follow-up independently
  confirms the same commit; it is not presented as an original-interval observation.

The query record's SHA-256 is `63082ae4eeeb6a78642b7c7841cb4a626f7515e34936908ed8332c959fbaa201`.

The JSON is an operator-generated extraction of live queries, not a verbatim PyPI response.
Per-tag CMake files were parsed and hashed but not retained. Their source URLs use immutable
peeled commits so the extraction can be checked again. The evidence records what was
observed during the query interval; it cannot establish that upstream will remain unchanged.

The dependency report also includes Gradle updates and parser warnings for Spotless and
Checkstyle. Exit 0 does not mean every dependency was resolved or is current. Those warnings
do not establish a native pairing and are outside this runtime decision's scope.

Reproduce the check from the repository root:

```sh
./scripts/checkDependencies.zsh
git ls-remote --tags https://github.com/ml-explore/mlx-c.git
curl --fail --silent --show-error https://pypi.org/pypi/mlx-metal/json
```

For each advertised tag, peel its commit and read that commit's `CMakeLists.txt` through
the source URL retained in the query record. Compare its `GIT_TAG` with the latest wheel's
version. A failed query is unknown, not proof that no matching pairing exists.

## 2a. Preparatory runtime refresh, 2026-12-06

The fresh [pairing record][refresh-query] starts from clean commit
`4c30e2c70fcc340999c6d99789d1c933ede0bd7b` (PR #129 merged). The corrected checker
completed without warnings. Metal **0.32.5** remains the newest wheel; all **21** advertised
mlx-c tags were fetched and inspected successfully, and none pins that version. The newest
tag remains **v0.8.0**, peeled to `a26f2d584a14ec619ae8db9a09be03becd47598a`,
which pins **0.32.4**. Unreleased main remains
`663004b70284a9b0dae055bd7e6391224446d7d9`, pinning 0.32.5. Retain the released
pair for WP0 preparation. No dedicated upgrade PR is needed on this observation;
9.0 remained open after that refresh, and only the unconditional check immediately
before the baseline freeze closes it.

Unlike the initial summary, this refresh retains the full PyPI response and **every tag's
CMake file**, plus raw tag/main refs and the dependency report. Each retained response is
SHA-256-pinned. The [evidence notes][refresh-notes] describe commands, local path
representation and offline integrity verification. The original 2026-12-05 evidence stays
unchanged.

The [runtime identity][refresh-runtime] records macOS **27.2.1 / 26B131**, Apple M5 Max /
128 GiB, and **Java 25.0.4.1**. Follow-up recapture ran from clean PR commit
`0fc97518df80d54fdfed74edd969b5d6aa9b0837`, retaining its tree SHA and empty Git status
before the rebuild and each native probe. The evidence includes a manifest of **953**
rebuilt class files, the JDK release file and a libjvm hash. This recapture replaces the
initial dirty-tree runtime observation, whose unmodified bytes are archived locally.
Commit `0fc9751` was a pre-squash PR commit; its non-`req/` tree is identical to
`4c30e2c70fcc340999c6d99789d1c933ede0bd7b` on main, the durable source identity.
The recorded commit and full-tree SHA remain unchanged as historical capture values.

Fresh Java processes ran under `MLX_ENABLE_TF32=0` and `1`; each evaluated the tiny add
`[1, 2, 3] + [1, 2, 3]` to `[2, 4, 6]`. The add does not exercise TF32 arithmetic.
dyld enumeration confirmed that the image paths for `libmlxc.dylib`, `libmlx.dylib`
and `libjaccl.dylib` name the staged files in `native/install/lib`. Hashes identify the
files at those paths, not mapped process memory. The staged pin and metallib hashes are
recorded too. These are startup and identity observations, not model-family compatibility,
TF32 behavior or performance acceptance. Committed text copies normalize local paths;
[the representation record][normalization] pins original and normalized byte sequences.

The unchanged Phase 8.2 Python environment passed `tools/decode-baseline/verify.sh`:
MLX/Metal 0.32.4, mlx-lm 0.32.2, all pinned dependency versions and **202** mlx_lm source
digests matched, with the GPU selected. This verifies an available reference environment;
it does not declare the versioned 9.1 environment or workload complete. WP0 still needs
both-mode controlled model qualification, the versioned schema and schedules, pilots and
complete no-optimization baseline sessions. This refresh supports WP0 preparation;
it does not close 9.0. WP0 reruns the pairing check unconditionally immediately before
the baseline freeze, even if upstream appears unchanged.

## 2b. Second preparatory refresh, 2026-12-11

An unconditional pairing recheck, using the §3 procedure, ran on 2026-12-11 from clean
commit `32d5e91e46a69d8015a515e15b3e3d271e1f8d71` (= `origin/main`), tree
`f2c79f01bf441f4a7a5e520a5a6fcca959788d66`. The checker completed without warnings.
Metal **0.32.5** remains the newest wheel; all **21** advertised mlx-c tags were fetched
and inspected successfully, and none pins that version. The newest tag remains **v0.8.0**,
peeled to `a26f2d584a14ec619ae8db9a09be03becd47598a`, which pins **0.32.4**. Unreleased
main (`3a6834635226a4c3d72135ade8a5cbc8fd2cfd76`) names 0.32.5 and remains outside the
tagged-pair policy.

Resolution succeeded and no newer tagged pair exists, so the retained pair is reconfirmed.
This is nevertheless a **preparatory refresh, not the §3 closing check**: at the time of
this refresh the WP0 model-qualification gate was not yet accepted (the six tolerance
policies were reviewed and approved, PR #139; the 2026-12-09 captures were verified,
with report copies committed under
`req/plans/evidence/phase9-1-wp0-qualification-2026-12-09/`; owner acceptance was
pending), so the baseline freeze was not imminent. The owner recorded the
qualification-gate acceptance on 2026-12-11, after this refresh, but the freeze still
awaits step 6's recheck and the freeze review, and §3 requires this unconditional
recheck to run immediately before that freeze. The parenthetical in the
pinned [refresh record][refresh-2026-12-11] README ("a reviewed tolerance policy is
still required") is superseded by this sentence; the pinned evidence files stay
byte-identical. **9.0 therefore remains open.** The
[refresh record][refresh-2026-12-11] retains the full PyPI response, every tag's CMake
file, the raw tag/main refs, the dependency report, and the runtime identity (staged
native hashes, JDK identity, 953 rebuilt class hashes, the tiny add under
`MLX_ENABLE_TF32=0` and `1`, and the passing Phase 8.2 Python environment). The pairing
query and the identity capture share one clean-tree baseline, and the staged runtime is
unchanged from the 2026-12-06 refresh.

This refresh records the retained pair for WP0 preparation; it does not waive WP0's
compatibility or measurement gates. WP0 must complete its remaining qualification gates,
then rerun this unconditional recheck immediately before the owner-reviewed baseline
freeze; the complete no-optimization baseline sessions follow the freeze under [the Phase
9.1 plan][decode]. No pin, generated binding, oracle fixture, release tag or published
artifact changed.

## 2c. Step-6 recheck (pre-freeze candidate), 2026-12-11

The Phase 9.1 WP0 step-6 unconditional recheck ran on 2026-12-11 from clean
commit `e49e23c2652d378b61b28b1527edb3d22940c365` (= `origin/main`), tree
`327e2ea8141c6278b4f9241fc18b6c8a4015560d`, using the §3 procedure. The dependency
checker completed with exit 0 and without warnings. Metal **0.32.5** remains the newest
wheel; all **21** advertised mlx-c tags were fetched and inspected successfully, and
none pins that version. The newest tag remains **v0.8.0**, peeled to
`a26f2d584a14ec619ae8db9a09be03becd47598a`, which pins **0.32.4**. Unreleased main
(`3a6834635226a4c3d72135ade8a5cbc8fd2cfd76`) names 0.32.5 and remains outside the
tagged-pair policy. The query window ran 22:18:05Z–22:18:53Z; the identity capture
completed 22:20:20Z.

Resolution succeeded and no newer tagged pair exists, so the record stands as the
**pre-freeze recheck candidate** for the retained pair: §3 places the closing check
immediately before the freeze, and the WP0 gates that precede the freeze (including the
stock-record inheritance decision and the device-hour envelope validation) remain open,
so this record does not close 9.0 by itself. The runtime/environment identity was
refreshed for the retained selection: the staged native hashes, the java executable,
the libjvm and the JDK release file are byte-identical to the 2026-12-06 and the first
2026-12-11 captures (macOS **27.2.1 / 26B131**, Apple M5 Max / 128 GiB, **Java
25.0.4.1**, Eclipse Adoptium); **953** rebuilt class files were hashed; fresh Java
processes ran the tiny add `[1, 2, 3] + [1, 2, 3] = [2, 4, 6]` under
`MLX_ENABLE_TF32=0` and `1`, with dyld confirming the three staged images (startup and
a simple add, not TF32 arithmetic behavior); and the unchanged Phase 8.2 Python
environment passed `tools/decode-baseline/verify.sh` (**202** mlx_lm source digests,
GPU selected). The complete record, its offline verifier and the reproduction commands
are under [req/plans/evidence/phase9-0-step6-recheck-2026-12-11/][step6-recheck].

This candidate does not waive WP0's compatibility or measurement gates, and it does not
close 9.0 or freeze anything by itself: the freeze change must carry its own fresh
step-6 recheck — the §3 queries (the dependency checker, `git ls-remote --tags` with
every tag's CMakeLists.txt fetched at its peeled commit, and the PyPI wheel query)
plus a refreshed runtime/environment identity — and retain a newly dated record.
If that fresh recheck shows no newer tagged pair, 9.0 completes at the freeze under §3's
first rule; if it shows one, the full §3 resolution runs before any freeze. The baseline
freeze — schema, metrics, schedules and environment — follows the owner's freeze review
of this record together with that fresh recheck, then the complete no-optimization
baseline sessions under [the Phase 9.1 plan][decode]. No pin, generated binding, oracle
fixture, release tag or published artifact changed.

## 2d. Freeze step-6 recheck, 2026-12-12

The freeze change's own fresh step-6 recheck ran on 2026-12-12 from clean commit
`bb94a7bb9d1676c1cb7ca260b8452dc80aaee682` (= `origin/main`), tree
`8b10795f2cffaca671ba2706a1c1f3d5f226469d`, using the §3 procedure. The dependency
checker completed with exit 0 and without warnings. Metal **0.32.5** remains the newest
wheel; all **21** advertised mlx-c tags were fetched and inspected successfully, and
none pins that version. The newest tag remains **v0.8.0**, peeled to
`a26f2d584a14ec619ae8db9a09be03becd47598a`, which pins **0.32.4**. Unreleased main
(`3a6834635226a4c3d72135ade8a5cbc8fd2cfd76`) names 0.32.5 and remains outside the
tagged-pair policy. The query window ran 21:34:20Z–21:34:29Z; the identity capture
completed 21:35:28Z.

Resolution succeeded and no newer tagged pair exists, so under §3's first rule **9.0
completes at the freeze** on the retained pair. The freeze-act PR carries this record,
flips `tools/decode-performance/v1/protocol.json`'s `status` from
`preparatory-unfrozen` to `frozen` and records the frozen inventory: the protocol digest
moves from pre-freeze `c9ab40d0e46333ad63d3cf3bc47659bf2058f3d6b74a55f1d4f5f6ede035acd1`
to frozen `a402a4f864e4ca47f32aef60da1a6024b2131bacf7ccaed189b50258fb8d86db`, with the
metrics/workloads/inherited-input digests, budgets, limits, ledger state and the WP0
policies' historical pre-freeze bindings unchanged (the record's frozen-inventory
section). The runtime/environment identity was refreshed for the retained selection: the
staged native hashes, the java executable, the libjvm and the JDK release file are
byte-identical to the 2026-12-06, the first 2026-12-11 and the 2026-12-11 step-6 recheck
captures (macOS **27.2.1 / 26B131**, Apple M5 Max / 128 GiB, **Java 25.0.4.1**, Eclipse
Adoptium); **953** rebuilt class files were hashed; fresh Java processes ran the tiny add
`[1, 2, 3] + [1, 2, 3] = [2, 4, 6]` under `MLX_ENABLE_TF32=0` and `1`, with dyld
confirming the three staged images (startup and a simple add, not TF32 arithmetic
behavior); and the unchanged Phase 8.2 Python environment passed
`tools/decode-baseline/verify.sh` (**202** mlx_lm source digests, GPU selected). The
complete record, its offline verifier and the reproduction commands are under
[req/plans/evidence/phase9-1-freeze-recheck-2026-12-12/][freeze-recheck]. Because the
freeze takes effect at merge, the §3 pairing queries must be re-run immediately before
merging the freeze-act PR; if a newer tagged pair appears first, the freeze act must
carry a fresh recheck instead of merging. The recheck result (the tag-list comparison,
the PyPI latest version, a UTC timestamp) is recorded in a PR comment on the freeze-act
PR or in the merge commit message. Re-confirmed 2026-12-13 (PR #146 review round 1):
the tag list is byte-identical to the record's `mlx-c-tags.txt` and PyPI's latest
`mlx-metal` is still 0.32.5.

The freeze does not waive WP0's compatibility or measurement gates, and it runs no
baseline session: the complete no-optimization baseline sessions (step 7, the eight-cell
scope of the 2026-12-09 scope amendment) follow the freeze under [the Phase 9.1
plan][decode]. The owner's freeze review is the review and merge of the freeze change.

## 3. Gate before 9.1 implementation

**Policy amendment reviewed in PR #127, 2026-12-05 (Phase 9 only).** The original
no-newer-pair rule completes milestone 0 on a dated observation. The Phase 9 amendment
instead leaves 9.0 open until a fresh check immediately before 9.1's baseline freeze.
The 2026-12-06 observation is preparatory and does not satisfy that timing requirement.

WP0 may prepare the versioned schema/environment, qualify models and run pilots on the
retained pair. It must rerun the dependency and pairing checks **unconditionally immediately
before the baseline freeze**, retaining a newly dated record. Only then apply this rule:

- If no newer tagged pair exists and resolution succeeded, record the result and complete
  9.0 on the retained pair. This does not waive WP0 compatibility or measurement gates.
- If a newer tagged pair exists, keep 9.0 open and complete a dedicated native-upgrade PR
  with the required compatibility evidence before freezing the baseline. Requalify WP0
  inputs affected by that upgrade, then record the final selection and close 9.0.
- If resolution fails, keep 9.0 open, retry or inspect upstream directly, and do not freeze
  the baseline until the pairing can be established.

Production optimization work remains gated on that final selection and WP0's other
requirements. The initial decision and [checker correction][checker-pr] are merged;
the original warning-bearing report stays historical evidence.

The baseline evidence must identify the staged pin and loaded libraries, not merely quote
this plan. The supported runtime remains Apple Silicon macOS 27.2+ / Java 25. Hosted macOS
26 regression coverage does not replace supported-host acceptance.

## 4. Upgrade path if the refresh finds a newer pair

Reuse [the Phase 7.5 checklist][upgrade] and its parent checklist in
`phase7-plan.md` §7.5, updated for all families added since that upgrade:

1. Record the chosen Metal wheel URL/hash and mlx-c peeled commit. Review upstream changes
   across every skipped release, including changes to async evaluation and compilation.
2. Upgrade the paired pins with `scripts/updateMlx.zsh`, regenerate bindings and inventory,
   and review signature changes. Preserve generated-source reproducibility. Retarget existing
   uses only where required to preserve behavior; keep 9.1 feature work out of this PR.
3. Relock the Python MLX oracle to the same runtime and regenerate only MLX-produced
   references with provenance. Run the existing independent HF, image and tokenizer references
   unchanged. Never regenerate independent goldens or loosen strict precision assertions to
   accommodate a new runtime.
4. Run both precision modes, loader/extraction, thread, scheduler, cache and memory suites;
   refresh native header coverage and the required CI suite inventory where needed. Repeat
   the applicable Tier-B cases, including hybrid Qwen and both VLMs from the 8.2 handoff.
   Retain runtime identities and distinguish structural passes from exact-ID coverage.
5. Re-record pin-dependent sampling streams and measured bounds only after explaining the
   cause and validating the MLX oracle, following the original checklist's distinction between
   measured bounds, design invariants and exact-byte accounting. Add a migration note.
6. Merge the reviewed upgrade and record its tested runtime as 9.1's baseline. Requalify
   the benchmark Python environment rather than silently updating the frozen 8.2 environment.

This document adds no public Java API or native call site. Existing declarations remain
those of the retained pair; the proposed new 9.1 declarations and probe gates are in [its
plan][decode]. The initial planning PR executed no upgrade, native probe or
performance measurement.
The refresh adds only the identity probes described above; no async/compile probe or
performance measurement has executed.

[roadmap]: ../full-roadmap.md#release-and-mlx-upgrade-plan
[publication]: ../phase8-4-publication-report.md
[decode]: phase9-1-plan.md
[upgrade]: phase7-5-plan.md
[query]: evidence/phase9-0-2026-12-05/pairing-check.json
[dependencies]: evidence/phase9-0-2026-12-05/dependency-report.txt
[tags]: evidence/phase9-0-2026-12-05/mlx-c-tags.txt
[main-cmake]: evidence/phase9-0-2026-12-05/mlx-c-main-CMakeLists.txt
[main-ref]: evidence/phase9-0-2026-12-05/mlx-c-main-ref.txt
[checker-pr]: https://github.com/Alipsa/jmlx/pull/129

[refresh-query]: evidence/phase9-0-2026-12-06/pairing-check.json
[refresh-runtime]: evidence/phase9-0-2026-12-06/runtime-identity.json
[refresh-notes]: evidence/phase9-0-2026-12-06/README.md

[refresh-2026-12-11]: evidence/phase9-0-2026-12-11/README.md

[step6-recheck]: evidence/phase9-0-step6-recheck-2026-12-11/README.md

[freeze-recheck]: evidence/phase9-1-freeze-recheck-2026-12-12/README.md

[normalization]: evidence/phase9-0-2026-12-06/normalization.json
