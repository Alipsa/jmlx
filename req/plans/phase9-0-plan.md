# Phase 9.0 — Runtime baseline decision

- **Status:** proposed dated no-newer-tagged-pair decision, 2026-12-05; review pending.
- **Parent:** [Phase 9 and the upgrade policy][roadmap].
- **Prerequisite:** Phase 8 publication, verification and development-version updates are
  complete in [the publication report][publication], merged through PR #126.
- **Next:** [Phase 9.1 implementation plan][decode]. Planning can proceed now; implementation
  first refreshes this decision as described below.

## 1. Decision proposed for review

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

## 3. Gate before 9.1 implementation

**Proposed policy amendment, 2026-12-05 (Phase 9 only).** The roadmap's original no-newer-pair
rule records a dated result and completes milestone 0 immediately. This plan instead leaves
9.0 open until a fresh check immediately before 9.1's baseline freeze, even after review of
this proposal. The newer wheel and unreleased matching source make that short refresh
useful without selecting an unreleased runtime. The same dated amendment is recorded in
the roadmap; it takes effect when this planning PR is reviewed and merged.

Review and merge this decision, then rerun the dependency check immediately before freezing
9.1's runtime and Python environment. Retain the dated result with 9.1's baseline evidence.
First merge [the separate dependency-checker correction][checker-pr] that reads
Spotless/Checkstyle from the version catalog; preserve this original warning-bearing report
as historical evidence.

- If there is still no newer tagged pair, record that result and complete 9.0 on the retained
  pair. This is the roadmap's no-upgrade path, not an exemption from compatibility testing.
- If a newer pair is reported, complete a dedicated native-upgrade PR before any 9.1
  production work or baseline freeze. Update this decision with that PR and its evidence.
- If native resolution fails, retry or inspect upstream directly. Leave 9.0 unresolved
  until the pairing can be established.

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
plan][decode]. No upgrade, native probe or new performance measurement was executed for this
planning PR.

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
