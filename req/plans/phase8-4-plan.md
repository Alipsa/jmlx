# Phase 8.4 — First native release

Date: 2026-11-14. Status: delivered; nine-module Central publication verified 2026-12-05.
Completion evidence: [publication report](../phase8-4-publication-report.md).
The preparation-time requirements and statuses below remain historical.

Parent: [Full roadmap, Phase 8](../full-roadmap.md#phase-8--first-releases-and-framework-adapters).
Phase 8.3 merged in [PR #94](https://github.com/Alipsa/jmlx/pull/94), merge commit
`679d525b43d33eba552af3e6c4f46d80ee6ec673`. Its
[implementation report](../phase8-3-implementation-report.md) records local validation;
WP0 records hosted acceptance evidence separately. Creating this plan does not authorize
Central publication or claim that the release gates have passed.

## Supported minimum amendment (2026-11-16)

Owner decision raises the supported native floor to macOS 27.2 (all 27.2.x patch releases
and later). This supersedes the 26.2 support/resource assumption below. The available physical
Apple Silicon host runs 27.2.1; use a dedicated credential-free runner account for the exact
signed-candidate workflow. That execution gate remains open until the candidate exists.
`MACOS_SUPPORTED_MINIMUM` supplies the receipt `supportedMinimum` and minimum-host OS checks;
retain the separate 26.2 binary deployment target for hosted `macos-26` regression coverage. Earlier
26.2 metadata findings remain historical evidence, not the support policy. No native pins,
bindings or binary build flags change with this amendment.

## 1. Goal and boundaries

Publish the native runtime, FFM/core/models chain and both framework adapters in one combined
Central deployment. Reuse unchanged pure-Java artifacts from 8.1, release changed ones, and
prove the complete nine-module graph through independent Maven consumers before and after
publication. Phase 8 ends only after Central verification and the development-version bump.

This milestone changes release tooling, native build configuration, version declarations and
release documentation. Pinning the deployment target and removing build-machine paths change
the native binary bytes without changing upstream pins; rebuild and reverify those bytes.
It adds no inference features, model families, framework integrations or performance
optimizations. Preserve native pins, generated bindings, numerical goldens, precision modes
and the existing native ownership rules. Any correctness fix discovered during verification
must receive its own review and invalidate affected candidate evidence.

The [8.2 benchmark](../phase8-2-benchmark.md#8-handoff-to-84--what-the-first-native-release-may-state)
and dated scope amendment carried by 8.3 bound release claims. Accepted evidence limitations
remain limitations; publication must not turn unstable, blocked or unmatched measurements
into passed performance gates. Phase 9.1 owns optimization follow-up.

## 2. Proposed version tuple and reuse audit

Every coordinate below has group `se.alipsa`. Each module keeps its own version declaration;
the root, examples and benchmarks are not release coordinates.

| Module | Current checkout | Proposed release graph | Source in candidate smoke |
| --- | --- | --- | --- |
| `jmlx-native-macos-arm64` | `0.1.0-SNAPSHOT` | `0.1.0` | local, new publication |
| `jmlx-ffi` | `0.5.0-SNAPSHOT` | `0.5.0` | local, new publication |
| `jmlx-core` | `0.5.0-SNAPSHOT` | `0.5.0` | local, new publication |
| `jmlx-models` | `0.1.0-SNAPSHOT` | `0.1.0` | local, new publication |
| `jmlx-spring-ai` | `0.1.0-SNAPSHOT` | `0.1.0` | local, new publication |
| `jmlx-langchain4j` | `0.1.0-SNAPSHOT` | `0.1.0` | local, new publication |
| `jmlx-jinja` | `0.6.2-SNAPSHOT` | reuse `0.6.1`, or new `0.6.2` after audit | Central if reused; local if new |
| `jmlx-tokenizer` | `0.1.2-SNAPSHOT` | reuse `0.1.1`, or new `0.1.2` after audit | Central if reused; local if new |
| `jmlx-vision` | `0.1.2-SNAPSHOT` | reuse `0.1.1`, or new `0.1.2` after audit | Central if reused; local if new |

The authoritative 8.1 baseline is release commit
`9bc85042df50ed3f979cb8d3e7c8767917c71483`, recorded in the
[8.1 release notes](../phase8-1-release-notes.md), with its three module tags. Do not use the
superseded `0.6.0` / `0.1.0` / `0.1.0` cut. Compare production source, resources, publication
configuration, shared root/buildSrc conventions, dependency catalog and effective published
dependency graphs. Ignore only version/changelog bookkeeping when deciding reuse. Classify
test-only and build-tool changes explicitly; a source-directory diff alone is insufficient.
The reuse decision is mechanical: rebuild at the candidate SHA with the old release version
restored, and compare main/sources/Javadoc jar contents, POM and `.module` against fresh
Central downloads. Normalize only archive entry ordering/timestamps and explicitly identified
generated timestamps; compare entry names and uncompressed bytes. Normalize `.module` file
size/checksum fields only by recomputing them from those normalized artifacts. Preserve all
dependency, API, resource, notice and other metadata differences. Record the normalization
algorithm and before/after digests. Any remaining difference requires a new version; unexplained
differences cannot be waived as build-tool changes. Rerun this comparison at the final candidate
SHA if WP0 used an earlier audit SHA.

Use these acceptable toolchain identity sources: retained local release logs/verification
reports, published Javadoc's `Generated by javadoc` banner, and published class-file versions.
Record each source and its limits: class versions establish the bytecode target, not the
compiler vendor/patch; a Javadoc banner identifies only the version fields it actually contains.
Match the full numeric feature/interim/update/patch version available from those sources for
the comparison compiler/Javadoc; match a build number if recorded. Vendor identity is useful
provenance but is not required for reuse: the normalized artifact-content equality above is
the deciding gate, with no banner/bytecode normalization. Record the actual chosen comparison
JDK's vendor, full version/build and distribution hash, the historical identity fields known
and unknown, and the candidate's normal JDK. If no usable historical version can be established
or provisioned, select a new version. Bound discovery to these evidence sources; do not turn
missing vendor provenance into an open-ended investigation or an automatic three-module bump.

Initial inspection finds changes in shared build logic/catalog and module build files since
8.1. This plan therefore does not predeclare the pure-Java modules unchanged. WP0 produces
a per-module audit with baseline/candidate SHAs, relevant diffs, generated POM/module metadata
and the reuse/new-version rationale. Changed publication contracts require new coordinates.
A new jinja version also requires a new tokenizer publication carrying that dependency edge.

Restore reused modules to their published versions before generating release POMs. Keep the
entire approved release tuple checked out through candidate verification, deployment and
Central verification. Do not republish reused coordinates. New dependency edges must contain
release versions: jinja → tokenizer, ffi → core → models, tokenizer/vision → models,
models → both adapters. The native jar is a separate runtime dependency; do not introduce a
published core-to-native dependency. One combined bundle satisfies new internal edges without
individual deployment ordering.

## 3. Shared release manifest

Add a committed `tools/release-smoke/released-8.4.json` as the sole 8.4 release
selection source. Define schema version 1 with exactly nine entries, each containing module,
version and candidate source (`central` or `local`). Include the 8.1 baseline SHA and audit
document path. The candidate SHA belongs in generated evidence, avoiding a self-referential
commit field. Define explicit `all` and `pure-java` selections: all nine entries and the
jinja/tokenizer/vision subset, respectively. Both use the same versions and source assignments.
Pin the manifest's line endings to LF.

The smoke runner, metadata/POM consumers and combined-release selection guard must use this
same manifest through shared validation. Reject missing, duplicate or unknown modules/keys,
invalid sources, blank/whitespace versions and snapshots. Test shell/Gradle interpretation
agreement; avoid independently maintained release tuples or stripping snapshot suffixes.
Explicit version overrides may only repeat the selected manifest value. Production runs use
the committed path; fixture overrides remain confined to regression tests.

Mode behavior:

| Mode/profile | Versions | jmlx artifact sources | Local publication |
| --- | --- | --- | --- |
| `ci`, either profile | checkout defaults and existing overrides | disposable smoke repository | all modules selected by profile |
| `candidate --profile all` | 8.4 manifest | per-entry Central/local split | only entries marked local |
| `central --profile all` | same 8.4 manifest | Central for all nine | none |
| `candidate --profile pure-java` | 8.4 manifest, pure subset | same Central/local split for subset | only local pure entries |
| `central --profile pure-java` | 8.4 manifest, pure subset | Central for all three | none |

Retain `released-8.1.properties` only for an explicit historical `--release 8.1` Central
verification path; default release commands select 8.4. Retire its header's claim that it is
the sole pure-profile release source and document the historical selection. Parser tests must
prevent accidental selection of 8.1 for an 8.4 candidate. Run the selected 8.4 pure subset on
Java 21 in both candidate and Central modes on macOS and Linux, including when all three are
reused. This proves newly published pure-Java coordinates through their cross-platform public
APIs. Keep current CI defaults aligned with producer versions when versions change.

Candidate preflight runs after argument parsing and before cleanup, Gradle invocation or
publication. Require all nine producer versions to equal their manifest versions and be
non-SNAPSHOT, including restored reused modules. Validate manifest/override consistency
before any side effect. For pure mode validate its selected subset. Probe actual Central
metadata before cleanup/publication: every reused entry must exist with required artifacts,
and every new entry must be absent. Ambiguous/failed probes fail closed; existence checks do
not replace content verification or the later planner check. Generate a report listing each
version, source and publish decision.

That producer-version preflight applies to normal candidate publication mode. Bundle-input
mode has a separate preflight: validate the selected release manifest, preliminary bundle
record, ZIP digest, contained coordinates/metadata and source assignments before extraction
or consumer execution; never read producer versions or invoke producer Gradle tasks. The
minimum-host CI job and local Linux container run use isolated checkouts of
`jmlx-phase8.4-rc.N` at the recorded peeled SHA only to obtain the manifest, independent smoke
consumer and fixtures. They need no staged runtime or
producer build outputs. Both environments must assert `git rev-parse HEAD`, the annotated
candidate tag's object ID and peeled commit SHA, and the manifest digest against the
preliminary record. In the minimum-host CI job, explicitly fetch the candidate tag ref without
force into the clean checkout; do not assume `actions/checkout` retained its annotated object.
Require `git cat-file -t refs/tags/<candidate-tag>` to report `tag`, compare
`git rev-parse refs/tags/<candidate-tag>` with the recorded tag object ID, and compare
`git rev-parse refs/tags/<candidate-tag>^{commit}` with the recorded peeled SHA and HEAD.
Missing refs, lightweight tags or any mismatch fail before bundle extraction/execution.

## 4. Mixed-source resolution and negative evidence

Extend `tools/release-smoke/repositories.gradle` for two disjoint exclusive repositories in
candidate mode for either profile. Central includes exactly the selected reused module/version
entries; the smoke
repository includes exactly new entries. Exclude `se.alipsa` from generic fallback repositories
so an unlisted module/version cannot resolve elsewhere. Apply identical source filters to
Gradle metadata and POM-only consumers, including main, sources and Javadoc artifact lookups.
Third-party dependencies continue to resolve from Central.

Do not add `mavenLocal`, project dependencies, composite substitutions or checkout classes.
Keep a fresh consumer Gradle home, disabled build cache, cleared consumer project state and
no inherited native path override. Native extraction uses a fresh disposable cache and the
packaged native jar. Preserve required toolchain discovery settings without inheriting
dependency caches or init scripts that can change repositories.

Publish only new entries into a freshly cleared disposable smoke repository. Reused modules
may be compiled for producer checks but their local jars cannot enter the consumer graph.
Declare manifest content, mode, versions and repository assignments as verification inputs;
report resolved coordinates and artifact origins. Verify expected sources for both resolution
paths, using repository evidence and artifact digests rather than cache filenames alone.

Add deterministic repository-resolution regressions beyond the existing parser selftests.
Use tiny distinguishable Maven fixtures with POM and Gradle metadata, isolated homes and
controlled repositories, without changing the user's real `~/.m2` or Gradle caches. A test
Central endpoint may be injected only in the regression harness; production candidate smoke
must use real Maven Central for reused artifacts. Cover:

1. A mixed graph resolves the expected bytes and sources in both metadata and POM-only modes.
2. A reused coordinate with conflicting copies in the smoke repo and an isolated Maven-local
   home still resolves Central bytes. Expose the disposable Maven-local directory through
   Gradle's `maven.repo.local` property without adding `mavenLocal()` to the repository list.
   Assert that the directory's sentinel artifacts are never read: this proves
   `repositories.gradle` never consults Maven local. If Central lacks the coordinate, those
   copies cannot rescue it.
3. A new coordinate with a conflicting Central or Maven-local copy still resolves local bytes.
   If the smoke repo lacks it, the other copies cannot rescue it.
4. Warm caches populated from the wrong repository cannot substitute for a missing assigned
   source. Separately verify that the production runner allocates a fresh consumer home and
   clears project state between modes. Exercise sequential runs after changing source assignments.
5. Missing/duplicate/malformed manifest entries, snapshots, mismatched producer versions and
   conflicting overrides fail before any cleanup/publication; sentinel state remains intact.
6. Unexpected/transitive jmlx versions, unresolved dependencies and snapshots in either
   release graph fail explicitly. Repositories cannot fall back on an unknown jmlx coordinate.

Require request logs/digests or equivalent assertions to establish source selection, including
failed resolutions. Synthetic repository tests establish filtering behavior; only a full
candidate run with actual Central reuse establishes release readiness.

## 5. Combined deployment and published-artifact checks

Replace `releaseAll.sh`'s hard-coded 8.1 expected selection with the exact set of manifest
entries marked local, including versions. Keep all nine modules in `combinedRelease.modules`:
the planner must report reused coordinates already published and exclude them from upload.
Fail if the selected set differs, is empty, or contains a reused coordinate. Test planner
handling of dependencies satisfied partly by Central and partly by the combined bundle.

Preserve the clean-tree/HEAD/POM guards, signing preflight, Portal availability checks,
sanitized Portal fixture, bundle receipt and resume journal. Keep `--dry-run`, `--bundle-only`
and `--resume`; resume must poll the recorded deployment without re-uploading. Inspect the
bundle for exactly the new coordinates, including `.module` files advertised by POMs, main/
sources/Javadoc jars, signatures and checksums. Verify reused coordinates never enter staging.
Do not change credentials, print secrets or introduce CI publication.

Preserve the native module's `AbstractPublishToMaven.doFirst` guard against unstaged/partial
native publication. Add a regression using the combined staging publish task to prove the
guard applies there too and fails before an empty native jar can enter the release bundle.
Ordinary unstaged contributor builds must retain their existing successful empty-jar behavior.

Before uploading, require a candidate evidence receipt external to the committed manifest:
candidate SHA, release tag, manifest digest, staged-native per-file SHA-256s, submitted bundle
SHA-256 and successful verification reports. Assert `HEAD` equals that recorded candidate SHA
and the tag's immutable recorded target; a newly generated releaseAll plan is insufficient.
Reject a changed native directory, manifest or receipt and require fresh verification.
Use two distinct records to avoid a dependency cycle:

1. Immediately after `--bundle-only`, write an immutable preliminary bundle record containing
   the plugin `bundle-receipt.json` and its digest, ZIP digest, candidate tag/object/peeled SHA,
   release-manifest digest, native payload hashes and bundle-producing invocation identity.
   This record attests bundle identity, not successful minimum-host or cross-platform tests.
2. After every exact-bundle gate passes, write the final verified-bundle receipt. Reference
   the preliminary record by digest and include all test/report digests, minimum-host run ID,
   full `sw_vers` and chip/hardware identity, and cross-platform run evidence. Only this final
   receipt is accepted by `--publish-verified`; a preliminary record must be rejected there.

Store receipts, reports, logs and extracted bundles under ignored `build/releaseAll/` paths
or outside the checkout; record absolute paths and file digests in the receipt. Verify these
paths are actually ignored before use. Evidence must not create untracked files that defeat
the clean-tree guard, and must survive the documented cleanup commands until release closes.

The final signed bundle, unpacked as a read-only Maven repository, is the local source for
candidate smoke before upload. Add a bundle input mode that never republishes/rebuilds jars;
reused entries still resolve exclusively from actual Central. Run both full/macOS Java 25 and
pure/macOS+Linux Java 21 consumers against that same bundle. Compare every native payload
entry's digest between candidate smoke jars, `native/install/lib`, combined staging and bundle.
Record all bundle artifacts' digests, not just the native jar. Jar archive reproducibility is
useful but is not a substitute for verifying the actual uploaded bundle.

Install a fail-closed verification boundary between final `bundleAll` completion and Portal upload:
assert the receipt's SHA, native hashes and complete bundle hash match, and validate the current
release build's JUnit XML. Extract one shared required-native-suite list from CI for CI/local
release use; require fresh results from the **bundle-producing `--bundle-only` invocation**,
nonzero test counts, no required-suite skips/failures, and both precision-mode result directories.
A prior root-check report cannot satisfy that run's assertion. Use Gradle's task-level
`--rerun` immediately after each fully qualified required test task, together with global
`--no-build-cache`, in the same invocation that produces the bundle. Clear the required test
result directories first, fail on skipped/up-to-date/from-cache required tasks, and retain
the exact argument vector and task execution evidence in the receipt. Do not use global
`--rerun-tasks`, which could rerun plugin planning/guard tasks and rewrite the manifest.
Test the new plugin's graph: required tests execute in this invocation, the prior plan
manifest's digest stays unchanged and no planning task is unexpectedly added/rerun. Record
each JUnit XML digest in the final verified-bundle receipt.
Implement task execution evidence with a committed producer-only init script, explicitly
passed with `--init-script` by the release wrapper. Use `BuildEventsListenerRegistry.onTaskCompletion`
with an `OperationCompletionListener` implemented by a registered shared build service.
Use `TaskSuccessResult.isUpToDate()` / `isFromCache()`, `TaskSkippedResult.getSkipMessage()`
(including `NO-SOURCE`) and `TaskFailureResult` to classify outcomes. Do not use legacy
`TaskExecutionListener` or `gradle.taskGraph.afterTask` hooks or rely on the root's current
configuration-cache workaround. The service writes machine-readable JSON under ignored
`build/releaseAll/`, containing invocation ID,
start/end times, required task paths and each task's executed/skipped/skip-message/up-to-date/
no-source/failure state. Mark cache-restored outcomes explicitly from Gradle's task outcome;
integration-test the collector against executed, cached, up-to-date and skipped fixtures.
Include a configuration-cache-enabled fixture and its cache-reuse invocation, verifying listener
registration, invocation-specific evidence and the same fail-closed outcome checks in both runs.
Reject missing/duplicate required-task records, non-executed outcomes or an incomplete run;
bind the JSON digest to the invocation and receipt alongside the JUnit XML digests. The
consumer's prohibition on inherited init scripts does not prohibit this explicit producer-side
script. Do not infer execution solely from XML modification times or human console output.
`--publish-verified` deliberately executes no build/tests: it revalidates that receipt and the
recorded XML/report digests, not freshness relative to the upload invocation. Boundary
regressions must simulate skipped/absent suites and changed native/bundle/report bytes.
Verify any rebuilt final bundle again and
authorize that concrete result before upload; no later rebuild may silently replace it.
Add `./releaseAll.sh --publish-verified <receipt>` to submit that already-built bundle after
rechecking all guards, without rerunning `bundleAll`. Ordinary release invocation must not
bypass the same receipt gate. Cover this integration with a mocked Portal endpoint: no upload
on receipt/source/test/hash mismatch, and uploaded ZIP bytes exactly equal the verified ZIP.
The mock Portal must use HTTPS with a test certificate/truststore configured for the test
process. Preserve root `build.gradle`'s HTTPS URL guard; do not relax it for integration tests.

**Status (2026-11-15):** delivered through released plugin 2.6.0; see the
[historical compatibility and integration evidence](../phase8-4-plugin-2.6.0-compatibility.md).
The candidate artifact/tuple audit and actual signed-bundle gates remain open.

**External prerequisite:** nexus-release-plugin 2.5.1 always depends on `bundleAll` for a new
upload, and that task never reports up-to-date. Neither verified-ZIP submission nor this
verification boundary can be implemented by shell arguments alone. Deliver a separate reviewed
change and published release in `Alipsa/nexus-release-plugin` exposing an existing-bundle,
receipt-validated upload path with no bundle task dependency, while preserving source,
availability, signing/receipt and resume safeguards. Add plugin integration tests for the
boundary and uploaded-byte identity. Then bump `gradle/libs.versions.toml` here to that released
version and rerun the 8.1 dry-run selection regression and release/smoke selftests against it.
Create an isolated worktree/scratch branch from
`9bc85042df50ed3f979cb8d3e7c8767917c71483`, apply only the new plugin pin and required test
fixture configuration, then make a throwaway local commit so the historical clean-tree guard
can run. Never push or tag that scratch branch/commit. Record its SHA, base SHA and exact diff
in the compatibility evidence. Use that clean committed historical fixture with the new pin;
assert the known-published tuple selects no new deployment and that no upload is attempted.
The historical wrapper's exact-three selection guard must consequently refuse that empty
selection; record this expected dry-run refusal rather than weakening the guard to report
success. Use sanitized repository/Portal fixtures for the original eligible-three scenario.
Do not rewrite current versions to simulate 8.1 in the 8.4 worktree. WP2 cannot close until
this external release, catalog bump and backwards-compatibility evidence exist.

**Separate follow-up — release dependency verification:** add reviewed Gradle verification
metadata (`gradle/verification-metadata.xml`) covering the release plugin's marker,
implementation JAR/POM and transitive dependencies. Establish expected hashes from reviewed
provenance rather than blindly accepting generated checksums; the implementation JAR hash
in the compatibility report currently identifies the artifact but is not enforced. Define
how verification applies to the remaining build dependencies without broad trust bypasses.
Acceptance requires successful cold-cache resolution in CI and a tampered-artifact regression
that fails during resolution before any Portal request or upload. Preserve ordinary builds
and the existing release/smoke checks. Deliver this as a separate reviewed change; it is not
part of the plugin 2.6.0 integration or its completed compatibility prerequisite.

Keep `publishingType=AUTOMATIC` only with these pre-upload gates: the exact signed bundle is
reviewed and verified locally, making a Portal inspection interval unnecessary. Record this
choice and its irreversible publication effect in the runbook/authorization request. Without
the exact-bundle boundary, automatic upload is blocked; switching to USER_MANAGED would require
an implemented and reviewed validate/inspect/publish flow, not just a wording change.

Full candidate and Central smoke must continue to prove:

- The exact nine-module runtime graph, no snapshots or unresolved components, and matching
  POM-only/Gradle-metadata resolution, including framework transitive dependencies.
- All modules' main/sources/Javadoc artifacts, licenses, vision NOTICE provenance and JPMS names.
- Native payload and pin consistency, flat extraction, packaged-runtime loading without local
  staging/path overrides, seeded batch golden and the two-request shared-cohort assertion.
- Both frameworks' public chat/stream/embedding interfaces, virtual-thread callers, ordering,
  cancellation, bounded stalled-stream behavior and memory release after client close.

The baseline native pin is `mlx-metal` `0.32.4` with mlx-c
`a26f2d584a14ec619ae8db9a09be03becd47598a`. Verify bootstrap, staged pin file, packaged pin
and release notes agree. This milestone does not upgrade them or regenerate goldens/bindings.

### Native compatibility, path hygiene and notices

WP0 records the reported staged findings: locally built `libmlxc.dylib` has `minos 27.0`,
while wheel `libmlx.dylib` and `libjaccl.dylib` have `minos 26.2`. The wheel filename is not
an OS compatibility guarantee. Pin `CMAKE_OSX_DEPLOYMENT_TARGET=26.2` in bootstrap, cleanly
reconfigure/rebuild mlx-c and prevent stale build reuse after deployment-target/flag changes.
Use `-ffile-prefix-map` and `-fmacro-prefix-map` for checkout/scratch paths, with stable
source-relative replacements; preserve useful assertion/exception filenames.

Inspect `LC_BUILD_VERSION` with Apple tools for all three staged dylibs, then independently
for extracted jar and bundle payloads. Require ARM64, every `minos` no higher than the declared
minimum, and expected SDK/deployment metadata. Require `strings` scans on locally built
`libmlxc.dylib` to contain no `/Users/` strings. For every packaged binary, forbid the release
machine's actual home, checkout and scratch prefixes. Inventory other absolute build paths
in immutable upstream artifacts separately. For the pinned wheel's `libmlx.dylib`, allow only
this exact known upstream string, scoped to that entry and its recorded pinned binary digest:

```text
/Users/runner/work/mlx/mlx/build/temp.macosx-11.0-arm64-cpython-310/mlx.core/mlx/backend/metal/kernels//mlx.metallib
```

No wildcard `/Users/runner/` allowance is permitted; any additional path needs a reviewed
provenance decision. Record the allowlist match in staged/jar/bundle reports. Keep upstream
binary bytes and signatures unchanged; prefix maps apply only to the locally compiled mlx-c.
Record each dylib's minos/SDK/hash plus `cc`/Apple Clang, CMake, Xcode/CLT and selected SDK
versions. Verify the exact packaged candidate on macOS 26.2 (or the declared minimum); a CI
bootstrap rebuilt on macOS 26 is not evidence about the locally built release artifact.
If minimum-host execution is unavailable, leave that compatibility gate open.
The dylib static checks do not establish `mlx.metallib` compatibility. Record any inspectable
Metal target metadata, but this plan relies on actual packaged-kernel execution on the declared
minimum host as its acceptance evidence; no static metallib compatibility claim is made.

Set the published minimum to macOS 26.2 or higher as established by these checks; update
`README.md`, native/module docs, release notes and platform checks consistently. Do not claim
26.0 support or lower the target below a bundled dependency's requirement.

Audit pinned MLX v0.32.4, mlx-c and the wheel's actual compiled-in dependencies (including
whether JSON/gguflib or other vendored code is included). Produce a component/version/source/
license/required-notice inventory and resolve each distribution requirement. Package full
required license texts, including Apache-2.0 for metal-cpp, and applicable upstream notices
inside the native jar; a license URL alone does not satisfy this gate. Replace NOTICE's sole
provenance reference to an unshipped bootstrap script with self-contained packaged provenance
and native pins. Assert required texts/provenance in the exact bundle's native main jar and
relevant documentation artifacts. Unresolved transitive-license findings block release.

## 6. Ordered work packages

### WP0 — Readiness and tuple audit

Record PR #94 hosted CI/review evidence, current main verification and any still-open gates
in `req/phase8-4-release-checklist.md`. Reconcile 8.3's pending status with its merge without
equating merge status with executed native tests. Carry the dated 8.2 amendment and remaining
measurement limitations forward. Complete the initial pure-Java audit and propose the
manifest. Reuse/new decisions remain provisional until the comparison runs after WP2's plugin
pin bump, which can change generated POM/module metadata. Finalize them only after that
post-bump audit and repeat the comparison at the final candidate SHA. Any reuse → new change
reopens WP0 tuple review, dependency/version selection and affected release-checklist gates;
never absorb it silently during candidate verification. Record supported platforms,
native/framework pins, compatibility matrices and
required legal notices for bundled native binaries.
Inventory the release machine's binary minos/path findings and toolchain, and define the
minimum-host packaged-artifact test. Complete the native third-party license inventory above.
Resolve the host resource before freezing the release tuple/minimum: the local macOS 27.x
M5 Max and Windows VM do not satisfy it, and no macOS 26.2 host is currently secured. Proposed
mechanism: a dedicated manually dispatched `release-candidate.yml` job on a macOS ARM64 runner,
with inputs identifying a draft GitHub Release on `jmlx-phase8.4-rc.N`, its signed ZIP asset
ID and SHA-256, preliminary bundle record asset ID and SHA-256, and candidate tag/peeled SHA.
Upload both the local ZIP and preliminary record as separate assets of that same draft Release
using `gh release upload`; use an explicitly authorized release operator for this
external write. Record Release/asset IDs and digest; do not replace an asset silently.
The transfer job downloads the draft asset and preliminary bundle record, verifies their
digests against the explicit dispatch inputs **before extraction/use**, and uses that record
as the identity reference; it never requires the final receipt. Use a dedicated transfer job
with the repository-scoped `contents: write` access needed for draft assets, and no native-code
execution. Verify this access contract during implementation. Pass the verified ZIP/record to
a separate test job through a retained workflow artifact. The native test job has only
`contents: read`, receives no transfer token, uses checkout without persisted credentials,
and checks both digests again before extraction/use. This separation avoids granting release
write access to bundle execution. A workflow artifact may retain evidence after
the job, but is not the local-to-runner upload mechanism. Record the concrete
runner/provider, architecture and full `sw_vers` output in the readiness checklist. The job
asserts the OS major/minor exactly equals the declared minimum (26.2 if that remains the claim)
before exercising packaged Metal kernels. A generic `macos-26` label alone is insufficient.

The draft Release must never be published, including after Central succeeds; it is temporary
candidate transport, not another public distribution channel. Retain it until final evidence
is archived, then delete it within 30 days of publication or candidate abandonment. Preserve
tag/asset IDs, preliminary record and run/result digests in the release evidence; delete the
draft/assets without deleting the immutable candidate tag. Record cleanup date/owner.

For a self-hosted/rented runner apply the existing self-hosted rules: dedicated non-privileged
user with no signing/release/SSH credentials, per-job temporary `GRADLE_USER_HOME`, clean
temporary consumer/native caches and `workflow_dispatch` only, never fork/PR triggers.
Require real Apple Silicon hardware for the minimum-host Metal gate. Record chip/GPU model
and physical-versus-VM status; a VM's paravirtualized GPU result may be supplemental evidence
but cannot close this gate. Do not assume an M5 Max can boot an older OS than its supported
minimum. Release notes name the tested chips and OS versions and make no all-GPU-family claim.

Use this fallback order: first secure and name an exact-26.2 self-hosted or rented ARM64 host
for that job; if unavailable, obtain a reviewed minimum-OS change to an actually available
and tested runner version and update deployment/docs consistently. Check availability and
decide this within WP0, before finalizing the minimum. A moving hosted image label is not a
promise of 26.2. Do not invent an available host or defer resource discovery to WP3.
Until a concrete host and transfer mechanism are recorded, WP0's readiness gate is open;
the release is blocked on resource availability, not assumed to have a binary defect.
Check current official Central Portal per-file/bundle limits and deployment accounting before
upload, record dated source links and compare the actual compressed ZIP/jar sizes with those
limits. Do not assume that a rejected upload consumes a slot or that the present 77.8 MB jar
fits a limit without verification. Oversize bundles need a reviewed packaging resolution.

**Gate:** every prerequisite has passing evidence or an existing explicit dated acceptance
with its scope preserved; the tuple has reviewed provisional per-module source decisions and
an explicit post-plugin-bump revalidation dependency. An unresolved
publication/legal prerequisite blocks publication. This plan grants no new waiver.

### WP1 — Manifest and smoke isolation

Implement sections 3–4 with parser/preflight and real resolution regressions. Preserve both
CI profiles and explicit historical 8.1 Central selection. Implement 8.4 pure-subset release
selection and bundle-repository input. Update smoke documentation and
wire the portable regression checks into the Linux Java CI job. Keep the macOS full native
smoke and its required-suite execution assertion. Read the local platform-testing instructions
before any Linux/Windows-specific execution; native release evidence requires macOS ARM64.

**Gate:** regressions pass, invalid preflights are side-effect-free, both CI profiles pass,
and repository routing is proved for POM and Gradle metadata.

### WP2 — Combined-release guard and runbook

Implement section 5; test exact selected-set and bundle exclusion behavior without uploading.
First complete the external nexus-release-plugin change/release, catalog pin bump and 8.1
compatibility checks specified in section 5; track that upstream PR/release as a WP2 dependency.
Rerun the pure-Java artifact comparison after the bump. Bring any changed reuse decision back
through WP0 tuple review before finalizing the manifest or proceeding to WP3.
Fix bootstrap deployment-target/path mapping, rebuild cleanly and add staged/jar/bundle
compatibility, path, digest and license checks. Update `tools/release-all/preflight.sh` to
require a Java 25 toolchain, macOS ARM64 and a complete validated staged native directory,
with `native-pin.properties` matching bootstrap; distinguish the Gradle launcher requirement
from the toolchain actually executing native checks. Regress wrong-platform/JDK, absent/partial
runtime and mismatched pins, including the combined-publish unstaged guard.
Replace stale pure-Java-only comments in `releaseAll.sh`, preflight and the README (including
the claim that models is excluded), plus root `build.gradle`'s seven-module comment. Update
`README.md` and native compatibility claims to the validated minimum OS.
Update `tools/release-all/README.md`, `AGENTS.md` release guidance and the roadmap's older
per-module release wording to describe the combined 8.4 flow. Preserve the nine identical
per-module scripts. Draft `req/phase8-4-release-notes.md` and the step-by-step release checklist.
Update every historical 8.1 command in `req/phase8-1-release-checklist.md`, `AGENTS.md` and
the 8.1 release docs to use `run.sh central --profile pure-java --release 8.1`. Search for
other unqualified historical commands, update the tuple header, and regress selection so a
documentation example cannot silently check the 8.4 tuple instead.
The runbook explicitly forbids all per-module `release.sh` invocations for this tuple, since
they bypass the combined deployment and spend separate deployment capacity.

**Gate:** selection/bundle guards are reviewable, reused coordinates cannot be uploaded,
and the runbook includes failure/resume handling and evidence locations.

### WP3 — Cut and verify the release candidate

On a feature branch, set approved release versions, restore reused versions, update smoke CI
defaults and finalize manifest/changelogs. Open a PR and wait for human review and explicit
merge approval under repository policy. Anchor an 8.4 candidate tag at the reviewed main merge
SHA and perform the release from a clean detached checkout of that tag. Record SHA, tag and
origin branch; never move a candidate tag. Additional main merges do not enter the release.
Use candidate tag names `jmlx-phase8.4-rc.N` with a positive integer `N`, monotonically
increased for each candidate. This namespace is distinct from module release tags such as
`jmlx-ffi-v0.5.0`; record the annotated tag's object ID and peeled commit SHA in evidence.
If a new candidate is needed, use a new tag/SHA and rerun verification. Document this tagged
release procedure in the roadmap/runbook in place of an implicit moving-main release window.

Run root `./gradlew check`, separate `./gradlew -p buildSrc check`, smoke selftests and the new
resolution regressions. Root verification must include both native precision modes, worker
probe, extraction fallback and loader guard. Confirm required native suites executed rather
than skipped. Retain existing CI oracle/provenance checks; do not regenerate fixtures to pass.
If jinja is newly released, complete its separate
[release checklist](../../jmlx-jinja/req/release-checklist.md), including clean-commit
`releaseVerification`, the exact Node pin, archive comparison and dependency-update review;
use combined publication in place of its individual upload step.
Module checks use checkout project dependencies; they do not test reused Central bytes.
The mixed published-graph smoke is the required complementary evidence for that known limit.
Check staged and packaged minos/path/licenses, record the toolchain and native per-file hashes,
and test this same packaged runtime on the declared minimum macOS host.

From that same clean SHA run:

```sh
./tools/release-smoke/run.sh candidate --profile all
./tools/release-smoke/run.sh candidate --profile pure-java
./releaseAll.sh --dry-run
./releaseAll.sh --bundle-only
```

The implemented `--bundle-only` path uses task-level `--rerun` for required tests,
`--no-build-cache` and cleared required result directories as specified in section 5; include
the exact command/task execution policy in evidence. Write the preliminary bundle record
immediately after successful bundle creation, before transfer or minimum-host execution.
After bundle creation, validate this invocation's required native JUnit suites and unpack its
ZIP into a disposable read-only Maven repository. Run both candidate profiles again using the
new bundle input mode; run the pure profile on Java 21/macOS and Java 21/Linux against these
same bundle bytes. Linux verification runs locally in the existing Ubuntu ARM64 `ubuntu`
container through `linux-exec`, not in CI. Expose the ZIP and preliminary record from ignored
checkout evidence paths through the `/projects` bind mount. Pass both expected SHA-256 values
from the Mac's preliminary-record generation output and verify them inside Linux before
extraction/use. Create a real full Git checkout in Linux-only scratch space, for example
`git clone --no-local --branch jmlx-phase8.4-rc.N /projects/jmlx <linux-scratch>`, then assert
`git rev-parse HEAD` equals the preliminary record's peeled SHA and verify the tag object ID.
Do not copy only the smoke directory: the runner needs Git metadata, root `gradlew` and
`gradle/wrapper/gradle-wrapper.properties`. This checkout keeps Linux outputs separate from
macOS project state. Use a fresh Linux `GRADLE_USER_HOME` from the first wrapper invocation;
download the pinned wrapper Gradle distribution into that home, allowing the required network
access, and use it for independent consumer execution. Never build producer jars. Follow the
local Linux testing
instructions and record the actual container image ID, `/etc/os-release`, architecture/kernel,
Java 21 vendor/full version, command, exit status and report digests in the final receipt.
Do not treat Ubuntu ARM64 container results as Linux x86_64 or general host coverage.
Run the physical minimum-host job using the preliminary record and collect its run ID,
OS/hardware identity and result digests for the final receipt.
Run explicit historical `--release 8.1` Central smoke if retaining that regression. Generate
the final verified-bundle receipt only after all exact-bundle gates pass, linking it to the
preliminary record and remote test results. A preliminary record alone never authorizes upload.

Archive the version audit, manifest/hash, generated POMs/module metadata, resolved-source
reports, tests/CI URLs, native pins and hashes, minos/path/license reports, toolchain,
required-suite assertion and verified-bundle receipt/hash. `--bundle-only`
needs signing credentials but performs no upload. Changes to source, versions, manifest or
publication metadata invalidate affected evidence; rerun before publication.

**Gate:** full mixed-source candidate smoke passes against actual reused Central artifacts,
the selected pure subset passes Java 21 public-API smoke on macOS/Linux, signed bundle
contains exactly new entries, minimum-host compatibility is proved, native release-build
tests executed, and every report is bound to the candidate tag/SHA and actual bundle digest.

### WP4 — Authorized publication and Central verification

Only after the concrete candidate, reports and bundle are available for review, obtain explicit
authorization to publish that digest using AUTOMATIC publication. From the clean candidate tag
run `./releaseAll.sh --publish-verified <receipt>` after implementing WP2's verified-upload
path. Reassert recorded candidate SHA, manifest, staged-native and bundle hashes, test evidence,
signatures and current Central availability. Upload the verified ZIP without rebuilding it.
Preserve deployment ID, manifest and bundle/deployment receipts. Any mismatch blocks upload
and requires a new candidate verification; a freshly generated plan cannot bless a later SHA.

If upload succeeded but polling failed, inspect the journal/Portal state and use
`./releaseAll.sh --resume <deployment-id>`; do not spend another deployment on an unverified
retry. Never overwrite published coordinates. A defective published artifact needs a reviewed
new-version recovery tuple and repeat verification, as in 8.1.

Run `./tools/release-smoke/run.sh central --profile all` with a fresh consumer home and native
cache after availability. Preserve the source manifest's candidate assignments for the record;
Central mode deliberately resolves every entry from Central. Run the 8.4 pure-Java Central
profile on Java 21/macOS and the same local Ubuntu ARM64 container too, recording its current
environment identity and results. Compare downloaded new artifacts with the
submitted bundle digests and recheck packaged binary metadata, paths and notices. A Portal
success or POM/JAR HEAD response alone does not close this gate.

**Gate:** all nine exact coordinates and their metadata/documentation artifacts resolve and
pass public-interface smoke from Central; final release notes record SHA, deployment, checks,
compatibility, native pins and the bounded 8.2 performance claims.

### WP5 — Close out Phase 8

Only after WP4, open the development-bump PR. Proposed next native development versions are
`0.1.1-SNAPSHOT` for native/models/adapters and `0.5.1-SNAPSHOT` for ffi/core. Newly released
pure-Java modules advance one patch to SNAPSHOT; reused ones return to their pre-cut development
versions. Confirm the exact choices in the release checklist. Update CI smoke defaults in the
same PR; retain the committed 8.4 manifest and 8.1 tuple so Central checks survive these bumps.

Finalize the audit/checklist/release notes, record required release tags under the existing
tagging convention, and update roadmap/report status after the corresponding evidence exists.
Every newly published module tag targets the same peeled commit as the successful
`jmlx-phase8.4-rc.N` candidate tag; record the module-tag → candidate-tag → SHA mapping in
release notes. Preserve existing tags for reused modules and reference their original release
SHAs instead of retagging them onto 8.4. Never move a candidate or module release tag.
PR review and explicit human merge approval still apply. After Phase 8's publication,
verification and development-bump gates are complete, [Phase 9.0](phase9-0-plan.md) establishes
the runtime prerequisite for [Phase 9.1](phase9-1-plan.md), the next feature milestone.

## 7. Completion record

The checklist must link each work package to its implementation/review PR, candidate SHA,
commands and report/CI evidence. Initial state: WP0–WP5 pending; no tuple audit, candidate
verification, signing run or deployment is claimed by this plan. Writing the plan completes
planning only, not the first native release.
