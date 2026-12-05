# Phase 8.4 Central publication — 2026-12-05

The complete nine-module tuple is published on Maven Central. The credentialed release
client recorded deployment `6097c4ce-6995-4764-8cdf-59470e13addc` as `AVAILABLE` after
Portal publication and repository availability checks. All 45 publication artifacts and
45 signatures downloaded directly from `repo.maven.apache.org` match the authorized ZIP.
Checksum sidecars were excluded from this download comparison. Full native/adapter macOS
and pure-Java macOS/Ubuntu ARM64 fresh-cache consumers all passed.

## Exact accepted candidate

- Source: `jmlx-phase8.4-rc.3` at `33fd8d36aa7468a51f3e6ecc57bb581bf83731d6`.
- Reviewed packet: PR #125 merge `23fef2f304a95d44d35e07f84cea7168ff8e57c5`.
- Review manifest SHA-256:
  `a7b6b646e13d198f8512a92776005da8991d2f672f81c90b9fa27c72f03c4f05`.
- Signed ZIP SHA-256:
  `139bff18f638136a34a1e61de942322a1d5523a821deca8b282b05b9ca3a500c`.
- Verified receipt SHA-256:
  `db666ab8141dc08ca24e2e6384e0f714162d0acff9f6d12caaf4ce9b104120b6`.
- Owner-authorized acceptance SHA-256:
  `e84bb5146688ca049cad6bc1f0ea20618cd05c5b608f875410be1209cfb194b7`.

The owner explicitly approved the first-person publication statement and later authorized
this exact acceptance digest while reconfirming zero namespace usage. The same "yes"
answered both parts of the prompt; no separate capacity-only confirmation is asserted.
Receipt and acceptance validation passed before upload. The completion manifest retains the
actual upload wrapper arguments, JDK selections and log-capture settings with normalized
local roots. That invocation is an operator record from execution history; it is not a
command line printed by Gradle. The saved 106,730,869-byte ZIP contains 270 files totaling
107,448,758 published-file bytes. No artifacts were rebuilt or resigned during publication.
The original candidate, receipt inputs, accepted record, logs and downloaded artifacts
remain in durable local release storage. The native license decisions and provenance
limitations in the accepted RC3 packet remain unchanged.

## Published coordinates and development versions

| Module (`se.alipsa`) | Central version | Next development version |
| --- | --- | --- |
| `jmlx-jinja` | `0.6.2` | `0.6.3-SNAPSHOT` |
| `jmlx-tokenizer` | `0.1.2` | `0.1.3-SNAPSHOT` |
| `jmlx-vision` | `0.1.2` | `0.1.3-SNAPSHOT` |
| `jmlx-native-macos-arm64` | `0.1.0` | `0.1.1-SNAPSHOT` |
| `jmlx-ffi` | `0.5.0` | `0.5.1-SNAPSHOT` |
| `jmlx-core` | `0.5.0` | `0.5.1-SNAPSHOT` |
| `jmlx-models` | `0.1.0` | `0.1.1-SNAPSHOT` |
| `jmlx-spring-ai` | `0.1.0` | `0.1.1-SNAPSHOT` |
| `jmlx-langchain4j` | `0.1.0` | `0.1.1-SNAPSHOT` |

Each annotated `<module>-v<Central version>` tag points to the immutable RC3 source commit;
remote tag objects and peeled commits were checked after push. The frozen
`tools/release-smoke/released-8.4.json` stays unchanged. Producer/CI defaults return to the
next snapshots in the follow-up PR; its merge is separate from completed publication.
Version-cut dates remain 2026-11-23; publication occurred on 2026-12-05.

## Independent Central consumers

Each command used a fresh Gradle home, disabled the build cache, and resolved published
coordinates from Central. macOS full used Java 25; the other two used measured Java 21.
The pure runs used separate scratch checkouts to avoid shared consumer-state races.

| Platform | Command | Result |
| --- | --- | --- |
| macOS ARM64 | `bash tools/release-smoke/run.sh central --profile all` | passed |
| macOS ARM64 | `bash tools/release-smoke/run.sh central --profile pure-java` | passed |
| Ubuntu ARM64 | `linux-exec` running the pure-Java command above | passed |

The full consumer verified all nine coordinates, POM/module-metadata agreement, native
payload/license notices, source/Javadoc artifacts, packaged extraction and seeded generation,
plus adapter chat, streaming, embeddings, cancellation, virtual threads and close. Both
pure consumers verified the exact three-module graph, Java 21 API behavior, notices and
JPMS names. Measured consumer JVM XML and logs are retained with original-byte provenance.
No Linux native-runtime support or Linux x86_64 coverage is claimed.

## Transport cleanup and evidence

Temporary draft GitHub Release `455573517` was never published. Both assets were downloaded
again into durable storage and checked against the exact ZIP/preliminary digests before
the draft and its assets were deleted. A subsequent Release API call returned 404; the
immutable candidate tag and all nine module tags remain intact.

The [completion manifest][manifest] pins this report and every retained evidence file.
Root `check` verifies the inventory and the checklist's manifest digest. Copies normalize
local roots/home directories and incidental trailing whitespace where documented; the
accepted record and owner digest authorization retain exact original bytes. Provenance
records pin the durable originals. These are operator records from the credentialed local
workflow, not cryptographically authenticated remote attestations. No published artifact
or accepted packet is modified by this follow-up PR.

[manifest]: plans/evidence/central-publication-2026-12-05/publication.json
