# Phase 8.4 Portal capacity check

Reviewed 2026-11-16 at PR #101 merge `102e03ea43e508042ec4d43a61802b448a525267`.
Revised 2026-11-17 (review rounds 1 and 2), 2026-11-23 (RC3 usage), and
2026-12-05 (Sonatype approval, current snapshot and revised snapshot-evidence gate criteria).
Status: RC3 published and verified from Central on 2026-12-05. See the
[publication report](phase8-4-publication-report.md). The snapshot assessments below
retain their preparation-time scope and pre-publication requirements.
The owner's Usage Center text identifies Alipsa and increased limits for se.alipsa.
On 2026-12-05 the owner supplied Sonatype ticket #131533 approving an OSS exemption and
monthly limits of 34 releases, 250 MB and 1,000 files for `se.alipsa`. This removes the
previous size blocker. The owner-supplied current-month Usage Center snapshot below
confirms capacity for the exact retained RC3 bundle. Publication consent is recorded in
[the separate decision][publication-decision]; upload awaits the final acceptance gates.
RC2 measurements remain historical. This procedure does not authorize publication.

## Current official sources

The [upload documentation](https://central.sonatype.org/publish/publish-portal-upload/)
allows a ZIP up to 1 GB containing multiple components. Our existing bundle verifier caps
the actual ZIP at 1,000,000,000 bytes. No separate per-file cap was established from this page.

The [publishing limits](https://central.sonatype.org/publish/maven-central-publishing-limits/)
track monthly organization-wide file count, release size and release count. Current thresholds
come from the account, rather than a universal ten-deployment allowance. The public percentile
table is context, not proof of this account's entitlement. The policy also distinguishes
community publishing from commercial-nature artifacts; the latter require Publisher Pro
from 2026-10-01 independently of volume. Confirm the applicable account status before release.

The [Usage Center documentation](https://central.sonatype.org/publish/publish-portal-usage-center/)
defines size as published-file bytes, files individually, and release events as distinct
publish operations. Select the organization containing `se.alipsa` at
[Publishing → Usage Center](https://central.sonatype.com/publishing/usage).
Retain non-secret current usage and limits for all three metrics and the selected
organization/namespace scope. Record the observation date/time when supplied and the
recording date/time separately. Owner-supplied text explicitly describing current-month
usage may support a snapshot-based capacity finding when only its recording date is known;
label the missing observation time and any inferred calendar month. This does not establish
freshness at upload time. Refresh usage and limits immediately before publishing.

Record the displayed classification/plan, override grant/expiry details and grace/enforcement
banner when supplied. Explicitly label missing fields as unknown. For projects covered by
an OSS support approval, the support response plus a displayed Open source classification
and applied limits suffice for this capacity gate without inferring a subscription plan.
An unstated expiry or omitted banner is not proof of no expiry or enforcement. These unknowns
may remain recorded when the candidate fits every evaluated limit interpretation without
relying on a grace period; retain any displayed conditions in the pre-publication refresh.
A supplied expired override, active restriction or conflicting limit must be resolved first.
These are local evidence criteria, not a change to Sonatype's requirements.

The limits page states that exceeding a threshold starts a 30-day grace period that resets
"after 2 consecutive months of being below limits". Read any grace/enforcement banner with
its snapshot; this procedure does not rely on grace to justify an over-limit upload.
Account for other releases in the same month and refresh immediately before publishing.

## Measure the signed candidate

After the runbook's preliminary-record and bundle validation succeeds, run this from the
repository root of the candidate checkout, passing the runbook's preliminary record
(`build/releaseAll/preliminary-<invocation>.json`). It reads the ZIP without extracting it
and writes only local evidence. The script asserts the bundle digest matches the preliminary
record; a stale or rebuilt bundle fails before anything is measured, and the eventual final
receipt repeats the comparison.

```sh
RECORD='build/releaseAll/preliminary-<invocation>.json'   # set to the runbook's record
python3 - "$RECORD" <<'PY'
import hashlib
import json
import sys
import zipfile
from pathlib import Path

bundle = Path("build/releaseAll/jmlx-mega-bundle.zip")
record = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
digest = hashlib.sha256()
with bundle.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
if record.get("bundleSha256") != digest.hexdigest():
    raise SystemExit("bundle digest differs from the preliminary record")
with zipfile.ZipFile(bundle) as archive:
    if archive.testzip() is not None:
        raise SystemExit("bundle ZIP failed CRC verification")
    files = [entry for entry in archive.infolist() if not entry.is_dir()]
    if not files or len({entry.filename for entry in files}) != len(files):
        raise SystemExit("expected non-empty bundle without duplicate files")
    report = {
        "bundleSha256": digest.hexdigest(),
        "bundleBytes": bundle.stat().st_size,
        "withinConservativeUploadLimit": bundle.stat().st_size <= 1_000_000_000,
        "zipFileCount": len(files),
        "zipEntryBytes": sum(entry.file_size for entry in files),
        "files": [{"name": entry.filename, "bytes": entry.file_size}
                  for entry in sorted(files, key=lambda entry: entry.filename)],
    }
Path("build/releaseAll/portal-bundle-measurement.json").write_text(
    json.dumps(report, indent=2) + "\n", encoding="utf-8")
if not report["withinConservativeUploadLimit"]:
    raise SystemExit("bundle exceeds conservative Portal upload limit")
PY
```

`zipEntryBytes` reports the sizes recorded in the ZIP directory for the files inside the
upload ZIP, including already-compressed JARs; it does not expand the JARs' native payloads,
and the script's `testzip` verifies the archive's recorded CRCs before either number is
trusted. `zipFileCount` includes the `.asc`, `.md5` and `.sha1` sidecars the pinned
nexus-release-plugin generates, and Sonatype's publishing-limits FAQ (its "Why does file
count include signatures, checksums, source jars, javadocs, and related files?" entry)
states these files "are already reflected in the usage data the thresholds are based on" —
they are not optional. The plugin's `BundleTask` computes MD5 and SHA-1 for every artifact
and its `BundleValidator` checks `.asc`, `.md5` and `.sha1` entries; the 8.1 combined bundle
(nexus-release-plugin 2.5.1; its coordinates are published on Central and its composition is
recorded in `req/phase8-1-release-notes.md`) carries exactly 30 files per coordinate — five
artifacts and five signatures, each with a `.md5` and a `.sha1`, including checksums of the
`.asc` files themselves. Expect 270 files for the proposed nine-module tuple and confirm the
exact figure from the 2.6.0 measurement. These are local inventory measurements, not
authenticated Portal usage.

Compare the inventory with remaining monthly capacity for the selected scope. The combined
flow submits one deployment. Prefer confirmed release-event accounting. If it is unavailable,
record both per-deployment and per-component projections and require both to fit the limit;
do not present either interpretation as verified. Likewise, an unknown size-unit convention
is acceptable only when both decimal MB and binary MiB comparisons fit. These conservative
comparisons replace confirmed accounting for this snapshot-based capacity gate; they do not
claim how Portal will count the upload. The cited pages do not establish rejected-upload
accounting; obtain clarification if retries affect available capacity.

Retain the snapshot, measurement, candidate SHA/digest, accounting comparisons and evidence
limits outside `build/` before running `clean`. Close the checklist gate only when the exact
signed bundle fits the supplied account evidence under these criteria. This is a capacity
finding against a recorded snapshot, not an upload authorization or capacity reservation.
The immediate pre-publication refresh remains required even after the checklist gate passes.

## RC3 measurement (2026-11-23)

The [RC3 review](phase8-4-rc3-final-review.md) records the unchanged signed ZIP and
revalidated final receipt. Its retained inventory measures 106,730,869 ZIP bytes,
270 files and 107,448,758 entry bytes. Digest/CRC checks, filename uniqueness and the
conservative upload-size check pass. The owner supplied the following namespace usage
on 2026-11-23; the [CSV](plans/evidence/rc3-final-review-2026-11-23/portal-namespace-usage.csv)
and [structured status](plans/evidence/rc3-final-review-2026-11-23/portal-capacity-status.json)
retain it separately from the candidate inventory:

| Namespace | Displayed release size | File count | Release count |
| --- | --- | --- | --- |
| se.alipsa | 5.45 MB | 222 | 8 |

With no intervening releases, the planned combined deployment would bring this namespace
to 492 files and an expected 9 release events. Published-file size would add 107,448,758
bytes to the displayed 5.45 MB. The display may be rounded and its byte-unit convention
was not supplied, so this is not an exact byte total. The snapshot's observation time and
billing month were not supplied; the status records only when the row was retained.
The owner then supplied the [Usage Center text][usage-center-text]
for organization **Alipsa**, explicitly labeled current-month activity:

| Scope | Size used / limit | Files used / limit | Release events used / limit |
| --- | --- | --- | --- |
| Alipsa overview | 0 B / 80 MB | 0 / 1,000 | 0 / 7 |
| se.alipsa (Increased) | 5.45 MB / 100 MB | 222 / 1,000 | 8 / 20 |

The [Usage Center documentation](https://central.sonatype.org/publish/publish-portal-usage-center/),
rechecked 2026-11-23, explains that namespaces with their own increased limits are
assessed separately and excluded from organization aggregate usage and limits. The
namespace row matches the earlier CSV; the zero organization overview does not replace
its usage or its increased allowance. Relative popularity (60.14, last three months) is
informational and does not affect this assessment.

**Historical assessment against the former 100 MB allowance.** RC3's 107,448,758 published-file
bytes alone exceed 100,000,000 bytes by 7,448,758 bytes, or even 100 MiB (104,857,600 bytes) by
2,591,158 bytes, before adding the existing displayed 5.45 MB. File and expected event counts
would be 492 / 1,000 and 9 / 20, respectively. Exact current byte usage and the size display's
unit convention remain unknown; neither changes the size conclusion. At this snapshot the
account-capacity gate remained blocked; no upload was attempted. This is not a finding that the
Portal has rejected an upload: the actual grace/enforcement state is not supplied.

The November assessment called for sufficient increased release-size allowance or an applicable
exemption for `se.alipsa`, with retained scope, grant/expiry and enforcement details.
Sonatype's [publishing-limits procedure][publishing-limits]
directs publishers expecting an over-limit release to contact Central Support in advance
and allows requests for increased limits or exemptions. A request should identify Alipsa,
`se.alipsa`, jmlx's Apple Silicon native-runtime packaging, the exact 107,448,758-byte
nine-module candidate, current displayed usage, and the need to accommodate that inventory.
The November snapshot did not confirm plan/account classification. Click the Increased badge
for grant/expiry details and retain any grace/enforcement banner. Refresh usage immediately
before publishing; a replacement bundle must be measured against its own digest.

## Sonatype approval (recorded 2026-12-05)

The owner supplied the solved-ticket response for **#131533**. Sonatype confirms the
submitted projects qualify for an OSS exemption and says it has applied enhanced monthly
limits for **se.alipsa: 34 releases, 250 MB, 1,000 files**. The
[retained response](plans/evidence/rc3-final-review-2026-11-23/sonatype-131533-response.txt)
records the supplied wording; the original message timestamp was not supplied. No expiry
is stated. The limits reflect historical publishing activity and normal release patterns;
Sonatype invites another review if those patterns change and requires no further action
on this request.

The unchanged RC3 inventory fits the approved allowance. With November's historical
usage, the projection would be approximately 112.9 MB, 492 files and 9 release events,
within all three approved limits. The 9 events assume one event per combined deployment;
if counted per component, the projection is 17 events, still within 34 (and the former 20).
Actual release-event accounting remains unverified. Both size-unit interpretations fit.
This supersedes the earlier finding that the 100 MB allowance was insufficient and
confirms OSS eligibility for the submitted projects. This assessment rests on the supplied
support response alone at that stage. The later Usage Center snapshot below supplies
applied limits and the Open source namespace classification.

## Current-month Usage Center confirmation (2026-12-05)

The owner supplied [current Usage Center text][current-usage]. It identifies Alipsa and
`se.alipsa` with an **Increased** badge and **Open source** classification. The namespace
shows **0 B / 250 MB, 0 / 1,000 files, and 0 / 34 release events** for the current month.
December 2026 is inferred from the conversation date; no explicit Portal calendar label
or observation timestamp was supplied. This is owner-supplied text, not an authenticated
agent query. The recording time is retained separately from the unknown observation time.

Against this snapshot, the exact RC3 bundle would use **107,448,758 published-file bytes,
270 files, and 1 event if counted per deployment or 9 if per component**. Both event
interpretations fit 34. Size fits either decimal MB or binary MiB: remaining headroom is
142,551,242 or 154,695,242 bytes respectively. The separate Alipsa overview still shows
80 MB / 1,000 files / 7 releases; its limits do not replace the increased namespace limits.

**The capacity gate passes for the retained RC3 bundle against this supplied snapshot.**
The namespace's Open source label and support's OSS exemption address classification;
a billing/subscription plan is not inferred. No warning banner appears in the supplied
text. Badge grant/expiry details and actual enforcement state remain unknown; no expiry
is stated in the support response. Refresh usage, limits and any displayed conditions
immediately before publication. This snapshot reserves no capacity and authorizes no upload.
Publication consent is recorded in [the separate decision][publication-decision]. Packet
review/merge and separate authorization of the final acceptance digest remain required.

## RC2 measurement (2026-11-22)

The [RC2 review](phase8-4-rc2-final-review.md) identifies the historically verified signed ZIP
and receipt. Missing candidate checkout/producer inputs now block receipt revalidation,
acceptance and publication. The inventory below remains evidence for the retained RC2 ZIP;
any replacement bundle requires a new measurement and capacity assessment against its digest.
Its [retained inventory](plans/evidence/rc2-final-review-2026-11-22/portal-bundle-measurement.json)
records 106,730,874 compressed bytes, 270 files and 107,448,768 bytes inside the upload ZIP.
The digest matches the preliminary record, ZIP CRCs pass and filenames are unique. The
measurement passes the existing conservative upload cap; it is not a capacity verdict.

The three official sources above were rechecked on 2026-11-22. They still direct publishers
to the authenticated Usage Center for current organization/scope limits and usage. The
account snapshot, plan/classification confirmation and any adjusted limits or enforcement
conditions remain pending. No account-specific capacity verdict or publication authorization
has been recorded. Refresh that snapshot immediately before any authorized publication.

[publishing-limits]: https://central.sonatype.org/publish/maven-central-publishing-limits/
[usage-center-text]: plans/evidence/rc3-final-review-2026-11-23/portal-usage-center.txt
[current-usage]: plans/evidence/rc3-final-review-2026-11-23/portal-usage-center-2026-12-05.txt
[publication-decision]: plans/evidence/rc3-final-review-2026-11-23/publication-authorization.json
