
# Session 1 operator record — 2026-12-14T12:01:48.173849+00:00

Authorized scope: baseline session 1, precision 1, acceptance, eight cells / 96 workers. Sessions 2–4 require explicit owner direction. Frozen sources, spec and existing evidence are read-only.

Phase A: capture HEAD 781cc64124c7e58f201ab0244ea551b36aa0b595; git status --porcelain empty; protocol.py: VERIFIED preparatory input copies; runtime and models not verified. Ledger: 0 reserved entries; 0 baseline entries; baseline allowance 172800 seconds untouched. Output directory absent.

Inherited matching environment: JAVA_HOME=/Users/per/.sdkman/candidates/java/current. Will remove JAVA_HOME for launcher; MLX_DISABLE_COMPILE absent.

Host process inspection exit 1: no matching launcher; stderr=''.

Host memory precheck at 2026-12-14T12:01:48.173849+00:00 (final gate will be read again immediately before launch):
```text
The system has 137438953472 (8388608 pages with a page size of 16384).
System-wide memory free percentage: 96%
```

Final launch gate at 2026-12-14T12:02:23.951587+00:00: 96%. All identity/clean-tree, no-launcher, no-reservation, free-output and environment checks revalidated; matching inherited environment empty.
```text
The system has 137438953472 (8388608 pages with a page size of 16384).
System-wide memory free percentage: 96%
```

Launcher PID: 2568; launch UTC: 2026-12-14T12:02:23.969720+00:00

2026-12-14T12:03:11.066705+00:00 Operator monitor attached; reviews all available host-before/after memory observations every 30 seconds, with a live reading and archive note at each completed cell boundary and at session end. Frozen artifacts remain untouched.

2026-12-14T12:03:11.068259+00:00 First worker host-before confirmation: observed Unix 1797249744.0258281; The system has 137438953472 (8388608 pages with a page size of 16384).
System-wide memory free percentage: 96%

2026-12-14T12:05:41.105418+00:00 Cell boundary/end review 1/8, completed cell=qwen3-0.6b/32; readings=25; worst=96%; below40=[]; live=96%.

2026-12-14T12:09:41.211489+00:00 Cell boundary/end review 2/8, completed cell=qwen3-0.6b/512; readings=49; worst=93%; below40=[]; live=76%.

2026-12-14T12:14:11.359398+00:00 Cell boundary/end review 3/8, completed cell=qwen3-0.6b/2048; readings=73; worst=80%; below40=[]; live=93%.

2026-12-14T12:18:11.510915+00:00 Cell boundary/end review 4/8, completed cell=tinymistral-6x248m/32; readings=97; worst=80%; below40=[]; live=90%.

2026-12-14T12:22:11.686248+00:00 Cell boundary/end review 5/8, completed cell=tinymistral-6x248m/512; readings=121; worst=80%; below40=[]; live=83%.

2026-12-14T12:27:41.962265+00:00 Cell boundary/end review 6/8, completed cell=tinymistral-6x248m/2048; readings=145; worst=80%; below40=[]; live=90%.

2026-12-14T12:35:42.369564+00:00 Cell boundary/end review 7/8, completed cell=qwen3-8b-4bit/32; readings=169; worst=80%; below40=[]; live=84%.

Launcher exit code: 0; observed UTC: 2026-12-14T12:45:28.883305+00:00

2026-12-14T12:45:42.956346+00:00 Cell boundary/end review 8/8, completed cell=qwen3-8b-4bit/512; readings=192; worst=80%; below40=[]; live=96%.

2026-12-14T12:45:42.956499+00:00 Monitor final observation: status=transport-complete; qualification=pending; completed=96/96; elapsed_seconds=2584.852605875; boundary reviews=8/8; readings=192; worst=80%; below40=[].

## Finalized — 2026-12-14T12:46:44.474997+00:00

Session 1 complete: launcher exit 0; 96/96 workers transport-complete; qualification remains **pending** and requires a separate dated owner acceptance. Purpose acceptance; precision 1; exactly eight in-scope cells.

Launch gate: 96% at 2026-12-14T12:02:23.951587+00:00; first host-before confirmation 96%. All seven cell boundaries plus end reviewed and recorded above. Final audit: 192 host-before/host-after memory readings, minimum 80%, none below 40%; final live reading 96%. No breach and no signals sent.

Report elapsed_seconds: 2584.852605875; ledger charged_seconds: 2584.853698166; difference: 0.001092291000 seconds. The initial operator exact-equality assertion failed; inspected frozen launcher.py and budget.py read-only: launcher samples elapsed before report publication and Budget.finish samples its own timer after publication. Both original values are preserved; no artifact was changed to force equality.

Ledger: one finished baseline entry 16c5e9c76cc24781bd3f51b5a2575d99; zero open reservations. Report and ledger history heads agree: `1cece7de2bb157519e90b1e381b99ae91a3dd32cbc67472d6a1a1a75ec63bf4e`. Baseline remaining: 170215.146301834 seconds.

Summary: `/Users/per/jmlx-evidence-archive/phase9-1/summary-baseline-session1-precision1.json`. summarize.py session exited 0; summarize.py verify exited 0: VERIFIED unqualified session summary and exact evidence file set. Acceptance scope confirmed: eight cells.

Capture checkout remains clean at frozen HEAD; inherited launcher environment filter is empty. Frozen tools, spec and existing evidence were not edited; ledger was written only by launcher.

Stopped after session 1. Repeatability pair requires session 2 and is not computed. Sessions 2–4 and any further launch require explicit owner direction.
