
2026-12-14T17:04:47.582128+00:00 Dated owner authorization: "yes rerun to verify" after review identified competing omlx-server activity during original TF32=1 session 2. Exactly one rerun of session=2 precision=1 authorized. Original evidence and thresholds preserved; no other sessions authorized. Qualification remains pending.

2026-12-14T17:04:47.619068+00:00 New spec=/Users/per/jmlx-evidence-archive/phase9-1/launch-spec-baseline-session2-precision1-rerun1.json; SHA256=77997027503bac2e31a5a7a30256e4814a559d21e1913a7aea00dc2557a1a854; launcher.prepare passed; plan exactly equals original session-2 precision-1 plan. Only output path differs in spec.

2026-12-14T17:04:47.681969+00:00 Phase A passed: exact HEAD 781cc64124c7e58f201ab0244ea551b36aa0b595; clean tree; VERIFIED preparatory input copies; runtime and models not verified; no matching launcher; zero open reservations; output absent; matching inherited environment empty (JAVA_HOME removed). Baseline entries=4; remaining_seconds=162102.874427043.

2026-12-14T17:04:47.703941+00:00 Quiet-host review: known inference-server rows=[{'pid': 837, 'cpu': 0.1, 'rss_kib': 727632, 'command': 'omlx-server'}]. Conservative operator stop guards: any sampled server CPU >=5% or RSS >=1048576 KiB; these are interference guards, not frozen protocol changes or proof of GPU inactivity.

2026-12-14T17:04:47.704077+00:00 Quiet-host observation interval: 30 seconds; no process will be stopped or reconfigured to free resources.

2026-12-14T17:05:17.798997+00:00 Phase A passed: exact HEAD 781cc64124c7e58f201ab0244ea551b36aa0b595; clean tree; VERIFIED preparatory input copies; runtime and models not verified; no matching launcher; zero open reservations; output absent; matching inherited environment empty (JAVA_HOME removed). Baseline entries=4; remaining_seconds=162102.874427043.

2026-12-14T17:05:17.821544+00:00 Quiet-host review: known inference-server rows=[{'pid': 837, 'cpu': 0.1, 'rss_kib': 727632, 'command': 'omlx-server'}]. Conservative operator stop guards: any sampled server CPU >=5% or RSS >=1048576 KiB; these are interference guards, not frozen protocol changes or proof of GPU inactivity.

2026-12-14T17:05:17.823802+00:00 Final launch gate at 2026-12-14T17:05:17.821682+00:00: 96%.
The system has 137438953472 (8388608 pages with a page size of 16384).
System-wide memory free percentage: 96%

2026-12-14T17:05:17.828178+00:00 Launched rerun via nohup background command; launcher PID=13726; UTC=2026-12-14T17:05:17.828157+00:00; log=/Users/per/jmlx-evidence-archive/phase9-1/launcher-session2-precision1-rerun1-2026-12-14.log.

2026-12-14T17:06:17.918776+00:00 First worker host-before confirmation: Unix=1797267917.893756; The system has 137438953472 (8388608 pages with a page size of 16384).
System-wide memory free percentage: 96%

2026-12-14T17:15:48.776068+00:00 Cell boundary/end review 1/8; cell=qwen3-8b-4bit/512; readings=25; worst=96%; below40=[]; live=92% at 2026-12-14T17:15:48.772676+00:00.

2026-12-14T17:24:19.850491+00:00 Cell boundary/end review 2/8; cell=qwen3-8b-4bit/32; readings=49; worst=95%; below40=[]; live=91% at 2026-12-14T17:24:19.847241+00:00.

2026-12-14T17:29:50.740281+00:00 Cell boundary/end review 3/8; cell=tinymistral-6x248m/2048; readings=75; worst=83%; below40=[]; live=90% at 2026-12-14T17:29:50.737254+00:00.

2026-12-14T17:33:51.475088+00:00 Cell boundary/end review 4/8; cell=tinymistral-6x248m/512; readings=97; worst=83%; below40=[]; live=91% at 2026-12-14T17:33:51.471986+00:00.

2026-12-14T17:38:22.498075+00:00 Cell boundary/end review 5/8; cell=tinymistral-6x248m/32; readings=123; worst=83%; below40=[]; live=76% at 2026-12-14T17:38:22.494741+00:00.

2026-12-14T17:42:53.643517+00:00 Cell boundary/end review 6/8; cell=qwen3-0.6b/2048; readings=145; worst=83%; below40=[]; live=95% at 2026-12-14T17:42:53.640814+00:00.

2026-12-14T17:46:54.777912+00:00 Cell boundary/end review 7/8; cell=qwen3-0.6b/512; readings=171; worst=83%; below40=[]; live=94% at 2026-12-14T17:46:54.774797+00:00.

2026-12-14T17:49:55.736885+00:00 Cell boundary/end review 8/8; cell=qwen3-0.6b/32; readings=192; worst=83%; below40=[]; live=96% at 2026-12-14T17:49:55.734457+00:00.

2026-12-14T17:49:55.737025+00:00 Launcher exit code=0; launcher PID=13726.

2026-12-14T17:49:55.876836+00:00 Quiet-host review: known inference-server rows=[{'pid': 837, 'cpu': 0.1, 'rss_kib': 727712, 'command': 'omlx-server'}]. Conservative operator stop guards: any sampled server CPU >=5% or RSS >=1048576 KiB; these are interference guards, not frozen protocol changes or proof of GPU inactivity.

2026-12-14T17:49:59.016979+00:00 FINAL: exit 0; 96/96 transport-complete; qualification pending; 8/8 boundary/end reviews passed; 192 memory readings; minimum=83%; no serving guard breach. elapsed_seconds=2668.6505776250015; charged_seconds=2668.651679917002; zero open reservations; history_head=4be3ab2b9cbd18a1c34f74fc10036c4a9839092fc0d03316aa4c1f40cbc82662; summary=/Users/per/jmlx-evidence-archive/phase9-1/summary-baseline-session2-precision1-rerun1.json: VERIFIED unqualified session summary and exact evidence file set; separate repeatability pair=/Users/per/jmlx-evidence-archive/phase9-1/repeatability-baseline-precision1-rerun1-2026-12-14.json: VERIFIED unqualified session summary and exact evidence file set. Original contaminated session and pair preserved; no automatic replacement or qualification decision.
