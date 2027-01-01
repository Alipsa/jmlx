# WP5 owner decision and pilot handoff — 2027-01-01

## Decision and authorization

The owner replied "ok go a head" to the readiness package asking for approval
of eight comparison cells, the quiet-host operator handoff, and one
`qwen3-8b-4bit/512` pilot reserving up to eight hours. This records those
approvals. No measurement or reservation was made during preparation.

Comparison scope is the eight qualified WP0 cells:

- `qwen3-0.6b/32`, `/512`, `/2048`;
- `tinymistral-6x248m/32`, `/512`, `/2048`;
- `qwen3-8b-4bit/32`, `/512`.

`qwen3-8b-4bit/2048` is excluded. This supersedes the historical nine-cell
choice after the corrected consequence was explained: its expected cold
timeout could stop session 2 before the other cells run. Whole-cell selection
preserves frozen ordering and labels scope `full_scope: false`; no frozen
protocol, workload, deadline or budget ceiling changes.

The owner adopts the runbook's quiet-host proposals: record the operator's
client identity/locality and inference-server use, shut down the operating
agent before measurement and keep it inactive through session end, keep
OpenCode inactive against this host's omlx server, and document these checks
before launch. Other clients must avoid competing inference on the host. The
post-session CPU/RSS snapshot audit remains required. No server intervention
or model unload is performed by this approval record.

The pilot authorization covers **one** session-1 TF32=1
`qwen3-8b-4bit/512` cell, six B/A/C/AC/P blocks (30 fresh sequential workers),
using the real optimized Java arms and frozen controlled Python arm.
It reserves at most **28,800 s** from `shared_other`. The owner accepts this
allocation, leaving at least the reviewed 25,791.66 s for further shared work
after a full charge if the ledger has not changed. The launcher charges actual
elapsed time. Full sessions and retries require later authorization after
pilot review. No memory threshold or default enablement is approved here.

Append this dated amendment to the operator-local records, preserving history:

- `~/jmlx-evidence-archive/phase9-1/comparison-scope-2026-12-14.md`;
- `~/jmlx-evidence-archive/phase9-1/comparison-quiet-host-enforcement-2026-12-14.md`.

The pilot authorization copy is
`~/jmlx-evidence-archive/phase9-1/comparison-pilot-authorization-2027-01-01.md`.

## Prepared inputs and verification

Reviewed worker implementation: PR #173, merge `6e3869b9`. Optimized paths are
the merged WP2 foundations, [WP3 implementation and correctness/overlap findings](phase9-1-wp3-findings.md)
and WP4 compiled activations (PR #172, `722c9aee`). Defaults remain off.
WP3's diagnostic timing was confounded and showed no strict availability
overlap; it supports no performance claim. This pilot measures feasibility.

The models test classpath was rebuilt with
`./gradlew :jmlx-models:writeDecodePerformanceClasspath`. Read-only
`comparison_launcher.prepare` and `preflight_runtime` passed on clean
`6e3869b9`: 30 workers, six per arm, 22 pinned classpath entries (18 files,
three directory trees, one absent Gradle resources directory). The reference
Python, staged native runtime, Java executable and checkpoint directories
exist. This is input validation, not a completed memory or quiet-host gate.

The fixed pilot source revision is **`410ba5192e063562a445150defbc3f150c826345`**,
also validated on a clean checkout in `approved-pilot-preflight.json`.
Its executable tooling and Java sources are byte-identical to `6e3869b9`:
that commit changes only the plan, runbook and this handoff. Documentation
fixes on this PR and its eventual merge commit do not move the pilot source
pin. `main` is therefore not expected to match it. Use the updated
operator-local `comparison-pilot-authorization-2027-01-01.md` as the handoff
while running the deliberately detached source checkout, whose repository
documentation predates these operator corrections.

After every documentation fix, refresh the operator-local authorization copy
and its `handoff_document_revision` and `handoff_document_sha256` in
`approved-pilot-preflight.json`, preserving previous versions. The pre-launch
check below requires that copy to match both the recorded digest and the
handoff fetched from merged `origin/main`. A mismatch stops the procedure;
refresh from the reviewed final handoff before trying again. Documentation
refreshes leave the fixed executable source pin unchanged.

If executable changes require a new source revision before this one-shot
pilot, review those changes first. On the clean replacement revision, rebuild
with `--no-daemon`, coordinate any remaining Gradle daemon shutdown with the
owner as described below, and rerun read-only
`comparison_launcher.prepare`/`preflight_runtime`. Refresh
`reviewed-checkout.txt`, `approved-pilot-preflight.json` (including the current
classpath text digest) and `pilot-classpath-pins.json`,
the corresponding digests in this handoff, the operator-local authorization
copy and the pre-launch notes together. Preserve previous records in a dated
subdirectory. Keep `pilot-preflight.json` unchanged as a historical record of
the original classpath preparation; its `checked_git_sha` is not the selected
pilot revision. Current checks use the approved preflight metadata and the
digests in this handoff.
Do not silently re-pin to the PR head or to the merge commit. If the approved
spec or budget/scope changes, obtain the applicable owner disposition too.

The approved spec is:

`~/jmlx-evidence-archive/phase9-1/launch-spec-comparison-pilot-2027-01-01.json`

Its SHA-256 is
`3b5ccfcb5b762ff6cfc21c1ad47c3d9ccfe5fd36146cc10996438a1a0bfdf523`.
Its output is
`~/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01`.
The output must remain nonexistent until the launcher creates it.

Journal replay passed; the canonical ledger was unchanged:

| Observation | Value |
| --- | --- |
| Time | 2027-01-01T18:42:36Z |
| Ledger SHA-256 | `44cb71afa1d1d5fd3602f3088aa3682239158da568d23e59e49180ceeb3bb7a9` |
| History head | `d689773a96684950dd72589099ccb6400c8320b728fdc59489d060b7fabf1eca` |
| Open reservations | 0 |
| Shared remaining | 54,591.66 s |
| Maximum pilot reservation | 28,800 s (52.76% of shared remaining) |
| Shared left after maximum reservation | 25,791.66 s |
| Comparison remaining | 345,600 s |

Recheck the ledger before launch. The operator-local
`comparison-pilot-handoff-2027-01-01/` directory contains the preparation
checks, classpath pins, budget observation and reviewed checkout record.
Four accepted WP0 summary pins supply 80 timing thresholds for the eight-cell
scope. The 64 missing memory thresholds are null in the separate draft and
remain owner decisions before evaluation; the evaluator rejects that draft.

## Operator launch

The repository owner operates the pilot manually from Terminal; record the
actual operator name, machine, client and locality in the notes. Terminal
launch/monitoring must not use this host's inference server. If another client
is used, record its identity and how it avoids that server. Cover every worker
snapshot review and the final cell boundary for up to eight hours.

Each command block below runs in a subshell with `set -e`: a failed foreground
command stops that block before later commands execute. Do not proceed to
another block after a failure or mismatch. Each block selects the checkout
directory itself; it does not change the calling Terminal's working directory.
Background launcher/assertion failures must still be checked using the saved
PIDs, log and assertion list as described below.

1. Complete repository work and merge this reviewed handoff PR first. Fetch
   the merged handoff and verify the operator-local copy before explicitly
   selecting the fixed source revision:

   ```sh
   (
     set -e
     cd /Users/per/project/jmlx
     git fetch origin
     python3 -I - <<'PY'
   import hashlib, json, subprocess
   from pathlib import Path
   archive = Path.home() / 'jmlx-evidence-archive/phase9-1'
   local = (archive / 'comparison-pilot-authorization-2027-01-01.md').read_bytes()
   approved = json.loads((archive / 'comparison-pilot-handoff-2027-01-01/approved-pilot-preflight.json').read_bytes())
   assert hashlib.sha256(local).hexdigest() == approved['handoff_document_sha256'], 'local authorization digest mismatch'
   merged = subprocess.check_output(['git', 'show', 'origin/main:req/plans/phase9-1-wp5-pilot-handoff-2027-01-01.md'])
   assert local == merged, 'local authorization differs from merged handoff; refresh records before launch'
   print('VERIFIED local authorization digest and merged handoff')
   PY
     git checkout --detach "$(cat ~/jmlx-evidence-archive/phase9-1/comparison-pilot-handoff-2027-01-01/reviewed-checkout.txt)"
   )
   ```

   Require clean status and HEAD exactly
   `410ba5192e063562a445150defbc3f150c826345`. Stop on any failed command or
   mismatch in this procedure. Rebuilding and measurement must use that
   checkout. Do not edit/build it during the pilot. After the pilot and worker
   termination, `git switch main` returns to the merged branch.
2. Shut down this operating agent session. Keep OpenCode and other inference
   clients inactive against this host's omlx server. If another project is
   serving, the owner must pause that activity and arrange sufficient memory
   before proceeding. No host-quiescence check is claimed to have happened yet.
3. In Terminal, verify the approved spec and checkout:

   `./gradlew --stop` below stops **all daemons of this Gradle version on the
   host**, including those started by other projects or an IDE. The owner
   must coordinate those projects before running it; **defer the entire pilot**
   if their daemons cannot be stopped. Do not skip `--stop` and continue with
   measurement. The jmlx rebuild uses `--no-daemon` so its own
   single-use daemon exits when the build completes.

   First inspect the running daemons of this version:

   ```sh
   (
     set -e
     cd /Users/per/project/jmlx
     ./gradlew --status
   )
   ```

   Review the listed PIDs and coordinate with the owner of other project/IDE
   sessions before running the next block. `--status` lists daemon PIDs and
   states, not reliable project ownership; resolve that with the owner.

   ```sh
   (
     set -e
     cd /Users/per/project/jmlx
     python3 -I - <<'PY'
   import hashlib, subprocess
   from pathlib import Path
   archive = Path.home() / 'jmlx-evidence-archive/phase9-1'
   def git(*args):
       return subprocess.check_output(['git', *args], text=True, timeout=30).strip()
   assert not git('status', '--porcelain'), 'checkout must be clean'
   expected = (archive / 'comparison-pilot-handoff-2027-01-01/reviewed-checkout.txt').read_text().strip()
   assert git('rev-parse', 'HEAD') == expected, 'checkout differs from reviewed source'
   spec = (archive / 'launch-spec-comparison-pilot-2027-01-01.json').read_bytes()
   assert hashlib.sha256(spec).hexdigest() == '3b5ccfcb5b762ff6cfc21c1ad47c3d9ccfe5fd36146cc10996438a1a0bfdf523', 'approved spec changed'
   print('VERIFIED clean reviewed checkout and approved spec digest')
   PY
     ./gradlew --no-daemon :jmlx-models:writeDecodePerformanceClasspath
     ./gradlew --stop
     shasum -a 256 build/decode-performance/models-test-classpath.txt
   )
   ```

   The Python check enforces clean status, the reviewed checkout and approved
   spec digest before the build. Require classpath
   file SHA-256 `d9e1d8c4526700aad6581af747d9498307c372e197cf59e4820e8b48f7f4775f`.
   Check every classpath entry against the reviewed contents too:

   ```sh
   (
     set -e
     cd /Users/per/project/jmlx
     python3 -I - <<'PY'
   import hashlib, json, sys
   from pathlib import Path
   sys.path.insert(0, str(Path('tools/decode-performance').resolve()))
   from comparison_launcher import classpath_entries
   archive = Path.home() / 'jmlx-evidence-archive/phase9-1'
   pins = (archive / 'comparison-pilot-handoff-2027-01-01/pilot-classpath-pins.json').read_bytes()
   assert hashlib.sha256(pins).hexdigest() == 'b7de3023a2c424146de7ac5dd2acf05ecca407dfe22d28b15c6c9e01dd6761ba', 'reviewed pins changed'
   raw = Path('build/decode-performance/models-test-classpath.txt').read_bytes()
   assert hashlib.sha256(raw).hexdigest() == 'd9e1d8c4526700aad6581af747d9498307c372e197cf59e4820e8b48f7f4775f', 'classpath text changed'
   assert classpath_entries(raw.decode('utf-8')) == json.loads(pins), 'compiled classpath contents changed'
   print('VERIFIED reviewed classpath text and all entry contents')
   PY
   )
   ```

   Inspect the canonical ledger, print the number of open reservations and
   require zero (this replays the journal and checks the reviewed history head):

   ```sh
   (
     set -e
     cd /Users/per/project/jmlx
     python3 -I - <<'PY'
   import json, sys
   from pathlib import Path
   sys.path.insert(0, str(Path('tools/decode-performance').resolve()))
   from protocol import load_protocol
   from reconcile import inspect_source
   protocol, _ = load_protocol()
   ledger = Path.home() / 'jmlx-evidence-archive/phase9-1/reservation-budget.json'
   audit = inspect_source(ledger.read_bytes(), protocol, 'd689773a96684950dd72589099ccb6400c8320b728fdc59489d060b7fabf1eca')
   opened = [entry for entry in audit['entries'] if entry['state'] == 'reserved']
   print('Open reservations:', len(opened))
   print('Remaining seconds:', json.dumps(audit['remaining_seconds'], sort_keys=True))
   assert not opened, 'unresolved reservation; do not launch'
   assert min(audit['remaining_seconds']['shared_other'], audit['remaining_seconds']['total']) >= 28800, 'review pilot allocation again'
   PY
   )
   ```

   Record
   the operator/client, quiet-host checks and review coverage in
   `~/jmlx-evidence-archive/phase9-1/comparison-pilot-prelaunch-notes-2027-01-01.md`,
   outside the evidence output. Recheck the canonical ledger's balances and
   open reservations. Do not launch over an unresolved reservation. If the
   expected history head differs, review the changed allocation before launch.
4. Require **AC power throughout the pilot**. Immediately before launch,
   check `/usr/bin/pmset -g batt` and append its timestamped output to the
   pre-launch notes. This command rejects battery power:

   ```sh
   (
     set -e
     cd /Users/per/project/jmlx
     python3 -I - <<'PY'
   import subprocess
   from datetime import datetime, timezone
   from pathlib import Path
   power = subprocess.check_output(['/usr/bin/pmset', '-g', 'batt'], text=True, timeout=10)
   stamp = datetime.now(timezone.utc).isoformat()
   notes = Path.home() / 'jmlx-evidence-archive/phase9-1/comparison-pilot-prelaunch-notes-2027-01-01.md'
   with notes.open('a') as stream:
       stream.write(f'\n## Pre-launch power — {stamp}\n\n```text\n{power}```\n')
   print(power, end='')
   assert power.splitlines()[0] == "Now drawing from 'AC Power'", 'AC power required; do not launch'
   PY
   )
   ```

   Then run `/usr/bin/memory_pressure -Q`. Record the
   timestamp, operator and exact **System-wide memory free percentage** in
   those notes. Require **at least 50%**; otherwise defer. Then launch once:

   ```sh
   (
     set -e
     cd /Users/per/project/jmlx
     nohup python3 -I tools/decode-performance/comparison_launcher.py /Users/per/jmlx-evidence-archive/phase9-1/launch-spec-comparison-pilot-2027-01-01.json \
       </dev/null >> /Users/per/jmlx-evidence-archive/phase9-1/launcher-comparison-pilot-2027-01-01.log 2>&1 &
     pilot_launcher_pid=$!
     printf '%s\n' "$pilot_launcher_pid" > /Users/per/jmlx-evidence-archive/phase9-1/launcher-comparison-pilot-2027-01-01.pid
     printf 'launcher pid: %s\n' "$pilot_launcher_pid"
     nohup /usr/bin/caffeinate -is -w "$pilot_launcher_pid" \
       </dev/null >> /Users/per/jmlx-evidence-archive/phase9-1/launcher-comparison-pilot-2027-01-01.log 2>&1 &
     pilot_caffeinate_pid=$!
     printf '%s\n' "$pilot_caffeinate_pid" > /Users/per/jmlx-evidence-archive/phase9-1/caffeinate-comparison-pilot-2027-01-01.pid
     printf 'caffeinate pid: %s\n' "$pilot_caffeinate_pid"
     python3 -I - "$pilot_launcher_pid" "$pilot_caffeinate_pid" <<'PY'
   import re, subprocess, sys, time
   launcher, caffeinate = map(int, sys.argv[1:])
   required = {'PreventUserIdleSystemSleep', 'PreventSystemSleep'}
   pattern = rf'^ *pid {caffeinate}\(caffeinate\):[^\n]*? (PreventUserIdleSystemSleep|PreventSystemSleep) named:[^\n]*\n[ \t]*Details: caffeinate asserting on behalf of Process ID {launcher}[ \t]*$'
   deadline = time.monotonic() + 5
   while True:
       output = subprocess.check_output(['/usr/bin/pmset', '-g', 'assertions'], text=True, timeout=2)
       found = set(re.findall(pattern, output, re.MULTILINE))
       if found == required:
           print(output, end='')
           print(f'VERIFIED both sleep assertions for launcher {launcher}, caffeinate {caffeinate}')
           break
       if time.monotonic() >= deadline:
           print(output, end='')
           sys.exit(f'MISSING sleep assertions {sorted(required - found)}; confirm and stop launcher {launcher}; do not retry')
       time.sleep(0.1)
   PY
   )
   ```

   Run this block in Bash or Zsh. The background processes belong to the
   subshell and are not jobs of the interactive shell after it exits.
   Standard input is detached, output/errors are appended to the
   durable log, and the saved PID identifies the launcher directly.
   `caffeinate -is -w` holds idle-sleep and AC system-sleep assertions until
   that launcher exits. `-i` also inhibits idle sleep if the cable briefly
   disconnects; `-s` alone applies only on AC. The automatic check allows
   five seconds for startup, then requires both `PreventUserIdleSystemSleep`
   and `PreventSystemSleep` under the saved caffeinate PID, each on behalf
   of the launcher PID. It prints the assertion list and a verification
   message; record that confirmation in the notes. A missing assertion fails
   the block after the launcher has started: stop the launcher and retain
   the partial evidence.
   If this block fails after starting the launcher, use the saved PID to
   confirm its identity and stop it as described below; do not launch again.
   Assertions do not replace the AC-power requirement or prevent lid closure
   or forced sleep: keep the Mac logged in with its lid open. Closing the
   launch tab does not replace monitoring or the agreed review coverage.

## Monitoring, stop and completion

Use the saved PID and durable log from a monitoring Terminal:

```sh
(
  set -e
  cd /Users/per/project/jmlx
  cat ~/jmlx-evidence-archive/phase9-1/launcher-comparison-pilot-2027-01-01.pid
  tail -n 50 ~/jmlx-evidence-archive/phase9-1/launcher-comparison-pilot-2027-01-01.log
)
```

Record the PID in the notes. Before signalling it, confirm that it still names
this launcher using `ps -p <launcher-pid> -o pid,command`; a stale PID file may
outlive a failed launch. Read `session-report.json` and each worker's `host-before.json`
and `host-after.json` under the output directory. Review every snapshot when
available and record each reading/time/path outside the output; every reading
must be **at least 40%**. Perform the final cell-boundary review even after the
launcher exits. Audit omlx-server CPU/RSS and other high-load processes from
the same snapshots after the session. Do not write notes into the evidence root.

At each worker snapshot review, also run `/usr/bin/pmset -g batt`, record its
output/time in the notes and require AC power. Check the saved caffeinate PID
and `/usr/bin/pmset -g assertions` while the launcher is active. On power loss,
missing assertions or suspected sleep, stop the launcher using the procedure
below, preserve partial evidence and mark the condition breached. Do not rely
on a timeout or the timing data to establish that no sleep occurred.

On a floor breach or other stop decision, send `kill -INT <launcher-pid>` to
the launcher (never SIGKILL or a signal to an individual worker). Record the
offending snapshot, reading, detection and signal times, launcher exit and
termination evidence. Preserve partial evidence and the ledger. A deadline,
integrity failure or failure cap may also stop the session. No automatic retry
is authorized. If worker termination is uncertain, retain the full reservation
and use the runbook's reviewed recovery procedure.

After the launcher exits, confirm all workers have terminated and the ledger
entry is finished (or document unresolved termination/accounting). Only then
resume the agent for the offline summary and audit. Generate and verify a
summary outside the evidence root:

```sh
(
  set -e
  cd /Users/per/project/jmlx
  python3 -I tools/decode-performance/comparison_summarize.py session /Users/per/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01 --output /Users/per/jmlx-evidence-archive/phase9-1/summary-comparison-pilot-2027-01-01.json
  python3 -I tools/decode-performance/comparison_summarize.py verify /Users/per/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01 /Users/per/jmlx-evidence-archive/phase9-1/summary-comparison-pilot-2027-01-01.json
)
```

Review duration, memory floor, host interference, `io_affected` markers,
failures, optimized-arm execution and remaining budget before requesting full
sessions. Preserve negative results. The pilot makes no default-on claim.
