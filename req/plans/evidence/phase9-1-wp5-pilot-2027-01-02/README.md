# WP5 comparison pilot evidence — 2027-01-02

See the [findings](../../phase9-1-wp5-pilot-findings-2027-01-02.md) for scope,
owner amendment, observations, limitations and remaining decisions.

- `summary.json`: unchanged output of `comparison_summarize.py session`, with
  exact raw evidence inventory/digests, paired metrics and pending qualification.
- `session-report.json`: unchanged final launcher report; 30 completed workers.
- `audit.py` and `host-audit.json`: deterministic offline memory/process snapshot
  audit, all-request token and effective-option checks, reconstructed target PIDs
  and budget receipt. The script re-derives the audit from the pinned raw files
  and committed receipt inputs. It tracks executables named `codex` or starting
  with `codex-` (including `codex-code-mode-host`), launcher, monitor and oMLX
  regardless of CPU level; the other-process 25% cutoff is an audit-time
  reporting choice, not a protocol criterion. Observations include worker,
  block, arm and boundary positions.
- `operator-observations.json`: retrospectively transcribed operator observations.
  The original live PID check's process list was not retained: its reported
  absence of 63 PIDs cannot be independently re-derived. The script reconstructs
  only the target PID set/count. The local authorization/digest comparison was
  recorded in the session transcript, but the exact handoff step 1 fetch and
  `origin/main` comparison was omitted before launch. The comparison was
  subsequently performed and matched; see the separately dated post-run receipt.
  These limits are explicit inputs to the audit, not facts it verifies.
- `authorization-postrun-check.json`: comparison made at 2027-01-02 15:20:55 UTC
  after fetching origin. It records equality of the local authorization bytes,
  the preflight metadata's handoff digest, and the merged handoff at the recorded
  `origin/main` SHA. This is post-run evidence and does not establish a prelaunch
  check. It is incorporated as a declared receipt input, not a live check
  re-executed by `audit.py`.
- `monitor.py` and `monitor-log.txt`: preserved one-shot operational monitor and its
  durable log. This is the executed pilot monitor, not a supported replacement
  for the reviewed launcher. Its error handling signals only its own launcher
  with SIGINT and never automatically retries.
  **Do not reuse it unchanged:** the assertion checks have a launcher-exit race.
  `caffeinate -w` exits with the launcher; if the launcher exits after a `poll()`
  check and before `assertions()`, the monitor can log a false `STOP` on success.
  This applies both to snapshot reviews and the periodic assertion path. It did
  not occur in this run. The executed source is preserved byte-for-byte; future
  monitoring needs exit-aware assertion handling.
- `budget-after.json`: canonical ledger snapshot after completion; journal replay
  verifies the final head and the recorded pilot reservation/charge.
- `SHA256SUMS`: hashes of every other file in this directory.

Raw evidence is operator-local and unchanged at
`~/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01`.
The source revision is `410ba5192e063562a445150defbc3f150c826345`.
The committed summary's SHA-256 is
`28142b34172685a47bbf7d00e72046e31522b08402bcc7301d19b4bc9ecfc550`.

Run the following from the **original checkout path `/Users/per/project/jmlx`**.
The summary verifier reconstructs absolute worker commands from its own checkout
root, so it fails from a second checkout/worktree even when the evidence is
unchanged. The checksum, audit and saved-budget checks have no such checkout-root
restriction (the raw archive is still required for the audit).
The audit also accepts a byte-identical copy or restoration of the raw archive
at any path. It records `original_raw_root` from the pinned launch spec for
provenance, rather than serializing the current archive location into the
compared output. This portability applies to `audit.py`; the original summary
verifier's checkout restriction remains.

```sh
(cd req/plans/evidence/phase9-1-wp5-pilot-2027-01-02 && shasum -a 256 -c SHA256SUMS)
python3 -I tools/decode-performance/comparison_summarize.py verify \
  /Users/per/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01 \
  req/plans/evidence/phase9-1-wp5-pilot-2027-01-02/summary.json
python3 -I tools/decode-performance/reconcile.py inspect \
  req/plans/evidence/phase9-1-wp5-pilot-2027-01-02/budget-after.json \
  --expect-head d4f3f9cafa63fd723ca8e974000aa12af338f157b8bf80bb1d70160df4da18cd
python3 -I req/plans/evidence/phase9-1-wp5-pilot-2027-01-02/audit.py verify \
  /Users/per/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01
```

The second command requires the local raw archive; it re-derives the exact
summary, including evidence digests, rather than trusting this receipt alone.
The third command reads the saved snapshot without mutating the canonical ledger.
The fourth re-derives `host-audit.json` byte-for-byte, including input hashes,
snapshot CPU/RSS ranges, arm/block mapping, token comparisons and execution
counts. It does not re-run the historical PID/authorization checks. To generate
an audit for comparison, use `audit.py generate <raw-root> --output /tmp/host-audit.json`;
never write into the raw evidence directory. `operator-observations.json` is a
declared historical input, not contemporaneous machine evidence. The separately
dated authorization post-run receipt records a later check, not a repaired
prelaunch record.
The snapshot audit does not establish the absence of all brief host activity or
power/sleep interruptions. This pilot is not acceptance evidence and authorizes
no further runs.

To recheck the post-run authorization receipt against the current local files
and the recorded merged commit, run this from a repository checkout containing
that commit and the `origin/main` ref. The check requires the recorded commit
to be an ancestor of `origin/main`. This does not re-create the original check
time or prove a prelaunch comparison. It requires the operator-local authorization
and preflight files:

```sh
python3 -I - <<'PY'
import hashlib, json, subprocess
from pathlib import Path
receipt = Path('req/plans/evidence/phase9-1-wp5-pilot-2027-01-02')
check = json.loads((receipt / 'authorization-postrun-check.json').read_bytes())
local = Path(check['local_authorization_path']).read_bytes()
preflight = Path(check['approved_preflight_path']).read_bytes()
merged = subprocess.check_output([
    'git', 'show', check['origin_main_commit'] + ':' + check['handoff_repository_path']])
subprocess.check_call(['git', 'merge-base', '--is-ancestor', check['origin_main_commit'], 'origin/main'])
digest = lambda data: hashlib.sha256(data).hexdigest()
assert digest(preflight) == check['approved_preflight_file_sha256']
assert local == merged
assert digest(local) == check['local_authorization_sha256']
assert digest(merged) == check['merged_handoff_sha256']
assert json.loads(preflight)['handoff_document_sha256'] == check['approved_handoff_document_sha256'] == digest(local)
print('VERIFIED saved post-run authorization outcome; no prelaunch check implied')
PY
```
