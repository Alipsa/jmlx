# WP5 comparison pilot evidence — 2027-01-02

See the [findings](../../phase9-1-wp5-pilot-findings-2027-01-02.md) for scope,
owner amendment, observations, limitations and remaining decisions.

- `summary.json`: unchanged output of `comparison_summarize.py session`, with
  exact raw evidence inventory/digests, paired metrics and pending qualification.
- `session-report.json`: unchanged final launcher report; 30 completed workers.
- `audit.py` and `host-audit.json`: deterministic offline memory/process snapshot
  audit, all-request token and effective-option checks, reconstructed target PIDs
  and budget receipt. The script re-derives the audit from the pinned raw files
  and committed receipt inputs. It tracks Codex, launcher, monitor and oMLX
  regardless of CPU level; the other-process 25% cutoff is an audit-time
  reporting choice, not a protocol criterion. Observations include worker,
  block, arm and boundary positions.
- `operator-observations.json`: retrospectively transcribed operator observations.
  The original live PID check's process list was not retained: its reported
  absence of 63 PIDs cannot be independently re-derived. The script reconstructs
  only the target PID set/count. The local authorization/digest comparison was
  recorded in the session transcript, but the exact handoff step 1 fetch and
  `origin/main` comparison was not performed. These limits are explicit inputs
  to the audit, not facts it verifies.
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
declared historical input, not contemporaneous machine evidence.
The snapshot audit does not establish the absence of all brief host activity or
power/sleep interruptions. This pilot is not acceptance evidence and authorizes
no further runs.
