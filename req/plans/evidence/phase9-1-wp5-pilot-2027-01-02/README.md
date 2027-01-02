# WP5 comparison pilot evidence — 2027-01-02

See the [findings](../../phase9-1-wp5-pilot-findings-2027-01-02.md) for scope,
owner amendment, observations, limitations and remaining decisions.

- `summary.json`: unchanged output of `comparison_summarize.py session`, with
  exact raw evidence inventory/digests, paired metrics and pending qualification.
- `session-report.json`: unchanged final launcher report; 30 completed workers.
- `host-audit.json`: offline memory/process snapshot audit, all-request token and
  effective-option checks, exact-PID termination check and budget receipt.
- `monitor.py` and `monitor-log.txt`: preserved one-shot operational monitor and its
  durable log. This is the executed pilot monitor, not a supported replacement
  for the reviewed launcher. Its error handling signals only its own launcher
  with SIGINT and never automatically retries.
- `budget-after.json`: canonical ledger snapshot after completion; journal replay
  verifies the final head and the recorded pilot reservation/charge.
- `SHA256SUMS`: hashes of every other file in this directory.

Raw evidence is operator-local and unchanged at
`~/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01`.
The source revision is `410ba5192e063562a445150defbc3f150c826345`.
The committed summary's SHA-256 is
`28142b34172685a47bbf7d00e72046e31522b08402bcc7301d19b4bc9ecfc550`.

From the repository root, verify this receipt:

```sh
(cd req/plans/evidence/phase9-1-wp5-pilot-2027-01-02 && shasum -a 256 -c SHA256SUMS)
python3 -I tools/decode-performance/comparison_summarize.py verify \
  /Users/per/jmlx-evidence-archive/phase9-1/comparison-pilot-qwen3-8b-4bit-512-2027-01-01 \
  req/plans/evidence/phase9-1-wp5-pilot-2027-01-02/summary.json
python3 -I tools/decode-performance/reconcile.py inspect \
  req/plans/evidence/phase9-1-wp5-pilot-2027-01-02/budget-after.json \
  --expect-head d4f3f9cafa63fd723ca8e974000aa12af338f157b8bf80bb1d70160df4da18cd
```

The second command requires the local raw archive; it re-derives the exact
summary, including evidence digests, rather than trusting this receipt alone.
The third command reads the saved snapshot without mutating the canonical ledger.
The snapshot audit does not establish the absence of all brief host activity or
power/sleep interruptions. This pilot is not acceptance evidence and authorizes
no further runs.
