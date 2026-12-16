# WP1 initial async ownership evidence — 2026-12-15

Eight fresh GPU JVMs passed all four ownership cases in both TF32 modes,
64 repetitions per case. See the [findings and limitations](../../phase9-1-wp1-async-findings.md).
The source producer was clean commit
`51a519a5c8cc6729ccbef2b8d87f9d8b07a7c8e9`. This is partial WP1 evidence;
no production API, optimization default or comparison result is qualified.
This historical run has source/native digests and a classpath-text digest,
but no digests of the executed Java class/JAR bytes. The corrected runner's
compiled-byte identities cannot be retroactively added to this run.

`report.json` retains commands, source/native digests, host identity, exact
memory readings, completion status and elapsed accounting. Per-case stdout
records Java/precision/GPU identity and the final assertion marker; stderr is
retained even when empty. These small 128×128 matmuls do not prove work was
still in flight at release, and GC pressure does not prove Cleaner execution.

The exact producer bytes remain operator-local under
`~/jmlx-evidence-archive/phase9-1/wp1-async-ownership-2026-12-15/`.
Committed text replaces the checkout root with `<checkout>` and the operator's
home with `<operator-home>`. The index records both committed and original
producer SHA-256 values. `budget-receipt.json` is a derived excerpt of the
canonical ledger inspected after completion; it records the ledger digest,
history head, finished reservation and zero open reservations at inspection.
It is not a replacement ledger or replayable journal. No owner decision file
was changed.

The 300 s `shared_other` reservation finalized 1.6759653749977588 s; subsequent
budget reviews must use the current canonical ledger rather than this snapshot.
All pre-launch/post-worker memory readings were 96%.

Verify the committed bytes and result/receipt consistency without native MLX:

```sh
python3 req/plans/evidence/phase9-1-wp1-async-2026-12-15/verify-evidence.py
```

The committed report also replaces the hostname with `<operator-host>`; the
original report digest remains in `index.json` as `producer_sha256`.
