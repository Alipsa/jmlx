# Phase 9.1 WP0 qualification evidence — 2026-12-09 capture run

Committed copies of the six offline comparison reports produced by the WP0
step-4 real-model qualification capture run of 2026-12-09, plus the operator
archive's 30-entry SHA-256 manifest covering the underlying captures, capture
jobs and reports. The captures themselves (643 MB) are not committed; the
manifest pins exactly which capture/job/report bytes the committed reports
were computed from.

## Verify

```sh
python3 req/plans/evidence/phase9-1-wp0-qualification-2026-12-09/verify-evidence.py
# -> VERIFIED phase9-1-wp0-qualification-2026-12-09 evidence
```

The verifier checks this directory's exact file set (nested files included) and every
SHA-256 digest, and cross-checks each report against the archive manifest and the
committed policy files: each report's digest equals its `reports/` manifest entry, its
`evidence_sha256.policy` equals the SHA-256 of the committed policy file it qualified
against, and its `evidence_sha256.java`/`evidence_sha256.python` equal the archive
manifest's `captures/` entries. It is `-O`/`PYTHONOPTIMIZE` safe. `SHA256SUMS` covers
every file here except itself, following the Phase 9.0 evidence convention. A later
edit to `tools/decode-performance/policies/*.json` fails verification by design: a
policy change requires a new capture run and a new dated evidence directory.

## Contents

- The six `*-comparison.json` reports — byte copies of the operator archive's
  `reports/` files; each committed report's SHA-256 is identical to its entry
  in `archive-captures-SHA256SUMS.txt` (verified at commit time).
- `archive-captures-SHA256SUMS.txt` — verbatim copy of the operator archive's
  top-level `SHA256SUMS`: 30 entries (12 captures, 12 capture jobs, 6
  reports) under `~/jmlx-evidence-archive/phase9-1/`; `shasum -a 256 -c`
  passes for all 30 there.
- `verify-evidence.py` — this directory's verifier.

## Provenance

- Capture run: 2026-12-09, from the clean capture checkout
  `~/project/jmlx-phase9-capture` at the policies' bound `code_sha`
  `6318c298e8a00a40a167974c2c50c628cfaa8358` (PR #138's merge). Three text
  cases (`qwen3-0.6b` dense, `qwen3-8b-4bit` quantized, `tinymistral-6x248m`
  MoE) × both TF32 modes × both runtimes (Java, Python under the frozen venv).
- Policies: the six committed files under `tools/decode-performance/policies/`
  (approved in PR #139), SHA-256:

  ```text
  b91c1e6c4bddb09c6f48d779d971a50910357dd0559b3c5bee422f51f5cb289c  qwen3-0.6b-tf32-off.json
  f6b8ba4422238d28941903efa75c25aeaf7cc069de7d7196b1e3eba8b9b1566d  qwen3-0.6b-tf32-on.json
  e95b7f0e543cfdf88e50ee83bf35f1aaf642cf1416447ca2bd14240481818f77  qwen3-8b-4bit-tf32-off.json
  b97689a793245f2301c51e2e64e9ecc18e855240e73139a7ebf6a527f0ea98ab  qwen3-8b-4bit-tf32-on.json
  2f2150b9af790deb444f05670ef61c8a85f3ecc478e713048ee70db24c4ea182  tinymistral-6x248m-tf32-off.json
  46e7bacddd225f7462e0c512f8ed57850f40e095623888471c48265379bb1f4c  tinymistral-6x248m-tf32-on.json
  ```

  Each report also carries its policy digest in `evidence_sha256.policy`.
- Operator archive (decision of record, pilot closure record, budget ledger,
  pilot attempt outputs): `~/jmlx-evidence-archive/phase9-1/` — not committed.
- Each report was produced by
  `python3 -I tools/decode-performance/qualification.py compare <policy>
  <java-capture> <python-capture> --output <report>` and re-verified on
  2026-12-11 with `qualification.py verify` against the committed approved
  policies (all six print `VERIFIED`). Re-running verification requires the
  capture JSONs, which live only in the operator archive, **and a pre-freeze
  checkout**: the 2026-12-12 freeze act changed `protocol.json`'s digest
  (pre-freeze `c9ab40d0…` → frozen `a402a4f8…`, which the six policies pin)
  and the freeze act's tool edits supersede the `protocol.py` source digest
  (`b656d455…`) the reports pin in `verifier_sources_sha256`, so from any
  post-freeze checkout `verify` refuses these reports on both the protocol
  pin and the verifier-source pin, and `capture.py` can no longer build a
  job from the committed policies. Historical re-verification therefore works
  only from a checkout of `bb94a7b` (or `6318c298`; at both, the three
  verifier sources and the pre-freeze protocol are byte-identical).
  Post-freeze qualification requires new policies binding the frozen protocol
  digest `a402a4f8…`. Recorded in PR #146 review round 1 (2026-12-13).

## Scope and status notes

- Scope: the inherited 32-token prompt per case — 33 fixed-context logit rows
  and 16 greedy rows. This does not establish 512/2048-prompt qualification or
  the 128-token headline contract.
- The reports' `qualification_status: pending` and `baseline_eligible: false`
  are hardcoded constants in `qualification.py`; the step-4 gate is the
  owner's acceptance decision, not a tool field.
- `matched_greedy_checks_passed` is false only for `qwen3-8b-4bit` (both
  modes): greedy rows 6 and 10 are exact top-2 ties, as the approved policy
  reason records. All 16 greedy rows have `argmax_match` true and error 0.0,
  and `greedy_tokens_exact` is true in all six reports.
- Measured maxima: 0.0 for `qwen3-0.6b` and `qwen3-8b-4bit` in both modes;
  1.061e-05 (bound 0.001) and 4.609e-03 (bound 0.01) for `tinymistral-6x248m`
  TF32 off/on.
- `stock_comparison.status` is `unavailable` by design: the controlled captures
  refuse stock jobs; stock divergence remains the separate inherited Phase 8.2
  record.