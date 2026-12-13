"""Verifier regressions run in Linux CI; direct command (Python 3.9+):

python3 scripts/tests/test_phase9_evidence.py
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
EVIDENCE_DIRS = [
    Path('req/plans/evidence/phase9-0-2026-12-06'),
    Path('req/plans/evidence/phase9-0-2026-12-11'),
    Path('req/plans/evidence/phase9-0-step6-recheck-2026-12-11'),
    Path('req/plans/evidence/phase9-1-freeze-recheck-2026-12-12'),
]
QUALIFICATION_EVIDENCE = Path(
    'req/plans/evidence/phase9-1-wp0-qualification-2026-12-09')
QUALIFICATION_POLICIES = [
    'tools/decode-performance/policies/qwen3-0.6b-tf32-off.json',
    'tools/decode-performance/policies/qwen3-0.6b-tf32-on.json',
    'tools/decode-performance/policies/qwen3-8b-4bit-tf32-off.json',
    'tools/decode-performance/policies/qwen3-8b-4bit-tf32-on.json',
    'tools/decode-performance/policies/tinymistral-6x248m-tf32-off.json',
    'tools/decode-performance/policies/tinymistral-6x248m-tf32-on.json',
]


class EvidenceVerifierTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.copies = 0

    def fresh_copy(self, evidence):
        """Copy one evidence directory under a unique wrapper, preserving its
        repository-relative path so the verifier's repo-root resolution
        (HERE.parents[3]) lands on the wrapper and stays isolated per copy."""
        self.copies += 1
        dest = Path(self.temp.name) / f'copy{self.copies}' / evidence
        shutil.copytree(REPO / evidence, dest)
        return dest

    def verify(self, copy, flags=(), extra_env=None):
        return subprocess.run(
            [sys.executable, *flags, str(copy / 'verify-evidence.py')],
            env={**os.environ, **(extra_env or {})}, capture_output=True,
            encoding='utf-8', timeout=30)

    def test_valid_relocated_copy_in_all_modes(self):
        for evidence in EVIDENCE_DIRS:
            copy = self.fresh_copy(evidence)
            for flags, env in (
                ((), {}), (('-O',), {}), ((), {'PYTHONOPTIMIZE': '1'}),
                ((), {'LC_ALL': 'C', 'PYTHONUTF8': '0', 'PYTHONCOERCECLOCALE': '0'}),
            ):
                with self.subTest(evidence=evidence.name, flags=flags, env=env):
                    result = self.verify(copy, flags, env)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('VERIFIED', result.stdout)

    def test_tampering_rejected_even_with_optimization(self):
        for evidence in EVIDENCE_DIRS:
            copy = self.fresh_copy(evidence)
            path = copy / 'tag-cmake/v0.8.0.txt'
            path.write_bytes(path.read_bytes() + b'changed\n')
            for flags, env in (((), {}), (('-O',), {}), ((), {'PYTHONOPTIMIZE': '1'})):
                with self.subTest(evidence=evidence.name, flags=flags, env=env):
                    result = self.verify(copy, flags, env)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('FAILED:', result.stderr)
                    self.assertNotIn('VERIFIED', result.stdout)

    def test_extra_files_including_nested_manifest_rejected(self):
        for evidence in EVIDENCE_DIRS:
            for name in ('unexpected.txt', 'tag-cmake/SHA256SUMS'):
                with self.subTest(evidence=evidence.name, name=name):
                    copy = self.fresh_copy(evidence)
                    (copy / name).write_bytes(b'extra')
                    result = self.verify(copy, ('-O',))
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('file set mismatch', result.stderr)

    def test_missing_file_rejected(self):
        for evidence in EVIDENCE_DIRS:
            with self.subTest(evidence=evidence.name):
                copy = self.fresh_copy(evidence)
                (copy / 'tag-cmake/v0.8.0.txt').unlink()
                result = self.verify(copy, ('-O',))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('file set mismatch', result.stderr)

    def repin_sums(self, copy):
        """Recompute every SHA256SUMS digest over the copy's current bytes so
        a semantic verifier check, not the byte pin, faces the mutation."""
        sums = copy / 'SHA256SUMS'
        lines = []
        for line in sums.read_text(encoding='utf-8').splitlines():
            _, name = line.split('  ', 1)
            digest = hashlib.sha256((copy / name).read_bytes()).hexdigest()
            lines.append(f'{digest}  {name}')
        sums.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    def test_step6_purpose_mutation_rejected(self):
        """Review round 2 (2026-12-12, owner-requested case): each step-6
        recheck record's verifier pins the record purpose. Mutating
        pairing-check.json's purpose and re-pinning SHA256SUMS - so the byte
        pin cannot mask the semantic check - must fail with the purpose
        message. The freeze record, also a step-6 recheck, joined this case
        with the freeze act."""
        for evidence in (Path('req/plans/evidence/phase9-0-step6-recheck-2026-12-11'),
                         Path('req/plans/evidence/phase9-1-freeze-recheck-2026-12-12')):
            with self.subTest(evidence=evidence.name):
                copy = self.fresh_copy(evidence)
                pairing = copy / 'pairing-check.json'
                doc = json.loads(pairing.read_text(encoding='utf-8'))
                doc['purpose'] = 'step-6-something-else'
                pairing.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
                self.repin_sums(copy)
                result = self.verify(copy, ('-O',))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('FAILED: record purpose', result.stderr)

    def test_step6_timeline_mutation_rejected(self):
        """Review round 2 (2026-12-12, owner-requested case): swapping two
        capture timestamps in a re-pinned copy must fail with the
        timeline-order message. Covers both step-6 recheck records, on every
        swap axis each record's own timestamps can detect. The 2026-12-11
        record keeps the original query-start/dependency-start swap (its two
        starts fall in different seconds, 22:18:05 and 22:18:16); the freeze
        record's dependency start falls in the same second as the query start
        (21:34:20) and the verifier compares with <=, so that swap would be a
        no-op there - its query window's own bounds (which differ) are used
        instead."""
        step6 = Path('req/plans/evidence/phase9-0-step6-recheck-2026-12-11')
        freeze = Path('req/plans/evidence/phase9-1-freeze-recheck-2026-12-12')
        cases = ((step6, 'dependency'), (step6, 'query-end'), (freeze, 'query-end'))
        for evidence, axis in cases:
            with self.subTest(evidence=evidence.name, axis=axis):
                copy = self.fresh_copy(evidence)
                pairing = copy / 'pairing-check.json'
                doc = json.loads(pairing.read_text(encoding='utf-8'))
                if axis == 'dependency':
                    doc['queryStartedAt'], doc['dependencyCheck']['startedAt'] = (
                        doc['dependencyCheck']['startedAt'], doc['queryStartedAt'])
                else:
                    doc['queryStartedAt'], doc['queryCompletedAt'] = (
                        doc['queryCompletedAt'], doc['queryStartedAt'])
                pairing.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
                self.repin_sums(copy)
                result = self.verify(copy, ('-O',))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('FAILED: capture timeline order', result.stderr)

    def test_runtime_identity_unchanged_since_2026_12_06(self):
        """The 2026-12-11 refresh, the step-6 recheck (pre-freeze candidate)
        and the freeze recheck each claim their staged native runtime, the java
        executable, the libjvm and the JDK release file are all byte-identical
        to the 2026-12-06 capture. That is a cross-directory fact, so unlike
        the relocated-copy verifier regressions above it reads the real
        committed tree rather than an isolated copy."""
        def identity(name):
            data = json.loads((REPO / 'req/plans/evidence' / name
                               / 'runtime-identity.json').read_text(encoding='utf-8'))
            return {
                'stagedFiles': {entry['path']: entry['sha256']
                                for entry in data['stagedFiles']},
                'javaExecutableSha256': data['javaExecutableSha256'],
                'libjvmSha256': data['libjvm']['sha256'],
                'jdkReleaseSha256': data['jdkRelease']['sha256'],
            }

        older = identity('phase9-0-2026-12-06')
        middle = identity('phase9-0-2026-12-11')
        step6 = identity('phase9-0-step6-recheck-2026-12-11')
        freeze = identity('phase9-1-freeze-recheck-2026-12-12')
        self.assertTrue(older['stagedFiles'], '2026-12-06 staged files present')
        self.assertEqual(middle, older, '2026-12-11 refresh unchanged since 2026-12-06')
        self.assertEqual(step6, older,
                         'step-6 recheck (pre-freeze candidate) unchanged since 2026-12-06')
        self.assertEqual(freeze, older,
                         'freeze recheck unchanged since 2026-12-06')


class QualificationEvidenceVerifierTest(unittest.TestCase):
    """Relocated-copy regressions for the WP0 qualification evidence
    directory. Its layout differs from the Phase 9.0 directories (no
    tag-cmake/), so it gets its own cases. The copy also carries the six
    committed policy files, because the verifier's policy-binding check
    reads them through the repo-root resolution (HERE.parents[3])."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.copies = 0

    def fresh_copy(self):
        self.copies += 1
        root = Path(self.temp.name) / f'qcopy{self.copies}'
        for rel in [QUALIFICATION_EVIDENCE, *QUALIFICATION_POLICIES]:
            source = REPO / rel
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)
        return root

    def verify(self, root, flags=(), extra_env=None):
        return subprocess.run(
            [sys.executable, *flags,
             str(root / QUALIFICATION_EVIDENCE / 'verify-evidence.py')],
            env={**os.environ, **(extra_env or {})}, capture_output=True,
            encoding='utf-8', timeout=30)

    def test_valid_copy_in_all_modes(self):
        root = self.fresh_copy()
        for flags, env in (
            ((), {}), (('-O',), {}), ((), {'PYTHONOPTIMIZE': '1'}),
            ((), {'LC_ALL': 'C', 'PYTHONUTF8': '0', 'PYTHONCOERCECLOCALE': '0'}),
        ):
            with self.subTest(flags=flags, env=env):
                result = self.verify(root, flags, env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('VERIFIED', result.stdout)

    def test_tampering_rejected_even_with_optimization(self):
        root = self.fresh_copy()
        path = root / QUALIFICATION_EVIDENCE / 'qwen3-0.6b-tf32-off-comparison.json'
        path.write_bytes(path.read_bytes() + b'changed\n')
        for flags, env in (((), {}), (('-O',), {}), ((), {'PYTHONOPTIMIZE': '1'})):
            with self.subTest(flags=flags, env=env):
                result = self.verify(root, flags, env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('FAILED:', result.stderr)
                self.assertNotIn('VERIFIED', result.stdout)

    def test_extra_and_nested_extra_files_rejected(self):
        for name in ('unexpected.txt', 'nested/SHA256SUMS', 'nested/extra.json'):
            with self.subTest(name=name):
                root = self.fresh_copy()
                extra = root / QUALIFICATION_EVIDENCE / name
                extra.parent.mkdir(parents=True, exist_ok=True)
                extra.write_bytes(b'extra')
                result = self.verify(root, ('-O',))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('file set mismatch', result.stderr)

    def test_missing_file_rejected(self):
        root = self.fresh_copy()
        (root / QUALIFICATION_EVIDENCE / 'archive-captures-SHA256SUMS.txt').unlink()
        result = self.verify(root, ('-O',))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('file set mismatch', result.stderr)

    def test_policy_drift_rejected(self):
        """The reports must stay bound to the committed policies: editing a
        policy copy under the wrapper, leaving the report's recorded digest
        untouched, fails the policy-binding check."""
        root = self.fresh_copy()
        policy = root / QUALIFICATION_POLICIES[0]
        policy.write_bytes(policy.read_bytes() + b'\n')
        result = self.verify(root, ('-O',))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FAILED:', result.stderr)
        self.assertIn('policy binding', result.stderr)

    def test_missing_policy_file_rejected(self):
        """A renamed or deleted policy file must fail with a named FAILED
        line, not a bare FileNotFoundError traceback (the exit code fails
        closed either way, but the message must identify the broken link)."""
        root = self.fresh_copy()
        (root / QUALIFICATION_POLICIES[0]).unlink()
        result = self.verify(root, ('-O',))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FAILED:', result.stderr)
        self.assertIn('policy file missing', result.stderr)
        self.assertNotIn('Traceback', result.stderr)

    def test_report_manifest_drift_rejected(self):
        """A coordinated edit: change a report's bytes while keeping it valid
        JSON and re-pin its SHA256SUMS entry, so only the archive-manifest
        cross-check can catch it."""
        root = self.fresh_copy()
        evidence = root / QUALIFICATION_EVIDENCE
        name = 'qwen3-0.6b-tf32-off-comparison.json'
        report = evidence / name
        data = json.loads(report.read_text(encoding='utf-8'))
        data['drift'] = True
        report.write_text(json.dumps(data), encoding='utf-8')
        sums = evidence / 'SHA256SUMS'
        lines = sums.read_text(encoding='utf-8').splitlines()
        pinned = hashlib.sha256(report.read_bytes()).hexdigest() + '  ' + name
        sums.write_text('\n'.join(
            pinned if line.endswith('  ' + name) else line
            for line in lines) + '\n', encoding='utf-8')
        result = self.verify(root, ('-O',))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FAILED:', result.stderr)
        self.assertIn('report digest vs archive manifest', result.stderr)


if __name__ == '__main__':
    unittest.main()
