"""Verifier regressions run in Linux CI; direct command (Python 3.9+):

python3 scripts/tests/test_phase9_evidence.py
"""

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

    def test_runtime_identity_unchanged_since_2026_12_06(self):
        """The 2026-12-11 refresh claims its staged native runtime, the java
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
        newer = identity('phase9-0-2026-12-11')
        self.assertTrue(older['stagedFiles'], '2026-12-06 staged files present')
        self.assertEqual(newer, older, 'runtime identity unchanged since 2026-12-06')


if __name__ == '__main__':
    unittest.main()
