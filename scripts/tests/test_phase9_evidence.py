"""Verifier regressions run in Linux CI; direct command (Python 3.9+):

python3 scripts/tests/test_phase9_evidence.py
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = Path('req/plans/evidence/phase9-0-2026-12-06')


class EvidenceVerifierTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.copy = Path(self.temp.name) / EVIDENCE
        shutil.copytree(REPO / EVIDENCE, self.copy)

    def verify(self, flags=(), extra_env=None):
        return subprocess.run(
            [sys.executable, *flags, str(self.copy / 'verify-evidence.py')],
            env={**os.environ, **(extra_env or {})}, capture_output=True,
            encoding='utf-8', timeout=30)

    def test_valid_relocated_copy_in_all_modes(self):
        for flags, env in (
            ((), {}), (('-O',), {}), ((), {'PYTHONOPTIMIZE': '1'}),
            ((), {'LC_ALL': 'C', 'PYTHONUTF8': '0', 'PYTHONCOERCECLOCALE': '0'}),
        ):
            with self.subTest(flags=flags, env=env):
                result = self.verify(flags, env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('VERIFIED', result.stdout)

    def test_tampering_rejected_even_with_optimization(self):
        path = self.copy / 'tag-cmake/v0.8.0.txt'
        path.write_bytes(path.read_bytes() + b'changed\n')
        for flags, env in (((), {}), (('-O',), {}), ((), {'PYTHONOPTIMIZE': '1'})):
            with self.subTest(flags=flags, env=env):
                result = self.verify(flags, env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('FAILED:', result.stderr)
                self.assertNotIn('VERIFIED', result.stdout)

    def test_extra_files_including_nested_manifest_rejected(self):
        for name in ('unexpected.txt', 'tag-cmake/SHA256SUMS'):
            with self.subTest(name=name):
                path = self.copy / name
                try:
                    path.write_bytes(b'extra')
                    result = self.verify(('-O',))
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('file set mismatch', result.stderr)
                finally:
                    path.unlink()

    def test_missing_file_rejected(self):
        (self.copy / 'tag-cmake/v0.8.0.txt').unlink()
        result = self.verify(('-O',))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('file set mismatch', result.stderr)


if __name__ == '__main__':
    unittest.main()
