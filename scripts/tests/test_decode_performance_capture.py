"""Synthetic offline capture job/assembly checks; no native imports.

Mirrors the mocked-``qualification.inputs`` pattern of
``test_decode_performance_qualification.py``: a tiny vocab-4 case exercises
``capture.py``'s job builder and assembler and ``logit_capture_worker.py``'s
pure validation helpers. Nothing here runs a model or a venv; the fixture
repository is a throwaway git repo inside the test's temp directory, because
the builder pins the producer source as the blob committed at the policy's
``code_sha``. The real artifact runs stay gated behind the native suites and a
reviewed policy.
"""

import copy
import io
import json
import os
from contextlib import redirect_stderr
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/decode-performance'))
import capture
import journal
import logit_capture_worker
import qualification


def safetensors_bytes(entries):
    """One fake safetensors file: u64-LE header length plus the JSON header.

    ``entries`` maps tensor name to dtype; data offsets are nominal because
    only the header is ever parsed.
    """
    header = {name: {'dtype': dtype, 'shape': [2], 'data_offsets': [0, 8]}
              for name, dtype in entries.items()}
    header['__metadata__'] = {'format': 'pt'}
    payload = json.dumps(header).encode('utf-8')
    return struct.pack('<Q', len(payload)) + payload


class CaptureTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # Tiny synthetic vocabulary tests the job builder and assembler, not
        # any real model's qualification.
        self.case = {'name': 'synthetic', 'role': 'dense-unquantized',
                     'revision': 'b' * 40, 'identity_claim': 'greedy',
                     'files': {'model.safetensors': {'bytes': 12, 'sha256': '1' * 64}},
                     'expected_dtype_histogram': {'F32': 1},
                     'prompts': {'vocab_size': 4, 'per_length': {
                         '32': {'ids': [0, 1] * 16}, '512': {'ids': [0, 1] * 256}}}}
        self.pins = {'protocol_sha256': '3' * 64, 'workloads_sha256': '4' * 64}
        mocked = patch.object(qualification, 'inputs', return_value=(
            {'precision_modes': [1, 0]}, {'text_cases': [self.case]}, self.pins))
        mocked.start()
        self.addCleanup(mocked.stop)
        self.policy = {'schema': qualification.POLICY_SCHEMA, 'case': 'synthetic',
                       'precision': 1, 'code_sha': 'a' * 40, **self.pins,
                       'absolute_tolerance': .125, 'relative_tolerance': 0,
                       'minimum_greedy_margin': .05, 'reviewed_by': 'fixture reviewer',
                       'reason': 'analytic test policy, not a model tolerance'}
        self.policy_path = self.root / 'policy.json'
        self.policy_path.write_bytes(journal.canonical(self.policy))
        self.policy_digest = journal.sha256(self.policy_path.read_bytes())
        self.context = qualification.context(self.case)
        # build_job verifies the pinned inventory itself, so every job built
        # against this fixture needs a real artifact directory; artifact()
        # re-pins the case's file inventory to it.
        self.artifact()

    # -- job building -------------------------------------------------------

    def git(self, repo, *arguments):
        result = subprocess.run(['git', '-C', str(repo), *arguments],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, check=True)
        return result.stdout.strip()

    def fake_repo(self, producer_contents=('worker java', 'worker python')):
        repo = self.root / 'repo'
        for rel, content in zip(capture.PRODUCER_SOURCES.values(), producer_contents):
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding='utf-8')
        if not (repo / '.git').exists():
            self.git(repo, 'init', '-q')
            self.git(repo, 'add', '-A')
            self.git(repo, '-c', 'user.name=fixture', '-c', 'user.email=fixture@invalid',
                     '-c', 'commit.gpgsign=false', 'commit', '-q', '-m', 'fixture sources')
        # The builder hashes the producer blob at the policy's code_sha, so the
        # fixture policy must bind this repository's real HEAD. Repeated calls
        # reuse the existing commit (the files are rewritten byte-identically),
        # keeping the digest stable across builds.
        self.policy['code_sha'] = self.git(repo, 'rev-parse', 'HEAD')
        self.policy_path.write_bytes(journal.canonical(self.policy))
        self.policy_digest = journal.sha256(self.policy_path.read_bytes())
        return repo

    def build(self, **overrides):
        arguments = {'case': 'synthetic', 'precision': 1, 'runtime': 'python',
                     'policy_path': self.policy_path,
                     'artifact_dir': self.root / 'artifact',
                     'output_path': self.root / 'job.json', 'repo_root': self.fake_repo()}
        arguments.update(overrides)
        return capture.build_job(arguments['case'], arguments['precision'],
                                 arguments['runtime'], arguments['policy_path'],
                                 arguments['artifact_dir'], arguments['output_path'],
                                 repo_root=arguments['repo_root'])

    def test_build_job_derives_every_field_from_the_plan_and_policy(self):
        repo = self.fake_repo()
        job = capture.build_job('synthetic', 1, 'java', self.policy_path,
                                self.root / 'artifact', self.root / 'job.json',
                                repo_root=repo)
        self.assertEqual(capture.JOB_SCHEMA, job['schema'])
        self.assertEqual('java', job['runtime'])
        self.assertEqual('synthetic', job['case'])
        self.assertEqual(1, job['precision'])
        self.assertEqual(str(self.policy_path.resolve()), job['policy_path'])
        self.assertEqual(self.policy_digest, job['policy_sha256'])
        self.assertEqual(self.policy['code_sha'], job['code_sha'])
        self.assertEqual(self.pins['protocol_sha256'], job['protocol_sha256'])
        self.assertEqual(self.pins['workloads_sha256'], job['workloads_sha256'])
        self.assertEqual('b' * 40, job['model_revision'])
        self.assertEqual(self.case['files'], job['model_files'])
        self.assertEqual({'F32': 1}, job['expected_dtype_histogram'])
        self.assertEqual(4, job['vocab_size'])
        self.assertEqual([0, 1] * 16, job['prompt_ids'])
        self.assertEqual([0, 1] * 16, job['fixed_continuation_ids'])
        self.assertEqual(str((self.root / 'artifact').resolve()), job['artifact_dir'])
        self.assertEqual(str((self.root / 'job.json').resolve()), job['output_path'])
        self.assertEqual('jmlx-models/src/test/java/se/alipsa/jmlx/models/'
                         'LogitCaptureWorker.java', job['producer_source_path'])
        self.assertEqual(capture.sha256_file(repo / job['producer_source_path']),
                         job['producer_source_sha256'])
        self.assertEqual(set(job), capture.JOB_FIELDS)

    def run_cli(self, output, capture_output):
        """Run the builder CLI; return its exit code and stderr."""
        argv = ['capture.py', 'job', '--case', 'synthetic', '--precision', '1',
                '--runtime', 'python', '--policy', str(self.policy_path),
                '--artifact-dir', str(self.root / 'artifact'),
                '--output', str(output), '--capture-output', str(capture_output),
                '--repo-root', str(self.fake_repo())]
        stderr = io.StringIO()
        with patch.object(sys, 'argv', argv), redirect_stderr(stderr):
            try:
                capture.main()
            except SystemExit as exit_:
                return (exit_.code if exit_.code is not None else 0), stderr.getvalue()
        return 0, stderr.getvalue()

    def case_insensitive_volume(self):
        probe = self.root / 'CaseAliasProbe.txt'
        probe.write_text('x', encoding='utf-8')
        try:
            alias = self.root / 'casealiasprobe.txt'
            # The exists() guard is the case-sensitive-volume answer: on
            # those volumes the differently-cased name never resolves, and
            # samefile() would raise FileNotFoundError instead of reporting
            # the volume as insensitive (CI's Linux java job hit exactly
            # that). Same shape as the normalization probe below.
            return alias.exists() and alias.samefile(probe)
        finally:
            probe.unlink(missing_ok=True)

    def normalization_insensitive_volume(self):
        composed = self.root / 'caf\u00e9-probe.txt'
        decomposed = self.root / 'cafe\u0301-probe.txt'
        composed.write_text('x', encoding='utf-8')
        try:
            return decomposed.exists() and decomposed.samefile(composed)
        finally:
            composed.unlink(missing_ok=True)

    def test_cli_writes_the_job_and_a_distinct_capture_output(self):
        # Regression: the builder once bound the job file's own path as the
        # job's output_path field, and both workers refuse an existing
        # output_path, so every same-path job was dead on arrival.
        job_file = self.root / 'capture-job.json'
        capture_file = self.root / 'capture.json'
        code, stderr = self.run_cli(job_file, capture_file)
        self.assertEqual(0, code, stderr)
        self.assertTrue(job_file.is_file())
        job = journal.decode(job_file.read_bytes())
        self.assertEqual(str(capture_file.resolve()), job['output_path'])
        # The builder must not create the capture output itself: the
        # workers' no-overwrite rule requires the path to be new at capture
        # time, and the job file necessarily exists at --output by then.
        self.assertFalse(capture_file.exists())

    def test_cli_refuses_the_same_path_for_job_and_capture_output(self):
        code, stderr = self.run_cli(self.root / 'job.json', self.root / 'job.json')
        self.assertEqual(1, code)
        self.assertIn('--capture-output', stderr)
        self.assertFalse((self.root / 'job.json').exists())

    def test_cli_refuses_existing_outputs_before_any_build_work(self):
        # Every dead-on-arrival condition the workers also refuse must fail
        # before build_job's artifact verification: patch it to explode, so
        # a reordering of the checks fails the test rather than just
        # slowing it down.
        exploding = patch.object(
            capture, 'verify_artifact',
            side_effect=AssertionError('build work ran before the refusals'))
        exploding.start()
        self.addCleanup(exploding.stop)

        job_file = self.root / 'job.json'
        job_file.write_text('keep-job', encoding='utf-8')
        code, stderr = self.run_cli(job_file, self.root / 'capture.json')
        self.assertEqual(1, code)
        self.assertIn('existing job file', stderr)
        self.assertEqual('keep-job', job_file.read_text(encoding='utf-8'))
        self.assertFalse((self.root / 'capture.json').exists())

        code, stderr = self.run_cli(self.root / 'job2.json', self.policy_path)
        self.assertEqual(1, code)
        self.assertIn('existing capture', stderr)
        self.assertFalse((self.root / 'job2.json').exists())
        # run_cli's fake_repo() rewrites policy.json immediately before the
        # CLI runs (rebinding the policy's code_sha to the fixture repo's
        # HEAD), so this assertion pins only that the builder left the
        # freshly written file untouched after reading it.
        self.assertEqual(journal.canonical(self.policy), self.policy_path.read_bytes())

        missing_parent = self.root / 'no-such-dir' / 'capture.json'
        code, stderr = self.run_cli(self.root / 'job3.json', missing_parent)
        self.assertEqual(1, code)
        self.assertIn('output parent directory missing', stderr)
        self.assertFalse((self.root / 'job3.json').exists())
        self.assertFalse(missing_parent.exists())

        missing_job_parent = self.root / 'no-such-dir' / 'job.json'
        code, stderr = self.run_cli(missing_job_parent, self.root / 'capture.json')
        self.assertEqual(1, code)
        self.assertIn('job file parent directory missing', stderr)
        self.assertFalse((self.root / 'capture.json').exists())

    def test_cli_refuses_a_symlink_alias_of_the_job_file(self):
        # A capture-output symlink naming the job-file path is refused
        # before any work by the is_symlink() guard - exists() alone would
        # read the dangling link as absent - and the operator's symlink
        # itself is not the builder's to remove. The resolve() comparison
        # still catches non-symlink spellings of one path.
        job_file = self.root / 'job.json'
        alias = self.root / 'capture-alias.json'
        alias.symlink_to(job_file)
        code, stderr = self.run_cli(job_file, alias)
        self.assertEqual(1, code)
        self.assertIn('existing capture', stderr)
        self.assertFalse(job_file.exists())
        self.assertTrue(alias.is_symlink())

    def test_cli_refuses_dangling_symlinks_before_any_build_work(self):
        # exists() follows symlinks, so a symlink whose target is missing
        # reads as absent: without the is_symlink() guards a dangling
        # --capture-output would build a job whose worker fails only at
        # link() time - after the whole capture - and a dangling --output
        # would fail only in write_job's exclusive open, after the artifact
        # verification had hashed the checkpoint. Both refusals must happen
        # before any work; the exploding verify_artifact makes a reordering
        # fail the test, and the operator's symlinks are not the builder's
        # to remove.
        exploding = patch.object(
            capture, 'verify_artifact',
            side_effect=AssertionError('build work ran before the refusals'))
        exploding.start()
        self.addCleanup(exploding.stop)

        capture_link = self.root / 'capture-link.json'
        capture_link.symlink_to(self.root / 'elsewhere' / 'nowhere.json')
        code, stderr = self.run_cli(self.root / 'job.json', capture_link)
        self.assertEqual(1, code)
        self.assertIn('existing capture', stderr)
        self.assertFalse((self.root / 'job.json').exists())
        self.assertTrue(capture_link.is_symlink())

        job_link = self.root / 'job-link.json'
        job_link.symlink_to(self.root / 'elsewhere' / 'nowhere-job.json')
        code, stderr = self.run_cli(job_link, self.root / 'capture.json')
        self.assertEqual(1, code)
        self.assertIn('existing job file', stderr)
        self.assertFalse((self.root / 'capture.json').exists())
        self.assertTrue(job_link.is_symlink())

    def test_builder_reports_a_concurrently_appeared_capture_as_such(self):
        # The post-write check must confirm the alias before naming it: a
        # capture file another process creates between the pre-checks and
        # write_job is not a volume alias. The job is dead on arrival either
        # way (every worker refuses an existing output_path), so the builder
        # removes its own job file, leaves the other process's file
        # untouched, and reports which of the two happened.
        capture_file = self.root / 'capture.json'
        real_write_job = capture.write_job

        def write_then_race(job, output_path):
            real_write_job(job, output_path)
            capture_file.write_text('another process', encoding='utf-8')

        job_file = self.root / 'job.json'
        with patch.object(capture, 'write_job', side_effect=write_then_race):
            code, stderr = self.run_cli(job_file, capture_file)
        self.assertEqual(1, code)
        self.assertIn('concurrently', stderr)
        self.assertFalse(job_file.exists())
        self.assertEqual('another process', capture_file.read_text(encoding='utf-8'))

    def test_builder_refuses_a_dangling_symlink_created_during_the_build(self):
        # The post-write check must look at is_symlink() too, not just
        # exists(): a symlink to a missing file created at the capture path
        # during the build reads as absent, and the builder would exit 0,
        # the workers' validation would pass, and they would fail only at
        # link() time - after the whole capture. The job file is removed
        # and the operator's symlink is left in place.
        capture_link = self.root / 'capture.json'
        real_write_job = capture.write_job

        def write_then_race(job, output_path):
            real_write_job(job, output_path)
            capture_link.symlink_to(self.root / 'nowhere.json')

        job_file = self.root / 'job.json'
        with patch.object(capture, 'write_job', side_effect=write_then_race):
            code, stderr = self.run_cli(job_file, capture_link)
        self.assertEqual(1, code)
        self.assertIn('concurrently', stderr)
        self.assertFalse(job_file.exists())
        self.assertTrue(capture_link.is_symlink())

    def test_builder_removes_the_job_file_when_the_capture_path_vanishes(self):
        # The microsecond window between the post-write check and its stat:
        # if the capture path disappears before samefile() runs, samefile()
        # raises FileNotFoundError, and without the guard the general
        # handler would exit 1 with a bare errno and leave the job file
        # behind. The refusal is neutral - the path "changed during the
        # build (appeared concurrently, or could not be confirmed)" - and
        # names no file that is not there; the job file is still removed,
        # so the README's removal promise holds in every case.
        capture_file = self.root / 'capture.json'
        real_write_job = capture.write_job
        real_samefile = type(capture_file).samefile

        def write_then_race(job, output_path):
            real_write_job(job, output_path)
            capture_file.write_text('x', encoding='utf-8')

        def vanish(self_, other):
            capture_file.unlink()
            return real_samefile(self_, other)

        job_file = self.root / 'job.json'
        with patch.object(capture, 'write_job', side_effect=write_then_race), \
                patch.object(type(capture_file), 'samefile', vanish):
            code, stderr = self.run_cli(job_file, capture_file)
        self.assertEqual(1, code)
        self.assertIn('changed during the build', stderr)
        self.assertNotIn('untouched', stderr)
        self.assertFalse(job_file.exists())
        self.assertFalse(capture_file.exists())

    def test_cli_refuses_different_spellings_of_the_same_path(self):
        # The resolve() comparison still has to catch aliases that are
        # neither leaf symlinks (refused earlier by is_symlink()) nor
        # case/Unicode variants: a '..' spelling and a symlinked parent
        # directory both normalize to one path that string comparison
        # cannot see.
        (self.root / 'sub').mkdir()
        code, stderr = self.run_cli(self.root / 'job.json',
                                    self.root / 'sub' / '..' / 'job.json')
        self.assertEqual(1, code)
        self.assertIn('--capture-output', stderr)
        self.assertFalse((self.root / 'job.json').exists())

        realdir = self.root / 'realdir'
        realdir.mkdir()
        linkdir = self.root / 'linkdir'
        linkdir.symlink_to(realdir)
        code, stderr = self.run_cli(linkdir / 'job.json', realdir / 'job.json')
        self.assertEqual(1, code)
        self.assertIn('--capture-output', stderr)
        self.assertFalse((realdir / 'job.json').exists())

    def test_cli_refuses_a_case_only_alias_of_the_job_file(self):
        # APFS (the capture platform's default volume) is
        # case-insensitive: two spellings differing only in case name one
        # file, which resolve()'s string comparison cannot see. The
        # post-write check must catch it and leave no job file behind.
        if not self.case_insensitive_volume():
            self.skipTest('volume is case-sensitive; the alias is not observable')
        code, stderr = self.run_cli(self.root / 'Job.json', self.root / 'job.json')
        self.assertEqual(1, code)
        self.assertIn('alias', stderr)
        self.assertFalse((self.root / 'Job.json').exists())
        self.assertFalse((self.root / 'job.json').exists())

    def test_cli_refuses_a_unicode_normalization_alias_of_the_job_file(self):
        # An APFS volume may also be normalization-insensitive, where an
        # NFC and an NFD spelling of one name find the same file.
        if not self.normalization_insensitive_volume():
            self.skipTest('volume is normalization-sensitive; the alias is not observable')
        composed = self.root / 'caf\u00e9-alias.json'
        decomposed = self.root / 'cafe\u0301-alias.json'
        code, stderr = self.run_cli(composed, decomposed)
        self.assertEqual(1, code)
        self.assertIn('alias', stderr)
        self.assertFalse(composed.exists())
        self.assertFalse(decomposed.exists())

    def test_build_job_refuses_runtime_case_precision_and_policy_mismatches(self):
        for overrides, pattern in (
                ({'runtime': 'rust'}, 'runtime must be one of'),
                ({'case': 'other'}, 'differs from the policy case'),
                ({'precision': 0}, 'integer the reviewed policy binds'),
                ({'precision': True}, 'integer the reviewed policy binds'),
                ({'policy_path': self.root / 'missing.json'}, 'No such file'),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(
                    (ValueError, OSError), pattern):
                self.build(**overrides)
        symlink = self.root / 'policy-link.json'
        symlink.symlink_to(self.policy_path)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            self.build(policy_path=symlink)

    def test_build_job_refuses_a_draft_policy_attestation(self):
        # The frozen validate_policy only requires non-empty reviewed_by/reason text, so the
        # draft markers are the builder's own guard: until the approval commit rewrites both
        # fields (changing the bytes and the policy_sha256), no job may be built. The check
        # strips whitespace and ignores case, so capitalized/padded variants are refused too.
        for field, value, pattern in (
                ('reviewed_by', 'pending - someone attests in the approval commit',
                 'draft attestation'),
                ('reviewed_by', '  PENDING - late attestation', 'draft attestation'),
                ('reviewed_by', '\u00a0pending - late attestation', 'draft attestation'),
                ('reviewed_by', '\u0085\u2007\u202fpending - late attestation',
                 'draft attestation'),
                ('reason', 'Draft for review - not yet human-reviewed', 'draft marker'),
                ('reason', ' draft for review', 'draft marker')):
            draft = dict(self.policy)
            draft[field] = value
            path = self.root / f'draft-{field}.json'
            path.write_bytes(journal.canonical(draft))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, pattern):
                self.build(policy_path=path)

    def test_build_job_hashes_the_producer_source_at_the_policy_code_sha(self):
        # The builder pins the blob committed at the policy's code_sha, so the
        # documented rule is self-enforcing: repo_root must be a git checkout
        # whose history contains that commit, and the builder's own working
        # tree never enters the pin.
        empty = self.root / 'empty-repo'
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, 'not found at'):
            capture.build_job('synthetic', 1, 'python', self.policy_path,
                              self.root / 'artifact', self.root / 'job.json',
                              repo_root=empty)
        repo = self.fake_repo()
        # A commit absent from the history is refused by name.
        unknown = dict(self.policy, code_sha='0' * 40)
        unknown_path = self.root / 'unknown-sha.json'
        unknown_path.write_bytes(journal.canonical(unknown))
        with self.assertRaisesRegex(ValueError, 'not found at'):
            capture.build_job('synthetic', 1, 'python', unknown_path,
                              self.root / 'artifact', self.root / 'job.json',
                              repo_root=repo)
        # The producer pin resolves before the artifact is verified: a repo
        # missing code_sha is refused by name without hashing the checkpoint,
        # even when the artifact directory is also absent.
        with self.assertRaisesRegex(ValueError, 'not found at'):
            capture.build_job('synthetic', 1, 'python', unknown_path,
                              self.root / 'no-such-artifact', self.root / 'job.json',
                              repo_root=repo)
        # A modified working tree does not change the pin: the job names the
        # committed blob's digest, the bytes the workers re-hash from their
        # clean capture checkout at code_sha.
        (repo / capture.PRODUCER_SOURCES['python']).write_text(
            'drifted worker', encoding='utf-8')
        job = capture.build_job('synthetic', 1, 'python', self.policy_path,
                                self.root / 'artifact', self.root / 'job.json',
                                repo_root=repo)
        self.assertEqual(journal.sha256(b'worker python'), job['producer_source_sha256'])

    def test_build_job_verifies_the_artifact_against_the_pinned_inventory(self):
        # The job builder verifies the pinned inventory itself (the workers
        # re-verify it at capture time), so a job can never be built for a
        # missing, wrong or drifted checkpoint.
        with self.assertRaisesRegex(ValueError, 'artifact_dir does not exist'):
            capture.build_job('synthetic', 1, 'python', self.policy_path,
                              self.root / 'no-such-artifact', self.root / 'job.json',
                              repo_root=self.fake_repo())
        empty = self.root / 'empty-artifact'
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, 'checkpoint file missing'):
            capture.build_job('synthetic', 1, 'python', self.policy_path,
                              empty, self.root / 'job.json',
                              repo_root=self.fake_repo())
        directory = self.artifact(count=1)
        # Drift after the pin was recorded: the digest no longer matches.
        (directory / 'model.safetensors').write_bytes(b'tampered payload')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            capture.build_job('synthetic', 1, 'python', self.policy_path,
                              directory, self.root / 'job.json',
                              repo_root=self.fake_repo())

    def test_worker_import_leaves_no_tool_directory_on_sys_path(self):
        # capture.py and qualification.py prepend the tool directory when they
        # are imported, and git status does not list ignored files: a stray
        # ignored module there (say, numpy.py) would shadow real packages for
        # the worker's native imports. The worker removes every tool-directory
        # entry once the siblings are loaded. Checked in a fresh isolated
        # interpreter, because the test process itself has the tool directory
        # on sys.path for unrelated reasons.
        worker = Path(capture.__file__).resolve().parent / 'logit_capture_worker.py'
        script = (
            'import importlib.util, pathlib, sys\n'
            f'spec = importlib.util.spec_from_file_location("logit_capture_worker", {str(worker)!r})\n'
            'module = importlib.util.module_from_spec(spec)\n'
            'sys.modules["logit_capture_worker"] = module\n'
            'spec.loader.exec_module(module)\n'
            'tool = str(pathlib.Path(module.__file__).resolve().parent)\n'
            'print("CLEAN" if tool not in sys.path else "LEAKED: " + tool)\n'
        )
        result = subprocess.run([sys.executable, '-I', '-c', script],
                                capture_output=True, text=True, check=True)
        self.assertEqual('CLEAN', result.stdout.strip(), result.stderr)

    # -- artifact verification ------------------------------------------------

    def artifact(self, dtype='F32', count=1):
        directory = self.root / 'artifact'
        directory.mkdir(exist_ok=True)
        payload = safetensors_bytes({f'layer.{index}.weight': dtype
                                     for index in range(count)})
        (directory / 'model.safetensors').write_bytes(payload)
        self.case['files'] = {'model.safetensors': {
            'bytes': len(payload), 'sha256': journal.sha256(payload)}}
        return directory

    def test_verify_artifact_accepts_the_pinned_inventory(self):
        directory = self.artifact(count=2)
        self.assertEqual({'F32': 2},
                         capture.verify_artifact(self.case['files'], directory,
                                                 {'F32': 2}))

    def test_verify_artifact_refuses_digest_size_set_and_histogram_drift(self):
        directory = self.artifact(count=2)
        pins = self.case['files']
        payload = (directory / 'model.safetensors').read_bytes()
        (directory / 'model.safetensors').write_bytes(payload[:-1] + b'\x00')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            capture.verify_artifact(pins, directory, {'F32': 2})
        (directory / 'model.safetensors').write_bytes(payload)
        (directory / 'extra.safetensors').write_bytes(safetensors_bytes({'x': 'F32'}))
        with self.assertRaisesRegex(ValueError, 'safetensors set differs'):
            capture.verify_artifact(pins, directory, {'F32': 2})
        (directory / 'extra.safetensors').unlink()
        with self.assertRaisesRegex(ValueError, 'dtype histogram'):
            capture.verify_artifact(pins, directory, {'U32': 2})
        with self.assertRaisesRegex(ValueError, 'size mismatch'):
            capture.verify_artifact({'model.safetensors': {**pins['model.safetensors'],
                                                           'bytes': 99}},
                                    directory, {'F32': 2})
        # Strict int parity with the Java worker's 64-bit size comparison: a
        # float or bool size pin is a malformed pin, not a coerced comparison.
        for coerced in (float(pins['model.safetensors']['bytes']), True):
            with self.assertRaisesRegex(ValueError, 'size pin must be an integer'):
                capture.verify_artifact({'model.safetensors': {
                    **pins['model.safetensors'], 'bytes': coerced}},
                    directory, {'F32': 2})
        with self.assertRaisesRegex(ValueError, 'checkpoint file missing'):
            capture.verify_artifact({'model-00001-of-00001.safetensors': {
                'bytes': 1, 'sha256': '0' * 64}}, directory, {'F32': 2})

    # -- capture assembly ------------------------------------------------------

    def row(self, winner):
        # One clear winner per row: first-maximum is unambiguous and the
        # top-2 margin is always 2.0, far above the inherited 0.05 bound.
        return [1.0 if index == winner else -1.0 for index in range(4)]

    def rows(self, count, start):
        return [self.row((start + index) % 4) for index in range(count)]

    def attestation(self, **overrides):
        value = {'model_revision': self.case['revision'],
                 'model_files': copy.deepcopy(self.case['files']),
                 'stored_dtype_histogram': {'F32': 1},
                 'runtime_version': 'fixture version',
                 'producer_source_sha256': '2' * 64, 'dirty': False}
        value.update(overrides)
        return value

    def assemble(self, **overrides):
        arguments = {'runtime': 'java', 'case': self.case, 'policy': self.policy,
                     'policy_digest': self.policy_digest, 'attestation': self.attestation(),
                     'context': self.context, 'prefill_row': self.row(0),
                     'fixed_step_rows': self.rows(32, 1),
                     'greedy_step_rows': self.rows(15, 2)}
        arguments.update(overrides)
        return capture.assemble_capture(arguments['runtime'], arguments['case'],
                                        arguments['policy'], arguments['policy_digest'],
                                        arguments['attestation'], arguments['context'],
                                        arguments['prefill_row'], arguments['fixed_step_rows'],
                                        arguments['greedy_step_rows'])

    def test_assembled_capture_passes_the_frozen_verifier(self):
        document = self.assemble()
        # The frozen verifier's own rules, including the prefill-equality and
        # first-maximum recomputation.
        qualification.validate_capture(document, 'java', self.case, self.policy,
                                       self.policy_digest)
        self.assertIs(document['fixed_logits'][0], document['greedy_logits'][0])
        self.assertEqual([capture.first_maximum(row) for row in document['greedy_logits']],
                         document['greedy_tokens'])
        self.assertEqual({'argmax_id': 0, 'top2_margin': 2},
                         qualification.logit_rows(document['greedy_logits'], 16, 4)[0])
        # A matching python capture compares exactly, and the comparison never
        # accepts a baseline.
        other = self.assemble(runtime='python')
        result = qualification.compare(self.policy, document, other, self.policy_digest)
        self.assertTrue(result['fixed_logits_within_tolerance'])
        self.assertTrue(result['greedy_tokens_exact'])
        self.assertTrue(result['matched_greedy_checks_passed'])
        self.assertEqual('pending', result['qualification_status'])
        self.assertFalse(result['baseline_eligible'])
        self.assertFalse(result['default_enablement'])

    def test_assemble_capture_refuses_wrong_shapes_and_attestations(self):
        for overrides, pattern in (
                ({'runtime': 'rust'}, 'runtime must be one of'),
                ({'fixed_step_rows': self.rows(31, 1)}, '32 post-prefill rows'),
                ({'greedy_step_rows': self.rows(14, 2)}, '15 post-prefill rows'),
                ({'prefill_row': [4.0, 1.0, -1.0]}, 'vocabulary row required'),
                ({'fixed_step_rows': [[1.0, 2.0, float('nan'), 4.0]] + self.rows(31, 1)},
                 'non-finite logit'),
                ({'attestation': self.attestation(dirty=True)}, 'clean'),
                ({'attestation': self.attestation(model_revision='0' * 40)}, 'model revision'),
                ({'attestation': self.attestation(model_files={})}, 'file inventory'),
                ({'attestation': self.attestation(stored_dtype_histogram={'U32': 1})},
                 'dtype inventory'),
                ({'attestation': self.attestation(runtime_version='')}, 'runtime version'),
                ({'attestation': self.attestation(producer_source_sha256='bad')}, 'SHA-256'),
        ):
            with self.subTest(overrides=sorted(overrides)), self.assertRaisesRegex(
                    ValueError, pattern):
                self.assemble(**overrides)

    # -- job/capture writing ---------------------------------------------------

    def test_write_job_is_exclusive_and_leaves_no_partial_file(self):
        job = self.build()
        output = self.root / 'job.json'
        capture.write_job(job, output)
        self.assertEqual(job, json.loads(output.read_text(encoding='utf-8')))
        before = output.read_bytes()
        with self.assertRaises(FileExistsError):
            capture.write_job(job, output)
        self.assertEqual(before, output.read_bytes())

        original = Path.open

        class PartialStream:
            def __init__(self, stream):
                self.stream = stream

            def write(self, data):
                self.stream.write(data[:8])
                self.stream.flush()
                raise OSError(28, 'No space left on device')

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self.stream.close()
                return False

        def patched_open(path, mode='r', *args, **kwargs):
            stream = original(path, mode, *args, **kwargs)
            return PartialStream(stream) if mode == 'x' and path == output else stream

        output.unlink()
        with patch.object(Path, 'open', patched_open):
            with self.assertRaises(OSError):
                capture.write_job(job, output)
        self.assertFalse(output.exists())
        # The rerun to the same path is no longer blocked by a leftover file.
        capture.write_job(job, output)
        self.assertTrue(output.exists())

    def test_write_capture_is_exclusive_and_cleans_up_its_temp_file(self):
        document = self.assemble()
        output = self.root / 'capture.json'
        logit_capture_worker.write_capture(document, output)
        self.assertEqual(document, json.loads(output.read_text(encoding='utf-8')))
        before = output.read_bytes()
        with self.assertRaisesRegex(ValueError, 'refusing to overwrite'):
            logit_capture_worker.write_capture(document, output)
        self.assertEqual(before, output.read_bytes())
        self.assertEqual([], list(self.root.glob('.capture.json.tmp.*')))

    def test_write_capture_refuses_a_preplaced_temp_file_and_leaves_it_intact(self):
        document = self.assemble()
        output = self.root / 'capture.json'
        temp = self.root / f'.capture.json.tmp.{os.getpid()}'
        # A pre-placed symlink at the predictable temp name: the refused call
        # must neither write through it nor delete it, and its target must keep
        # its own content.
        target = self.root / 'symlink-target.json'
        target.write_text('sentinel', encoding='utf-8')
        temp.symlink_to(target)
        with self.assertRaisesRegex(ValueError, 'refusing to write through an existing temp path'):
            logit_capture_worker.write_capture(document, output)
        self.assertTrue(temp.is_symlink())
        self.assertEqual(target, temp.readlink())
        self.assertEqual('sentinel', target.read_text(encoding='utf-8'))
        self.assertFalse(output.exists())
        # Same refusal for a pre-placed regular file at the temp name.
        temp.unlink()
        temp.write_text('preplaced', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'refusing to write through an existing temp path'):
            logit_capture_worker.write_capture(document, output)
        self.assertEqual('preplaced', temp.read_text(encoding='utf-8'))
        self.assertFalse(output.exists())
        # The rerun to the same output path is still possible once the temp
        # name is free again.
        temp.unlink()
        logit_capture_worker.write_capture(document, output)
        self.assertEqual(document, json.loads(output.read_text(encoding='utf-8')))

    # -- worker job validation helpers ------------------------------------------

    def test_worker_shape_check_accepts_the_built_job_and_refuses_mutations(self):
        job = self.build()
        self.assertEqual(1, logit_capture_worker.check_job_shape(job))
        mutations = [
            lambda j: j.__setitem__('schema', 'other'),
            lambda j: j.__setitem__('runtime', 'java'),
            lambda j: j.pop('output_path'),
            lambda j: j.__setitem__('extra', 1),
            lambda j: j.__setitem__('precision', True),
            lambda j: j.__setitem__('precision', 2),
            lambda j: j['prompt_ids'].__setitem__(0, 4),
            lambda j: j['prompt_ids'].__setitem__(0, True),
            lambda j: j['fixed_continuation_ids'].pop(),
            lambda j: j.__setitem__('vocab_size', 0),
            lambda j: j.__setitem__('model_files', {}),
            lambda j: j['expected_dtype_histogram'].__setitem__('F32', True),
            lambda j: j.__setitem__('code_sha', ''),
        ]
        for mutation in mutations:
            mutated = copy.deepcopy(job)
            mutation(mutated)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                logit_capture_worker.check_job_shape(mutated)

    def test_worker_policy_binding_refuses_drift(self):
        job = self.build()
        logit_capture_worker.check_job_matches_policy(job, self.policy, self.pins)
        for key, value in (('case', 'other'), ('precision', 0), ('code_sha', '0' * 40),
                           ('workloads_sha256', '0' * 64), ('protocol_sha256', '0' * 64)):
            mutated = {**job, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                logit_capture_worker.check_job_matches_policy(mutated, self.policy, self.pins)

    def test_worker_policy_binding_refuses_a_draft_attestation(self):
        # The worker enforces the same draft guard as the builder, so a hand-written job
        # pointing at a draft policy file cannot capture either.
        job = self.build()
        for field, value, pattern in (
                ('reviewed_by', 'pending - someone attests in the approval commit',
                 'draft attestation'),
                ('reason', 'Draft for review - not yet human-reviewed', 'draft marker')):
            draft = dict(self.policy)
            draft[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, pattern):
                logit_capture_worker.check_job_matches_policy(job, draft, self.pins)

    def test_worker_plan_binding_refuses_drift(self):
        job = self.build()
        logit_capture_worker.check_job_matches_plan(job, self.case, self.context)
        for mutation in ({'prompt_ids': [0, 2] * 16}, {'vocab_size': 8},
                         {'model_revision': '0' * 40}, {'model_files': {}},
                         {'expected_dtype_histogram': {'U32': 1}},
                         {'fixed_continuation_ids': [1, 0] * 16}):
            mutated = {**job, **mutation}
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                logit_capture_worker.check_job_matches_plan(mutated, self.case, self.context)

    def test_first_maximum_matches_the_verifier_expression(self):
        # qualification.logit_rows keeps the lowest index on exact ties via
        # max(range(vocab), key=row.__getitem__); first_maximum must agree.
        rows = [[4, 1, -1, 0], [1, 4, 4, 0], [0, 0, 0, 0], [-2, -2, 3, -2],
                [1.5, 2.5, 2.5, 2.4999999], [-1.0, -1.0, -1.0, -1.0]]
        for row in rows:
            self.assertEqual(max(range(len(row)), key=row.__getitem__),
                             capture.first_maximum(row))


if __name__ == '__main__':
    unittest.main()