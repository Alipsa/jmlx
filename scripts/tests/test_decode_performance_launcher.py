"""Offline POSIX launcher/ledger/worker-envelope regressions; Python 3.9+."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/decode-performance'))
import budget
import launcher
import protocol
import worker

OBSERVE = launcher.observe


class LauncherTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.environment = patch.dict(os.environ,
                                      {k: v for k, v in os.environ.items()
                                       if k != 'MLX_DISABLE_COMPILE'}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        runtime = patch.object(launcher, 'preflight_runtime')
        runtime.start()
        self.addCleanup(runtime.stop)
        observations = patch.object(launcher, 'observe', return_value=[{'fixture': True}])
        observations.start()
        self.addCleanup(observations.stop)
        (self.root / 'classpath.txt').write_text('fixture-classpath', encoding='utf-8')
        self.spec = {'schema': 'jmlx-decode-performance-launch-1', 'purpose': 'preparatory',
                     'session': 1, 'precision': 1, 'output': str(self.root / 'session'),
                     'budget_ledger': str(self.root / 'budget.json'),
                     'java_executable': sys.executable,
                     'java_classpath_file': str(self.root / 'classpath.txt'),
                     'artifact_dirs': {case['name']: str(self.root)
                                       for case in protocol.load_protocol()[1]['text_cases']}}

    def fake_worker(self, path, deadline):
        job = protocol.read_json(path)
        legacy = job['legacy_job']
        kinds = ['first'] + ['warmup'] * 5 + ['measured'] * 20
        raw = {'schema': 'jmlx-decode-baseline-1', 'worker': {
            'runtime': 'python' if job['identity']['arm'] == 'P' else 'java',
            'status': 'ok', 'failure_reason': None,
            **{key: legacy[key] for key in ('adapter', 'case', 'prompt_length', 'mode')},
            'identity': {'manifest_sha256': legacy['manifest_sha256'],
                         'precision_env': 'MLX_ENABLE_TF32=' + legacy['precision_env'],
                         'instrumented': False},
            'requests': [{'index': i, 'kind': kind, 'emitted': 128, 'tokens': [1] * 128,
                          'finish_reason': 'controlled-max-tokens', 'prime_excluded': True,
                          'ttft_s': 1.0, 'prefill_s': 1.0, 'streaming_decode_tps': 1.0,
                          'full_generation_s': 2.0} for i, kind in enumerate(kinds)]}}
        budget.atomic_json(path.parent / 'raw/report.json', raw)
        envelope = {'schema': 'jmlx-decode-performance-worker-report-1',
                    'job_sha256': worker.digest(path),
                    **{key: job[key] for key in ('identity', 'predecessor', 'worker_order',
                                                 'precision_env', 'session',
                                                 'session_plan_sha256', 'worker_index')},
                    'compile_environment': {'present': False, 'value': None}, 'exit_code': 0,
                    'raw_report': 'raw/report.json',
                    'raw_report_sha256': worker.digest(path.parent / 'raw/report.json')}
        budget.atomic_json(path.parent / 'worker-report.json', envelope)
        return 0

    def test_complete_session_and_legacy_contract(self):
        report = launcher.launch(self.spec, starter=self.fake_worker)
        self.assertEqual('transport-complete', report['status'])
        self.assertEqual('pending', report['qualification_status'])
        self.assertEqual(108, len(report['workers']))
        self.assertIsNone(report['workers'][0]['predecessor'])
        for previous, current in zip(report['workers'], report['workers'][1:]):
            self.assertEqual(previous['identity'], current['predecessor'])
        job = protocol.read_json(self.root / 'session/worker-000/job.json')
        self.assertEqual(1800, job['legacy_job']['timeout_s'])
        self.assertEqual({'first': 1, 'warmups': 5, 'measured': 20}, job['legacy_job']['requests'])
        ledger = protocol.read_json(self.root / 'budget.json')
        self.assertEqual('finished', ledger['entries'][0]['state'])
        self.assertEqual('shared_other', ledger['entries'][0]['bucket'])
        self.assertGreater(ledger['entries'][0]['charged_seconds'], 0)

    def test_failures_stop_without_starting_next_worker(self):
        variants = ('exit', 'missing', 'wrong-identity', 'tamper', 'short', 'null', 'nan')
        for variant in variants:
            with self.subTest(variant=variant):
                spec = copy.deepcopy(self.spec)
                spec['output'] = str(self.root / variant)
                calls = []

                def fail(path, deadline):
                    calls.append(path)
                    if variant == 'exit':
                        return 7
                    if variant == 'missing':
                        return 0
                    self.fake_worker(path, deadline)
                    envelope_path = path.parent / 'worker-report.json'
                    if variant == 'wrong-identity':
                        envelope = protocol.read_json(envelope_path)
                        envelope['identity']['arm'] = 'P'
                        budget.atomic_json(envelope_path, envelope)
                    elif variant == 'tamper':
                        with (path.parent / 'raw/report.json').open('ab') as stream:
                            stream.write(b' ')
                    else:
                        raw = protocol.read_json(path.parent / 'raw/report.json')
                        if variant == 'short':
                            raw['worker']['requests'].pop()
                        elif variant == 'null':
                            raw['worker']['requests'][0]['ttft_s'] = None
                        else:
                            raw['worker']['requests'][0]['ttft_s'] = float('nan')
                        (path.parent / 'raw/report.json').write_text(
                            json.dumps(raw), encoding='utf-8')
                        envelope = protocol.read_json(envelope_path)
                        envelope['raw_report_sha256'] = worker.digest(
                            path.parent / 'raw/report.json')
                        budget.atomic_json(envelope_path, envelope)
                    return 0

                report = launcher.launch(spec, starter=fail)
                self.assertEqual(1, len(calls))
                self.assertEqual('incomplete', report['status'])
                self.assertEqual('failed', report['workers'][0]['status'])
                self.assertEqual('not-started', report['workers'][1]['status'])

    def test_deadlines_include_inflight_worker_and_stop_session(self):
        # Worker: 1800; cell: 14400; session: 43200. Advance a fake monotonic clock.
        for step, expected_count in ((1801, 1), (1300, 12), (1000, 44)):
            with self.subTest(step=step):
                now = [100.0]
                calls = []
                spec = copy.deepcopy(self.spec)
                spec['output'] = str(self.root / f'deadline-{step}')

                def slow(path, deadline):
                    calls.append(deadline)
                    now[0] += step
                    return self.fake_worker(path, deadline)

                report = launcher.launch(spec, starter=slow, clock=lambda: now[0])
                self.assertEqual(expected_count, len(calls))
                self.assertEqual('incomplete', report['status'])
                self.assertIn('deadline', report['workers'][expected_count - 1]['failure'])

    def test_pilot_reverses_selected_cell_and_is_never_qualified(self):
        self.spec.update(pilot_cell='qwen3-8b-4bit/2048', session=2, precision=0)
        report = launcher.launch(self.spec, starter=self.fake_worker)
        self.assertEqual(12, len(report['workers']))
        self.assertEqual('P', report['workers'][0]['identity']['arm'])
        self.assertIsNone(report['workers'][0]['predecessor'])
        self.assertEqual('pending', report['qualification_status'])

    def test_abandoned_reservation_and_lock(self):
        limits = protocol.load_protocol()[0]['reservation_budget_seconds']
        ledger = self.root / 'abandoned.json'
        with budget.Budget(ledger, limits) as journal:
            reservation = journal.reserve('shared_other', limits['shared_other'], 'fixture')
            with self.assertRaises(BlockingIOError):
                with budget.Budget(ledger, limits):
                    pass
            self.assertEqual(limits['shared_other'], reservation['charged_seconds'])
        with budget.Budget(ledger, limits) as journal:
            with self.assertRaisesRegex(ValueError, 'unresolved reservation'):
                journal.reserve('shared_other', 1, 'retry')
        self.assertEqual('reserved', protocol.read_json(ledger)['entries'][0]['state'])

    def test_total_exhaustion_after_charged_cleanup_overrun(self):
        limits = {'baseline': 5, 'comparison': 5, 'shared_other': 5, 'total': 15}
        ledger = self.root / 'exhausted.json'
        with budget.Budget(ledger, limits) as journal:
            for bucket, charge in (('baseline', 6), ('comparison', 5), ('shared_other', 4)):
                # Completed-run fixtures; one previous teardown ran a second over its allowance.
                journal.document['entries'].append({'bucket': bucket, 'state': 'finished',
                                                    'reserved_seconds': 5,
                                                    'charged_seconds': charge})
            budget.atomic_json(ledger, journal.document)
        with budget.Budget(ledger, limits) as journal:
            with self.assertRaisesRegex(ValueError, 'exhausted'):
                journal.reserve('shared_other', 1, 'retry')

    def test_host_observation_deadline_records_missing_without_starting_probes(self):
        with patch.object(launcher.subprocess, 'run') as command:
            observations = OBSERVE(0)
            command.assert_not_called()
        self.assertEqual(6, len(observations))
        self.assertTrue(all('missing' in observation for observation in observations))

    def test_retry_charges_same_ledger_and_remaining_budget_caps_deadline(self):
        limits = protocol.load_protocol()[0]['reservation_budget_seconds']
        ledger = Path(self.spec['budget_ledger'])
        with budget.Budget(ledger, limits) as journal:
            journal.reserve('shared_other', limits['shared_other'] - 1, 'earlier-run')
            # Fixture for a previous normally completed long reservation, without waiting hours.
            journal.entry['state'] = 'finished'
            budget.atomic_json(ledger, journal.document)
        deadlines = []

        def observe(path, deadline):
            deadlines.append(deadline)
            return 5

        launcher.launch(self.spec, starter=observe, clock=lambda: 100.0)
        self.assertEqual([101.0], deadlines)
        self.assertEqual(2, len(protocol.read_json(ledger)['entries']))

    def test_compile_override_refused_by_supervisor_and_worker(self):
        for value in ('', '0', '1'):
            with self.subTest(value=value), patch.dict(os.environ, {'MLX_DISABLE_COMPILE': value}):
                with self.assertRaisesRegex(ValueError, 'MLX_DISABLE_COMPILE'):
                    launcher.launch(self.spec, starter=self.fake_worker)
                result = subprocess.run([sys.executable, '-I', str(protocol.HERE / 'worker.py'),
                                         str(self.root / 'missing-job.json')],
                                        capture_output=True, text=True)
                self.assertNotEqual(0, result.returncode)
                self.assertIn('MLX_DISABLE_COMPILE', result.stderr)
        self.assertFalse(Path(self.spec['budget_ledger']).exists())

    def test_worker_wraps_unchanged_legacy_job_and_raw_bytes(self):
        _, plan, _, _ = launcher.prepare(self.spec)
        output = Path(self.spec['output'])
        output.mkdir()
        budget.atomic_json(output / 'plan.json', plan)
        for index, scheduled in enumerate(plan['workers'][:2]):
            directory = output / f'worker-{index:03d}'
            directory.mkdir()
            (directory / 'raw').mkdir()
            job = launcher.make_job(self.spec, plan, scheduled, directory, index)
            path = directory / 'job.json'
            budget.atomic_json(path, job)
            captured = []

            def legacy(argv, check):
                captured.append(argv)
                self.assertEqual(job['legacy_job'], protocol.read_json(Path(argv[-1])))
                self.fake_worker(path, 0)
                captured.append((directory / 'raw/report.json').read_bytes())
                return subprocess.CompletedProcess(argv, 0)

            with patch.dict(os.environ, {'MLX_ENABLE_TF32': '1'}), \
                    patch.object(worker.subprocess, 'run', side_effect=legacy):
                self.assertEqual(0, worker.run(path))
            self.assertEqual(captured[1], (directory / 'raw/report.json').read_bytes())
            self.assertTrue(launcher.validate_report(path, job, 0))
            if scheduled['identity']['arm'] == 'B':
                self.assertIn('se.alipsa.jmlx.models.BaselineWorker', captured[0])
            else:
                self.assertIn('-I', captured[0])
                self.assertIn(str(ROOT / 'tools/decode-baseline/worker.py'), captured[0])

    def test_uncertain_shutdown_retains_full_reservation(self):
        def uncertain(path, deadline):
            raise RuntimeError('termination unconfirmed')

        with self.assertRaisesRegex(RuntimeError, 'unconfirmed'):
            launcher.launch(self.spec, starter=uncertain)
        entry = protocol.read_json(Path(self.spec['budget_ledger']))['entries'][0]
        self.assertEqual('reserved', entry['state'])
        self.assertEqual(entry['reserved_seconds'], entry['charged_seconds'])
        report = protocol.read_json(Path(self.spec['output']) / 'session-report.json')
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('not-started', report['workers'][1]['status'])

    def test_timeout_kills_descendant_processes(self):
        directory = self.root / 'process'
        directory.mkdir()
        heartbeat = directory / 'heartbeat'
        child = 'import time,pathlib\np=pathlib.Path(' + repr(str(heartbeat)) + \
                ')\nwhile True:\n p.write_text(str(time.time()))\n time.sleep(.02)\n'
        fixture = directory / 'worker.py'
        fixture.write_text('import subprocess,sys,time\nsubprocess.Popen([sys.executable,"-c",' +
                           repr(child) + '])\ntime.sleep(30)\n', encoding='utf-8')
        path = directory / 'job.json'
        budget.atomic_json(path, {'precision_env': {'MLX_ENABLE_TF32': '0'}})
        with patch.object(launcher, 'HERE', directory):
            with self.assertRaises(subprocess.TimeoutExpired):
                launcher.execute(path, time.monotonic() + 2)
        self.assertTrue(heartbeat.is_file())
        previous = heartbeat.read_bytes()
        time.sleep(.1)
        self.assertEqual(previous, heartbeat.read_bytes())


if __name__ == '__main__':
    unittest.main()
