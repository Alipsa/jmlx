"""Offline POSIX launcher/ledger/worker-envelope regressions; Python 3.9+."""

import copy
import json
import os
import signal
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
CHECKOUT_IDENTITY = launcher.checkout_identity


class LauncherTest(unittest.TestCase):
    def setUp(self):
        handlers = {signum: signal.getsignal(signum)
                    for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
        for signum, handler in handlers.items():
            self.addCleanup(signal.signal, signum, handler)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        ledger = patch.object(launcher, 'canonical_ledger',
                              return_value=(self.root / 'budget.json').resolve())
        ledger.start()
        self.addCleanup(ledger.stop)
        self.environment = patch.dict(os.environ,
                                      {k: v for k, v in os.environ.items()
                                       if k != 'MLX_DISABLE_COMPILE'}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        identity = patch.object(launcher, 'checkout_identity', return_value='fixture-head')
        identity.start()
        self.addCleanup(identity.stop)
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

    def finish_after(self, journal, seconds):
        # Completed-duration fixtures use the real transition rather than editing ledger history.
        journal.started = 0.0  # Exact fixture origin for budget-boundary assertions.
        with patch.object(budget.time, 'monotonic', return_value=seconds):
            journal.finish()

    def fake_worker(self, path, deadline):
        job = protocol.read_json(path)
        legacy = job['legacy_job']
        kinds = ['first'] + ['warmup'] * 5 + ['measured'] * 20
        raw = {'schema': 'jmlx-decode-baseline-1', 'worker': {
            'runtime': 'python' if job['identity']['arm'] == 'P' else 'java',
            'status': 'ok', 'failure_reason': None,
            **{key: legacy[key] for key in ('adapter', 'case', 'prompt_length', 'mode')},
            'identity': {'code': {'sha': job['git_sha'], 'dirty': False},
                         'manifest_sha256': legacy['manifest_sha256'],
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
                    'environment': {**protocol.filtered_environment(), **job['precision_env']},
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
        variants = ('exit', 'missing', 'wrong-identity', 'tamper', 'short', 'null', 'nan', 'dirty', 'sha')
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
                        elif variant == 'nan':
                            raw['worker']['requests'][0]['ttft_s'] = float('nan')
                        elif variant == 'dirty':
                            raw['worker']['identity']['code']['dirty'] = True
                        else:
                            raw['worker']['identity']['code']['sha'] = 'wrong-sha'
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
        # Worker: 1800 + 60 grace; cell: 14400; session: 43200. Advance a fake monotonic clock.
        for step, expected_count in ((1861, 1), (1300, 12), (1000, 44)):
            with self.subTest(step=step):
                now = [100.0]
                calls = []
                spec = copy.deepcopy(self.spec)
                spec['output'] = str(self.root / f'deadline-{step}')

                def slow(path, deadline):
                    calls.append(deadline)
                    if len(calls) == 1:
                        self.assertEqual(1960.0, deadline)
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
        entry = protocol.read_json(Path(self.spec['budget_ledger']))['entries'][-1]
        self.assertEqual(14400, entry['reserved_seconds'])

    def test_pilot_crash_holds_only_cell_reservation(self):
        self.spec['pilot_cell'] = 'qwen3-8b-4bit/2048'
        def interrupted(*args):
            raise RuntimeError('uncertain fixture')

        with self.assertRaises(RuntimeError):
            launcher.launch(self.spec, starter=interrupted)
        entry = protocol.read_json(Path(self.spec['budget_ledger']))['entries'][-1]
        self.assertEqual('reserved', entry['state'])
        self.assertEqual(14400, entry['charged_seconds'])

    def test_cells_selects_complete_cells_under_the_session_reservation(self):
        # The 2026-12-09 scope amendment: eight in-scope cells, 96 workers, bounded
        # by the session reservation rather than a single cell's. The spec order is
        # reversed here to pin that the run order is the frozen plan's, not the spec's.
        cells = ['qwen3-0.6b/32', 'qwen3-0.6b/512', 'qwen3-0.6b/2048',
                 'qwen3-8b-4bit/32', 'qwen3-8b-4bit/512',
                 'tinymistral-6x248m/32', 'tinymistral-6x248m/512',
                 'tinymistral-6x248m/2048']
        self.spec.update(cells=list(reversed(cells)))
        report = launcher.launch(self.spec, starter=self.fake_worker)
        self.assertEqual(96, len(report['workers']))
        self.assertEqual({cell for cell in cells},
                         {worker['identity']['cell'] for worker in report['workers']})
        self.assertNotIn('qwen3-8b-4bit/2048',
                         {worker['identity']['cell'] for worker in report['workers']})
        frozen, workloads = protocol.load_protocol()
        expected_order = [record['identity']['cell']
                          for record in protocol.session_plan(
                              frozen, workloads, 'baseline', 1, 1,
                              check_environment=False)['workers']
                          if record['identity']['cell'] in set(cells)]
        self.assertEqual(expected_order,
                         [worker['identity']['cell'] for worker in report['workers']])
        self.assertIsNone(report['workers'][0]['predecessor'])
        for previous, current in zip(report['workers'], report['workers'][1:]):
            self.assertEqual(previous['identity'], current['predecessor'])
        arms = {}
        for worker in report['workers']:
            arm = worker['identity']['arm']
            arms[arm] = arms.get(arm, 0) + 1
        self.assertEqual({'B': 48, 'P': 48}, arms)
        self.assertEqual('pending', report['qualification_status'])
        entry = protocol.read_json(Path(self.spec['budget_ledger']))['entries'][-1]
        self.assertEqual(43200, entry['reserved_seconds'])

    def test_cells_rejects_unknown_duplicate_and_non_string_selections(self):
        variants = {
            'empty': [],
            'unknown': ['qwen3-0.6b/32', 'no-such-cell/32'],
            'duplicate': ['qwen3-0.6b/32', 'qwen3-0.6b/32'],
            'non-string': [1, 'qwen3-0.6b/32'],
            'not-a-list': 'qwen3-0.6b/32',
        }
        for variant, cells in variants.items():
            with self.subTest(variant=variant):
                spec = {**self.spec, 'output': str(self.root / f'cells-{variant}'),
                        'cells': cells}
                with self.assertRaises(ValueError):
                    launcher.launch(spec, starter=self.fake_worker)
        with self.subTest(variant='pilot-cell-combination'):
            spec = {**self.spec, 'output': str(self.root / 'cells-both'),
                    'cells': ['qwen3-0.6b/32'], 'pilot_cell': 'qwen3-8b-4bit/512'}
            with self.assertRaises(ValueError):
                launcher.launch(spec, starter=self.fake_worker)

    def test_acceptance_session_charges_the_baseline_allowance(self):
        # Owner decision 2026-12-13 (PR #147 review item 3): the step-7 sessions
        # launch with purpose acceptance against the protocol's 48-hour baseline
        # allowance. Acceptance mode never self-certifies: the plan and report keep
        # qualification pending until a dated owner acceptance decision.
        cells = ['qwen3-0.6b/32', 'qwen3-0.6b/512', 'qwen3-0.6b/2048',
                 'qwen3-8b-4bit/32', 'qwen3-8b-4bit/512',
                 'tinymistral-6x248m/32', 'tinymistral-6x248m/512',
                 'tinymistral-6x248m/2048']
        self.spec.update(purpose='acceptance', cells=cells)
        report = launcher.launch(self.spec, starter=self.fake_worker)
        self.assertEqual('transport-complete', report['status'])
        self.assertEqual('pending', report['qualification_status'])
        self.assertEqual(96, len(report['workers']))
        plan = protocol.read_json(self.root / 'session/plan.json')
        self.assertEqual('acceptance', plan['purpose'])
        self.assertEqual('pending', plan['qualification_status'])
        entry = protocol.read_json(Path(self.spec['budget_ledger']))['entries'][-1]
        self.assertEqual('baseline', entry['bucket'])
        self.assertEqual(43200, entry['reserved_seconds'])

    def test_purpose_gate_rejects_values_other_than_preparatory_or_acceptance(self):
        variants = (('baseline-kind', 'baseline'), ('qualified', 'qualified'),
                    ('capitalized', 'Acceptance'), ('empty', ''),
                    ('boolean', True), ('null', None))
        for name, purpose in variants:
            with self.subTest(name=name):
                spec = {**self.spec, 'output': str(self.root / f'purpose-{name}'),
                        'purpose': purpose}
                with self.assertRaises(ValueError):
                    launcher.launch(spec, starter=self.fake_worker)
                self.assertFalse(Path(spec['output']).exists())

    def test_acceptance_launch_refused_when_the_baseline_allowance_cannot_fit_a_worker(self):
        limits = protocol.load_protocol()[0]['reservation_budget_seconds']
        with budget.Budget(self.spec['budget_ledger'], limits) as journal:
            journal.reserve('baseline', limits['baseline'] - 1859, 'previous')
            self.finish_after(journal, limits['baseline'] - 1859)
        cells = ['qwen3-0.6b/32', 'qwen3-0.6b/512', 'qwen3-0.6b/2048',
                 'qwen3-8b-4bit/32', 'qwen3-8b-4bit/512',
                 'tinymistral-6x248m/32', 'tinymistral-6x248m/512',
                 'tinymistral-6x248m/2048']
        spec = {**self.spec, 'purpose': 'acceptance', 'cells': cells}
        with self.assertRaisesRegex(ValueError, 'insufficient for one worker'):
            launcher.launch(spec, starter=self.fake_worker)
        self.assertFalse(Path(self.spec['output']).exists())

    def test_acceptance_scope_gate_rejects_non_step7_selections_before_reservation(self):
        # Owner review round 2 (2026-12-13): an acceptance session is exactly the
        # step-7 scope — the frozen plan's cells minus the amendment's excluded
        # cell. A pilot, no selection (the nine-cell plan), a partial set or a
        # superset is refused before any budget reservation is made.
        cells = ['qwen3-0.6b/32', 'qwen3-0.6b/512', 'qwen3-0.6b/2048',
                 'qwen3-8b-4bit/32', 'qwen3-8b-4bit/512',
                 'tinymistral-6x248m/32', 'tinymistral-6x248m/512',
                 'tinymistral-6x248m/2048']
        variants = (
            ('pilot-cell', {'pilot_cell': 'qwen3-0.6b/32'},
             'must not select a pilot cell'),
            ('no-cells', {}, 'must name their cells explicitly'),
            ('partial', {'cells': cells[:7]},
             'must equal the frozen plan minus the excluded cell'),
            ('nine-cell-superset', {'cells': cells + ['qwen3-8b-4bit/2048']},
             'must equal the frozen plan minus the excluded cell'),
            ('misspelled', {'cells': cells[:7] + ['qwen3-8b-4bit/2408']},
             'must equal the frozen plan minus the excluded cell'),
            ('unhashable-cell', {'cells': cells[:7] + [{}]},
             'cells must be a list of cell names'),
        )
        for name, overrides, message in variants:
            with self.subTest(variant=name):
                spec = {**self.spec, 'purpose': 'acceptance',
                        'output': str(self.root / f'scope-{name}'), **overrides}
                with self.assertRaisesRegex(ValueError, message):
                    launcher.launch(spec, starter=self.fake_worker)
                self.assertFalse(Path(spec['output']).exists())
        # Every refusal precedes the reservation: the ledger was never created.
        self.assertFalse(Path(self.spec['budget_ledger']).exists())

    def test_pre_worker_setup_failures_release_reservation(self):
        original_write = launcher.atomic_json
        original_mkdir = Path.mkdir
        original_job = launcher.make_job
        for variant in ('output', 'raw', 'launch.json', 'plan.json', 'job', 'session-report.json'):
            with self.subTest(variant=variant):
                spec = {**self.spec, 'output': str(self.root / f'failed-{variant}')}
                output = Path(spec['output']).resolve()

                def mkdir(path, *args, **kwargs):
                    if ((variant == 'output' and path.resolve() == output) or
                            (variant == 'raw' and path.name == 'raw')):
                        raise PermissionError('setup fixture')
                    return original_mkdir(path, *args, **kwargs)

                def write(path, value):
                    if path.name == variant:
                        raise OSError('setup write fixture')
                    return original_write(path, value)

                def job(*args):
                    if variant == 'job':
                        raise KeyError('setup fixture')
                    return original_job(*args)

                with patch.object(Path, 'mkdir', new=mkdir), \
                        patch.object(launcher, 'atomic_json', side_effect=write), \
                        patch.object(launcher, 'make_job', side_effect=job), \
                        patch.object(launcher, 'execute') as starter:
                    with self.assertRaises((OSError, KeyError)):
                        launcher.launch(spec, starter=starter)
                    starter.assert_not_called()
                entry = protocol.read_json(Path(spec['budget_ledger']))['entries'][-1]
                self.assertEqual('finished', entry['state'])
                self.assertLess(entry['charged_seconds'], 60)
        self.spec.update(output=str(self.root / 'retry'), pilot_cell='qwen3-0.6b/32')
        self.assertEqual('transport-complete',
                         launcher.launch(self.spec, starter=self.fake_worker)['status'])

    def test_later_setup_and_report_write_failures_release_reservation(self):
        original_job = launcher.make_job
        original_write = launcher.atomic_json
        original_mkdir = Path.mkdir
        variants = ('directory', 'job', 'job.json', 'before', 'finally', 'post-loop')
        for variant in variants:
            with self.subTest(variant=variant):
                spec = {**self.spec, 'output': str(self.root / variant),
                        'pilot_cell': 'qwen3-0.6b/32'}
                calls = []

                def starter(path, deadline):
                    calls.append(path)
                    return self.fake_worker(path, deadline)

                def mkdir(path, *args, **kwargs):
                    if variant == 'directory' and path.name == 'worker-001':
                        raise OSError('later directory fixture')
                    return original_mkdir(path, *args, **kwargs)

                def job(*args):
                    if variant == 'job' and args[-1] == 1:
                        raise OSError('later job fixture')
                    return original_job(*args)

                def write(path, value):
                    if variant == 'job.json' and path.parent.name == 'worker-001':
                        raise OSError('later job write fixture')
                    if path.name == 'session-report.json':
                        statuses = [record['status'] for record in value['workers']]
                        if ((variant == 'before' and statuses[1] == 'running') or
                                (variant == 'finally' and statuses[0] == 'transport-complete') or
                                (variant == 'post-loop' and 'elapsed_seconds' in value)):
                            raise OSError('report write fixture')
                    return original_write(path, value)

                with patch.object(Path, 'mkdir', new=mkdir), \
                        patch.object(launcher, 'make_job', side_effect=job), \
                        patch.object(launcher, 'atomic_json', side_effect=write):
                    with self.assertRaises(OSError):
                        launcher.launch(spec, starter=starter)
                self.assertGreaterEqual(len(calls), 1)
                entry = protocol.read_json(Path(spec['budget_ledger']))['entries'][-1]
                self.assertEqual('finished', entry['state'])
                self.assertLess(entry['charged_seconds'], 60)
        retry = {**self.spec, 'pilot_cell': 'qwen3-0.6b/32'}
        self.assertEqual('transport-complete',
                         launcher.launch(retry, starter=self.fake_worker)['status'])

    def test_final_ledger_write_failures_retry_after_normal_worker_completion(self):
        original_launch = launcher.launch
        original_write = budget.atomic_json
        ledger = Path(self.spec['budget_ledger']).resolve()
        for variant in ('signal', 'oserror', 'after-replace', 'incomplete'):
            with self.subTest(variant=variant):
                spec = {**self.spec, 'output': str(self.root / f'finish-{variant}'),
                        'pilot_cell': 'qwen3-0.6b/32'}
                attempts = []

                def write(path, value):
                    if path == ledger and value['entries'][-1]['state'] == 'finished':
                        attempts.append(value['entries'][-1])
                        if len(attempts) == 1:
                            self.assertEqual(
                                'reserved', protocol.read_json(ledger)['entries'][-1]['state'])
                            if variant == 'signal':
                                signal.raise_signal(signal.SIGTERM)
                            if variant == 'after-replace':
                                original_write(path, value)
                            raise OSError('fixture final ledger write failure')
                    return original_write(path, value)

                spec_path = self.root / 'spec.json'
                budget.atomic_json(spec_path, spec)
                starter = (lambda path, deadline: 7) if variant == 'incomplete' else self.fake_worker
                with patch.object(budget, 'atomic_json', side_effect=write), \
                        patch.object(sys, 'argv', ['launcher.py', str(spec_path)]), \
                        patch.object(launcher, 'launch',
                                     side_effect=lambda spec: original_launch(spec, starter=starter)), \
                        patch.object(sys, 'stderr'):
                    expected = 143 if variant == 'signal' else 2 if variant == 'incomplete' else 0
                    self.assertEqual(expected, launcher.main())
                self.assertEqual(2, len(attempts))
                entry = protocol.read_json(ledger)['entries'][-1]
                self.assertEqual('finished', entry['state'])
                self.assertLess(entry['charged_seconds'], 60)
                report = protocol.read_json(Path(spec['output']) / 'session-report.json')
                self.assertTrue(report['finalization_retried'])
                self.assertEqual(worker.digest(ledger), report['budget_ledger_sha256'])
                if variant == 'incomplete':
                    self.assertEqual('incomplete', report['status'])
                    self.assertEqual('failed', report['workers'][0]['status'])
                else:
                    self.assertEqual('transport-complete', report['status'])
                    self.assertTrue(all(record['status'] == 'transport-complete'
                                        for record in report['workers']))
        retry = {**self.spec, 'pilot_cell': 'qwen3-0.6b/32'}
        self.assertEqual('transport-complete',
                         launcher.launch(retry, starter=self.fake_worker)['status'])

    def test_failed_finish_keeps_in_memory_reservation_retryable(self):
        limits = protocol.load_protocol()[0]['reservation_budget_seconds']
        with budget.Budget(self.spec['budget_ledger'], limits) as journal:
            reservation = journal.reserve('shared_other', 1860, 'fixture')
            with patch.object(budget, 'atomic_json', side_effect=OSError('fixture disk full')):
                with self.assertRaises(OSError):
                    journal.finish()
            self.assertIs(reservation, journal.entry)
            self.assertIs(reservation, journal.document['entries'][-1])
            self.assertEqual('reserved', reservation['state'])
            self.assertEqual(1860, reservation['charged_seconds'])
            self.assertEqual('reserved', protocol.read_json(journal.path)['entries'][-1]['state'])
            journal.finish()
            self.assertEqual('finished', journal.entry['state'])
            self.assertIs(journal.entry, journal.document['entries'][-1])
            self.assertEqual(journal.document, protocol.read_json(journal.path))

    def test_invalid_artifact_map_and_insufficient_budget_create_no_output(self):
        with self.assertRaisesRegex(ValueError, 'artifact_dirs must be an object'):
            launcher.launch({**self.spec, 'artifact_dirs': list(self.spec['artifact_dirs'])})
        limits = protocol.load_protocol()[0]['reservation_budget_seconds']
        with budget.Budget(self.spec['budget_ledger'], limits) as journal:
            journal.reserve('shared_other', limits['shared_other'] - 1859, 'previous')
            self.finish_after(journal, limits['shared_other'] - 1859)
        with self.assertRaisesRegex(ValueError, 'insufficient for one worker'):
            launcher.launch(self.spec, starter=self.fake_worker)
        self.assertFalse(Path(self.spec['output']).exists())
        self.assertEqual(1, len(protocol.read_json(Path(self.spec['budget_ledger']))['entries']))

    def test_new_ledger_cannot_bypass_unresolved_reservation(self):
        limits = protocol.load_protocol()[0]['reservation_budget_seconds']
        with budget.Budget(self.spec['budget_ledger'], limits) as journal:
            journal.reserve('shared_other', 14400, 'abandoned')
        alternate = self.root / 'alternate.json'
        with self.assertRaisesRegex(ValueError, 'protocol ledger path') as failure:
            launcher.launch({**self.spec, 'budget_ledger': str(alternate)},
                            starter=self.fake_worker)
        self.assertIn(str(Path(self.spec['budget_ledger']).resolve()), str(failure.exception))
        self.assertIn(str(alternate.resolve()), str(failure.exception))
        self.assertFalse(alternate.exists())
        with self.assertRaisesRegex(ValueError, 'unresolved reservation'):
            launcher.launch(self.spec, starter=self.fake_worker)
        self.assertFalse(Path(self.spec['output']).exists())

    def test_exhausted_budget_does_not_create_output(self):
        limits = protocol.load_protocol()[0]['reservation_budget_seconds']
        with budget.Budget(self.spec['budget_ledger'], limits) as journal:
            journal.reserve('shared_other', limits['shared_other'], 'previous')
            self.finish_after(journal, limits['shared_other'])
        with self.assertRaisesRegex(ValueError, 'exhausted'):
            launcher.launch(self.spec, starter=self.fake_worker)
        self.assertFalse(Path(self.spec['output']).exists())

    def test_filtered_environment_is_recorded(self):
        self.spec['pilot_cell'] = 'qwen3-0.6b/32'
        settings = {'MLX_TEST_SETTING': 'value', 'JMLX_TEST_SETTING': '',
                    'JAVA_TOOL_OPTIONS': 'fixture', 'PYTHONHASHSEED': '1',
                    'MTL_SHADER_VALIDATION': '1', 'MTL_DEBUG_LAYER': '1',
                    'METAL_DEVICE_WRAPPER_TYPE': '1', 'DYLD_LIBRARY_PATH': '/fixture/libraries',
                    'DYLD_INSERT_LIBRARIES': '/fixture/injected.dylib',
                    'VECLIB_MAXIMUM_THREADS': '1', 'OMP_NUM_THREADS': '2',
                    'HF_HUB_OFFLINE': '1', 'UNRELATED_TEST_SETTING': 'omit'}
        with patch.dict(os.environ, settings):
            report = launcher.launch(self.spec, starter=self.fake_worker)
        for name, value in settings.items():
            if name == 'UNRELATED_TEST_SETTING':
                self.assertNotIn(name, report['inherited_environment'])
            else:
                self.assertEqual(value, report['inherited_environment'][name])
        envelope = protocol.read_json(Path(self.spec['output']) / 'worker-000/worker-report.json')
        for name in settings:
            if name != 'UNRELATED_TEST_SETTING':
                self.assertEqual(settings[name], envelope['environment'][name])
        self.assertEqual(protocol.load_protocol()[0]['budget_ledger']['id'],
                         report['budget_ledger_id'])
        self.assertEqual(worker.digest(Path(self.spec['budget_ledger'])),
                         report['budget_ledger_sha256'])
        document = protocol.read_json(Path(self.spec['budget_ledger']))
        self.assertEqual(document['history_head'], report['budget_history_head'])
        budget.journal.extends(document, report['budget_reservation_history_head'])

    def test_abandoned_reservation_and_lock(self):
        limits = protocol.load_protocol()[0]['reservation_budget_seconds']
        ledger = self.root / 'abandoned.json'
        with budget.Budget(ledger, limits) as journal:
            reservation = journal.reserve('shared_other', limits['shared_other'], 'fixture')
            with self.assertRaisesRegex(BlockingIOError, 'another supervisor holds'):
                with budget.Budget(ledger, limits):
                    pass
            self.assertEqual(limits['shared_other'], reservation['charged_seconds'])
        with budget.Budget(ledger, limits) as journal:
            with self.assertRaisesRegex(ValueError, 'unresolved reservation'):
                journal.reserve('shared_other', 1, 'retry')
        self.assertEqual('reserved', protocol.read_json(ledger)['entries'][0]['state'])
        with self.assertRaisesRegex(ValueError, 'budget identity changed'):
            with budget.Budget(ledger, limits, identity='wrong-experiment'):
                pass

    def test_total_exhaustion_after_charged_cleanup_overrun(self):
        limits = {'baseline': 5, 'comparison': 5, 'shared_other': 5, 'total': 15}
        ledger = self.root / 'exhausted.json'
        with budget.Budget(ledger, limits) as journal:
            for bucket, charge in (('baseline', 6), ('comparison', 5), ('shared_other', 4)):
                journal.reserve(bucket, 5, 'previous-' + bucket)
                self.finish_after(journal, charge)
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
            journal.reserve('shared_other', limits['shared_other'] - 1860, 'earlier-run')
            # Fixture for a previous normally completed long reservation, without waiting hours.
            self.finish_after(journal, limits['shared_other'] - 1860)
        deadlines = []

        def observe(path, deadline):
            deadlines.append(deadline)
            return 5

        launcher.launch(self.spec, starter=observe, clock=lambda: 100.0)
        self.assertEqual([1960.0], deadlines)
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

    def test_classpath_digest_is_recorded_and_changes_are_refused(self):
        _, plan, _, _ = launcher.prepare(self.spec)
        classpath = Path(self.spec['java_classpath_file'])
        self.assertEqual(worker.digest(classpath), plan['java_classpath_file_sha256'])
        classpath.write_text('changed-classpath', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'classpath file changed'):
            launcher.make_job(self.spec, plan, plan['workers'][0], self.root / 'worker', 0)

    def test_compile_environment_is_observed_after_child(self):
        _, plan, _, _ = launcher.prepare(self.spec)
        output = Path(self.spec['output'])
        output.mkdir()
        budget.atomic_json(output / 'plan.json', plan)
        directory = output / 'worker-000'
        directory.mkdir()
        (directory / 'raw').mkdir()
        job = launcher.make_job(self.spec, plan, plan['workers'][0], directory, 0)
        path = directory / 'job.json'
        budget.atomic_json(path, job)

        def legacy(argv, check):
            self.fake_worker(path, 0)
            os.environ['MLX_DISABLE_COMPILE'] = ''
            return subprocess.CompletedProcess(argv, 0)

        with patch.dict(os.environ, {'MLX_ENABLE_TF32': '1'}), \
                patch.object(worker.subprocess, 'run', side_effect=legacy):
            self.assertEqual(0, worker.run(path))
        envelope = protocol.read_json(directory / 'worker-report.json')
        self.assertEqual({'present': True, 'value': ''}, envelope['compile_environment'])
        with self.assertRaisesRegex(ValueError, 'worker compile environment'):
            launcher.validate_report(path, job, 0)

    def test_unconfirmed_reap_retains_full_reservation(self):
        def starter(path, deadline):
            with patch.object(launcher.subprocess, 'Popen') as popen, \
                    patch.object(launcher.os, 'killpg'):
                popen.return_value.wait.side_effect = subprocess.TimeoutExpired('fixture', 5)
                launcher.execute(path, deadline)

        with self.assertRaisesRegex(RuntimeError, 'worker termination unconfirmed'):
            launcher.launch(self.spec, starter=starter)
        entry = protocol.read_json(Path(self.spec['budget_ledger']))['entries'][0]
        self.assertEqual('reserved', entry['state'])
        self.assertEqual(entry['reserved_seconds'], entry['charged_seconds'])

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

    def test_checkout_preflight_rejects_dirty_or_failed_status_before_reservation(self):
        for status in (' M tracked-file\n', subprocess.CalledProcessError(128, 'git status')):
            with self.subTest(status=status), \
                    patch.object(launcher, 'checkout_identity', side_effect=CHECKOUT_IDENTITY), \
                    patch.object(launcher.subprocess, 'check_output',
                                 side_effect=['fixture-head', status]) as git:
                with self.assertRaises((ValueError, subprocess.CalledProcessError)):
                    launcher.launch(self.spec, starter=self.fake_worker)
                self.assertEqual(['git', '-C', str(ROOT), 'status', '--porcelain'],
                                 git.call_args.args[0])
                self.assertFalse(Path(self.spec['output']).exists())
                self.assertFalse(Path(self.spec['budget_ledger']).exists())
        with patch.object(launcher.subprocess, 'check_output', side_effect=['fixture-head', '']):
            self.assertEqual('fixture-head', CHECKOUT_IDENTITY())

    def test_signal_during_spawn_is_deferred_until_child_can_be_killed(self):
        for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            with self.subTest(signum=signum):
                directory = self.root / f'spawn-{signum}'
                directory.mkdir()
                path = directory / 'job.json'
                budget.atomic_json(path, {'precision_env': {'MLX_ENABLE_TF32': '0'}})
                with patch.object(launcher.subprocess, 'Popen') as popen, \
                        patch.object(launcher.os, 'killpg') as killpg:
                    process = popen.return_value
                    process.pid = 12345
                    process.wait.return_value = -signal.SIGKILL

                    def spawn(*args, **kwargs):
                        signal.raise_signal(signum)
                        # The signal must return here, allowing Popen to return the handle.
                        return process

                    popen.side_effect = spawn
                    with self.assertRaises(launcher.LauncherInterrupted) as interrupted:
                        launcher.execute(path, time.monotonic() + 5)
                    self.assertEqual(signum, interrupted.exception.signum)
                    killpg.assert_called_once_with(12345, signal.SIGKILL)
                    process.wait.assert_called_once_with(timeout=5)
                self.assertIs(launcher.ignore_interrupt, signal.getsignal(signum))

    def test_repeated_signals_during_reap_and_budget_write_allow_finalization(self):
        original_launch = launcher.launch
        original_write = budget.atomic_json
        spec_path = self.root / 'spec.json'
        budget.atomic_json(spec_path, self.spec)
        seen = []

        def starter(path, deadline):
            with patch.object(launcher.subprocess, 'Popen') as popen, \
                    patch.object(launcher.os, 'killpg'):
                process = popen.return_value
                process.pid = 12345

                def wait(timeout):
                    if timeout == 5:
                        seen.append('reap')
                        signal.raise_signal(signal.SIGINT)
                        signal.raise_signal(signal.SIGHUP)
                        return -signal.SIGKILL
                    signal.raise_signal(signal.SIGTERM)
                    self.fail('first signal must interrupt the worker wait')

                process.wait.side_effect = wait
                return launcher.execute(path, deadline)

        def write(path, value):
            if (path == Path(self.spec['budget_ledger']).resolve() and
                    value['entries'][-1]['state'] == 'finished'):
                seen.append('budget')
                signal.raise_signal(signal.SIGTERM)
                signal.raise_signal(signal.SIGINT)
            return original_write(path, value)

        with patch.object(sys, 'argv', ['launcher.py', str(spec_path)]), \
                patch.object(launcher, 'launch',
                             side_effect=lambda spec: original_launch(spec, starter=starter)), \
                patch.object(budget, 'atomic_json', side_effect=write), \
                patch.object(sys, 'stderr'):
            self.assertEqual(143, launcher.main())
        self.assertEqual(['reap', 'budget'], seen)
        entry = protocol.read_json(Path(self.spec['budget_ledger']))['entries'][0]
        self.assertEqual('finished', entry['state'])
        self.assertLess(entry['charged_seconds'], 60)

    def test_deferred_signal_preserves_exit_status_when_spawn_fails(self):
        original_launch = launcher.launch
        spec_path = self.root / 'spec.json'
        budget.atomic_json(spec_path, self.spec)
        failure = OSError('fixture exec failure')
        interruptions = []

        def starter(path, deadline):
            def spawn(*args, **kwargs):
                signal.raise_signal(signal.SIGHUP)
                raise failure

            with patch.object(launcher.subprocess, 'Popen', side_effect=spawn), \
                    patch.object(launcher.os, 'killpg') as killpg:
                try:
                    return launcher.execute(path, deadline)
                except launcher.LauncherInterrupted as exc:
                    interruptions.append(exc)
                    raise
                finally:
                    killpg.assert_not_called()

        with patch.object(sys, 'argv', ['launcher.py', str(spec_path)]), \
                patch.object(launcher, 'launch',
                             side_effect=lambda spec: original_launch(spec, starter=starter)), \
                patch.object(sys, 'stderr'):
            self.assertEqual(129, launcher.main())
        self.assertIs(failure, interruptions[0].__cause__)
        entry = protocol.read_json(Path(self.spec['budget_ledger']))['entries'][0]
        self.assertEqual('finished', entry['state'])

    def test_hung_up_stderr_preserves_signal_exit_status(self):
        spec_path = self.root / 'spec.json'
        budget.atomic_json(spec_path, self.spec)
        for operation in ('write', 'flush'):
            with self.subTest(operation=operation), \
                    patch.object(sys, 'argv', ['launcher.py', str(spec_path)]), \
                    patch.object(launcher, 'launch',
                                 side_effect=launcher.LauncherInterrupted(signal.SIGHUP)), \
                    patch.object(sys, 'stderr') as stderr:
                getattr(stderr, operation).side_effect = OSError('fixture terminal EIO')
                self.assertEqual(129, launcher.main())

    def test_signals_kill_worker_and_finalize_elapsed_charge(self):
        scenarios = [(signum, ignored) for signum in
                     (signal.SIGTERM, signal.SIGHUP, signal.SIGINT) for ignored in (False, True)]
        for signum, ignored in scenarios:
            with self.subTest(signum=signum, inherited_sigint_ignored=ignored):
                directory = self.root / f'{signum}-{ignored}'
                directory.mkdir()
                heartbeat = directory / 'heartbeat'
                (directory / 'worker.py').write_text(
                    'import os,pathlib,time\npathlib.Path(' +
                    repr(str(directory / 'pid')) + ').write_text(str(os.getpid()))\n'
                    'p=pathlib.Path(' + repr(str(heartbeat)) +
                    ')\nwhile True:\n p.write_text(str(time.time()))\n time.sleep(.02)\n',
                    encoding='utf-8')
                spec = {**self.spec, 'output': str(directory / 'session'),
                        'budget_ledger': str(directory / 'budget.json')}
                spec_path = directory / 'spec.json'
                budget.atomic_json(spec_path, spec)
                driver = directory / 'driver.py'
                driver.write_text(
                    'import sys,time\nfrom pathlib import Path\nfrom unittest.mock import patch\n'
                    'sys.path.insert(0,' + repr(str(protocol.HERE)) + ')\nimport launcher\n'
                    'launcher.preflight_runtime=lambda protocol: None\n'
                    'launcher.checkout_identity=lambda: "fixture-head"\n'
                    'launcher.canonical_ledger=lambda protocol: Path(' +
                    repr(spec['budget_ledger']) + ').resolve()\n'
                    'launcher.observe=lambda deadline: []\n'
                    'original=launcher.launch\n'
                    'def starter(path,deadline):\n'
                    ' with patch.object(launcher,"HERE",Path(' + repr(str(directory)) + ')):\n'
                    '  return launcher.execute(path,deadline)\n'
                    'launcher.launch=lambda spec: original(spec,starter=starter)\n'
                    'sys.exit(launcher.main())\n', encoding='utf-8')
                argv = [sys.executable, '-I', str(driver), str(spec_path)]
                if ignored:
                    # exec preserves SIG_IGN, just as a non-interactive shell background job does.
                    argv = [sys.executable, '-I', '-c',
                            'import os,signal,sys; signal.signal(signal.SIGINT,signal.SIG_IGN); '
                            'os.execv(sys.argv[1],sys.argv[1:])', *argv]
                process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                try:
                    deadline = time.monotonic() + 10
                    while not heartbeat.exists() and process.poll() is None:
                        self.assertLess(time.monotonic(), deadline, 'fixture did not start')
                        time.sleep(.02)
                    self.assertTrue(heartbeat.exists())
                    process.send_signal(signum)
                    _, stderr = process.communicate(timeout=10)
                    self.assertEqual(128 + signum, process.returncode, stderr.decode())
                    previous = heartbeat.read_bytes()
                    time.sleep(.1)
                    self.assertEqual(previous, heartbeat.read_bytes())
                    entry = protocol.read_json(Path(spec['budget_ledger']))['entries'][0]
                    self.assertEqual('finished', entry['state'])
                    self.assertLess(entry['charged_seconds'], 60)
                finally:
                    if process.poll() is None:
                        process.kill()
                    process.communicate()
                    pid_path = directory / 'pid'
                    if pid_path.exists():
                        try:
                            os.killpg(int(pid_path.read_text()), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    job = directory / 'session/worker-000/job.json'
                    # Even a failing test must not leave the fixture running.
                    if job.exists():
                        report = protocol.read_json(directory / 'session/session-report.json')
                        self.assertEqual('incomplete', report['status'])

    def test_normal_exit_kills_leftover_group_members(self):
        directory = self.root / 'normal'
        directory.mkdir()
        heartbeat = directory / 'heartbeat'
        child = ('import pathlib,time\np=pathlib.Path(' + repr(str(heartbeat)) +
                 ')\nwhile True:\n p.write_text(str(time.time()))\n time.sleep(.02)\n')
        (directory / 'worker.py').write_text(
            'import subprocess,sys,time,pathlib\nsubprocess.Popen([sys.executable,"-c",' +
            repr(child) + '])\np=pathlib.Path(' + repr(str(heartbeat)) +
            ')\nwhile not p.exists(): time.sleep(.01)\n', encoding='utf-8')
        path = directory / 'job.json'
        budget.atomic_json(path, {'precision_env': {'MLX_ENABLE_TF32': '0'}})
        with patch.object(launcher, 'HERE', directory):
            self.assertEqual(0, launcher.execute(path, time.monotonic() + 5))
        previous = heartbeat.read_bytes()
        time.sleep(.1)
        self.assertEqual(previous, heartbeat.read_bytes())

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
