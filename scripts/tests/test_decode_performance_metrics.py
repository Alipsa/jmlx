"""Offline metric/producer-evidence regressions; no MLX, models or host reservation."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_decode_performance_launcher as fixtures

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/decode-performance'))
import budget
import launcher
import metrics
import protocol
import summarize
import worker


class MetricsTest(unittest.TestCase):
    def test_acceptance_excluded_cell_constant_is_restated_consistently(self):
        # summarize.py restates the launcher's excluded-cell constant (the
        # 2026-12-09 amendment's excluded cell) so the verifier stays independent
        # of the producer; this test pins the two restatements together.
        self.assertEqual(launcher.ACCEPTANCE_EXCLUDED_CELLS,
                         summarize.ACCEPTANCE_EXCLUDED_CELLS)
        self.assertEqual(frozenset({'qwen3-8b-4bit/2048'}),
                         launcher.ACCEPTANCE_EXCLUDED_CELLS)

    def test_type7_quantiles_have_independent_analytic_values(self):
        self.assertEqual({'n': 6, 'p10': 15, 'median': 35, 'p90': 55},
                         metrics.quantiles([60, 10, 50, 20, 40, 30]))
        self.assertEqual(4, metrics.quantile([4], .9))
        self.assertEqual(19.5, metrics.quantile(list(range(10, 30)), .5))
        self.assertEqual(8 / 7, metrics.spread([10, 20, 30, 40, 50, 60]))
        self.assertEqual(0, metrics.spread([5] * 6))

    def test_invalid_samples_and_zero_denominators_are_rejected(self):
        for value in (True, False, None, '1', float('nan'), float('inf'), -1, 10 ** 400):
            with self.subTest(value=value), self.assertRaises(ValueError):
                metrics.quantile([value], .5)
        for values in ([], [1] * 5, [0] * 6):
            with self.subTest(values=values), self.assertRaises(ValueError):
                metrics.spread(values)
        for probability in (-.1, 1.1, True, float('nan')):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                metrics.quantile([1], probability)

    def test_direct_pairing_is_not_a_ratio_of_aggregates(self):
        # Median B=50.5, median A=5.5 gives ~.109, but median paired A/B is .55.
        blocks = [{'B': b, 'A': a, 'C': b * 2, 'AC': a * 4, 'P': 7}
                  for b, a in zip([1, 1, 1, 100, 100, 100], [1, 1, 1, 10, 10, 10])]
        higher = metrics.paired_comparison(blocks, True)
        self.assertAlmostEqual(.55, higher['direct']['A']['median_ratio'])
        self.assertEqual([1, 1, 1, .1, .1, .1], higher['direct']['A']['block_ratios'])
        self.assertAlmostEqual(-.45, higher['direct']['A']['improvement'])
        self.assertAlmostEqual(.45, higher['direct']['A']['regression'])
        self.assertAlmostEqual(2, higher['interaction_factor'])
        self.assertAlmostEqual(4, higher['AC_over_A']['median'])
        lower = metrics.paired_comparison(blocks, False)
        self.assertAlmostEqual(.45, lower['direct']['A']['improvement'])
        for malformed in (blocks[:-1], [dict(block, extra=1) for block in blocks],
                          [{**block, 'B': 0} for block in blocks],
                          [{**block, 'P': True} for block in blocks]):
            with self.subTest(blocks=malformed), self.assertRaises(ValueError):
                metrics.paired_comparison(malformed, True)

    def test_machine_readable_contract_matches_implemented_metrics(self):
        contract = metrics.load_contract()
        self.assertEqual(set(summarize.METRICS), set(contract['metrics']))
        self.assertFalse(contract['default_enablement'])
        self.assertIn('peak_active_bytes', contract['unavailable_metrics'])


class SummaryTest(unittest.TestCase):
    def setUp(self):
        # Reuse the actual synthetic producer harness, then add analytically known event times.
        self.producer = fixtures.LauncherTest()
        self.producer.setUp()
        self.addCleanup(self.producer.doCleanups)
        self.root = self.producer.root
        self.spec = {**self.producer.spec, 'pilot_cell': 'qwen3-0.6b/32'}

    def starter(self, path, deadline):
        self.producer.fake_worker(path, deadline)
        (path.parent / 'stdout.txt').touch()
        (path.parent / 'stderr.txt').touch()
        job = protocol.read_json(path)
        raw_path = path.parent / 'raw/report.json'
        raw = protocol.read_json(raw_path)
        raw['worker'].update(load_s=2.0, load_state='materialized', pid=12345)
        runtime = raw['worker']['runtime']
        versions = ({'version': '25.0.1', 'vendor': 'Fixture JDK',
                     'flags': '-Djmlx.native.cache.path=' + str(path.parent / 'native-cache')}
                    if runtime == 'java' else
                    {'version': '3.12.8', 'venv': '/fixture/venv', 'mlx': '0.32.4',
                     'mlx_metal': '0.32.4', 'mlx_lm': '0.32.2'})
        raw['worker']['identity'][runtime] = versions
        raw['worker']['identity']['device'] = {
            'device_name': 'Mac-fixture' if runtime == 'java' else 'MLX-fixture',
            'memory_size_bytes': 17179869184, 'max_recommended_working_set_bytes': 0}
        marker = {'pid': 12345, 'utc': '2026-12-07T21:00:00Z'}
        budget.atomic_json(path.parent / 'raw/worker-claim', marker)
        budget.atomic_json(path.parent / 'raw/worker-ready',
                           {**marker, 'case': job['legacy_job']['case'], 'adapter': 'controlled'})
        raw['worker']['identity']['io_affected'] = False
        block = job['identity']['block']
        base = block ** job['session'] * 10 if job['identity']['arm'] == 'B' else 10
        for index, request in enumerate(raw['worker']['requests']):
            # First and warmups are deliberately far outside the measured distribution.
            rate = 10000 if index < 6 else base
            events = [.5 + token / rate for token in range(128)]
            request.update(event_s=events, ttft_s=events[0], prefill_s=.25,
                           full_generation_s=events[-1],
                           streaming_decode_tps=127 / (events[-1] - events[0]),
                           unused_lookahead_forwards=0, memory=None, io_affected=False)
        budget.atomic_json(raw_path, raw)
        budget.atomic_json(path.parent / 'raw/job.json', job['legacy_job'])
        envelope_path = path.parent / 'worker-report.json'
        envelope = protocol.read_json(envelope_path)
        envelope['raw_report_sha256'] = worker.digest(raw_path)
        envelope['legacy_command'] = worker.command(job) + [str(path.parent / 'raw/job.json')]
        budget.atomic_json(envelope_path, envelope)
        return 0

    def session(self, name='session', session=1, precision=1):
        spec = {**self.spec, 'output': str(self.root / name),
                'session': session, 'precision': precision}
        report = launcher.launch(spec, starter=self.starter)
        self.assertEqual('transport-complete', report['status'])
        return Path(spec['output']).resolve()

    def rewire_raw(self, root, mutate, index=0):
        worker_dir = root / f'worker-{index:03d}'
        raw_path = worker_dir / 'raw/report.json'
        raw = protocol.read_json(raw_path)
        mutate(raw)
        budget.atomic_json(raw_path, raw)
        envelope_path = worker_dir / 'worker-report.json'
        envelope = protocol.read_json(envelope_path)
        envelope['raw_report_sha256'] = worker.digest(raw_path)
        budget.atomic_json(envelope_path, envelope)
        report_path = root / 'session-report.json'
        report = protocol.read_json(report_path)
        report['workers'][index]['worker_report_sha256'] = worker.digest(envelope_path)
        budget.atomic_json(report_path, report)

    def test_event_derived_metrics_and_warm_only_statistics(self):
        root = self.session()
        result = summarize.summarize(root)
        first = result['workers'][0]
        self.assertEqual(20, first['warm']['streaming_decode_tps']['n'])
        self.assertAlmostEqual(10, first['warm']['streaming_decode_tps']['median'])
        self.assertAlmostEqual(10000, first['first']['streaming_decode_tps'])
        self.assertAlmostEqual(.1, first['warm']['inter_token_p50_s']['median'])
        self.assertAlmostEqual(.1, first['warm']['inter_token_p90_s']['median'])
        self.assertEqual(2, first['load_s'])
        cell = result['cells']['qwen3-0.6b/32']
        self.assertAlmostEqual(8 / 7, cell['java_repeatability_spread']['streaming_decode_tps'])
        self.assertEqual(0, cell['java_repeatability_spread']['ttft_s'])
        self.assertAlmostEqual(6, cell['blocks'][5]['java_over_python']['streaming_decode_tps'])
        self.assertAlmostEqual(3.5, cell['java_over_python']['streaming_decode_tps']['median'])
        self.assertEqual('unavailable', first['memory']['status'])
        self.assertEqual('pending', result['qualification_status'])
        self.assertFalse(result['default_enablement'])
        self.assertEqual(result, summarize.summarize(root))

    def test_full_nine_cell_scope_and_historical_io_label(self):
        del self.spec['pilot_cell']
        root = self.session()
        result = summarize.summarize(root)
        self.assertEqual({'pilot_cell': None, 'cells': None, 'cell_count': 9}, result['scope'])
        self.assertEqual(108, len(result['workers']))
        self.assertEqual(9, len(result['cells']))
        self.assertTrue(result['cells']['qwen3-8b-4bit/2048']['io_affected'])
        self.assertFalse(result['cells']['qwen3-0.6b/32']['io_affected'])

    def test_eight_cell_session_summarizes_and_cell_set_gates_repeatability(self):
        # The 2026-12-09 scope amendment's eight-cell job set must be launchable and
        # summarizable with the shipped tools, and the summary must record the cells
        # scope so the repeatability pair rejects a different cell set.
        cells = ['qwen3-0.6b/32', 'qwen3-0.6b/512', 'qwen3-0.6b/2048',
                 'qwen3-8b-4bit/32', 'qwen3-8b-4bit/512',
                 'tinymistral-6x248m/32', 'tinymistral-6x248m/512',
                 'tinymistral-6x248m/2048']
        del self.spec['pilot_cell']
        self.spec['cells'] = cells
        root = self.session()
        result = summarize.summarize(root)
        self.assertEqual({'pilot_cell': None, 'cells': cells, 'cell_count': 8},
                         result['scope'])
        self.assertEqual(96, len(result['workers']))
        self.assertEqual(set(cells), set(result['cells']))
        self.assertNotIn('qwen3-8b-4bit/2048', result['cells'])
        # The only io_affected cell of the frozen nine-cell scope is the excluded one.
        self.assertFalse(any(cell['io_affected'] for cell in result['cells'].values()))
        self.assertEqual(result, summarize.summarize(root))
        self.spec['cells'] = cells[:7]
        other = self.session('other-cell-set', session=2)
        with self.assertRaisesRegex(ValueError, 'cell set'):
            summarize.repeatability([root, other])

    def test_acceptance_session_summary_records_purpose_and_stays_pending(self):
        # Owner decision 2026-12-13: acceptance mode changes charging and
        # eligibility, not certification — the summary stays pending until a dated
        # owner acceptance decision, and a repeatability pair may not mix purposes.
        # Owner review round 2: the acceptance session is the step-7 eight-cell
        # scope, never a pilot selection.
        cells = ['qwen3-0.6b/32', 'qwen3-0.6b/512', 'qwen3-0.6b/2048',
                 'qwen3-8b-4bit/32', 'qwen3-8b-4bit/512',
                 'tinymistral-6x248m/32', 'tinymistral-6x248m/512',
                 'tinymistral-6x248m/2048']
        del self.spec['pilot_cell']
        self.spec['cells'] = cells
        self.spec['purpose'] = 'acceptance'
        root = self.session()
        result = summarize.summarize(root)
        self.assertEqual('acceptance', result['purpose'])
        self.assertEqual('pending', result['qualification_status'])
        self.assertFalse(result['default_enablement'])
        self.assertEqual({'pilot_cell': None, 'cells': cells, 'cell_count': 8},
                         result['scope'])
        self.assertEqual(result, summarize.summarize(root))
        self.spec['purpose'] = 'preparatory'
        preparatory = self.session('preparatory-pair', session=2)
        with self.assertRaisesRegex(ValueError, 'differs: purpose'):
            summarize.repeatability([root, preparatory])

    def test_summarize_rejects_tampered_acceptance_launch_scopes(self):
        # The summarize-side mirror of the launcher's acceptance scope gate: a
        # tampered acceptance launch.json fails its own scope message, before the
        # plan comparison, so a drifted acceptance session cannot summarize.
        cells = ['qwen3-0.6b/32', 'qwen3-0.6b/512', 'qwen3-0.6b/2048',
                 'qwen3-8b-4bit/32', 'qwen3-8b-4bit/512',
                 'tinymistral-6x248m/32', 'tinymistral-6x248m/512',
                 'tinymistral-6x248m/2048']
        del self.spec['pilot_cell']
        self.spec['cells'] = cells
        self.spec['purpose'] = 'acceptance'
        root = self.session()
        launch_path = root / 'launch.json'
        launch = protocol.read_json(launch_path)
        variants = (
            ({**launch, 'pilot_cell': 'qwen3-0.6b/32'}, 'must not select a pilot cell'),
            ({**launch, 'cells': cells[:7]},
             'must equal the frozen plan minus the excluded cell'),
            ({**launch, 'cells': cells + ['qwen3-8b-4bit/2048']},
             'must equal the frozen plan minus the excluded cell'),
            ({key: value for key, value in launch.items() if key != 'cells'},
             'must name their cells explicitly'),
            ({**launch, 'cells': cells[:7] + [{}]},
             'cells must be a list of cell names'),
        )
        for index, (tampered, message) in enumerate(variants):
            with self.subTest(variant=index):
                budget.atomic_json(launch_path, tampered)
                with self.assertRaisesRegex(ValueError, message):
                    summarize.summarize(root)

    def test_verification_does_not_depend_on_current_shell_environment(self):
        root = self.session()
        baseline = summarize.summarize(root)
        with patch.dict(os.environ, {'MLX_DISABLE_COMPILE': '1', 'MLX_ENABLE_TF32': '0'}):
            self.assertEqual(baseline, summarize.summarize(root))

    def test_summary_retains_runtime_versions_devices_and_metric_directions(self):
        root = self.session()
        result = summarize.summarize(root)
        identities = result['runtime_identities']
        self.assertEqual({'version': '25.0.1', 'vendor': 'Fixture JDK'},
                         identities['java']['versions'])
        self.assertEqual('0.32.4', identities['python']['versions']['mlx'])
        self.assertEqual('Mac-fixture', identities['java']['device']['device_name'])
        self.assertEqual('MLX-fixture', identities['python']['device']['device_name'])
        self.assertEqual(str(Path(self.spec['java_executable']).resolve()),
                         result['java_executable'])
        self.assertEqual({'qwen3-0.6b': str(self.root.resolve())}, result['artifact_dirs'])
        self.assertTrue(result['metric_definitions']['streaming_decode_tps']['higher_is_better'])
        for name in ('ttft_s', 'prefill_s', 'full_generation_s',
                     'inter_token_p50_s', 'inter_token_p90_s'):
            self.assertFalse(result['metric_definitions'][name]['higher_is_better'])
            self.assertEqual('seconds', result['metric_definitions'][name]['unit'])

    def test_runtime_or_device_drift_within_one_session_is_rejected(self):
        root = self.session()
        originals = {i: protocol.read_json(root / f'worker-{i:03d}/raw/report.json')
                     for i in range(12)}
        for runtime, index in (('java', 0), ('python', 1)):
            for field in ('version', 'device_name', 'memory_size_bytes'):
                with self.subTest(runtime=runtime, field=field):
                    def mutate(raw):
                        identity = raw['worker']['identity']
                        if field == 'version':
                            identity[runtime][field] = 'different-version'
                        else:
                            identity['device'][field] = ('DifferentHost' if field == 'device_name'
                                                         else 34359738368)
                    self.rewire_raw(root, mutate, index)
                    with self.assertRaisesRegex(ValueError, 'identity changed within session'):
                        summarize.summarize(root)
                    self.rewire_raw(root, lambda raw: raw.update(copy.deepcopy(originals[index])),
                                    index)

    def test_repeatability_rejects_different_runtime_versions_and_devices(self):
        first, second = self.session('first'), self.session('second', session=2)
        originals = {i: protocol.read_json(second / f'worker-{i:03d}/raw/report.json')
                     for i in range(12)}
        variants = [('java', 'version'), ('java', 'vendor'),
                    ('python', 'version'), ('python', 'mlx'), ('python', 'mlx_metal'),
                    ('python', 'mlx_lm'), ('java', 'device_name'), ('python', 'device_name'),
                    ('java', 'memory_size_bytes'), ('python', 'memory_size_bytes')]
        for runtime, field in variants:
            with self.subTest(runtime=runtime, field=field):
                for index, original in originals.items():
                    def mutate(raw):
                        raw.update(copy.deepcopy(original))
                        if raw['worker']['runtime'] != runtime:
                            return
                        identity = raw['worker']['identity']
                        if field in ('device_name', 'memory_size_bytes'):
                            identity['device'][field] = ('DifferentHost' if field == 'device_name'
                                                         else 34359738368)
                        else:
                            identity[runtime][field] = (
                                '21.0.9' if field == 'version' else 'different')
                    self.rewire_raw(second, mutate, index)
                # Each changed session is homogeneous, but it is not the same runtime/host pair.
                summarize.summarize(second)
                with self.assertRaisesRegex(
                        ValueError, 'baseline pair differs: runtime_identities'):
                    summarize.repeatability([first, second])

    def rewire_job(self, root, index, mutate):
        directory = root / f'worker-{index:03d}'
        path = directory / 'job.json'
        job = protocol.read_json(path)
        mutate(job)
        budget.atomic_json(path, job)
        budget.atomic_json(directory / 'raw/job.json', job['legacy_job'])
        envelope_path = directory / 'worker-report.json'
        envelope = protocol.read_json(envelope_path)
        envelope['job_sha256'] = worker.digest(path)
        envelope['legacy_command'] = worker.command(job) + [str(directory / 'raw/job.json')]
        budget.atomic_json(envelope_path, envelope)
        report_path = root / 'session-report.json'
        report = protocol.read_json(report_path)
        report['workers'][index].update(job_sha256=worker.digest(path),
                                        worker_report_sha256=worker.digest(envelope_path))
        budget.atomic_json(report_path, report)

    def test_repeatability_rejects_different_executable_or_artifact_paths(self):
        first = self.session('first')
        for field in ('java_executable', 'artifact_dirs'):
            with self.subTest(field=field):
                second = self.session(field, session=2)
                path = second / 'launch.json'
                launch = protocol.read_json(path)
                if field == 'java_executable':
                    launch[field] = '/different-jdk/bin/java'
                else:
                    launch[field] = {case: '/different-artifacts/' + case
                                     for case in launch[field]}
                budget.atomic_json(path, launch)
                for index in range(12):
                    def mutate(job):
                        if field == 'java_executable':
                            job[field] = launch[field]
                        else:
                            case = job['legacy_job']['case']
                            job['legacy_job']['artifact_dir'] = launch[field][case]
                    self.rewire_job(second, index, mutate)
                summarize.summarize(second)
                with self.assertRaisesRegex(ValueError, 'baseline pair differs: ' + field):
                    summarize.repeatability([first, second])

    def test_launch_alias_strings_do_not_override_recorded_job_paths(self):
        first, second = self.session('first'), self.session('second', session=2)
        alias = self.root / 'artifact-alias'
        alias.symlink_to(self.root.resolve(), target_is_directory=True)
        path = second / 'launch.json'
        launch = protocol.read_json(path)
        launch['artifact_dirs'] = {case: str(alias) for case in launch['artifact_dirs']}
        budget.atomic_json(path, launch)
        summarize.repeatability([first, second])

    def test_archived_verification_ignores_retargeted_symlinks_and_current_home(self):
        jdks, models = self.root.resolve() / 'jdks', self.root.resolve() / 'checkpoints'
        jdks.mkdir()
        models.mkdir()
        for name in ('jdk-a', 'jdk-b'):
            executable = jdks / name / 'bin/java'
            executable.parent.mkdir(parents=True)
            executable.write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
            executable.chmod(0o755)
        for name in ('model-a', 'model-b'):
            (models / name).mkdir()
        jdk_alias, model_alias = jdks / 'current', models / 'current'
        jdk_alias.symlink_to(jdks / 'jdk-a', target_is_directory=True)
        model_alias.symlink_to(models / 'model-a', target_is_directory=True)
        self.spec['java_executable'] = '~/jdks/current/bin/java'
        self.spec['artifact_dirs'] = {case: '~/checkpoints/current'
                                      for case in self.spec['artifact_dirs']}
        output = self.root / 'archived-summary.json'
        pair_output = self.root / 'archived-repeatability.json'
        with patch.dict(os.environ, {'HOME': str(self.root)}):
            first, second = self.session('first'), self.session('second', session=2)
            original = summarize.summarize(first)
            pair = summarize.repeatability([first, second])
            self.assertEqual(0, self.cli('session', first, '--output', output).returncode)
            result = self.cli('repeatability', first, second, '--output', pair_output)
            self.assertEqual(0, result.returncode, result.stderr)
        jdk_alias.unlink()
        jdk_alias.symlink_to(jdks / 'jdk-b', target_is_directory=True)
        model_alias.unlink()
        model_alias.symlink_to(models / 'model-b', target_is_directory=True)
        (jdks / 'jdk-a/bin/java').unlink()
        (jdks / 'jdk-a/bin').rmdir()
        (jdks / 'jdk-a').rmdir()
        (models / 'model-a').rmdir()
        with patch.dict(os.environ, {'HOME': str(self.root / 'unrelated-home')}):
            self.assertEqual(original, summarize.summarize(first))
            self.assertEqual(pair, summarize.repeatability([first, second]))
            result = self.cli('verify', first, output)
            self.assertEqual(0, result.returncode, result.stderr)
            result = self.cli('verify-repeatability', first, second, pair_output)
            self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(str(jdks / 'jdk-a/bin/java'), original['java_executable'])
        self.assertEqual({'qwen3-0.6b': str(models / 'model-a')}, original['artifact_dirs'])

    def test_envelope_java_command_must_match_the_recorded_executable(self):
        root = self.session()
        path = root / 'worker-000/worker-report.json'
        original = protocol.read_json(path)
        for command in (['/different-jdk/bin/java'], [], 'not-an-argv', None):
            with self.subTest(command=command):
                envelope = copy.deepcopy(original)
                envelope['legacy_command'] = command
                budget.atomic_json(path, envelope)
                report_path = root / 'session-report.json'
                report = protocol.read_json(report_path)
                report['workers'][0]['worker_report_sha256'] = worker.digest(path)
                budget.atomic_json(report_path, report)
                with self.assertRaisesRegex(ValueError, 'envelope Java command differs from job'):
                    summarize.summarize(root)

    def test_job_recorded_paths_must_agree_within_the_session(self):
        for field in ('java_executable', 'artifact_dir'):
            with self.subTest(field=field):
                root = self.session(field)

                def mutate(job):
                    if field == 'java_executable':
                        job[field] = '/different-jdk/bin/java'
                    else:
                        job['legacy_job'][field] = '/different-model'

                self.rewire_job(root, 0, mutate)
                with self.assertRaisesRegex(ValueError, 'changed within session'):
                    summarize.summarize(root)

    def test_unknown_files_are_rejected_before_first_summary(self):
        root = self.session()
        for relative in ('.DS_Store', 'worker-000/.DS_Store', 'worker-000/raw/.DS_Store',
                         'worker-000/raw/report.json.tmp.12345', 'stray.txt'):
            with self.subTest(relative=relative):
                path = root / relative
                path.touch()
                with self.assertRaisesRegex(ValueError, 'unknown evidence file: '):
                    summarize.summarize(root)
                path.unlink()
        (root / 'unexpected-directory').mkdir()
        with self.assertRaisesRegex(ValueError, 'unknown evidence directory'):
            summarize.summarize(root)

    def test_legacy_claim_and_ready_markers_are_required_and_checked(self):
        root = self.session()
        for marker in ('worker-claim', 'worker-ready'):
            path = root / 'worker-000/raw' / marker
            original = path.read_bytes()
            with self.subTest(marker=marker, problem='missing'):
                path.unlink()
                with self.assertRaisesRegex(ValueError, 'missing evidence files'):
                    summarize.summarize(root)
                path.write_bytes(original)
            with self.subTest(marker=marker, problem='pid'):
                record = protocol.read_json(path)
                record['pid'] += 1
                budget.atomic_json(path, record)
                with self.assertRaisesRegex(ValueError, 'invalid raw ' + marker):
                    summarize.summarize(root)
                path.write_bytes(original)

    def test_raw_metric_fields_are_independent_of_definition_order(self):
        root = self.session()
        expected = summarize.summarize(root)
        with patch.object(summarize, 'METRICS', tuple(reversed(summarize.METRICS))):
            self.assertEqual(expected, summarize.summarize(root))

    def test_request_inter_token_quantiles_precede_worker_medians(self):
        root = self.session()
        request = protocol.read_json(root / 'worker-000/raw/report.json')['worker']['requests'][6]
        events = [.5]
        for interval in range(1, 128):
            events.append(events[-1] + interval)
        request.update(event_s=events, ttft_s=.5, full_generation_s=events[-1],
                       streaming_decode_tps=127 / (events[-1] - events[0]))
        values = summarize.request_metrics(request, 6)
        self.assertEqual(64, values['inter_token_p50_s'])
        self.assertAlmostEqual(114.4, values['inter_token_p90_s'])

    def test_malformed_raw_reports_fail_even_with_recomputed_hashes(self):
        root = self.session()
        original = (root / 'worker-000/raw/report.json').read_bytes()
        variants = {
            'request count': lambda r: r['worker']['requests'].pop(),
            'request kind': lambda r: r['worker']['requests'][6].update(kind='warmup'),
            'throughput': lambda r: r['worker']['requests'][6].update(streaming_decode_tps=999),
            'event order': lambda r: r['worker']['requests'][6]['event_s'].__setitem__(1, .5),
            'event count': lambda r: r['worker']['requests'][6]['event_s'].pop(),
            'token type': lambda r: r['worker']['requests'][6]['tokens'].__setitem__(0, True),
            'precision': lambda r: r['worker']['identity'].update(
                precision_env='MLX_ENABLE_TF32=0'),
            'instrumented': lambda r: r['worker']['identity'].update(instrumented=True),
            'dirty': lambda r: r['worker']['identity']['code'].update(dirty=True),
            'memory': lambda r: r['worker']['requests'][6].update(memory={'peak_active_bytes': 3}),
            'latency': lambda r: r['worker']['requests'][6].update(ttft_s=.6),
            'load': lambda r: r['worker'].update(load_s=True),
        }
        for name, mutate in variants.items():
            with self.subTest(name=name):
                (root / 'worker-000/raw/report.json').write_bytes(original)
                self.rewire_raw(root, mutate)
                with self.assertRaises(ValueError):
                    summarize.summarize(root)

    def test_unmatched_and_io_affected_cells_remain_explicit(self):
        root = self.session()

        def mutate(raw):
            raw['worker']['requests'][6]['tokens'][0] = 2
            raw['worker']['requests'][6]['io_affected'] = True

        self.rewire_raw(root, mutate)
        cell = summarize.summarize(root)['cells']['qwen3-0.6b/32']
        self.assertTrue(cell['io_affected'])
        self.assertFalse(cell['blocks'][0]['tokens_match'])
        self.assertIsNone(cell['blocks'][0]['java_over_python'])
        self.assertIsNone(cell['java_over_python'])

    def test_repeatability_uses_larger_session_spread_and_five_percent_floor(self):
        first = self.session('first')
        second = self.session('second', session=2)
        result = summarize.repeatability([second, first])
        thresholds = result['thresholds']['qwen3-0.6b/32']
        # Session 2 has medians 10,40,90,160,250,360: (305-25)/125 = 2.24.
        self.assertAlmostEqual(2.24, thresholds['streaming_decode_tps'])
        self.assertEqual(result, summarize.repeatability([first, second]))
        self.assertEqual(.05, thresholds['ttft_s'])
        self.assertEqual([1, 2], [s['session'] for s in result['sessions']])
        with self.assertRaisesRegex(ValueError, 'distinct session roots'):
            summarize.repeatability([first, first])
        mismatched = self.session('other-precision', session=2, precision=0)
        with self.assertRaisesRegex(ValueError, 'precision'):
            summarize.repeatability([first, mismatched])
        duplicate = self.session('duplicate-session')
        with self.assertRaisesRegex(ValueError, 'sessions 1 and 2'):
            summarize.repeatability([first, duplicate])

    def cli(self, *args):
        return subprocess.run([sys.executable, '-I', '-O', str(protocol.HERE / 'summarize.py'),
                               *map(str, args)], capture_output=True, text=True)

    def test_cli_recomputes_summary_and_rejects_missing_extra_and_changed_evidence(self):
        root = self.session()
        output = self.root / 'summary.json'
        self.assertEqual(0, self.cli('session', root, '--output', output).returncode)
        self.assertEqual(0, self.cli('verify', root, output).returncode)
        recorded = output.read_bytes()
        document = protocol.read_json(output)
        document['workers'][0]['warm']['streaming_decode_tps']['median'] = 1
        budget.atomic_json(output, document)
        self.assertNotEqual(0, self.cli('verify', root, output).returncode)
        output.write_bytes(recorded)
        extra = root / 'unlisted-evidence.txt'
        extra.write_text('extra', encoding='utf-8')
        self.assertNotEqual(0, self.cli('verify', root, output).returncode)
        extra.unlink()
        for path in (root / 'worker-000/raw/report.json', root / 'worker-000/host-before.json',
                     root / 'worker-000/stdout.txt'):
            data = path.read_bytes()
            path.unlink()
            self.assertNotEqual(0, self.cli('verify', root, output).returncode)
            path.write_bytes(data + b' ')
            self.assertNotEqual(0, self.cli('verify', root, output).returncode)
            path.write_bytes(data)
        result = self.cli('session', root, '--output', root / 'summary.json')
        self.assertNotEqual(0, result.returncode)
        self.assertFalse((root / 'summary.json').exists())
        self.assertNotEqual(0, self.cli('session', root, '--output', output).returncode)

    def test_cli_verifies_repeatability_and_exact_source_sets(self):
        first, second = self.session('one'), self.session('two', session=2)
        output = self.root / 'repeatability.json'
        result = self.cli('repeatability', first, second, '--output', output)
        self.assertEqual(0, result.returncode, result.stderr)
        result = self.cli('verify-repeatability', second, first, output)
        self.assertEqual(0, result.returncode, result.stderr)
        (second / 'extra').touch()
        self.assertNotEqual(0, self.cli('verify-repeatability', first, second, output).returncode)

    def test_incomplete_or_reordered_session_is_rejected(self):
        root = self.session()
        path = root / 'session-report.json'
        original = protocol.read_json(path)
        for mutate in (lambda r: r.update(status='incomplete'),
                       lambda r: r['workers'].pop(),
                       lambda r: r['workers'][0]['identity'].update(block=2)):
            report = copy.deepcopy(original)
            mutate(report)
            budget.atomic_json(path, report)
            with self.assertRaises(ValueError):
                summarize.summarize(root)

    def test_duplicate_keys_nonfinite_json_and_symlinks_are_rejected(self):
        path = self.root / 'invalid.json'
        for value in ('{"key": 1, "key": 2}', '{"key": NaN}',
                      '{"key": Infinity}', '{"key": 1e309}'):
            path.write_text(value, encoding='utf-8')
            with self.assertRaises(ValueError):
                summarize.read(path)
        root = self.session()
        (root / 'external').symlink_to(path)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            summarize.summarize(root)


if __name__ == '__main__':
    unittest.main()
