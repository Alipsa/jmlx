"""Offline process-cleanup and budget-accounting checks for the WP1 probe runner."""

import base64
import hashlib
import io
import json
import os
import re
import runpy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/decode-performance'))
import async_probe
import budget

COMPILED_IDENTITY = async_probe.compiled_identity
SECRET_VALUES = (
    ('JAVA_TOOL_OPTIONS', '-Djavax.net.ssl.keyStorePassword=hunter2'),
    ('JDK_JAVA_OPTIONS', '-Dfixture.SeCrEt =hidden'),
    ('_JAVA_OPTIONS', '-Dfixture.token=hidden'),
    ('JAVA_OPTS', '-Dfixture.key=hidden'),
    ('HF_AUTH', 'hf_' + 'a' * 20),
    ('HF_AUTH', 'HF_' + 'A' * 20),
    ('HF_AUTH', 'Bearer hf_' + 'aB7' * 10),
)


def stream_stdout(case, repetitions=64):
    lines = ['PHASE91_STREAM_MAIN 100 1']
    for worker in ((1, 2) if case == 'stream-workers' else (0,)):
        owner, stream = (200 + worker, 10 + worker) if worker else (100, 1)
        for i in range(repetitions):
            rejected = {'stream-foreign': 5, 'stream-virtual': 6}.get(case, 0)
            access = 500 + i if rejected else owner
            lines.append(f'PHASE91_STREAM_OBS {i} {worker} {owner} {owner} {owner} '
                         f'{access} {stream} {rejected} {int(case == "stream-virtual")}')
    return '\n'.join(lines) + '\n'


def failure_stdout(case, repetitions=64):
    immediate = case == 'failure-input'
    boundary = 'build' if immediate else 'synchronize'
    error = ('[linalg::inv] Inverses are only defined for square matrices.' if immediate
             else '[Inverse::eval_cpu] LU factorization failed with error code 1')
    operation = 'probe inverse build' if immediate else 'probe synchronize'
    message = base64.b64encode((operation + ': mlx-c call failed with status 1: ' + error)
                              .encode()).decode()
    return ''.join(f'PHASE91_FAILURE_OBS {i} 100 {boundary} {message} 1 1\n'
                   for i in range(repetitions))


SHARED_VERIFIER = ROOT / 'req/plans/evidence/phase9-1-wp1-async-2026-12-15/verify-evidence.py'
FENCE_PINS = ('backend/metal/fence.cpp', 'mlx/utils.h')


def metal_failure_stdout(case, repetitions=64, schema=14, retried=True):
    """Marker: iteration thread attempts boundary message drains [committed].

    With `retried`, iteration 0 lost the enqueue race. Schema 12 prints `1 cpu`; later
    schemas print `gpu cpu raced-dirty-drains`.
    """
    error = '[Inverse::eval_cpu] LU factorization failed with error code 1'
    message = base64.b64encode(
        ('probe synchronize: mlx-c call failed with status 1: ' + error
         + ' at native/scratch/mlx-c/mlx/c/stream.cpp:139').encode()).decode()
    committed = ' 1' if case == 'failure-cache' else ''
    drains = '1 1' if schema == 12 else '1 1 0'
    return ''.join(f'PHASE91_FAILURE_OBS {i} 100 {2 if retried and i == 0 else 1} gpu {message} '
                   f'{drains}{committed}\n'
                   for i in range(repetitions))


def compile_stdout(case, repetitions=64):
    failures = int(case in ('compile-throw', 'compile-invalid'))
    return ''.join(f'PHASE91_COMPILE_OBS {i} 100 100 1 {failures}\n'
                   for i in range(repetitions))


def specialization_stdout(case, repetitions=64):
    # Deliberately independent of the verifier's expected table.
    counts = ((1, 1, 2, 3, 3, 4, 5, 6, 6, 6) if case == 'compile-shaped'
              else (1, 1, 1, 1, 1, 2, 2, 3, 3, 3))
    return ''.join(f'PHASE91_SPECIALIZATION_OBS {i} {step} 100 100 {calls}\n'
                   for i in range(repetitions) for step, calls in enumerate(counts))


def mode_stdout(case, repetitions=64):
    initial = {'compile-mode-disabled': 0, 'compile-mode-no-simplify': 1,
               'compile-mode-no-fuse': 2, 'compile-mode-enabled': 3}[case]
    modes = (initial, 0, 3, 1, 2, 3, initial, 3, 0, 3)
    counts = ((2, 4, 6, 8, 10, 12, 2, 14, 1, 2) if initial == 0
              else (1, 1, 1, 2, 2, 3, 1, 3, 1, 2))
    return ''.join(f'PHASE91_MODE_OBS {i} {step} {mode} 100 100 {counts[step]}\n'
                   for i in range(repetitions) for step, mode in enumerate(modes))


def memory_stdout(case, repetitions=64):
    lines = ['PHASE91_MEMORY_ANCHOR 1024 2097152 2098176 104857600 4194304 16777216']
    for i in range(repetitions):
        owner = 100 + i if case.endswith('-worker') else 100
        calls = 18 if '-eager-' in case else 16 if case.endswith('-signatures') else 1
        for step, active in enumerate((1024, 1049600, 1024)):
            lines.append(f'PHASE91_MEMORY_OBS {i} {step} {owner} {owner} {calls} '
                         f'{active} 2097152 2098176 {104857600 + 1024 * i} {4194304 + 1024 * i} 16777216')
    return '\n'.join(lines) + '\n'


def reload_stdout(case, repetitions=64):
    lines = ['PHASE91_RELOAD_ANCHOR 0 2097152 2098176 104857600 4194304 536870912 1 1000']
    for i in range(repetitions):
        owner = 100 + i if case.endswith('-worker') else 100
        calls = 2 if '-eager' in case else 1
        for step, active in enumerate((0, 394500, 0)):
            lines.append(f'PHASE91_RELOAD_OBS {i} {step} {owner} {owner} {calls} {active} '
                         f'2097152 2098176 {104857600 + 1024 * i} {4194304 + 1024 * i} '
                         f'536870912 1 {1000 + 3 * i + step}')
    return '\n'.join(lines) + '\n'


def pipeline_stdout(case, repetitions=64):
    verifier = runpy.run_path(str(SHARED_VERIFIER))
    tokens = ','.join(map(str, verifier['PIPE_REFERENCE']))
    lines = [f'PHASE91_PIPE_ANCHOR {tokens} 374016']
    boundary = 'synchronize' if case == 'pipeline-failure' else 'none'
    for i in range(repetitions):
        row = verifier['pipeline_expectation'](case, i)
        lines.append(f"PHASE91_PIPE_OBS {i} {row['step']} {row['reason']} {row['emitted']} "
                     f"{row['submitted']} {row['discarded']} {row['committed']} "
                     f"{row['cache_length']} 0 {boundary} {35000 * row['discarded']} 374016")
    return '\n'.join(lines) + '\n'


def cleanup_stdout(case, repetitions=64):
    partial = case == 'compile-cleanup-partial'
    cleaner = case in ('compile-cleanup-traced', 'compile-cleanup-untraced')
    counts = ((0, 0), (0, 0), (1, 0), (1, 1), (1, 1), (1, 1)) if partial else ((1, 1),)
    callbacks = int(case in ('compile-cleanup-traced', 'compile-cleanup-explicit'))
    return ''.join(f'PHASE91_CLEANUP_OBS {i} {step + 1 if partial else 0} '
                   f'100 {200 if cleaner else 100} {callbacks} {source} {compiled} 1 1 '
                   f'{int(cleaner)} {int(cleaner)} {12000000 if cleaner else 0}\n'
                   for i in range(repetitions) for step, (source, compiled) in enumerate(counts))


class AsyncProbeRunnerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.classpath = self.root / 'classpath.txt'
        self.classpath.write_text('fixture-classpath')
        self.ledger = self.root / 'budget.json'
        self.output = self.root / 'output'
        for context in (
                patch.object(async_probe, 'canonical_ledger', return_value=self.ledger),
                patch.object(async_probe, 'checkout_identity', return_value='fixture-head'),
                patch.object(async_probe, 'memory_snapshot',
                             return_value={'unix': 0, 'stdout': 'fixture', 'free_percentage': 96}),
                patch.object(async_probe, 'evidence_identity', return_value={}),
                patch.object(async_probe, 'compiled_identity', return_value={'fixture': True}),
                patch.object(async_probe.sys, 'platform', 'darwin'),
                patch.dict(os.environ, {k: v for k, v in os.environ.items()
                                       if k != 'MLX_DISABLE_COMPILE'
                                       and not re.search('TOKEN|SECRET|PASSWORD|KEY', k, re.I)}, clear=True)):
            context.start()
            self.addCleanup(context.stop)

    def launch(self):
        async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output)

    def test_worker_timeout_confirms_termination(self):
        safety = {'terminated': True}
        with self.assertRaises(subprocess.TimeoutExpired):
            async_probe.run_worker([sys.executable, '-c', 'import time; time.sleep(60)'],
                                   self.root, dict(os.environ), time.monotonic() + 0.1, safety)
        self.assertTrue(safety['terminated'])

    def test_failed_probe_finalizes_and_stops_before_later_cases(self):
        with patch.object(async_probe, 'run_worker', return_value=7) as worker:
            with self.assertRaisesRegex(ValueError, 'probe failed'):
                self.launch()
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('finalized', report['reservation_outcome'])
        self.assertEqual('failed', report['cases'][0]['status'])
        self.assertEqual(7, report['cases'][0]['exit_code'])
        self.assertLess(report['charged_seconds'], async_probe.MAXIMUM)
        self.assertEqual('finished', json.loads(self.ledger.read_text())['entries'][0]['state'])

    def test_all_cases_need_completion_markers_in_both_precision_modes(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            self.launch()
        self.assertEqual(8, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('passed', report['status'])
        self.assertEqual({(p, c) for p in ('1', '0') for c in async_probe.CASES},
                         {(r['precision'], r['case']) for r in report['cases']})

    def test_report_records_inherited_environment_precision_and_java_bytes(self):
        inherited = {'HF_HOME': '/data/hf_cache',
                     'JAVA_TOOL_OPTIONS': '-Dfixture=true', 'MTL_FIXTURE': '1',
                     'DYLD_LIBRARY_PATH': '/fixture', 'MLX_ENABLE_TF32': 'inherited'}
        with patch.dict(os.environ, inherited), \
                patch.object(async_probe, 'run_worker', side_effect=self.completed):
            self.launch()
        report = json.loads((self.output / 'report.json').read_text())
        for key, value in inherited.items():
            self.assertEqual(value, report['inherited_environment'][key])
        self.assertEqual([{'MLX_ENABLE_TF32': p} for p in ('1', '0')],
                         report['precision_environments'])
        self.assertEqual(hashlib.sha256(Path(sys.executable).resolve().read_bytes()).hexdigest(),
                         report['java']['sha256'])
        self.assertEqual(async_probe.REPETITIONS, report['repetitions'])

    def test_workload_is_bound_to_every_worker_and_report(self):
        for workload in async_probe.WORKLOADS:
            with self.subTest(workload=workload):
                output = self.root / workload
                with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
                    async_probe.run(Path(sys.executable).resolve(), self.classpath, output, workload)
                report = json.loads((output / 'report.json').read_text())
                self.assertEqual('jmlx-phase91-async-probes-8', report['schema'])
                self.assertEqual(workload, report['workload'])
                self.assertEqual(8, worker.call_count)
                for row in report['cases']:
                    self.assertIn('-Djmlx.phase91.workload=' + workload, row['command'])

    def test_invalid_workload_is_rejected_before_budget_or_report(self):
        with self.assertRaisesRegex(ValueError, 'unknown async workload'):
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output, 'UNKNOWN')
        self.assertFalse(self.ledger.exists())
        self.assertFalse(self.output.exists())

    def test_memory_suite_records_witnesses_and_finalizes(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='compile-memory')
        self.assertEqual(12, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('jmlx-phase91-async-probes-20', report['schema'])
        self.assertEqual('finalized', report['reservation_outcome'])
        self.assertEqual(2304, sum(len(row['memory_observations']['observations'])
                                   for row in report['cases']))

    def test_memory_parser_rejects_missing_witness_release_growth_and_wrong_workers(self):
        verifier = runpy.run_path(str(SHARED_VERIFIER))
        for parse in (async_probe.memory_observations, verifier['memory_observations']):
            for case in async_probe.suite_cases('compile-memory'):
                valid = memory_stdout(case, 2)
                self.assertEqual(6, len(parse(valid, 2, case)['observations']))
                mutations = (
                    ('', 'missing or duplicated memory'),
                    (valid + 'PHASE91_MEMORY_BAD\n', 'missing or duplicated memory'),
                    (valid.replace('OBS 0 1', 'OBS 0 2'), 'memory observation order'),
                    (valid.replace(' 100 100 ', ' 100 200 '), 'callback left owner'),
                    (valid.replace('1049600', '1049599'), 'retention witness missing'),
                    (valid.replace('1049600', '2098177'), 'invalid memory counters'),
                    (valid.replace(' 2097152 ', ' -1 ', 1), 'invalid memory anchor'),
                    (valid.replace(' 104857600', ' 0'), 'invalid memory anchor'),
                )
                for invalid, message in mutations:
                    with self.subTest(case=case, message=message):
                        with self.assertRaisesRegex(ValueError, message):
                            parse(invalid, 2, case)
                lines = valid.splitlines()
                for column, value, message in ((6, 20000, 'not released'),
                                               (7, 40000000, 'finite envelope'),
                                               (9, 300000000, 'finite envelope')):
                    fields = lines[3].split()
                    fields[column] = str(value)
                    tampered = lines.copy()
                    tampered[3] = ' '.join(fields)
                    with self.assertRaisesRegex(ValueError, message):
                        parse('\n'.join(tampered), 2, case)
                if case.endswith('-worker'):
                    with self.assertRaisesRegex(ValueError, 'worker thread reused'):
                        parse(valid.replace(' 101 101 ', ' 100 100 '), 2, case)

    def test_reload_suite_fixes_the_heap_and_records_witnesses(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='compile-reload')
        self.assertEqual(8, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('jmlx-phase91-async-probes-21', report['schema'])
        for row in report['cases']:
            for flag in ('-Xms512m', '-Xmx512m', '-XX:+AlwaysPreTouch'):
                self.assertIn(flag, row['command'])
            self.assertEqual(63, row['reload_observations']['after_close_trend']['transitions'])

    def test_reload_parser_rejects_bad_witnesses(self):
        parse = async_probe.reload_observations
        for case in async_probe.suite_cases('compile-reload'):
            valid = reload_stdout(case, 2)
            self.assertEqual(6, len(parse(valid, 2, case)['observations']))
            owner = 101 if case.endswith('-worker') else 100
            calls = 2 if '-eager' in case else 1
            for invalid, message in (
                    ('', 'missing or duplicated reload'),
                    (valid.replace('OBS 0 1', 'OBS 0 2'), 'reload observation order'),
                    (valid.replace(' 394500 ', ' 394495 '), 'retention witness missing'),
                    (valid.replace(f'OBS 1 2 {owner} {owner}', f'OBS 1 2 {owner} 7'),
                     'left owner thread'),
                    (valid.replace('536870912 1 1003', '536870913 1 1003'), 'heap was not fixed'),
                    (valid.replace('536870912 1 1003', '536870912 0 1003'),
                     'invalid reload counters'),
                    (valid.replace(f'OBS 1 2 {owner} {owner} {calls} 0 ',
                                   f'OBS 1 2 {owner} {owner} {calls} 20000 '),
                     'not released after close')):
                with self.subTest(case=case, message=message), \
                        self.assertRaisesRegex(ValueError, message):
                    parse(invalid, 2, case)

    def test_memory_heap_counters_and_growth_flags_are_checked(self):
        verifier = runpy.run_path(str(SHARED_VERIFIER))
        for parse in (async_probe.memory_observations, verifier['memory_observations']):
            valid = memory_stdout('compile-memory-reuse', 2)
            result = parse(valid, 2, 'compile-memory-reuse')
            self.assertTrue(result['after_close_trend']['rss_increased_every_cycle'])
            self.assertEqual(1, result['after_close_trend']['positive_rss_transitions'])
            self.assertEqual(1024, result['after_close_trend']['rss_net_growth_bytes'])
            for invalid in (valid.replace('4194304', '16777217', 1),
                            valid.replace('4195328', '16777217', 1)):
                with self.assertRaisesRegex(ValueError, 'heap counters'):
                    parse(invalid, 2, 'compile-memory-reuse')
            # Schema 20 must not accept missing heap fields or silently fall back to schema 19.
            legacy = '\n'.join(' '.join(line.split()[:-2]) for line in valid.splitlines())
            with self.assertRaisesRegex(ValueError, 'invalid memory anchor'):
                parse(legacy, 2, 'compile-memory-reuse')
        legacy = '\n'.join(' '.join(line.split()[:-2]) for line in valid.splitlines())
        self.assertNotIn('after_close_trend', verifier['memory_observations'](
            legacy, 2, 'compile-memory-reuse', verifier['SCHEMA_19']))

    def test_memory_bad_witness_stops_worker_sequence_and_finalizes(self):
        def missing(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text(path.read_text().replace('1049600', '1049599'))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=missing) as worker:
            with self.assertRaisesRegex(ValueError, 'retention witness missing'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='compile-memory')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('finalized', report['reservation_outcome'])
        self.assertEqual('failed', report['cases'][0]['status'])

    def test_mode_suite_records_all_boundaries_and_finalizes(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='compile-modes')
        self.assertEqual(8, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('jmlx-phase91-async-probes-18', report['schema'])
        self.assertEqual('finalized', report['reservation_outcome'])
        self.assertEqual(5120, sum(len(row['mode_observations']) for row in report['cases']))

    def test_mode_values_do_not_depend_on_case_order(self):
        verifier = runpy.run_path(str(SHARED_VERIFIER))
        parse = verifier['mode_observations']
        cases = verifier['MODE_CASES']
        with patch.dict(parse.__globals__, MODE_CASES=tuple(reversed(cases))):
            for case in cases:
                self.assertEqual(10, len(parse(mode_stdout(case, 1), 1, case)))

    def test_mode_parser_rejects_bad_boundaries_modes_counts_and_threads(self):
        verifier = runpy.run_path(str(SHARED_VERIFIER))
        for parse in (async_probe.mode_observations, verifier['mode_observations']):
            for case in async_probe.suite_cases('compile-modes'):
                valid = mode_stdout(case, 2)
                self.assertEqual(20, len(parse(valid, 2, case)))
                invalid_rows = [('', 'missing or duplicated mode'),
                                (valid + valid, 'missing or duplicated mode'),
                                (valid.replace('MODE_OBS', 'MODE_BAD'), 'invalid mode observation')]
                for row in range(20):
                    for field, value, message in (
                            (1, '99', 'mode observation order'),
                            (2, '99', 'mode observation order'),
                            (3, '4', 'invalid mode observation'),
                            (4, '0', 'invalid mode observation'),
                            (5, '200', 'mode callback left owner thread'),
                            (6, '99', 'unexpected mode trace count')):
                        lines = valid.splitlines()
                        fields = lines[row].split()
                        fields[field] = value
                        lines[row] = ' '.join(fields)
                        invalid_rows.append(('\n'.join(lines), message))
                    lines = valid.splitlines()
                    fields = lines[row].split()
                    fields[3] = str((int(fields[3]) + 1) % 4)
                    lines[row] = ' '.join(fields)
                    invalid_rows.append(('\n'.join(lines), 'unexpected compile mode'))
                lines = valid.splitlines()
                fields = lines[1].split()
                fields[4] = fields[5] = '101'
                lines[1] = ' '.join(fields)
                invalid_rows.append(('\n'.join(lines), 'mode owner thread changed'))
                for invalid, message in invalid_rows:
                    with self.subTest(case=case, message=message):
                        with self.assertRaisesRegex(ValueError, message):
                            parse(invalid, 2, case)
                with self.assertRaisesRegex(ValueError, 'unknown mode case'):
                    parse(valid, 2, 'compile-unknown')

    def test_mode_missing_observations_stops_and_finalizes(self):
        def missing(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text('\n'.join(line for line in path.read_text().splitlines()
                                      if not line.startswith('PHASE91_MODE_')))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=missing) as worker:
            with self.assertRaisesRegex(ValueError, 'missing or duplicated mode'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='compile-modes')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_mode_environment_rejected_before_native_launch_or_budget(self):
        for value in ('', '1'):
            with patch.dict(os.environ, {'MLX_DISABLE_COMPILE': value}), \
                    patch.object(async_probe, 'run_worker') as worker:
                with self.assertRaisesRegex(ValueError, 'MLX_DISABLE_COMPILE is present'):
                    async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                    suite='compile-modes')
            worker.assert_not_called()
            self.assertFalse(self.ledger.exists())
            self.assertFalse(self.output.exists())

    def test_cleanup_suite_records_all_cases_and_finalizes(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='compile-cleanup')
        self.assertEqual(8, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('jmlx-phase91-async-probes-17', report['schema'])
        self.assertEqual('finalized', report['reservation_outcome'])
        self.assertEqual(1152, sum(len(row['cleanup_observations']) for row in report['cases']))

    def test_cleanup_parser_rejects_bad_order_threads_counts_collection_and_timing(self):
        verifier = runpy.run_path(str(SHARED_VERIFIER))
        for parse in (async_probe.cleanup_observations, verifier['cleanup_observations']):
            for case in async_probe.suite_cases('compile-cleanup'):
                valid = cleanup_stdout(case, 2)
                self.assertEqual(12 if case.endswith('partial') else 2, len(parse(valid, 2, case)))
                cleaner = case.endswith(('traced', 'untraced'))
                invalid_rows = [('', 'missing or duplicated cleanup'),
                                (valid + valid, 'missing or duplicated cleanup'),
                                (valid.replace('OBS 0', 'OBS 1'), 'cleanup observation order'),
                                (valid.replace('CLEANUP_OBS', 'CLEANUP_BAD'), 'invalid cleanup observation')]
                for field, value, message in (
                        (3, '0', 'invalid cleanup thread'),
                        (4, '100' if cleaner else '200', 'wrong cleanup execution thread'),
                        (5, '2', 'unexpected cleanup callback count'),
                        (6, '2', 'wrong cleanup release counts'),
                        (7, '2', 'wrong cleanup release counts'),
                        (8, '2', 'wrong cleanup release counts'),
                        (9, '2', 'wrong cleanup release counts'),
                        (10, '0' if cleaner else '1', 'collection proof missing or unexpected'),
                        (11, '2001', 'cleanup detection timing'),
                        (12, '0' if cleaner else '1', 'cleanup detection timing')):
                    lines = valid.splitlines()
                    fields = lines[0].split()
                    fields[field] = value
                    lines[0] = ' '.join(fields)
                    invalid_rows.append(('\n'.join(lines), message))
                lines = valid.splitlines()
                fields = lines[1].split()
                fields[3], fields[4] = '101', '201' if cleaner else '101'
                lines[1] = ' '.join(fields)
                invalid_rows.append(('\n'.join(lines), 'cleanup owner thread changed'))
                for invalid, message in invalid_rows:
                    with self.subTest(case=case, message=message):
                        with self.assertRaisesRegex(ValueError, message):
                            parse(invalid, 2, case)
                with self.assertRaisesRegex(ValueError, 'unknown cleanup case'):
                    parse(valid, 2, 'compile-unknown')

    def test_cleanup_partial_parser_checks_all_construction_checkpoints(self):
        for stage in range(6):
            lines = cleanup_stdout('compile-cleanup-partial', 1).splitlines()
            fields = lines[stage].split()
            fields[6] = '2'
            lines[stage] = ' '.join(fields)
            with self.subTest(stage=stage):
                with self.assertRaisesRegex(ValueError, 'wrong cleanup release counts'):
                    async_probe.cleanup_observations('\n'.join(lines), 1, 'compile-cleanup-partial')

    def test_cleanup_missing_observations_stops_and_finalizes(self):
        def missing(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text('\n'.join(line for line in path.read_text().splitlines()
                                      if not line.startswith('PHASE91_CLEANUP_')))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=missing) as worker:
            with self.assertRaisesRegex(ValueError, 'missing or duplicated cleanup'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='compile-cleanup')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_specialization_suite_records_both_modes_and_finalizes(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='compile-specialization')
        self.assertEqual(4, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('jmlx-phase91-async-probes-16', report['schema'])
        self.assertEqual('finalized', report['reservation_outcome'])
        for row in report['cases']:
            self.assertEqual(64, len(row['specialization_observations']))

    def test_specialization_parser_checks_every_boundary_and_owner(self):
        verifier = runpy.run_path(str(SHARED_VERIFIER))
        for parse in (async_probe.specialization_observations,
                      verifier['specialization_observations']):
            for case in async_probe.suite_cases('compile-specialization'):
                valid = specialization_stdout(case, 2)
                self.assertEqual(2, len(parse(valid, 2, case)))
                invalid_rows = (
                    ('', 'missing or duplicated specialization'),
                    (valid + valid, 'missing or duplicated specialization'),
                    (valid.replace('OBS 0 0', 'OBS 0 1'), 'specialization observation order'),
                    (valid.replace('100 100', '100 200'), 'callback left owner thread'),
                    (valid.replace('OBS 1 0 100 100', 'OBS 1 0 101 101'), 'owner thread changed'),
                    (valid.replace('OBS 0 0', 'BAD 0 0'), 'invalid specialization observation marker'))
                for invalid, message in invalid_rows:
                    with self.subTest(case=case, message=message):
                        with self.assertRaisesRegex(ValueError, message):
                            parse(invalid, 2, case)
                for step in range(10):
                    lines = valid.splitlines()
                    fields = lines[step].split()
                    fields[-1] = str(int(fields[-1]) + 1)
                    lines[step] = ' '.join(fields)
                    with self.subTest(case=case, step=step):
                        with self.assertRaisesRegex(ValueError, 'unexpected specialization trace count'):
                            parse('\n'.join(lines), 2, case)
                with self.assertRaisesRegex(ValueError, 'unknown specialization case'):
                    parse(valid, 2, 'compile-unknown')

    def test_missing_specialization_observations_stops_and_finalizes(self):
        def missing(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text('\n'.join(line for line in path.read_text().splitlines()
                                      if not line.startswith('PHASE91_SPECIALIZATION_')))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=missing) as worker:
            with self.assertRaisesRegex(ValueError, 'missing or duplicated specialization'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='compile-specialization')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_compile_suite_records_both_modes_and_finalizes(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='compile-lifecycle')
        self.assertEqual(8, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('jmlx-phase91-async-probes-15', report['schema'])
        self.assertEqual('finalized', report['reservation_outcome'])
        for row in report['cases']:
            self.assertEqual(64, len(row['compile_observations']))

    def test_compile_verifier_is_not_loaded_at_import(self):
        path = ROOT / 'tools/decode-performance/async_probe.py'
        with patch.object(Path, 'read_bytes', autospec=True,
                          side_effect=Path.read_bytes) as read, \
                patch('builtins.compile', wraps=compile) as compile_code:
            runpy.run_path(str(path))
        verifier = SHARED_VERIFIER.resolve()
        self.assertNotIn(verifier, [Path(call.args[0]).resolve() for call in read.call_args_list])
        compiled_files = [Path(call.kwargs.get('filename',
                                              call.args[1] if len(call.args) > 1 else '')).resolve()
                          for call in compile_code.call_args_list]
        self.assertNotIn(verifier, compiled_files)

    def test_compile_protocol_executes_the_bytes_it_hashed(self):
        verifier = self.root / 'verify-evidence.py'
        code = (b"observed_file = __file__\n"
                b"if __name__ == '__main__':\n"
                b"    raise RuntimeError('must not run main')\n"
                b"marker = 'verified'\n")
        verifier.write_bytes(code)
        read_bytes = Path.read_bytes

        def read_and_replace(path):
            original = read_bytes(path)
            path.write_text("raise RuntimeError('must not execute replacement')")
            return original

        with patch.object(async_probe, 'COMPILE_VERIFIER', verifier), \
                patch.object(async_probe, 'COMPILE_VERIFIER_SHA256',
                             hashlib.sha256(code).hexdigest()), \
                patch.object(Path, 'read_bytes', autospec=True,
                             side_effect=read_and_replace) as read:
            namespace = async_probe.compile_protocol()
        read.assert_called_once_with(verifier)
        self.assertEqual('verified', namespace['marker'])
        self.assertEqual(str(verifier), namespace['observed_file'])
        self.assertNotEqual('__main__', namespace['__name__'])

    def test_stale_compile_verifier_only_blocks_compile_before_budget(self):
        verifier = self.root / 'verify-evidence.py'
        verifier.write_text('raise RuntimeError("must not execute unverified code")')
        with patch.object(async_probe, 'COMPILE_VERIFIER', verifier):
            with self.assertRaisesRegex(ValueError, 'compile verifier digest mismatch'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='compile-lifecycle')
            with self.assertRaisesRegex(ValueError, 'compile verifier digest mismatch'):
                async_probe.compile_observations('', 1, 'compile-unary')
            self.assertFalse(self.ledger.exists())
            self.assertFalse(self.output.exists())
            with patch.object(async_probe, 'run_worker', side_effect=self.completed):
                self.launch()
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_pipeline_suite_records_outcomes_and_boundaries(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='pipeline')
        self.assertEqual(12, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('jmlx-phase91-async-probes-23', report['schema'])
        rows = {row['case']: row['pipeline_observations'] for row in report['cases']}
        self.assertEqual({'synchronize': 64}, rows['pipeline-failure']['boundaries'])
        self.assertEqual({'none': 64}, rows['pipeline-max']['boundaries'])

    def test_pipeline_parser_rejects_bad_outcomes(self):
        parse = async_probe.pipeline_observations
        for case in async_probe.suite_cases('pipeline'):
            valid = pipeline_stdout(case, 2)
            self.assertEqual(2, len(parse(valid, 2, case)['observations']))
            lines = valid.splitlines()
            fields = lines[1].split()
            for index, value, message in (
                    (1, '1', 'observation order'),
                    (4, str(int(fields[4]) + 1), 'differs from the scenario'),
                    (7, str(int(fields[7]) + 1), 'differs from the scenario'),
                    (9, fields[5], 'pending count'),
                    (10, 'current' if case != 'pipeline-failure' else 'none', 'failure boundary'),
                    (12, '400401', 'memory retained')):
                tampered = list(fields)
                tampered[index] = value
                with self.assertRaisesRegex(ValueError, message):
                    parse('\n'.join([lines[0], ' '.join(tampered), lines[2]]), 2, case)
            with self.assertRaisesRegex(ValueError, 'missing or duplicated'):
                parse(lines[0], 2, case)
            with self.assertRaisesRegex(ValueError, 'invalid pipeline anchor'):
                parse(valid.replace('ANCHOR 67,', 'ANCHOR 66,'), 2, case)

    def test_pipeline_parser_accepts_a_lost_step_only_with_its_own_outcome(self):
        verifier = runpy.run_path(str(SHARED_VERIFIER))
        for parse in (async_probe.pipeline_observations, verifier['pipeline_observations']):
            anchor, row = pipeline_stdout('pipeline-failure', 1).splitlines()
            fields = row.split()

            def line(reason, boundary):
                changed = list(fields)
                changed[3], changed[10] = reason, boundary
                return anchor + '\n' + ' '.join(changed)

            for boundary in ('current', 'enqueue'):
                parse(line('SPECULATIVE_FAILURE', boundary), 1, 'pipeline-failure')
            for reason, boundary, message in (
                    ('STOP_TOKEN', 'current', 'lost-step boundary'),
                    ('SPECULATIVE_FAILURE', 'synchronize', 'lost-step boundary'),
                    ('MAX_TOKENS', 'current', 'differs from the scenario')):
                with self.assertRaisesRegex(ValueError, message):
                    parse(line(reason, boundary), 1, 'pipeline-failure')

    def test_pipeline_cases_match_java_probe(self):
        source = (ROOT / 'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91AsyncProbe.java')
        declaration = re.search(r'PIPELINE_CASES =\s*List\.of\((.*?)\);',
                                source.read_text(), re.DOTALL).group(1)
        self.assertEqual(list(async_probe.suite_cases('pipeline')),
                         re.findall(r'"(pipeline-[a-z]+)"', declaration))

    def test_compile_cases_match_java_probe(self):
        source = (ROOT / 'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91AsyncProbe.java')
        declaration = re.search(r'List\.of\(\s*("compile-unary".*?)\)\s*\.contains\(mode\)',
                                source.read_text(), re.DOTALL).group(1)
        cases = re.findall(r'"(compile-[a-z-]+)"', declaration)
        self.assertEqual(list(async_probe.suite_cases('compile-lifecycle'))
                         + list(async_probe.suite_cases('compile-specialization'))
                         + list(async_probe.suite_cases('compile-modes'))
                         + list(async_probe.suite_cases('compile-memory'))
                         + list(async_probe.suite_cases('compile-reload'))
                         + list(async_probe.suite_cases('compile-cleanup')), cases)

    def test_compile_parser_rejects_missing_rows_wrong_threads_retraces_and_failures(self):
        verifier = runpy.run_path(str(SHARED_VERIFIER))
        for parse in (async_probe.compile_observations, verifier['compile_observations']):
            for case in async_probe.suite_cases('compile-lifecycle'):
                valid = compile_stdout(case, 2)
                self.assertEqual(2, len(parse(valid, 2, case)))
                wrong_failures = 1 - int(case in ('compile-throw', 'compile-invalid'))
                invalid_rows = (
                    ('', 'missing or duplicated compile'),
                    (valid + valid, 'missing or duplicated compile'),
                    (valid.replace('100 100', '100 200'), 'compile callback left owner thread'),
                    (valid.replace('OBS 0', 'OBS 1'), 'compile observation order'),
                    (valid.replace('100 100 1', '100 100 2'), 'unexpected compile trace count'),
                    (re.sub(r'1 [01]\n', f'1 {wrong_failures}\n', valid),
                     'wrong compile failure count'),
                    (valid.replace('OBS 1 100 100', 'OBS 1 101 101'),
                     'compile owner thread changed'),
                    (valid.replace('OBS 0', 'BAD 0'), 'invalid compile observation marker'),
                    (valid + 'PHASE91_COMPILE_BAD\n', 'missing or duplicated compile'))
                for invalid, message in invalid_rows:
                    with self.subTest(case=case, invalid=invalid):
                        with self.assertRaisesRegex(ValueError, message):
                            parse(invalid, 2, case)
                with self.assertRaisesRegex(ValueError, 'unknown compile case'):
                    parse(valid, 2, 'compile-unknown')

    def test_compile_missing_observations_stops_and_finalizes(self):
        def missing(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text('\n'.join(line for line in path.read_text().splitlines()
                                      if not line.startswith('PHASE91_COMPILE_')))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=missing) as worker:
            with self.assertRaisesRegex(ValueError, 'missing or duplicated compile'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='compile-lifecycle')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_stream_suite_runs_four_cases_in_each_precision_and_records_identities(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='streams')
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('jmlx-phase91-async-probes-9', report['schema'])
        self.assertEqual(8, worker.call_count)
        for row in report['cases']:
            observed = row['stream_observations']
            self.assertEqual(100, observed['main_thread'])
            self.assertEqual(128 if row['case'] == 'stream-workers' else 64,
                             len(observed['observations']))
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_stream_suite_rejects_missing_observations_and_stops_before_next_jvm(self):
        def missing(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text('\n'.join(line for line in path.read_text().splitlines()
                                      if not line.startswith('PHASE91_STREAM_OBS')))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=missing) as worker:
            with self.assertRaisesRegex(ValueError, 'missing or duplicated stream observations'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='streams')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_stream_suite_rejects_other_workloads_before_reservation(self):
        with self.assertRaisesRegex(ValueError, 'requires MATMUL_128'):
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            workload='MATMUL_512', suite='streams')
        self.assertFalse(self.ledger.exists())
        self.assertFalse(self.output.exists())

    def test_stream_parser_rejects_wrong_threads_streams_guards_and_order(self):
        verifier = runpy.run_path(str(ROOT / 'req/plans/evidence'
                                     '/phase9-1-wp1-async-2026-12-15/verify-evidence.py'))
        for source, parse in (('runner', async_probe.stream_observations),
                              ('verifier', verifier['stream_observations'])):
            with self.subTest(parser=source):
                valid = stream_stdout('stream-workers', 1)
                self.assertEqual(2, len(parse(valid, 1, 'stream-workers')['observations']))
                mutations = [valid.replace('PHASE91_STREAM_MAIN 100 1', ''),
                             valid + 'PHASE91_STREAM_MAIN 100 1\n',
                             valid.replace('0 1 201 201 201 201 11 0 0', '0 1 201 100 201 201 11 0 0'),
                             valid.replace('0 1 201 201 201 201 11 0 0', '0 1 201 201 100 201 11 0 0'),
                             valid.replace('202 202 202 202 12', '201 201 201 201 12'),
                             valid.replace('202 202 202 202 12', '202 202 202 202 11'),
                             valid.replace('201 201 201 201 11', '201 201 201 201 1'),
                             valid.replace('0 2 202', '1 2 202'),
                             valid.replace('11 0 0', '11 1 0'),
                             valid.replace('11 0 0', '11 0 1')]
                for stdout in mutations:
                    with self.subTest(stdout=stdout), self.assertRaises(ValueError):
                        parse(stdout, 1, 'stream-workers')
                for case in ('stream-foreign', 'stream-virtual'):
                    valid = stream_stdout(case, 1)
                    for stdout in (valid.replace('500', '100'),
                                   valid.replace(' 5 0', ' 4 0') if case == 'stream-foreign'
                                   else valid.replace(' 6 1', ' 5 1')):
                        with self.subTest(case=case), self.assertRaises(ValueError):
                            parse(stdout, 1, case)

    def test_failure_parsers_require_causes_boundaries_order_and_recovery(self):
        verifier = runpy.run_path(str(ROOT / 'req/plans/evidence'
                                     '/phase9-1-wp1-async-2026-12-15/verify-evidence.py'))
        for source, parse in (('runner', async_probe.failure_observations),
                              ('verifier', verifier['failure_observations'])):
            for case in ('failure-input', 'failure-async'):
                valid = failure_stdout(case, 2)
                self.assertEqual(2, len(parse(valid, 2, case)))
                tokens = valid.splitlines()[0].split()
                mutations = [valid + valid, valid.replace('OBS 0 ', 'OBS 1 '),
                             valid.replace(' 1 1', ' 0 1'), valid.replace(' 1 1', ' 1 0'),
                             valid.replace(tokens[4], base64.b64encode(b'wrong cause').decode()),
                             valid.replace(' 100 ', ' 0 '),
                             valid.replace('build', 'synchronize') if case == 'failure-input'
                             else valid.replace('synchronize', 'build')]
                lines = valid.splitlines(keepends=True)
                mutations.append(lines[0] + lines[1].replace(' 100 ', ' 101 ', 1))
                # Preserve the expected native cause while falsifying its observing operation.
                message = base64.b64decode(tokens[4]).decode().replace('probe ', 'wrong ')
                mutations.append(valid.replace(tokens[4], base64.b64encode(message.encode()).decode()))
                if case == 'failure-async':
                    for old_message, new_message in (('error code 1', 'error code 10'),
                                                     ('status 1:', 'status 2:')):
                        message = base64.b64decode(tokens[4]).decode().replace(old_message, new_message)
                        mutations.append(valid.replace(tokens[4], base64.b64encode(message.encode()).decode()))
                    mutations.append(valid.replace('synchronize', 'enqueue').replace(
                        tokens[4], base64.b64encode(base64.b64decode(tokens[4]).replace(
                            b'probe synchronize', b'probe async enqueue')).decode()))
                for stdout in mutations:
                    with self.subTest(parser=source, case=case, stdout=stdout), self.assertRaises(ValueError):
                        parse(stdout, 2, case)

    def test_failure_suite_records_all_four_workers(self):
        def completed(command, directory, environment, deadline, safety):
            case = command[-2]
            (directory / 'stdout.txt').write_text(
                'default device GPU; matrix size 128\nPHASE91_WORKLOAD MATMUL_128\n'
                + failure_stdout(case) + f'PHASE91_ASYNC_OK {case} 64\n')
            (directory / 'stderr.txt').write_text('')
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output, suite='failures')
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual(4, worker.call_count)
        self.assertEqual('jmlx-phase91-async-probes-10', report['schema'])
        self.assertTrue(all(len(r['failure_observations']) == 64 for r in report['cases']))

    def test_metal_failure_parsers_require_gpu_boundary_cause_flags_and_recovery(self):
        verifier = runpy.run_path(str(ROOT / 'req/plans/evidence'
                                     '/phase9-1-wp1-async-2026-12-15/verify-evidence.py'))
        for source, parse in (('runner', async_probe.delayed_gpu_failure_observations),
                              ('verifier', verifier['delayed_gpu_failure_observations'])):
            for case in ('failure-metal', 'failure-cache'):
                valid = metal_failure_stdout(case, 2)
                parsed = parse(valid, 2, case)
                self.assertEqual(2, len(parsed))
                self.assertEqual([2, 1], [o['attempts'] for o in parsed])
                self.assertTrue(parsed[0]['gpu_drain_clean'])
                self.assertEqual(0, parsed[0]['raced_dirty_drains'])
                self.assertTrue(parsed[0]['cpu_drain_rethrew'])
                self.assertEqual(case == 'failure-cache',
                                 parsed[0]['retained_input_intact'])
                line = valid.splitlines()[0]
                tokens = line.split()
                encoded = tokens[5]
                flags = ' 1 1 0 1\n' if case == 'failure-cache' else ' 1 1 0\n'
                self.assertEqual(1, parse(valid.replace(' 1 1 0', ' 1 1 1', 1), 2, case)
                                 [0]['raced_dirty_drains'])
                mutations = [valid + valid, valid.replace('OBS 0 ', 'OBS 1 '),
                             valid.replace(' 100 ', ' 0 '),
                             valid.replace(flags, flags.replace(' 1 1 0', ' 0 1 0'), 1),
                             valid.replace(flags, flags.replace(' 1 1 0', ' 1 0 0'), 1),
                             valid.replace(' 1 1 0', ' 1 1 2', 1),
                             valid.replace(' 1 1 0 1', ' 1 1 0') if case == 'failure-cache'
                             else valid.replace(' 1 1 0', ' 1 1 0 1'),
                             valid.replace(' gpu ', ' cpu '), valid.replace(' gpu ', ' enqueue '),
                             valid.replace(' 1 gpu ', ' 0 gpu '), valid.replace(' 1 gpu ', ' 5 gpu '),
                             valid.replace(encoded, base64.b64encode(b'wrong cause').decode())]
                lines = valid.splitlines(keepends=True)
                mutations.append(lines[0] + lines[1].replace(' 100 ', ' 101 ', 1))
                # Preserve the expected native cause while falsifying its observing operation.
                message = base64.b64decode(encoded).decode().replace('probe ', 'wrong ')
                mutations.append(valid.replace(encoded, base64.b64encode(message.encode()).decode()))
                # The retained cause must survive GPU-stream poisoning exactly.
                message = base64.b64decode(encoded).decode().replace('error code 1', 'error code 10')
                mutations.append(valid.replace(encoded, base64.b64encode(message.encode()).decode()))
                for stdout in mutations:
                    with self.subTest(parser=source, case=case, stdout=stdout), \
                            self.assertRaises(ValueError):
                        parse(stdout, 2, case)

    def test_metal_failure_suite_refuses_fast_fence_environment(self):
        with patch.dict(os.environ, {'MLX_METAL_FAST_SYNCH': '0'}):
            with self.assertRaisesRegex(ValueError, 'MLX_METAL_FAST_SYNCH'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='failures-metal')

    def test_metal_failure_suite_requires_one_retry_across_workers(self):
        def completed(command, directory, environment, deadline, safety):
            case = command[-2]
            (directory / 'stdout.txt').write_text(
                'default device GPU; matrix size 128\nPHASE91_WORKLOAD MATMUL_128\n'
                + metal_failure_stdout(case, retried=False)
                + f'PHASE91_ASYNC_OK {case} 64\n')
            (directory / 'stderr.txt').write_text('')
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=completed):
            with self.assertRaisesRegex(ValueError, 'no enqueue-race retry'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='failures-metal')

    def test_metal_failure_suite_records_all_four_workers(self):
        def completed(command, directory, environment, deadline, safety):
            case = command[-2]
            (directory / 'stdout.txt').write_text(
                'default device GPU; matrix size 128\nPHASE91_WORKLOAD MATMUL_128\n'
                + metal_failure_stdout(case) + f'PHASE91_ASYNC_OK {case} 64\n')
            (directory / 'stderr.txt').write_text('')
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='failures-metal')
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual(4, worker.call_count)
        self.assertEqual('jmlx-phase91-async-probes-14', report['schema'])
        self.assertEqual('failures-metal', report['probe_suite'])
        self.assertTrue(all(len(r['failure_observations']) == 64 for r in report['cases']))
        self.assertTrue(all(o['gpu_drain_clean'] and o['cpu_drain_rethrew']
                            for r in report['cases'] for o in r['failure_observations']))
        self.assertEqual(
            {'failure-cache'},
            {r['case'] for r in report['cases']
             if any(o['retained_input_intact'] for o in r['failure_observations'])})
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_workload_marker_must_match_before_next_worker(self):
        def wrong(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text(path.read_text().replace('MATMUL_128', 'MATMUL_16'))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=wrong) as worker:
            with self.assertRaisesRegex(ValueError, 'workload marker missing or differs'):
                self.launch()
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('failed', report['cases'][0]['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_matrix_size_marker_must_match_before_next_worker(self):
        for workload in async_probe.WORKLOADS:
            size = {'MATMUL_16': 16, 'MATMUL_512': 512}.get(workload, 128)
            marker = f'default device GPU; matrix size {size}\n'
            for i, replacement in enumerate(('', marker.replace(str(size), str(size * 10)),
                                               marker + marker)):
                with self.subTest(workload=workload, replacement=replacement):
                    def wrong(command, directory, environment, deadline, safety):
                        self.completed(command, directory, environment, deadline, safety)
                        path = directory / 'stdout.txt'
                        path.write_text(path.read_text().replace(marker, replacement))
                        return 0

                    output = self.root / f'{workload}-{i}'
                    with patch.object(async_probe, 'run_worker', side_effect=wrong) as worker:
                        with self.assertRaisesRegex(ValueError, 'matrix size marker missing or differs'):
                            async_probe.run(Path(sys.executable).resolve(), self.classpath,
                                            output, workload)
                    self.assertEqual(1, worker.call_count)
                    report = json.loads((output / 'report.json').read_text())
                    self.assertEqual('incomplete', report['status'])
                    self.assertEqual('failed', report['cases'][0]['status'])
                    self.assertEqual(0, report['cases'][0]['exit_code'])
                    self.assertEqual('finalized', report['reservation_outcome'])
                    entry = json.loads(self.ledger.read_text())['entries'][-1]
                    self.assertEqual('finished', entry['state'])

    def test_cleaner_suite_records_two_workers_and_memory_observations(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='cleaner')
        self.assertEqual(2, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('passed', report['status'])
        self.assertEqual('cleaner', report['probe_suite'])
        for row in report['cases']:
            self.assertEqual('cleaner', row['case'])
            self.assertNotIn('pending_at_close', row)
            self.assertEqual(async_probe.REPETITIONS, len(row['cleaner_observations']))
            self.assertTrue(all(o['scope_collected'] for o in row['cleaner_observations']))
            self.assertEqual({False, True},
                             {o['pending_before_drop'] for o in row['cleaner_observations']})

    def test_non_overlap_cases_reject_pending_markers_before_next_worker(self):
        for suite, case in (('ownership', 'vector'), ('cleaner', 'cleaner'),
                            ('cleaner-scopes', 'cleaner-child')):
            for i, marker in enumerate((f'PHASE91_PENDING_AT_CLOSE {case} 1/64',
                                        'PHASE91_PENDING_AT_CLOSE malformed')):
                with self.subTest(suite=suite, marker=marker):
                    def stray(command, directory, environment, deadline, safety):
                        self.completed(command, directory, environment, deadline, safety)
                        path = directory / 'stdout.txt'
                        path.write_text(path.read_text() + marker + '\n')
                        return 0

                    output = self.root / f'{suite}-{i}'
                    with patch.object(async_probe, 'run_worker', side_effect=stray) as worker:
                        with self.assertRaisesRegex(
                                ValueError, f'unexpected pending-at-close marker in {case} case'):
                            async_probe.run(Path(sys.executable).resolve(), self.classpath,
                                            output, suite=suite)
                    self.assertEqual(1, worker.call_count)
                    report = json.loads((output / 'report.json').read_text())
                    self.assertEqual('incomplete', report['status'])
                    self.assertEqual('failed', report['cases'][0]['status'])
                    self.assertEqual(0, report['cases'][0]['exit_code'])
                    self.assertEqual('finalized', report['reservation_outcome'])
                    entry = json.loads(self.ledger.read_text())['entries'][-1]
                    self.assertEqual('finished', entry['state'])

    def test_cleaner_reclamation_failure_stops_and_finalizes(self):
        def unfreed(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text(path.read_text().replace('4001024 1024', '4001024 4001024'))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=unfreed) as worker:
            with self.assertRaisesRegex(ValueError, 'native memory reclamation not observed'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='cleaner')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('failed', report['cases'][0]['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_cleaner_marker_rejects_missing_collection_and_invisible_allocations(self):
        valid = 'PHASE91_CLEANER_OBS 0 1 1 1024 4001024 1024 12000000 1'
        self.assertTrue(async_probe.cleaner_observations(valid, 1)[0]['scope_collected'])
        for marker in ('', valid + '\n' + valid, valid.replace('OBS 0', 'OBS 1'),
                       valid.replace('0 1 1', '0 1 0'), valid.replace('4001024', '1024'),
                       valid.replace('0 1 1', '0 2 1'), valid.replace('1024', '-1')):
            with self.subTest(marker=marker):
                with self.assertRaises(ValueError):
                    async_probe.cleaner_observations(marker, 1)

    def test_cleaner_timing_marker_rejects_missing_or_impossible_timing(self):
        prefix = 'PHASE91_CLEANER_OBS 0 1 1 1024 4001024 1024'
        self.assertEqual(0, async_probe.cleaner_observations(prefix + ' 1 0', 1)[0]['polls'])
        for elapsed, polls in ((10_000_000, 1), (21_000_000_000, 2_000),
                               (100_000_000, 0)):
            with self.subTest(elapsed=elapsed, polls=polls):
                observed = async_probe.cleaner_observations(prefix + f' {elapsed} {polls}', 1)
                self.assertEqual(elapsed, observed[0]['elapsed_nanos'])
        for suffix in ('', ' 0 0', ' -1 1', ' 1 -1', ' 9999999 1', ' 10000000 2',
                       ' 21000000001 1', ' 21000000000 2001', ' 100000001 0'):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                async_probe.cleaner_observations(prefix + suffix, 1)

    def test_invalid_cleaner_timing_stops_before_second_worker_and_finalizes(self):
        def invalid(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text(path.read_text().replace('12000000 1', '1 1'))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=invalid) as worker:
            with self.assertRaisesRegex(ValueError, 'invalid Cleaner detection timing'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='cleaner')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('failed', report['cases'][0]['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_invalid_cleaner_suite_options_are_rejected_before_budget(self):
        for workload, suite in (('MATMUL_128', 'unknown'), ('MATMUL_512', 'cleaner'),
                                ('MATMUL_16', 'cleaner-scopes')):
            with self.subTest(workload=workload, suite=suite):
                with self.assertRaises(ValueError):
                    async_probe.run(Path(sys.executable).resolve(), self.classpath,
                                    self.output, workload, suite)
                self.assertFalse(self.output.exists())
                self.assertFalse(self.ledger.exists())

    def test_cleaner_scopes_suite_binds_four_workers_and_observations(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='cleaner-scopes')
        self.assertEqual(4, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('jmlx-phase91-async-probes-8', report['schema'])
        self.assertEqual('passed', report['status'])
        self.assertEqual({(p, c) for p in ('1', '0')
                          for c in ('cleaner-child', 'cleaner-tree')},
                         {(r['precision'], r['case']) for r in report['cases']})
        for row in report['cases']:
            for observation in row['cleaner_observations']:
                self.assertEqual(2 if row['case'] == 'cleaner-tree' else 1,
                                 observation['collected_scopes'])
                self.assertEqual(row['case'] == 'cleaner-child', observation['parent_verified'])

    def test_cleaner_scopes_rejects_missing_witness_parent_and_scope_markers(self):
        prefix = 'PHASE91_CLEANER_OBS 0 1 1'
        for case, valid in (
                ('cleaner-child', f'{prefix} 65536 4065536 65536 12000000 1 1 1 0'),
                ('cleaner-tree', f'{prefix} 0 8000000 0 12000000 1 2 0')):
            self.assertTrue(async_probe.cleaner_observations(valid, 1, case))
            invalid = [valid.rsplit(' ', 2)[0], valid.rsplit(' ', 1)[0] + ' 2',
                       valid.replace('12000000 1', '1 1')]
            if case == 'cleaner-child':
                invalid.extend((valid.replace('65536 4065536 65536', '65536 4065536 0'),
                                valid.replace('65536 4065536 65536', '0 4000000 0'),
                                valid.replace('12000000 1 1 1', '12000000 1 1 0')))
            else:
                invalid.extend((valid.replace('8000000', '4000000'),
                                valid.replace(' 2 0', ' 1 0'), valid[:-1] + '1'))
            for marker in invalid:
                with self.subTest(case=case, marker=marker), self.assertRaises(ValueError):
                    async_probe.cleaner_observations(marker, 1, case)

    def test_cleaner_scopes_failure_stops_before_next_worker_and_finalizes(self):
        def invalid(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text(path.read_text().replace('12000000 1 1 1', '12000000 1 1 0'))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=invalid) as worker:
            with self.assertRaisesRegex(ValueError, 'invalid Cleaner scope/parent observation'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='cleaner-scopes')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_parent_delta_rejects_unrelated_baseline_memory(self):
        prefix = 'PHASE91_CLEANER_OBS 0 1 1 165536 4165536 165536 12000000 1 1 1'
        self.assertEqual(100000, async_probe.cleaner_observations(
            prefix + ' 100000', 1, 'cleaner-child')[0]['pre_parent_bytes'])
        for suffix in ('', ' -1', ' 100001', ' 165536', ' 200000', ' true'):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                async_probe.cleaner_observations(prefix + suffix, 1, 'cleaner-child')

    def test_missing_parent_delta_stops_and_finalizes(self):
        def invalid(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text(path.read_text().replace('12000000 1 1 1 0',
                                                    '12000000 1 1 1 65536'))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=invalid) as worker:
            with self.assertRaisesRegex(ValueError, 'retained parent allocation missing'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='cleaner-scopes')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_retention_suite_records_two_workers_and_holder_reclamation(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed) as worker:
            async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                            suite='cleaner-retention')
        self.assertEqual(2, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('passed', report['status'])
        for row in report['cases']:
            self.assertEqual('cleaner-retained-parent', row['case'])
            for observation in row['cleaner_observations']:
                self.assertEqual(1, observation['registered_children'])
                self.assertEqual(0, observation['remaining_children'])

    def test_retention_marker_rejects_accumulated_holders_and_baseline_drift(self):
        first = 'PHASE91_CLEANER_OBS 0 1 1 65536 4065536 65536 12000000 1 1 1 0 1 0'
        self.assertEqual(0, async_probe.cleaner_observations(
            first, 1, 'cleaner-retained-parent')[0]['remaining_children'])
        for suffix in ('', ' 0 0', ' 1 1', ' 2 0'):
            marker = first.rsplit(' ', 2)[0] + suffix
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                async_probe.cleaner_observations(marker, 1, 'cleaner-retained-parent')
        second = first.replace('OBS 0', 'OBS 1').replace('65536 4065536 65536',
                                                                     '131072 4131072 131072')
        with self.assertRaisesRegex(ValueError, 'retained parent baseline changed'):
            async_probe.cleaner_observations(first + '\n' + second, 2, 'cleaner-retained-parent')

    def test_retained_holders_stop_and_finalize_before_next_worker(self):
        def invalid(command, directory, environment, deadline, safety):
            self.completed(command, directory, environment, deadline, safety)
            path = directory / 'stdout.txt'
            path.write_text(path.read_text().replace('12000000 1 1 1 0 1 0',
                                                    '12000000 1 1 1 0 1 1'))
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=invalid) as worker:
            with self.assertRaisesRegex(ValueError, 'child-holder counts invalid'):
                async_probe.run(Path(sys.executable).resolve(), self.classpath, self.output,
                                suite='cleaner-retention')
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('incomplete', report['status'])
        self.assertEqual('finalized', report['reservation_outcome'])

    def test_secret_keys_are_rejected_before_budget_or_report(self):
        for key in ('HF_TOKEN', 'JAVA_SECRET', 'MLX_PASSWORD', 'MTL_KEY', 'HF_token'):
            with self.subTest(key=key), patch.dict(os.environ, {key: 'fixture-secret-value'}):
                with self.assertRaisesRegex(ValueError, 'secret-bearing') as error:
                    self.launch()
                self.assertNotIn('fixture-secret-value', str(error.exception))
                self.assertFalse(self.ledger.exists())
                self.assertFalse(self.output.exists())

    def test_secret_values_are_rejected_before_budget_or_report(self):
        for key, value in SECRET_VALUES:
            with self.subTest(key=key, value=value), patch.dict(os.environ, {key: value}):
                with self.assertRaisesRegex(ValueError, 'secret-bearing.*value') as error:
                    self.launch()
                self.assertNotIn(value, str(error.exception))
                self.assertFalse(self.ledger.exists())
                self.assertFalse(self.output.exists())

    def test_overlap_counts_are_recorded_for_inputs_output_and_parent(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed):
            self.launch()
        report = json.loads((self.output / 'report.json').read_text())
        for row in report['cases']:
            if row['case'] in async_probe.OVERLAP_CASES:
                self.assertEqual({'pending': 3, 'total': async_probe.REPETITIONS},
                                 row['pending_at_close'])
            else:
                self.assertNotIn('pending_at_close', row)

    def test_missing_overlap_marker_stops_before_next_worker(self):
        def missing(command, directory, environment, deadline, safety):
            (directory / 'stdout.txt').write_text(
                'default device GPU; matrix size 128\n'
                f'PHASE91_WORKLOAD MATMUL_128\nPHASE91_ASYNC_OK {command[-2]} {command[-1]}\n')
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=missing) as worker:
            with self.assertRaisesRegex(ValueError, 'pending-at-close marker missing'):
                self.launch()
        self.assertEqual(2, worker.call_count)
        rows = json.loads((self.output / 'report.json').read_text())['cases']
        self.assertEqual('inputs', rows[-1]['case'])
        self.assertEqual('failed', rows[-1]['status'])

    def test_invalid_overlap_markers_are_rejected(self):
        for marker in ('inputs 65/64', 'inputs 1/63', 'output 1/64', 'inputs -1/64',
                       'inputs 1/64\nPHASE91_PENDING_AT_CLOSE inputs 1/64'):
            with self.subTest(marker=marker):
                with self.assertRaises(ValueError):
                    async_probe.pending_at_close('PHASE91_PENDING_AT_CLOSE ' + marker,
                                                 'inputs', 64)

    def test_missing_completion_marker_does_not_count_as_success(self):
        def missing(command, directory, environment, deadline, safety):
            (directory / 'stdout.txt').write_text('')
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=missing):
            with self.assertRaisesRegex(ValueError, 'completion marker missing'):
                self.launch()
        row = json.loads((self.output / 'report.json').read_text())['cases'][0]
        self.assertEqual('failed', row['status'])

    def test_interruption_finalizes_after_confirmed_cleanup(self):
        with patch.object(async_probe, 'run_worker',
                          side_effect=async_probe.LauncherInterrupted(15)):
            with self.assertRaises(async_probe.LauncherInterrupted):
                self.launch()
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('finalized', report['reservation_outcome'])
        self.assertEqual('interrupted', report['cases'][0]['status'])

    @staticmethod
    def completed(command, directory, environment, deadline, safety):
        case, repetitions = command[-2:]
        workload = next(arg.split('=', 1)[1] for arg in command
                        if arg.startswith('-Djmlx.phase91.workload='))
        size = {'MATMUL_16': 16, 'MATMUL_512': 512}.get(workload, 128)
        stdout = (f'default device GPU; matrix size {size}\n'
                  f'PHASE91_WORKLOAD {workload}\nPHASE91_ASYNC_OK {case} {repetitions}\n')
        if case.startswith('cleaner'):
            stdout += ''.join(f'PHASE91_CLEANER_OBS {i} {i % 2} 1 1024 4001024 1024 12000000 1\n'
                              for i in range(int(repetitions)))
        if case in async_probe.SUITE_CASES['cleaner-scopes'] or case == 'cleaner-retained-parent':
            scopes = 2 if case == 'cleaner-tree' else 1
            stdout = stdout.replace('1024 4001024 1024 12000000 1',
                                    f'65536 {65536 + scopes * 4000000} 65536 12000000 1'
                                    f' {scopes} {int(case != "cleaner-tree")}'
                                    + (' 0' if case != 'cleaner-tree' else '')
                                    + (' 1 0' if case == 'cleaner-retained-parent' else ''))
        if case in async_probe.OVERLAP_CASES:
            stdout += f'PHASE91_PENDING_AT_CLOSE {case} 3/{repetitions}\n'
        if case.startswith('stream-'):
            stdout += stream_stdout(case, int(repetitions))
        if case.startswith('compile-') and case in async_probe.suite_cases('compile-lifecycle'):
            stdout += compile_stdout(case, int(repetitions))
        if case.startswith('compile-') and case in async_probe.suite_cases('compile-specialization'):
            stdout += specialization_stdout(case, int(repetitions))
        if case.startswith('compile-memory-'):
            stdout += memory_stdout(case, int(repetitions))
        if case.startswith('pipeline-'):
            stdout += pipeline_stdout(case, int(repetitions))
        if case.startswith('compile-reload'):
            stdout += reload_stdout(case, int(repetitions))
        if case.startswith('compile-') and case in async_probe.suite_cases('compile-modes'):
            stdout += mode_stdout(case, int(repetitions))
        if case.startswith('compile-') and case in async_probe.suite_cases('compile-cleanup'):
            stdout += cleanup_stdout(case, int(repetitions))
        (directory / 'stdout.txt').write_text(stdout)
        return 0

    def test_interrupted_finish_is_retried_and_report_is_persisted(self):
        publish = budget.atomic_json
        interrupted = []

        def interrupt_once(path, document):
            if document['entries'][-1]['state'] == 'finished' and not interrupted:
                interrupted.append(True)
                raise async_probe.LauncherInterrupted(2)
            return publish(path, document)

        with patch.object(async_probe, 'run_worker', side_effect=self.completed), \
                patch.object(budget, 'atomic_json', side_effect=interrupt_once):
            with self.assertRaises(async_probe.LauncherInterrupted):
                self.launch()
        entry = json.loads(self.ledger.read_text())['entries'][0]
        self.assertEqual('finished', entry['state'])
        self.assertLess(entry['charged_seconds'], async_probe.MAXIMUM)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertTrue(report['finalization_retried'])
        self.assertEqual('finalized', report['reservation_outcome'])
        self.assertEqual('incomplete', report['status'])

    def test_late_signals_are_ignored_during_finish(self):
        finish = budget.Budget.finish

        def late_signals(instance):
            for signum in (async_probe.signal.SIGINT, async_probe.signal.SIGTERM,
                           async_probe.signal.SIGHUP):
                async_probe.signal.raise_signal(signum)
            return finish(instance)

        with patch.object(async_probe, 'run_worker', side_effect=self.completed), \
                patch.object(budget.Budget, 'finish', late_signals):
            self.launch()
        self.assertEqual('finished', json.loads(self.ledger.read_text())['entries'][0]['state'])

    def test_persistent_finish_failure_records_uncertain_accounting(self):
        with patch.object(async_probe, 'run_worker', side_effect=self.completed), \
                patch.object(budget.Budget, 'finish', side_effect=OSError('ledger unavailable')):
            with self.assertRaisesRegex(OSError, 'ledger unavailable'):
                self.launch()
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('finalization-unconfirmed', report['reservation_outcome'])
        self.assertEqual('incomplete', report['status'])
        self.assertIn('ledger unavailable', report['finalization_error'])

    def test_interrupted_finish_after_failed_probe_preserves_closed_ledger(self):
        finish = budget.Budget.finish
        attempts = []

        def interrupt_once(instance):
            attempts.append(True)
            if len(attempts) == 1:
                raise async_probe.LauncherInterrupted(2)
            return finish(instance)

        with patch.object(async_probe, 'run_worker', return_value=7), \
                patch.object(budget.Budget, 'finish', interrupt_once):
            with self.assertRaises(async_probe.LauncherInterrupted):
                self.launch()
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('failed', report['cases'][0]['status'])
        self.assertEqual('finalized', report['reservation_outcome'])
        self.assertEqual('finished', json.loads(self.ledger.read_text())['entries'][0]['state'])

    def test_timeout_marks_failed_case_with_unknown_exit_code(self):
        with patch.object(async_probe, 'run_worker',
                          side_effect=subprocess.TimeoutExpired('fixture', 30)):
            with self.assertRaises(subprocess.TimeoutExpired):
                self.launch()
        row = json.loads((self.output / 'report.json').read_text())['cases'][0]
        self.assertEqual('timeout', row['status'])
        self.assertIsNone(row['exit_code'])
        self.assertIn('finished_unix', row)

    def test_expired_deadline_never_starts_worker(self):
        with patch.object(async_probe.subprocess, 'Popen') as popen:
            with self.assertRaisesRegex(ValueError, 'deadline exhausted'):
                async_probe.run_worker([], self.root, {}, time.monotonic() - 1,
                                       {'terminated': True})
        popen.assert_not_called()

    def test_signal_setup_failure_preserves_original_error(self):
        with patch.object(async_probe, 'deferred_interrupts',
                          side_effect=ValueError('signal setup failed')):
            with self.assertRaisesRegex(ValueError, 'signal setup failed'):
                async_probe.run_worker([], self.root, {}, time.monotonic() + 10,
                                       {'terminated': True})

    def test_native_bytes_change_stops_before_worker(self):
        with patch.object(async_probe, 'evidence_identity', side_effect=[{}, {'changed': True}]), \
                patch.object(async_probe, 'run_worker') as worker:
            with self.assertRaisesRegex(ValueError, 'source/native bytes changed'):
                self.launch()
        worker.assert_not_called()

    def test_deadline_exhausted_during_observations_stops_before_worker(self):
        from types import SimpleNamespace
        clock = iter((0, 0, 301))
        with patch.object(async_probe, 'time', SimpleNamespace(
                monotonic=lambda: next(clock), time=time.time)), \
                patch.object(async_probe, 'run_worker') as worker:
            with self.assertRaisesRegex(ValueError, 'deadline exhausted'):
                self.launch()
        worker.assert_not_called()

    def test_memory_snapshot_failure_is_a_host_observation_error(self):
        for error in (subprocess.TimeoutExpired('memory_pressure', 5),
                      subprocess.CalledProcessError(1, 'memory_pressure'),
                      ValueError('memory free percentage missing')):
            with self.subTest(error=type(error).__name__):
                output = self.root / type(error).__name__
                with patch.object(async_probe, 'memory_snapshot',
                                  side_effect=[{'free_percentage': 96}, error]), \
                        patch.object(async_probe, 'run_worker', side_effect=self.completed):
                    with self.assertRaisesRegex(RuntimeError, 'memory observation failed'):
                        async_probe.run(Path(sys.executable).resolve(), self.classpath, output)
                row = json.loads((output / 'report.json').read_text())['cases'][0]
                self.assertEqual('host-observation-error', row['status'])
                self.assertEqual(0, row['exit_code'])
                self.assertIn('memory_after_error', row)

    def test_compiled_identity_changes_with_class_and_jar_bytes(self):
        classes = self.root / 'classes'
        probe = classes / 'se/alipsa/jmlx/core/Phase91AsyncProbe.class'
        probe.parent.mkdir(parents=True)
        probe.write_bytes(b'old probe')
        jar = self.root / 'ffi.jar'
        jar.write_bytes(b'old ffi')
        classpath = os.pathsep.join(map(str, (classes, jar)))
        before = COMPILED_IDENTITY(classpath)
        probe.write_bytes(b'new probe')
        changed = COMPILED_IDENTITY(classpath)
        self.assertNotEqual(before['probe_class_sha256'], changed['probe_class_sha256'])
        self.assertNotEqual(before['entries'][0], changed['entries'][0])
        resource = classes / 'META-INF/services/example'
        resource.parent.mkdir(parents=True)
        resource.write_text('provider')
        self.assertNotEqual(changed['entries'][0], COMPILED_IDENTITY(classpath)['entries'][0])
        jar.write_bytes(b'new ffi')
        self.assertNotEqual(changed['entries'][1], COMPILED_IDENTITY(classpath)['entries'][1])

    def test_compiled_bytes_change_stops_before_worker(self):
        with patch.object(async_probe, 'compiled_identity',
                          side_effect=[{'initial': True}, {'changed': True}]), \
                patch.object(async_probe, 'run_worker') as worker:
            with self.assertRaisesRegex(ValueError, 'compiled classpath bytes changed'):
                self.launch()
        worker.assert_not_called()

    def test_memory_gate_blocks_worker_start(self):
        with patch.object(async_probe, 'memory_snapshot', return_value={'free_percentage': 49}), \
                patch.object(async_probe, 'run_worker') as worker:
            with self.assertRaisesRegex(ValueError, 'pre-launch memory gate'):
                self.launch()
        worker.assert_not_called()

    def test_memory_breach_stops_before_next_worker(self):
        with patch.object(async_probe, 'memory_snapshot',
                          side_effect=[{'free_percentage': 50}, {'free_percentage': 39}]), \
                patch.object(async_probe, 'run_worker', return_value=0) as worker:
            with self.assertRaisesRegex(ValueError, 'memory floor'):
                self.launch()
        self.assertEqual(1, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('condition-breached', report['feasibility'])
        self.assertEqual('pending', report['owner_rerun_decision'])

    def test_unconfirmed_termination_retains_full_reservation(self):
        def uncertain(command, directory, environment, deadline, safety):
            safety['terminated'] = False
            raise RuntimeError('worker termination unconfirmed; full reservation retained')
        with patch.object(async_probe, 'run_worker', side_effect=uncertain):
            with self.assertRaisesRegex(RuntimeError, 'termination unconfirmed'):
                self.launch()
        entry = json.loads(self.ledger.read_text())['entries'][0]
        self.assertEqual('reserved', entry['state'])
        self.assertEqual(async_probe.MAXIMUM, entry['charged_seconds'])
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('full-reservation-retained', report['reservation_outcome'])

    def test_empty_compile_environment_is_rejected_before_budget(self):
        with patch.dict(os.environ, {'MLX_DISABLE_COMPILE': ''}):
            with self.assertRaisesRegex(ValueError, 'MLX_DISABLE_COMPILE'):
                self.launch()
        self.assertFalse(self.ledger.exists())
        self.assertFalse(self.output.exists())


class SharedVerifierPinTest(unittest.TestCase):
    def test_shared_verifier_matches_external_findings_pin(self):
        # Independent of the verifier: loosening its own checks must not bypass this CI check.
        path = ROOT / 'req/plans/evidence/phase9-1-wp1-async-2026-12-15/verify-evidence.py'
        findings = (ROOT / 'req/plans/phase9-1-wp1-async-findings.md').read_text()
        pins = re.findall(r'^Shared WP1 verifier SHA-256: `([0-9a-f]{64})`$',
                          findings, re.MULTILINE)
        self.assertEqual([hashlib.sha256(path.read_bytes()).hexdigest()], pins)
        self.assertEqual(async_probe.COMPILE_VERIFIER_SHA256, pins[0])

    def test_all_bundle_launchers_match_external_findings_pins(self):
        # Pin the complete scripts, including require_compiled=True and the producer argument.
        paths = (ROOT / 'req/plans/evidence').glob('phase9-1-wp1-async*/verify-evidence.py')
        expected = sorted((f'{path.parent.name}/{path.name}',
                           hashlib.sha256(path.read_bytes()).hexdigest())
                          for path in paths if path.parent.name != 'phase9-1-wp1-async-2026-12-15')
        self.assertTrue(expected)
        findings = (ROOT / 'req/plans/phase9-1-wp1-async-findings.md').read_text()
        pins = re.findall(r'^WP1 launcher (\S+/verify-evidence\.py) SHA-256: `([0-9a-f]{64})`$',
                          findings, re.MULTILINE)
        # Comparing lists also rejects duplicate, stale and missing launcher pins.
        self.assertEqual(expected, sorted(pins))


class EvidenceVerifierTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'phase9-1-wp1-async-2026-12-15'
        shutil.copytree(ROOT / 'req/plans/evidence/phase9-1-wp1-async-2026-12-15', self.root)

    def verify_both_modes(self, expected, message=None, stdout_message=None, cwd=ROOT):
        for flags in ([], ['-O']):
            with self.subTest(flags=flags):
                result = subprocess.run([sys.executable, *flags, str(self.root / 'verify-evidence.py')],
                                        cwd=cwd, capture_output=True, text=True, timeout=10)
                self.assertEqual(expected, result.returncode, result.stderr)
                if message:
                    self.assertIn(message, result.stderr)
                    self.assertNotIn('Traceback', result.stderr)
                if stdout_message:
                    self.assertIn(stdout_message, result.stdout)

    def standalone_checkout(self):
        """Keep the external anchor in an archive-shaped checkout without Git."""
        checkout = Path(self.temp.name) / 'standalone'
        target = checkout / 'req/plans/evidence' / self.root.name
        shutil.copytree(self.root, target)
        self.root = target
        self.findings = checkout / 'req/plans/phase9-1-wp1-async-findings.md'
        shutil.copyfile(ROOT / 'req/plans/phase9-1-wp1-async-findings.md', self.findings)
        return checkout

    def repin_fixture(self):
        """Bless synthetic inputs only to exercise checks beyond the integrity anchor."""
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        for name, pin in index['files'].items():
            pin['sha256'] = hashlib.sha256((self.root / name).read_bytes()).hexdigest()
        index_path.write_text(json.dumps(index))
        anchor = (f"{self.root.name}/index.json SHA-256: "
                  f"`{hashlib.sha256(index_path.read_bytes()).hexdigest()}`")
        lines = self.findings.read_text().splitlines()
        self.findings.write_text('\n'.join(
            anchor if line.startswith(self.root.name + '/index.json SHA-256:') else line
            for line in lines) + '\n')

    def schema2_fixture(self):
        self.standalone_checkout()
        path = self.root / 'report.json'
        report = json.loads(path.read_text())
        report.update(schema='jmlx-phase91-async-probes-2', inherited_environment={},
                      precision_environments=[{'MLX_ENABLE_TF32': p} for p in ('1', '0')],
                      java={'path': '/fixture/java', 'sha256': '0' * 64},
                      repetitions=64, reservation_limit='soft')
        for row in report['cases']:
            row['command'][0] = report['java']['path']
            if row['case'] in ('inputs', 'output', 'parent'):
                row['pending_at_close'] = {'pending': 3, 'total': 64}
                stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
                stdout.write_text(stdout.read_text() +
                                  f"PHASE91_PENDING_AT_CLOSE {row['case']} 3/64\n")
        path.write_text(json.dumps(report))
        self.repin_fixture()
        return path, report

    def test_archive_reports_skipped_producer_check(self):
        self.standalone_checkout()
        self.verify_both_modes(0, stdout_message='Producer-source check skipped')

    def test_missing_findings_has_explicit_diagnostic(self):
        self.standalone_checkout()
        self.findings.unlink()
        self.verify_both_modes(1, 'findings anchor document missing', cwd=Path(self.temp.name))

    def test_missing_producer_history_has_explicit_diagnostic(self):
        checkout = self.standalone_checkout()
        subprocess.run(['git', 'init', '-q', str(checkout)], check=True,
                       capture_output=True, timeout=10)
        self.verify_both_modes(1, 'fetch producer history before verification')

    def test_schema2_requires_overlap_record_and_matching_stdout(self):
        path, report = self.schema2_fixture()
        self.verify_both_modes(0)
        row = next(r for r in report['cases'] if r['case'] == 'inputs')
        for value in (None, {'pending': -1, 'total': 64}, {'pending': 65, 'total': 64},
                      {'pending': 1, 'total': 63}, {'pending': True, 'total': 64}):
            with self.subTest(value=value):
                row['pending_at_close'] = value
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, 'missing or invalid pending-at-close counts')
        row['pending_at_close'] = {'pending': 4, 'total': 64}
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'pending-at-close marker missing or differs from report')

    def workload_fixture(self, schema='jmlx-phase91-async-probes-3'):
        path, report = self.schema2_fixture()
        report['schema'] = schema
        if schema == 'jmlx-phase91-async-probes-4':
            for row in report['cases']:
                row['command'].append(str(report['repetitions']))
        report['workload'] = 'TRANSPOSED_128'
        for row in report['cases']:
            row['command'].insert(1, '-Djmlx.phase91.workload=TRANSPOSED_128')
            stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
            stdout.write_text(stdout.read_text() + 'PHASE91_WORKLOAD TRANSPOSED_128\n')
        path.write_text(json.dumps(report))
        self.repin_fixture()
        return path, report

    def test_workload_identity_is_bound_to_commands_and_stdout(self):
        path, report = self.workload_fixture(schema='jmlx-phase91-async-probes-2')
        self.verify_both_modes(0)
        del report['workload']
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'workload identity missing from report')
        report['workload'] = 'TRANSPOSED_128'
        row = report['cases'][0]
        row['command'][1] = '-Djmlx.phase91.workload=MATMUL_128'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'workload differs from executed command')
        row['command'][1] = '-Djmlx.phase91.workload=TRANSPOSED_128'
        path.write_text(json.dumps(report))
        stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
        stdout.write_text(stdout.read_text().replace('TRANSPOSED_128', 'MATMUL_128'))
        self.repin_fixture()
        self.verify_both_modes(1, 'workload marker missing or differs from report')
        report['workload'] = 'UNKNOWN'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unknown async workload')

    def test_schema3_requires_workload_even_without_command_properties(self):
        path, report = self.schema2_fixture()
        report['schema'] = 'jmlx-phase91-async-probes-3'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'workload identity missing from report')

    def test_schema3_requires_workload_property(self):
        path, report = self.workload_fixture()
        self.verify_both_modes(0)
        for row in report['cases']:
            row['command'] = [arg for arg in row['command']
                              if not arg.startswith('-Djmlx.phase91.workload=')]
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'workload differs from executed command')

    def test_schema3_preserves_java_and_overlap_guards(self):
        path, original = self.workload_fixture()
        self.verify_both_modes(0)
        for guard in ('java', 'overlap'):
            with self.subTest(guard=guard):
                report = json.loads(json.dumps(original))
                if guard == 'java':
                    report['cases'][0]['command'][0] = '/other/java'
                    message = 'java path differs from executed command'
                else:
                    row = next(r for r in report['cases'] if r['case'] == 'inputs')
                    del row['pending_at_close']
                    message = 'missing or invalid pending-at-close counts'
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, message)

    def test_matrix_size_marker_must_match_each_workload(self):
        path, report = self.workload_fixture()
        stdouts = {self.root / f"tf32-{r['precision']}-{r['case']}/stdout.txt"
                   for r in report['cases']}
        originals = {p: p.read_text() for p in stdouts}
        for workload in async_probe.WORKLOADS:
            with self.subTest(workload=workload):
                size = {'MATMUL_16': 16, 'MATMUL_512': 512}.get(workload, 128)
                report['workload'] = workload
                for row in report['cases']:
                    row['command'][1] = '-Djmlx.phase91.workload=' + workload
                path.write_text(json.dumps(report))
                for stdout, text in originals.items():
                    stdout.write_text(text.replace('TRANSPOSED_128', workload)
                                      .replace('matrix size 128', f'matrix size {size}'))
                self.repin_fixture()
                self.verify_both_modes(0)
                stdout = self.root / 'tf32-1-inputs/stdout.txt'
                text = stdout.read_text()
                for wrong in (f'matrix size {size * 10}', 'size omitted'):
                    stdout.write_text(text.replace(f'matrix size {size}', wrong))
                    self.repin_fixture()
                    self.verify_both_modes(1, 'matrix size marker')

    def cleaner_fixture(self):
        path, report = self.workload_fixture(schema='jmlx-phase91-async-probes-4')
        report['probe_suite'] = 'cleaner'
        report['workload'] = 'MATMUL_128'
        for name in ('jmlx-core/src/main/java/se/alipsa/jmlx/memory/MLXScope.java',
                     'jmlx-ffi/src/testFixtures/java/se/alipsa/jmlx/ffi/NativeMemoryProbe.java',
                     'native/scratch/mlx-c/mlx/c/array.cpp',
                     'native/scratch/mlx-c/mlx/c/private/array.h'):
            report['file_sha256'][name] = '0' * 64
        vectors = [row for row in report['cases'] if row['case'] == 'vector']
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        for row in vectors:
            old = self.root / f"tf32-{row['precision']}-vector/stdout.txt"
            stdout = old.read_text().replace('TRANSPOSED_128', 'MATMUL_128')
            stdout = stdout.replace('PHASE91_ASYNC_OK vector', 'PHASE91_ASYNC_OK cleaner')
            row['case'] = 'cleaner'
            row['command'][1] = '-Djmlx.phase91.workload=MATMUL_128'
            row['command'][-2] = 'cleaner'
            observations = []
            for i in range(report['repetitions']):
                observations.append({'iteration': i, 'pending_before_drop': bool(i % 2),
                                     'scope_collected': True, 'baseline_bytes': 1024,
                                     'before_drop_bytes': 4001024, 'after_cleaner_bytes': 1024})
                stdout += f'PHASE91_CLEANER_OBS {i} {i % 2} 1 1024 4001024 1024\n'
            row['cleaner_observations'] = observations
            directory = self.root / f"tf32-{row['precision']}-cleaner"
            directory.mkdir()
            (directory / 'stdout.txt').write_text(stdout)
            (directory / 'stderr.txt').write_text('')
            for name in ('stdout.txt', 'stderr.txt'):
                index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
        for directory in self.root.glob('tf32-*'):
            if not directory.name.endswith('-cleaner'):
                shutil.rmtree(directory)
        report['cases'] = vectors
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def test_schema4_ownership_case_set_and_commands_remain_bound(self):
        path, report = self.workload_fixture(schema='jmlx-phase91-async-probes-4')
        report['probe_suite'] = 'ownership'
        for name in ('jmlx-core/src/main/java/se/alipsa/jmlx/memory/MLXScope.java',
                     'jmlx-ffi/src/testFixtures/java/se/alipsa/jmlx/ffi/NativeMemoryProbe.java',
                     'native/scratch/mlx-c/mlx/c/array.cpp',
                     'native/scratch/mlx-c/mlx/c/private/array.h'):
            report['file_sha256'][name] = '0' * 64
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(0)
        report['cases'][0]['command'][-2] = 'cleaner'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'probe case or repetitions differ from executed command')

    def test_schema4_rejects_cleaner_timing_fields(self):
        path, original = self.cleaner_fixture()
        for fields in ({'elapsed_nanos': 12_000_000}, {'polls': 1},
                       {'elapsed_nanos': 12_000_000, 'polls': 1}):
            with self.subTest(fields=fields):
                report = json.loads(json.dumps(original))
                report['cases'][0]['cleaner_observations'][0].update(fields)
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, 'invalid Cleaner observation')

    def test_schema4_requires_a_known_suite(self):
        path, report = self.cleaner_fixture()
        self.verify_both_modes(0)
        for suite in (None, 'unknown'):
            with self.subTest(suite=suite):
                report['probe_suite'] = suite
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, 'unknown async probe suite')

    def test_cleaner_evidence_requires_observed_collection_and_memory_reclamation(self):
        path, original = self.cleaner_fixture()
        self.verify_both_modes(0)
        for field, value, message in (
                ('scope_collected', False, 'invalid Cleaner observation'),
                ('baseline_bytes', True, 'invalid Cleaner observation'),
                ('before_drop_bytes', 1024, 'Cleaner native memory reclamation not observed'),
                ('after_cleaner_bytes', 4001024, 'Cleaner native memory reclamation not observed'),
                ('iteration', 1, 'invalid Cleaner observation')):
            with self.subTest(field=field):
                report = json.loads(json.dumps(original))
                report['cases'][0]['cleaner_observations'][0][field] = value
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, message)
        report = json.loads(json.dumps(original))
        report['cases'][0]['cleaner_observations'].pop()
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'missing or duplicated Cleaner observations')

    def test_cleaner_evidence_requires_matching_stdout(self):
        self.cleaner_fixture()
        stdout = self.root / 'tf32-1-cleaner/stdout.txt'
        stdout.write_text(stdout.read_text().replace('OBS 0 0 1', 'OBS 0 1 1'))
        self.repin_fixture()
        self.verify_both_modes(1, 'Cleaner markers missing or differ from report')

    def timed_cleaner_fixture(self):
        path, report = self.cleaner_fixture()
        report['schema'] = 'jmlx-phase91-async-probes-5'
        for row in report['cases']:
            for observation in row['cleaner_observations']:
                observation.update(elapsed_nanos=12_000_000, polls=1)
            stdout = self.root / f"tf32-{row['precision']}-cleaner/stdout.txt"
            stdout.write_text(stdout.read_text().replace('4001024 1024\n',
                                                        '4001024 1024 12000000 1\n'))
        path.write_text(json.dumps(report))
        self.repin_fixture()
        return path, report

    def scoped_cleaner_fixture(self, schema=6):
        path, report = self.timed_cleaner_fixture()
        report.update(schema=f'jmlx-phase91-async-probes-{schema}', probe_suite='cleaner-scopes')
        rows = []
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        for original in report['cases']:
            for case in ('cleaner-child', 'cleaner-tree'):
                row = json.loads(json.dumps(original))
                row['case'] = case
                row['command'][-2] = case
                scopes = 2 if case == 'cleaner-tree' else 1
                for observation in row['cleaner_observations']:
                    observation.update(baseline_bytes=65536, after_cleaner_bytes=65536,
                                       before_drop_bytes=65536 + scopes * 4000000,
                                       collected_scopes=scopes, parent_verified=case == 'cleaner-child')
                old = self.root / f"tf32-{row['precision']}-cleaner/stdout.txt"
                stdout = old.read_text().replace('PHASE91_ASYNC_OK cleaner ',
                                                 f'PHASE91_ASYNC_OK {case} ')
                stdout = stdout.replace('1024 4001024 1024 12000000 1',
                                        f'65536 {65536 + scopes * 4000000} 65536 12000000 1'
                                        f' {scopes} {int(case == "cleaner-child")}')
                if schema == 7 and case == 'cleaner-child':
                    for observation in row['cleaner_observations']:
                        observation['pre_parent_bytes'] = 0
                    stdout = '\n'.join(
                        line + ' 0' if line.startswith('PHASE91_CLEANER_OBS') else line
                        for line in stdout.splitlines()) + '\n'
                directory = self.root / f"tf32-{row['precision']}-{case}"
                directory.mkdir()
                (directory / 'stdout.txt').write_text(stdout)
                (directory / 'stderr.txt').write_text('')
                for name in ('stdout.txt', 'stderr.txt'):
                    index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
                rows.append(row)
        for directory in self.root.glob('tf32-*-cleaner'):
            shutil.rmtree(directory)
        report['cases'] = rows
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def streams_fixture(self):
        path, report = self.cleaner_fixture()
        report.update(schema='jmlx-phase91-async-probes-9', probe_suite='streams')
        for name in (*async_probe.STREAM_IDENTITY_FILES,
                     'jmlx-core/src/test/java/se/alipsa/jmlx/memory/ScopeProbeAccess.java'):
            report['file_sha256'][name] = '0' * 64
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        for directory in self.root.glob('tf32-*'):
            shutil.rmtree(directory)
        rows = []
        for template in report['cases']:
            for case in async_probe.SUITE_CASES['streams']:
                row = json.loads(json.dumps(template))
                row.pop('cleaner_observations')
                row['case'] = row['command'][-2] = case
                stdout = (f"TF32={row['precision']}; default device GPU; matrix size 128\n"
                          'PHASE91_WORKLOAD MATMUL_128\n'
                          + stream_stdout(case)
                          + f'PHASE91_ASYNC_OK {case} 64\n')
                row['stream_observations'] = async_probe.stream_observations(stdout, 64, case)
                directory = self.root / f"tf32-{row['precision']}-{case}"
                directory.mkdir()
                (directory / 'stdout.txt').write_text(stdout)
                (directory / 'stderr.txt').write_text('')
                for name in ('stdout.txt', 'stderr.txt'):
                    index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
                rows.append(row)
        report['cases'] = rows
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def failures_fixture(self):
        path, report = self.streams_fixture()
        report.update(schema='jmlx-phase91-async-probes-10', probe_suite='failures')
        for name in async_probe.FAILURE_IDENTITY_FILES:
            report['file_sha256'][name] = '0' * 64
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        rows = []
        for row in report['cases']:
            directory = self.root / f"tf32-{row['precision']}-{row['case']}"
            shutil.rmtree(directory)
            if row['case'] not in ('stream-owner', 'stream-workers'):
                continue
            case = 'failure-input' if row['case'] == 'stream-owner' else 'failure-async'
            row['case'] = row['command'][-2] = case
            row.pop('stream_observations')
            stdout = (f"TF32={row['precision']}; default device GPU; matrix size 128\n"
                      'PHASE91_WORKLOAD MATMUL_128\n' + failure_stdout(case)
                      + f'PHASE91_ASYNC_OK {case} 64\n')
            row['failure_observations'] = async_probe.failure_observations(stdout, 64, case)
            directory = self.root / f"tf32-{row['precision']}-{case}"
            directory.mkdir()
            (directory / 'stdout.txt').write_text(stdout)
            (directory / 'stderr.txt').write_text('')
            for name in ('stdout.txt', 'stderr.txt'):
                index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
            rows.append(row)
        report['cases'] = rows
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def test_schema10_requires_cause_boundary_and_recovery_even_with_consistent_report(self):
        path, report = self.failures_fixture()
        self.verify_both_modes(0)
        row = report['cases'][1]
        stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
        original_stdout = stdout.read_text()
        original = json.loads(json.dumps(row['failure_observations']))
        for field, value, old, new, error in (
                ('boundary', 'build', 'synchronize', 'build', 'original native failure'),
                ('message', 'wrong cause', None, None, 'original native failure'),
                ('cpu_and_gpu_followups', False, ' 1 1', ' 1 0', 'invalid failure observation')):
            row['failure_observations'] = json.loads(json.dumps(original))
            row['failure_observations'][0][field] = value
            if field == 'message':
                old = base64.b64encode(original[0]['message'].encode()).decode()
                new = base64.b64encode(value.encode()).decode()
            stdout.write_text(original_stdout.replace(old, new, 1))
            path.write_text(json.dumps(report))
            self.repin_fixture()
            with self.subTest(field=field):
                self.verify_both_modes(1, error)
        stdout.write_text(original_stdout)
        row['failure_observations'] = original
        row['failure_observations'][0]['failed_scope_discarded'] = 1
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'failure observations missing or differ from stdout')

    def test_schema10_requires_failure_source_pins(self):
        path, report = self.failures_fixture()
        for name in async_probe.FAILURE_IDENTITY_FILES:
            pin = report['file_sha256'].pop(name)
            path.write_text(json.dumps(report))
            self.repin_fixture()
            with self.subTest(source=name):
                self.verify_both_modes(1, 'source/native digest file set')
            report['file_sha256'][name] = pin

    def compile_fixture(self):
        path, report = self.streams_fixture()
        report.update(schema='jmlx-phase91-async-probes-15', probe_suite='compile-lifecycle')
        for name in async_probe.STREAM_IDENTITY_FILES:
            report['file_sha256'].pop(name, None)
        for name in async_probe.COMPILE_IDENTITY_FILES:
            report['file_sha256'][name] = '0' * 64
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        cases = dict(zip(async_probe.SUITE_CASES['streams'],
                         async_probe.suite_cases('compile-lifecycle')))
        for row in report['cases']:
            shutil.rmtree(self.root / f"tf32-{row['precision']}-{row['case']}")
            row['case'] = row['command'][-2] = cases[row['case']]
            row.pop('stream_observations')
            stdout = (f"TF32={row['precision']}; default device GPU; matrix size 128\n"
                      'PHASE91_WORKLOAD MATMUL_128\n' + compile_stdout(row['case'])
                      + f"PHASE91_ASYNC_OK {row['case']} 64\n")
            row['compile_observations'] = async_probe.compile_observations(stdout, 64, row['case'])
            directory = self.root / f"tf32-{row['precision']}-{row['case']}"
            directory.mkdir()
            (directory / 'stdout.txt').write_text(stdout)
            (directory / 'stderr.txt').write_text('')
            for name in ('stdout.txt', 'stderr.txt'):
                index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def memory_fixture(self):
        path, report = self.compile_fixture()
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        report.update(schema='jmlx-phase91-async-probes-20', probe_suite='compile-memory')
        verifier = runpy.run_path(str(SHARED_VERIFIER))
        for name in verifier['MEMORY_IDENTITY_FILES']:
            report['file_sha256'][name] = '0' * 64
        templates = {row['precision']: row for row in report['cases']}
        for row in report['cases']:
            shutil.rmtree(self.root / f"tf32-{row['precision']}-{row['case']}")
        rows = []
        for precision in ('1', '0'):
            for case in async_probe.suite_cases('compile-memory'):
                row = json.loads(json.dumps(templates[precision]))
                row['case'] = row['command'][-2] = case
                row.pop('compile_observations')
                stdout = (f"TF32={precision}; default device GPU; matrix size 128\n"
                          'PHASE91_WORKLOAD MATMUL_128\n' + memory_stdout(case)
                          + f"PHASE91_ASYNC_OK {case} 64\n")
                row['memory_observations'] = async_probe.memory_observations(stdout, 64, case)
                directory = self.root / f"tf32-{precision}-{case}"
                directory.mkdir()
                (directory / 'stdout.txt').write_text(stdout)
                (directory / 'stderr.txt').write_text('')
                for name in ('stdout.txt', 'stderr.txt'):
                    index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
                rows.append(row)
        report['cases'] = rows
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def test_memory_bundle_rejects_consistently_tampered_retention_and_release(self):
        path, report = self.memory_fixture()
        self.verify_both_modes(0)
        row = report['cases'][0]
        stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
        original = stdout.read_text()
        for step, value, message in ((1, 1049599, 'retention witness missing'),
                                      (2, 20000, 'not released')):
            lines = original.splitlines()
            fields = lines[3 + step].split()
            fields[6] = str(value)
            lines[3 + step] = ' '.join(fields)
            stdout.write_text('\n'.join(lines) + '\n')
            row['memory_observations']['observations'][step]['active_bytes'] = value
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, message)

    def test_memory_bundle_rejects_false_plateau_and_missing_eager_control(self):
        path, report = self.memory_fixture()
        self.verify_both_modes(0)
        trend = report['cases'][0]['memory_observations']['after_close_trend']
        trend['rss_increased_every_cycle'] = False
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'memory observations missing or differ')
        trend['rss_increased_every_cycle'] = True
        report['cases'].pop()
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'case count')

    def test_memory_bundle_requires_source_identity_and_observations(self):
        path, report = self.memory_fixture()
        for name in runpy.run_path(str(SHARED_VERIFIER))['MEMORY_IDENTITY_FILES']:
            pin = report['file_sha256'].pop(name)
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, 'source/native digest file set')
            report['file_sha256'][name] = pin
        report['cases'][0].pop('memory_observations')
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'memory observations missing or differ')

    def test_memory_observations_rejected_in_other_suites(self):
        path, report = self.compile_fixture()
        report['cases'][0]['memory_observations'] = {}
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unexpected memory observations outside memory suite')

    def mode_fixture(self):
        path, report = self.compile_fixture()
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        report.update(schema='jmlx-phase91-async-probes-18', probe_suite='compile-modes')
        for name in ('native/scratch/mlx-c/mlx/c/compile.h',):
            report['file_sha256'][name] = '0' * 64
        cases = dict(zip(async_probe.suite_cases('compile-lifecycle'),
                         async_probe.suite_cases('compile-modes')))
        for row in report['cases']:
            shutil.rmtree(self.root / f"tf32-{row['precision']}-{row['case']}")
            row['case'] = row['command'][-2] = cases[row['case']]
            row.pop('compile_observations')
            stdout = (f"TF32={row['precision']}; default device GPU; matrix size 128\n"
                      'PHASE91_WORKLOAD MATMUL_128\n' + mode_stdout(row['case'])
                      + f"PHASE91_ASYNC_OK {row['case']} 64\n")
            row['mode_observations'] = async_probe.mode_observations(stdout, 64, row['case'])
            directory = self.root / f"tf32-{row['precision']}-{row['case']}"
            directory.mkdir()
            (directory / 'stdout.txt').write_text(stdout)
            (directory / 'stderr.txt').write_text('')
            for name in ('stdout.txt', 'stderr.txt'):
                index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def test_mode_bundle_passes_and_rejects_consistently_tampered_counts(self):
        path, report = self.mode_fixture()
        self.verify_both_modes(0)
        row = report['cases'][0]
        stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
        stdout.write_text(stdout.read_text().replace('OBS 0 0 0 100 100 2',
                                                    'OBS 0 0 0 100 100 1', 1))
        row['mode_observations'][0]['callbacks'] = 1
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unexpected mode trace count')

    def test_mode_bundle_requires_observations_source_pins_suite_and_repetitions(self):
        path, report = self.mode_fixture()
        observations = report['cases'][0].pop('mode_observations')
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'mode observations missing or differ')
        report['cases'][0]['mode_observations'] = observations
        pin = report['file_sha256'].pop('native/scratch/mlx-c/mlx/c/compile.h')
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'source/native digest file set')
        report['file_sha256']['native/scratch/mlx-c/mlx/c/compile.h'] = pin
        for key, value, message in (('probe_suite', 'ownership', 'unknown async probe suite'),
                                    ('repetitions', 63, 'mode suite requires 64 repetitions')):
            original = report[key]
            report[key] = value
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, message)
            report[key] = original

    def test_mode_observations_rejected_in_other_suites(self):
        path, report = self.compile_fixture()
        report['cases'][0]['mode_observations'] = []
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unexpected mode observations outside mode suite')

    def cleanup_fixture(self):
        path, report = self.compile_fixture()
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        report.update(schema='jmlx-phase91-async-probes-17', probe_suite='compile-cleanup')
        for name in ('jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91CompileCleanupProbe.java',
                     'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXGrad.java'):
            report['file_sha256'][name] = '0' * 64
        cases = dict(zip(async_probe.suite_cases('compile-lifecycle'),
                         async_probe.suite_cases('compile-cleanup')))
        for row in report['cases']:
            shutil.rmtree(self.root / f"tf32-{row['precision']}-{row['case']}")
            row['case'] = row['command'][-2] = cases[row['case']]
            row.pop('compile_observations')
            stdout = (f"TF32={row['precision']}; default device GPU; matrix size 128\n"
                      'PHASE91_WORKLOAD MATMUL_128\n' + cleanup_stdout(row['case'])
                      + f"PHASE91_ASYNC_OK {row['case']} 64\n")
            row['cleanup_observations'] = async_probe.cleanup_observations(stdout, 64, row['case'])
            directory = self.root / f"tf32-{row['precision']}-{row['case']}"
            directory.mkdir()
            (directory / 'stdout.txt').write_text(stdout)
            (directory / 'stderr.txt').write_text('')
            for name in ('stdout.txt', 'stderr.txt'):
                index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def test_cleanup_bundle_passes_and_rejects_consistently_tampered_frees(self):
        path, report = self.cleanup_fixture()
        self.verify_both_modes(0)
        row = report['cases'][0]
        stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
        stdout.write_text(stdout.read_text().replace('200 1 1 1 1 1', '200 1 2 1 1 1', 1))
        row['cleanup_observations'][0]['source_frees'] = 2
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'wrong cleanup release counts')

    def test_cleanup_bundle_requires_observations_and_source_pins(self):
        path, report = self.cleanup_fixture()
        observations = report['cases'][0].pop('cleanup_observations')
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'cleanup observations missing or differ')
        report['cases'][0]['cleanup_observations'] = observations
        for name in ('jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91CompileCleanupProbe.java',
                     'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXGrad.java'):
            pin = report['file_sha256'].pop(name)
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, 'source/native digest file set')
            report['file_sha256'][name] = pin

    def test_cleanup_bundle_requires_suite_and_repetitions(self):
        path, report = self.cleanup_fixture()
        for key, value, message in (('probe_suite', 'compile-lifecycle', 'unknown async probe suite'),
                                    ('repetitions', 63, 'cleanup suite requires 64 repetitions')):
            original = report[key]
            report[key] = value
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, message)
            report[key] = original

    def test_cleanup_observations_rejected_in_other_suites(self):
        path, report = self.compile_fixture()
        report['cases'][0]['cleanup_observations'] = []
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unexpected cleanup observations outside cleanup suite')

    def specialization_fixture(self):
        path, report = self.compile_fixture()
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        for row in report['cases']:
            shutil.rmtree(self.root / f"tf32-{row['precision']}-{row['case']}")
        report['cases'] = [row for row in report['cases']
                           if row['case'] in ('compile-unary', 'compile-binary')]
        report.update(schema='jmlx-phase91-async-probes-16', probe_suite='compile-specialization')
        report['file_sha256']['jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXShape.java'] = '0' * 64
        for row in report['cases']:
            row['case'] = row['command'][-2] = (
                'compile-shaped' if row['case'] == 'compile-unary' else 'compile-shapeless')
            row.pop('compile_observations')
            stdout = (f"TF32={row['precision']}; default device GPU; matrix size 128\n"
                      'PHASE91_WORKLOAD MATMUL_128\n' + specialization_stdout(row['case'])
                      + f"PHASE91_ASYNC_OK {row['case']} 64\n")
            row['specialization_observations'] = async_probe.specialization_observations(
                stdout, 64, row['case'])
            directory = self.root / f"tf32-{row['precision']}-{row['case']}"
            directory.mkdir()
            (directory / 'stdout.txt').write_text(stdout)
            (directory / 'stderr.txt').write_text('')
            for name in ('stdout.txt', 'stderr.txt'):
                index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def test_specialization_bundle_passes_and_rejects_consistently_tampered_counts(self):
        path, report = self.specialization_fixture()
        self.verify_both_modes(0)
        row = report['cases'][0]
        stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
        stdout.write_text(stdout.read_text().replace('OBS 0 0 100 100 1', 'OBS 0 0 100 100 2'))
        row['specialization_observations'][0]['trace_counts'][0] = 2
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unexpected specialization trace count')

    def test_specialization_bundle_requires_matching_observations(self):
        path, report = self.specialization_fixture()
        report['cases'][0].pop('specialization_observations')
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'specialization observations missing or differ')

    def test_specialization_bundle_requires_shape_source_pin(self):
        path, report = self.specialization_fixture()
        report['file_sha256'].pop('jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXShape.java')
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'source/native digest file set')

    def test_specialization_bundle_requires_suite_and_repetitions(self):
        path, report = self.specialization_fixture()
        for key, value, message in (('probe_suite', 'compile-lifecycle', 'unknown async probe suite'),
                                    ('repetitions', 63, 'specialization suite requires 64 repetitions')):
            original = report[key]
            report[key] = value
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, message)
            report[key] = original

    def test_specialization_observations_rejected_in_lifecycle_bundle(self):
        path, report = self.compile_fixture()
        report['cases'][0]['specialization_observations'] = []
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unexpected specialization observations outside specialization suite')

    def test_compile_bundle_rejects_consistently_tampered_thread_and_missing_pins(self):
        path, report = self.compile_fixture()
        self.verify_both_modes(0)
        row = report['cases'][0]
        stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
        original = stdout.read_text()
        stdout.write_text(original.replace('100 100', '100 200', 1))
        row['compile_observations'][0]['callback_thread'] = 200
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'compile callback left owner thread')
        stdout.write_text(original)
        row['compile_observations'][0]['callback_thread'] = 100
        for name in async_probe.COMPILE_IDENTITY_FILES:
            pin = report['file_sha256'].pop(name)
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, 'source/native digest file set')
            report['file_sha256'][name] = pin

    def test_compile_bundle_requires_report_observations_and_correct_suite(self):
        path, report = self.compile_fixture()
        report['cases'][0].pop('compile_observations')
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'compile observations missing or differ')
        report['probe_suite'] = 'ownership'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unknown async probe suite')

    def metals_fixture_v2(self, schema=14):
        path, report = self.streams_fixture()
        report.update(schema=f'jmlx-phase91-async-probes-{schema}',
                      probe_suite='failures-metal')
        pins = async_probe.METAL_FAILURE_IDENTITY_FILES
        if schema == 12:
            pins = [name for name in pins if not name.endswith(FENCE_PINS)]
        for name in pins:
            report['file_sha256'][name] = '0' * 64
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        rows = []
        for row in report['cases']:
            directory = self.root / f"tf32-{row['precision']}-{row['case']}"
            shutil.rmtree(directory)
            if row['case'] not in ('stream-owner', 'stream-workers'):
                continue
            case = 'failure-metal' if row['case'] == 'stream-owner' else 'failure-cache'
            row['case'] = row['command'][-2] = case
            row.pop('stream_observations')
            stdout = (f"TF32={row['precision']}; default device GPU; matrix size 128\n"
                      'PHASE91_WORKLOAD MATMUL_128\n'
                      + metal_failure_stdout(case, schema=schema)
                      + f'PHASE91_ASYNC_OK {case} 64\n')
            if schema != 14:
                verifier = runpy.run_path(str(SHARED_VERIFIER))
                row['failure_observations'] = verifier['delayed_gpu_failure_observations'](
                    stdout, 64, case, f'jmlx-phase91-async-probes-{schema}')
            else:
                row['failure_observations'] = async_probe.delayed_gpu_failure_observations(
                    stdout, 64, case)
            directory = self.root / f"tf32-{row['precision']}-{case}"
            directory.mkdir()
            (directory / 'stdout.txt').write_text(stdout)
            (directory / 'stderr.txt').write_text('')
            for name in ('stdout.txt', 'stderr.txt'):
                index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
            rows.append(row)
        report['cases'] = rows
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def metals_fixture(self):
        """Historical schema-11 fixture with the pre-review marker."""
        path, report = self.streams_fixture()
        report.update(schema='jmlx-phase91-async-probes-11', probe_suite='failures-metal')
        for name in async_probe.METAL_FAILURE_IDENTITY_FILES:
            if not name.endswith(FENCE_PINS):
                report['file_sha256'][name] = '0' * 64
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        rows = []
        for row in report['cases']:
            directory = self.root / f"tf32-{row['precision']}-{row['case']}"
            shutil.rmtree(directory)
            if row['case'] not in ('stream-owner', 'stream-workers'):
                continue
            case = 'failure-metal' if row['case'] == 'stream-owner' else 'failure-cache'
            row['case'] = row['command'][-2] = case
            row.pop('stream_observations')
            legacy_stdout = re.sub(r' 100 [12] gpu ', ' 100 gpu ',
                                   metal_failure_stdout(case, schema=12))
            stdout = (f"TF32={row['precision']}; default device GPU; matrix size 128\n"
                      'PHASE91_WORKLOAD MATMUL_128\n' + legacy_stdout
                      + f'PHASE91_ASYNC_OK {case} 64\n')
            row['failure_observations'] = async_probe.failure_observations(stdout, 64, case)
            directory = self.root / f"tf32-{row['precision']}-{case}"
            directory.mkdir()
            (directory / 'stdout.txt').write_text(stdout)
            (directory / 'stderr.txt').write_text('')
            for name in ('stdout.txt', 'stderr.txt'):
                index['files'][f'{directory.name}/{name}'] = {'sha256': '0' * 64}
            rows.append(row)
        report['cases'] = rows
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def test_schema11_historical_bundle_still_verifies(self):
        path, report = self.metals_fixture()
        self.assertEqual('jmlx-phase91-async-probes-11', report['schema'])
        self.verify_both_modes(0)

    def test_schema13_requires_gpu_boundary_cause_and_recovery_even_with_consistent_report(self):
        path, report = self.metals_fixture_v2()
        self.verify_both_modes(0)
        row = report['cases'][1]
        stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
        original_stdout = stdout.read_text()
        original = json.loads(json.dumps(row['failure_observations']))
        encoded = base64.b64encode(original[0]['message'].encode()).decode()
        for field, value, old, new, error in (
                ('boundary', 'enqueue', ' gpu ', ' enqueue ', 'invalid failure observation'),
                ('boundary', 'cpu', ' gpu ', ' cpu ', 'invalid failure observation'),
                ('attempts', 0, ' 2 gpu ', ' 0 gpu ', 'invalid failure observation'),
                ('gpu_drain_clean', False, ' 1 1 0', ' 0 1 0', 'GPU drain rethrew'),
                ('cpu_drain_rethrew', False, ' 1 1 0', ' 1 0 0', 'CPU drain did not rethrow'),
                ('message', 'wrong cause', None, None, 'original native failure'),
                ('raced_dirty_drains', 2, ' 1 1 0', ' 1 1 2', 'more dirty raced drains')):
            row['failure_observations'] = json.loads(json.dumps(original))
            row['failure_observations'][0][field] = value
            if field == 'message':
                old = encoded
                new = base64.b64encode(value.encode()).decode()
            stdout.write_text(original_stdout.replace(old, new, 1))
            path.write_text(json.dumps(report))
            self.repin_fixture()
            with self.subTest(field=field):
                self.verify_both_modes(1, error)
        # The committed-state flag must exist exactly for failure-cache.
        stdout.write_text(original_stdout)
        row['failure_observations'] = original
        cache = next(r for r in report['cases'] if r['case'] == 'failure-cache')
        cache_stdout = self.root / f"tf32-{cache['precision']}-{cache['case']}/stdout.txt"
        original_cache_stdout = cache_stdout.read_text()
        cache_stdout.write_text(original_cache_stdout.replace(' 1 1 0 1\n', ' 1 1 0\n', 1))
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'wrong failure observation flags')
        cache_stdout.write_text(original_cache_stdout)
        row['failure_observations'] = original
        row['failure_observations'][0]['failed_scope_discarded'] = 1
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'failure observations missing or differ from stdout')

    def test_schema12_historical_bundle_still_verifies(self):
        self.metals_fixture_v2(schema=12)
        self.verify_both_modes(0)

    def test_schema13_historical_bundle_still_verifies(self):
        self.metals_fixture_v2(schema=13)
        self.verify_both_modes(0)

    def drop_retries(self, path, report, rows):
        for row in rows:
            stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
            stdout.write_text(stdout.read_text().replace(' 2 gpu ', ' 1 gpu ', 1))
            row['failure_observations'][0]['attempts'] = 1
        path.write_text(json.dumps(report))
        self.repin_fixture()

    def test_retry_is_required_once_per_suite_not_per_jvm(self):
        for schema in (12, 13, 14):
            with self.subTest(schema=schema):
                self.setUp()
                path, report = self.metals_fixture_v2(schema=schema)
                self.drop_retries(path, report, report['cases'][:-1])
                self.verify_both_modes(0)
                self.drop_retries(path, report, report['cases'][-1:])
                self.verify_both_modes(1, 'no enqueue-race retry')

    def test_schema13_rejects_fast_fence_environment(self):
        path, report = self.metals_fixture_v2()
        report['inherited_environment']['MLX_METAL_FAST_SYNCH'] = '0'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'fast fence environment')

    def test_schema13_requires_metal_source_pins(self):
        path, report = self.metals_fixture_v2()
        for name in async_probe.METAL_FAILURE_IDENTITY_FILES:
            pin = report['file_sha256'].pop(name)
            path.write_text(json.dumps(report))
            self.repin_fixture()
            with self.subTest(source=name):
                self.verify_both_modes(1, 'source/native digest file set')
            report['file_sha256'][name] = pin

    def test_schema13_rejects_wrong_suite_workload_and_case_set(self):
        path, report = self.metals_fixture_v2()
        self.verify_both_modes(0)
        report['probe_suite'] = 'failures'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unknown async probe suite')
        report['probe_suite'] = 'failures-metal'
        report['cases'][0]['case'] = 'failure-input'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'case set')

    def test_schema9_stream_evidence_requires_observations_and_exact_stdout_agreement(self):
        path, report = self.streams_fixture()
        self.verify_both_modes(0)
        row = report['cases'][0]
        original = json.loads(json.dumps(row['stream_observations']))
        for field, value in (('submit_thread', 999), ('stream_index', 99),
                             ('rejections', 1), ('virtual', 0)):
            row['stream_observations'] = json.loads(json.dumps(original))
            row['stream_observations']['observations'][0][field] = value
            path.write_text(json.dumps(report))
            self.repin_fixture()
            with self.subTest(field=field):
                self.verify_both_modes(1, 'stream observations missing or differ from stdout')

    def test_schema9_rejects_reused_worker_stream_even_if_report_and_stdout_agree(self):
        path, report = self.streams_fixture()
        row = next(r for r in report['cases'] if r['case'] == 'stream-workers')
        directory = self.root / f"tf32-{row['precision']}-{row['case']}"
        stdout = directory / 'stdout.txt'
        stdout.write_text(stdout.read_text().replace('202 202 202 202 12', '202 202 202 202 11'))
        for observation in row['stream_observations']['observations']:
            if observation['worker'] == 2:
                observation['stream_index'] = 11
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'workers did not have distinct thread/stream identities')

    def test_schema9_requires_stream_source_pins(self):
        path, report = self.streams_fixture()
        for name in async_probe.STREAM_IDENTITY_FILES:
            pin = report['file_sha256'].pop(name)
            path.write_text(json.dumps(report))
            self.repin_fixture()
            with self.subTest(source=name):
                self.verify_both_modes(1, 'source/native digest file set')
            report['file_sha256'][name] = pin

    def test_schema9_rejects_invalid_trace_when_stdout_and_report_are_changed_together(self):
        path, report = self.streams_fixture()
        row = next(r for r in report['cases'] if r['case'] == 'stream-foreign')
        stdout = self.root / f"tf32-{row['precision']}-{row['case']}/stdout.txt"
        original_stdout = stdout.read_text()
        original = json.loads(json.dumps(row['stream_observations']))
        changes = (
            ('submit_thread', 999, 3, 'submission/completion left owner thread'),
            ('completion_thread', 999, 4, 'submission/completion left owner thread'),
            ('rejections', 4, 7, 'wrong rejection count or virtual-thread flag'),
            ('virtual', True, 8, 'wrong rejection count or virtual-thread flag'),
            ('access_thread', 100, 5, 'guard access did not use expected thread'),
        )
        for field, value, column, message in changes:
            row['stream_observations'] = json.loads(json.dumps(original))
            row['stream_observations']['observations'][0][field] = value
            lines = original_stdout.splitlines()
            index = next(i for i, line in enumerate(lines) if line.startswith('PHASE91_STREAM_OBS'))
            fields = lines[index].split()
            fields[column + 1] = str(int(value))
            lines[index] = ' '.join(fields)
            stdout.write_text('\n'.join(lines) + '\n')
            path.write_text(json.dumps(report))
            self.repin_fixture()
            with self.subTest(field=field):
                self.verify_both_modes(1, message)

    def retention_fixture(self):
        path, report = self.scoped_cleaner_fixture(schema=7)
        report.update(schema='jmlx-phase91-async-probes-8', probe_suite='cleaner-retention')
        report['file_sha256'][
            'jmlx-core/src/test/java/se/alipsa/jmlx/memory/ScopeProbeAccess.java'] = '0' * 64
        rows = []
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files'] = {name: pin for name, pin in index['files'].items() if '/' not in name}
        for row in report['cases']:
            directory = self.root / f"tf32-{row['precision']}-{row['case']}"
            if row['case'] == 'cleaner-tree':
                shutil.rmtree(directory)
                continue
            row['case'] = row['command'][-2] = 'cleaner-retained-parent'
            for observation in row['cleaner_observations']:
                observation.update(registered_children=1, remaining_children=0)
            target = self.root / f"tf32-{row['precision']}-cleaner-retained-parent"
            directory.rename(target)
            stdout = (target / 'stdout.txt').read_text().replace('cleaner-child', 'cleaner-retained-parent')
            (target / 'stdout.txt').write_text('\n'.join(
                line + ' 1 0' if line.startswith('PHASE91_CLEANER_OBS') else line
                for line in stdout.splitlines()) + '\n')
            for name in ('stdout.txt', 'stderr.txt'):
                index['files'][f'{target.name}/{name}'] = {'sha256': '0' * 64}
            rows.append(row)
        report['cases'] = rows
        path.write_text(json.dumps(report))
        index_path.write_text(json.dumps(index))
        self.repin_fixture()
        return path, report

    def test_schema8_retention_requires_holder_counts_and_stable_parent(self):
        path, original = self.retention_fixture()
        self.verify_both_modes(0)
        for field, value in (('registered_children', True), ('registered_children', 0),
                             ('registered_children', 2), ('remaining_children', False),
                             ('remaining_children', 1)):
            with self.subTest(field=field, value=value):
                report = json.loads(json.dumps(original))
                report['cases'][0]['cleaner_observations'][0][field] = value
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, 'child-holder counts invalid')
        report = json.loads(json.dumps(original))
        report['cases'][0]['cleaner_observations'][1].update(
            baseline_bytes=131072, before_drop_bytes=4131072, after_cleaner_bytes=131072)
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'retained parent baseline changed')
        for field in ('registered_children', 'remaining_children'):
            report = json.loads(json.dumps(original))
            del report['cases'][0]['cleaner_observations'][0][field]
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, 'invalid Cleaner observation')

    def test_schema8_retention_requires_matching_stdout_and_source_hook(self):
        path, original = self.retention_fixture()
        stdout = self.root / 'tf32-1-cleaner-retained-parent/stdout.txt'
        stdout.write_text(stdout.read_text().replace('12000000 1 1 1 0 1 0',
                                                    '12000000 1 1 1 0 1 1'))
        self.repin_fixture()
        self.verify_both_modes(1, 'Cleaner markers missing or differ from report')
        report = json.loads(json.dumps(original))
        del report['file_sha256']['jmlx-core/src/test/java/se/alipsa/jmlx/memory/ScopeProbeAccess.java']
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'source/native digest file set')

    def test_schema7_rejects_retention_suite(self):
        path, report = self.retention_fixture()
        report['schema'] = 'jmlx-phase91-async-probes-7'
        del report['file_sha256']['jmlx-core/src/test/java/se/alipsa/jmlx/memory/ScopeProbeAccess.java']
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unknown async probe suite')

    def test_schema7_requires_measured_parent_delta_and_stdout_agreement(self):
        path, report = self.scoped_cleaner_fixture(schema=7)
        self.verify_both_modes(0)
        first = report['cases'][0]['cleaner_observations'][0]
        first.update(pre_parent_bytes=100000, baseline_bytes=165536,
                     before_drop_bytes=4165536, after_cleaner_bytes=165536)
        stdout = self.root / 'tf32-1-cleaner-child/stdout.txt'
        text = stdout.read_text().replace('65536 4065536 65536 12000000 1 1 1 0',
                                          '165536 4165536 165536 12000000 1 1 1 100000', 1)
        stdout.write_text(text)
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(0)
        for value in (True, -1, 100001, 165536, 200000):
            with self.subTest(value=value):
                first['pre_parent_bytes'] = value
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, 'parent allocation delta missing or invalid')
        first['pre_parent_bytes'] = 100000
        path.write_text(json.dumps(report))
        stdout.write_text(text.replace(' 1 1 1 100000', ' 1 1 1 99999', 1))
        self.repin_fixture()
        self.verify_both_modes(1, 'Cleaner markers missing or differ from report')
        del first['pre_parent_bytes']
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'invalid Cleaner observation')

    def test_schema7_parent_delta_only_belongs_to_child_case(self):
        path, report = self.scoped_cleaner_fixture(schema=7)
        report['cases'][1]['cleaner_observations'][0]['pre_parent_bytes'] = 0
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'invalid Cleaner observation')

    def test_schema6_rejects_parent_delta_fields(self):
        path, report = self.scoped_cleaner_fixture()
        report['cases'][0]['cleaner_observations'][0]['pre_parent_bytes'] = 0
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'invalid Cleaner observation')

    def test_modified_shared_verifier_fails_its_findings_pin(self):
        verifier = self.root / 'verify-evidence.py'
        verifier.write_text(verifier.read_text() + '\n# Unreviewed verifier change.\n')
        self.verify_both_modes(1, 'shared verifier differs from findings anchor')

    def test_shared_verifier_requires_exactly_one_current_pin(self):
        self.standalone_checkout()
        original = self.findings.read_text()
        pin = re.search(r'^Shared WP1 verifier SHA-256: `[0-9a-f]{64}`$',
                        original, re.MULTILINE).group()
        stale = 'Shared WP1 verifier SHA-256: `' + '0' * 64 + '`'
        for replacement in ('', stale, pin + '\n' + stale, stale + '\n' + pin,
                            pin + '\n' + pin):
            with self.subTest(replacement=replacement):
                self.findings.write_text(original.replace(pin, replacement))
                self.verify_both_modes(1, 'shared verifier differs from findings anchor')

    def test_schema6_scope_evidence_passes_and_requires_matching_stdout(self):
        self.scoped_cleaner_fixture()
        self.verify_both_modes(0)
        stdout = self.root / 'tf32-1-cleaner-child/stdout.txt'
        stdout.write_text(stdout.read_text().replace('12000000 1 1 1', '12000000 1 1 0'))
        self.repin_fixture()
        self.verify_both_modes(1, 'Cleaner markers missing or differ from report')

    def test_schema6_rejects_wrong_scope_counts_parent_state_and_memory(self):
        path, original = self.scoped_cleaner_fixture()
        for index, field, value, message in (
                (0, 'collected_scopes', True, 'invalid Cleaner scope/parent'),
                (0, 'collected_scopes', 2, 'invalid Cleaner scope/parent'),
                (0, 'parent_verified', 1, 'invalid Cleaner scope/parent'),
                (0, 'parent_verified', False, 'invalid Cleaner scope/parent'),
                (0, 'baseline_bytes', 0, 'retained parent allocation missing'),
                (0, 'after_cleaner_bytes', 0, 'retained parent allocation missing'),
                (1, 'collected_scopes', 1, 'invalid Cleaner scope/parent'),
                (1, 'parent_verified', True, 'invalid Cleaner scope/parent'),
                (1, 'before_drop_bytes', 4065536, 'Cleaner native memory reclamation')):
            with self.subTest(index=index, field=field, value=value):
                report = json.loads(json.dumps(original))
                report['cases'][index]['cleaner_observations'][0][field] = value
                if field == 'baseline_bytes':
                    report['cases'][index]['cleaner_observations'][0]['after_cleaner_bytes'] = 0
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, message)
        for field in ('collected_scopes', 'parent_verified', 'elapsed_nanos', 'polls'):
            report = json.loads(json.dumps(original))
            del report['cases'][0]['cleaner_observations'][0][field]
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, 'invalid Cleaner observation')

    def test_historical_schemas_reject_scoped_cleaner_suite(self):
        path, report = self.scoped_cleaner_fixture()
        for schema in (4, 5):
            report['schema'] = f'jmlx-phase91-async-probes-{schema}'
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, 'unknown async probe suite')

    def test_schema6_root_cleaner_keeps_original_timing_field_set(self):
        path, report = self.timed_cleaner_fixture()
        report['schema'] = 'jmlx-phase91-async-probes-6'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(0)
        report['cases'][0]['cleaner_observations'][0].update(
            collected_scopes=1, parent_verified=False)
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'invalid Cleaner observation')

    def test_schema5_rejects_scoped_observation_fields(self):
        path, report = self.timed_cleaner_fixture()
        report['cases'][0]['cleaner_observations'][0].update(
            collected_scopes=1, parent_verified=False)
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'invalid Cleaner observation')

    def test_schema5_cleaner_timing_boundaries(self):
        path, original = self.timed_cleaner_fixture()
        stdout = self.root / 'tf32-1-cleaner/stdout.txt'
        original_stdout = stdout.read_text()
        for elapsed, polls, valid in ((1, 0, True), (100_000_000, 0, True),
                                     (100_000_001, 0, False), (10_000_000, 1, True),
                                     (21_000_000_000, 2_000, True),
                                     (21_000_000_001, 1, False),
                                     (21_000_000_000, 2_001, False)):
            with self.subTest(elapsed=elapsed, polls=polls):
                report = json.loads(json.dumps(original))
                report['cases'][0]['cleaner_observations'][0].update(
                    elapsed_nanos=elapsed, polls=polls)
                path.write_text(json.dumps(report))
                stdout.write_text(original_stdout.replace('12000000 1', f'{elapsed} {polls}', 1))
                self.repin_fixture()
                self.verify_both_modes(0 if valid else 1,
                                       '' if valid else 'invalid Cleaner detection timing')

    def test_schema5_requires_valid_cleaner_timing_and_matching_stdout(self):
        path, original = self.timed_cleaner_fixture()
        self.verify_both_modes(0)
        for field, value in (('elapsed_nanos', True), ('elapsed_nanos', 0),
                             ('elapsed_nanos', 9_999_999), ('elapsed_nanos', 21_000_000_001),
                             ('polls', 2_001), ('polls', True),
                             ('polls', -1), ('polls', 2)):
            with self.subTest(field=field, value=value):
                report = json.loads(json.dumps(original))
                report['cases'][0]['cleaner_observations'][0][field] = value
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, 'invalid Cleaner detection timing')
        for field in ('elapsed_nanos', 'polls'):
            report = json.loads(json.dumps(original))
            del report['cases'][0]['cleaner_observations'][0][field]
            path.write_text(json.dumps(report))
            self.repin_fixture()
            self.verify_both_modes(1, 'invalid Cleaner observation')
        path.write_text(json.dumps(original))
        stdout = self.root / 'tf32-1-cleaner/stdout.txt'
        stdout.write_text(stdout.read_text().replace('12000000 1', '13000000 1', 1))
        self.repin_fixture()
        self.verify_both_modes(1, 'Cleaner markers missing or differ from report')

    def test_schema2_requires_normalized_hostname(self):
        path, report = self.schema2_fixture()
        for host in (['Darwin', 'fixture.local', 'arm64'], [], None):
            with self.subTest(host=host):
                report['host'] = host
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, 'hostname not normalized')

    def test_schema1_requires_normalized_hostname(self):
        self.standalone_checkout()
        path = self.root / 'report.json'
        report = json.loads(path.read_text())
        report['host'][1] = 'fixture.local'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'hostname not normalized')

    def test_all_indexed_files_reject_home_paths_and_local_hostnames(self):
        self.schema2_fixture()
        index = json.loads((self.root / 'index.json').read_text())
        for name in index['files']:
            path = self.root / name
            original = path.read_text()
            for value, message in (('/Users/fixture/archive', 'unnormalized absolute home path'),
                                   ('/users/fixture/archive', 'unnormalized absolute home path'),
                                   ('/home/fixture/jmlx', 'unnormalized absolute home path'),
                                   ('/HOME/fixture/jmlx', 'unnormalized absolute home path'),
                                   ('fixture.local', 'unnormalized local hostname')):
                for escaped in ((False, True) if name.endswith('.json') else (False,)):
                    with self.subTest(name=name, value=value, escaped=escaped):
                        if name.endswith('.json'):
                            data = json.loads(original)
                            if name == 'budget-receipt.json':
                                data['entry']['output'] = value
                            else:
                                data['redaction_fixture'] = value
                            text = json.dumps(data)
                            if escaped:
                                text = text.replace('/', r'\/')
                        else:
                            text = original + '\ncwd ' + value + '\n'
                        path.write_text(text)
                        self.repin_fixture()
                        self.verify_both_modes(1, f'{message}: {name}')
            path.write_text(original)
            self.repin_fixture()
        self.verify_both_modes(0)

    def test_schema2_rejects_absolute_home_paths(self):
        path, report = self.schema2_fixture()
        for value in ('/Users/fixture/jmlx', '/home/fixture/jmlx'):
            for escaped in (False, True):
                with self.subTest(value=value, escaped=escaped):
                    report['inherited_environment'] = {'HF_HOME': value}
                    text = json.dumps(report)
                    path.write_text(text.replace('/', r'\/') if escaped else text)
                    self.repin_fixture()
                    self.verify_both_modes(1, 'unnormalized absolute home path')

    def test_schema2_accepts_normalized_home_paths(self):
        path, report = self.schema2_fixture()
        report['inherited_environment'] = {'HF_HOME': '<operator-home>/.cache/huggingface'}
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(0)

    def test_schema2_rejects_java_command_mismatch(self):
        path, report = self.schema2_fixture()
        report['cases'][0]['command'][0] = '/other/java'
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'java path differs from executed command')

    def test_schema2_rejects_vector_pending_observations(self):
        path, report = self.schema2_fixture()
        row = next(r for r in report['cases'] if r['case'] == 'vector')
        row['pending_at_close'] = {'pending': 0, 'total': 64}
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(1, 'unexpected vector pending-at-close observation')
        del row['pending_at_close']
        path.write_text(json.dumps(report))
        stdout = self.root / f"tf32-{row['precision']}-vector/stdout.txt"
        stdout.write_text(stdout.read_text() + 'PHASE91_PENDING_AT_CLOSE vector 0/64\n')
        self.repin_fixture()
        self.verify_both_modes(1, 'unexpected vector pending-at-close marker')

    def test_compiled_identity_must_match_executed_classpath(self):
        rerun = self.root.parent / 'phase9-1-wp1-async-rerun1-2026-12-15'
        shutil.copytree(ROOT / 'req/plans/evidence' / rerun.name, rerun)
        self.root = rerun
        self.standalone_checkout()
        shared = 'phase9-1-wp1-async-2026-12-15'
        shutil.copytree(ROOT / 'req/plans/evidence' / shared, self.root.parent / shared)
        path = self.root / 'report.json'
        report = json.loads(path.read_text())
        command = report['cases'][0]['command']
        original = list(command)
        for classpath in ('/other/classes', None):
            with self.subTest(classpath=classpath):
                command[:] = original
                if classpath is None:
                    del command[command.index('-cp'):command.index('-cp') + 2]
                    message = 'executed command classpath missing or invalid'
                else:
                    command[command.index('-cp') + 1] = classpath
                    message = 'classpath differs from compiled identity'
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, message)

    def test_schema2_requires_overlap_marker(self):
        self.schema2_fixture()
        stdout = self.root / 'tf32-1-inputs/stdout.txt'
        stdout.write_text('\n'.join(line for line in stdout.read_text().splitlines()
                                    if not line.startswith('PHASE91_PENDING_AT_CLOSE ')) + '\n')
        self.repin_fixture()
        self.verify_both_modes(1, 'pending-at-close marker missing or differs from report')

    def test_schema2_rejects_secret_keys(self):
        path, report = self.schema2_fixture()
        for key in ('HF_TOKEN', 'JAVA_SECRET', 'MLX_PASSWORD', 'MTL_KEY', 'HF_token'):
            with self.subTest(key=key):
                report['inherited_environment'] = {key: 'fixture-secret-value'}
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, 'secret-bearing inherited environment key')

    def test_schema2_rejects_secret_values(self):
        path, report = self.schema2_fixture()
        for key, value in SECRET_VALUES:
            with self.subTest(key=key, value=value):
                report['inherited_environment'] = {key: value}
                path.write_text(json.dumps(report))
                self.repin_fixture()
                self.verify_both_modes(1, 'secret-bearing inherited environment value')

    def test_schema2_accepts_hf_cache_path(self):
        path, report = self.schema2_fixture()
        report['inherited_environment'] = {'HF_HOME': '/data/hf_cache'}
        path.write_text(json.dumps(report))
        self.repin_fixture()
        self.verify_both_modes(0)

    def test_malformed_index_reports_failure_without_traceback(self):
        for value in ({}, {'schema': 'jmlx-phase91-async-evidence-1', 'files': None}):
            with self.subTest(value=value):
                (self.root / 'index.json').write_text(json.dumps(value))
                self.verify_both_modes(1, 'FAILED:')

    def test_valid_evidence_passes_with_and_without_optimization(self):
        self.verify_both_modes(0)

    def test_shallow_evidence_path_falls_back_to_checkout(self):
        verify = runpy.run_path(str(self.root / 'verify-evidence.py'))['verify']
        with patch.object(Path, 'resolve', return_value=Path('/tmp/probe/verify-evidence.py')), \
                patch.object(Path, 'cwd', return_value=ROOT), redirect_stdout(io.StringIO()):
            verify(self.root)

    def test_tampered_stdout_fails_with_and_without_optimization(self):
        (self.root / 'tf32-1-output/stdout.txt').write_text('tampered\n')
        self.verify_both_modes(1, 'tf32-1-output/stdout.txt')

    def test_missing_source_digest_is_rejected_even_with_updated_file_pin(self):
        path = self.root / 'report.json'
        report = json.loads(path.read_text())
        report['file_sha256']['native/scratch/mlx-c/mlx/c/vector.cpp'] = None
        path.write_text(json.dumps(report))
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files']['report.json']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        index_path.write_text(json.dumps(index))
        self.verify_both_modes(1, 'missing or invalid source/native digest')

    def test_valid_digest_repin_is_rejected_by_producer_commit(self):
        path = self.root / 'report.json'
        report = json.loads(path.read_text())
        report['file_sha256']['tools/decode-performance/async_probe.py'] = '0' * 64
        path.write_text(json.dumps(report))
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files']['report.json']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        index_path.write_text(json.dumps(index))
        self.verify_both_modes(1, 'producer source digest mismatch')

    def test_timing_repin_is_rejected_by_external_anchor(self):
        path = self.root / 'report.json'
        report = json.loads(path.read_text())
        report['charged_seconds'] = 1
        path.write_text(json.dumps(report))
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files']['report.json']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        index_path.write_text(json.dumps(index))
        self.verify_both_modes(1, 'evidence index differs from findings anchor')

    def test_rerun_requires_executable_probe_digest_in_both_modes(self):
        rerun = self.root.parent / 'phase9-1-wp1-async-rerun1-2026-12-15'
        shutil.copytree(ROOT / 'req/plans/evidence' / rerun.name, rerun)
        self.root = rerun
        self.verify_both_modes(0)
        path = self.root / 'report.json'
        report = json.loads(path.read_text())
        report['compiled_identity']['probe_class_sha256'] = None
        path.write_text(json.dumps(report))
        index_path = self.root / 'index.json'
        index = json.loads(index_path.read_text())
        index['files']['report.json']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        index_path.write_text(json.dumps(index))
        self.verify_both_modes(1, 'evidence index differs from findings anchor')

    def standalone_launcher(self):
        self.standalone_checkout()
        target = self.root.parent / 'phase9-1-wp1-async-rerun1-2026-12-15'
        shutil.copytree(ROOT / 'req/plans/evidence' / target.name, target)
        self.root = target
        return target / 'verify-evidence.py'

    def test_manual_verification_rejects_disabled_compiled_checks_in_launcher(self):
        launcher = self.standalone_launcher()
        self.verify_both_modes(0)
        source = launcher.read_text()
        self.assertIn(', require_compiled=True', source)
        for argument in ('', ', require_compiled=False'):
            with self.subTest(argument=argument):
                launcher.write_text(source.replace(', require_compiled=True', argument))
                self.verify_both_modes(1, 'bundle launcher differs from findings pin')

    def test_manual_verification_requires_exactly_one_current_launcher_pin(self):
        launcher = self.standalone_launcher()
        original = self.findings.read_text()
        prefix = f'WP1 launcher {self.root.name}/verify-evidence.py SHA-256: `'
        digest = hashlib.sha256(launcher.read_bytes()).hexdigest()
        pin = prefix + digest + '`'
        self.assertIn(pin, original)
        stale = prefix + '0' * 64 + '`'
        for replacement in ('', stale, pin + '\n' + stale, stale + '\n' + pin,
                            pin + '\n' + pin):
            with self.subTest(replacement=replacement):
                self.findings.write_text(original.replace(pin, replacement))
                self.verify_both_modes(1, 'bundle launcher differs from findings pin')

    def test_executed_cleaner_and_control_evidence_passes_in_both_modes(self):
        for name in ('phase9-1-wp1-async-cleaner-2026-12-16',
                     'phase9-1-wp1-async-cleaner-control-2026-12-16',
                     'phase9-1-wp1-async-cleaner-timing-2026-12-16',
                     'phase9-1-wp1-async-cleaner-timing-control-2026-12-16',
                     'phase9-1-wp1-async-cleaner-scopes-2026-12-17',
                     'phase9-1-wp1-async-cleaner-scopes-control-2026-12-17',
                     'phase9-1-wp1-async-cleaner-scopes-root-control-2026-12-17',
                     'phase9-1-wp1-async-cleaner-parent-delta-2026-12-17',
                     'phase9-1-wp1-async-cleaner-parent-delta-control-2026-12-17',
                     'phase9-1-wp1-async-cleaner-parent-delta-root-control-2026-12-17',
                     'phase9-1-wp1-async-cleaner-retention-2026-12-17',
                     'phase9-1-wp1-async-cleaner-retention-scopes-control-2026-12-17',
                     'phase9-1-wp1-async-cleaner-retention-ownership-control-2026-12-17',
                     'phase9-1-wp1-async-cleaner-retention-root-control-2026-12-17',
                     'phase9-1-wp1-async-cleaner-retention-final-2026-12-17',
                     'phase9-1-wp1-async-cleaner-retention-merged-2026-12-18',
                     'phase9-1-wp1-async-completion-failure-2026-12-18',
                     'phase9-1-wp1-async-streams-2026-12-18',
                     'phase9-1-wp1-async-streams-ownership-control-2026-12-18'):
            with self.subTest(bundle=name):
                target = self.root.parent / name
                shutil.copytree(ROOT / 'req/plans/evidence' / name, target)
                self.root = target
                # The shared copied verifier uses cwd=ROOT for findings and Git.
                self.verify_both_modes(0)

    def test_executed_varied_workload_evidence_passes_in_both_modes(self):
        bundles = sorted((ROOT / 'req/plans/evidence').glob('phase9-1-wp1-async-varied-*-2026-12-16'))
        self.assertEqual(5, len(bundles))
        for bundle in bundles:
            with self.subTest(bundle=bundle.name):
                target = self.root.parent / bundle.name
                shutil.copytree(bundle, target)
                self.root = target
                # The shared copied verifier uses cwd=ROOT for findings and Git.
                self.verify_both_modes(0)

    def test_executed_schema2_overlap_evidence_passes_in_both_modes(self):
        overlap = self.root.parent / 'phase9-1-wp1-async-overlap-2026-12-16'
        shutil.copytree(ROOT / 'req/plans/evidence' / overlap.name, overlap)
        self.root = overlap
        # The copied verifier finds neither the findings nor Git in its parents.
        # Keep cwd=ROOT so its fallback resolves both against the real checkout.
        self.verify_both_modes(0)


if __name__ == '__main__':
    unittest.main()
