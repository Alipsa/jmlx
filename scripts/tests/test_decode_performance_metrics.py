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
        raw['worker'].update(load_s=2.0, load_state='materialized')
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
        budget.atomic_json(envelope_path, envelope)
        return 0

    def session(self, name='session', session=1, precision=1):
        spec = {**self.spec, 'output': str(self.root / name),
                'session': session, 'precision': precision}
        report = launcher.launch(spec, starter=self.starter)
        self.assertEqual('transport-complete', report['status'])
        return Path(spec['output']).resolve()

    def rewire_raw(self, root, mutate):
        raw_path = root / 'worker-000/raw/report.json'
        raw = protocol.read_json(raw_path)
        mutate(raw)
        budget.atomic_json(raw_path, raw)
        envelope_path = root / 'worker-000/worker-report.json'
        envelope = protocol.read_json(envelope_path)
        envelope['raw_report_sha256'] = worker.digest(raw_path)
        budget.atomic_json(envelope_path, envelope)
        report_path = root / 'session-report.json'
        report = protocol.read_json(report_path)
        report['workers'][0]['worker_report_sha256'] = worker.digest(envelope_path)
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
        self.assertEqual({'pilot_cell': None, 'cell_count': 9}, result['scope'])
        self.assertEqual(108, len(result['workers']))
        self.assertEqual(9, len(result['cells']))
        self.assertTrue(result['cells']['qwen3-8b-4bit/2048']['io_affected'])
        self.assertFalse(result['cells']['qwen3-0.6b/32']['io_affected'])

    def test_verification_does_not_depend_on_current_shell_environment(self):
        root = self.session()
        baseline = summarize.summarize(root)
        with patch.dict(os.environ, {'MLX_DISABLE_COMPILE': '1', 'MLX_ENABLE_TF32': '0'}):
            self.assertEqual(baseline, summarize.summarize(root))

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
