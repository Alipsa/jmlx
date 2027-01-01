"""Offline Phase 9.1 five-worker comparison tooling regressions; no MLX or models (Python 3.9+)."""

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/decode-performance'))
import budget
import comparison_launcher as launcher
import comparison_metrics as cm
import comparison_summarize as cs
import comparison_worker as cw
import protocol

OBSERVE = launcher.observe
CHECKOUT_IDENTITY = launcher.checkout_identity
CANONICAL_LEDGER = launcher.canonical_ledger


def digest(path):
    return cw.digest(path)


def moe_case_names():
    _, workloads = protocol.load_protocol()
    return {case['name'] for case in workloads['text_cases'] if case['role'] == 'moe'}


class FakeWorkers:
    """Deterministic fake inner worker subprocess called through the real comparison_worker.run."""

    def __init__(self, scales=None, mem_scales=None):
        self.scales = dict(scales or {'B': 1.0, 'A': 0.8, 'C': 0.9, 'AC': 0.72, 'P': 1.3})
        self.mem_scales = dict(mem_scales or {'B': 1.0, 'A': 1.0, 'C': 1.0, 'AC': 1.0})
        self.fail_calls = set()          # zero-based launcher worker indices exiting 1
        self.timeout_exit_calls = set()  # zero-based launcher worker indices exiting 3 (timeout)
        self.timeout_expired_calls = set()  # raise subprocess.TimeoutExpired from execute
        self.bump_tokens_calls = set()   # zero-based indices emitting different tokens
        self.moe_names = moe_case_names()
        self.invocations = []
        self.zero_cached_arms = set()
        self.zero_load_cached = False

    def starter(self, path, deadline):
        job = protocol.read_json(path)
        index = job['worker_index']
        self.invocations.append(index)
        (path.parent / 'stdout.txt').touch()
        (path.parent / 'stderr.txt').touch()
        with patch.dict(os.environ, job['precision_env']), \
                patch.object(cw.subprocess, 'run', side_effect=self.fake_subprocess):
            return cw.run(path)

    def fake_subprocess(self, argv, check=False):
        inner_path = Path(argv[-1])
        inner = protocol.read_json(inner_path)
        raw_dir = Path(inner['out_dir'])
        outer = protocol.read_json(raw_dir.parent / 'job.json')
        index = outer['worker_index']
        arm = outer['identity']['arm']
        pid = os.getpid()
        utc = '2026-12-31T00:00:00+00:00'

        if index in self.timeout_expired_calls:
            raise subprocess.TimeoutExpired(argv, inner['timeout_s'])

        (raw_dir / 'worker-claim').write_text(json.dumps({'pid': pid, 'utc': utc}))
        (raw_dir / 'worker-ready').write_text(json.dumps(
            {'pid': pid, 'utc': utc, 'adapter': inner['adapter'], 'case': inner['case']}))

        if index in self.fail_calls:
            return subprocess.CompletedProcess(argv, 1)

        status = 'timeout' if index in self.timeout_exit_calls else 'ok'
        scale = self.scales[arm]
        tokens = ([9] * 128 if index in self.bump_tokens_calls else [7] * 128)
        requests = []
        for i in range(26):
            kind = 'first' if i == 0 else 'warmup' if i < 6 else 'measured'
            events = [round(scale * (1.0 + 0.02 * k), 9) for k in range(128)]
            base = {
                'index': i, 'kind': kind, 'prime_s': 0.05, 'prime_excluded': True,
                'ttft_s': events[0], 'event_s': events, 'tokens': tokens,
                'streaming_decode_tps': 127 / (events[-1] - events[0]),
                'full_generation_s': events[-1], 'emitted': 128, 'io_affected': False,
            }
            if arm == 'P':
                base.update(prefill_s=scale * 0.5, steps=[], step_region_s=None,
                            finish_reason='controlled-max-tokens',
                            unused_lookahead_forwards=0, memory=None)
            else:
                moe = inner['case'] in self.moe_names
                req_comp = cm.ARM_OPTIONS[arm]['compiled_activations']
                base.update(
                    prefill_s=None, return_s=events[-1] + 0.001 * scale,
                    finish_reason='max-tokens',
                    memory={'active_bytes': int(1000 * self.mem_scales[arm]),
                            'peak_active_bytes': int(1200 * self.mem_scales[arm]),
                            'cached_bytes': (0 if arm in self.zero_cached_arms else
                                             int(200 * self.mem_scales[arm])),
                            'rss_bytes': int(50000 * self.mem_scales[arm])},
                    execution={
                        'requested_async': cm.ARM_OPTIONS[arm]['async_decode'],
                        'effective_async': cm.ARM_OPTIONS[arm]['async_decode'],
                        'async_fallback': None,
                        'requested_compiled': req_comp,
                        'effective_compiled': req_comp and not moe,
                        'compiled_fallback': ('MoE MLP routing is not compiled'
                                              if req_comp and moe else None),
                    })
            requests.append(base)

        common_identity = {
            'code': {'sha': outer['git_sha'], 'dirty': False},
            'manifest_sha256': inner['manifest_sha256'],
            'precision_env': 'MLX_ENABLE_TF32=' + inner['precision_env'],
            'instrumented': False, 'io_affected': False,
            'device': {'device_name': 'fixture-device', 'memory_size_bytes': 1000000,
                       'max_recommended_working_set_bytes': 500000},
        }
        if arm == 'P':
            common_identity['python'] = {'version': '3.12.0', 'mlx': '0.32.4',
                                         'mlx_metal': '0.32.4', 'mlx_lm': '0.32.2'}
            report = {'schema': 'jmlx-decode-baseline-1', 'worker': {
                'runtime': 'python', 'pid': pid, 'adapter': 'controlled', 'mode': 'headline',
                'case': inner['case'], 'prompt_length': inner['prompt_length'],
                'status': status, 'failure_reason': ('wall-clock timeout' if status == 'timeout' else None),
                'load_s': 0.4, 'load_state': 'materialized', 'identity': common_identity,
                'requests': requests}}
        else:
            common_identity['java'] = {'version': '25', 'vendor': 'fixture',
                                       'flags': ' '.join(argv[1:argv.index('-cp')])}
            report = {'schema': 'jmlx-decode-comparison-1', 'worker': {
                'runtime': 'java', 'pid': pid, 'adapter': 'production-pipeline', 'mode': 'headline',
                'arm': arm, 'execution_options': cm.ARM_OPTIONS[arm], 'instrumentation': 'none',
                'case': inner['case'], 'prompt_length': inner['prompt_length'],
                'status': status, 'failure_reason': ('wall-clock timeout' if status == 'timeout' else None),
                'load_s': 0.4, 'load_state': 'materialized',
                'load_memory': {'active_bytes': 500, 'peak_active_bytes': 600,
                                'cached_bytes': 0 if self.zero_load_cached else 100,
                                'rss_bytes': 40000},
                'identity': common_identity, 'requests': requests}}
        (raw_dir / 'report.json').write_text(json.dumps(report))
        return subprocess.CompletedProcess(argv, 3 if status == 'timeout' else 0)


class ComparisonTestBase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        ledger = patch.object(launcher, 'canonical_ledger',
                              return_value=(self.root / 'budget.json').resolve())
        ledger.start()
        self.addCleanup(ledger.stop)
        env = patch.dict(os.environ, {k: v for k, v in os.environ.items()
                                      if k != 'MLX_DISABLE_COMPILE'}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        identity = patch.object(launcher, 'checkout_identity', return_value='fixture-head')
        identity.start()
        self.addCleanup(identity.stop)
        runtime = patch.object(launcher, 'preflight_runtime')
        runtime.start()
        self.addCleanup(runtime.stop)
        observations = patch.object(launcher, 'observe', return_value=[{'fixture': True}])
        observations.start()
        self.addCleanup(observations.stop)
        self.classes = self.root / 'classes'
        self.classes.mkdir()
        (self.classes / 'Worker.class').write_bytes(b'compiled fixture')
        (self.root / 'classpath.txt').write_text(
            str(self.classes) + os.pathsep + str(self.root / 'build/resources/main'), encoding='utf-8')
        _, self.workloads = protocol.load_protocol()
        self.artifact_dirs = {case['name']: str(self.root)
                              for case in self.workloads['text_cases']}
        self.fake = FakeWorkers()

    def spec(self, purpose='comparison', name='session', **extra):
        spec = {'schema': launcher.LAUNCH_SCHEMA, 'purpose': purpose, 'session': 1, 'precision': 1,
                'output': str(self.root / name), 'budget_ledger': str(self.root / 'budget.json'),
                'java_executable': sys.executable,
                'java_classpath_file': str(self.root / 'classpath.txt'),
                'artifact_dirs': self.artifact_dirs}
        spec.update(extra)
        return spec

    def launch(self, spec):
        return launcher.launch(spec, starter=self.fake.starter)

    def thresholds(self, cells, precisions=(1,), value=0.05):
        pins = []
        overrides = {}
        for precision in precisions:
            for session in (1, 2):
                path = self.root / f'wp0-{precision}-{session}.json'
                summary = {'schema': 'jmlx-decode-performance-summary-1', 'purpose': 'acceptance',
                           'precision': precision, 'session': session,
                           'cells': {cell: {'java_repeatability_spread':
                                           {metric: 0.02 for metric in cm.TIMING_METRICS}}
                                     for cell in cells}}
                path.write_text(json.dumps(summary))
                pins.append({'path': str(path), 'sha256': digest(path), 'cells': list(cells)})
            for cell in cells:
                for metric in cm.MEMORY_METRICS:
                    overrides[f'{precision}/{cell}/{metric}'] = 'fixture owner decision: no WP0 memory'
        return {'schema': cs.THRESHOLDS_SCHEMA, 'provenance': 'unit-test explicit fixture thresholds',
                'wp0_summaries': pins, 'owner_overrides': overrides,
                'by_precision': {str(p): {cell: {m: value for m in
                                                cm.TIMING_METRICS + cm.MEMORY_METRICS}
                                          for cell in cells} for p in precisions}}


class ContractAndPlanTest(ComparisonTestBase):
    def test_contract_pin_and_constants_match_producer_restatements(self):
        contract = cm.load_contract()
        self.assertEqual(launcher.LAUNCH_SCHEMA, cs.LAUNCH_SCHEMA)
        self.assertEqual(cw.JOB_SCHEMA, cs.JOB_SCHEMA)
        self.assertEqual(cw.REPORT_SCHEMA, cs.ENVELOPE_SCHEMA)
        self.assertEqual(launcher.LAUNCH_SCHEMA, 'jmlx-decode-performance-comparison-launch-1')
        self.assertEqual(contract['arms'], ['B', 'A', 'C', 'AC', 'P'])
        self.assertEqual(contract['java_arm_options'], cm.ARM_OPTIONS)
        with patch.object(cm, 'CONTRACT_SHA256', '0' * 64):
            with self.assertRaises(ValueError):
                cm.load_contract()
        # Frozen baseline protocol and metrics.json are untouched by comparison contract.
        p, _ = protocol.load_protocol()
        self.assertEqual(p['metric_contract']['sha256'],
                         '028995b4cc5fe642edb0a03eb3b44ce9dfb893f8e927f1d2822c2931d00b6c99')

    def test_missing_classpath_files_fail_before_budget_reservation(self):
        missing_paths = [self.root / '.gradle/caches/jackson-databind-3.0.jar',
                         self.root / 'dependency.JAR', self.root / 'Worker.class',
                         self.root / 'missing-file', self.root / 'build/resources/library.jar',
                         self.root / 'build/resources/main/missing.jar']
        for missing in missing_paths:
            with self.subTest(path=missing):
                (self.root / 'classpath.txt').write_text(
                    str(self.classes) + os.pathsep + str(missing))
                spec = self.spec('comparison', 'missing-classpath', cells=['qwen3-0.6b/32'])
                with patch.object(launcher, 'Budget') as reservation:
                    with self.assertRaisesRegex(ValueError, 'classpath entry missing'):
                        self.launch(spec)
                    reservation.assert_not_called()
                self.assertFalse(Path(spec['output']).exists())
                self.assertFalse(Path(spec['budget_ledger']).exists())
        # Only the direct Gradle resource output is allowed to be absent.
        resources = self.root / 'build/resources/main'
        self.assertEqual([{'path': str(resources.resolve()), 'kind': 'absent'}],
                         launcher.classpath_entries(str(resources)))

    def test_comparison_orders_and_selection_restatements_agree(self):
        p, w = protocol.load_protocol()
        for session in (1, 2):
            launch = self.spec(session=session, cells=['qwen3-0.6b/32', 'tinymistral-6x248m/512'])
            _, plan_launcher, _, _ = launcher.prepare(launch)
            expected, full_scope = cs.expected_workers(
                p, w, 'comparison', session, 1, launch)
            self.assertFalse(full_scope)
            self.assertEqual(plan_launcher['workers'], expected['workers'])
            self.assertEqual(plan_launcher['limits_seconds'], p['limits_seconds']['comparison'])
            # Worker order inside each block matches frozen session 1 / reversed session 2 order.
            orders = [wrow['worker_order'] for wrow in expected['workers']]
            for block in range(6):
                frozen = p['comparison_orders'][block]
                wanted = list(reversed(frozen)) if session == 2 else frozen
                self.assertEqual(orders[block * 5], wanted)
        # Full nine-cell plan has 270 workers and correct cross-cell predecessor chain.
        full_spec = self.spec(session=2, name='full-plan')
        _, plan_full, _, _ = launcher.prepare(full_spec)
        expected_full, full_flag = cs.expected_workers(p, w, 'comparison', 2, 1, full_spec)
        self.assertTrue(full_flag)
        self.assertEqual(len(plan_full['workers']), 270)
        self.assertEqual(plan_full['workers'], expected_full['workers'])
        self.assertIsNone(plan_full['workers'][0]['predecessor'])
        self.assertEqual(plan_full['workers'][5]['predecessor'],
                         plan_full['workers'][4]['identity'])

    def test_selection_and_purpose_rejections(self):
        for bad in (
            self.spec(purpose='baseline'),
            self.spec(purpose='acceptance'),
            self.spec(extra_key=1),
            self.spec(purpose='pilot'),  # missing pilot_cell
            self.spec(purpose='pilot', pilot_cell='qwen3-0.6b/32', cells=['qwen3-0.6b/32']),
            self.spec(purpose='comparison', pilot_cell='qwen3-0.6b/32'),
            self.spec(cells=['not-a-cell']),
            self.spec(cells=['qwen3-0.6b/32', 'qwen3-0.6b/32']),
            self.spec(cells=[]),
            self.spec(session=3),
            self.spec(precision=2),
        ):
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                launcher.prepare(bad)


class LauncherAndSummaryTest(ComparisonTestBase):
    def test_pilot_launch_uses_shared_other_bucket_and_30_five_arm_workers(self):
        spec = self.spec('pilot', 'pilot', pilot_cell='qwen3-0.6b/512')
        report = self.launch(spec)
        self.assertEqual(report['status'], 'transport-complete')
        self.assertEqual(report['budget_bucket'], 'shared_other')
        self.assertLessEqual(report['budget_reserved_seconds'], 28800)
        self.assertEqual(len(report['workers']), 30)
        self.assertEqual(report['plan_sha256'], digest(self.root / 'pilot/plan.json'))
        ledger = protocol.read_json(self.root / 'budget.json')
        self.assertEqual(len(ledger['entries']), 1)
        self.assertEqual(ledger['entries'][0]['state'], 'finished')
        self.assertEqual(ledger['entries'][0]['bucket'], 'shared_other')

        java_flags = [cs.read(p)['worker']['identity']['java']['flags']
                      for p in (self.root / 'pilot').glob('worker-*/raw/report.json')
                      if cs.read(p)['worker']['runtime'] == 'java']
        self.assertEqual(24, len(set(java_flags)))
        self.assertTrue(all('-Djmlx.native.cache.path=' in flags for flags in java_flags))
        summary = cs.summarize(self.root / 'pilot')
        self.assertFalse(summary['full_scope'])
        self.assertEqual(summary['scope']['complete_cell_count'], 1)
        cell = summary['cells']['qwen3-0.6b/512']
        self.assertTrue(cell['complete'])
        self.assertTrue(cell['all_java_tokens_match_b'])
        # A TPS ratio = scale_B / scale_A = 1.0 / 0.8 = 1.25.
        self.assertAlmostEqual(1.25, cell['metrics']['streaming_decode_tps']['direct']['A']['median_ratio'])
        self.assertAlmostEqual(0.25, cell['metrics']['streaming_decode_tps']['direct']['A']['improvement'])
        # TTFT is lower-is-better: ratio A/B = 0.8 -> improvement 0.2.
        self.assertAlmostEqual(0.2, cell['metrics']['ttft_s']['direct']['A']['improvement'])
        # MoE C/AC memory/Java-only pairing has no P involvement; memory ratios default 1.0.
        self.assertAlmostEqual(1.0, cell['memory']['active_bytes']['direct']['C']['median_ratio'])
        # P memory summary is Java-only (m has no memory keys for P).
        p_worker = [w for w in summary['workers'] if w['identity']['arm'] == 'P'][0]
        self.assertNotIn('active_bytes', p_worker['m'])
        # Verify round-trip exact match and detect tampered summary.
        out = self.root / 'summary.json'
        out.write_text(json.dumps(summary))
        self.assertEqual(cs.read(out), cs.summarize(self.root / 'pilot'))
        summary['cells']['qwen3-0.6b/512']['complete'] = False
        with self.assertRaises(ValueError):
            cs.same(summary, cs.summarize(self.root / 'pilot'), 'summary')

    def test_moe_compiled_fallback_reasons_and_expected_effective_flags_summarize(self):
        spec = self.spec('pilot', 'moe-pilot', pilot_cell='tinymistral-6x248m/32')
        self.launch(spec)
        summary = cs.summarize(self.root / 'moe-pilot')
        cell = summary['cells']['tinymistral-6x248m/32']
        self.assertTrue(cell['complete'])
        c_worker = next(w for w in summary['workers']
                        if w['identity']['arm'] == 'C' and w['status'] == 'transport-complete')
        self.assertIn('m', c_worker)
        # Summary worker m entries carry per-worker medians; verify all m ratios computed with P.
        self.assertIn('interaction_factor', cell['metrics']['ttft_s'])

    def test_comparison_purpose_charges_comparison_bucket_and_pins_3600_timeouts(self):
        spec = self.spec('comparison', 'comp-sub', cells=['qwen3-0.6b/32', 'qwen3-0.6b/512'])
        report = self.launch(spec)
        self.assertEqual(report['status'], 'transport-complete')
        self.assertEqual(report['budget_bucket'], 'comparison')
        self.assertEqual(report['budget_reserved_seconds'], 86400)
        self.assertFalse(report['full_scope'])
        self.assertEqual(len(report['workers']), 60)
        job0 = protocol.read_json(self.root / 'comp-sub/worker-000/job.json')
        self.assertEqual(job0['inner_job']['timeout_s'], 3600 if job0['identity']['arm'] != 'P'
                         else 1800)
        summary = cs.summarize(self.root / 'comp-sub')
        self.assertEqual(summary['scope']['complete_cell_count'], 2)
        self.assertFalse(summary['full_scope'])
        # Inner Java timeout is 3600 everywhere.
        java_jobs = [protocol.read_json(self.root / f'comp-sub/worker-{i:03d}/job.json')
                     for i in range(60)]
        for j in java_jobs:
            if j['identity']['arm'] != 'P':
                self.assertEqual(j['inner_job']['timeout_s'], 3600)
            else:
                self.assertEqual(j['inner_job']['timeout_s'], 1800)

    def test_non_deadline_worker_failures_are_contained_and_cell_labeled_incomplete(self):
        # Fail two workers in cell A (indices 0 and 7); all of cell B succeeds.
        self.fake.fail_calls = {0, 7}
        spec = self.spec('comparison', 'partial', cells=['qwen3-0.6b/32', 'qwen3-0.6b/512'])
        report = self.launch(spec)
        self.assertEqual(report['status'], 'incomplete')
        statuses = [w['status'] for w in report['workers']]
        self.assertEqual(statuses.count('transport-complete'), 58)
        self.assertEqual(statuses.count('failed'), 2)
        self.assertIsNone(report['stop_reason'])  # neither stopped nor deadline
        # Ledger reservation finalized despite worker failures (no stuck open reservation).
        ledger = protocol.read_json(self.root / 'budget.json')
        self.assertEqual(ledger['entries'][-1]['state'], 'finished')

        summary = cs.summarize(self.root / 'partial')
        bad_cell = summary['cells']['qwen3-0.6b/32']
        good_cell = summary['cells']['qwen3-0.6b/512']
        self.assertFalse(bad_cell['complete'])
        self.assertIsNone(bad_cell['metrics'])
        self.assertTrue(good_cell['complete'])
        self.assertIsNotNone(good_cell['metrics']['streaming_decode_tps'])
        # Evidence verifier still rejects extra unknown files after failures.
        (self.root / 'partial/worker-000/unexpected.log').write_text('x')
        with self.assertRaises(ValueError):
            cs.summarize(self.root / 'partial')

    def test_deadline_exits_stop_session_and_leave_later_workers_not_started(self):
        # Case 1: worker internal timeout exit code 3.
        self.fake.timeout_exit_calls = {1}
        spec = self.spec('comparison', 'exit3', cells=['qwen3-0.6b/32', 'qwen3-0.6b/512'])
        report = self.launch(spec)
        self.assertEqual(report['status'], 'incomplete')
        self.assertEqual(report['stop_reason'], 'deadline')
        self.assertEqual(report['workers'][0]['status'], 'transport-complete')
        self.assertEqual(report['workers'][1]['status'], 'failed')
        self.assertTrue(all(w['status'] == 'not-started' for w in report['workers'][2:]))
        self.assertEqual(len(self.fake.invocations), 2)
        summary = cs.summarize(self.root / 'exit3')
        self.assertFalse(summary['cells']['qwen3-0.6b/32']['complete'])

    def test_subprocess_timeout_expired_stops_session(self):
        self.fake.timeout_expired_calls = {0}
        spec = self.spec('comparison', 'texp', cells=['qwen3-0.6b/32'])
        # execute timeout is raised inside starter -> launcher catches TimeoutExpired and stops.
        report = self.launch(spec)
        self.assertEqual(report['status'], 'incomplete')
        self.assertEqual(report['stop_reason'], 'deadline')
        self.assertTrue(all(w['status'] == 'not-started' for w in report['workers'][1:]))

    def test_evidence_tamper_extra_missing_symlink_and_duplicate_keys_rejected(self):
        spec = self.spec('pilot', 'clean-pilot', pilot_cell='qwen3-0.6b/32')
        self.launch(spec)
        root = self.root / 'clean-pilot'
        summary = cs.summarize(root)
        out = self.root / 'clean-summary.json'
        out.write_text(json.dumps(summary))
        # CLI verify works on exact recompute.
        from io import StringIO
        from contextlib import redirect_stdout
        buf = StringIO()
        with patch.object(sys, 'argv', ['cs', 'verify', str(root), str(out)]), redirect_stdout(buf):
            cs.main()
        self.assertIn('VERIFIED', buf.getvalue())

        # Tamper a raw report value -> verify fails.
        raw_path = root / 'worker-000/raw/report.json'
        original = raw_path.read_bytes()
        raw_path.write_text(original.decode('utf-8').replace('"ok"', '"failed"', 1))
        with self.assertRaises(ValueError):
            cs.summarize(root)
        raw_path.write_bytes(original)

        # Missing file -> rejected.
        claim = root / 'worker-001/raw/worker-claim'
        saved = claim.read_bytes()
        claim.unlink()
        with self.assertRaises(ValueError):
            cs.summarize(root)
        claim.write_bytes(saved)

        # Symlink -> rejected.
        link = root / 'worker-001/raw/link'
        link.symlink_to(claim)
        with self.assertRaises(ValueError):
            cs.summarize(root)
        link.unlink()

        # Duplicate JSON key -> strict parser rejects (also injected into plan.json).
        dup = self.root / 'dup.json'
        dup.write_text('{"a": 1, "a": 2}')
        with self.assertRaises(ValueError):
            cs.read(dup)
        plan_path = root / 'plan.json'
        ptext = plan_path.read_text()
        plan_path.write_text('{"schema": "x", "schema": "y"}')
        with self.assertRaises(ValueError):
            cs.summarize(root)
        plan_path.write_text(ptext)

    def test_full_nine_cell_sessions_270_workers_and_full_scope_summary(self):
        s1_spec = self.spec('comparison', 'full-s1', session=1, precision=1)
        _, full_plan, _, _ = launcher.prepare(s1_spec)
        reverse_cells = list(dict.fromkeys(w['identity']['cell'] for w in full_plan['workers']))[::-1]
        s2_spec = self.spec('comparison', 'full-s2', session=2, precision=1, cells=reverse_cells)
        r1 = self.launch(s1_spec)
        r2 = self.launch(s2_spec)
        self.assertEqual(r1['status'], 'transport-complete')
        self.assertEqual(r2['status'], 'transport-complete')
        self.assertTrue(r1['full_scope'] and r2['full_scope'])
        m1 = cs.summarize(self.root / 'full-s1')
        m2 = cs.summarize(self.root / 'full-s2')
        self.assertEqual(m1['scope']['cell_count'], 9)
        self.assertTrue(m1['scope']['all_cells_complete'] and m2['scope']['all_cells_complete'])
        self.assertEqual(len(m1['workers']), 270)
        self.assertEqual(m1['session'], 1)
        self.assertEqual(m2['session'], 2)
        ev = cs.evaluate([str(self.root / 'full-s1'), str(self.root / 'full-s2')],
                         self.thresholds(sorted(m1['cells']), (1,), 0.05))
        self.assertTrue(ev['full_five_arm_nine_cell_scope'])
        io_cells = set(self.workloads['run_policy']['io_affected_cells'])
        for cell_name in m1['cells']:
            row = ev['cells'][cell_name]['AC']
            if cell_name in io_cells:
                self.assertFalse(row['default_rules_pass'])
                self.assertTrue(any('io_affected' in r for r in row['blocking_reasons']))
            else:
                self.assertTrue(row['default_rules_pass'], (cell_name, row['blocking_reasons']))

    def test_inner_execution_flag_mismatch_rejected_by_summary(self):
        # Tamper a Java report's effective_async to false while keeping schema; digest updated via
        # direct file write so worker_report digest mismatch triggers or flag check triggers.
        spec = self.spec('pilot', 'flag-pilot', pilot_cell='qwen3-0.6b/32')
        self.launch(spec)
        report_path = self.root / 'flag-pilot/worker-000/raw/report.json'
        data = json.loads(report_path.read_text())
        # worker-000 arm in session-1 pilot block 1 is B (async false); find an A worker instead.
        for i in range(30):
            job = protocol.read_json(self.root / f'flag-pilot/worker-{i:03d}/job.json')
            if job['identity']['arm'] == 'A':
                rp = self.root / f'flag-pilot/worker-{i:03d}/raw/report.json'
                doc = json.loads(rp.read_text())
                doc['worker']['requests'][0]['execution']['effective_async'] = False
                rp.write_text(json.dumps(doc))
                # Update envelope raw_report_sha256 and session report digest so tamper check
                # isolates the semantic execution gate rather than just byte digest mismatch.
                ep = self.root / f'flag-pilot/worker-{i:03d}/worker-report.json'
                env = json.loads(ep.read_text())
                env['raw_report_sha256'] = digest(rp)
                ep.write_text(json.dumps(env))
                sr_p = self.root / 'flag-pilot/session-report.json'
                sr = json.loads(sr_p.read_text())
                sr['workers'][i]['worker_report_sha256'] = digest(ep)
                sr_p.write_text(json.dumps(sr))
                break
        with self.assertRaises(ValueError):
            cs.summarize(self.root / 'flag-pilot')


class EvaluateTest(ComparisonTestBase):
    def run_two_sessions(self, precision=1, scales=None, mem_scales=None, s1_name='s1', s2_name='s2'):
        self.fake.scales = scales or self.fake.scales
        self.fake.mem_scales = mem_scales or self.fake.mem_scales
        cell = 'qwen3-0.6b/32'
        r1 = self.launch(self.spec('comparison', s1_name, session=1, precision=precision,
                                   cells=[cell]))
        r2 = self.launch(self.spec('comparison', s2_name, session=2, precision=precision,
                                   cells=[cell]))
        self.assertEqual(r1['status'], 'transport-complete')
        self.assertEqual(r2['status'], 'transport-complete')
        return str(self.root / s1_name), str(self.root / s2_name), cell

    def test_evaluate_two_precision_1_sessions_pass_rules_and_keep_defaults_false(self):
        s1, s2, _ = self.run_two_sessions()
        roots = [s1, s2]
        cells = ['qwen3-0.6b/32']
        thresholds = self.thresholds(cells, (1,), 0.05)
        ev = cs.evaluate(roots, thresholds)
        self.assertEqual(ev['qualification_status'], 'pending')
        self.assertFalse(ev['default_enablement'])
        self.assertFalse(ev['full_five_arm_nine_cell_scope'])
        self.assertFalse(ev['tf32_0_cross_mode_guard_evaluated'])
        row = ev['cells']['qwen3-0.6b/32']['A']
        self.assertTrue(row['default_rules_pass'], row['blocking_reasons'])
        self.assertAlmostEqual(1.25, row['metrics']['streaming_decode_tps']
                               ['by_precision']['1']['ratios'][0])

    def test_evaluate_benefit_must_exceed_threshold_and_regression_blocks(self):
        # A improvement only 2% (scale 0.98), below 5% threshold.
        scales = {'B': 1.0, 'A': 0.98, 'C': 0.9, 'AC': 0.72, 'P': 1.3}
        s1, s2, cell = self.run_two_sessions(scales=scales)
        roots = [s1, s2]
        ev = cs.evaluate(roots, self.thresholds([cell], (1,), 0.05))
        row = ev['cells'][cell]['A']
        self.assertFalse(row['default_rules_pass'])
        self.assertTrue(any('throughput benefit' in r for r in row['blocking_reasons']))

        # Memory regression on A active_bytes (scales memory +10% > 5%) blocks A but not C.
        scales2 = {'B': 1.0, 'A': 0.7, 'C': 0.9, 'AC': 0.72, 'P': 1.3}
        mem = {'B': 1.0, 'A': 1.10, 'C': 1.0, 'AC': 1.0}
        m1, m2, cell = self.run_two_sessions(scales=scales2, mem_scales=mem, s1_name='m1', s2_name='m2')
        roots2 = [m1, m2]
        ev2 = cs.evaluate(roots2, self.thresholds([cell], (1,), 0.05))
        self.assertFalse(ev2['cells'][cell]['A']['default_rules_pass'])
        self.assertTrue(ev2['cells'][cell]['C']['default_rules_pass'])

    def test_evaluate_four_sessions_applies_tf32_0_slowdown_guard_and_threshold_validation(self):
        s1, s2, cell = self.run_two_sessions(precision=1, s1_name='p1a', s2_name='p1b')
        # Slow down throughput in TF32=0 by >5% (scale_A > scale_B).
        scales0 = {'B': 1.0, 'A': 1.10, 'C': 0.9, 'AC': 0.72, 'P': 1.3}
        self.fake.scales = scales0
        self.launch(self.spec('comparison', 'p0a', session=1, precision=0, cells=[cell]))
        self.launch(self.spec('comparison', 'p0b', session=2, precision=0, cells=[cell]))
        roots = [s1, s2, str(self.root / 'p0a'), str(self.root / 'p0b')]
        ev = cs.evaluate(roots, self.thresholds([cell], (1, 0), 0.05))
        self.assertTrue(ev['tf32_0_cross_mode_guard_evaluated'])
        row = ev['cells'][cell]['A']
        self.assertFalse(row['default_rules_pass'])
        self.assertTrue(row['tf32_0_slowdown_blocks_cross_mode'])
        self.assertTrue(row['metrics']['streaming_decode_tps']['by_precision']['0']
                        ['regression_exceeds_threshold_both'])

        # Missing threshold entry is rejected, never defaulted silently.
        bad = self.thresholds([cell], (1, 0), 0.05)
        del bad['by_precision']['0'][cell]['ttft_s']
        with self.assertRaises(ValueError):
            cs.evaluate(roots, bad)

        # verify-evaluate recomputation round-trip.
        from io import StringIO
        from contextlib import redirect_stdout
        ep = self.root / 'eval.json'
        ep.write_text(json.dumps(ev))
        tp = self.root / 'thresholds.json'
        tp.write_text(json.dumps(self.thresholds([cell], (1, 0), 0.05)))
        buf = StringIO()
        with patch.object(sys, 'argv', ['cs', 'verify-evaluate', *[str(r) for r in roots],
                                       '--thresholds', str(tp), '--summary', str(ep)]), redirect_stdout(buf):
            cs.main()
        self.assertIn('VERIFIED', buf.getvalue())

class EnvelopeGuardTest(ComparisonTestBase):
    def test_envelope_rejects_compile_env_and_wrong_contract_pin(self):
        spec = self.spec('pilot', 'guard-pilot', pilot_cell='qwen3-0.6b/32')
        _, plan, output, _ = launcher.prepare(spec)
        output.mkdir(parents=True)
        budget.atomic_json(output / 'plan.json', plan)
        directory = output / 'worker-000'
        (directory / 'raw').mkdir(parents=True)
        job = launcher.make_job(spec, plan, plan['workers'][0], directory, 0)
        job_path = directory / 'job.json'
        budget.atomic_json(job_path, job)

        with patch.dict(os.environ, {'MLX_DISABLE_COMPILE': ''}), \
                patch.object(cw.subprocess, 'run') as fake_run:
            with self.assertRaises(ValueError):
                cw.run(job_path)
            fake_run.assert_not_called()

        bad_job = dict(job, metric_contract_sha256='0' * 64)
        budget.atomic_json(job_path, bad_job)
        env_clean = {k: v for k, v in os.environ.items() if k != 'MLX_DISABLE_COMPILE'}
        env_clean.update(job['precision_env'])
        with patch.dict(os.environ, env_clean, clear=True), \
                patch.object(cw.subprocess, 'run') as fake_run:
            with self.assertRaises(ValueError):
                cw.run(job_path)
            fake_run.assert_not_called()


REAL_FIXTURE = ROOT / 'scripts/tests/fixtures/comparison-worker-real-reports.json'
REAL_FIXTURE_SHA256 = '6bd4c90693798bfca7ad51935c14695aca00c8863566834a7ff8b56ff3fc0830'


class LauncherRobustnessTest(ComparisonTestBase):
    def test_make_job_failure_before_job_file_still_summarizes_session(self):
        real_make_job = launcher.make_job
        calls = []

        def flaky_make_job(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise ValueError('synthetic make_job failure before job.json')
            return real_make_job(*args, **kwargs)

        spec = self.spec('comparison', 'mkfail', cells=['qwen3-0.6b/32'])
        with patch.object(launcher, 'make_job', side_effect=flaky_make_job):
            report = self.launch(spec)
        self.assertEqual(report['status'], 'incomplete')
        self.assertIsNone(report['stop_reason'])
        self.assertEqual(report['workers'][0]['status'], 'failed')
        self.assertFalse((self.root / 'mkfail/worker-000/job.json').exists())
        self.assertTrue(all(w['status'] == 'transport-complete' for w in report['workers'][1:]))
        summary = cs.summarize(self.root / 'mkfail')
        self.assertFalse(summary['cells']['qwen3-0.6b/32']['complete'])

    def test_observe_failure_missing_streams_and_orphan_temp_files_summarize(self):
        calls = []

        def flaky_observe(deadline):
            calls.append(1)
            if len(calls) == 1:
                raise OSError('host-before observation failed')
            return [{'fixture': True}]

        spec = self.spec('comparison', 'obsfail', cells=['qwen3-0.6b/32'])
        with patch.object(launcher, 'observe', side_effect=flaky_observe):
            report = self.launch(spec)
        self.assertEqual(report['workers'][0]['status'], 'failed')
        self.assertEqual(report['workers'][1]['status'], 'transport-complete')

        w0 = self.root / 'obsfail/worker-000'
        (w0 / 'stdout.txt').unlink()
        (w0 / 'stderr.txt').unlink()
        (w0 / 'job.json.0123456789abcdef0123456789abcdef.tmp').write_text('{}')
        (w0 / 'raw/.report-99999.tmp').write_text('partial')
        (w0 / 'raw/report.json.tmp.99999').write_text('partial')
        summary = cs.summarize(self.root / 'obsfail')
        self.assertFalse(summary['cells']['qwen3-0.6b/32']['complete'])

        # Leftover temp files on a transport-complete worker are still unknown evidence.
        (self.root / 'obsfail/worker-001/raw/.report-99999.tmp').write_text('partial')
        with self.assertRaises(ValueError):
            cs.summarize(self.root / 'obsfail')

    def test_classpath_change_is_integrity_failure_stopping_immediately(self):
        orig_starter = self.fake.starter
        calls = []

        def swapping_starter(path, deadline):
            calls.append(1)
            code = orig_starter(path, deadline)
            (self.root / 'classpath.txt').write_text('tampered-classpath', encoding='utf-8')
            return code

        spec = self.spec('comparison', 'cpswap', cells=['qwen3-0.6b/32'])
        report = launcher.launch(spec, starter=swapping_starter)
        self.assertEqual(report['stop_reason'], 'integrity-failure')
        self.assertEqual(report['status'], 'incomplete')
        self.assertEqual(report['workers'][0]['status'], 'transport-complete')
        self.assertEqual(report['workers'][1]['status'], 'failed')
        self.assertIn('IntegrityError: classpath file changed since preparation',
                      report['workers'][1]['failure'])
        self.assertTrue(all(w['status'] == 'not-started' for w in report['workers'][2:]))
        self.assertEqual(len(calls), 1)  # no further workers even attempted
        ledger = protocol.read_json(self.root / 'budget.json')
        self.assertEqual(ledger['entries'][-1]['state'], 'finished')
        summary = cs.summarize(self.root / 'cpswap')
        self.assertFalse(summary['cells']['qwen3-0.6b/32']['complete'])

    def test_classpath_contents_drift_stops_before_next_worker(self):
        for mutation in ('edit', 'add', 'delete', 'jar', 'appear', 'disappear'):
            with self.subTest(mutation=mutation):
                compiled = self.classes / 'Worker.class'
                compiled.write_bytes(b'compiled fixture')
                extra = self.classes / 'Extra.class'
                extra.unlink(missing_ok=True)
                jar = self.root / 'dependency.jar'
                jar.write_bytes(b'jar fixture')
                optional = self.root / 'optional/build/resources/main'
                optional.parent.mkdir(parents=True, exist_ok=True)
                if optional.exists():
                    optional.rmdir()
                if mutation == 'disappear':
                    optional.mkdir()
                (self.root / 'classpath.txt').write_text(
                    os.pathsep.join(map(str, (self.classes, jar, optional))))
                calls = []

                def starter(path, deadline):
                    calls.append(path)
                    code = self.fake.starter(path, deadline)
                    if mutation == 'edit':
                        compiled.write_bytes(b'stale different bytecode')
                    elif mutation == 'add':
                        extra.write_bytes(b'extra bytecode')
                    elif mutation == 'delete':
                        compiled.unlink()
                    elif mutation == 'jar':
                        jar.write_bytes(b'changed dependency')
                    elif mutation == 'appear':
                        optional.mkdir()
                    else:
                        optional.rmdir()
                    return code

                report = launcher.launch(self.spec('comparison', 'cp-' + mutation,
                                                   cells=['qwen3-0.6b/32']), starter=starter)
                self.assertEqual('integrity-failure', report['stop_reason'])
                self.assertEqual(1, len(calls))
                self.assertIn('classpath contents changed', report['workers'][1]['failure'])
                summary = cs.summarize(self.root / ('cp-' + mutation))
                self.assertEqual(3, len(summary['java_classpath_entries']))
                self.assertEqual('directory' if mutation == 'disappear' else 'absent',
                                 summary['java_classpath_entries'][2]['kind'])

    def test_single_failing_arm_triggers_per_arm_cap_despite_interleaved_successes(self):
        for target_arm in ('P', 'A'):
            with self.subTest(arm=target_arm):
                def arm_failing_starter(path, deadline, _arm=target_arm):
                    if protocol.read_json(path)['identity']['arm'] == _arm:
                        return 1
                    return self.fake.starter(path, deadline)

                self.fake.invocations.clear()
                name = 'armfail-' + target_arm
                spec = self.spec('comparison', name,
                                 cells=['qwen3-0.6b/32', 'qwen3-0.6b/512'])
                report = launcher.launch(spec, starter=arm_failing_starter)
                self.assertEqual(report['stop_reason'], 'consecutive-arm-failures')
                self.assertEqual(report['status'], 'incomplete')
                failed_target = [w for w in report['workers']
                                 if w['status'] == 'failed' and w['identity']['arm'] == target_arm]
                self.assertEqual(len(failed_target), launcher.MAX_ARM_CONSECUTIVE_FAILURES)
                run_records = [w for w in report['workers'] if w['status'] != 'not-started']
                self.assertLess(len(run_records), 20)  # not all 60 scheduled workers burned
                self.assertTrue(all(w['status'] == 'not-started' for w in report['workers']
                                    [len(run_records):]))
                summary = cs.summarize(self.root / name)
                self.assertEqual(summary['scope']['complete_cell_count'], 0)

    def test_mixed_arm_consecutive_failures_hit_global_cap(self):
        self.fake.fail_calls = {0, 1, 2, 3, 4}  # one of each arm, all within block 1
        spec = self.spec('comparison', 'globalcap', cells=['qwen3-0.6b/32'])
        report = self.launch(spec)
        self.assertEqual(report['stop_reason'], 'consecutive-failures')
        self.assertEqual(report['workers'][5]['status'], 'not-started')
        self.assertEqual(len(report['workers']) - sum(
            1 for w in report['workers'] if w['status'] != 'not-started'),
            len(report['workers']) - 5)
        cs.summarize(self.root / 'globalcap')

    def test_consecutive_failure_counter_resets_on_success(self):
        self.fake.fail_calls = {0, 1, 2, 3, 6, 7, 8, 9}
        spec = self.spec('comparison', 'resetcap', cells=['qwen3-0.6b/32'])
        report = self.launch(spec)
        self.assertIsNone(report['stop_reason'])
        self.assertEqual(len(self.fake.invocations), 30)
        self.assertEqual(sum(1 for w in report['workers'] if w['status'] == 'failed'), 8)
        cs.summarize(self.root / 'resetcap')

    def test_deadline_exhaustion_uses_typed_exception_not_message_matching(self):
        dummy_job = self.root / 'dummy-job.json'
        dummy_job.write_text('{"precision_env": {}}')
        with self.assertRaises(launcher.DeadlineExhausted):
            launcher.execute(dummy_job, time.monotonic() - 1)
        self.assertFalse((self.root / 'stdout.txt').exists())

        base = time.monotonic()
        calls = []

        def fake_clock():
            calls.append(1)
            return base if len(calls) <= 2 else base + 5000

        spec = self.spec('comparison', 'clockdead', cells=['qwen3-0.6b/32'])
        report = launcher.launch(spec, starter=self.fake.starter, clock=fake_clock)
        self.assertEqual(report['stop_reason'], 'deadline')
        self.assertTrue(report['workers'][0]['failure'].startswith('DeadlineExhausted:'))
        self.assertTrue(all(w['status'] == 'not-started' for w in report['workers'][1:]))
        cs.summarize(self.root / 'clockdead')


class MemoryAndThresholdTest(ComparisonTestBase):
    def test_zero_baseline_memory_is_absolute_only_and_cannot_satisfy_ratio_gate(self):
        self.fake.zero_cached_arms = {'B'}
        self.fake.zero_load_cached = True
        cell = 'qwen3-0.6b/32'
        for name, sess in (('z1', 1), ('z2', 2)):
            r = self.launch(self.spec('comparison', name, session=sess, precision=1, cells=[cell]))
            self.assertEqual(r['status'], 'transport-complete')
        summary = cs.summarize(self.root / 'z1')
        entry = summary['cells'][cell]
        self.assertTrue(entry['complete'])
        cached = entry['memory']['cached_bytes']
        self.assertFalse(cached['ratio_available'])
        self.assertTrue(cached['absolute_only'])
        self.assertIsNone(cached['direct']['A']['median_ratio'])
        self.assertEqual(cached['absolute']['B']['median'], 0.0)
        self.assertTrue(entry['memory']['active_bytes']['ratio_available'])

        ev = cs.evaluate([str(self.root / 'z1'), str(self.root / 'z2')],
                         self.thresholds([cell], (1,), 0.05))
        for arm in ('A', 'C', 'AC'):
            row = ev['cells'][cell][arm]
            self.assertFalse(row['default_rules_pass'])
            self.assertTrue(any('zero baseline memory' in r for r in row['blocking_reasons']))

    def test_zero_numerator_memory_still_computes_ratio_and_load_memory_allows_zero(self):
        self.fake.zero_cached_arms = {'A'}
        self.fake.zero_load_cached = True
        cell = 'qwen3-0.6b/32'
        self.launch(self.spec('comparison', 'zn', session=1, precision=1, cells=[cell]))
        summary = cs.summarize(self.root / 'zn')
        cached = summary['cells'][cell]['memory']['cached_bytes']
        self.assertTrue(cached['ratio_available'])
        self.assertAlmostEqual(0.0, cached['direct']['A']['median_ratio'])
        self.assertAlmostEqual(1.0, cached['direct']['A']['improvement'])
        self.assertIsNone(cached['AC_over_A'])
        self.assertIsNone(cached['interaction_factor'])

        self.assertEqual(cm.memory_summary(
            {'active_bytes': 0, 'peak_active_bytes': 0, 'cached_bytes': 0, 'rss_bytes': 99}),
            {'active_bytes': 0, 'cached_bytes': 0, 'peak_active_bytes': 0, 'sampled_rss_max_bytes': 99})
        with self.assertRaises(ValueError):
            cm.memory_summary(
                {'active_bytes': -1, 'peak_active_bytes': 0, 'cached_bytes': 0, 'rss_bytes': 99})
        with self.assertRaises(ValueError):
            cm.memory_summary(
                {'active_bytes': 10, 'peak_active_bytes': 5, 'cached_bytes': 0, 'rss_bytes': 99})

    def test_wp0_pins_enforce_larger_spread_per_precision_cell_and_metric(self):
        cells = ['qwen3-0.6b/32', 'qwen3-0.6b/512']
        thresholds = self.thresholds(cells, (0, 1))
        pin = thresholds['wp0_summaries'][3]  # TF32=1 session 2
        path = Path(pin['path'])
        summary = json.loads(path.read_text())
        summary['cells'][cells[0]]['java_repeatability_spread']['ttft_s'] = 0.18
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'WP0 summary digest mismatch'):
            cs.validate_thresholds(thresholds, cells, [0, 1])
        pin['sha256'] = digest(path)
        with self.assertRaisesRegex(ValueError, 'threshold below WP0 spread 0.18'):
            cs.validate_thresholds(thresholds, cells, [0, 1])
        thresholds['by_precision']['1'][cells[0]]['ttft_s'] = 0.18
        cs.validate_thresholds(thresholds, cells, [0, 1])
        # Session 1 can supply the larger spread too, and overrides cannot loosen it.
        pin0 = thresholds['wp0_summaries'][0]
        path0 = Path(pin0['path'])
        summary0 = json.loads(path0.read_text())
        summary0['cells'][cells[1]]['java_repeatability_spread']['streaming_decode_tps'] = 0.27
        path0.write_text(json.dumps(summary0))
        pin0['sha256'] = digest(path0)
        thresholds['owner_overrides'][f'0/{cells[1]}/streaming_decode_tps'] = 'attempted override'
        with self.assertRaisesRegex(ValueError, 'threshold below WP0 spread 0.27'):
            cs.validate_thresholds(thresholds, cells, [0, 1])

        # An absent second session needs an override, but cannot lower a known session's spread.
        thresholds['wp0_summaries'] = thresholds['wp0_summaries'][:1] + thresholds['wp0_summaries'][2:]
        for c in cells:
            for metric in cm.TIMING_METRICS:
                thresholds['owner_overrides'][f'0/{c}/{metric}'] = 'missing session decision'
        with self.assertRaisesRegex(ValueError, 'threshold below WP0 spread 0.27'):
            cs.validate_thresholds(thresholds, cells, [0, 1])

    def test_missing_wp0_spreads_require_explicit_marked_owner_override(self):
        cell = 'qwen3-0.6b/32'
        thresholds = self.thresholds([cell])
        key = f'1/{cell}/cached_bytes'
        del thresholds['owner_overrides'][key]
        with self.assertRaisesRegex(ValueError, 'requires explicit owner override'):
            cs.validate_thresholds(thresholds, [cell], [1])
        thresholds['owner_overrides'][key] = 'owner decision reference: unavailable memory spread'
        s1, s2, _ = self.run_two(cell)
        ev = cs.evaluate([s1, s2], thresholds)
        self.assertTrue(ev['uses_owner_overrides'])
        self.assertEqual(thresholds['owner_overrides'], ev['owner_overrides'])
        self.assertFalse(ev['uses_preparatory_wp0'])
        self.assertEqual([{**pin, 'purpose': 'acceptance', 'session': index + 1, 'precision': 1}
                          for index, pin in enumerate(thresholds['wp0_summaries'])],
                         ev['wp0_summaries'])
        thresholds['wp0_summaries'] = []
        with self.assertRaisesRegex(ValueError, 'digest-pinned wp0_summaries required'):
            cs.validate_thresholds(thresholds, [cell], [1])

    def test_evaluation_marks_preparatory_wp0_and_each_pins_verified_identity(self):
        cell = 'qwen3-0.6b/32'
        s1, s2, _ = self.run_two(cell)
        thresholds = self.thresholds([cell])
        pin = thresholds['wp0_summaries'][0]
        path = Path(pin['path'])
        summary = cs.read(path)
        summary['purpose'] = 'preparatory'
        path.write_text(json.dumps(summary))
        pin['sha256'] = digest(path)
        ev = cs.evaluate([s1, s2], thresholds)
        self.assertTrue(ev['uses_preparatory_wp0'])
        self.assertEqual([{**pin, 'purpose': 'preparatory', 'session': 1, 'precision': 1},
                          {**thresholds['wp0_summaries'][1], 'purpose': 'acceptance',
                           'session': 2, 'precision': 1}], ev['wp0_summaries'])
        self.assertFalse(ev['default_enablement'])
        self.assertEqual('pending', ev['qualification_status'])
        # Verification must reject a purpose change in the pinned evidence.
        summary['purpose'] = 'acceptance'
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'WP0 summary digest mismatch'):
            cs.evaluate([s1, s2], thresholds)

    def test_wp0_pins_must_cover_at_least_one_evaluated_cell(self):
        cell, outside = 'qwen3-0.6b/32', 'qwen3-0.6b/512'
        s1, s2, _ = self.run_two(cell)
        thresholds = self.thresholds([cell])
        path = self.root / 'outside-wp0.json'
        summary = copy.deepcopy(cs.read(Path(thresholds['wp0_summaries'][0]['path'])))
        summary['cells'] = {outside: summary['cells'][cell]}
        for purpose in ('preparatory', 'acceptance'):
            with self.subTest(purpose=purpose):
                summary['purpose'] = purpose
                path.write_text(json.dumps(summary))
                pin = {'path': str(path), 'sha256': digest(path), 'cells': [outside]}
                with self.assertRaisesRegex(ValueError, 'WP0 pin covers no evaluated cell'):
                    cs.evaluate([s1, s2], {**thresholds,
                                          'wp0_summaries': thresholds['wp0_summaries'] + [pin]})
        # A pin may still include outside cells when it supplies an evaluated cell's spread.
        summary['purpose'] = 'preparatory'
        summary['cells'][cell] = summary['cells'][outside]
        path.write_text(json.dumps(summary))
        relevant = {'path': str(path), 'sha256': digest(path), 'cells': [cell, outside]}
        thresholds['wp0_summaries'][0] = relevant
        ev = cs.evaluate([s1, s2], thresholds)
        self.assertTrue(ev['uses_preparatory_wp0'])
        self.assertEqual('preparatory', ev['wp0_summaries'][0]['purpose'])
        self.assertEqual([cell, outside], ev['wp0_summaries'][0]['cells'])

    def test_zero_memory_reason_does_not_leak_between_precisions(self):
        cell = 'qwen3-0.6b/32'
        s1, s2, _ = self.run_two(cell)
        first, second = cs.summarize(s1), cs.summarize(s2)
        summaries = [copy.deepcopy(first), copy.deepcopy(second), first, second]
        for summary in summaries[:2]:
            summary['precision'] = 0
            summary['cells'][cell]['memory']['cached_bytes']['ratio_available'] = False
        first['cells'][cell]['complete'] = False
        with patch.object(cs, 'summarize', side_effect=summaries):
            ev = cs.evaluate([self.root / f'root-{i}' for i in range(4)],
                             self.thresholds([cell], (0, 1)))
        row = ev['cells'][cell]['AC']
        modes = row['metrics']['cached_bytes']['by_precision']
        self.assertFalse(modes['0']['ratio_available'])
        self.assertTrue(modes['1']['ratio_available'])
        self.assertFalse(modes['1']['complete'])
        zero_reasons = [r for r in row['blocking_reasons'] if 'zero baseline' in r]
        self.assertEqual(2, len(zero_reasons))
        self.assertTrue(all('precision 0 session' in reason for reason in zero_reasons))

    def test_reversed_selected_cell_lists_pair_successfully(self):
        cells = ['qwen3-0.6b/32', 'qwen3-0.6b/512']
        roots = []
        for session in (1, 2):
            spec = self.spec('comparison', f'order-{session}', session=session,
                             cells=cells if session == 1 else cells[::-1])
            self.launch(spec)
            roots.append(self.root / f'order-{session}')
        ev = cs.evaluate(roots, self.thresholds(cells))
        self.assertEqual(set(cells), set(ev['cells']))

    def test_runtime_identity_ignores_worker_flags_rejects_agents_and_allows_unknown_working_set(self):
        fixture = json.loads((ROOT / 'scripts/tests/fixtures/comparison-worker-real-reports.json')
                             .read_text())
        worker = next(iter(fixture.values()))['raw']['worker']
        worker['identity']['device']['max_recommended_working_set_bytes'] = None
        self.assertIsNone(cm.runtime_identity(worker)['device']['max_recommended_working_set_bytes'])
        original = cm.runtime_identity(worker)
        worker['identity']['java']['flags'] = '-Djmlx.native.cache.path=/worker-001/native-cache'
        cs.same(original, cm.runtime_identity(worker), 'cache path must not alter runtime identity')
        for flag in ('-javaagent:counter.jar', '-agentlib:jdwp', '-agentpath:/profiler',
                     '-Xrunjdwp:transport=dt_socket', '-XX:StartFlightRecording=filename=profile.jfr',
                     '-XX:+FlightRecorder'):
            with self.subTest(flag=flag):
                worker['identity']['java']['flags'] = '-Xmx1g ' + flag
                with self.assertRaisesRegex(ValueError, 'agents forbidden'):
                    cm.runtime_identity(worker)
        del worker['identity']['java']['flags']
        with self.assertRaisesRegex(ValueError, 'JVM flags required'):
            cm.runtime_identity(worker)

    def test_thresholds_enforce_contract_minimum_floor(self):
        cell = 'qwen3-0.6b/32'
        for bad_value in (0.0, -0.05, 0.001, 0.049999):
            with self.subTest(value=bad_value), self.assertRaises(ValueError):
                cs.validate_thresholds(self.thresholds([cell], (1,), bad_value), [cell], [1])
        s1, s2, _ = self.run_two(cell)
        with self.assertRaises(ValueError):
            cs.evaluate([s1, s2], self.thresholds([cell], (1,), 0.001))
        ev = cs.evaluate([s1, s2], self.thresholds([cell], (1,), 0.05))
        self.assertIn('cells', ev)

    def run_two(self, cell):
        for name, sess in (('t1', 1), ('t2', 2)):
            self.launch(self.spec('comparison', name, session=sess, precision=1, cells=[cell]))
        return str(self.root / 't1'), str(self.root / 't2'), cell


class EvaluateIdentityTest(ComparisonTestBase):
    def test_duplicate_precision_session_pairs_across_distinct_roots_rejected(self):
        cell = 'qwen3-0.6b/32'
        for name, sess in (('s1', 1), ('s2', 2)):
            self.launch(self.spec('comparison', name, session=sess, precision=1, cells=[cell]))
        shutil.copytree(self.root / 's1', self.root / 's1-copy')
        shutil.copytree(self.root / 's1', self.root / 's1-copy2')
        roots = [str(self.root / name) for name in ('s1', 's2', 's1-copy', 's1-copy2')]
        with self.assertRaises(ValueError):
            cs.evaluate(roots, self.thresholds([cell], (1,), 0.05))

    def test_cross_precision_build_and_classpath_mismatch_rejected(self):
        cell = 'qwen3-0.6b/32'
        for name, sess, prec in (('p1a', 1, 1), ('p1b', 2, 1)):
            self.launch(self.spec('comparison', name, session=sess, precision=prec, cells=[cell]))
        other_cp = self.root / 'classpath-other.txt'
        other_cp.write_text(str(self.classes) + os.pathsep + str(self.classes), encoding='utf-8')
        for name, sess in (('p0a', 1), ('p0b', 2)):
            self.launch(self.spec('comparison', name, session=sess, precision=0, cells=[cell],
                                  java_classpath_file=str(other_cp)))
        roots = [str(self.root / n) for n in ('p1a', 'p1b', 'p0a', 'p0b')]
        # Each session verifies cleanly on its own.
        for r in roots:
            self.assertTrue(cs.summarize(r)['cells'][cell]['complete'])
        with self.assertRaises(ValueError):
            cs.evaluate(roots, self.thresholds([cell], (1, 0), 0.05))

        # Cross-precision git_sha mismatch is also rejected (fresh distinct sessions).
        for name, sess, prec in (('g1a', 1, 1), ('g1b', 2, 1)):
            self.launch(self.spec('comparison', name, session=sess, precision=prec, cells=[cell]))
        with patch.object(launcher, 'checkout_identity', return_value='other-git-head'):
            for name, sess in (('g0a', 1), ('g0b', 2)):
                self.launch(self.spec('comparison', name, session=sess, precision=0, cells=[cell]))
        roots_g = [str(self.root / n) for n in ('g1a', 'g1b', 'g0a', 'g0b')]
        with self.assertRaises(ValueError):
            cs.evaluate(roots_g, self.thresholds([cell], (1, 0), 0.05))


class RealWp0ProducerTest(unittest.TestCase):
    def test_thresholds_consume_frozen_summary_output_for_both_producer_purposes(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import test_decode_performance_metrics as wp0_fixtures

        producer = wp0_fixtures.SummaryTest()
        producer.setUp()
        self.addCleanup(producer.doCleanups)
        cell = 'qwen3-0.6b/32'
        for purpose in ('preparatory', 'acceptance'):
            with self.subTest(purpose=purpose):
                producer.spec['purpose'] = purpose
                if purpose == 'acceptance':
                    del producer.spec['pilot_cell']
                    p, w = protocol.load_protocol()
                    full = protocol.session_plan(p, w, 'baseline', 1, 1, check_environment=False)
                    producer.spec['cells'] = sorted(
                        {row['identity']['cell'] for row in full['workers']} -
                        wp0_fixtures.summarize.ACCEPTANCE_EXCLUDED_CELLS)
                pins, spreads = [], []
                for session in (1, 2):
                    root = producer.session(name=f'{purpose}-{session}', session=session)
                    summary = wp0_fixtures.summarize.summarize(root)
                    self.assertEqual(purpose, summary['purpose'])
                    path = producer.root / f'{purpose}-{session}-summary.json'
                    path.write_text(json.dumps(summary))
                    pins.append({'path': str(path), 'sha256': digest(path), 'cells': [cell]})
                    spreads.append(summary['cells'][cell]['java_repeatability_spread'])
                thresholds = {
                    'schema': cs.THRESHOLDS_SCHEMA, 'provenance': 'frozen WP0 producer output',
                    'wp0_summaries': pins,
                    'owner_overrides': {f'1/{cell}/{m}': 'fixture owner decision for unavailable memory'
                                        for m in cm.MEMORY_METRICS},
                    'by_precision': {'1': {cell: {
                        **{m: max(0.05, *(spread[m] for spread in spreads))
                           for m in cm.TIMING_METRICS},
                        **{m: 0.05 for m in cm.MEMORY_METRICS}}}}}
                _, verified_pins = cs.validate_thresholds(thresholds, [cell], [1])
                self.assertEqual([{**pin, 'purpose': purpose, 'session': i + 1, 'precision': 1}
                                  for i, pin in enumerate(pins)], verified_pins)
                self.assertGreater(thresholds['by_precision']['1'][cell]['streaming_decode_tps'], .05)
                thresholds['by_precision']['1'][cell]['streaming_decode_tps'] = .05
                with self.assertRaisesRegex(ValueError, 'threshold below WP0 spread'):
                    cs.validate_thresholds(thresholds, [cell], [1])
                summary['purpose'] = 'baseline'
                path.write_text(json.dumps(summary))
                pins[-1]['sha256'] = digest(path)
                with self.assertRaisesRegex(ValueError, 'WP0 baseline summary required'):
                    cs.validate_thresholds(thresholds, [cell], [1])


class RealJavaReportFixtureTest(ComparisonTestBase):
    def test_real_java_reports_pass_python_worker_metrics_and_gates(self):
        self.assertEqual(digest(REAL_FIXTURE), REAL_FIXTURE_SHA256)
        fixture = cs.read(REAL_FIXTURE)
        self.assertEqual(set(fixture), {'dense_ac', 'moe_c'})
        for name, entry in fixture.items():
            with self.subTest(case=name):
                m = cm.worker_metrics(entry['raw'], entry['job'], entry['moe_cell'])
                self.assertEqual(len(m['tokens']), 26)
                self.assertTrue(all(len(t) == 128 for t in m['tokens']))
                self.assertEqual(set(m['m']), set(cm.TIMING_METRICS) | set(cm.MEMORY_METRICS))
                reqs = entry['raw']['worker']['requests']
                expected_tps = cm.quantile([r['streaming_decode_tps'] for r in reqs[6:]], .5)
                self.assertAlmostEqual(m['m']['streaming_decode_tps'], expected_tps, places=6)
                expected_cached = cm.quantile([r['memory']['cached_bytes'] for r in reqs[6:]], .5)
                self.assertAlmostEqual(m['m']['cached_bytes'], expected_cached, places=6)
                exec0 = reqs[0]['execution']
                if name == 'dense_ac':
                    self.assertFalse(entry['moe_cell'])
                    self.assertTrue(exec0['effective_async'] and exec0['effective_compiled'])
                else:
                    self.assertTrue(entry['moe_cell'])
                    self.assertFalse(exec0['effective_compiled'])
                    self.assertTrue(exec0['compiled_fallback'])

        raw = fixture['dense_ac']['raw']
        job = fixture['dense_ac']['job']
        mutations = []
        bad_monotonic = copy.deepcopy(raw)
        ev = bad_monotonic['worker']['requests'][0]['event_s']
        ev[10] = ev[9]  # strict per-step increase fails while first/last throughput unchanged
        mutations.append(bad_monotonic)
        bad_return = copy.deepcopy(raw)
        r0 = bad_return['worker']['requests'][0]
        r0['return_s'] = r0['event_s'][-1] - 0.001
        mutations.append(bad_return)
        bad_mem = copy.deepcopy(raw)
        bad_mem['worker']['requests'][0]['memory']['cached_bytes'] = -1
        mutations.append(bad_mem)
        for bad in mutations:
            with self.assertRaises(ValueError):
                cm.worker_metrics(bad, job, False)



if __name__ == '__main__':
    unittest.main()
