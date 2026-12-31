"""Offline Phase 9.1 five-worker comparison tooling regressions; no MLX or models (Python 3.9+)."""

import copy
import json
import os
from pathlib import Path
import subprocess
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
                            'cached_bytes': int(200 * self.mem_scales[arm]),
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
            common_identity['java'] = {'version': '25', 'vendor': 'fixture'}
            report = {'schema': 'jmlx-decode-comparison-1', 'worker': {
                'runtime': 'java', 'pid': pid, 'adapter': 'production-pipeline', 'mode': 'headline',
                'arm': arm, 'execution_options': cm.ARM_OPTIONS[arm], 'instrumentation': 'none',
                'case': inner['case'], 'prompt_length': inner['prompt_length'],
                'status': status, 'failure_reason': ('wall-clock timeout' if status == 'timeout' else None),
                'load_s': 0.4, 'load_state': 'materialized',
                'load_memory': {'active_bytes': 500, 'peak_active_bytes': 600,
                                'cached_bytes': 100, 'rss_bytes': 40000},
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
        (self.root / 'classpath.txt').write_text('fixture-classpath', encoding='utf-8')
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
        return {'schema': cs.THRESHOLDS_SCHEMA, 'provenance': 'unit-test explicit fixture thresholds',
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
        s2_spec = self.spec('comparison', 'full-s2', session=2, precision=1)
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


if __name__ == '__main__':
    unittest.main()
