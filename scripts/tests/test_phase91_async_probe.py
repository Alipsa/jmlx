"""Offline process-cleanup and budget-accounting checks for the WP1 probe runner."""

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
import async_probe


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
                patch.object(async_probe.sys, 'platform', 'darwin'),
                patch.dict(os.environ, {k: v for k, v in os.environ.items()
                                       if k != 'MLX_DISABLE_COMPILE'}, clear=True)):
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
        self.assertLess(report['charged_seconds'], async_probe.MAXIMUM)
        self.assertEqual('finished', json.loads(self.ledger.read_text())['entries'][0]['state'])

    def test_all_cases_need_completion_markers_in_both_precision_modes(self):
        def completed(command, directory, environment, deadline, safety):
            (directory / 'stdout.txt').write_text(f'PHASE91_ASYNC_OK {command[-1]} 64\n')
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=completed) as worker:
            self.launch()
        self.assertEqual(8, worker.call_count)
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('passed', report['status'])
        self.assertEqual({(p, c) for p in ('1', '0') for c in async_probe.CASES},
                         {(r['precision'], r['case']) for r in report['cases']})

    def test_missing_completion_marker_does_not_count_as_success(self):
        def missing(command, directory, environment, deadline, safety):
            (directory / 'stdout.txt').write_text('')
            return 0
        with patch.object(async_probe, 'run_worker', side_effect=missing):
            with self.assertRaisesRegex(ValueError, 'completion marker missing'):
                self.launch()

    def test_interruption_finalizes_after_confirmed_cleanup(self):
        with patch.object(async_probe, 'run_worker',
                          side_effect=async_probe.LauncherInterrupted(15)):
            with self.assertRaises(async_probe.LauncherInterrupted):
                self.launch()
        report = json.loads((self.output / 'report.json').read_text())
        self.assertEqual('finalized', report['reservation_outcome'])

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


if __name__ == '__main__':
    unittest.main()
