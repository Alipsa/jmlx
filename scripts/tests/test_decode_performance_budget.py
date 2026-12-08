"""Offline reservation-history, migration and reviewed-reconciliation regressions (POSIX)."""

from contextlib import redirect_stderr
import copy
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/decode-performance'))
import budget
import journal
import protocol
import reconcile


class BudgetHistoryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.path = self.root / 'budget.json'
        config, _ = protocol.load_protocol()
        self.limits = config['reservation_budget_seconds']
        self.identity = config['budget_ledger']['id']
        canonical = patch.object(reconcile, 'canonical_ledger', return_value=self.path)
        canonical.start()
        self.addCleanup(canonical.stop)
        self.proof = self.root / 'termination-evidence.txt'
        self.proof.write_text('Fixture reviewer confirmed the process group was terminated.\n')

    def open(self):
        return budget.Budget(self.path, self.limits, self.identity)

    def start(self):
        with self.open() as log:
            return log.reserve('shared_other', 10, 'fixture-output')

    def finish_after(self, log, elapsed):
        log.started = 0.0  # Exact fixture origin; no subtraction of a large system-clock value.
        with patch.object(budget.time, 'monotonic', return_value=elapsed):
            log.finish()

    def spec(self, kind='reconcile'):
        source = self.path.read_bytes()
        document = journal.decode(source)
        value = {'schema': 'jmlx-decode-performance-reconciliation-1', 'ledger': str(self.path),
                 'expected_ledger_sha256': journal.sha256(source),
                 'reviewed_by': 'fixture reviewer',
                 'reason': 'confirmed stop and elapsed accounting'}
        if kind == 'migrate':
            value['schema'] = 'jmlx-decode-performance-migration-1'
        else:
            value.update(expected_history_head=document['history_head'],
                         reservation_id=document['entries'][-1]['id'], charged_seconds=2.5,
                         termination_confirmed=True,
                         termination_evidence=[{'path': str(self.proof),
                                                'sha256': journal.sha256(self.proof.read_bytes())}])
        return value

    def apply(self, spec, kind='reconcile'):
        path = self.root / 'reviewed-spec.json'
        budget.atomic_json(path, spec)
        return reconcile.apply(path, kind)

    def legacy_source(self):
        entries = [
            {'id': 'old-finished', 'bucket': 'shared_other', 'output': 'old-output',
             'started_unix': 10, 'reserved_seconds': 5, 'charged_seconds': 3,
             'state': 'finished', 'finished_unix': 13},
            {'id': 'old-reserved', 'bucket': 'shared_other', 'output': 'abandoned-output',
             'started_unix': 20, 'reserved_seconds': 10, 'charged_seconds': 10,
             'state': 'reserved'}]
        document = {'schema': journal.LEGACY_SCHEMA, 'experiment_id': self.identity,
                    'limits_seconds': self.limits, 'entries': entries}
        source = json.dumps(document, indent=2).replace('\n', '\r\n').encode() + b'\r\n'
        self.path.write_bytes(source)
        return source, entries

    def test_fractional_budget_boundary_is_independent_of_python_sum(self):
        # Replacing charged_total with sum() fails this regression on Python 3.12+.
        # CI pins Python 3.12; on 3.9-3.11 it checks the historical arithmetic contract.
        for total_limited in (False, True):
            with self.subTest(total_limited=total_limited):
                self.path.unlink(missing_ok=True)
                self.limits = {'baseline': 1, 'comparison': 1, 'shared_other': 57600,
                               'total': 57602}
                with self.open() as log:
                    for index in range(10):
                        log.reserve('shared_other', 5000, f'fractional-{index}')
                        self.finish_after(log, 4000.1)
                    if total_limited:
                        log.reserve('baseline', 1, 'overrun')
                        self.finish_after(log, 3)
                    # Fixed binary64 left-to-right goldens, not the interpreter's sum().
                    expected_charge = 40003.99999999999 if total_limited else 40000.99999999999
                    expected_remaining = 17598.000000000007 if total_limited else 17599.000000000007
                    config, _ = protocol.load_protocol()
                    config = {**config, 'reservation_budget_seconds': self.limits}
                    state = reconcile.inspect_source(self.path.read_bytes(), config)
                    self.assertEqual(expected_charge, state['charged_seconds'])
                    self.assertEqual(expected_remaining, min(
                        state['remaining_seconds']['shared_other'],
                        state['remaining_seconds']['total']))
                    entry = log.reserve('shared_other', self.limits['shared_other'], 'boundary')
                    self.assertEqual(expected_remaining, entry['reserved_seconds'])
                source = self.path.read_bytes()
                document = journal.decode(source)
                journal.replay(document, self.limits, self.identity)
                self.assertEqual('reserved', document['entries'][-1]['state'])
                # Even one representable step above the remaining allowance is rejected.
                prefix = copy.deepcopy(document)
                prefix['history'].pop()
                prefix['entries'].pop()
                prefix['history_head'] = prefix['history'][-1]['sha256']
                above_remaining = math.nextafter(expected_remaining, math.inf)
                too_large = {**entry, 'reserved_seconds': above_remaining,
                             'charged_seconds': above_remaining}
                with self.assertRaisesRegex(ValueError, 'remaining budget'):
                    journal.append(prefix, 'reserve', too_large, entry['started_unix'])

    def test_pre_change_compensated_boundary_ledger_is_rejected_without_writes(self):
        fixture = ROOT / 'scripts/tests/fixtures/decode-performance/budget2-python315-boundary.json'
        source = fixture.read_bytes()
        self.assertEqual('4c0b84bd051139dc75c82bfe660f158c85c7d8064d7ada643b4c15de3c852a0b',
                         journal.sha256(source))
        document = journal.decode(source)
        fixture_update = ('Protocol changed: regenerate the historical boundary fixture with '
                          'reviewed provenance and update its pinned digest.')
        self.assertEqual(document['limits_seconds'], self.limits, fixture_update)
        self.assertEqual(document['experiment_id'], self.identity, fixture_update)
        self.assertEqual(43322.373717, document['entries'][-1]['reserved_seconds'])
        path = self.root / 'incompatible-archive.json'
        path.write_bytes(source)
        with self.assertRaisesRegex(ValueError, 'reservation exceeds remaining budget'):
            journal.replay(document, self.limits, self.identity)
        with self.assertRaisesRegex(ValueError, 'reservation exceeds remaining budget'):
            with budget.Budget(path, self.limits, self.identity):
                pass
        with self.assertRaisesRegex(ValueError, 'reservation exceeds remaining budget'):
            reconcile.inspect(path)
        result = subprocess.run([sys.executable, '-I', '-O', str(protocol.HERE / 'reconcile.py'),
                                 'inspect', str(path)], capture_output=True, text=True)
        self.assertEqual(1, result.returncode)
        self.assertEqual('FAILED: reservation exceeds remaining budget\n', result.stderr)
        self.assertNotIn('Traceback', result.stderr)
        self.assertEqual(source, path.read_bytes())

    def test_normal_completion_preserves_reservation_events_and_prefixes(self):
        with self.open() as log:
            entry = log.reserve('shared_other', 10, 'one')
            prefix = copy.deepcopy(log.document['history'])
            self.finish_after(log, 3)
            self.assertEqual(prefix, log.document['history'][:1])
            self.assertEqual(10, log.document['history'][0]['payload']['charged_seconds'])
            self.assertEqual(3, log.entry['charged_seconds'])
            self.assertEqual(entry['id'], log.entry['id'])
            log.reserve('shared_other', 10, 'two')
            self.finish_after(log, 4)
            document = journal.decode(self.path.read_bytes())
            self.assertEqual(['reserve', 'finish', 'reserve', 'finish'],
                             [event['kind'] for event in document['history']])
            self.assertEqual(7, sum(entry['charged_seconds'] for entry in
                                    journal.replay(document, self.limits, self.identity)))

    def test_reviewed_reconciliation_releases_only_the_reviewed_reservation(self):
        original = self.start()
        prefix = journal.decode(self.path.read_bytes())['history']
        receipt = self.apply(self.spec())
        document = journal.decode(self.path.read_bytes())
        self.assertEqual(prefix, document['history'][:1])
        self.assertEqual(10, document['history'][0]['payload']['charged_seconds'])
        self.assertEqual('reconciled', document['entries'][0]['state'])
        self.assertEqual(2.5, document['entries'][0]['charged_seconds'])
        self.assertEqual(original['id'], document['history'][-1]['payload']['reservation_id'])
        self.assertEqual(document['history_head'], receipt['history_head'])
        self.assertEqual(journal.sha256(self.path.read_bytes()), receipt['ledger_sha256'])
        with self.open() as log:
            next_entry = log.reserve('shared_other', self.limits['shared_other'], 'next')
            self.assertEqual(self.limits['shared_other'] - 2.5, next_entry['reserved_seconds'])
        # Replay needs retained evidence hashes, not the verifier's current filesystem paths.
        self.proof.unlink()
        reconcile.inspect(self.path, contains_head=receipt['history_head'])

    def test_refusals_do_not_change_the_ledger(self):
        self.start()
        source = self.path.read_bytes()
        variants = [
            {'expected_ledger_sha256': '0' * 64}, {'expected_history_head': '0' * 64},
            {'reservation_id': 'unknown'}, {'termination_confirmed': False},
            {'termination_evidence': []}, {'reviewed_by': ''}, {'reason': ''},
            {'charged_seconds': -1}, {'charged_seconds': True},
            {'charged_seconds': None}, {'charged_seconds': float('nan')},
            {'termination_evidence': [{'path': str(self.proof), 'sha256': '0' * 64}]},
            {'termination_evidence': [{'path': 'relative', 'sha256': '0' * 64}]},
        ]
        for mutation in variants:
            with self.subTest(mutation=mutation):
                spec = {**self.spec(), **mutation}
                with self.assertRaises((ValueError, KeyError, TypeError)):
                    self.apply(spec)
                self.assertEqual(source, self.path.read_bytes())

    def test_post_replace_reconciliation_error_is_visible_and_cannot_apply_twice(self):
        self.start()
        spec = self.spec()
        original_write = budget.atomic_json

        def fail(path, value):
            original_write(path, value)
            if path == self.path:
                raise OSError('fixture post-replace failure')

        with patch.object(budget, 'atomic_json', side_effect=fail):
            with self.assertRaises(OSError):
                self.apply(spec)
        state = reconcile.inspect(self.path)
        self.assertEqual('reconciled', state['entries'][0]['state'])
        self.assertEqual(2.5, state['charged_seconds'])
        self.assertEqual(self.limits['shared_other'] - 2.5,
                         state['remaining_seconds']['shared_other'])
        with self.assertRaisesRegex(ValueError, 'stale reviewed ledger digest'):
            self.apply(spec)

    def test_completed_and_already_reconciled_entries_cannot_be_refunded_again(self):
        self.start()
        spec = self.spec()
        self.apply(spec)
        source = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'stale reviewed ledger digest'):
            self.apply(spec)
        with self.assertRaisesRegex(ValueError, 'unresolved reservation'):
            self.apply(self.spec())
        self.assertEqual(source, self.path.read_bytes())
        with self.open() as log:
            log.reserve('shared_other', 10, 'next')
            self.finish_after(log, 1)
        with self.assertRaisesRegex(ValueError, 'unresolved reservation'):
            self.apply(self.spec())

    def test_unresolved_reservation_is_not_automatically_released(self):
        self.start()
        source = self.path.read_bytes()
        with self.open() as log:
            with self.assertRaisesRegex(ValueError, 'unresolved reservation'):
                log.reserve('shared_other', 1, 'retry')
            with self.assertRaisesRegex(ValueError, 'no active reservation'):
                log.finish()
        self.assertEqual(source, self.path.read_bytes())

    def test_context_reuse_does_not_resume_abandoned_ownership(self):
        log = self.open()
        with log:
            log.reserve('shared_other', 10, 'abandoned')
            with self.assertRaisesRegex(ValueError, 'already open'):
                with log:
                    pass
        source = self.path.read_bytes()
        with log:
            with self.assertRaisesRegex(ValueError, 'no active reservation'):
                log.finish()
        with self.assertRaisesRegex(ValueError, 'locked context'):
            log.reserve('shared_other', 1, 'outside-context')
        with self.assertRaisesRegex(ValueError, 'locked context'):
            log.reconcile({})
        self.assertEqual(source, self.path.read_bytes())

    def test_mutation_and_event_reordering_are_detected(self):
        with self.open() as log:
            log.reserve('shared_other', 10, 'one')
            self.finish_after(log, 2)
        original = journal.decode(self.path.read_bytes())
        mutations = [
            lambda d: d['entries'][0].update(charged_seconds=0),
            lambda d: d['history'][0]['payload'].update(charged_seconds=0),
            lambda d: d['history'].reverse(),
            lambda d: d['history'].pop(),
            lambda d: d.update(history_head='0' * 64),
        ]
        for mutate in mutations:
            document = copy.deepcopy(original)
            mutate(document)
            budget.atomic_json(self.path, document)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                with self.open():
                    pass

    def test_trusted_head_detects_truncation_and_rehashed_charge_edits(self):
        with self.open() as log:
            log.reserve('shared_other', 10, 'one')
            prefix = copy.deepcopy(log.document)
            self.finish_after(log, 2)
            tip = log.document['history_head']
            finish_time = log.document['history'][-1]['unix']
        budget.atomic_json(self.path, prefix)
        with self.assertRaisesRegex(ValueError, 'trusted head'):
            reconcile.inspect(self.path, contains_head=tip)
        forged = journal.append(prefix, 'finish',
                                {'reservation_id': prefix['entries'][0]['id'],
                                 'charged_seconds': 0},
                                finish_time)
        budget.atomic_json(self.path, forged)
        with self.assertRaisesRegex(ValueError, 'trusted head'):
            reconcile.inspect(self.path, contains_head=tip)

    def test_retry_after_post_replace_error_preserves_history_and_charges_retry_delay(self):
        original_write = budget.atomic_json
        with self.open() as log:
            log.reserve('shared_other', 10, 'one')

            def fail(path, document):
                original_write(path, document)
                raise OSError('fixture directory fsync failure after replace')

            with patch.object(budget, 'atomic_json', side_effect=fail):
                with self.assertRaises(OSError):
                    self.finish_after(log, 2)
            published = journal.decode(self.path.read_bytes())
            self.assertEqual('reserved', log.entry['state'])
            self.finish_after(log, 5)
            document = journal.decode(self.path.read_bytes())
            self.assertEqual(published['history'], document['history'][:-1])
            self.assertEqual('finish-adjustment', document['history'][-1]['kind'])
            self.assertEqual(5, document['entries'][0]['charged_seconds'])

    def test_finish_adjustments_cannot_decrease_or_modify_another_reservation(self):
        with self.open() as log:
            log.reserve('shared_other', 10, 'one')
            self.finish_after(log, 2)
            document = copy.deepcopy(log.document)
            for charge in (0, 1, -1):
                with self.subTest(charge=charge), self.assertRaises(ValueError):
                    journal.append(document, 'finish-adjustment',
                                   {'reservation_id': log.entry['id'],
                                    'charged_seconds': charge}, 100)
            log.reserve('shared_other', 10, 'two')
            with self.assertRaises(ValueError):
                journal.append(log.document, 'finish-adjustment',
                               {'reservation_id': document['entries'][0]['id'],
                                'charged_seconds': 3},
                               100)

    def test_legacy_migration_preserves_exact_bytes_and_does_not_clear_abandoned_work(self):
        source, entries = self.legacy_source()
        with self.open() as log:
            with self.assertRaisesRegex(ValueError, 'explicit reviewed migration'):
                log.reserve('shared_other', 10, 'next')
        self.assertEqual(source, self.path.read_bytes())
        receipt = self.apply(self.spec('migrate'), 'migrate')
        document = journal.decode(self.path.read_bytes())
        payload = document['history'][0]['payload']
        self.assertEqual(source, payload['source_text'].encode('utf-8'))
        self.assertEqual(journal.sha256(source), payload['source_sha256'])
        self.assertEqual(entries, document['entries'])
        with self.open() as log:
            with self.assertRaisesRegex(ValueError, 'unresolved reservation'):
                log.reserve('shared_other', 10, 'next')
        self.apply(self.spec())
        result = reconcile.inspect(self.path, contains_head=receipt['history_head'])
        self.assertEqual(5.5, result['charged_seconds'])

    def test_migration_requires_the_current_reviewed_source_and_is_not_repeatable(self):
        source, _ = self.legacy_source()
        spec = self.spec('migrate')
        self.path.write_bytes(source + b' ')
        with self.assertRaisesRegex(ValueError, 'stale reviewed ledger digest'):
            self.apply(spec, 'migrate')
        self.apply(self.spec('migrate'), 'migrate')
        with self.assertRaisesRegex(ValueError, 'not legacy'):
            self.apply(self.spec('migrate'), 'migrate')

    def test_lock_and_canonical_path_apply_to_reconciliation(self):
        self.start()
        spec = self.spec()
        with self.open():
            with self.assertRaisesRegex(BlockingIOError, 'another supervisor holds'):
                self.apply(spec)
        alternate = self.root / 'alternate.json'
        alternate.write_bytes(self.path.read_bytes())
        spec['ledger'] = str(alternate)
        with self.assertRaisesRegex(ValueError, 'protocol account ledger path'):
            self.apply(spec)

    def test_inspection_supports_exact_or_ancestor_heads_and_archived_copies(self):
        self.start()
        original = reconcile.inspect(self.path)
        self.apply(self.spec())
        reconcile.inspect(self.path, contains_head=original['history_head'])
        with self.assertRaisesRegex(ValueError, 'trusted head'):
            reconcile.inspect(self.path, expected_head=original['history_head'])
        archive = self.root / 'archived.json'
        archive.write_bytes(self.path.read_bytes())
        result = subprocess.run([sys.executable, '-I', '-O', str(protocol.HERE / 'reconcile.py'),
                                 'inspect', str(archive), '--contains-head',
                                 original['history_head']],
                                capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertFalse(json.loads(result.stdout)['legacy_migration_required'])
        self.assertFalse(archive.with_suffix('.json.lock').exists())

    def test_archived_inspection_never_requests_a_write_or_lock(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                if legacy:
                    self.legacy_source()
                else:
                    self.start()
                archive_dir = self.root / ('legacy-archive' if legacy else 'archive')
                archive_dir.mkdir()
                archive = archive_dir / 'budget.json'
                source = self.path.read_bytes()
                archive.write_bytes(source)
                archive.chmod(0o444)
                archive_dir.chmod(0o555)
                try:
                    # Reject write attempts even on hosts/users that bypass mode bits.
                    with patch.object(reconcile, 'Budget', side_effect=AssertionError('lock')), \
                            patch.object(Path, 'mkdir', side_effect=AssertionError('mkdir')):
                        result = reconcile.inspect(archive)
                    self.assertEqual(legacy, result['legacy_migration_required'])
                    self.assertEqual(journal.sha256(source), result['ledger_sha256'])
                    self.assertEqual([archive], list(archive_dir.iterdir()))
                    self.assertEqual(source, archive.read_bytes())
                finally:
                    archive_dir.chmod(0o755)
                    archive.chmod(0o644)

    def test_live_inspection_still_requires_the_supervisor_lock(self):
        self.start()
        with self.open():
            with self.assertRaisesRegex(BlockingIOError, 'another supervisor holds'):
                reconcile.inspect(self.path)

    def test_failed_reservation_validation_does_not_claim_ownership(self):
        with self.open() as log:
            with self.assertRaisesRegex(ValueError, 'reservation output'):
                log.reserve('shared_other', 10, '')
            self.assertIsNone(log.entry)
            self.assertEqual([], log.document['history'])
            self.assertFalse(self.path.exists())
            log.reserve('shared_other', 10, 'valid-output')
            self.finish_after(log, 1)

    def test_migrated_reservation_cannot_be_finished_by_appending(self):
        self.legacy_source()
        self.apply(self.spec('migrate'), 'migrate')
        document = journal.decode(self.path.read_bytes())
        payload = {'reservation_id': 'old-reserved', 'charged_seconds': 0}
        with self.assertRaisesRegex(ValueError, 'immediately preceding reserve'):
            journal.append(document, 'finish', payload, 100)
        # Also test raw replay, independent of append's writer-side checks.
        event = {'index': 2, 'kind': 'finish', 'unix': 100, 'payload': payload,
                 'previous_sha256': document['history_head']}
        event['sha256'] = journal.sha256(journal.canonical(event))
        document['history'].append(event)
        document['history_head'] = event['sha256']
        document['entries'][-1].update(state='finished', charged_seconds=0, finished_unix=100)
        with self.assertRaisesRegex(ValueError, 'immediately preceding reserve'):
            journal.replay(document, self.limits, self.identity)

    def test_finish_requires_its_own_immediately_preceding_reserve(self):
        with self.open() as log:
            first = log.reserve('shared_other', 10, 'one')
            self.finish_after(log, 1)
            log.reserve('shared_other', 10, 'two')
            with self.assertRaisesRegex(ValueError, 'immediately preceding reserve'):
                journal.append(log.document, 'finish',
                               {'reservation_id': first['id'], 'charged_seconds': 0}, 100)

    def test_reviewed_charge_can_be_zero_or_an_overrun(self):
        for charge in (0, 20):
            with self.subTest(charge=charge):
                self.start()
                self.apply({**self.spec(), 'charged_seconds': charge})
                state = reconcile.inspect(self.path)
                self.assertEqual(charge, state['entries'][-1]['charged_seconds'])
                self.assertEqual('reconciled', state['entries'][-1]['state'])

    def test_evidence_aliases_are_rejected_without_changing_the_ledger(self):
        self.start()
        source = self.path.read_bytes()
        alias = self.root / 'proof-link'
        alias.symlink_to(self.proof)
        aliases = [str(alias), '/' + str(self.proof),
                   str(self.root / 'missing' / '..' / self.proof.name)]
        for path in aliases:
            spec = self.spec()
            record = spec['termination_evidence'][0]
            spec['termination_evidence'].append({**record, 'path': path})
            with self.subTest(path=path), self.assertRaisesRegex(ValueError,
                                                                 'duplicate evidence path'):
                self.apply(spec)
            self.assertEqual(source, self.path.read_bytes())

    def test_evidence_symlink_parent_segments_can_name_distinct_files(self):
        self.start()
        target = self.root / 'elsewhere' / 'nested'
        target.mkdir(parents=True)
        other = target.parent / self.proof.name
        other.write_text('Distinct termination evidence.\n')
        alias = self.root / 'directory-link'
        alias.symlink_to(target, target_is_directory=True)
        spec = self.spec()
        spec['termination_evidence'].append({
            'path': str(alias / '..' / self.proof.name),
            'sha256': journal.sha256(other.read_bytes())})
        self.apply(spec)
        document = journal.decode(self.path.read_bytes())
        records = document['history'][-1]['payload']['termination_evidence']
        self.assertEqual([str(self.proof), str(other)], [record['path'] for record in records])

    def test_evidence_symlink_loop_is_a_cli_failure_without_ledger_changes(self):
        self.start()
        source = self.path.read_bytes()
        loop = self.root / 'evidence-loop'
        loop.symlink_to(loop)
        spec = self.spec()
        spec['termination_evidence'][0]['path'] = str(loop)
        spec_path = self.root / 'reviewed-spec.json'
        budget.atomic_json(spec_path, spec)
        original_resolve = Path.resolve
        for simulate_older_python in (False, True):
            def resolve(path, *args, **kwargs):
                if simulate_older_python and path == loop:
                    raise RuntimeError('Symlink loop')
                return original_resolve(path, *args, **kwargs)

            stderr = io.StringIO()
            with self.subTest(simulate_older_python=simulate_older_python), \
                    patch.object(Path, 'resolve', resolve), \
                    patch.object(sys, 'argv', ['reconcile.py', 'reconcile', str(spec_path)]), \
                    redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as failure:
                    reconcile.main()
            self.assertEqual(1, failure.exception.code)
            self.assertTrue(stderr.getvalue().startswith('FAILED: '), stderr.getvalue())
            self.assertNotIn('Traceback', stderr.getvalue())
            if simulate_older_python:
                self.assertIn(f'unresolvable evidence path: {loop}', stderr.getvalue())
            self.assertEqual(source, self.path.read_bytes())

    def test_evidence_is_stored_with_resolved_paths(self):
        self.start()
        alias = self.root / 'proof-link'
        alias.symlink_to(self.proof)
        spec = self.spec()
        spec['termination_evidence'][0]['path'] = str(alias)
        self.apply(spec)
        document = journal.decode(self.path.read_bytes())
        records = document['history'][-1]['payload']['termination_evidence']
        self.assertEqual(str(self.proof), records[0]['path'])

    def test_duplicate_keys_and_nonfinite_data_are_rejected(self):
        for source in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                journal.decode(source)


if __name__ == '__main__':
    unittest.main()
