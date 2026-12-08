"""POSIX-only, locked and fsynced reservation journal for opt-in device measurements."""

import fcntl
import json
import os
from pathlib import Path
import time
import uuid

import journal
from protocol import check


def atomic_json(path, value):
    """Publish a complete file and sync its directory before returning."""
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


class Budget:
    """One host reservation at a time; abandoned reservations retain their full charge."""

    def __init__(self, path, limits, identity='jmlx-phase9-1-budget-1'):
        self.path = Path(path).resolve()
        self.limits = limits
        self.identity = identity
        self.lock = None
        self.entry = None

    def __enter__(self):
        check(self.lock is None or self.lock.closed, 'budget context is already open')
        self.entry = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(self.path.suffix + '.lock').open('a')
        try:
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BlockingIOError('another supervisor holds the budget ledger lock') from exc
            if self.path.exists():
                self.document = journal.decode(self.path.read_bytes())
                if self.document['schema'] == journal.LEGACY_SCHEMA:
                    journal.legacy(self.document, self.limits, self.identity)
                else:
                    journal.replay(self.document, self.limits, self.identity)
            else:
                self.document = journal.empty(self.limits, self.identity)
            self.pending_finish = None
            return self
        except BaseException:
            self.lock.close()
            raise

    def require_open(self):
        check(self.lock is not None and not self.lock.closed,
              'budget operation requires a locked context')

    def reserve(self, bucket, maximum, output, minimum=0):
        self.require_open()
        check(self.document['schema'] == journal.SCHEMA,
              'legacy budget requires explicit reviewed migration with reconcile.py migrate')
        entries = self.document['entries']
        check(not any(entry['state'] == 'reserved' for entry in entries),
              'unresolved reservation: prior worker termination and accounting require review')
        total = sum(e['charged_seconds'] for e in entries)
        used = sum(e['charged_seconds'] for e in entries if e['bucket'] == bucket)
        available = min(maximum, self.limits[bucket] - used, self.limits['total'] - total)
        check(available > 0 and available >= minimum,
              'reservation budget exhausted or insufficient for one worker')
        self.started = time.monotonic()
        entry = {'id': uuid.uuid4().hex, 'bucket': bucket, 'output': str(output),
                 'started_unix': time.time(), 'state': 'reserved',
                 'reserved_seconds': available, 'charged_seconds': available}
        self.document = journal.append(self.document, 'reserve', entry,
                                       entry['started_unix'])
        self.entry = self.document['entries'][-1]
        atomic_json(self.path, self.document)
        return self.entry

    def finish(self):
        self.require_open()
        check(self.entry is not None and self.entry['state'] == 'reserved', 'no active reservation')
        if self.pending_finish is None:
            self.pending_finish = journal.append(
                self.document, 'finish', {'reservation_id': self.entry['id'],
                                         'charged_seconds': time.monotonic() - self.started},
                time.time())
        else:
            charged = time.monotonic() - self.started
            if charged > self.pending_finish['entries'][-1]['charged_seconds']:
                # Preserve even an ambiguously published finish, then add elapsed retry time.
                self.pending_finish = journal.append(
                    self.pending_finish, 'finish-adjustment',
                    {'reservation_id': self.entry['id'], 'charged_seconds': charged}, time.time())
        # Publication retries preserve the event prefix, including post-replace failures.
        atomic_json(self.path, self.pending_finish)
        self.document = self.pending_finish
        self.entry = self.document['entries'][-1]
        self.pending_finish = None

    def migrate(self, source, reviewed_by, reason):
        self.require_open()
        check(self.document['schema'] == journal.LEGACY_SCHEMA, 'ledger is not legacy')
        check(source == self.path.read_bytes() and journal.decode(source) == self.document,
              'legacy source differs from locked ledger')
        candidate = journal.append(journal.empty(self.limits, self.identity), 'migrate',
                                   {'source_text': source.decode('utf-8'),
                                    'source_sha256': journal.sha256(source),
                                    'reviewed_by': reviewed_by, 'reason': reason}, time.time())
        atomic_json(self.path, candidate)
        self.document = candidate

    def reconcile(self, payload):
        self.require_open()
        check(self.entry is None, 'reconcile requires a separate locked recovery session')
        check(self.document['schema'] == journal.SCHEMA, 'legacy budget requires migration')
        check(journal.sha256(self.path.read_bytes()) == payload['reviewed_ledger_sha256'],
              'stale reconciliation ledger digest')
        # Resolve symlinks before deduplicating: lexical '..' removal can alias distinct files.
        journal.evidence_records(payload['termination_evidence'], deduplicate=False)
        records = []
        for record in payload['termination_evidence']:
            try:
                resolved = str(Path(record['path']).resolve())
            except RuntimeError as exc:  # Python 3.9-3.12 report symlink loops this way.
                raise ValueError(f'unresolvable evidence path: {record["path"]}') from exc
            records.append({**record, 'path': resolved})
        payload = {**payload, 'termination_evidence': records}
        journal.evidence_records(payload['termination_evidence'])
        for evidence in payload['termination_evidence']:
            check(journal.sha256(Path(evidence['path']).read_bytes()) == evidence['sha256'],
                  'termination evidence digest differs')
        candidate = journal.append(self.document, 'reconcile', payload, time.time())
        atomic_json(self.path, candidate)
        self.document = candidate

    def __exit__(self, exc_type, exc_value, traceback):
        # Never refund in __exit__: an uncertain shutdown must keep the full reservation.
        self.lock.close()
