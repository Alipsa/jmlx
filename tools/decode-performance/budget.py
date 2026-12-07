"""POSIX-only, locked and fsynced reservation journal for opt-in device measurements."""

import fcntl
import json
import math
import os
from pathlib import Path
import time
import uuid

from protocol import check, read_json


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
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(self.path.suffix + '.lock').open('a')
        try:
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BlockingIOError('another supervisor holds the budget ledger lock') from exc
            if self.path.exists():
                self.document = read_json(self.path)
                check(self.document['schema'] == 'jmlx-decode-performance-budget-1',
                      'budget schema')
                check(self.document['limits_seconds'] == self.limits, 'budget limits changed')
                check(self.document['experiment_id'] == self.identity, 'budget identity changed')
                for entry in self.document['entries']:
                    check(entry['bucket'] in ('baseline', 'comparison', 'shared_other'),
                          'budget bucket')
                    for key in ('reserved_seconds', 'charged_seconds'):
                        value = entry[key]
                        check(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                              'invalid budget duration')
                    check(entry['state'] in ('reserved', 'finished'), 'budget entry state')
                    check(entry['state'] != 'reserved' or
                          entry['charged_seconds'] == entry['reserved_seconds'],
                          'abandoned reservation charge changed')
            else:
                self.document = {'schema': 'jmlx-decode-performance-budget-1',
                                 'experiment_id': self.identity,
                                 'limits_seconds': self.limits, 'entries': []}
            return self
        except BaseException:
            self.lock.close()
            raise

    def reserve(self, bucket, maximum, output, minimum=0):
        entries = self.document['entries']
        check(not any(entry['state'] == 'reserved' for entry in entries),
              'unresolved reservation: prior worker termination and accounting require review')
        total = sum(e['charged_seconds'] for e in entries)
        used = sum(e['charged_seconds'] for e in entries if e['bucket'] == bucket)
        available = min(maximum, self.limits[bucket] - used, self.limits['total'] - total)
        check(available > 0 and available >= minimum,
              'reservation budget exhausted or insufficient for one worker')
        self.started = time.monotonic()
        self.entry = {'id': uuid.uuid4().hex, 'bucket': bucket, 'output': str(output),
                      'started_unix': time.time(), 'state': 'reserved',
                      'reserved_seconds': available, 'charged_seconds': available}
        entries.append(self.entry)
        atomic_json(self.path, self.document)
        return self.entry

    def finish(self):
        check(self.entry is not None and self.entry['state'] == 'reserved', 'no active reservation')
        entry = {**self.entry, 'charged_seconds': time.monotonic() - self.started,
                 'state': 'finished', 'finished_unix': time.time()}
        entries = [entry if previous is self.entry else previous
                   for previous in self.document['entries']]
        # Keep the active reservation retryable until durable publication succeeds.
        atomic_json(self.path, {**self.document, 'entries': entries})
        self.document['entries'], self.entry = entries, entry

    def __exit__(self, exc_type, exc_value, traceback):
        # Never refund in __exit__: an uncertain shutdown must keep the full reservation.
        self.lock.close()
