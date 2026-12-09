"""Pure replay/validation of versioned reservation history; no filesystem or process probes."""

import copy
import hashlib
import json
import math
import posixpath
import re

from protocol import check

SCHEMA = 'jmlx-decode-performance-budget-2'
LEGACY_SCHEMA = 'jmlx-decode-performance-budget-1'
SHA = re.compile(r'[0-9a-f]{64}')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def decode(data):
    def pairs(items):
        value = {}
        for key, item in items:
            check(key not in value, f'duplicate journal key: {key}')
            value[key] = item
        return value

    def invalid(value):
        raise ValueError(f'nonfinite journal value: {value}')

    result = json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)
    canonical(result)  # Reject floating-point overflow such as 1e999, too.
    return result


def numeric(value):
    """True for JSON numbers (int/float, never bool) that survive the finite check.

    A huge int raises OverflowError from math.isfinite(); that is not a number here.
    """
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def duration(value, name, positive=False):
    check(numeric(value) and (value > 0 if positive else value >= 0), f'invalid {name}')


def text(value, name):
    check(type(value) is str and value.strip(), f'missing {name}')


def digest_text(value):
    check(type(value) is str and SHA.fullmatch(value), 'invalid SHA-256')


def charged_total(entries, bucket=None):
    """Sum in entry order with binary64 additions, preserving pre-3.12 ledger accounting."""
    # Python 3.12 changed float sum() to compensated addition. Never let the interpreter's
    # sum algorithm decide whether an already-recorded boundary reservation can replay.
    total = 0
    for entry in entries:
        if bucket is None or entry['bucket'] == bucket:
            total += entry['charged_seconds']
    return total


def validate_limits(limits):
    check(type(limits) is dict and
          set(limits) == {'baseline', 'comparison', 'shared_other', 'total'}, 'budget limit fields')
    check(all(type(value) is int and value > 0 for value in limits.values()), 'budget limits')
    check(limits['total'] == sum(limits[key] for key in ('baseline', 'comparison', 'shared_other')),
          'budget total')


def header(document):
    return {key: document[key] for key in ('schema', 'experiment_id', 'limits_seconds')}


def empty(limits, identity):
    validate_limits(limits)
    text(identity, 'experiment identity')
    document = {'schema': SCHEMA, 'experiment_id': identity,
                'limits_seconds': copy.deepcopy(limits), 'entries': [], 'history': []}
    document['history_head'] = sha256(canonical(header(document)))
    return document


def validate_entry(entry, limits):
    check(type(entry) is dict, 'budget entry must be an object')
    text(entry['id'], 'reservation ID')
    text(entry['output'], 'reservation output')
    check(entry['bucket'] in ('baseline', 'comparison', 'shared_other'), 'budget bucket')
    duration(entry['reserved_seconds'], 'reserved duration', positive=True)
    duration(entry['charged_seconds'], 'charged duration')
    duration(entry['started_unix'], 'reservation timestamp')
    check(entry['reserved_seconds'] <= min(limits[entry['bucket']], limits['total']),
          'reservation exceeds budget ceiling')
    check(entry['state'] in ('reserved', 'finished', 'reconciled'), 'budget entry state')
    if entry['state'] == 'reserved':
        check(entry['charged_seconds'] == entry['reserved_seconds'],
              'abandoned reservation charge changed')
    elif entry['state'] == 'finished':
        duration(entry['finished_unix'], 'finish timestamp')


def legacy(document, limits, identity):
    check(document['schema'] == LEGACY_SCHEMA, 'legacy budget schema')
    validate_limits(limits)
    check(canonical(document['limits_seconds']) == canonical(limits), 'budget limits changed')
    check(document['experiment_id'] == identity, 'budget identity changed')
    check(type(document['entries']) is list, 'budget entries must be an array')
    ids = set()
    for entry in document['entries']:
        validate_entry(entry, limits)
        check(entry['state'] != 'reconciled', 'legacy reconciliation is unsupported')
        check(entry['id'] not in ids, 'duplicate reservation ID')
        ids.add(entry['id'])
    check(sum(e['state'] == 'reserved' for e in document['entries']) <= 1,
          'multiple unresolved reservations')
    return copy.deepcopy(document['entries'])


def evidence_records(records, *, deduplicate=True):
    check(type(records) is list and records, 'termination evidence is required')
    paths = set()
    for record in records:
        check(type(record) is dict and set(record) == {'path', 'sha256'},
              'termination evidence fields')
        text(record['path'], 'evidence path')
        check(record['path'].startswith('/'), 'evidence path must be absolute')
        digest_text(record['sha256'])
        if deduplicate:
            normalized = posixpath.normpath('/' + record['path'].lstrip('/'))
            check(normalized not in paths, 'duplicate evidence path')
            paths.add(normalized)


def _replay(document, limits, identity, expected_head=None, *, snapshot=True):
    check(type(document) is dict and document['schema'] == SCHEMA, 'budget schema')
    check(set(document) == {'schema', 'experiment_id', 'limits_seconds', 'entries',
                            'history', 'history_head'}, 'budget document fields')
    validate_limits(limits)
    check(canonical(document['limits_seconds']) == canonical(limits), 'budget limits changed')
    check(document['experiment_id'] == identity, 'budget identity changed')
    check(type(document['history']) is list, 'budget history must be an array')
    previous = sha256(canonical(header(document)))
    entries = []
    ids = set()
    for index, event in enumerate(document['history'], 1):
        check(type(event) is dict and set(event) == {
            'index', 'kind', 'unix', 'payload', 'previous_sha256', 'sha256'},
              'history event fields')
        check(type(event['index']) is int and event['index'] == index, 'history event order')
        check(event['previous_sha256'] == previous, 'history predecessor hash')
        digest_text(event['sha256'])
        unsigned = {key: value for key, value in event.items() if key != 'sha256'}
        check(sha256(canonical(unsigned)) == event['sha256'], 'history event hash')
        duration(event['unix'], 'event timestamp')
        payload = event['payload']
        check(type(payload) is dict, 'history payload must be an object')
        kind = event['kind']
        if kind == 'migrate':
            check(index == 1 and set(payload) == {
                'source_text', 'source_sha256', 'reviewed_by', 'reason'}, 'migration fields/order')
            text(payload['reviewed_by'], 'migration reviewer')
            text(payload['reason'], 'migration reason')
            check(type(payload['source_text']) is str, 'legacy source text')
            check(sha256(payload['source_text'].encode('utf-8')) == payload['source_sha256'],
                  'legacy source digest')
            entries = legacy(decode(payload['source_text']), limits, identity)
            ids = {entry['id'] for entry in entries}
        elif kind == 'reserve':
            check(set(payload) == {'id', 'bucket', 'output', 'started_unix', 'state',
                                    'reserved_seconds', 'charged_seconds'}, 'reservation fields')
            validate_entry(payload, limits)
            check(payload['state'] == 'reserved' and payload['started_unix'] == event['unix'],
                  'reservation state/timestamp')
            check(payload['id'] not in ids, 'duplicate reservation ID')
            check(not any(e['state'] == 'reserved' for e in entries), 'unresolved reservation')
            total = charged_total(entries)
            used = charged_total(entries, payload['bucket'])
            check(payload['reserved_seconds'] <= min(limits[payload['bucket']] - used,
                                                       limits['total'] - total),
                  'reservation exceeds remaining budget')
            entries.append(copy.deepcopy(payload))
            ids.add(payload['id'])
        elif kind in ('finish', 'finish-adjustment', 'reconcile'):
            fields = {'reservation_id', 'charged_seconds'}
            if kind == 'reconcile':
                fields |= {'reviewed_by', 'reason', 'termination_confirmed', 'termination_evidence',
                           'reviewed_history_head', 'reviewed_ledger_sha256'}
            check(set(payload) == fields, f'{kind} fields')
            matches = [entry for entry in entries if entry['id'] == payload['reservation_id']]
            check(len(matches) == 1, f'{kind} requires an existing reservation')
            entry = matches[0]
            duration(payload['charged_seconds'], 'final charge')
            prior = document['history'][index - 2] if index > 1 else None
            if kind == 'finish':
                check(prior is not None and prior['kind'] == 'reserve' and
                      prior['payload']['id'] == entry['id'],
                      'finish requires its immediately preceding reserve event')
            if kind == 'finish-adjustment':
                check(entry['state'] == 'finished' and prior is not None and
                      prior['kind'] in ('finish', 'finish-adjustment') and
                      prior['payload']['reservation_id'] == entry['id'] and
                      payload['charged_seconds'] >= entry['charged_seconds'],
                      'finish adjustment requires a nondecreasing immediate retry charge')
            else:
                check(entry['state'] == 'reserved', f'{kind} requires an unresolved reservation')
            if kind == 'reconcile':
                text(payload['reviewed_by'], 'reconciliation reviewer')
                text(payload['reason'], 'reconciliation reason')
                check(payload['termination_confirmed'] is True, 'termination must be confirmed')
                check(payload['reviewed_history_head'] == previous, 'stale reconciliation head')
                digest_text(payload['reviewed_ledger_sha256'])
                evidence_records(payload['termination_evidence'])
                entry.update(state='reconciled', reconciled_unix=event['unix'],
                             reconciliation_sha256=event['sha256'])
            else:
                entry.update(state='finished', finished_unix=event['unix'])
            entry['charged_seconds'] = payload['charged_seconds']
        else:
            raise ValueError(f'unknown history event: {kind}')
        previous = event['sha256']
    duration(charged_total(entries), 'cumulative charged duration')
    check(document['history_head'] == previous, 'history head mismatch')
    if expected_head is not None:
        check(expected_head == previous, 'history differs from trusted head')
    if snapshot:
        check(canonical(document['entries']) == canonical(entries),
              'budget snapshot differs from history')
    return entries


def replay(document, limits, identity, expected_head=None):
    return _replay(document, limits, identity, expected_head)


def extends(document, trusted_head):
    digest_text(trusted_head)
    replay(document, document['limits_seconds'], document['experiment_id'])
    heads = {sha256(canonical(header(document)))} | {e['sha256'] for e in document['history']}
    check(trusted_head in heads, 'history does not extend trusted head')


def append(document, kind, payload, unix):
    """Build a candidate without mutating its committed prefix or materialized entries."""
    replay(document, document['limits_seconds'], document['experiment_id'])
    event = {'index': len(document['history']) + 1, 'kind': kind, 'unix': unix,
             'payload': copy.deepcopy(payload), 'previous_sha256': document['history_head']}
    event['sha256'] = sha256(canonical(event))
    candidate = {**document, 'history': document['history'] + [event],
                 'history_head': event['sha256']}
    candidate['entries'] = _replay(candidate, candidate['limits_seconds'],
                                   candidate['experiment_id'], snapshot=False)
    return candidate
