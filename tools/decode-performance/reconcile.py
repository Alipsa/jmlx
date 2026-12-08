"""Inspect/audit reservation history or apply an explicitly reviewed migration/reconciliation."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget import Budget
import journal
from launcher import canonical_ledger
from protocol import check, load_protocol


def inspect(path, expected_head=None, contains_head=None):
    protocol, _ = load_protocol()
    path = Path(path).expanduser().resolve()
    check(path.is_file(), 'budget ledger does not exist')
    if path == canonical_ledger(protocol):
        with Budget(path, protocol['reservation_budget_seconds'],
                    protocol['budget_ledger']['id']):
            return inspect_source(path.read_bytes(), protocol, expected_head, contains_head)
    return inspect_source(path.read_bytes(), protocol, expected_head, contains_head)


def inspect_source(source, protocol, expected_head=None, contains_head=None):
    """Validate one byte snapshot without touching the ledger or its directory."""
    document = journal.decode(source)
    limits = protocol['reservation_budget_seconds']
    identity = protocol['budget_ledger']['id']
    legacy = document['schema'] == journal.LEGACY_SCHEMA
    if legacy:
        journal.legacy(document, limits, identity)
        check(expected_head is None and contains_head is None,
              'legacy ledger has no verifiable history head')
    else:
        journal.replay(document, limits, identity, expected_head)
        if contains_head is not None:
            journal.extends(document, contains_head)
    return {'schema': 'jmlx-decode-performance-budget-inspection-1',
            'ledger_schema': document['schema'], 'experiment_id': identity,
            'ledger_sha256': journal.sha256(source),
            'history_head': document.get('history_head'),
            'history_events': len(document.get('history', [])),
            'legacy_migration_required': legacy, 'entries': document['entries'],
            'limits_seconds': limits,
            'remaining_seconds': {bucket: limit - sum(
                entry['charged_seconds'] for entry in document['entries']
                if bucket == 'total' or entry['bucket'] == bucket)
                for bucket, limit in limits.items()},
            'charged_seconds': sum(entry['charged_seconds'] for entry in document['entries'])}


def apply(path, kind):
    spec = journal.decode(Path(path).read_bytes())
    protocol, _ = load_protocol()
    common = {'schema', 'ledger', 'expected_ledger_sha256', 'reviewed_by', 'reason'}
    required = (common if kind == 'migrate' else common | {
        'expected_history_head', 'reservation_id', 'charged_seconds', 'termination_confirmed',
        'termination_evidence'})
    check(type(spec) is dict and set(spec) == required, f'{kind} spec fields')
    schema = ('jmlx-decode-performance-migration-1' if kind == 'migrate'
              else 'jmlx-decode-performance-reconciliation-1')
    check(spec['schema'] == schema, f'{kind} spec schema')
    journal.digest_text(spec['expected_ledger_sha256'])
    ledger = Path(spec['ledger']).expanduser().resolve()
    check(ledger == canonical_ledger(protocol), 'ledger must equal protocol account ledger path')
    check(ledger.is_file(), 'budget ledger does not exist')
    with Budget(ledger, protocol['reservation_budget_seconds'],
                protocol['budget_ledger']['id']) as log:
        source = log.path.read_bytes()
        check(journal.sha256(source) == spec['expected_ledger_sha256'],
              'stale reviewed ledger digest')
        if kind == 'migrate':
            log.migrate(source, spec['reviewed_by'], spec['reason'])
        else:
            journal.digest_text(spec['expected_history_head'])
            payload = {key: spec[key] for key in ('reviewed_by', 'reason', 'reservation_id',
                                                 'charged_seconds', 'termination_confirmed',
                                                 'termination_evidence')}
            payload.update(reviewed_history_head=spec['expected_history_head'],
                           reviewed_ledger_sha256=spec['expected_ledger_sha256'])
            log.reconcile(payload)
        return {'schema': 'jmlx-decode-performance-budget-receipt-1', 'action': kind,
                'ledger_sha256': journal.sha256(log.path.read_bytes()),
                'history_head': log.document['history_head'],
                'history_events': len(log.document['history']),
                'experiment_id': log.identity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    audit = commands.add_parser('inspect')
    audit.add_argument('ledger', type=Path)
    audit.add_argument('--expect-head')
    audit.add_argument('--contains-head')
    for kind in ('migrate', 'reconcile'):
        commands.add_parser(kind).add_argument('spec', type=Path)
    args = parser.parse_args()
    try:
        value = (inspect(args.ledger, args.expect_head, args.contains_head)
                 if args.command == 'inspect'
                 else apply(args.spec, args.command))
        print(json.dumps(value, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f'FAILED: {exc}\n')


if __name__ == '__main__':
    main()
