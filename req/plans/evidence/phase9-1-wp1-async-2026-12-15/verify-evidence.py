"""Verify the committed initial WP1 async probe evidence without native execution."""

import hashlib
import json
from pathlib import Path


def verify():
    root = Path(__file__).resolve().parent
    index = json.loads((root / 'index.json').read_text())
    assert index['schema'] == 'jmlx-phase91-async-evidence-1'
    expected = set(index['files']) | {'README.md', 'index.json', 'verify-evidence.py'}
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    assert actual == expected, 'missing or unexpected evidence file'
    for name, pin in index['files'].items():
        path = root / name
        assert not path.is_symlink(), name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pin['sha256'], name
    report = json.loads((root / 'report.json').read_text())
    assert report['head'] == '51a519a5c8cc6729ccbef2b8d87f9d8b07a7c8e9'
    assert report['status'] == 'passed'
    assert report['qualification'] == 'partial-wp1-evidence'
    assert report['default_enablement'] is False
    assert report['compile_environment'] == {'present': False, 'value': None}
    expected_cases = {(p, c) for p in ('1', '0') for c in ('vector', 'inputs', 'output', 'parent')}
    assert len(report['cases']) == len(expected_cases)
    assert {(r['precision'], r['case']) for r in report['cases']} == expected_cases
    assert report['prelaunch_memory']['free_percentage'] == 96
    for row in report['cases']:
        assert row['status'] == 'passed' and row['exit_code'] == 0
        assert row['memory_after']['free_percentage'] == 96
        stdout = (root / f"tf32-{row['precision']}-{row['case']}" / 'stdout.txt').read_text()
        assert f"TF32={row['precision']}; default device GPU" in stdout
        assert f"PHASE91_ASYNC_OK {row['case']} 64" in stdout
    receipt = json.loads((root / 'budget-receipt.json').read_text())
    entry = receipt['entry']
    assert report['reservation_outcome'] == 'finalized'
    assert entry['id'] == report['reservation_id']
    assert entry['state'] == 'finished' and entry['bucket'] == 'shared_other'
    assert entry['reserved_seconds'] == report['reserved_seconds'] == 300
    assert 0 < entry['charged_seconds'] == report['charged_seconds'] < 300
    assert receipt['open_reservations'] == 0
    print('WP1 async evidence verified: eight cases; partial WP1 only.')


if __name__ == '__main__':
    verify()
