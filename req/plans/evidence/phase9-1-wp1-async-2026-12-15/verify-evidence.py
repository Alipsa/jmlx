"""Verify WP1 async probe evidence without native execution, including under python -O."""

import hashlib
import json
from pathlib import Path
import re

REQUIRED_FILES = {
    'tools/decode-performance/async_probe.py',
    'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91AsyncProbe.java',
    'native/install/lib/native-pin.properties',
    'native/install/lib/libmlx.dylib',
    'native/install/lib/libmlxc.dylib',
    'native/install/lib/mlx.metallib',
    'native/scratch/mlx-c/mlx/c/vector.cpp',
    'native/scratch/mlx-c/mlx/c/transforms.cpp',
    'native/scratch/mlx-release-audit/mlx/transforms.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/metal/eval.cpp',
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def verify(root=None, producer='51a519a5c8cc6729ccbef2b8d87f9d8b07a7c8e9',
           require_compiled=False):
    root = Path(__file__).resolve().parent if root is None else Path(root)
    index = json.loads((root / 'index.json').read_text())
    check(index['schema'] == 'jmlx-phase91-async-evidence-1', 'evidence index schema')
    expected = set(index['files']) | {'README.md', 'index.json', 'verify-evidence.py'}
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    check(actual == expected, 'missing or unexpected evidence file')
    for name, pin in index['files'].items():
        path = root / name
        check(not path.is_symlink(), name)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == pin['sha256'], name)
    report = json.loads((root / 'report.json').read_text())
    check(report['head'] == producer, 'producer commit')
    check(report['status'] == 'passed', 'probe run did not pass')
    check(report['qualification'] == 'partial-wp1-evidence', 'qualification overclaim')
    check(report['default_enablement'] is False, 'default enablement overclaim')
    check(report['compile_environment'] == {'present': False, 'value': None},
          'inherited compile environment')
    check(set(report['file_sha256']) == REQUIRED_FILES, 'source/native digest file set')
    for name, value in report['file_sha256'].items():
        check(sha256(value), f'missing or invalid source/native digest: {name}')
    if require_compiled:
        compiled = report['compiled_identity']
        check(sha256(compiled['probe_class_sha256']), 'compiled probe digest missing')
        for entry in compiled['entries']:
            if entry['kind'] == 'jar':
                check(sha256(entry['sha256']), 'classpath jar digest missing')
            elif entry['kind'] == 'class-directory':
                check(sha256(entry['classes_sha256']), 'class directory digest missing')
                check(type(entry['class_count']) is int and entry['class_count'] >= 0,
                      'invalid class count')
            else:
                check(entry['kind'] == 'absent-directory', 'unknown classpath entry kind')
        for module in ('jmlx-core', 'jmlx-ffi'):
            check(any((e['path'].endswith(module + '/build/classes/java/main')
                       and e.get('class_count', 0) > 0)
                      or (e['kind'] == 'jar' and Path(e['path']).name.startswith(module + '-')
                          and not e['path'].endswith('-test-fixtures.jar'))
                      for e in compiled['entries']), f'compiled main classes/jar missing: {module}')
    expected_cases = {(p, c) for p in ('1', '0') for c in ('vector', 'inputs', 'output', 'parent')}
    check(len(report['cases']) == len(expected_cases), 'case count')
    check({(r['precision'], r['case']) for r in report['cases']} == expected_cases, 'case set')
    check(report['prelaunch_memory']['free_percentage'] >= 50, 'prelaunch memory gate')
    for row in report['cases']:
        check(row['status'] == 'passed' and row['exit_code'] == 0, 'case did not pass')
        check(row['memory_after']['free_percentage'] >= 40, 'in-run memory floor')
        stdout = (root / f"tf32-{row['precision']}-{row['case']}" / 'stdout.txt').read_text()
        check(f"TF32={row['precision']}; default device GPU" in stdout, 'GPU/precision marker')
        check(f"PHASE91_ASYNC_OK {row['case']} 64" in stdout, 'completion marker')
    receipt = json.loads((root / 'budget-receipt.json').read_text())
    entry = receipt['entry']
    check(report['reservation_outcome'] == 'finalized', 'reservation not finalized')
    check(entry['id'] == report['reservation_id'], 'reservation identity')
    check(entry['state'] == 'finished' and entry['bucket'] == 'shared_other', 'ledger disposition')
    check(entry['reserved_seconds'] == report['reserved_seconds'] == 300, 'reserved allowance')
    check(0 < entry['charged_seconds'] == report['charged_seconds'] < 300, 'elapsed charge')
    check(receipt['open_reservations'] == 0, 'open reservations at inspection')
    print('WP1 async evidence verified: eight cases; partial WP1 only.')


if __name__ == '__main__':
    verify()
