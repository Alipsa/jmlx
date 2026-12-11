"""Verify this dated evidence offline; Python 3.9+, no native/Python MLX runtime needed."""

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(condition, message):
    """Keep every integrity check active under -O and PYTHONOPTIMIZE."""
    if not condition:
        raise SystemExit('FAILED: ' + str(message))


def verify():
    sums = {}
    for line in (HERE / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        digest, name = line.split('  ', 1)
        check(name not in sums, f'duplicate entry: {name}')
        sums[name] = digest
    check(sums, 'SHA256SUMS has entries')
    check('verify-evidence.py' in sums, 'verify-evidence.py is pinned')
    actual = sorted(p.name for p in HERE.iterdir()
                    if p.is_file() and p.name != 'SHA256SUMS')
    expected = sorted(sums)
    check(actual == expected, f'file set mismatch: {actual} != {expected}')
    for name, digest in sorted(sums.items()):
        data = (HERE / name).read_bytes()
        check(hashlib.sha256(data).hexdigest() == digest, f'SHA-256: {name}')
    print('VERIFIED phase9-1-wp0-qualification-2026-12-09 evidence')


if __name__ == '__main__':
    verify()