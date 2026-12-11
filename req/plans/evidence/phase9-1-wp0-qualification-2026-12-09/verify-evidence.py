"""Verify this dated evidence offline; Python 3.9+, no native/Python MLX runtime needed."""

import hashlib
import json
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]

POLICY_MODE = {0: 'off', 1: 'on'}


def check(condition, message):
    """Keep every integrity check active under -O and PYTHONOPTIMIZE."""
    if not condition:
        raise SystemExit('FAILED: ' + str(message))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_path(name):
    parsed = PurePosixPath(name)
    check(not parsed.is_absolute() and '..' not in parsed.parts,
          f'non-relative repo path: {name}')
    return REPO.joinpath(*parsed.parts)


def load_sums(path):
    sums = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        entry, name = line.split('  ', 1)
        check(name not in sums, f'duplicate manifest entry: {name}')
        parsed = PurePosixPath(name)
        check(not parsed.is_absolute() and '..' not in parsed.parts,
              f'non-relative manifest entry: {name}')
        sums[name] = entry
    return sums


def verify():
    # Directory manifest: exact file set (nested files included) + digests.
    manifest = load_sums(HERE / 'SHA256SUMS')
    check(manifest, 'SHA256SUMS has entries')
    check('verify-evidence.py' in manifest, 'verify-evidence.py is pinned')
    actual = {p.relative_to(HERE).as_posix() for p in HERE.rglob('*')
              if p.is_file() and p != HERE / 'SHA256SUMS'}
    check(actual == set(manifest), f'file set mismatch: {actual ^ set(manifest)}')
    for name, entry in sorted(manifest.items()):
        check(digest(HERE / name) == entry, f'SHA-256: {name}')

    # The committed copy of the operator archive's 30-entry manifest.
    archive = load_sums(HERE / 'archive-captures-SHA256SUMS.txt')
    check(len(archive) == 30, f'archive manifest entry count: {len(archive)}')
    reports = sorted(name for name in archive if name.startswith('reports/'))
    check(len(reports) == 6, f'six reports in the archive manifest: {len(reports)}')

    # Cross-links: each report's digest equals its archive-manifest entry;
    # each report stays bound to the committed policy file it qualified
    # against; each report's recorded Java/Python capture digests equal the
    # archive manifest's captures/ entries. No archive access needed.
    for name in reports:
        report = json.loads((HERE / PurePosixPath(name).name)
                            .read_text(encoding='utf-8'))
        case = report['case']
        check(case and report['precision'] in POLICY_MODE, f'report identity: {name}')
        suffix = f'-tf32-{POLICY_MODE[report["precision"]]}'
        evidence = report['evidence_sha256']
        policy = repo_path('tools/decode-performance/policies/'
                           + case + suffix + '.json')
        check(policy.is_file(), f'policy file missing: {name}')
        check(digest(policy) == evidence['policy'], f'policy binding: {name}')
        for runtime in ('java', 'python'):
            capture = f'captures/{case}{suffix}-{runtime}.json'
            check(capture in archive, f'capture entry: {capture}')
            check(archive[capture] == evidence[runtime],
                  f'capture binding: {name} {runtime}')
        check(archive[name] == digest(HERE / PurePosixPath(name).name),
              f'report digest vs archive manifest: {name}')

    print('VERIFIED phase9-1-wp0-qualification-2026-12-09 evidence')


if __name__ == '__main__':
    verify()