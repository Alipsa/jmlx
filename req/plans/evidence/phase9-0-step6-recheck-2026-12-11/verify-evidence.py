"""Verify this dated evidence offline; Python 3.9+, no native/Python MLX runtime needed."""

from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import posixpath
import re

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def check(condition, message):
    """Keep every integrity check active under -O and PYTHONOPTIMIZE."""
    if not condition:
        raise SystemExit('FAILED: ' + str(message))


def text(path):
    return path.read_text(encoding='utf-8')


def document(path):
    return json.loads(text(path))


def repo_path(name):
    return REPO.joinpath(*PurePosixPath(name).parts)


def check_pin(path, pin):
    data = path.read_bytes()
    check(len(data) == pin['bytes'], f'byte count: {path.name}')
    check(hashlib.sha256(data).hexdigest() == pin['sha256'], f'SHA-256: {path.name}')


def verify():
    manifest = {}
    for line in text(HERE / 'SHA256SUMS').splitlines():
        digest, name = line.split('  ', 1)
        check(name not in manifest, f'duplicate manifest entry: {name}')
        parsed = PurePosixPath(name)
        check(not parsed.is_absolute() and '..' not in parsed.parts,
              f'non-relative manifest entry: {name}')
        manifest[name] = digest
    actual = {path.relative_to(HERE).as_posix() for path in HERE.rglob('*')
              if path.is_file() and path != HERE / 'SHA256SUMS'}
    check(actual == set(manifest), f'file set mismatch: {actual ^ set(manifest)}')
    for name, digest in manifest.items():
        data = HERE.joinpath(*PurePosixPath(name).parts).read_bytes()
        check(hashlib.sha256(data).hexdigest() == digest, f'SHA-256: {name}')

    query = document(HERE / 'pairing-check.json')
    for pin in query['retainedFiles']:
        check_pin(HERE / pin['path'], pin)
    pypi = document(HERE / query['pypi']['retainedFile'])
    latest = pypi['info']['version']
    check(latest == query['pypi']['latestVersion'], 'latest PyPI version')
    wheels = [{'filename': w['filename'], 'bytes': w['size'],
               'sha256': w['digests']['sha256'], 'url': w['url'],
               'uploadedAt': w['upload_time_iso_8601']} for w in pypi['urls']]
    check(query['pypi']['wheels'] == wheels, 'PyPI wheel extraction')
    refs = dict(line.split()[::-1] for line in text(HERE / 'mlx-c-tags.txt').splitlines())
    tags = {ref.removeprefix('refs/tags/') for ref in refs if not ref.endswith('^{}')}
    rows = query['mlxC']['tagCMakeQueries']
    check(len(rows) == query['mlxC']['tagCount'] == len(tags), 'tag count')
    check({row['tag'] for row in rows} == tags, 'tag set')
    for row in rows:
        ref = 'refs/tags/' + row['tag']
        check(row['refObject'] == refs[ref], f'tag object: {ref}')
        check(row['commit'] == refs.get(ref + '^{}', refs[ref]), f'peeled commit: {ref}')
        source_url = ('https://raw.githubusercontent.com/ml-explore/mlx-c/'
                      + row['commit'] + '/CMakeLists.txt')
        check(row['source'] == source_url, f'immutable source URL: {ref}')
        source = HERE / row['retainedFile']
        check_pin(source, row)
        check(re.findall(r'GIT_TAG\s+v([0-9.]+)', text(source)) == [row['mlxVersion']],
              f'MLX version: {ref}')
    matches = [row['tag'] for row in rows if row['mlxVersion'] == latest]
    check(query['mlxC']['matchingTagsForLatestWheel'] == matches, 'matching tag extraction')
    check(query['decision'] == 'retain-current-tagged-pair' and not matches,
          'retained-pair decision')
    check(query['purpose'] == 'step-6-closing-recheck', 'record purpose')
    check(text(HERE / 'mlx-c-main-ref.txt').split()[0] == query['mlxC']['main']['commit'],
          'main ref')
    check(re.findall(r'GIT_TAG\s+v([0-9.]+)', text(HERE / 'mlx-c-main-CMakeLists.txt'))
          == [query['mlxC']['main']['mlxVersion']], 'main MLX version')
    current = query['currentPair']
    check(any(row['commit'] == current['mlxCCommit']
              and row['mlxVersion'] == current['mlxMetalVersion'] for row in rows),
          'retained pair matches tagged source')
    check(query['checkoutCleanAtStart'], 'initial pairing checkout clean')
    check(query['dependencyCheck']['exitCode'] == 0, 'dependency report exit')
    check('WARNING:' not in text(HERE / 'dependency-report.txt'), 'dependency report warnings')

    runtime = document(HERE / 'runtime-identity.json')
    check(runtime['pairingRepositoryBaseline'] == query['repositoryBaseline'],
          'runtime record references the pairing capture')
    check(runtime['repositoryBaseline'] == query['repositoryBaseline'],
          'shared repository baseline')
    check(runtime['repositoryTree'] == query['repositoryTree'],
          'shared repository tree')
    dependency = query['dependencyCheck']
    timeline = [('query start', query['queryStartedAt']),
                ('dependency start', dependency['startedAt']),
                ('dependency end', dependency['completedAt']),
                ('query end', query['queryCompletedAt']),
                ('runtime capture', runtime['capturedAt'])]
    for (first_label, first), (second_label, second) in zip(timeline, timeline[1:]):
        check(datetime.fromisoformat(first) <= datetime.fromisoformat(second),
              f'capture timeline order: {first_label} after {second_label}')
    for name in runtime['cleanStatusFiles']:
        check((HERE / name).read_bytes() == b'', f'clean status: {name}')
    check(len(runtime['cleanStatusFiles']) == 3, 'all clean status boundaries retained')
    check(runtime['build']['exitCode'] == 0, 'identity build exit')
    classes = document(HERE / runtime['compiledClasses']['retainedFile'])
    check(len(classes) == runtime['compiledClasses']['count'] > 0, 'compiled class count')
    check(len({entry['path'] for entry in classes}) == len(classes), 'unique compiled classes')
    for entry in classes:
        check(entry['path'].endswith('.class') and entry['bytes'] > 0
              and re.fullmatch('[0-9a-f]{64}', entry['sha256']), 'compiled class identity')
    check_pin(HERE / runtime['jdkRelease']['path'], runtime['jdkRelease'])
    check(re.fullmatch('[0-9a-f]{64}', runtime['libjvm']['sha256']), 'libjvm identity')
    staged = {PurePosixPath(pin['path']).name: pin for pin in runtime['stagedFiles']}
    check_pin(HERE / 'native-pin.properties', staged['native-pin.properties'])
    properties = dict(line.split('=', 1)
                      for line in text(HERE / 'native-pin.properties').splitlines())
    check(properties == {'mlxMetalVersion': current['mlxMetalVersion'],
                         'mlxcCommit': current['mlxCCommit']}, 'staged pin')
    check({run['MLX_ENABLE_TF32'] for run in runtime['nativeProbeRuns']} == {'0', '1'},
          'requested environment settings')
    for run in runtime['nativeProbeRuns']:
        check(run['exitCode'] == 0, 'native identity probe exit')
        path = repo_path(run['output']['path'])
        check_pin(path, run['output'])
        output = text(path)
        check('probe.result=[2.0, 4.0, 6.0]' in output, 'tiny add output')
        check('MLX_ENABLE_TF32=' + run['MLX_ENABLE_TF32'] in output, 'printed setting')
        loaded = run['loadedLibraries']
        expected_names = {'libmlxc.dylib', 'libmlx.dylib', 'libjaccl.dylib'}
        check({PurePosixPath(pin['path']).name for pin in loaded} == expected_names,
              'dyld library set')
        native_dir = next(arg.split('=', 1)[1] for arg in run['command']
                          if arg.startswith('-Djmlx.library.path='))
        for pin in loaded:
            name = PurePosixPath(pin['path']).name
            check(pin == staged[name], 'file identity at dyld-reported path')
            check('loaded.image=' + posixpath.join(native_dir, name) in output,
                  f'dyld path: {name}')
    python = runtime['historicalPythonEnvironment']
    check(python['exitCode'] == 0, 'Python environment verification exit')
    check_pin(repo_path(python['output']['path']), python['output'])
    check(text(repo_path(python['output']['path'])).endswith('VERIFIED\n'), 'Python result')
    for pin in runtime['retainedInputs']:
        if pin['path'].startswith(HERE.relative_to(REPO).as_posix() + '/'):
            check_pin(repo_path(pin['path']), pin)
    representation = document(HERE / 'normalization.json')
    for entry in representation['files']:
        check_pin(HERE / entry['path'], entry['normalized'])
    for name in manifest:
        check(not re.search(rb'/Users/[A-Za-z0-9_.-]+/', (HERE / name).read_bytes()),
              f'private path: {name}')
    print(f'VERIFIED {len(manifest)} retained files, {len(rows)} tag queries, '
          'native startup runs under both settings and Python verification')


if __name__ == '__main__':
    verify()
