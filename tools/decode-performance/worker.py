"""Fresh-process Phase 9.1 envelope around an unchanged controlled Phase 8.2 worker."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget import atomic_json
from protocol import ROOT, check, filtered_environment, load_protocol, read_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(job):
    if job['identity']['arm'] == 'P':
        return [str(ROOT / 'tools/decode-baseline/.venv/bin/python'), '-I',
                str(ROOT / 'tools/decode-baseline/worker.py')]
    return [job['java_executable'], '--enable-native-access=ALL-UNNAMED',
            '-Djmlx.library.path=' + str(ROOT / 'native/install/lib'),
            '-Djmlx.native.cache.path=' + str(Path(job['legacy_job']['out_dir']) / 'native-cache'),
            '-cp', job['java_classpath'], 'se.alipsa.jmlx.models.BaselineWorker']


def run(path):
    # Must precede any legacy worker start, imports of native packages or JVM initialization.
    check('MLX_DISABLE_COMPILE' not in os.environ, 'MLX_DISABLE_COMPILE is present (even empty)')
    job = read_json(path)
    check(job['schema'] == 'jmlx-decode-performance-worker-job-1', 'worker job schema')
    check(job['envelope_source_sha256'] == digest(Path(__file__)), 'worker envelope source digest')
    check(job['identity']['arm'] in ('B', 'P'), 'only baseline arms are implemented')
    check(job['required_unset_env'] == ['MLX_DISABLE_COMPILE'], 'required environment contract')
    check(job['precision_env'] in ({'MLX_ENABLE_TF32': '0'}, {'MLX_ENABLE_TF32': '1'}),
          'worker precision contract')
    check(os.environ.get('MLX_ENABLE_TF32') == job['precision_env']['MLX_ENABLE_TF32'],
          'worker precision differs from job')
    protocol, _ = load_protocol()
    check(job['protocol_sha256'] == digest(Path(__file__).parent / 'v1/protocol.json'),
          'worker protocol digest')
    legacy = job['legacy_job']
    check(legacy['schema'] == 'jmlx-decode-baseline-job-1' and
          legacy['adapter'] == 'controlled' and legacy['mode'] == 'headline', 'legacy adapter')
    check(legacy['precision_env'] == job['precision_env']['MLX_ENABLE_TF32'], 'legacy precision')
    check(legacy['requests'] == {'first': 1, 'warmups': 5, 'measured': 20}, 'legacy requests')
    check(legacy['timeout_s'] == protocol['limits_seconds']['baseline']['worker'], 'legacy timeout')
    output = Path(legacy['out_dir']).resolve()
    check(output == path.resolve().parent / 'raw', 'legacy output directory')
    legacy_path = output / 'job.json'
    atomic_json(legacy_path, legacy)
    argv = command(job) + [str(legacy_path)]
    result = subprocess.run(argv, check=False)
    raw = output / 'report.json'
    envelope = {'schema': 'jmlx-decode-performance-worker-report-1',
                'job_sha256': digest(path), 'identity': job['identity'],
                'predecessor': job['predecessor'], 'worker_order': job['worker_order'],
                'session': job['session'], 'session_plan_sha256': job['session_plan_sha256'],
                'worker_index': job['worker_index'], 'pid': os.getpid(), 'legacy_command': argv,
                'precision_env': job['precision_env'],
                'compile_environment': {'present': 'MLX_DISABLE_COMPILE' in os.environ,
                                        'value': os.environ.get('MLX_DISABLE_COMPILE')},
                'environment': filtered_environment(),
                'exit_code': result.returncode, 'raw_report': 'raw/report.json',
                'raw_report_sha256': digest(raw) if raw.is_file() else None}
    atomic_json(path.parent / 'worker-report.json', envelope)
    return result.returncode


if __name__ == '__main__':
    try:
        check(len(sys.argv) == 2, 'usage: worker.py <job.json>')
        sys.exit(run(Path(sys.argv[1])))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        sys.exit(1)
