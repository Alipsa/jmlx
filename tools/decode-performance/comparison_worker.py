"""Fresh-process envelope for Phase 9.1 five-worker comparison arms (Python 3.9+).

Java arms B/A/C/AC run se.alipsa.jmlx.models.ComparisonWorker (production-pipeline adapter); arm P
runs the frozen Python controlled worker tools/decode-baseline/worker.py. Both inner jobs write into
<worker-dir>/raw as job.json, report.json, worker-claim and worker-ready, so every arm produces the
same file layout. Never imports MLX or starts native work on the supervisor process.
"""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget import atomic_json
from comparison_metrics import ARM_OPTIONS, CONTRACT_SHA256
from protocol import ROOT, check, filtered_environment, load_protocol, read_json

JOB_SCHEMA = 'jmlx-decode-performance-comparison-worker-job-1'
REPORT_SCHEMA = 'jmlx-decode-performance-comparison-worker-report-1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(job):
    inner_path = Path(job['inner_job']['out_dir']) / 'job.json'
    if job['identity']['arm'] == 'P':
        return [str(ROOT / 'tools/decode-baseline/.venv/bin/python'), '-I',
                str(ROOT / 'tools/decode-baseline/worker.py'), str(inner_path)]
    return [job['java_executable'], '--enable-native-access=ALL-UNNAMED',
            '-Djmlx.library.path=' + str(ROOT / 'native/install/lib'),
            '-Djmlx.native.cache.path=' + str(Path(job['inner_job']['out_dir']) / 'native-cache'),
            '-cp', job['java_classpath'], 'se.alipsa.jmlx.models.ComparisonWorker', str(inner_path)]


def run(path):
    check('MLX_DISABLE_COMPILE' not in os.environ,
          'MLX_DISABLE_COMPILE is present (even empty)')
    job = read_json(path)
    check(job['schema'] == JOB_SCHEMA, 'comparison worker job schema')
    check(job['envelope_source_sha256'] == digest(Path(__file__)),
          'comparison worker envelope source digest')
    arm = job['identity']['arm']
    check(arm in ('B', 'A', 'C', 'AC', 'P'), 'comparison arm must be B, A, C, AC or P')
    check(job['options'] == ARM_OPTIONS.get(arm), 'outer arm options mirror check')
    check(job['required_unset_env'] == ['MLX_DISABLE_COMPILE'], 'required environment contract')
    check(job['precision_env'] in ({'MLX_ENABLE_TF32': '0'}, {'MLX_ENABLE_TF32': '1'}),
          'worker precision contract')
    check(os.environ.get('MLX_ENABLE_TF32') == job['precision_env']['MLX_ENABLE_TF32'],
          'worker precision differs from job')
    check(job['metric_contract_sha256'] == CONTRACT_SHA256, 'comparison metric contract pin')
    protocol, workloads = load_protocol()
    check(job['protocol_sha256'] == digest(Path(__file__).parent / 'v1/protocol.json'),
          'worker protocol digest')

    inner = job['inner_job']
    output = Path(inner['out_dir']).resolve()
    check(output == path.resolve().parent / 'raw', 'inner output directory must be sibling raw')
    tf32 = job['precision_env']['MLX_ENABLE_TF32']
    if arm == 'P':
        check(inner['schema'] == 'jmlx-decode-baseline-job-1' and
              inner['adapter'] == 'controlled' and inner['mode'] == 'headline', 'Python P job')
        check(inner['requests'] == {'first': 1, 'warmups': 5, 'measured': 20},
              'Python P request counts')
        # Frozen Python worker.py rejects any timeout_s != manifest run_policy.worker_timeout_s
        # (1800 s). Its internal watchdog therefore stays 1800 s, strictly inside the outer
        # comparison worker deadline of 3600 s enforced by the launcher process group.
        check(inner['timeout_s'] == workloads['run_policy']['worker_timeout_s'],
              'Python P inner timeout must equal frozen manifest worker_timeout_s')
        check(inner['precision_env'] == tf32, 'Python P inner precision')
    else:
        check(inner['schema'] == 'jmlx-decode-comparison-job-1' and
              inner['adapter'] == 'production-pipeline' and inner['mode'] == 'headline',
              'Java production-pipeline inner job')
        check(inner['arm'] == arm and inner['requests'] == {'first': 1, 'warmups': 5, 'measured': 20},
              'Java inner arm/request counts')
        check(inner['emitted_tokens'] == 128 and
              inner['timeout_s'] == protocol['limits_seconds']['comparison']['worker'] and
              inner['precision_env'] == tf32, 'Java inner token/timeout/precision contract')
        check(inner['git_sha'] == job['git_sha'] and inner['metric_contract_sha256'] == CONTRACT_SHA256,
              'Java inner source/contract identity')

    inner_path = output / 'job.json'
    atomic_json(inner_path, inner)
    argv = command(job)
    result = subprocess.run(argv, check=False)
    raw = output / 'report.json'
    envelope = {'schema': REPORT_SCHEMA, 'job_sha256': digest(path), 'identity': job['identity'],
                'predecessor': job['predecessor'], 'worker_order': job['worker_order'],
                'session': job['session'], 'session_plan_sha256': job['session_plan_sha256'],
                'worker_index': job['worker_index'], 'pid': os.getpid(), 'command': argv,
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
        check(len(sys.argv) == 2, 'usage: comparison_worker.py <job.json>')
        sys.exit(run(Path(sys.argv[1])))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        sys.exit(1)
