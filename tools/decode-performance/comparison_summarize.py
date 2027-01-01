"""Recompute Phase 9.1 five-worker comparison summaries from exact producer evidence.

Independent of comparison_launcher/comparison_worker on purpose (restatements pinned together by
tests, like summarize.py restating the baseline excluded-cell set). Never modifies evidence roots
or launches workers. Tool outputs keep qualification_status='pending' and default_enablement=False:
default decisions belong to the owner review under plan section 7, never to transport completion.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comparison_metrics import (
    ARM_OPTIONS, CONTRACT_SHA256, MEMORY_DEFINITIONS, MEMORY_METRICS, TIMING_METRICS,
    load_contract, java_only_pairing, worker_metrics,
)
from metrics import number, paired_comparison, quantiles, spread
from protocol import HERE, ROOT, check, load_protocol, read_json, session_plan

LAUNCH_SCHEMA = 'jmlx-decode-performance-comparison-launch-1'
JOB_SCHEMA = 'jmlx-decode-performance-comparison-worker-job-1'
ENVELOPE_SCHEMA = 'jmlx-decode-performance-comparison-worker-report-1'
REPORT_SCHEMA = 'jmlx-decode-performance-comparison-session-report-1'
SUMMARY_SCHEMA = 'jmlx-decode-performance-comparison-summary-1'
EVALUATION_SCHEMA = 'jmlx-decode-performance-comparison-evaluation-1'
THRESHOLDS_SCHEMA = 'jmlx-decode-performance-comparison-thresholds-1'
JAVA_ARMS = ('B', 'A', 'C', 'AC')
ALL_ARMS = ('B', 'A', 'C', 'AC', 'P')
GATED_REGRESSION_METRICS = ('ttft_s', 'full_generation_s') + MEMORY_METRICS

SUMMARY_SOURCES = ('comparison_summarize.py', 'comparison_metrics.py',
                   'metrics.py', 'protocol.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            check(key not in result, f'duplicate JSON key: {key}')
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f'nonfinite JSON value: {value}')

    def finite_float(value):
        result = float(value)
        check(math.isfinite(result), f'nonfinite JSON value: {value}')
        return result

    check(not path.is_symlink(), f'evidence symlink: {path.name}')
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=object_pairs,
                      parse_constant=invalid, parse_float=finite_float)


def same(value, expected, name):
    check(json.dumps(value, sort_keys=True, allow_nan=False) ==
          json.dumps(expected, sort_keys=True, allow_nan=False), name)


def expected_workers(protocol, workloads, purpose, session, precision, scope):
    """Independent restatement of launcher's frozen plan + whole-cell selection."""
    check(purpose in ('comparison', 'pilot'), 'purpose must be comparison or pilot')
    plan = session_plan(protocol, workloads, 'comparison', session, precision,
                        check_environment=False)
    full = plan['workers']
    cell_names = []
    for worker in full:
        if worker['identity']['cell'] not in cell_names:
            cell_names.append(worker['identity']['cell'])
    per_cell = len(full) // len(cell_names)
    check(per_cell == 30, 'frozen comparison cell must have 30 workers')

    if purpose == 'pilot':
        check('pilot_cell' in scope and isinstance(scope['pilot_cell'], str) and scope['pilot_cell'],
              'pilot requires pilot_cell')
        check(scope.get('cells') is None, 'pilot forbids cells')
        check(scope['pilot_cell'] in cell_names, 'pilot_cell must be a frozen plan cell')
        selected = [w for w in full if w['identity']['cell'] == scope['pilot_cell']]
        full_scope = False
    else:
        check(scope.get('pilot_cell') is None, 'comparison forbids pilot_cell')
        if scope.get('cells') is None:
            selected = full
            full_scope = True
        else:
            cells = scope['cells']
            check(type(cells) is list and cells and all(type(c) is str for c in cells),
                  'cells must be nonempty list of names')
            check(len(set(cells)) == len(cells) and set(cells) <= set(cell_names),
                  'cells must be unique frozen plan cells')
            selected = [w for w in full if w['identity']['cell'] in set(cells)]
            check(len(selected) == 30 * len(cells), 'cells must select whole cells')
            full_scope = len(selected) == len(full)
    previous = None
    for worker in selected:
        worker['predecessor'] = previous
        previous = worker['identity']
    plan['workers'] = selected
    plan['purpose'] = purpose
    plan['full_scope'] = full_scope
    return plan, full_scope


ATOMIC_TMP_RE = re.compile(r'^[A-Za-z0-9.-]+\.[0-9a-f]{32}\.tmp$')
JAVA_REPORT_TMP_RE = re.compile(r'^\.report-[0-9]+\.tmp$')
PY_REPORT_TMP_RE = re.compile(r'^report\.json\.tmp\.[0-9]+$')


def failed_temp_file(relative):
    """Allow only atomic-write leftover temp names inside a failed worker's own directories."""
    parent, _, name = relative.rpartition('/')
    if parent.endswith('/raw'):
        worker_dir = parent[:-4]
        if JAVA_REPORT_TMP_RE.match(name) or PY_REPORT_TMP_RE.match(name):
            return worker_dir
        return worker_dir if ATOMIC_TMP_RE.match(name) else None
    return parent if ATOMIC_TMP_RE.match(name) else None


def inventory(root, report):
    """Exact file set for complete workers; bounded optional set (plus temp remnants) for failed."""
    required = {'launch.json', 'plan.json', 'session-report.json'}
    allowed = set(required)
    allowed_dirs = set()
    failed_workers = set()
    for index, record in enumerate(report['workers']):
        worker = f'worker-{index:03d}'
        if record['status'] == 'not-started':
            continue
        base = (f'{worker}/job.json', f'{worker}/stdout.txt', f'{worker}/stderr.txt')
        raw_names = ('job.json', 'report.json', 'worker-claim', 'worker-ready')
        optional = [f'{worker}/{name}' for name in
                    ('host-before.json', 'host-after.json', 'worker-report.json')]
        optional += [f'{worker}/raw/{name}' for name in raw_names]
        allowed.update(base)
        allowed.update(optional)
        allowed_dirs.update((worker, f'{worker}/raw'))
        if record['status'] == 'transport-complete':
            required.update(base)
            required.update(optional)
        else:
            failed_workers.add(worker)

    files = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root).as_posix()
        check(not path.is_symlink(), f'evidence symlink: {relative}')
        if path.is_file():
            if relative not in allowed:
                owner = failed_temp_file(relative)
                check(owner in failed_workers,
                      f'unknown evidence file: {relative}')
            files[relative] = digest(path)
        else:
            check(path.is_dir() and relative in allowed_dirs,
                  f'unknown evidence directory or special file: {relative}')
    missing = required - files.keys()
    check(not missing, f'missing evidence files: {", ".join(sorted(missing))}')
    return files


def recorded_path(value):
    check(type(value) is str and value.strip(), 'recorded path must be a nonempty string')
    path = PurePosixPath(value)
    check(path.is_absolute() and '..' not in path.parts, 'recorded path must be absolute')
    return value


def verify_java_inner(inner, scheduled, job, limits, tf32, manifest_sha, contract_sha):
    case, length = scheduled['identity']['cell'].split('/')
    arm = scheduled['identity']['arm']
    check(inner['schema'] == 'jmlx-decode-comparison-job-1' and
          inner['adapter'] == 'production-pipeline' and inner['mode'] == 'headline' and
          inner['arm'] == arm and inner['case'] == case and inner['prompt_length'] == int(length) and
          inner['emitted_tokens'] == 128 and inner['requests'] ==
          {'first': 1, 'warmups': 5, 'measured': 20} and inner['timeout_s'] == limits['worker'] and
          inner['precision_env'] == tf32 and inner['prompt_sha256'] == scheduled['prompt_sha256'] and
          inner['manifest_sha256'] == manifest_sha and
          inner['metric_contract_sha256'] == contract_sha and inner['git_sha'] == job['git_sha'],
          'Java inner job contract')


def verify_python_inner(inner, scheduled, job, limits, tf32, manifest_sha, baseline_timeout):
    case, length = scheduled['identity']['cell'].split('/')
    check(inner['schema'] == 'jmlx-decode-baseline-job-1' and
          inner['adapter'] == 'controlled' and inner['mode'] == 'headline' and
          inner['case'] == case and inner['prompt_length'] == int(length) and
          inner['requests'] == {'first': 1, 'warmups': 5, 'measured': 20} and
          inner['timeout_s'] == baseline_timeout and inner['precision_env'] == tf32 and
          inner['manifest_sha256'] == manifest_sha and
          inner['manifest_path'].endswith('tools/decode-baseline/workloads.json'),
          'Python P inner job contract')


def markers(directory, worker):
    pid = worker['pid']
    check(type(pid) is int and pid > 0, 'raw worker PID')
    for name in ('worker-claim', 'worker-ready'):
        marker = read(directory / 'raw' / name)
        fields = {'pid', 'utc'} if name == 'worker-claim' else {'pid', 'utc', 'adapter', 'case'}
        check(type(marker) is dict and set(marker) == fields and
              type(marker['pid']) is int and marker['pid'] == pid and
              type(marker['utc']) is str and marker['utc'].strip(), f'invalid raw {name}')
        if name == 'worker-ready':
            check(marker['adapter'] == worker['adapter'] and
                  marker['case'] == worker['case'], 'raw worker-ready identity')


def summarize(root):
    root = Path(root).resolve()
    protocol, workloads = load_protocol()
    contract = load_contract()
    launch, plan, report = (read(root / name) for name in
                            ('launch.json', 'plan.json', 'session-report.json'))
    check(launch['schema'] == LAUNCH_SCHEMA, 'comparison launch schema')
    check(plan.get('schema') == 'jmlx-decode-performance-session-plan-1' and
          plan.get('kind') == 'comparison', 'comparison session plan schema/kind')
    check(report.get('schema') == REPORT_SCHEMA and
          report.get('qualification_status') == 'pending' and
          report.get('default_enablement') is False and report.get('purpose') == launch['purpose'],
          'comparison session report schema/qualification')
    check(plan.get('qualification_status') == 'pending' and
          plan.get('default_enablement') is False and plan.get('purpose') == launch['purpose'],
          'plan qualification/purpose')

    expected, full_scope = expected_workers(
        protocol, workloads, launch['purpose'], launch['session'], launch['precision'], launch)
    for key, value in expected.items():
        if key == 'workers':
            for scheduled, actual in zip(value, plan['workers']):
                same(actual, scheduled, f'plan worker {scheduled["identity"]}')
            check(len(plan['workers']) == len(value), 'plan worker count')
        else:
            same(plan.get(key), value, f'plan {key}')
    check(plan['full_scope'] == full_scope and set(plan) == set(expected) | {
        'purpose', 'full_scope', 'qualification_status', 'default_enablement', 'git_sha',
        'java_classpath_file_sha256', 'java_classpath_entries', 'comparison_metric_contract_sha256'},
        'plan key set / full_scope')
    check(plan['comparison_metric_contract_sha256'] == CONTRACT_SHA256 and
          plan['metric_contract_sha256'] == protocol['metric_contract']['sha256'],
          'plan metric contract pins')
    check(report['plan_sha256'] == digest(root / 'plan.json') and
          report['git_sha'] == plan['git_sha'] and
          report['java_classpath_file_sha256'] == plan['java_classpath_file_sha256'] and
          type(report['git_sha']) is str and report['git_sha'].strip(),
          'session report plan/git/classpath identity')
    check(len(report['workers']) == len(plan['workers']), 'session report worker count')
    expected_bucket = 'comparison' if plan['purpose'] == 'comparison' else 'shared_other'
    check(report.get('budget_bucket') == expected_bucket and
          type(report.get('budget_reserved_seconds')) in (int, float) and
          report['budget_reserved_seconds'] > 0, 'budget bucket/reservation record')

    evidence = inventory(root, report)
    case_roles = {case['name']: case['role'] for case in workloads['text_cases']}
    io_cells = set(workloads['run_policy']['io_affected_cells'])
    limits = plan['limits_seconds']
    check(limits == protocol['limits_seconds']['comparison'], 'comparison limits from protocol')

    java_executable = None
    java_classpath_text = None
    artifact_dirs = {}
    runtime_identities = {}
    worker_entries = []
    cell_buckets = {}
    ordered_cells = []

    for index, (scheduled, record) in enumerate(zip(plan['workers'], report['workers'])):
        for key, value in scheduled.items():
            same(record[key], value, f'scheduled worker {index}: {key}')
        directory = root / f'worker-{index:03d}'
        identity = scheduled['identity']
        cell = identity['cell']
        if cell not in cell_buckets:
            cell_buckets[cell] = {}
            ordered_cells.append(cell)
        bucket = cell_buckets[cell].setdefault(identity['block'], {})

        entry = {'identity': identity, 'worker_index': index, 'status': record['status'],
                 'failure': record.get('failure')}
        for when in ('before', 'after'):
            key = f'host_{when}_sha256'
            if key in record:
                check(record[key] == evidence.get(f'worker-{index:03d}/host-{when}.json'),
                      f'host-{when} digest mismatch')
        if record['status'] != 'transport-complete':
            worker_entries.append(entry)
            bucket.setdefault('_incomplete', []).append(record['status'])
            continue

        job_path = directory / 'job.json'
        job, envelope, raw = (read(directory / name) for name in
                              ('job.json', 'worker-report.json', 'raw/report.json'))
        check(record['job_sha256'] == digest(job_path) and
              record['worker_report_sha256'] == digest(directory / 'worker-report.json'),
              'recorded job/envelope digest')
        check(job['schema'] == JOB_SCHEMA and envelope['schema'] == ENVELOPE_SCHEMA,
              'worker job/envelope schema')
        check(job['session_plan_sha256'] == report['plan_sha256'] and
              job['protocol_sha256'] == plan['protocol_sha256'] and
              job['git_sha'] == plan['git_sha'] and
              job['java_classpath_file_sha256'] == plan['java_classpath_file_sha256'] and
              job['java_classpath_entries'] == plan['java_classpath_entries'] and
              job['metric_contract_sha256'] == CONTRACT_SHA256 and
              job['envelope_source_sha256'] ==
              digest(HERE / 'comparison_worker.py'), 'worker job source/plan pins')
        for key, value in {**scheduled, 'session': plan['session'], 'worker_index': index,
                           'precision_env': plan['precision_env'],
                           'options': ARM_OPTIONS.get(identity['arm'])}.items():
            same(job[key], value, f'job {key}')
        for key in ('identity', 'predecessor', 'worker_order', 'precision_env', 'session',
                    'session_plan_sha256', 'worker_index'):
            same(envelope[key], job[key], f'envelope {key}')
        check(envelope['job_sha256'] == digest(job_path) and
              envelope['compile_environment'] == {'present': False, 'value': None} and
              envelope['environment'] == {**report['inherited_environment'], **plan['precision_env']} and
              envelope['exit_code'] == 0 and envelope['raw_report'] == 'raw/report.json' and
              envelope['raw_report_sha256'] == digest(directory / 'raw/report.json'),
              'worker envelope digests/environment/exit')

        inner = job['inner_job']
        same(read(directory / 'raw/job.json'), inner, 'raw/job.json differs from inner job')
        case, length_str = cell.split('/')
        manifest_sha = protocol['inherited_inputs']['workloads.json']['sha256']
        tf32 = plan['precision_env']['MLX_ENABLE_TF32']
        if identity['arm'] == 'P':
            verify_python_inner(inner, scheduled, job, limits, tf32, manifest_sha,
                                workloads['run_policy']['worker_timeout_s'])
            expected_command = [str(ROOT / 'tools/decode-baseline/.venv/bin/python'), '-I',
                                str(ROOT / 'tools/decode-baseline/worker.py'),
                                inner['out_dir'] + '/job.json']
        else:
            verify_java_inner(inner, scheduled, job, limits, tf32, manifest_sha, CONTRACT_SHA256)
            expected_command = [
                job['java_executable'], '--enable-native-access=ALL-UNNAMED',
                '-Djmlx.library.path=' + str(ROOT / 'native/install/lib'),
                '-Djmlx.native.cache.path=' + inner['out_dir'] + '/native-cache',
                '-cp', job['java_classpath'], 'se.alipsa.jmlx.models.ComparisonWorker',
                inner['out_dir'] + '/job.json']
        check(envelope['command'] == expected_command,
              'worker envelope command differs from expected argv')
        executable = recorded_path(job['java_executable'])
        if java_executable is None:
            java_executable = executable
        check(executable == java_executable, 'Java executable changed within session')
        check(type(job['java_classpath']) is str and job['java_classpath'].strip(),
              'Java classpath text must be a nonempty string')
        if java_classpath_text is None:
            java_classpath_text = job['java_classpath']
        check(job['java_classpath'] == java_classpath_text,
              'Java classpath text changed within session')
        artifact = recorded_path(inner['artifact_dir'])
        if case in artifact_dirs:
            check(artifact == artifact_dirs[case], f'checkpoint dir changed: {case}')
        else:
            artifact_dirs[case] = artifact
        check(artifact == str(Path(launch['artifact_dirs'][case]).expanduser().resolve()),
              'artifact path differs from launch artifact_dirs')

        markers(directory, raw['worker'])
        moe_cell = case_roles[case] == 'moe'
        measurement = worker_metrics(raw, job, moe_cell)
        measurement['io_affected'] = (measurement['io_affected'] or cell in io_cells)
        raw_tokens = measurement.pop('tokens')
        measurement['worker_index'] = index
        measurement['status'] = 'transport-complete'
        worker_entries.append(measurement)
        observed = measurement['runtime_identity']
        runtime = observed['runtime']
        if runtime in runtime_identities:
            same(observed, runtime_identities[runtime], f'{runtime} runtime identity changed')
        else:
            runtime_identities[runtime] = observed
        slot = (raw_tokens, measurement)
        check(identity['arm'] not in bucket, f'duplicate arm in block {cell}/{identity["block"]}')
        bucket[identity['arm']] = slot

    cells = {}
    for cell in ordered_cells:
        blocks_map = cell_buckets[cell]
        expected_blocks = set(range(1, protocol['blocks'] + 1))
        complete_blocks = sorted(
            block for block, arms in blocks_map.items()
            if block in expected_blocks and all(arm in arms for arm in ALL_ARMS) and
            '_incomplete' not in arms)
        extra_blocks = set(blocks_map) - expected_blocks
        cell_workers = [slot[1] for block in complete_blocks
                        for slot in [blocks_map[block][arm] for arm in ALL_ARMS]]
        io_affected = any(w['io_affected'] for w in cell_workers) or cell in io_cells
        cell_complete = (set(complete_blocks) == expected_blocks and not extra_blocks and
                         not any('_incomplete' in arms for arms in blocks_map.values()) and
                         len(blocks_map) == len(expected_blocks))

        cell_entry = {'complete': cell_complete, 'expected_blocks': protocol['blocks'],
                      'complete_blocks': len(complete_blocks), 'workers_expected': 30,
                      'io_affected': io_affected, 'blocks': None, 'metrics': None,
                      'memory': None, 'java_over_python': None, 'java_repeatability_spread': None}
        if not cell_complete:
            cell_entry['reasons'] = [
                f'complete {len(complete_blocks)}/{protocol["blocks"]} five-arm blocks transport-complete']
            cells[cell] = cell_entry
            continue

        block_entries = []
        tokens_match_all = True
        metric_blocks = {key: [] for key in TIMING_METRICS}
        memory_blocks = {key: [] for key in MEMORY_METRICS}
        cross_blocks = {arm: {key: [] for key in TIMING_METRICS} for arm in JAVA_ARMS}
        cross_all_match = {arm: True for arm in JAVA_ARMS}
        java_first_by_arm = {arm: [] for arm in JAVA_ARMS}
        java_warm_by_arm = {arm: {key: [] for key in TIMING_METRICS} for arm in JAVA_ARMS}
        java_mem_by_arm = {arm: {key: [] for key in MEMORY_METRICS} for arm in JAVA_ARMS}
        java_load_by_arm = {arm: [] for arm in JAVA_ARMS}

        for block in sorted(expected_blocks):
            arms_map = blocks_map[block]
            workers = {arm: arms_map[arm][1] for arm in ALL_ARMS}
            tokens_map = {arm: arms_map[arm][0] for arm in ALL_ARMS}
            match_b = {arm: tokens_map[arm] == tokens_map['B'] for arm in JAVA_ARMS}
            match_p = {arm: tokens_map[arm] == tokens_map['P'] for arm in JAVA_ARMS}
            tokens_match_all = tokens_match_all and all(match_b.values())
            for arm in JAVA_ARMS:
                cross_all_match[arm] = cross_all_match[arm] and match_p[arm]
            block_entry = {
                'block': block, 'tokens_match_b': match_b, 'tokens_match_p': match_p,
                'java_over_python': {arm: {key: number(workers[arm]['m'][key] /
                                                       workers['P']['m'][key], f'{arm}/P ratio')
                                          for key in TIMING_METRICS}
                                     for arm in JAVA_ARMS if match_p[arm]},
            }
            block_entries.append(block_entry)
            for key in TIMING_METRICS:
                metric_blocks[key].append({arm: workers[arm]['m'][key] for arm in ALL_ARMS})
            for key in MEMORY_METRICS:
                memory_blocks[key].append({arm: workers[arm]['m'][key] for arm in JAVA_ARMS})
            for arm in JAVA_ARMS:
                for key in TIMING_METRICS:
                    cross_blocks[arm][key].append(
                        workers[arm]['m'][key] / workers['P']['m'][key] if match_p[arm] else None)
                    java_warm_by_arm[arm][key].append(workers[arm]['warm'][key]['median'])
                java_first_by_arm[arm].append(workers[arm]['first'])
                java_load_by_arm[arm].append(workers[arm]['load_s'])
                for key in MEMORY_METRICS:
                    java_mem_by_arm[arm][key].append(workers[arm]['m'][key])

        cell_entry['blocks'] = block_entries
        cell_entry['metrics'] = {
            key: paired_comparison(metric_blocks[key], metric_higher_is_better(key, contract))
            for key in TIMING_METRICS}
        cell_entry['memory'] = {
            key: java_only_pairing(memory_blocks[key], MEMORY_DEFINITIONS[key][1])
            for key in MEMORY_METRICS}
        cell_entry['java_over_python'] = {
            arm: {key: (quantiles(cross_blocks[arm][key]) if cross_all_match[arm] else None)
                  for key in TIMING_METRICS}
            for arm in JAVA_ARMS}
        cell_entry['java_absolute'] = {
            arm: {
                'warm_median_of_block_medians': {
                    key: quantiles(java_warm_by_arm[arm][key]) for key in TIMING_METRICS},
                'memory': {key: quantiles(java_mem_by_arm[arm][key]) for key in MEMORY_METRICS},
                'load_s': quantiles(java_load_by_arm[arm]),
                'first': {key: quantiles([first[key] for first in java_first_by_arm[arm]])
                          for key in TIMING_METRICS},
            } for arm in JAVA_ARMS}
        cell_entry['all_java_tokens_match_b'] = tokens_match_all
        cell_entry['java_repeatability_spread'] = {
            key: spread(java_warm_by_arm['B'][key]) for key in TIMING_METRICS}
        cells[cell] = cell_entry

    evidence_after = inventory(root, report)
    check(evidence == evidence_after, 'evidence changed during summary computation')
    summary = {
        'schema': SUMMARY_SCHEMA, 'kind': 'comparison', 'purpose': plan['purpose'],
        'full_scope': full_scope, 'qualification_status': 'pending', 'default_enablement': False,
        'session': plan['session'], 'precision': launch['precision'], 'git_sha': plan['git_sha'],
        'java_classpath_file_sha256': plan['java_classpath_file_sha256'],
        'java_classpath_entries': plan['java_classpath_entries'],
        'environment': {**report['inherited_environment'], **plan['precision_env']},
        'runtime_identities': runtime_identities, 'java_executable': java_executable,
        'artifact_dirs': artifact_dirs,
        'protocol_sha256': plan['protocol_sha256'],
        'baseline_metric_contract_sha256': plan['metric_contract_sha256'],
        'comparison_metric_contract_sha256': CONTRACT_SHA256,
        'timing_metric_definitions': contract['metrics'],
        'memory_metric_definitions': contract['memory_metrics'],
        'arm_options': ARM_OPTIONS,
        'cross_runtime_note': (
            'Java production-pipeline vs Python controlled adapter: cross-adapter descriptive '
            'ratios only, all arms in a block share one P sample, never optimization acceptance'),
        'summary_sources': {name: digest(HERE / name) for name in SUMMARY_SOURCES},
        'scope': {'pilot_cell': launch.get('pilot_cell'), 'cells': launch.get('cells'),
                  'cell_count': len(cells), 'complete_cell_count': sum(
                           1 for entry in cells.values() if entry['complete']),
                  'all_cells_complete': all(entry['complete'] for entry in cells.values())},
        'evidence': evidence, 'workers': worker_entries, 'cells': cells,
    }
    return summary


def metric_higher_is_better(key, contract):
    check(key in contract['metrics'] and
          type(contract['metrics'][key]['higher_is_better']) is bool, 'metric direction lookup')
    return contract['metrics'][key]['higher_is_better']


def wp0_spreads(thresholds, cells, precisions):
    """Use owner-selected, digest-pinned WP0 summaries; never infer missing spreads."""
    pins = thresholds.get('wp0_summaries')
    check(type(pins) is list and pins, 'digest-pinned wp0_summaries required')
    selected = {}
    verified_pins = []
    for pin in pins:
        check(type(pin) is dict and set(pin) == {'path', 'sha256', 'cells'},
              'WP0 pin requires path, sha256 and selected cells')
        path = Path(pin['path'])
        check(path.is_absolute() and not path.is_symlink(), 'WP0 summary needs absolute plain path')
        content = path.read_bytes()
        check(hashlib.sha256(content).hexdigest() == pin['sha256'], 'WP0 summary digest mismatch')
        summary = read(path)
        check(digest(path) == pin['sha256'], 'WP0 summary changed while reading')
        check(summary['schema'] == 'jmlx-decode-performance-summary-1' and
              summary['purpose'] in ('preparatory', 'acceptance'), 'WP0 baseline summary required')
        precision, session = summary['precision'], summary['session']
        check(type(precision) is int and precision in precisions and
              type(session) is int and session in (1, 2), 'WP0 precision/session')
        check(type(pin['cells']) is list and pin['cells'] and
              len(set(pin['cells'])) == len(pin['cells']) and
              set(pin['cells']) <= set(summary['cells']), 'WP0 selected cell scope')
        check(set(pin['cells']) & set(cells), 'WP0 pin covers no evaluated cell')
        verified_pins.append({**pin, 'purpose': summary['purpose'],
                              'session': session, 'precision': precision})
        for cell in pin['cells']:
            if cell not in cells:
                continue
            key = (precision, cell, session)
            check(key not in selected, f'duplicate WP0 precision/cell/session: {key}')
            values = summary['cells'][cell]['java_repeatability_spread']
            check(type(values) is dict, f'WP0 spread table must be an object: {key}')
            selected[key] = values
    return selected, verified_pins


def validate_thresholds(thresholds, cells, precisions, minimum=0.05):
    check(type(minimum) in (int, float) and math.isfinite(minimum) and minimum > 0,
          'minimum relative threshold must be positive')
    check(type(thresholds) is dict and thresholds.get('schema') == THRESHOLDS_SCHEMA and
          isinstance(thresholds.get('provenance'), str) and thresholds['provenance'].strip(),
          'thresholds schema/provenance')
    by_precision = thresholds.get('by_precision')
    check(type(by_precision) is dict and set(by_precision) == {str(p) for p in precisions},
          'thresholds by_precision keys must match evaluated precisions')
    spreads, verified_pins = wp0_spreads(thresholds, cells, precisions)
    overrides = thresholds.get('owner_overrides', {})
    check(type(overrides) is dict, 'owner_overrides must be an object')
    used_overrides = {}
    required_metrics = set(TIMING_METRICS) | set(MEMORY_METRICS)
    for precision in precisions:
        table = by_precision[str(precision)]
        check(type(table) is dict, 'threshold table must be an object')
        for cell in cells:
            entry = table.get(cell)
            check(type(entry) is dict and set(entry) >= required_metrics,
                  f'missing threshold entries for {cell} at precision {precision}')
            for metric in required_metrics:
                value = entry[metric]
                check(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
                      f'threshold must be finite and >= {minimum} floor: {cell}/{metric}')
                values = [spreads.get((precision, cell, session), {}).get(metric)
                          for session in (1, 2)]
                key = f'{precision}/{cell}/{metric}'
                available = [v for v in values if v is not None]
                check(all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                          for v in available), f'invalid WP0 spread: {key}')
                required = max([minimum] + available)
                check(value >= required,
                      f'threshold below WP0 spread {required}: {key}')
                if len(available) != 2:
                    reason = overrides.get(key)
                    check(type(reason) is str and reason.strip(),
                          f'missing WP0 spread requires explicit owner override: {key}')
                    used_overrides[key] = reason
    check(set(overrides) == set(used_overrides), 'unused or inapplicable owner override')
    return used_overrides, verified_pins


def evaluate(roots, thresholds):
    """Descriptive section 7 arithmetic over verified comparison summaries.

    Tool constants qualification_status='pending' and default_enablement=False never change.
    Default-on benefit requires TF32=1 sessions; TF32=0 is required for cross-mode regression
    checks (TF32=0 throughput slowdown or latency/memory regression blocks across modes).
    """
    check(len(roots) in (2, 4), 'evaluate takes two sessions of one precision or four (both modes)')
    contract = load_contract()
    summaries = [summarize(root) for root in roots]
    check(len({str(Path(root).resolve()) for root in roots}) == len(roots), 'distinct roots required')
    grouped = {}
    for summary in summaries:
        grouped.setdefault(summary['precision'], {})[summary['session']] = summary
    check(sum(len(sessions) for sessions in grouped.values()) == len(roots),
          'evaluate roots must not contain duplicate precision/session pairs')
    for precision, sessions in grouped.items():
        check(set(sessions) == {1, 2}, 'each precision needs sessions 1 and 2')
        first, second = sessions[1], sessions[2]
        check(first['purpose'] == 'comparison' and second['purpose'] == 'comparison',
              'default evaluation requires comparison purpose, not pilots')
        for key in ('git_sha', 'java_classpath_file_sha256', 'java_classpath_entries', 'protocol_sha256',
                    'comparison_metric_contract_sha256', 'runtime_identities',
                    'java_executable', 'artifact_dirs'):
            check(first[key] == second[key], f'session pair differs in {key}')
        check(first['environment'] == second['environment'] and
              first['full_scope'] == second['full_scope'] and
              set(first['cells']) == set(second['cells']), 'session pair environment/cell scope')
    check(1 in grouped, 'TF32=1 pair required for default benefit arithmetic')
    reference = summaries[0]

    def without_tf32(env):
        return {key: value for key, value in env.items() if key != 'MLX_ENABLE_TF32'}

    for summary in summaries[1:]:
        for key in ('git_sha', 'java_classpath_file_sha256', 'java_classpath_entries', 'protocol_sha256',
                    'comparison_metric_contract_sha256', 'runtime_identities',
                    'java_executable', 'artifact_dirs'):
            check(summary[key] == reference[key],
                  f'evaluated sessions differ across precisions in {key}')
        check(without_tf32(summary['environment']) == without_tf32(reference['environment']) and
              summary['full_scope'] == reference['full_scope'] and
              set(summary['cells']) == set(reference['cells']),
              'evaluated sessions differ in non-TF32 environment or cell selection')
    precisions = sorted(grouped)

    cell_order = list(grouped[1][1]['cells'])
    for precision, sessions in grouped.items():
        check(set(sessions[1]['cells']) == set(cell_order), 'cell set differs across sessions')
    owner_overrides, wp0_summaries = validate_thresholds(
        thresholds, cell_order, precisions, contract['minimum_relative_threshold'])

    full_scope_all = all(s['full_scope'] and s['scope']['all_cells_complete'] and
                         s['scope']['cell_count'] == 9 for s in summaries)
    thresholds_digest = hashlib.sha256(
        json.dumps(thresholds, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()

    cells_out = {}
    for cell in cell_order:
        arms_out = {}
        for arm in ('A', 'C', 'AC'):
            metric_rows = {}
            reasons = []
            for metric in TIMING_METRICS + MEMORY_METRICS:
                higher = (metric_higher_is_better(metric, contract) if metric in TIMING_METRICS
                          else MEMORY_DEFINITIONS[metric][1])
                rows_by_precision = {}
                for precision in precisions:
                    zero_baseline_memory = False
                    sessions = grouped[precision]
                    threshold = thresholds['by_precision'][str(precision)][cell][metric]
                    ratios, improvements, regressions = [], [], []
                    for session_no in (1, 2):
                        summary = sessions[session_no]
                        cell_data = summary['cells'][cell]
                        if cell_data['complete'] and (metric in cell_data['metrics'] or
                                      metric in cell_data['memory']):
                            pairing = (cell_data['metrics'][metric] if metric in cell_data['metrics']
                                       else cell_data['memory'][metric])
                            if metric in MEMORY_METRICS and not pairing['ratio_available']:
                                zero_baseline_memory = True
                                reasons.append(
                                    f'{metric} has a zero baseline memory field at precision '
                                    f'{precision} session {session_no}: absolute reporting only, '
                                    'memory ratio gate not satisfied')
                                continue
                            row = pairing['direct'][arm]
                            ratios.append(row['median_ratio'])
                            improvements.append(row['improvement'])
                            regressions.append(row['regression'])
                    if len(ratios) != 2:
                        rows_by_precision[str(precision)] = {
                            'complete': False, 'threshold': threshold,
                            'owner_override': owner_overrides.get(f'{precision}/{cell}/{metric}'),
                            'ratio_available': not zero_baseline_memory,
                            'ratios': None, 'improvements': None, 'regressions': None,
                            'benefit_exceeds_threshold_both': False,
                            'regression_exceeds_threshold_both': False}
                    else:
                        rows_by_precision[str(precision)] = {
                            'complete': True, 'threshold': threshold, 'ratio_available': True,
                            'owner_override': owner_overrides.get(f'{precision}/{cell}/{metric}'),
                            'ratios': ratios,
                            'improvements': improvements, 'regressions': regressions,
                            'benefit_exceeds_threshold_both': all(i > threshold for i in improvements),
                            'regression_exceeds_threshold_both': all(
                                r > threshold for r in regressions)}
                metric_rows[metric] = {'higher_is_better': higher,
                                       'by_precision': rows_by_precision}

            # Cell eligibility from all evaluated sessions.
            for precision in precisions:
                for session_no in (1, 2):
                    cell_data = grouped[precision][session_no]['cells'][cell]
                    if not cell_data['complete']:
                        reasons.append(f'incomplete comparison blocks at precision {precision} session {session_no}')
                    if cell_data['io_affected']:
                        reasons.append(f'io_affected cell at precision {precision} session {session_no}')
                    if cell_data['complete'] and not cell_data['all_java_tokens_match_b']:
                        reasons.append(f'Java greedy tokens differ from B at precision {precision} session {session_no}')
            p1 = metric_rows['streaming_decode_tps']['by_precision']['1']
            throughput_benefit_p1 = p1['benefit_exceeds_threshold_both']
            if not throughput_benefit_p1:
                reasons.append('TF32=1 warm decode throughput benefit does not exceed threshold in both sessions')

            for precision in precisions:
                for metric in GATED_REGRESSION_METRICS:
                    if metric_rows[metric]['by_precision'][str(precision)]['regression_exceeds_threshold_both']:
                        reasons.append(
                            f'{metric} regression exceeds threshold in both sessions (precision {precision})')
            tf32_0_slowdown_block = False
            if '0' in metric_rows['streaming_decode_tps']['by_precision']:
                p0_tps = metric_rows['streaming_decode_tps']['by_precision']['0']
                # Throughput regression field is 1 - R for higher-is-better metrics.
                tf32_0_slowdown_block = p0_tps['regression_exceeds_threshold_both']
                if tf32_0_slowdown_block:
                    reasons.append('TF32=0 streaming throughput slowdown exceeds threshold in both sessions')

            arms_out[arm] = {
                'default_rules_pass': not reasons,
                'blocking_reasons': sorted(set(reasons)),
                'throughput_benefit_p1': throughput_benefit_p1,
                'tf32_0_slowdown_blocks_cross_mode': tf32_0_slowdown_block,
                'metrics': metric_rows,
            }
        cells_out[cell] = arms_out

    return {
        'schema': EVALUATION_SCHEMA, 'qualification_status': 'pending', 'default_enablement': False,
        'decision_note': (
            'Descriptive section 7 rule arithmetic over digest-verified sessions only; '
            'default_enablement stays false and owner review (plus any undecided cell or '
            'memory-spread threshold provenance) governs actual defaults.'),
        'precisions_evaluated': precisions, 'tf32_0_cross_mode_guard_evaluated': 0 in grouped,
        'full_five_arm_nine_cell_scope': full_scope_all,
        'wp0_summaries': wp0_summaries,
        'uses_preparatory_wp0': any(pin['purpose'] == 'preparatory' for pin in wp0_summaries),
        'owner_overrides': owner_overrides,
        'uses_owner_overrides': bool(owner_overrides),
        'thresholds_sha256': thresholds_digest, 'thresholds_provenance': thresholds['provenance'],
        'sessions': [{'session': s['session'], 'precision': s['precision']}
                     for s in summaries],
        'cells': cells_out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    session_cmd = commands.add_parser('session')
    session_cmd.add_argument('roots', type=Path, nargs=1)
    session_cmd.add_argument('--output', type=Path, required=True)
    verify_cmd = commands.add_parser('verify')
    verify_cmd.add_argument('roots', type=Path, nargs=1)
    verify_cmd.add_argument('summary', type=Path)
    evaluate_cmd = commands.add_parser('evaluate')
    evaluate_cmd.add_argument('roots', type=Path, nargs='+')
    evaluate_cmd.add_argument('--thresholds', type=Path, required=True)
    evaluate_cmd.add_argument('--output', type=Path, required=True)
    verify_eval = commands.add_parser('verify-evaluate')
    verify_eval.add_argument('roots', type=Path, nargs='+')
    verify_eval.add_argument('--thresholds', type=Path, required=True)
    verify_eval.add_argument('--summary', type=Path, required=True)

    args = parser.parse_args()
    try:
        if args.command == 'session':
            value = summarize(args.roots[0])
        elif args.command == 'verify':
            same(read(args.summary), summarize(args.roots[0]),
                 'summary differs from recomputed evidence')
            print('VERIFIED comparison summary and exact evidence set')
            return
        elif args.command == 'evaluate':
            value = evaluate(args.roots, read(args.thresholds))
        else:
            same(read(args.summary), evaluate(args.roots, read(args.thresholds)),
                 'evaluation differs from recomputed evidence')
            print('VERIFIED comparison evaluation and exact evidence set')
            return
        output = args.output.resolve()
        roots = [r.resolve() for r in args.roots]
        check(all(output != root and root not in output.parents for root in roots),
              'output must be outside evidence roots')
        with output.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
            stream.write('\n')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f'FAILED: {exc}\n')


if __name__ == '__main__':
    main()
