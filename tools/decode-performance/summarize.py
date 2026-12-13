"""Recompute unqualified B/P session metrics and repeatability from exact producer evidence."""

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import METRIC_DEFINITIONS, load_contract, number, quantile, quantiles, spread
from protocol import HERE, check, load_protocol, session_plan

METRICS = tuple(METRIC_DEFINITIONS)
RAW_FIELDS = ('streaming_decode_tps', 'ttft_s', 'prefill_s', 'full_generation_s')

# Restates launcher.ACCEPTANCE_EXCLUDED_CELLS (the 2026-12-09 scope amendment's
# excluded cell). The verifier restates rather than imports the producer's
# constant so summarizing stays independent of the launch path; a test asserts
# the two agree.
ACCEPTANCE_EXCLUDED_CELLS = frozenset({'qwen3-8b-4bit/2048'})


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


def request_metrics(request, index):
    kind = 'first' if index == 0 else 'warmup' if index < 6 else 'measured'
    check(type(request['index']) is int and request['index'] == index and
          request['kind'] == kind, 'request index/kind')
    check(request['prime_excluded'] is True and
          request['finish_reason'] == 'controlled-max-tokens' and
          type(request['unused_lookahead_forwards']) is int and
          request['unused_lookahead_forwards'] == 0, 'controlled timing contract')
    tokens, events = request['tokens'], request['event_s']
    check(type(request['emitted']) is int and request['emitted'] == 128 and
          len(tokens) == len(events) == 128 and
          all(type(token) is int and token >= 0 for token in tokens), '128 tokens/events required')
    for value in events:
        number(value, 'event time')
    gaps = [number(end - start, 'inter-token interval')
            for start, end in zip(events, events[1:])]
    result = {key: number(request[key], key) for key in RAW_FIELDS}
    throughput = number(127 / (events[-1] - events[0]), 'recomputed decode throughput')
    check(math.isclose(result['streaming_decode_tps'], throughput, rel_tol=1e-12, abs_tol=1e-9),
          'decode throughput differs from token event times')
    check(result['ttft_s'] == events[0] and result['full_generation_s'] == events[-1] and
          result['prefill_s'] <= events[0], 'latency differs from controlled event boundaries')
    check(type(request['io_affected']) is bool, 'request I/O label required')
    check(request['memory'] is None, 'headline memory must be unavailable')
    result.update(streaming_decode_tps=throughput,
                  inter_token_p50_s=quantile(gaps, .5), inter_token_p90_s=quantile(gaps, .9))
    return result


def runtime_identity(worker):
    runtime = worker['runtime']
    identity = worker['identity']
    fields = ('version', 'vendor') if runtime == 'java' else (
        'version', 'mlx', 'mlx_metal', 'mlx_lm')
    versions = {key: identity[runtime][key] for key in fields}
    check(all(type(value) is str and value.strip() for value in versions.values()),
          f'invalid {runtime} version identity')
    device = identity['device']
    check(type(device) is dict and type(device['device_name']) is str and
          device['device_name'].strip(), f'invalid {runtime} device name')
    for key in ('memory_size_bytes', 'max_recommended_working_set_bytes'):
        check(type(device[key]) is int and device[key] >= 0, f'invalid {runtime} device {key}')
    check(device['memory_size_bytes'] > 0, f'missing {runtime} device memory size')
    return {'runtime': runtime, 'versions': versions, 'device': device}


def recorded_path(value):
    # The producer runs on POSIX and records resolved paths; inspect the text, not this host.
    check(type(value) is str and value.strip(), 'recorded path must be a nonempty string')
    path = PurePosixPath(value)
    check(path.is_absolute() and '..' not in path.parts, 'recorded path must be absolute')
    return value


def worker_markers(directory, raw):
    worker = raw['worker']
    pid = worker['pid']
    check(type(pid) is int and pid > 0, 'raw worker PID')
    for name in ('worker-claim', 'worker-ready'):
        marker = read(directory / 'raw' / name)
        fields = {'pid', 'utc'} if name == 'worker-claim' else {'pid', 'utc', 'adapter', 'case'}
        check(type(marker) is dict and set(marker) == fields and
              type(marker['pid']) is int and marker['pid'] == pid and
              type(marker['utc']) is str and marker['utc'].strip(), f'invalid raw {name}')
        if name == 'worker-ready':
            check(marker['adapter'] == worker['adapter'] and marker['case'] == worker['case'],
                  'raw worker-ready identity')


def worker_metrics(raw, job):
    check(raw['schema'] == 'jmlx-decode-baseline-1', 'raw schema')
    worker = raw['worker']
    legacy = job['legacy_job']
    check(worker['status'] == 'ok' and worker['failure_reason'] is None, 'raw worker failed')
    check(worker['runtime'] == ('java' if job['identity']['arm'] == 'B' else 'python'), 'runtime')
    for key in ('case', 'prompt_length', 'adapter', 'mode'):
        check(worker[key] == legacy[key], f'raw {key}')
    identity = worker['identity']
    check(identity['code']['sha'] == job['git_sha'] and identity['code']['dirty'] is False,
          'raw code identity')
    check(identity['manifest_sha256'] == legacy['manifest_sha256'], 'raw workload digest')
    check(identity['instrumented'] is False and
          identity['precision_env'] == 'MLX_ENABLE_TF32=' + legacy['precision_env'],
          'raw precision/instrumentation')
    check(type(identity['io_affected']) is bool, 'worker I/O label required')
    requests = worker['requests']
    check(len(requests) == 26, 'complete first/warmup/measured request set required')
    measurements = [request_metrics(request, index) for index, request in enumerate(requests)]
    check(worker['load_state'] == 'materialized', 'worker load state')
    return {'identity': job['identity'], 'runtime_identity': runtime_identity(worker),
            'load_s': number(worker['load_s'], 'load time', zero=True),
            'first': measurements[0],
            'warm': {key: quantiles([request[key] for request in measurements[6:]])
                     for key in METRICS},
            'io_affected': identity['io_affected'] or any(r['io_affected'] for r in requests),
            'memory': {'status': 'unavailable', 'reason': 'uninstrumented historical workers'}}


def inventory(root, worker_count):
    expected = {'launch.json', 'plan.json', 'session-report.json'}
    directories = set()
    for index in range(worker_count):
        worker = f'worker-{index:03d}'
        directories.update((worker, f'{worker}/raw'))
        expected.update(f'{worker}/{name}' for name in
                        ('job.json', 'worker-report.json', 'stdout.txt', 'stderr.txt',
                         'host-before.json', 'host-after.json', 'raw/job.json', 'raw/report.json',
                         'raw/worker-claim', 'raw/worker-ready'))
    files = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root).as_posix()
        check(not path.is_symlink(), f'evidence symlink: {relative}')
        if path.is_file():
            check(relative in expected, f'unknown evidence file: {relative}')
            files[relative] = path
        else:
            check(path.is_dir() and relative in directories,
                  f'unknown evidence directory or special file: {relative}')
    missing = expected - files.keys()
    check(not missing, f'missing evidence files: {", ".join(sorted(missing))}')
    return {name: digest(path) for name, path in files.items()}


def summarize(root):
    root = Path(root).resolve()
    protocol, workloads = load_protocol()
    contract = load_contract()
    launch, plan, report = (read(root / name) for name in
                            ('launch.json', 'plan.json', 'session-report.json'))
    check(launch['schema'] == 'jmlx-decode-performance-launch-1', 'launch schema')
    check(launch['purpose'] in ('preparatory', 'acceptance'),
          'purpose must be preparatory or acceptance')
    check(plan['kind'] == 'baseline', 'only historical controlled B/P summaries are supported')
    expected = session_plan(protocol, workloads, 'baseline', launch['session'], launch['precision'],
                            check_environment=False)
    if launch['purpose'] == 'acceptance':
        # Mirrors launcher.prepare's acceptance scope gate (owner decision
        # 2026-12-13, PR #147 review round 2): an acceptance session is exactly
        # the frozen plan's cells minus the amendment's excluded cell — never a
        # pilot, a partial selection or the nine-cell plan. Runs before the plan
        # comparison so a tampered acceptance launch fails with its own message.
        check('pilot_cell' not in launch, 'acceptance sessions must not select a pilot cell')
        check('cells' in launch, 'acceptance sessions must name their cells explicitly')
        # Mirrors the launcher: the element check precedes the set construction
        # below, so an odd entry type gets this clean message, not Python's own.
        check(type(launch['cells']) is list and
              all(type(cell) is str for cell in launch['cells']),
              'cells must be a list of cell names')
        scope = ({record['identity']['cell'] for record in expected['workers']}
                 - ACCEPTANCE_EXCLUDED_CELLS)
        check(set(launch['cells']) == scope,
              'acceptance cells must equal the frozen plan minus the excluded cell')
    if 'pilot_cell' in launch:
        expected['workers'] = [record for record in expected['workers']
                               if record['identity']['cell'] == launch['pilot_cell']]
        check(len(expected['workers']) == 12, 'pilot cell')
        previous = None
        for record in expected['workers']:
            record['predecessor'] = previous
            previous = record['identity']
    if 'cells' in launch:
        # Mirrors launcher.prepare's cells selection; the plan comparison below still
        # gates any drift between this reconstruction and the recorded session plan.
        check(type(launch['cells']) is list and launch['cells'] and
              all(type(cell) is str for cell in launch['cells']),
              'cells must be a nonempty list of cell names')
        check(len(set(launch['cells'])) == len(launch['cells']), 'duplicate cell in cells')
        check(set(launch['cells']) <= {record['identity']['cell'] for record in
                                       expected['workers']},
              'cells must name cells of the frozen session plan')
        per_cell = len(expected['workers']) // len(
            {record['identity']['cell'] for record in expected['workers']})
        expected['workers'] = [record for record in expected['workers']
                               if record['identity']['cell'] in set(launch['cells'])]
        check(len(expected['workers']) == len(launch['cells']) * per_cell,
              'cells must select complete cells')
        previous = None
        for record in expected['workers']:
            record['predecessor'] = previous
            previous = record['identity']
    for key, value in expected.items():
        same(plan[key], value, f'plan {key}')
    check(plan['purpose'] == launch['purpose'] and plan['qualification_status'] == 'pending',
          'plan qualification')
    check(report['schema'] == 'jmlx-decode-performance-session-report-1' and
          report['status'] == 'transport-complete' and report['qualification_status'] == 'pending',
          'complete unqualified session required')
    check(report['plan_sha256'] == digest(root / 'plan.json'), 'session plan digest')
    check(report['git_sha'] == plan['git_sha'] and
          report['java_classpath_file_sha256'] == plan['java_classpath_file_sha256'],
          'session source identity')
    check(len(report['workers']) == len(expected['workers']), 'complete worker set required')
    evidence = inventory(root, len(expected['workers']))
    check(type(launch['java_executable']) is str and launch['java_executable'].strip(),
          'launch Java executable must be a nonempty string')
    java_executable = None
    check(type(launch['artifact_dirs']) is dict and
          set(launch['artifact_dirs']) == {case['name'] for case in workloads['text_cases']},
          'artifact directory case set')
    check(all(type(path) is str and path.strip() for path in launch['artifact_dirs'].values()),
          'launch artifact paths must be nonempty strings')
    artifact_dirs = {}
    runtime_identities = {}
    metrics, raw_tokens = [], []
    for index, (scheduled, record) in enumerate(zip(expected['workers'], report['workers'])):
        for key, value in scheduled.items():
            same(record[key], value, f'scheduled worker {index}: {key}')
        check(record['status'] == 'transport-complete', f'incomplete worker {index}')
        directory = root / f'worker-{index:03d}'
        for name in ('stdout.txt', 'stderr.txt'):
            check((directory / name).is_file(), f'missing worker log: {index}/{name}')
        job_path = directory / 'job.json'
        job, envelope, raw = (read(directory / name) for name in
                              ('job.json', 'worker-report.json', 'raw/report.json'))
        check(record['job_sha256'] == envelope['job_sha256'] == digest(job_path), 'job digest')
        check(record['worker_report_sha256'] == digest(directory / 'worker-report.json'),
              'worker envelope digest')
        check(envelope['schema'] == 'jmlx-decode-performance-worker-report-1' and
              job['schema'] == 'jmlx-decode-performance-worker-job-1', 'worker schema')
        check(job['session_plan_sha256'] == report['plan_sha256'] and
              job['protocol_sha256'] == expected['protocol_sha256'] and
              job['git_sha'] == plan['git_sha'] and
              job['java_classpath_file_sha256'] == plan['java_classpath_file_sha256'],
              'worker source/plan identity')
        for key, value in {**scheduled, 'session': plan['session'], 'worker_index': index,
                           'precision_env': plan['precision_env']}.items():
            same(job[key], value, f'job {key}')
            if key != 'prompt_sha256':
                same(envelope[key], value, f'envelope {key}')
        environment = {**report['inherited_environment'], **plan['precision_env']}
        check(envelope['compile_environment'] == {'present': False, 'value': None} and
              envelope['environment'] == environment,
              'worker environment')
        check(type(envelope['exit_code']) is int and envelope['exit_code'] == 0 and
              envelope['raw_report'] == 'raw/report.json' and
              envelope['raw_report_sha256'] == digest(directory / 'raw/report.json'),
              'raw digest/exit')
        for when in ('before', 'after'):
            check(record[f'host_{when}_sha256'] == digest(directory / f'host-{when}.json'),
                  f'host-{when} digest')
        case, length = scheduled['identity']['cell'].split('/')
        legacy = job['legacy_job']
        executable = recorded_path(job['java_executable'])
        if scheduled['identity']['arm'] == 'B':
            command = envelope['legacy_command']
            check(type(command) is list and command and command[0] == executable,
                  'envelope Java command differs from job')
        if java_executable is None:
            java_executable = executable
        check(executable == java_executable, 'Java executable changed within session')
        artifact = recorded_path(legacy['artifact_dir'])
        if case in artifact_dirs:
            check(artifact == artifact_dirs[case],
                  f'checkpoint directory changed within session: {case}')
        else:
            artifact_dirs[case] = artifact
        check(legacy['adapter'] == 'controlled' and legacy['mode'] == 'headline' and
              legacy['case'] == case and legacy['prompt_length'] == int(length) and
              legacy['precision_env'] == plan['precision_env']['MLX_ENABLE_TF32'] and
              legacy['manifest_sha256'] ==
              protocol['inherited_inputs']['workloads.json']['sha256'] and
              legacy['requests'] == {'first': 1, 'warmups': 5, 'measured': 20} and
              legacy['timeout_s'] == plan['limits_seconds']['worker'], 'legacy workload contract')
        check(read(directory / 'raw/job.json') == legacy, 'legacy job differs from envelope')
        worker_markers(directory, raw)
        measurement = worker_metrics(raw, job)
        observed = measurement['runtime_identity']
        runtime = observed['runtime']
        if runtime in runtime_identities:
            same(observed, runtime_identities[runtime],
                 f'{runtime} runtime/device identity changed within session')
        else:
            runtime_identities[runtime] = observed
        measurement['io_affected'] = (measurement['io_affected'] or
                                      scheduled['identity']['cell'] in
                                      workloads['run_policy']['io_affected_cells'])
        metrics.append(measurement)
        raw_tokens.append([request['tokens'] for request in raw['worker']['requests']])
    cells = {}
    for start in range(0, len(metrics), 12):
        workers = metrics[start:start + 12]
        name = workers[0]['identity']['cell']
        blocks = []
        for offset in range(0, 12, 2):
            pair = {worker['identity']['arm']: worker for worker in workers[offset:offset + 2]}
            matched = raw_tokens[start + offset] == raw_tokens[start + offset + 1]
            blocks.append({'block': workers[offset]['identity']['block'], 'tokens_match': matched,
                           'java_over_python': {
                               key: number(pair['B']['warm'][key]['median'] /
                                           pair['P']['warm'][key]['median'], 'B/P ratio')
                               for key in METRICS} if matched else None})
        java = [worker for worker in workers if worker['identity']['arm'] == 'B']
        paired = ({key: quantiles([block['java_over_python'][key] for block in blocks])
                   for key in METRICS} if all(block['tokens_match'] for block in blocks) else None)
        cells[name] = {'blocks': blocks, 'java_over_python': paired,
                       'io_affected': any(w['io_affected'] for w in workers),
                       'java_repeatability_spread': {
                           key: spread([worker['warm'][key]['median'] for worker in java])
                           for key in METRICS}}
    check(evidence == inventory(root, len(expected['workers'])),
          'evidence changed during summary computation')
    return {'schema': 'jmlx-decode-performance-summary-1', 'purpose': launch['purpose'],
            'qualification_status': 'pending',
            'default_enablement': False, 'metric_definitions': contract['metrics'],
            'unavailable_metrics': contract['unavailable_metrics'],
            'session': plan['session'],
            'precision': launch['precision'], 'git_sha': plan['git_sha'],
            'java_classpath_file_sha256': plan['java_classpath_file_sha256'],
            'environment': {**report['inherited_environment'], **plan['precision_env']},
            'runtime_identities': runtime_identities, 'java_executable': java_executable,
            'artifact_dirs': artifact_dirs,
            'protocol_sha256': expected['protocol_sha256'],
            'metric_contract_sha256': expected['metric_contract_sha256'],
            'summary_sources': {name: digest(HERE / name)
                                for name in ('summarize.py', 'metrics.py', 'protocol.py')},
             'scope': {'pilot_cell': launch.get('pilot_cell'),
                       'cells': launch.get('cells'), 'cell_count': len(cells)},
            'evidence': evidence, 'workers': metrics, 'cells': cells}


def repeatability(roots):
    check(len(roots) == 2, 'two independent baseline sessions required')
    check(Path(roots[0]).resolve() != Path(roots[1]).resolve(), 'distinct session roots required')
    summaries = sorted((summarize(root) for root in roots), key=lambda s: s['session'])
    first, second = summaries
    check([s['session'] for s in summaries] == [1, 2], 'baseline sessions 1 and 2 required')
    for key in ('purpose', 'precision', 'git_sha', 'protocol_sha256', 'metric_contract_sha256',
                'java_classpath_file_sha256', 'environment', 'runtime_identities',
                'java_executable', 'artifact_dirs'):
        check(first[key] == second[key], f'baseline pair differs: {key}')
    check(first['cells'].keys() == second['cells'].keys(), 'baseline pair cell set differs')
    thresholds = {}
    for cell in first['cells']:
        thresholds[cell] = {}
        for key in METRICS:
            spreads = [session['cells'][cell]['java_repeatability_spread'][key]
                       for session in summaries]
            thresholds[cell][key] = max(.05, *spreads)
    return {'schema': 'jmlx-decode-performance-repeatability-1', 'qualification_status': 'pending',
            'default_enablement': False, 'precision': first['precision'],
            'sessions': summaries, 'thresholds': thresholds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('session', 'repeatability', 'verify', 'verify-repeatability'):
        command = commands.add_parser(name)
        paired = name in ('repeatability', 'verify-repeatability')
        command.add_argument('roots', type=Path, nargs=2 if paired else 1)
        if name.startswith('verify'):
            command.add_argument('summary', type=Path)
        else:
            command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command.startswith('verify'):
            recorded = read(args.summary)
            roots = args.roots
            recomputed = (summarize(roots[0]) if args.command == 'verify'
                          else repeatability(roots))
            same(recorded, recomputed, 'summary differs from recomputed evidence')
            print('VERIFIED unqualified session summary and exact evidence file set')
        else:
            output = args.output.resolve()
            check(all(output != root.resolve() and root.resolve() not in output.parents
                      for root in args.roots), 'summary output must be outside evidence roots')
            value = (summarize(args.roots[0]) if args.command == 'session'
                     else repeatability(args.roots))
            with output.open('x', encoding='utf-8') as stream:
                json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
                stream.write('\n')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f'FAILED: {exc}\n')


if __name__ == '__main__':
    main()
