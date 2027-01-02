"""Re-derive this pilot's offline audit; never launches workers or checks live PIDs.

Historical operator observations are explicit inputs, not independently verified facts.
Run the separately documented summary verifier and budget replay as well.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
OTHER_CPU_CUTOFF = 25.0  # Retrospective reporting choice, not a protocol gate.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode()


def process_rows(observation):
    require(observation.get('exit_code') == 0, 'process observation failed')
    rows = []
    for line in observation['stdout'].splitlines()[1:]:
        fields = line.split(None, 4)
        require(len(fields) == 5, 'invalid process row')
        pid, ppid, cpu, rss, command = fields
        rows.append({'pid': int(pid), 'ppid': int(ppid), 'cpu_percent': float(cpu),
                     'rss_kib': int(rss), 'command': command})
    return rows


def process_ranges(observations):
    groups = defaultdict(list)
    for row in observations:
        groups[(row['role'], row['pid'], row['command'])].append(row)
    result = []
    for (role, pid, command), rows in sorted(groups.items()):
        result.append({
            'role': role, 'pid': pid, 'command': command, 'observations': len(rows),
            'cpu_percent_min': min(r['cpu_percent'] for r in rows),
            'cpu_percent_max': max(r['cpu_percent'] for r in rows),
            'rss_kib_min': min(r['rss_kib'] for r in rows),
            'rss_kib_max': max(r['rss_kib'] for r in rows),
            'rss_kib_counts': dict(sorted(Counter(r['rss_kib'] for r in rows).items())),
        })
    return result


def derive(root, receipt=HERE):
    root = root.resolve()
    summary_bytes = (receipt / 'summary.json').read_bytes()
    summary = json.loads(summary_bytes)
    inventory = summary['evidence']

    def raw(name):
        data = (root / name).read_bytes()
        require(name in inventory and sha256(data) == inventory[name],
                f'raw evidence digest mismatch: {name}')
        return data

    # Verify all pinned raw files, including those not consumed below.
    for name in inventory:
        raw(name)
    launch = json.loads(raw('launch.json'))
    report_bytes = raw('session-report.json')
    require(report_bytes == (receipt / 'session-report.json').read_bytes(),
            'receipt session report differs from raw evidence')
    report = json.loads(report_bytes)
    monitor_bytes = (receipt / 'monitor-log.txt').read_bytes()
    monitor = monitor_bytes.decode()
    launch_match = re.search(r'Launched once: launcher=(\d+), caffeinate=(\d+), monitor=(\d+)', monitor)
    require(launch_match is not None, 'monitor launch PIDs missing')
    launcher, caffeinate, monitor_pid = map(int, launch_match.groups())
    tracked_roles = {launcher: 'launcher', monitor_pid: 'monitor'}
    recorded_pids = {launcher, caffeinate, monitor_pid}
    worker_pids = set()
    requests = []
    execution = Counter()
    arms = Counter()
    reference = None
    snapshots = []
    tracked = []
    other_cpu = []
    opencode = []

    for index, record in enumerate(report['workers']):
        require(record['status'] == 'transport-complete', 'worker incomplete')
        directory = f'worker-{index:03d}'
        envelope = json.loads(raw(f'{directory}/worker-report.json'))
        worker = json.loads(raw(f'{directory}/raw/report.json'))['worker']
        require(worker['status'] == 'ok', 'raw worker not ok')
        worker_pids.update((envelope['pid'], worker['pid']))
        rows = worker['requests']
        require(len(rows) == 26 and all(len(r['tokens']) == 128 for r in rows),
                'request/token count differs')
        if reference is None:
            reference = [r['tokens'] for r in rows]
        require(reference == [r['tokens'] for r in rows], 'request tokens differ')
        requests.extend(rows)
        arm = record['identity']['arm']
        arms[arm] += 1
        if arm != 'P':
            for request in rows:
                ex = request['execution']
                require(ex['requested_async'] == ex['effective_async'] == (arm in ('A', 'AC'))
                        and ex['requested_compiled'] == ex['effective_compiled'] == (arm in ('C', 'AC'))
                        and ex['async_fallback'] is None and ex['compiled_fallback'] is None,
                        'Java effective/requested execution differs')
                execution[arm] += 1

    for index, record in enumerate(report['workers']):
        for boundary in ('before', 'after'):
            path = f'worker-{index:03d}/host-{boundary}.json'
            data = raw(path)
            observations = json.loads(data)
            memory = next(r for r in observations
                          if r['command'] == ['/usr/bin/memory_pressure', '-Q'])
            require(memory.get('exit_code') == 0, 'memory observation failed')
            match = re.search(r'System-wide memory free percentage: (\d+)%', memory['stdout'])
            require(match is not None, 'memory percentage missing')
            ps = next(r for r in observations if r['command'][0] == '/bin/ps')
            position = {'snapshot': path, 'worker_index': index,
                        'block': record['identity']['block'], 'arm': record['identity']['arm'],
                        'boundary': boundary, 'observed_unix': ps['unix']}
            clients = []
            for proc in process_rows(ps):
                name = Path(proc['command']).name
                role = tracked_roles.get(proc['pid'])
                if name == 'codex' or name.startswith('codex-'):
                    role = 'codex'
                elif name == 'omlx-server':
                    role = 'omlx'
                if role is not None:
                    row = {**position, **proc, 'role': role}
                    tracked.append(row)
                    clients.append(row)
                elif proc['pid'] not in worker_pids and proc['cpu_percent'] >= OTHER_CPU_CUTOFF:
                    other_cpu.append({**position, **proc})
                if name == 'opencode':
                    opencode.append({**position, **proc})
            snapshots.append({**position, 'sha256': sha256(data),
                              'memory_observed_unix': memory['unix'],
                              'memory_free_percent': int(match[1]), 'tracked_processes': clients})

    recorded_pids.update(worker_pids)
    historical = json.loads((receipt / 'operator-observations.json').read_bytes())
    postrun_authorization = json.loads((receipt / 'authorization-postrun-check.json').read_bytes())
    require(len(recorded_pids) == historical['termination']['recorded_pids_checked'],
            'reconstructed PID count differs from historical observation')
    budget = json.loads((receipt / 'budget-after.json').read_bytes())
    require(budget['history_head'] == report['budget_history_head'], 'budget head differs')
    reservation = next(e for e in budget['entries'] if e['id'] == report['reservation_id'])
    require(reservation['state'] == 'finished', 'pilot reservation not finished')
    require('Final cell-boundary review complete: 60 snapshots; launcher exit=0.' in monitor
            and 'STOP:' not in monitor, 'monitor did not complete without a stop')
    require(len(snapshots) == 60 and len(requests) == 780, 'pilot scope differs')
    minimum_free = min(s['memory_free_percent'] for s in snapshots)
    require(minimum_free >= 40, 'snapshot memory floor breached')
    require(not any(r['io_affected'] for r in requests), 'I/O-affected request found')
    ratios = summary['cells']['qwen3-8b-4bit/512']['metrics']['ttft_s']['direct']['C']['block_ratios']
    return {
        'schema': 'jmlx-comparison-pilot-host-audit-2',
        # Preserve launch provenance without making verification depend on the
        # current location of an identical restored/copied raw archive.
        'original_raw_root': launch['output'], 'source_git_sha': report['git_sha'],
        'input_sha256': {name: sha256((receipt / name).read_bytes()) for name in (
            'audit.py', 'operator-observations.json', 'summary.json', 'session-report.json',
            'monitor.py', 'monitor-log.txt', 'budget-after.json',
            'authorization-postrun-check.json')},
        'workers': dict(arms), 'requests': len(requests),
        'measured_requests': sum(r['kind'] == 'measured' for r in requests),
        'tokens_per_request': 128, 'all_requests_tokens_match_first_baseline': True,
        'effective_execution_requests_without_fallback': dict(execution),
        'io_affected_requests': 0, 'memory_free_percent_min': minimum_free,
        'memory_free_percent_max': max(s['memory_free_percent'] for s in snapshots),
        'snapshots': snapshots, 'tracked_process_ranges': process_ranges(tracked),
        'opencode_observations': opencode, 'other_process_cpu_ge_25_percent': other_cpu,
        'cpu_reporting_policy': {
            'tracked_roles': ['codex', 'launcher', 'monitor', 'omlx'],
            'codex_basename_match': "name == 'codex' or name.startswith('codex-')",
            'tracked_roles_cutoff': None, 'other_process_cutoff_percent': OTHER_CPU_CUTOFF,
            'source': 'Retrospective audit-time reporting choice; not specified by the runbook, handoff or frozen protocol; not a validity or stop gate.',
            'other_process_exclusions': 'Recorded benchmark worker PIDs and separately tracked roles.',
        },
        'compiled_ttft_over_baseline_by_block': [
            {'block': i + 1, 'ratio': value} for i, value in enumerate(ratios)],
        'monitor_completed_without_stop': True,
        'power_check_count': sum('Power: Now drawing' in line for line in monitor.splitlines()),
        'termination_audit': {
            'reconstructed_target_pids': sorted(recorded_pids),
            'historical_observation': historical['termination'],
        },
        'authorization_check': historical['authorization'],
        'authorization_postrun_check': postrun_authorization,
        'budget': {'entry': reservation, 'history_head': budget['history_head'],
                   'open_reservations': sum(e['state'] == 'reserved' for e in budget['entries']),
                   'verification': 'Run reconcile.py inspect on budget-after.json to replay the journal.'},
        'qualification_status': 'pending', 'default_enablement': False,
        'limitations': [
            'One pilot cell, session 1, TF32=1; not acceptance or two-session evidence.',
            'Client/supervisor CPU and system activity are snapshot observations, not proof of no interference.',
            'Worker/block/arm coincidence does not establish a causal timing effect.',
            'Power/assertion polling does not prove absence of all brief activity or sleep.',
            historical['termination']['limitation'], historical['authorization']['limitation'],
            'Missing memory thresholds and other acceptance gates remain owner decisions.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('generate', 'verify'))
    parser.add_argument('raw_root', type=Path)
    parser.add_argument('--receipt', type=Path, default=HERE)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        result = encoded(derive(args.raw_root, args.receipt))
        target = args.output or args.receipt / 'host-audit.json'
        if args.action == 'verify':
            require(target.read_bytes() == result, 'host audit differs from re-derived bytes')
            print('VERIFIED reproducible host audit; historical operator observations remain unverified')
        else:
            require(args.raw_root.resolve() not in target.resolve().parents,
                    'audit output must be outside raw evidence')
            target.write_bytes(result)
    except (ValueError, KeyError, OSError, StopIteration) as exc:
        parser.exit(1, f'FAILED: {exc}\n')


if __name__ == '__main__':
    main()
