"""Opt-in POSIX B/P launcher; preparatory or acceptance purpose, never a qualified baseline."""

import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import platform
import pwd
import signal
import subprocess
import sys
import time

# Isolated Python omits the script directory; resolve only this checkout's helper modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget import Budget, atomic_json
from protocol import HERE, ROOT, check, filtered_environment, load_protocol, read_json, session_plan
from worker import digest

WORKER_GRACE_SECONDS = 60

# The 2026-12-09 scope amendment (req/plans/phase9-1-plan.md, section "Scope
# amendment — 2026-12-09") excludes this cell from the WP0 baseline acceptance
# scope. An acceptance session's cells must equal the frozen plan's cells minus
# this set (owner decision 2026-12-13, PR #147 review round 2). summarize.py
# restates the same constant; a test asserts the two agree.
ACCEPTANCE_EXCLUDED_CELLS = frozenset({'qwen3-8b-4bit/2048'})


def canonical_ledger(protocol):
    account_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    return (account_home / protocol['budget_ledger']['path'][2:]).resolve()


def observe(deadline):
    observations = []
    for command in (['/usr/bin/pmset', '-g', 'therm'], ['/usr/bin/memory_pressure', '-Q'],
                    ['/usr/bin/vm_stat'], ['/bin/ps', '-axo', 'pid,ppid,%cpu,rss,comm'],
                    ['/usr/bin/uptime'], ['/bin/df', '-k']):
        record = {'command': command, 'unix': time.time()}
        remaining = deadline - time.monotonic()
        try:
            check(remaining > 0, 'observation deadline exhausted')
            result = subprocess.run(command, capture_output=True, timeout=min(5, remaining))
            record.update(exit_code=result.returncode,
                          stdout=result.stdout.decode('utf-8', errors='replace'),
                          stderr=result.stderr.decode('utf-8', errors='replace'))
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            record['missing'] = f'{type(exc).__name__}: {exc}'
        observations.append(record)
    return observations


def execute(job_path, deadline):
    """Kill the entire worker process group on timeout, interruption or supervisor failure."""
    job = read_json(job_path)
    check('MLX_DISABLE_COMPILE' not in os.environ, 'MLX_DISABLE_COMPILE is present (even empty)')
    environment = dict(os.environ)
    environment.update(job['precision_env'])
    check(time.monotonic() < deadline, 'deadline exhausted before process start')
    with (job_path.parent / 'stdout.txt').open('xb') as stdout, \
            (job_path.parent / 'stderr.txt').open('xb') as stderr:
        process = None
        pending = []
        try:
            # Defer Python handlers, not the OS signal mask: children keep normal masks.
            try:
                with deferred_interrupts() as pending:
                    process = subprocess.Popen(
                        [sys.executable, '-I', str(HERE / 'worker.py'), str(job_path)],
                        env=environment, cwd=ROOT, stdout=stdout, stderr=stderr,
                        start_new_session=True)
            except BaseException as exc:
                if pending:
                    raise begin_interruption(pending[0]) from exc
                raise
            if pending:
                raise begin_interruption(pending[0])
            code = process.wait(timeout=max(0, deadline - time.monotonic()))
        except BaseException:
            if process is not None:
                terminate(process)
            raise
        terminate(process)
        return code


@contextmanager
def deferred_interrupts():
    """Record interruption during spawn until the caller owns the child handle."""
    pending = []
    previous = {}

    def defer(signum, frame):
        pending.append(signum)

    try:
        for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            previous[signum] = signal.signal(signum, defer)
        yield pending
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def terminate(process):
    """Kill remaining group members and reap; normal-exit PGID reuse race is accepted."""
    try:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)
    except BaseException as exc:
        raise RuntimeError(
            'worker termination unconfirmed; full reservation retained') from exc


class LauncherInterrupted(KeyboardInterrupt):
    def __init__(self, signum):
        super().__init__(f'launcher received signal {signum}')
        self.signum = signum


def ignore_interrupt(signum, frame):
    """Let an ending session finish group cleanup and durable accounting."""


def begin_interruption(signum):
    """Preserve the first signal while making the remaining cleanup noninterruptible."""
    for other in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(other, ignore_interrupt)
    return LauncherInterrupted(signum)


def interrupt(signum, frame):
    raise begin_interruption(signum)


def checkout_identity():
    sha = subprocess.check_output(
        ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    status = subprocess.check_output(
        ['git', '-C', str(ROOT), 'status', '--porcelain'], text=True)
    check(not status.strip(), 'launcher checkout is dirty')
    return sha


def validate_report(path, job, returncode):
    """Check transport identity and complete request counts, without claiming qualification."""
    check(returncode == 0, f'worker exit {returncode}')
    envelope = read_json(path.parent / 'worker-report.json')
    check(envelope['schema'] == 'jmlx-decode-performance-worker-report-1', 'report schema')
    check(envelope['job_sha256'] == digest(path), 'report job digest')
    for key in ('identity', 'predecessor', 'worker_order', 'precision_env', 'session',
                'session_plan_sha256', 'worker_index'):
        check(envelope[key] == job[key], f'report {key}')
    check(envelope['compile_environment'] == {'present': False, 'value': None},
          'worker compile environment')
    check(envelope['environment'] == {**filtered_environment(), **job['precision_env']},
          'worker environment differs from inherited settings and precision override')
    check(envelope['exit_code'] == 0, 'wrapped worker exit')
    check(envelope['raw_report'] == 'raw/report.json', 'raw report path')
    raw_path = path.parent / 'raw/report.json'
    check(envelope['raw_report_sha256'] == digest(raw_path), 'raw report digest')
    raw = read_json(raw_path)
    check(raw['schema'] == 'jmlx-decode-baseline-1', 'raw schema')
    worker = raw['worker']
    legacy = job['legacy_job']
    check(worker['status'] == 'ok' and worker['failure_reason'] is None, 'raw worker failed')
    check(worker['runtime'] == ('python' if job['identity']['arm'] == 'P' else 'java'),
          'raw runtime')
    for key in ('adapter', 'case', 'prompt_length', 'mode'):
        check(worker[key] == legacy[key], f'raw {key}')
    identity = worker['identity']
    check(identity['code']['dirty'] is False, 'raw checkout is dirty')
    check(identity['code']['sha'] == job['git_sha'], 'raw checkout SHA differs from launcher')
    check(identity['manifest_sha256'] == legacy['manifest_sha256'], 'raw manifest digest')
    check(identity['precision_env'] == 'MLX_ENABLE_TF32=' + legacy['precision_env'],
          'raw precision')
    check(identity['instrumented'] is False, 'raw worker is instrumented')
    requests = worker['requests']
    kinds = ['first'] + ['warmup'] * 5 + ['measured'] * 20
    check(len(requests) == len(kinds), 'incomplete request set')
    for index, (request, kind) in enumerate(zip(requests, kinds)):
        check(request['index'] == index and request['kind'] == kind, 'request order')
        check(request['emitted'] == 128 and len(request['tokens']) == 128, 'token count')
        check(request['finish_reason'] == 'controlled-max-tokens', 'finish reason')
        check(request['prime_excluded'] is True, 'prime timing boundary')
        for metric in ('ttft_s', 'prefill_s', 'streaming_decode_tps', 'full_generation_s'):
            value = request[metric]
            check(type(value) in (int, float) and math.isfinite(value) and value > 0,
                  f'nonpositive or nonfinite {metric}')
    return digest(path.parent / 'worker-report.json')


def prepare(spec):
    check('MLX_DISABLE_COMPILE' not in os.environ, 'MLX_DISABLE_COMPILE is present (even empty)')
    check(spec['schema'] == 'jmlx-decode-performance-launch-1', 'launch schema')
    required = {'schema', 'purpose', 'session', 'precision', 'output', 'budget_ledger',
                'java_executable', 'java_classpath_file', 'artifact_dirs'}
    check(set(spec) >= required and not (set(spec) - required) - {'pilot_cell', 'cells'},
          'launch spec fields')
    check(spec['purpose'] in ('preparatory', 'acceptance'),
          'purpose must be preparatory or acceptance')
    protocol, workloads = load_protocol()
    plan = session_plan(protocol, workloads, 'baseline', spec['session'], spec['precision'])
    output = Path(spec['output']).expanduser().resolve()
    ledger = Path(spec['budget_ledger']).expanduser().resolve()
    expected_ledger = canonical_ledger(protocol)
    check(ledger == expected_ledger,
          f'budget_ledger must equal the protocol ledger path: {expected_ledger}; resolved: {ledger}')
    check(not output.exists(), 'output must not already exist')
    check(ROOT not in output.parents and output != ROOT, 'output must be outside checkout')
    check(ROOT not in ledger.parents and ledger != ROOT, 'budget ledger must be outside checkout')
    check(output not in ledger.parents and output != ledger, 'ledger must be outside output')
    java = Path(spec['java_executable']).expanduser().resolve()
    classpath = Path(spec['java_classpath_file']).expanduser().resolve()
    check(java.is_file() and os.access(java, os.X_OK), 'Java executable missing')
    check(classpath.is_file() and classpath.read_text(encoding='utf-8').strip(),
          'classpath missing')
    check(type(spec['artifact_dirs']) is dict, 'artifact_dirs must be an object')
    check(set(spec['artifact_dirs']) == {case['name'] for case in workloads['text_cases']},
          'artifact directory case set')
    for directory in spec['artifact_dirs'].values():
        check(Path(directory).expanduser().is_dir(), 'checkpoint directory missing')
    # The frozen adapters validate every checkpoint digest and reject extra safetensors themselves.
    selected = plan['workers']
    if spec['purpose'] == 'acceptance':
        # Owner decision 2026-12-13 (PR #147 review round 2, item 1): an acceptance
        # session is exactly the step-7 scope — the frozen plan's cells minus the
        # amendment's excluded cell — never a pilot or a partial selection; the
        # nine-cell plan would run the excluded cell, which exhausts its worker
        # limit in real runs. Every rejection here precedes any reservation.
        check('pilot_cell' not in spec, 'acceptance sessions must not select a pilot cell')
        check('cells' in spec, 'acceptance sessions must name their cells explicitly')
        # The element check precedes the set construction below: an odd entry
        # type (e.g. a dict) is refused with this clean message, not Python's
        # own unhashable-type error (owner review round 2 nit).
        check(type(spec['cells']) is list and
              all(type(cell) is str for cell in spec['cells']),
              'cells must be a list of cell names')
        scope = ({worker['identity']['cell'] for worker in plan['workers']}
                 - ACCEPTANCE_EXCLUDED_CELLS)
        check(set(spec['cells']) == scope,
              'acceptance cells must equal the frozen plan minus the excluded cell')
    if 'pilot_cell' in spec:
        check(type(spec['pilot_cell']) is str and spec['pilot_cell'], 'pilot_cell must name a cell')
        selected = [worker for worker in selected
                    if worker['identity']['cell'] == spec['pilot_cell']]
        check(len(selected) == 12, 'pilot must select one complete cell (six B/P blocks)')
    if 'cells' in spec:
        check('pilot_cell' not in spec, 'cells and pilot_cell are mutually exclusive')
        # The 2026-12-09 scope amendment excludes qwen3-8b-4bit/2048 from the WP0
        # baseline acceptance scope; the frozen protocol cannot change, so the
        # exclusion is applied here at the session job-set level (the tools README).
        check(type(spec['cells']) is list and all(type(cell) is str for cell in spec['cells']),
              'cells must be a list of cell names')
        check(spec['cells'], 'cells must name at least one cell')
        planned = plan['workers']
        check(len(set(spec['cells'])) == len(spec['cells']), 'duplicate cell in cells')
        check(set(spec['cells']) <= {worker['identity']['cell'] for worker in planned},
              'cells must name cells of the frozen session plan')
        selected = [worker for worker in selected
                    if worker['identity']['cell'] in set(spec['cells'])]
        per_cell = len(planned) // len({worker['identity']['cell'] for worker in planned})
        check(len(selected) == len(spec['cells']) * per_cell,
              'cells must select complete cells')
    predecessor = None
    for worker in selected:
        worker['predecessor'] = predecessor
        predecessor = worker['identity']
    plan['workers'] = selected
    plan['purpose'] = spec['purpose']
    plan['qualification_status'] = 'pending'
    plan['git_sha'] = checkout_identity()
    plan['java_classpath_file_sha256'] = digest(
        Path(spec['java_classpath_file']).expanduser().resolve())
    return protocol, plan, output, ledger


def preflight_runtime(protocol):
    check(sys.platform == 'darwin' and platform.machine() == 'arm64',
          'native preparatory workers require Apple Silicon macOS')
    check((ROOT / protocol['reference_environment']['python']).is_file(),
          'reference Python missing')
    check((ROOT / 'native/install/lib/mlx.metallib').is_file(), 'staged native runtime missing')


def make_job(spec, plan, scheduled, directory, index):
    check(digest(Path(spec['java_classpath_file']).expanduser().resolve()) ==
          plan['java_classpath_file_sha256'], 'classpath file changed since preparation')
    case, length = scheduled['identity']['cell'].split('/')
    return {'schema': 'jmlx-decode-performance-worker-job-1',
            'git_sha': plan['git_sha'],
            'java_classpath_file_sha256': plan['java_classpath_file_sha256'],
            **scheduled, 'precision_env': plan['precision_env'],
            'session': plan['session'], 'worker_index': index,
            'session_plan_sha256': digest(directory.parent / 'plan.json'),
            'envelope_source_sha256': digest(HERE / 'worker.py'),
            'protocol_sha256': plan['protocol_sha256'],
            'required_unset_env': plan['required_unset_env'],
            'java_executable': str(Path(spec['java_executable']).expanduser().resolve()),
            'java_classpath': Path(spec['java_classpath_file']).expanduser().read_text(
                encoding='utf-8').strip(),
            'legacy_job': {'schema': 'jmlx-decode-baseline-job-1', 'adapter': 'controlled',
                           'case': case, 'prompt_length': int(length), 'mode': 'headline',
                           'requests': {'first': 1, 'warmups': 5, 'measured': 20},
                           'timeout_s': plan['limits_seconds']['worker'],
                           'precision_env': plan['precision_env']['MLX_ENABLE_TF32'],
                           'artifact_dir': str(Path(spec['artifact_dirs'][case])
                                               .expanduser().resolve()),
                           'manifest_path': str(ROOT / 'tools/decode-baseline/workloads.json'),
                           'manifest_sha256': digest(ROOT / 'tools/decode-baseline/workloads.json'),
                           'repo_dir': str(ROOT), 'out_dir': str(directory / 'raw')}}


def launch(spec, starter=execute, clock=time.monotonic):
    protocol, plan, output, ledger = prepare(spec)
    preflight_runtime(protocol)
    # One journal for the entire experiment: acceptance sessions and their retries
    # charge the protocol's 48-hour baseline allowance; preparatory runs/retries
    # charge shared_other. A failed or interrupted session's elapsed time stays
    # charged to the bucket its reservation named. Acceptance mode never
    # self-certifies (qualification stays pending).
    with Budget(ledger, protocol['reservation_budget_seconds'],
                protocol['budget_ledger']['id']) as budget:
        started = clock()
        maximum = plan['limits_seconds']['cell' if 'pilot_cell' in spec else 'session']
        bucket = 'baseline' if spec['purpose'] == 'acceptance' else 'shared_other'
        worker_in_flight = False
        finalizing = False
        try:
            reservation = budget.reserve(bucket, maximum, output,
                                         minimum=plan['limits_seconds']['worker'] +
                                         WORKER_GRACE_SECONDS)
            output.mkdir(parents=True, exist_ok=False)
            session_deadline = started + reservation['reserved_seconds']
            atomic_json(output / 'launch.json', spec)
            atomic_json(output / 'plan.json', plan)
            report = {'schema': 'jmlx-decode-performance-session-report-1',
                      'qualification_status': 'pending', 'status': 'incomplete',
                      'reservation_id': reservation['id'], 'budget_ledger': str(ledger),
                      'budget_ledger_id': protocol['budget_ledger']['id'],
                      'budget_reservation_sha256': digest(ledger),
                      'budget_reservation_history_head': budget.document['history_head'],
                      'git_sha': plan['git_sha'],
                      'java_classpath_file_sha256': plan['java_classpath_file_sha256'],
                      'inherited_environment': filtered_environment(),
                      'supervisor_sources': {name: digest(HERE / name) for name in
                                             ('launcher.py', 'worker.py', 'budget.py',
                                              'journal.py', 'protocol.py')},
                      'plan_sha256': digest(output / 'plan.json'), 'started_unix': time.time(),
                      'workers': [{**worker, 'status': 'not-started'}
                                  for worker in plan['workers']]}
            cell = None
            cell_deadline = None
            for index, record in enumerate(report['workers']):
                if record['identity']['cell'] != cell:
                    cell = record['identity']['cell']
                    cell_deadline = clock() + plan['limits_seconds']['cell']
                deadline = min(session_deadline, cell_deadline,
                               clock() + plan['limits_seconds']['worker'] + WORKER_GRACE_SECONDS)
                if clock() >= deadline:
                    record['failure'] = (
                        'session, cell or reservation deadline exhausted before start')
                    break
                directory = output / f'worker-{index:03d}'
                directory.mkdir()
                (directory / 'raw').mkdir()
                job = make_job(spec, plan, plan['workers'][index], directory, index)
                path = directory / 'job.json'
                atomic_json(path, job)
                record.update(status='running', started_unix=time.time(), job_sha256=digest(path))
                atomic_json(output / 'session-report.json', report)
                try:
                    atomic_json(directory / 'host-before.json', observe(deadline))
                    record['host_before_sha256'] = digest(directory / 'host-before.json')
                    check(clock() < deadline, 'deadline exhausted during host observation')
                    worker_in_flight = True
                    try:
                        code = starter(path, deadline)
                    except (ValueError, KeyError, TypeError, OSError,
                            subprocess.SubprocessError, KeyboardInterrupt):
                        # execute has killed and reaped the worker before propagating these.
                        worker_in_flight = False
                        raise
                    worker_in_flight = False
                    atomic_json(directory / 'host-after.json', observe(deadline))
                    record['host_after_sha256'] = digest(directory / 'host-after.json')
                    check(clock() < deadline, 'worker, cell or session deadline exhausted')
                    record['worker_report_sha256'] = validate_report(path, job, code)
                    check(clock() < deadline, 'deadline exhausted during report validation')
                    record['status'] = 'transport-complete'
                except (ValueError, KeyError, TypeError, OSError,
                        subprocess.SubprocessError) as exc:
                    record.update(status='failed', failure=f'{type(exc).__name__}: {exc}')
                    break
                finally:
                    record['finished_unix'] = time.time()
                    atomic_json(output / 'session-report.json', report)
            if all(worker['status'] == 'transport-complete' for worker in report['workers']):
                report['status'] = 'transport-complete'
            report['elapsed_seconds'] = clock() - started
            report['finished_unix'] = time.time()
            atomic_json(output / 'session-report.json', report)
            finalizing = True
            budget.finish()
            report['budget_ledger_sha256'] = digest(ledger)
            report['budget_history_head'] = budget.document['history_head']
            atomic_json(output / 'session-report.json', report)
            return report
        except BaseException as exc:
            if (not worker_in_flight and budget.entry is not None and
                    budget.entry['state'] == 'reserved'):
                budget.finish()
                if finalizing:
                    report['finalization_retried'] = True
                    report['budget_ledger_sha256'] = digest(ledger)
                    report['budget_history_head'] = budget.document['history_head']
                    atomic_json(output / 'session-report.json', report)
                    if isinstance(exc, OSError):
                        return report
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    args = parser.parse_args()
    previous = {signum: signal.signal(signum, interrupt)
                for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    try:
        result = launch(read_json(args.spec))
        return 0 if result['status'] == 'transport-complete' else 2
    except KeyboardInterrupt as exc:
        try:
            print(f'INTERRUPTED: {exc}', file=sys.stderr, flush=True)
        except OSError:
            pass  # A hung-up terminal must not replace the signal exit status.
        return 128 + (exc.signum if isinstance(exc, LauncherInterrupted) else signal.SIGINT)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError,
            subprocess.SubprocessError) as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        return 1
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == '__main__':
    sys.exit(main())
