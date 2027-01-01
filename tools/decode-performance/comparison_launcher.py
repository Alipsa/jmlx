"""Phase 9.1 WP5 five-worker comparison launcher (B/A/C/AC/P), opt-in POSIX only.

Purposes and budget buckets (never self-certify; qualification_status stays 'pending'):
- 'comparison': comparison sessions charged to the 'comparison' allowance (345,600 s; reserves up
  to the frozen 86,400 s comparison session limit, minimum worker+grace). Cells default to all nine
  frozen comparison cells of the requested session; optional 'cells' selects complete cells from
  the frozen plan and marks full_scope false.
- 'pilot': single-cell comparison-envelope pilot ('pilot_cell' required) charged to 'shared_other',
  reserving up to the frozen 28,800 s comparison cell limit (owner pilot authorization and
  shared_other balance review remain external gates documented in COMPARISON-RUNBOOK.md).

Failure semantics (explicitly resolved for comparison tooling, not inherited silently from WP0):
- Frozen rule kept: an exhausted worker, cell, session or reservation deadline STOPS the session
  and retains partial evidence; deadlines stop on the first exhausted limit.
- Non-deadline worker failures (nonzero exit, failed transport validation) mark that worker
  'failed' and CONTINUE to the next scheduled worker while deadlines remain, subject to two
  caps: MAX_CONSECUTIVE_FAILURES consecutive failures across all arms (stop_reason
  'consecutive-failures') and MAX_ARM_CONSECUTIVE_FAILURES consecutive failures of the same
  arm (stop_reason 'consecutive-arm-failures', each arm's counter reset only when that arm
  completes). Either cap stops the session so systematic misconfiguration (such as a broken
  Python .venv failing every P while Java arms interleave) cannot burn every worker. The
  affected block is incomplete; other complete blocks/cells remain verifiable. This
  containment differs from the B/P baseline launcher's stop-on-first-failure and is never
  treated as session acceptance: a session report is 'transport-complete' only when every
  scheduled worker is transport-complete.
- Evidence integrity failures (a changed classpath file or changed compiled classpath
  directory/jar contents at worker preparation) raise IntegrityError and STOP the
  session immediately with stop_reason 'integrity-failure' (matching the baseline
  launcher's fail-fast behavior for integrity violations, never treated as a worker failure).

Stop rule: send SIGINT, SIGTERM or SIGHUP to the launcher (never SIGKILL). Operator quiet-host,
memory-gate (>=50% launch, >=40% in-run per-worker snapshot review at cell boundaries) and off-host
agent rules are unchanged and are not replaced by this code.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget import Budget, atomic_json
from comparison_metrics import ARM_OPTIONS, CONTRACT_SHA256
from comparison_worker import digest
from launcher import (
    LauncherInterrupted, begin_interruption, canonical_ledger, checkout_identity,
    deferred_interrupts, interrupt, observe, terminate,
)
from protocol import HERE, ROOT, check, filtered_environment, load_protocol, read_json, session_plan

WORKER_GRACE_SECONDS = 60
MAX_CONSECUTIVE_FAILURES = 5
MAX_ARM_CONSECUTIVE_FAILURES = 3


class DeadlineExhausted(ValueError):
    """Worker or supervisor hit an applicable deadline; session must stop."""


class IntegrityError(ValueError):
    """Supervisor-side evidence integrity failure (e.g. classpath drift); stop immediately."""

LAUNCH_SCHEMA = 'jmlx-decode-performance-comparison-launch-1'
PLAN_PURPOSES = ('comparison', 'pilot')


def execute(job_path, deadline):
    """Spawn comparison_worker.py in a fresh session group and reap/kill on timeout/interrupt."""
    job = read_json(job_path)
    check('MLX_DISABLE_COMPILE' not in os.environ, 'MLX_DISABLE_COMPILE is present (even empty)')
    environment = dict(os.environ)
    environment.update(job['precision_env'])
    if time.monotonic() >= deadline:
        raise DeadlineExhausted('deadline exhausted before process start')
    with (job_path.parent / 'stdout.txt').open('ab') as stdout, \
            (job_path.parent / 'stderr.txt').open('ab') as stderr:
        process = None
        pending = []
        try:
            try:
                with deferred_interrupts() as pending:
                    process = subprocess.Popen(
                        [sys.executable, '-I', str(HERE / 'comparison_worker.py'), str(job_path)],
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


def preflight_runtime(protocol):
    check(sys.platform == 'darwin' and platform.machine() == 'arm64',
          'comparison workers require Apple Silicon macOS')
    check((ROOT / protocol['reference_environment']['python']).is_file(),
          'reference Python missing')
    check((ROOT / 'native/install/lib/mlx.metallib').is_file(), 'staged native runtime missing')


def select_workers(full_workers, spec):
    """Select whole cells from frozen plan; comparison_summarize restates this independently."""
    selected = list(full_workers)
    cells = {worker['identity']['cell'] for worker in selected}
    per_cell = len(full_workers) // len(cells)
    full_scope = spec['purpose'] == 'comparison'
    if spec['purpose'] == 'pilot':
        check('pilot_cell' in spec and type(spec['pilot_cell']) is str and spec['pilot_cell'],
              'pilot purpose requires a named pilot_cell')
        check('cells' not in spec, 'pilot and cells are mutually exclusive')
        selected = [w for w in selected if w['identity']['cell'] == spec['pilot_cell']]
        check(per_cell == 30 and len(selected) == per_cell,
              'pilot_cell must select one complete five-arm cell (30 workers)')
        full_scope = False
    else:
        check('pilot_cell' not in spec, 'comparison sessions must not select pilot_cell')
        if 'cells' in spec:
            check(type(spec['cells']) is list and spec['cells'] and
                  all(type(c) is str for c in spec['cells']), 'cells must be nonempty strings')
            check(len(set(spec['cells'])) == len(spec['cells']), 'duplicate cell in cells')
            check(set(spec['cells']) <= cells, 'cells must belong to the frozen session plan')
            selected = [w for w in selected if w['identity']['cell'] in set(spec['cells'])]
            check(per_cell == 30 and len(selected) == 30 * len(spec['cells']),
                  'cells must select complete 30-worker cells')
            full_scope = len(selected) == len(full_workers)
    previous = None
    for worker in selected:
        worker['predecessor'] = previous
        previous = worker['identity']
    return selected, full_scope


def classpath_entries(text):
    """Pin the ordered classpath's actual files, including directory contents."""
    result = []
    for entry in text.strip().split(os.pathsep):
        check(entry and '*' not in entry, 'classpath entries must be explicit paths')
        path = Path(entry).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        check(not path.is_symlink(), f'classpath symlink: {path}')
        path = path.resolve()
        if path.is_file():
            result.append({'path': str(path), 'kind': 'file', 'sha256': digest(path)})
        elif not path.exists():
            # Gradle lists direct build/resources/<source-set> outputs even without sources.
            check(path.parent.name == 'resources' and path.parent.parent.name == 'build' and
                  not path.suffix, f'classpath entry missing: {path}')
            result.append({'path': str(path), 'kind': 'absent'})
        else:
            check(path.is_dir(), f'unsupported classpath entry: {path}')
            files = []
            for child in sorted(path.rglob('*')):
                check(not child.is_symlink(), f'classpath tree symlink: {child}')
                if child.is_file():
                    files.append([child.relative_to(path).as_posix(), digest(child)])
                else:
                    check(child.is_dir(), f'unsupported classpath entry: {child}')
            result.append({'path': str(path), 'kind': 'directory', 'file_count': len(files),
                           'sha256': hashlib.sha256(json.dumps(
                               files, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()})
    return result


def prepare(spec):
    check('MLX_DISABLE_COMPILE' not in os.environ, 'MLX_DISABLE_COMPILE is present (even empty)')
    check(type(spec) is dict and spec.get('schema') == LAUNCH_SCHEMA, 'comparison launch schema')
    required = {'schema', 'purpose', 'session', 'precision', 'output', 'budget_ledger',
                'java_executable', 'java_classpath_file', 'artifact_dirs'}
    check(set(spec) >= required and not (set(spec) - required) - {'pilot_cell', 'cells'},
          'comparison launch spec fields')
    check(spec['purpose'] in PLAN_PURPOSES, 'purpose must be comparison or pilot')
    check(type(spec['session']) is int and spec['session'] in (1, 2), 'session must be 1 or 2')
    check(type(spec['precision']) is int and spec['precision'] in (0, 1), 'precision must be 0 or 1')
    protocol, workloads = load_protocol()
    plan = session_plan(protocol, workloads, 'comparison', spec['session'], spec['precision'])
    output = Path(spec['output']).expanduser().resolve()
    ledger = Path(spec['budget_ledger']).expanduser().resolve()
    expected_ledger = canonical_ledger(protocol)
    check(ledger == expected_ledger, 'budget_ledger must equal protocol ledger path')
    check(not output.exists(), 'output must not already exist')
    check(ROOT not in output.parents and output != ROOT, 'output must be outside checkout')
    check(ROOT not in ledger.parents and ledger != ROOT, 'budget ledger must be outside checkout')
    check(output not in ledger.parents and output != ledger, 'ledger must be outside output')
    java = Path(spec['java_executable']).expanduser().resolve()
    classpath = Path(spec['java_classpath_file']).expanduser().resolve()
    check(java.is_file() and os.access(java, os.X_OK), 'Java executable missing')
    check(classpath.is_file() and classpath.read_text(encoding='utf-8').strip(),
          'classpath missing')
    check(type(spec['artifact_dirs']) is dict and
          set(spec['artifact_dirs']) == {case['name'] for case in workloads['text_cases']},
          'artifact directory case set')
    for directory in spec['artifact_dirs'].values():
        check(Path(directory).expanduser().is_dir(), 'checkpoint directory missing')

    selected, full_scope = select_workers(plan['workers'], spec)
    plan['workers'] = selected
    plan['purpose'] = spec['purpose']
    plan['full_scope'] = full_scope
    plan['qualification_status'] = 'pending'
    plan['default_enablement'] = False
    plan['git_sha'] = checkout_identity()
    plan['java_classpath_file_sha256'] = digest(classpath)
    plan['java_classpath_entries'] = classpath_entries(classpath.read_text(encoding='utf-8'))
    plan['comparison_metric_contract_sha256'] = CONTRACT_SHA256
    return protocol, plan, output, ledger


def make_job(spec, plan, scheduled, directory, index, metric_contract_sha256=CONTRACT_SHA256):
    classpath_path = Path(spec['java_classpath_file']).expanduser().resolve()
    try:
        classpath_bytes = classpath_path.read_bytes()
    except OSError as exc:
        raise IntegrityError(f'classpath file unavailable: {exc}') from exc
    if hashlib.sha256(classpath_bytes).hexdigest() != plan['java_classpath_file_sha256']:
        raise IntegrityError('classpath file changed since preparation')
    try:
        entries = classpath_entries(classpath_bytes.decode('utf-8'))
    except (ValueError, OSError) as exc:
        raise IntegrityError(f'classpath contents unavailable: {exc}') from exc
    if entries != plan['java_classpath_entries']:
        raise IntegrityError('classpath contents changed since preparation')
    case, length = scheduled['identity']['cell'].split('/')
    arm = scheduled['identity']['arm']
    timeout = plan['limits_seconds']['worker']
    manifest_sha = digest(ROOT / 'tools/decode-baseline/workloads.json')
    if arm == 'P':
        inner = {'schema': 'jmlx-decode-baseline-job-1', 'adapter': 'controlled',
                 'case': case, 'prompt_length': int(length), 'mode': 'headline',
                 'requests': {'first': 1, 'warmups': 5, 'measured': 20},
                 'timeout_s': read_json(ROOT / 'tools/decode-baseline/workloads.json')[
                     'run_policy']['worker_timeout_s'],
                 'precision_env': plan['precision_env']['MLX_ENABLE_TF32'],
                 'artifact_dir': str(Path(spec['artifact_dirs'][case]).expanduser().resolve()),
                 'manifest_path': str(ROOT / 'tools/decode-baseline/workloads.json'),
                 'manifest_sha256': manifest_sha, 'repo_dir': str(ROOT),
                 'out_dir': str(directory / 'raw')}
    else:
        inner = {'schema': 'jmlx-decode-comparison-job-1', 'adapter': 'production-pipeline',
                 'mode': 'headline', 'arm': arm, 'case': case, 'prompt_length': int(length),
                 'requests': {'first': 1, 'warmups': 5, 'measured': 20}, 'emitted_tokens': 128,
                 'timeout_s': timeout, 'precision_env': plan['precision_env']['MLX_ENABLE_TF32'],
                 'artifact_dir': str(Path(spec['artifact_dirs'][case]).expanduser().resolve()),
                 'manifest_path': str(ROOT / 'tools/decode-baseline/workloads.json'),
                 'manifest_sha256': manifest_sha, 'repo_dir': str(ROOT),
                 'out_dir': str(directory / 'raw'), 'prompt_sha256': scheduled['prompt_sha256'],
                 'metric_contract_sha256': metric_contract_sha256, 'git_sha': plan['git_sha']}
    return {'schema': 'jmlx-decode-performance-comparison-worker-job-1',
            'git_sha': plan['git_sha'],
            'java_classpath_file_sha256': plan['java_classpath_file_sha256'],
            'java_classpath_entries': plan['java_classpath_entries'],
            **scheduled, 'options': ARM_OPTIONS.get(arm),
            'precision_env': plan['precision_env'],
            'session': plan['session'], 'worker_index': index,
            'session_plan_sha256': digest(directory.parent / 'plan.json'),
            'envelope_source_sha256': digest(HERE / 'comparison_worker.py'),
            'protocol_sha256': plan['protocol_sha256'],
            'metric_contract_sha256': metric_contract_sha256,
            'required_unset_env': plan['required_unset_env'],
            'java_executable': str(Path(spec['java_executable']).expanduser().resolve()),
            'java_classpath': classpath_bytes.decode('utf-8').strip(),
            'inner_job': inner}


def validate_report(path, job, returncode):
    """Transport identity check for a finished worker; never claims qualification."""
    if returncode == 3:
        raise DeadlineExhausted('worker exited with wall-clock timeout status 3')
    check(returncode == 0, f'worker exit {returncode}')
    envelope = read_json(path.parent / 'worker-report.json')
    check(envelope['schema'] == 'jmlx-decode-performance-comparison-worker-report-1',
          'worker envelope schema')
    check(envelope['job_sha256'] == digest(path), 'report job digest')
    for key in ('identity', 'predecessor', 'worker_order', 'precision_env', 'session',
                'session_plan_sha256', 'worker_index'):
        check(envelope[key] == job[key], f'report {key}')
    check(envelope['compile_environment'] == {'present': False, 'value': None},
          'worker compile environment')
    check(envelope['environment'] == {**filtered_environment(), **job['precision_env']},
          'worker environment differs from inherited settings and precision override')
    check(envelope['exit_code'] == 0 and envelope['raw_report'] == 'raw/report.json',
          'wrapped worker exit/path')
    raw_path = path.parent / 'raw/report.json'
    check(envelope['raw_report_sha256'] == digest(raw_path), 'raw report digest')
    raw = read_json(raw_path)
    worker = raw['worker']
    check(worker['status'] == 'ok' and worker['failure_reason'] is None and
          worker['runtime'] == ('python' if job['identity']['arm'] == 'P' else 'java') and
          len(worker['requests']) == 26, 'raw worker not a complete ok run')
    check(worker['identity']['code']['sha'] == job['git_sha'] and
          worker['identity']['code']['dirty'] is False and
          worker['identity']['instrumented'] is False, 'raw worker code/instrumentation identity')
    return digest(path.parent / 'worker-report.json')


def launch(spec, starter=execute, clock=time.monotonic, validate=validate_report):
    protocol, plan, output, ledger = prepare(spec)
    preflight_runtime(protocol)
    limits = plan['limits_seconds']
    maximum = limits['session'] if spec['purpose'] == 'comparison' else limits['cell']
    bucket = 'comparison' if spec['purpose'] == 'comparison' else 'shared_other'
    with Budget(ledger, protocol['reservation_budget_seconds'],
                protocol['budget_ledger']['id']) as budget:
        started = clock()
        worker_in_flight = False
        finalizing = False
        report = None
        try:
            reservation = budget.reserve(bucket, maximum, output,
                                         minimum=limits['worker'] + WORKER_GRACE_SECONDS)
            output.mkdir(parents=True, exist_ok=False)
            session_deadline = started + reservation['reserved_seconds']
            atomic_json(output / 'launch.json', spec)
            atomic_json(output / 'plan.json', plan)
            report = {'schema': 'jmlx-decode-performance-comparison-session-report-1',
                      'purpose': plan['purpose'], 'full_scope': plan['full_scope'],
                      'qualification_status': 'pending', 'default_enablement': False,
                      'status': 'incomplete', 'reservation_id': reservation['id'],
                      'budget_ledger': str(ledger),
                      'budget_ledger_id': protocol['budget_ledger']['id'],
                      'budget_reservation_sha256': digest(ledger),
                      'budget_reservation_history_head': budget.document['history_head'],
                      'budget_bucket': bucket,
                      'budget_reserved_seconds': reservation['reserved_seconds'],
                      'git_sha': plan['git_sha'],
                      'java_classpath_file_sha256': plan['java_classpath_file_sha256'],
                      'inherited_environment': filtered_environment(),
                      'supervisor_sources': {name: digest(HERE / name) for name in
                                            ('comparison_launcher.py', 'comparison_worker.py',
                                             'comparison_metrics.py', 'budget.py',
                                             'journal.py', 'protocol.py')},
                      'plan_sha256': digest(output / 'plan.json'), 'started_unix': time.time(),
                      'stop_reason': None, 'workers': [{**worker, 'status': 'not-started'}
                                                      for worker in plan['workers']]}
            cell = None
            cell_deadline = None
            consecutive_failures = 0
            arm_failures = {arm: 0 for arm in ('B', 'A', 'C', 'AC', 'P')}
            for index, record in enumerate(report['workers']):
                now = clock()
                if record['identity']['cell'] != cell:
                    cell = record['identity']['cell']
                    cell_deadline = now + limits['cell']
                deadline = min(session_deadline, cell_deadline,
                               now + limits['worker'] + WORKER_GRACE_SECONDS)
                if now >= deadline:
                    record['failure'] = 'session, cell or reservation deadline exhausted before start'
                    report['stop_reason'] = 'deadline'
                    break
                record.update(status='running', started_unix=time.time())
                atomic_json(output / 'session-report.json', report)
                directory = output / f'worker-{index:03d}'
                directory.mkdir()
                (directory / 'raw').mkdir()
                # Pre-create streams so a failure before execute() still has them; inventory
                # also treats both as optional on failed workers for extra safety.
                (directory / 'stdout.txt').touch()
                (directory / 'stderr.txt').touch()
                stop_session = False
                try:
                    job = make_job(spec, plan, plan['workers'][index], directory, index)
                    path = directory / 'job.json'
                    atomic_json(path, job)
                    record['job_sha256'] = digest(path)
                    atomic_json(output / 'session-report.json', report)
                    atomic_json(directory / 'host-before.json', observe(deadline))
                    record['host_before_sha256'] = digest(directory / 'host-before.json')
                    if clock() >= deadline:
                        raise DeadlineExhausted('deadline exhausted during host observation')
                    worker_in_flight = True
                    try:
                        code = starter(path, deadline)
                    except (ValueError, KeyError, TypeError, OSError,
                            subprocess.SubprocessError, KeyboardInterrupt):
                        worker_in_flight = False
                        raise
                    worker_in_flight = False
                    atomic_json(directory / 'host-after.json', observe(deadline))
                    record['host_after_sha256'] = digest(directory / 'host-after.json')
                    if clock() >= deadline:
                        raise DeadlineExhausted('worker, cell or session deadline exhausted')
                    record['worker_report_sha256'] = validate(path, job, code)
                    if clock() >= deadline:
                        raise DeadlineExhausted('deadline exhausted during report validation')
                    record['status'] = 'transport-complete'
                    consecutive_failures = 0
                    arm_failures[record['identity']['arm']] = 0
                except subprocess.TimeoutExpired as exc:
                    # execute killed and reaped the group at an exhausted deadline.
                    worker_in_flight = False
                    record.update(status='failed', failure=f'TimeoutExpired: {exc}')
                    report['stop_reason'] = 'deadline'
                    stop_session = True
                except DeadlineExhausted as exc:
                    record.update(status='failed', failure=f'DeadlineExhausted: {exc}')
                    report['stop_reason'] = 'deadline'
                    stop_session = True
                except IntegrityError as exc:
                    record.update(status='failed', failure=f'IntegrityError: {exc}')
                    report['stop_reason'] = 'integrity-failure'
                    stop_session = True
                except (ValueError, KeyError, TypeError, OSError,
                        subprocess.SubprocessError) as exc:
                    record.update(status='failed', failure=f'{type(exc).__name__}: {exc}')
                    arm = record['identity']['arm']
                    consecutive_failures += 1
                    arm_failures[arm] += 1
                    if clock() >= deadline:
                        report['stop_reason'] = 'deadline'
                        stop_session = True
                    elif consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        record['failure'] += (f' (stopping session after {consecutive_failures} '
                                              'consecutive worker failures)')
                        report['stop_reason'] = 'consecutive-failures'
                        stop_session = True
                    elif arm_failures[arm] >= MAX_ARM_CONSECUTIVE_FAILURES:
                        record['failure'] += (f' (stopping session after {arm_failures[arm]} '
                                              f'consecutive failures of arm {arm})')
                        report['stop_reason'] = 'consecutive-arm-failures'
                        stop_session = True
                finally:
                    record['finished_unix'] = time.time()
                    atomic_json(output / 'session-report.json', report)
                if stop_session or clock() >= min(session_deadline, cell_deadline):
                    if report['stop_reason'] is None:
                        report['stop_reason'] = 'deadline-after-worker'
                    break
            if all(worker['status'] == 'transport-complete' for worker in report['workers']):
                report['status'] = 'transport-complete'
                if report['stop_reason'] is None:
                    report['stop_reason'] = 'completed'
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
                if finalizing and report is not None:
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
            pass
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
