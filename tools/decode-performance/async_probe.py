"""Opt-in, budgeted WP1 async ownership probes; no model or comparison measurements."""

import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget import Budget, atomic_json
from launcher import (LauncherInterrupted, begin_interruption, canonical_ledger,
                      checkout_identity, deferred_interrupts, interrupt, terminate)
from protocol import ROOT, check, load_protocol
from worker import digest

CASES = ('vector', 'inputs', 'output', 'parent')
TIMEOUT = 30
MAXIMUM = 300


def memory_snapshot():
    reading = subprocess.run(['/usr/bin/memory_pressure', '-Q'], capture_output=True,
                             text=True, timeout=5, check=True)
    match = re.search(r'System-wide memory free percentage:\s*(\d+)%', reading.stdout)
    check(match is not None, 'memory free percentage missing')
    return {'unix': time.time(), 'stdout': reading.stdout,
            'free_percentage': int(match.group(1))}


def evidence_identity():
    paths = [Path(__file__).relative_to(ROOT),
             Path('jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91AsyncProbe.java'),
             Path('native/install/lib/native-pin.properties'),
             Path('native/install/lib/libmlx.dylib'),
             Path('native/install/lib/libmlxc.dylib'),
             Path('native/install/lib/mlx.metallib'),
             Path('native/scratch/mlx-c/mlx/c/vector.cpp'),
             Path('native/scratch/mlx-c/mlx/c/transforms.cpp'),
             Path('native/scratch/mlx-release-audit/mlx/transforms.cpp'),
             Path('native/scratch/mlx-release-audit/mlx/backend/metal/eval.cpp')]
    return {str(p): digest(ROOT / p) if (ROOT / p).is_file() else None for p in paths}


def run_worker(command, directory, environment, deadline, safety):
    """Retain logs and confirm process-group termination before permitting a refund."""
    process = None
    with (directory / 'stdout.txt').open('xb') as stdout, \
            (directory / 'stderr.txt').open('xb') as stderr:
        try:
            try:
                with deferred_interrupts() as pending:
                    process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                               stdout=stdout, stderr=stderr,
                                               start_new_session=True)
                    safety['terminated'] = False
            except BaseException as exc:
                if pending:
                    raise begin_interruption(pending[0]) from exc
                raise
            if pending:
                raise begin_interruption(pending[0])
            code = process.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            if process is not None:
                terminate(process)
                safety['terminated'] = True
    return code


def run(java, classpath, output):
    check('MLX_DISABLE_COMPILE' not in os.environ,
          'MLX_DISABLE_COMPILE is present (even empty)')
    check(sys.platform == 'darwin', 'native WP1 probes require macOS')
    check(java.is_absolute() and java.is_file(), 'java must be an absolute executable path')
    check(classpath.is_file(), 'build the probe classpath first')
    check(not output.exists() and not output.is_relative_to(ROOT),
          'output must be new and outside the checkout')
    protocol, _ = load_protocol()
    head = checkout_identity()
    report = {'schema': 'jmlx-phase91-async-probes-1', 'head': head,
              'classpath_sha256': digest(classpath), 'cases': [],
              'file_sha256': evidence_identity(), 'host': list(os.uname()),
              'qualification': 'partial-wp1-evidence', 'default_enablement': False,
              'compile_environment': {'present': False, 'value': None}}
    safety = {'terminated': True}
    handlers = {s: signal.signal(s, interrupt)
                for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        with Budget(canonical_ledger(protocol), protocol['reservation_budget_seconds'],
                    protocol['budget_ledger']['id']) as budget:
            reservation = budget.reserve('shared_other', MAXIMUM, output, minimum=MAXIMUM)
            report['reservation_id'] = reservation['id']
            report['reserved_seconds'] = reservation['reserved_seconds']
            end = time.monotonic() + reservation['reserved_seconds']
            try:
                output.mkdir(parents=True, exist_ok=False)
                report['prelaunch_memory'] = memory_snapshot()
                check(report['prelaunch_memory']['free_percentage'] >= 50,
                      'pre-launch memory gate below 50%')
                for precision in ('1', '0'):
                    for case in CASES:
                        directory = output / f'tf32-{precision}-{case}'
                        directory.mkdir()
                        command = [str(java), '--enable-native-access=ALL-UNNAMED',
                                   '-Djmlx.library.path=' + str(ROOT / 'native/install/lib'),
                                   '-XX:ErrorFile=' + str(directory / 'hs_err_pid%p.log'),
                                   '-cp', classpath.read_text().strip(),
                                   'se.alipsa.jmlx.core.Phase91AsyncProbe', case]
                        environment = dict(os.environ, MLX_ENABLE_TF32=precision)
                        record = {'case': case, 'precision': precision, 'command': command,
                                  'started_unix': time.time(), 'status': 'started'}
                        report['cases'].append(record)
                        atomic_json(output / 'report.json', report)
                        code = run_worker(command, directory, environment,
                                          min(end, time.monotonic() + TIMEOUT), safety)
                        record.update(exit_code=code, finished_unix=time.time())
                        record['memory_after'] = memory_snapshot()
                        if record['memory_after']['free_percentage'] < 40:
                            report.update(feasibility='condition-breached',
                                          owner_rerun_decision='pending')
                            raise ValueError('in-run memory floor below 40%')
                        marker = f'PHASE91_ASYNC_OK {case} 64'
                        check(code == 0 and marker in (directory / 'stdout.txt').read_text(),
                              f'probe failed or completion marker missing: {precision}/{case}')
                        record['status'] = 'passed'
                report['status'] = 'passed'
            except BaseException as exc:
                report.update(status='incomplete', error=f'{type(exc).__name__}: {exc}')
                raise
            finally:
                if safety['terminated']:
                    budget.finish()
                    report['reservation_outcome'] = 'finalized'
                    report['charged_seconds'] = budget.entry['charged_seconds']
                else:
                    report['reservation_outcome'] = 'full-reservation-retained'
                if output.is_dir():
                    atomic_json(output / 'report.json', report)
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--java', type=Path, required=True)
    parser.add_argument('--classpath', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.java, args.classpath.resolve(), args.output.resolve())
    except LauncherInterrupted as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(128 + exc.signum)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        sys.exit(1)
