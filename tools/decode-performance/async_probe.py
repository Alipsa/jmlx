"""Opt-in, budgeted WP1 async ownership probes; no model or comparison measurements."""

import argparse
import base64
import hashlib
import json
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
                      checkout_identity, deferred_interrupts, ignore_interrupt, interrupt, terminate)
from protocol import ROOT, check, filtered_environment, load_protocol
from worker import digest

# Keep the evidence verifier standalone; reuse its compile protocol for new runs.
COMPILE_VERIFIER = ROOT / 'req/plans/evidence/phase9-1-wp1-async-2026-12-15/verify-evidence.py'
# The launcher source identity also binds the imported parser's exact bytes.
COMPILE_VERIFIER_SHA256 = 'e7dd16cac2ea5fca9ebf1f1016fec945b35703d4b0c7fbf7508872747d7925ca'
CASES = ('vector', 'inputs', 'output', 'parent')
TIMEOUT = 30
MAXIMUM = 300
REPETITIONS = 64
OVERLAP_CASES = ('inputs', 'output', 'parent')
SUITE_CASES = {'ownership': CASES, 'cleaner': ('cleaner',),
               'cleaner-scopes': ('cleaner-child', 'cleaner-tree'),
               'cleaner-retention': ('cleaner-retained-parent',),
               'streams': ('stream-owner', 'stream-workers', 'stream-foreign', 'stream-virtual'),
               'failures': ('failure-input', 'failure-async'),
               'failures-metal': ('failure-metal', 'failure-cache'),
               'pipeline': ('pipeline-max', 'pipeline-eos', 'pipeline-stop', 'pipeline-cancel',
                            'pipeline-listener', 'pipeline-failure')}
SUITES = tuple(SUITE_CASES) + ('compile-lifecycle', 'compile-specialization', 'compile-cleanup', 'compile-modes', 'compile-memory', 'compile-reload')
COMPILE_SUITES = tuple(s for s in SUITES if s.startswith('compile-'))
CLEANER_WITNESS_BYTES = 4_000_000
CLEANER_SLACK_BYTES = 16_384
# Plausibility limits: 20 s polling deadline plus 1 s GC/scheduling slack.
CLEANER_MAX_ELAPSED_NANOS = 21_000_000_000
CLEANER_MAX_POLLS = 2_000
CLEANER_ZERO_POLL_MAX_NANOS = 100_000_000
WORKLOADS = ('MATMUL_128', 'MATMUL_16', 'MATMUL_512', 'TRANSPOSED_128', 'FANOUT_128')
STREAM_IDENTITY_FILES = (
    'native/scratch/mlx-c/mlx/c/stream.cpp',
    'native/scratch/mlx-release-audit/mlx/stream.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/metal/device.cpp',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXArray.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLX.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/NativeOps.java',
)


FAILURE_IDENTITY_FILES = (
    'native/scratch/mlx-c/mlx/c/linalg.cpp',
    'native/scratch/mlx-release-audit/mlx/linalg.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/cpu/inverse.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/cpu/encoder.h',
    'native/scratch/mlx-release-audit/mlx/scheduler.cpp',
    'native/scratch/mlx-release-audit/mlx/error.h',
    'jmlx-ffi/src/main/java/se/alipsa/jmlx/ffi/NativeLoader.java',
)

# The cross-stream event-poisoning path: a CPU-stream task error poisons the
# CPU event; a GPU-stream encoder waiting on that event is poisoned when its
# command buffer completes, and Error::check throws and clears at synchronize.
METAL_FAILURE_IDENTITY_FILES = (
    'native/scratch/mlx-c/mlx/c/linalg.cpp',
    'native/scratch/mlx-c/mlx/c/stream.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/cpu/inverse.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/cpu/encoder.h',
    'native/scratch/mlx-release-audit/mlx/backend/metal/device.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/metal/event.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/metal/event.h',
    'native/scratch/mlx-release-audit/mlx/backend/metal/fence.cpp',
    'native/scratch/mlx-release-audit/mlx/utils.h',
    'native/scratch/mlx-release-audit/mlx/error.h',
    'native/scratch/mlx-release-audit/mlx/event.h',
    'native/scratch/mlx-release-audit/mlx/linalg.cpp',
    'native/scratch/mlx-release-audit/mlx/scheduler.cpp',
    'jmlx-ffi/src/main/java/se/alipsa/jmlx/ffi/NativeLoader.java',
)


COMPILE_IDENTITY_FILES = (
    'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91CompileProbe.java',
    'native/scratch/mlx-c/mlx/c/compile.cpp',
    'native/scratch/mlx-c/mlx/c/closure.cpp',
    'native/scratch/mlx-c/mlx/c/private/closure.h',
    'native/scratch/mlx-release-audit/mlx/compile.cpp',
    'native/scratch/wheel/mlx/include/mlx/compile.h',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXArray.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLX.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXOps.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/NativeOps.java',
    'jmlx-ffi/src/main/java/se/alipsa/jmlx/ffi/NativeLoader.java',
)


def compile_protocol():
    """Load the pinned standalone protocol only when compile helpers are used."""
    code = COMPILE_VERIFIER.read_bytes()
    check(hashlib.sha256(code).hexdigest() == COMPILE_VERIFIER_SHA256,
          'compile verifier digest mismatch')
    namespace = {'__name__': '<compile_protocol>', '__file__': str(COMPILE_VERIFIER)}
    exec(compile(code, str(COMPILE_VERIFIER), 'exec'), namespace)
    return namespace


def suite_cases(suite):
    if suite in COMPILE_SUITES:
        return compile_protocol()[
            {'compile-lifecycle': 'COMPILE_CASES', 'compile-specialization': 'SPECIALIZATION_CASES',
             'compile-cleanup': 'CLEANUP_CASES', 'compile-modes': 'MODE_CASES', 'compile-memory': 'MEMORY_CASES',
             'compile-reload': 'RELOAD_CASES'}[suite]]
    return SUITE_CASES[suite]


def compile_observations(stdout, repetitions, case):
    return compile_protocol()['compile_observations'](stdout, repetitions, case)


def specialization_observations(stdout, repetitions, case):
    return compile_protocol()['specialization_observations'](stdout, repetitions, case)


def memory_observations(stdout, repetitions, case):
    return compile_protocol()['memory_observations'](stdout, repetitions, case)


def reload_observations(stdout, repetitions, case):
    return compile_protocol()['reload_observations'](stdout, repetitions, case)


def pipeline_observations(stdout, repetitions, case):
    return compile_protocol()['pipeline_observations'](stdout, repetitions, case)


def mode_observations(stdout, repetitions, case):
    return compile_protocol()['mode_observations'](stdout, repetitions, case)


def cleanup_observations(stdout, repetitions, case):
    return compile_protocol()['cleanup_observations'](stdout, repetitions, case)


def delayed_gpu_failure_observations(stdout, repetitions, case):
    """Schema 14: attempt-counted, GPU-only delayed failure observations with drain results."""
    check(case in ('failure-metal', 'failure-cache'), 'unknown failure case')
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_FAILURE_')]
    check(len(lines) == repetitions, 'missing or duplicated failure observations')
    observations = []
    for i, line in enumerate(lines):
        match = re.fullmatch(r'PHASE91_FAILURE_OBS (\d+) ([1-9]\d*) ([1-4]) gpu '
                             r'([A-Za-z0-9+/=]+) ([01]) ([01]) ([0-3])( 1)?', line)
        check(match is not None, 'invalid failure observation marker')
        iteration, thread, attempts, encoded, gpu_drain, cpu_drain, raced, committed = (
            match.groups())
        check(int(iteration) == i, 'failure observation order')
        check(gpu_drain == '1', 'GPU drain rethrew after the observe')
        check(cpu_drain == '1', 'CPU drain did not rethrow the original cause')
        check(int(raced) < int(attempts), 'more dirty raced drains than raced attempts')
        check((committed is not None) == (case == 'failure-cache'),
              'wrong failure observation flags')
        message = base64.b64decode(encoded, validate=True).decode('utf-8')
        prefix = ('probe synchronize: mlx-c call failed with status 1: '
                  '[Inverse::eval_cpu] LU factorization failed with error code 1')
        check(message == prefix or message.startswith(prefix + ' at '),
              'original native failure or observing operation missing')
        check(not observations or int(thread) == observations[0]['observing_thread'],
              'failure observing Java thread changed')
        observations.append(dict(iteration=i, observing_thread=int(thread),
                                 attempts=int(attempts), boundary='gpu', message=message,
                                 failed_scope_discarded=True, cpu_and_gpu_followups=True,
                                 gpu_drain_clean=True, cpu_drain_rethrew=True,
                                 raced_dirty_drains=int(raced),
                                 retained_input_intact=case == 'failure-cache'))
    return observations


def check_enqueue_race_retry(rows):
    """The retry path needs one lost race in the suite; losing it is likely, not certain."""
    check(any(o['attempts'] > 1 for row in rows for o in row['failure_observations']),
          'no enqueue-race retry observed')


def failure_observations(stdout, repetitions, case):
    """Check actual observing boundaries, retained native causes and successful fresh graphs."""
    check(case in ('failure-input', 'failure-async', 'failure-metal', 'failure-cache'),
          'unknown failure case')
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_FAILURE_')]
    check(len(lines) == repetitions, 'missing or duplicated failure observations')
    observations = []
    for i, line in enumerate(lines):
        if case in ('failure-metal', 'failure-cache'):
            match = re.fullmatch(r'PHASE91_FAILURE_OBS (\d+) ([1-9]\d*) '
                                 r'(gpu) ([A-Za-z0-9+/=]+) 1 1( 1)?', line)
        else:
            match = re.fullmatch(r'PHASE91_FAILURE_OBS (\d+) ([1-9]\d*) '
                                 r'(build|enqueue|synchronize) ([A-Za-z0-9+/=]+) 1 1', line)
        check(match is not None, 'invalid failure observation marker')
        iteration, thread, boundary, encoded = match.groups()[:4]
        check(int(iteration) == i, 'failure observation order')
        message = base64.b64decode(encoded, validate=True).decode('utf-8')
        if case in ('failure-metal', 'failure-cache'):
            expected = '[Inverse::eval_cpu] LU factorization failed with error code 1'
            operation = 'probe synchronize'
        else:
            immediate = case == 'failure-input'
            expected = ('[linalg::inv] Inverses are only defined for square matrices.'
                        if immediate
                        else '[Inverse::eval_cpu] LU factorization failed with error code 1')
            operation = {'build': 'probe inverse build', 'enqueue': 'probe async enqueue',
                         'synchronize': 'probe synchronize'}[boundary]
        prefix = operation + ': mlx-c call failed with status 1: ' + expected
        check(message == prefix or message.startswith(prefix + ' at '),
              'original native failure or observing operation missing')
        if case in ('failure-metal', 'failure-cache'):
            check(boundary != 'enqueue', 'failure observed at enqueue, not delayed')
            check((match.group(5) is not None) == (case == 'failure-cache'),
                  'wrong failure observation flags')
        else:
            check((boundary == 'build') == immediate, 'wrong failure boundary')
        check(not observations or int(thread) == observations[0]['observing_thread'],
              'failure observing Java thread changed')
        observations.append(dict(iteration=i, observing_thread=int(thread), boundary=boundary,
                                 message=message, failed_scope_discarded=True,
                                 cpu_and_gpu_followups=True))
    if case == 'failure-async':
        check(any(o['boundary'] == 'synchronize' for o in observations),
              'no failure observed after enqueue returned')
    if case in ('failure-metal', 'failure-cache'):
        check(any(o['boundary'] == 'gpu' for o in observations),
              'no failure observed at the GPU-stream synchronize')
    return observations


def stream_observations(stdout, repetitions, case):
    """Require measured thread/stream identities and exact guard-rejection counts."""
    check(case in SUITE_CASES['streams'], 'unknown stream case')
    main_lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_STREAM_MAIN')]
    check(len(main_lines) == 1, 'main thread/stream marker missing or duplicated')
    main = re.fullmatch(r'PHASE91_STREAM_MAIN ([1-9]\d*) (\d+)', main_lines[0])
    check(main is not None, 'invalid main thread/stream marker')
    main_thread, main_stream = map(int, main.groups())
    workers = (1, 2) if case == 'stream-workers' else (0,)
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_STREAM_OBS')]
    check(len(lines) == len(workers) * repetitions, 'missing or duplicated stream observations')
    observations = []
    identities = {}
    for (worker, iteration), line in zip(
            ((w, i) for w in workers for i in range(repetitions)), lines):
        match = re.fullmatch(r'PHASE91_STREAM_OBS ' + r'(\d+) ' * 8 + r'(\d+)', line)
        check(match is not None, 'invalid stream observation marker')
        i, w, owner, submit, complete, access, stream, rejected, virtual = map(int, match.groups())
        check((i, w) == (iteration, worker), 'stream iteration or worker order')
        check(owner > 0 and owner == submit == complete, 'submission/completion left owner thread')
        if worker == 0:
            check((owner, stream) == (main_thread, main_stream), 'main owner/stream changed')
        else:
            check(owner != main_thread and stream != main_stream, 'worker reused main thread/stream')
        identity = (owner, stream)
        check(identities.setdefault(worker, identity) == identity, 'worker thread/stream changed')
        expected_rejections = {'stream-foreign': 5, 'stream-virtual': 6}.get(case, 0)
        check(rejected == expected_rejections and virtual == int(case == 'stream-virtual'),
              'wrong rejection count or virtual-thread flag')
        check(access > 0 and ((access != owner) if rejected else (access == owner)),
              'guard access did not use expected thread')
        observations.append(dict(iteration=i, worker=w, owner_thread=owner, submit_thread=submit,
                                 completion_thread=complete, access_thread=access,
                                 stream_index=stream, rejections=rejected, virtual=bool(virtual)))
    if len(workers) == 2:
        check(identities[1][0] != identities[2][0] and identities[1][1] != identities[2][1],
              'workers did not have distinct thread/stream identities')
    return {'main_thread': main_thread, 'main_stream': main_stream, 'observations': observations}


def recorded_environment():
    """Reject secret names and recognizable credential values before persistence."""
    environment = filtered_environment()
    check(not any(re.search('TOKEN|SECRET|PASSWORD|KEY', key, re.IGNORECASE)
                  for key in environment),
          'secret-bearing inherited environment key; unset it before running')
    check(not any(re.search(r'(?:PASSWORD|SECRET|TOKEN|KEY)\s*=|\bhf_[A-Za-z0-9]{20,}',
                            value, re.IGNORECASE)
                  for value in environment.values()),
          'secret-bearing inherited environment value; unset it before running')
    return environment


def pending_at_close(stdout, case, repetitions):
    lines = [line for line in stdout.splitlines()
             if line.startswith('PHASE91_PENDING_AT_CLOSE ')]
    check(len(lines) == 1, 'pending-at-close marker missing or duplicated')
    match = re.fullmatch(r'PHASE91_PENDING_AT_CLOSE (\w+) (\d+)/(\d+)', lines[0])
    check(match is not None and match[1] == case, 'invalid pending-at-close marker')
    pending, total = int(match[2]), int(match[3])
    check(total == repetitions and 0 <= pending <= total, 'invalid pending-at-close counts')
    return {'pending': pending, 'total': total}


def cleaner_observations(stdout, repetitions, case='cleaner'):
    """Require both scope collection and a material native-memory drop per repetition."""
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_CLEANER_OBS')]
    check(len(lines) == repetitions, 'missing or duplicated Cleaner observations')
    observations = []
    retained_parent = case == 'cleaner-retained-parent'
    child_case = case == 'cleaner-child' or retained_parent
    scoped = case in SUITE_CASES['cleaner-scopes'] or retained_parent
    scope_count = 2 if case == 'cleaner-tree' else 1
    pattern = r'PHASE91_CLEANER_OBS (\d+) ([01]) ([01]) (\d+) (\d+) (\d+) (\d+) (\d+)'
    if scoped:
        pattern += r' (\d+) ([01])'
    if child_case:
        pattern += r' (\d+)'
    if retained_parent:
        pattern += r' (\d+) (\d+)'
    for i, line in enumerate(lines):
        match = re.fullmatch(pattern, line)
        check(match is not None, 'invalid Cleaner observation marker')
        fields = list(map(int, match.groups()))
        iteration, pending, collected, baseline, before, after, elapsed, polls = fields[:8]
        check(iteration == i and collected == 1
              and before - baseline >= scope_count * CLEANER_WITNESS_BYTES
              and after <= baseline + CLEANER_SLACK_BYTES,
              'Cleaner collection or native memory reclamation not observed')
        if scoped:
            check(fields[8:10] == [scope_count, int(child_case)],
                  'invalid Cleaner scope/parent observation')
            if child_case:
                check(baseline - fields[10] >= 128 * 128 * 4
                      and after >= baseline - CLEANER_SLACK_BYTES,
                      'retained parent allocation missing')
        if retained_parent:
            check(fields[11:13] == [1, 0], 'retained parent child-holder counts invalid')
            check(not observations or baseline == observations[0]['baseline_bytes']
                  and fields[10] == observations[0]['pre_parent_bytes'],
                  'retained parent baseline changed')
        # Assumes the pinned HotSpot JDK 25 sleeps at least 10 ms per completed poll.
        check(0 < elapsed <= CLEANER_MAX_ELAPSED_NANOS
              and 0 <= polls <= CLEANER_MAX_POLLS and elapsed >= polls * 10_000_000
              and (polls > 0 or elapsed <= CLEANER_ZERO_POLL_MAX_NANOS),
              'invalid Cleaner detection timing')
        observations.append({'iteration': iteration, 'pending_before_drop': bool(pending),
                             'scope_collected': True, 'baseline_bytes': baseline,
                             'before_drop_bytes': before, 'after_cleaner_bytes': after,
                             'elapsed_nanos': elapsed, 'polls': polls})
        if scoped:
            observations[-1].update(collected_scopes=scope_count,
                                    parent_verified=child_case)
        if child_case:
            observations[-1]['pre_parent_bytes'] = fields[10]
        if retained_parent:
            observations[-1].update(registered_children=fields[11], remaining_children=fields[12])
    return observations


def memory_snapshot():
    reading = subprocess.run(['/usr/bin/memory_pressure', '-Q'], capture_output=True,
                             text=True, timeout=5, check=True)
    match = re.search(r'System-wide memory free percentage:\s*(\d+)%', reading.stdout)
    check(match is not None, 'memory free percentage missing')
    return {'unix': time.time(), 'stdout': reading.stdout,
            'free_percentage': int(match.group(1))}


def evidence_identity(suite='ownership'):
    paths = [Path(__file__).relative_to(ROOT),
             Path('jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91AsyncProbe.java'),
             Path('native/install/lib/native-pin.properties'),
             Path('native/install/lib/libmlx.dylib'),
             Path('native/install/lib/libmlxc.dylib'),
             Path('native/install/lib/mlx.metallib'),
             Path('native/scratch/mlx-c/mlx/c/vector.cpp'),
             Path('native/scratch/mlx-c/mlx/c/transforms.cpp'),
             Path('native/scratch/mlx-release-audit/mlx/transforms.cpp'),
             Path('native/scratch/mlx-release-audit/mlx/backend/metal/eval.cpp'),
             Path('jmlx-core/src/main/java/se/alipsa/jmlx/memory/MLXScope.java'),
             Path('jmlx-ffi/src/testFixtures/java/se/alipsa/jmlx/ffi/NativeMemoryProbe.java'),
             Path('native/scratch/mlx-c/mlx/c/array.cpp'),
             Path('native/scratch/mlx-c/mlx/c/private/array.h'),
             Path('jmlx-core/src/test/java/se/alipsa/jmlx/memory/ScopeProbeAccess.java')]
    if suite in ('streams', 'failures', 'failures-metal'):
        paths.extend(map(Path, STREAM_IDENTITY_FILES))
    if suite == 'failures':
        paths.extend(map(Path, FAILURE_IDENTITY_FILES))
    if suite == 'failures-metal':
        paths.extend(map(Path, METAL_FAILURE_IDENTITY_FILES))
    if suite in COMPILE_SUITES:
        paths.extend(map(Path, COMPILE_IDENTITY_FILES))
    if suite == 'compile-memory':
        paths.extend(map(Path, compile_protocol()['MEMORY_IDENTITY_FILES']))
    if suite == 'compile-reload':
        paths.extend(map(Path, sorted(compile_protocol()['RELOAD_IDENTITY_FILES'])))
    if suite == 'pipeline':
        paths.extend(p for p in map(Path, sorted(compile_protocol()['PIPE_IDENTITY_FILES_V23']))
                     if p not in paths)
    if suite == 'compile-modes':
        paths.append(Path('native/scratch/mlx-c/mlx/c/compile.h'))
    if suite == 'compile-specialization':
        paths.append(Path('jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXShape.java'))
    if suite == 'compile-cleanup':
        paths.extend(map(Path, (
            'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91CompileCleanupProbe.java',
            'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXGrad.java')))
    for path in paths:
        check((ROOT / path).is_file(), f'required source/native identity file missing: {path}')
    return {str(p): digest(ROOT / p) for p in paths}


def compiled_identity(classpath_text, suite='ownership'):
    """Pin executable bytes, including directory contents rather than only path names."""
    entries = []
    probe = 'se/alipsa/jmlx/core/Phase91AsyncProbe.class'
    probe_hash = None
    reload_probe = 'se/alipsa/jmlx/core/Phase91ModelReloadProbe.class'
    reload_found = False
    pipeline_probe = 'se/alipsa/jmlx/core/Phase91PipelineProbe.class'
    pipeline_found = False
    for name in classpath_text.split(os.pathsep):
        path = Path(name)
        check(path.is_absolute(), f'classpath entry is relative: {name}')
        record = {'path': str(path)}
        if not path.exists():
            check(path.suffix != '.jar', f'classpath jar missing: {name}')
            # Gradle includes optional resource output directories even when they are absent.
            record['kind'] = 'absent-directory'
        elif path.is_dir():
            files = {str(p.relative_to(path)): digest(p)
                       for p in sorted(path.rglob('*')) if p.is_file()}
            record.update(kind='directory', file_count=len(files),
                          files_sha256=hashlib.sha256(json.dumps(
                              files, sort_keys=True, separators=(',', ':')).encode()).hexdigest())
            reload_found = reload_found or reload_probe in files
            pipeline_found = pipeline_found or pipeline_probe in files
            if probe in files and probe_hash is None:
                probe_hash = files[probe]
        else:
            check(path.suffix == '.jar', f'unsupported classpath file: {path}')
            record.update(kind='jar', sha256=digest(path))
        entries.append(record)
    check(probe_hash is not None, 'compiled Phase91AsyncProbe.class missing from classpath directories')
    check(suite != 'compile-reload' or reload_found,
          'compiled Phase91ModelReloadProbe.class missing; use the reload classpath')
    check(suite != 'pipeline' or pipeline_found,
          'compiled Phase91PipelineProbe.class missing; use the reload classpath')
    return {'probe_class_sha256': probe_hash, 'entries': entries}


def finalize(budget, report, output, terminated):
    """Ignore late signals, retry an unpublished finish once, and persist the outcome."""
    deferred_error = None
    report['reservation_outcome'] = 'finalization-unconfirmed'
    try:
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, ignore_interrupt)
        if terminated:
            try:
                budget.finish()
            except BaseException as exc:
                report['finalization_retried'] = True
                if not isinstance(exc, OSError):
                    deferred_error = exc
                    report.update(status='incomplete', error=f'{type(exc).__name__}: {exc}')
                budget.finish()
            report['reservation_outcome'] = 'finalized'
            report['charged_seconds'] = budget.entry['charged_seconds']
        else:
            report['reservation_outcome'] = 'full-reservation-retained'
    except BaseException as exc:
        report.update(status='incomplete', finalization_error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if output.is_dir():
            atomic_json(output / 'report.json', report)
    if deferred_error is not None:
        raise deferred_error


def run_worker(command, directory, environment, deadline, safety):
    """Retain logs and confirm process-group termination before permitting a refund."""
    process = None
    pending = []
    with (directory / 'stdout.txt').open('xb') as stdout, \
            (directory / 'stderr.txt').open('xb') as stderr:
        try:
            try:
                with deferred_interrupts() as pending:
                    check(time.monotonic() < deadline,
                          'reservation deadline exhausted before start')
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


def reload_arguments(suite):
    if suite == 'pipeline':
        return ['-Djmlx.phase91.repository=' + str(ROOT)]
    if suite != 'compile-reload':
        return []
    return [*compile_protocol()['RELOAD_JVM_FLAGS'], '-Djmlx.phase91.repository=' + str(ROOT)]


def run(java, classpath, output, workload='MATMUL_128', suite='ownership'):
    check(suite in SUITES, 'unknown async probe suite')
    cases = suite_cases(suite)
    check(suite == 'ownership' or workload == 'MATMUL_128',
          'Cleaner/stream/failure/compile suite requires MATMUL_128')
    check(workload in WORKLOADS, 'unknown async workload')
    check('MLX_DISABLE_COMPILE' not in os.environ,
          'MLX_DISABLE_COMPILE is present (even empty)')
    check(suite not in ('failures-metal', 'pipeline') or 'MLX_METAL_FAST_SYNCH' not in os.environ,
          'MLX_METAL_FAST_SYNCH removes the fence event this suite depends on')
    inherited_environment = recorded_environment()
    check(sys.platform == 'darwin', 'native WP1 probes require macOS')
    check(java.is_absolute() and java.is_file(), 'java must be an absolute executable path')
    check(classpath.is_file(), 'build the probe classpath first')
    check(not output.exists() and not output.is_relative_to(ROOT),
          'output must be new and outside the checkout')
    protocol, _ = load_protocol()
    head = checkout_identity()
    classpath_text = classpath.read_text().strip()
    report = {'schema': 'jmlx-phase91-async-probes-'
               + ({'streams': '9', 'failures': '10', 'failures-metal': '14', 'compile-lifecycle': '15', 'compile-specialization': '16', 'compile-cleanup': '17', 'compile-modes': '18', 'compile-memory': '20', 'compile-reload': '21', 'pipeline': '23'}.get(suite, '8')),
              'head': head,
              'classpath_sha256': digest(classpath), 'cases': [],
              'compiled_identity': compiled_identity(classpath_text, suite),
              'file_sha256': evidence_identity(suite), 'host': list(os.uname()),
              'qualification': 'partial-wp1-evidence', 'default_enablement': False,
              'compile_environment': {'present': False, 'value': None},
              'inherited_environment': inherited_environment,
              'precision_environments': [{'MLX_ENABLE_TF32': p} for p in ('1', '0')],
              'java': {'path': str(java), 'sha256': digest(java)},
              'repetitions': REPETITIONS, 'reservation_limit': 'soft', 'workload': workload,
              'probe_suite': suite}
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
                    for case in cases:
                        check(time.monotonic() < end,
                              'reservation deadline exhausted before start')
                        directory = output / f'tf32-{precision}-{case}'
                        directory.mkdir()
                        command = [str(java), '--enable-native-access=ALL-UNNAMED',
                                   '-Djmlx.phase91.workload=' + workload,
                                   '-Djmlx.library.path=' + str(ROOT / 'native/install/lib'),
                                   '-XX:ErrorFile=' + str(directory / 'hs_err_pid%p.log'),
                                   *reload_arguments(suite),
                                   '-cp', classpath_text,
                                   'se.alipsa.jmlx.core.Phase91AsyncProbe', case, str(REPETITIONS)]
                        environment = dict(os.environ, MLX_ENABLE_TF32=precision)
                        record = {'case': case, 'precision': precision, 'command': command,
                                  'started_unix': time.time(), 'status': 'started'}
                        report['cases'].append(record)
                        atomic_json(output / 'report.json', report)
                        try:
                            check(compiled_identity(classpath_text, suite) == report['compiled_identity'],
                                  'compiled classpath bytes changed during probe run')
                            check(evidence_identity(suite) == report['file_sha256'],
                                  'source/native bytes changed during probe run')
                            check(digest(java) == report['java']['sha256'],
                                  'java executable changed during probe run')
                            check(recorded_environment() == report['inherited_environment'],
                                  'inherited environment changed during probe run')
                            check(time.monotonic() < end,
                                  'reservation deadline exhausted before start')
                            code = run_worker(command, directory, environment,
                                              min(end, time.monotonic() + TIMEOUT), safety)
                            record['exit_code'] = code
                            try:
                                record['memory_after'] = memory_snapshot()
                            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                                record['memory_after_error'] = f'{type(exc).__name__}: {exc}'
                                record['status'] = 'host-observation-error'
                                raise RuntimeError('post-worker memory observation failed') from exc
                            if record['memory_after']['free_percentage'] < 40:
                                report.update(feasibility='condition-breached',
                                              owner_rerun_decision='pending')
                                raise ValueError('in-run memory floor below 40%')
                            marker = f'PHASE91_ASYNC_OK {case} {REPETITIONS}'
                            stdout = (directory / 'stdout.txt').read_text() if code == 0 else ''
                            check(code == 0 and marker in stdout,
                                  f'probe failed or completion marker missing: {precision}/{case}')
                            lines = [line for line in stdout.splitlines()
                                     if line.startswith('PHASE91_WORKLOAD ')]
                            check(lines == ['PHASE91_WORKLOAD ' + workload],
                                  'workload marker missing or differs from requested workload')
                            size = {'MATMUL_16': 16, 'MATMUL_512': 512}.get(workload, 128)
                            check(re.findall(r'default device GPU; matrix size (\d+)$',
                                             stdout, re.MULTILINE) == [str(size)],
                                  'matrix size marker missing or differs from requested workload')
                            if case in OVERLAP_CASES:
                                record['pending_at_close'] = pending_at_close(
                                    stdout, case, REPETITIONS)
                            else:
                                check('PHASE91_PENDING_AT_CLOSE' not in stdout,
                                      f'unexpected pending-at-close marker in {case} case')
                            if case.startswith('cleaner'):
                                record['cleaner_observations'] = cleaner_observations(
                                    stdout, REPETITIONS, case)
                            else:
                                check('PHASE91_CLEANER_OBS' not in stdout,
                                      'unexpected Cleaner observations in ownership case')
                            if suite == 'streams':
                                record['stream_observations'] = stream_observations(
                                    stdout, REPETITIONS, case)
                            else:
                                check('PHASE91_STREAM_' not in stdout,
                                      'unexpected stream observations outside streams suite')
                            if suite == 'failures':
                                record['failure_observations'] = failure_observations(
                                    stdout, REPETITIONS, case)
                            elif suite == 'failures-metal':
                                record['failure_observations'] = (
                                    delayed_gpu_failure_observations(stdout, REPETITIONS, case))
                            else:
                                check('PHASE91_FAILURE_' not in stdout,
                                      'unexpected failure observations outside failures suite')
                            if suite == 'compile-lifecycle':
                                record['compile_observations'] = compile_observations(
                                    stdout, REPETITIONS, case)
                            else:
                                check('PHASE91_COMPILE_' not in stdout,
                                      'unexpected compile observations outside compile suite')
                            if suite == 'compile-specialization':
                                record['specialization_observations'] = specialization_observations(
                                    stdout, REPETITIONS, case)
                            else:
                                check('PHASE91_SPECIALIZATION_' not in stdout,
                                      'unexpected specialization observations outside specialization suite')
                            if suite == 'compile-memory':
                                record['memory_observations'] = memory_observations(
                                    stdout, REPETITIONS, case)
                            else:
                                check('PHASE91_MEMORY_' not in stdout,
                                      'unexpected memory observations outside memory suite')
                            if suite == 'compile-reload':
                                record['reload_observations'] = reload_observations(
                                    stdout, REPETITIONS, case)
                            else:
                                check('PHASE91_RELOAD_' not in stdout,
                                      'unexpected reload observations outside reload suite')
                            if suite == 'pipeline':
                                record['pipeline_observations'] = pipeline_observations(
                                    stdout, REPETITIONS, case)
                            else:
                                check('PHASE91_PIPE_' not in stdout,
                                      'unexpected pipeline observations outside pipeline suite')
                            if suite == 'compile-modes':
                                record['mode_observations'] = mode_observations(
                                    stdout, REPETITIONS, case)
                            else:
                                check('PHASE91_MODE_' not in stdout,
                                      'unexpected mode observations outside mode suite')
                            if suite == 'compile-cleanup':
                                record['cleanup_observations'] = cleanup_observations(
                                    stdout, REPETITIONS, case)
                            else:
                                check('PHASE91_CLEANUP_' not in stdout,
                                      'unexpected cleanup observations outside cleanup suite')
                            record['status'] = 'passed'
                        except BaseException as exc:
                            record.update(status=record['status'] if record['status'] == 'host-observation-error'
                                          else 'timeout' if isinstance(exc, subprocess.TimeoutExpired)
                                          else 'interrupted' if isinstance(exc, LauncherInterrupted)
                                          else 'failed', error=f'{type(exc).__name__}: {exc}')
                            record.setdefault('exit_code', None)
                            raise
                        finally:
                            record['finished_unix'] = time.time()
                if suite == 'failures-metal':
                    check_enqueue_race_retry(report['cases'])
                report['status'] = 'passed'
            except BaseException as exc:
                report.update(status='incomplete', error=f'{type(exc).__name__}: {exc}')
                raise
            finally:
                finalize(budget, report, output, safety['terminated'])
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--java', type=Path, required=True)
    parser.add_argument('--classpath', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=SUITES, default='ownership')
    parser.add_argument('--workload', choices=WORKLOADS, default='MATMUL_128')
    args = parser.parse_args()
    try:
        run(args.java, args.classpath.resolve(), args.output.resolve(), args.workload, args.suite)
    except LauncherInterrupted as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(128 + exc.signum)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        sys.exit(1)
