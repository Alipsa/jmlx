"""Verify WP1 async probe evidence without native execution, including under python -O."""

import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

# Plausibility limits: 20 s polling deadline plus 1 s GC/scheduling slack.
CLEANER_MAX_ELAPSED_NANOS = 21_000_000_000
CLEANER_MAX_POLLS = 2_000
CLEANER_ZERO_POLL_MAX_NANOS = 100_000_000
SCHEMA_11 = 'jmlx-phase91-async-probes-11'
SCHEMA_12 = 'jmlx-phase91-async-probes-12'
SCHEMA_13 = 'jmlx-phase91-async-probes-13'
SCHEMA_14 = 'jmlx-phase91-async-probes-14'
SCHEMA_15 = 'jmlx-phase91-async-probes-15'
SCHEMA_16 = 'jmlx-phase91-async-probes-16'
SCHEMA_17 = 'jmlx-phase91-async-probes-17'
SCHEMA_18 = 'jmlx-phase91-async-probes-18'
SCHEMA_19 = 'jmlx-phase91-async-probes-19'
SCHEMA_20 = 'jmlx-phase91-async-probes-20'
SCHEMA_21 = 'jmlx-phase91-async-probes-21'
SCHEMA_22 = 'jmlx-phase91-async-probes-22'
SCHEMA_23 = 'jmlx-phase91-async-probes-23'
PIPE_SCHEMAS = (SCHEMA_22, SCHEMA_23)
PIPE_CASES = ('pipeline-max', 'pipeline-eos', 'pipeline-stop', 'pipeline-cancel',
              'pipeline-listener', 'pipeline-failure')
# The sixteen tokens of mistral-window.json's long_decode, after a six-token prompt.
PIPE_REFERENCE = (67, 43, 11, 91, 121, 97, 61, 21, 61, 21, 44, 37, 44, 42, 25, 41)
PIPE_PROMPT_LENGTH = 6
PIPE_FAILURE_BOUNDARIES = ('enqueue', 'eval', 'synchronize', 'cpu-synchronize', 'current')
PIPE_IDENTITY_FILES = {
    'jmlx-models/src/phase91/java/se/alipsa/jmlx/core/Phase91PipelineProbe.java',
    'jmlx-models/src/main/java/se/alipsa/jmlx/models/DecoderModel.java',
    'jmlx-models/src/main/java/se/alipsa/jmlx/models/GenerationLoop.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/nn/KVCache.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLX.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXArray.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXMemory.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXOps.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXShape.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/NativeOps.java',
    'jmlx-ffi/src/main/java/se/alipsa/jmlx/ffi/NativeLoader.java',
    'tools/hf-reference/goldens/mistral-window.json',
    'tools/hf-reference/goldens/checkpoints/mistral/config.json',
    'tools/hf-reference/goldens/checkpoints/mistral/generation_config.json',
    'tools/hf-reference/goldens/checkpoints/mistral/model.safetensors',
    'native/scratch/mlx-c/mlx/c/linalg.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/cpu/inverse.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/cpu/encoder.h',
    'native/scratch/mlx-release-audit/mlx/backend/metal/device.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/metal/event.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/metal/fence.cpp',
    'native/scratch/mlx-release-audit/mlx/transforms.cpp',
    'native/scratch/mlx-release-audit/mlx/scheduler.cpp',
}
# Schema 23 defers the forward pass through a probe-only bridge.
PIPE_IDENTITY_FILES_V23 = PIPE_IDENTITY_FILES | {
    'jmlx-models/src/phase91/java/se/alipsa/jmlx/models/Phase91DeferredForward.java'}
RELOAD_CASES = ('compile-reload', 'compile-reload-eager',
                'compile-reload-worker', 'compile-reload-eager-worker')
# Fixed, pre-touched heap: later RSS growth cannot be first use of Java heap pages.
RELOAD_JVM_FLAGS = ('-Xms512m', '-Xmx512m', '-XX:+AlwaysPreTouch')
RELOAD_MODEL_BYTES = 361_728
# The wrapper's separately loaded 128x64 float32 embedding is live alongside the model.
RELOAD_CAPTURED_BYTES = 128 * 64 * 4
RELOAD_IDENTITY_FILES = {
    'jmlx-models/src/phase91/java/se/alipsa/jmlx/core/Phase91ModelReloadProbe.java',
    'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91CompileMemoryProbe.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXMemory.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXIO.java',
    'tools/hf-reference/goldens/mistral-window.json',
    'tools/hf-reference/goldens/checkpoints/mistral/config.json',
    'tools/hf-reference/goldens/checkpoints/mistral/generation_config.json',
    'tools/hf-reference/goldens/checkpoints/mistral/model.safetensors',
    'native/scratch/mlx-release-audit/mlx/backend/metal/allocator.cpp',
}
MEMORY_CASES_V19 = ('compile-memory-reuse', 'compile-memory-signatures', 'compile-memory-worker')
MEMORY_CASES = MEMORY_CASES_V19 + ('compile-memory-eager-reuse',
                                   'compile-memory-eager-signatures', 'compile-memory-eager-worker')
MEMORY_IDENTITY_FILES = {
    'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91CompileMemoryProbe.java',
    'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXMemory.java',
    'native/scratch/mlx-release-audit/mlx/backend/metal/allocator.cpp',
}
MODE_VALUES = {'compile-mode-disabled': 0, 'compile-mode-no-simplify': 1,
               'compile-mode-no-fuse': 2, 'compile-mode-enabled': 3}
MODE_CASES = tuple(MODE_VALUES)
CLEANUP_CASES = ('compile-cleanup-traced', 'compile-cleanup-untraced',
                 'compile-cleanup-explicit', 'compile-cleanup-partial')
SPECIALIZATION_CASES = ('compile-shaped', 'compile-shapeless')
SPECIALIZATION_COUNTS = {
    'compile-shaped': (1, 1, 2, 3, 3, 4, 5, 6, 6, 6),
    'compile-shapeless': (1, 1, 1, 1, 1, 2, 2, 3, 3, 3),
}
COMPILE_CASES = ('compile-unary', 'compile-binary', 'compile-throw', 'compile-invalid')
SCHEMA_8_PLUS = {'jmlx-phase91-async-probes-8', 'jmlx-phase91-async-probes-9',
                 'jmlx-phase91-async-probes-10', SCHEMA_11, SCHEMA_12,
                 SCHEMA_13, SCHEMA_14, SCHEMA_15, SCHEMA_16, SCHEMA_17, SCHEMA_18, SCHEMA_19, SCHEMA_20,
                 SCHEMA_21, SCHEMA_22, SCHEMA_23}
SCHEMA_7_PLUS = {'jmlx-phase91-async-probes-7'} | SCHEMA_8_PLUS
SCHEMA_6_PLUS = {'jmlx-phase91-async-probes-6'} | SCHEMA_7_PLUS
SCHEMA_5_PLUS = {'jmlx-phase91-async-probes-5'} | SCHEMA_6_PLUS
SCHEMA_4_PLUS = {'jmlx-phase91-async-probes-4'} | SCHEMA_5_PLUS

REQUIRED_FILES = {
    'tools/decode-performance/async_probe.py',
    'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91AsyncProbe.java',
    'native/install/lib/native-pin.properties',
    'native/install/lib/libmlx.dylib',
    'native/install/lib/libmlxc.dylib',
    'native/install/lib/mlx.metallib',
    'native/scratch/mlx-c/mlx/c/vector.cpp',
    'native/scratch/mlx-c/mlx/c/transforms.cpp',
    'native/scratch/mlx-release-audit/mlx/transforms.cpp',
    'native/scratch/mlx-release-audit/mlx/backend/metal/eval.cpp',
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def compile_observations(stdout, repetitions, case):
    """Finite shaped-trace observations, not production compile qualification."""
    check(case in COMPILE_CASES,
          'unknown compile case')
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_COMPILE_')]
    check(len(lines) == repetitions, 'missing or duplicated compile observations')
    observations = []
    for i, line in enumerate(lines):
        match = re.fullmatch(r'PHASE91_COMPILE_OBS (\d+) ([1-9]\d*) ([1-9]\d*) (\d+) (\d+)', line)
        check(match is not None, 'invalid compile observation marker')
        iteration, owner, callback, calls, failures = map(int, match.groups())
        check(iteration == i, 'compile observation order')
        check(owner == callback, 'compile callback left owner thread')
        check(not observations or owner == observations[0]['owner_thread'],
              'compile owner thread changed')
        check(calls == 1, 'unexpected compile trace count')
        check(failures == int(case in ('compile-throw', 'compile-invalid')),
              'wrong compile failure count')
        observations.append(dict(iteration=i, owner_thread=owner, callback_thread=callback,
                                 callbacks=calls, failures=failures))
    return observations


def specialization_observations(stdout, repetitions, case):
    """Ten ordered specialization boundaries per repetition; no timing or memory claims."""
    check(case in SPECIALIZATION_CASES, 'unknown specialization case')
    counts = SPECIALIZATION_COUNTS[case]
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_SPECIALIZATION_')]
    check(len(lines) == repetitions * len(counts), 'missing or duplicated specialization observations')
    observations = []
    owner_thread = None
    for row, line in enumerate(lines):
        match = re.fullmatch(r'PHASE91_SPECIALIZATION_OBS (\d+) (\d+) ([1-9]\d*) ([1-9]\d*) (\d+)', line)
        check(match is not None, 'invalid specialization observation marker')
        iteration, step, owner, callback, calls = map(int, match.groups())
        check((iteration, step) == divmod(row, len(counts)), 'specialization observation order')
        check(owner == callback, 'specialization callback left owner thread')
        check(owner_thread is None or owner == owner_thread, 'specialization owner thread changed')
        owner_thread = owner
        check(calls == counts[step], 'unexpected specialization trace count')
        if step == 0:
            observations.append(dict(iteration=iteration, owner_thread=owner,
                                     callback_thread=callback, trace_counts=[]))
        observations[-1]['trace_counts'].append(calls)
    return observations


def mode_observations(stdout, repetitions, case):
    """Ten finite mode/creation boundaries; callback counts do not prove kernel fusion."""
    check(case in MODE_CASES, 'unknown mode case')
    initial = MODE_VALUES[case]
    modes = (initial, 0, 3, 1, 2, 3, initial, 3, 0, 3)
    counts = ((2, 4, 6, 8, 10, 12, 2, 14, 1, 2) if initial == 0
              else (1, 1, 1, 2, 2, 3, 1, 3, 1, 2))
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_MODE_')]
    check(len(lines) == repetitions * len(modes), 'missing or duplicated mode observations')
    observations = []
    owner_thread = None
    for row, line in enumerate(lines):
        match = re.fullmatch(r'PHASE91_MODE_OBS (\d+) (\d+) ([0-3]) ([1-9]\d*) ([1-9]\d*) (\d+)', line)
        check(match is not None, 'invalid mode observation marker')
        iteration, step, mode, owner, callback, calls = map(int, match.groups())
        check((iteration, step) == divmod(row, len(modes)), 'mode observation order')
        check(mode == modes[step], 'unexpected compile mode')
        check(owner == callback, 'mode callback left owner thread')
        check(owner_thread is None or owner == owner_thread, 'mode owner thread changed')
        owner_thread = owner
        check(calls == counts[step], 'unexpected mode trace count')
        observations.append(dict(iteration=iteration, step=step, mode=mode,
                                 owner_thread=owner, callback_thread=callback, callbacks=calls))
    return observations


def memory_observations(stdout, repetitions, case, schema=SCHEMA_20):
    """Finite device-buffer witnesses and broad process envelopes, not a graph-cache byte count."""
    heap_fields = schema == SCHEMA_20
    check(schema in {SCHEMA_19, SCHEMA_20}, 'unknown memory schema')
    check(case in (MEMORY_CASES if heap_fields else MEMORY_CASES_V19), 'unknown memory case')
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_MEMORY_')]
    check(len(lines) == 1 + repetitions * 3, 'missing or duplicated memory observations')
    match = re.fullmatch(r'PHASE91_MEMORY_ANCHOR ' + r'(\d+) ' * (5 if heap_fields else 3) + r'(\d+)', lines[0])
    check(match is not None, 'invalid memory anchor')
    keys = ('active_bytes', 'cached_bytes', 'peak_bytes', 'rss_bytes')
    if heap_fields:
        keys += ('heap_used_bytes', 'heap_committed_bytes')
    anchor = dict(zip(keys, map(int, match.groups())))
    check(anchor['peak_bytes'] >= anchor['active_bytes'] and anchor['rss_bytes'] > 0,
          'invalid memory anchor counters')
    if heap_fields:
        check(0 <= anchor['heap_used_bytes'] <= anchor['heap_committed_bytes'],
              'invalid memory anchor heap counters')
    observations = []
    owners = set()
    previous_peak = anchor['peak_bytes']
    for row, line in enumerate(lines[1:]):
        match = re.fullmatch(r'PHASE91_MEMORY_OBS ' + r'(\d+) ' * (10 if heap_fields else 8) + r'(\d+)', line)
        check(match is not None, 'invalid memory observation marker')
        iteration, step, owner, callback, calls, active, cached, peak, rss, *heap = map(int, match.groups())
        check((iteration, step) == divmod(row, 3), 'memory observation order')
        check(owner > 0 and owner == callback, 'memory callback left owner thread')
        check(calls == (18 if '-eager-' in case else 16 if case.endswith('-signatures') else 1),
              'unexpected memory trace count')
        check(peak >= active and peak >= previous_peak and rss > 0, 'invalid memory counters')
        previous_peak = peak
        if heap_fields:
            check(0 <= heap[0] <= heap[1], 'invalid memory heap counters')
        if step == 0:
            if case.endswith('-worker'):
                check(owner not in owners, 'memory worker thread reused')
            else:
                check(not owners or owner in owners, 'memory owner thread changed')
            owners.add(owner)
            baseline = active
        else:
            check(owner == observations[-1]['owner_thread'], 'memory cycle owner changed')
            check(calls == observations[-1]['callbacks'], 'memory cycle trace count changed')
        if step == 1:
            check(active >= baseline + 1_048_576, 'captured weight retention witness missing')
        if step == 2:
            check(active <= baseline + 16_384, 'captured weight not released after close')
            check(active <= anchor['active_bytes'] + 16_384
                  and cached <= anchor['cached_bytes'] + 32 * 1024 * 1024
                  and rss <= anchor['rss_bytes'] + 128 * 1024 * 1024,
                  'memory finite envelope exceeded')
        observations.append(dict(iteration=iteration, step=step, owner_thread=owner,
                                 callback_thread=callback, callbacks=calls,
                                 **dict(zip(keys, (active, cached, peak, rss, *heap)))))
    result = dict(anchor=anchor, observations=observations)
    if heap_fields:
        closed = [o for o in observations if o['step'] == 2]
        deltas = [b['rss_bytes'] - a['rss_bytes'] for a, b in zip(closed, closed[1:])]
        result['after_close_trend'] = dict(
            transitions=len(deltas), positive_rss_transitions=sum(d > 0 for d in deltas),
            rss_increased_every_cycle=bool(deltas) and all(d > 0 for d in deltas),
            rss_net_growth_bytes=closed[-1]['rss_bytes'] - closed[0]['rss_bytes'],
            heap_used_net_growth_bytes=closed[-1]['heap_used_bytes'] - closed[0]['heap_used_bytes'],
            heap_committed_net_growth_bytes=(closed[-1]['heap_committed_bytes']
                                            - closed[0]['heap_committed_bytes']))
    return result


def reload_observations(stdout, repetitions, case):
    """Model reload witnesses: weights active while loaded, released after close."""
    check(case in RELOAD_CASES, 'unknown reload case')
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_RELOAD_')]
    check(len(lines) == 1 + repetitions * 3, 'missing or duplicated reload observations')
    keys = ('active_bytes', 'cached_bytes', 'peak_bytes', 'rss_bytes', 'heap_used_bytes',
            'heap_committed_bytes', 'gc_collections', 'allocated_bytes')
    match = re.fullmatch(r'PHASE91_RELOAD_ANCHOR ' + r'(\d+) ' * 7 + r'(\d+)', lines[0])
    check(match is not None, 'invalid reload anchor')
    anchor = dict(zip(keys, map(int, match.groups())))
    observations = []
    owners = set()
    previous = anchor
    for row, line in enumerate(lines[1:]):
        match = re.fullmatch(r'PHASE91_RELOAD_OBS ' + r'(\d+) ' * 12 + r'(\d+)', line)
        check(match is not None, 'invalid reload observation marker')
        iteration, step, owner, callback, calls, *values = map(int, match.groups())
        sample = dict(zip(keys, values))
        check((iteration, step) == divmod(row, 3), 'reload observation order')
        check(owner > 0 and owner == callback, 'reload callback left owner thread')
        check(calls == (2 if '-eager' in case else 1), 'unexpected reload trace count')
        check(sample['peak_bytes'] >= sample['active_bytes']
              and sample['peak_bytes'] >= previous['peak_bytes'] and sample['rss_bytes'] > 0
              and sample['gc_collections'] >= previous['gc_collections']
              and sample['allocated_bytes'] >= previous['allocated_bytes'],
              'invalid reload counters')
        check(0 <= sample['heap_used_bytes'] <= sample['heap_committed_bytes']
              == anchor['heap_committed_bytes'], 'reload heap was not fixed')
        previous = sample
        if step == 0:
            if case.endswith('-worker'):
                check(owner not in owners, 'reload worker thread reused')
            else:
                check(not owners or owner in owners, 'reload owner thread changed')
            owners.add(owner)
            baseline = sample['active_bytes']
        else:
            check(owner == observations[-1]['owner_thread'], 'reload cycle owner changed')
            check(calls == observations[-1]['callbacks'], 'reload cycle trace count changed')
        if step == 1:
            check(sample['active_bytes'] >= baseline + RELOAD_MODEL_BYTES + RELOAD_CAPTURED_BYTES,
                  'model weight retention witness missing')
        if step == 2:
            check(sample['active_bytes'] <= baseline + 16_384,
                  'model weights not released after close')
            check(sample['active_bytes'] <= anchor['active_bytes'] + 16_384
                  and sample['cached_bytes'] <= anchor['cached_bytes'] + 32 * 1024 * 1024
                  and sample['rss_bytes'] <= anchor['rss_bytes'] + 128 * 1024 * 1024,
                  'reload finite envelope exceeded')
        observations.append(dict(iteration=iteration, step=step, owner_thread=owner,
                                 callback_thread=callback, callbacks=calls, **sample))
    closed = [o for o in observations if o['step'] == 2]
    deltas = [b['rss_bytes'] - a['rss_bytes'] for a, b in zip(closed, closed[1:])]
    trend = dict(transitions=len(deltas), positive_rss_transitions=sum(d > 0 for d in deltas),
                 rss_increased_every_cycle=bool(deltas) and all(d > 0 for d in deltas))
    for name in ('rss_bytes', 'heap_used_bytes', 'gc_collections', 'allocated_bytes'):
        trend[name + '_net_growth'] = closed[-1][name] - closed[0][name]
    return dict(anchor=anchor, observations=observations, after_close_trend=trend)


def pipeline_expectation(case, iteration):
    """Recompute one iteration's scenario outcome from the reference tokens."""
    kind = case.removeprefix('pipeline-')
    step = iteration % (15 if kind == 'failure' else 16)
    reason, last, emitted = 'MAX_TOKENS', 15, 16
    if kind in ('eos', 'stop', 'failure'):
        last = PIPE_REFERENCE.index(PIPE_REFERENCE[step])
        reason = 'EOS' if kind == 'eos' else 'STOP_TOKEN'
        emitted = last + 1 if kind == 'eos' else last
    elif kind == 'cancel' and step < 15:
        reason, last, emitted = 'CANCELLED', step, step + 1
    elif kind == 'listener':
        reason, last, emitted = 'ABORTED', step, step + 1
    discarded = int(last < 15)
    committed = PIPE_PROMPT_LENGTH + last
    return dict(step=step, reason=reason, emitted=emitted, submitted=last + 1 + discarded,
                discarded=discarded, committed=committed, cache_length=committed + discarded)


def pipeline_observations(stdout, repetitions, case):
    """Two-step greedy pipeline: outcomes, committed offsets and drain classification."""
    check(case in PIPE_CASES, 'unknown pipeline case')
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_PIPE_')]
    check(len(lines) == 1 + repetitions, 'missing or duplicated pipeline observations')
    tokens = ','.join(map(str, PIPE_REFERENCE))
    match = re.fullmatch(r'PHASE91_PIPE_ANCHOR ' + tokens + r' (\d+)', lines[0])
    check(match is not None, 'invalid pipeline anchor')
    anchor = int(match.group(1))
    observations = []
    for iteration, line in enumerate(lines[1:]):
        match = re.fullmatch(r'PHASE91_PIPE_OBS (\d+) (\d+) ([A-Z_]+) ' + r'(\d+) ' * 6
                             + r'([a-z-]+) (\d+) (\d+)', line)
        check(match is not None, 'invalid pipeline observation marker')
        values = match.groups()
        check(int(values[0]) == iteration, 'pipeline observation order')
        row = dict(step=int(values[1]), reason=values[2], emitted=int(values[3]),
                   submitted=int(values[4]), discarded=int(values[5]),
                   committed=int(values[6]), cache_length=int(values[7]))
        pending, boundary = int(values[8]), values[9]
        expected = pipeline_expectation(case, iteration)
        # A poisoned successor may take the kept step's read down; its token is never assumed.
        lost = case == 'pipeline-failure' and row['reason'] == 'SPECULATIVE_FAILURE'
        if lost:
            expected['reason'] = 'SPECULATIVE_FAILURE'
        check(row == expected, 'pipeline outcome differs from the scenario')
        drain, active = int(values[10]), int(values[11])
        check(pending < row['submitted'], 'invalid pipeline pending count')
        check(boundary in (PIPE_FAILURE_BOUNDARIES if case == 'pipeline-failure' else ('none',)),
              'unexpected pipeline failure boundary')
        check(boundary in ('current', 'enqueue') if lost else boundary != 'current',
              'pipeline lost-step boundary')
        check((drain > 0) == bool(row['discarded']), 'pipeline drain timing')
        check(active <= anchor + 16_384, 'pipeline request memory retained')
        observations.append(dict(row, iteration=iteration, pending=pending, boundary=boundary,
                                 drain_nanos=drain, active_bytes=active))
    boundaries = {}
    for row in observations:
        boundaries[row['boundary']] = boundaries.get(row['boundary'], 0) + 1
    return dict(anchor_active_bytes=anchor, observations=observations, boundaries=boundaries,
                pending_total=sum(row['pending'] for row in observations))


def cleanup_observations(stdout, repetitions, case):
    """Finite cleanup/collection witnesses; free counts include empty placeholders."""
    check(case in CLEANUP_CASES, 'unknown cleanup case')
    partial = case == 'compile-cleanup-partial'
    cleaner = case in ('compile-cleanup-traced', 'compile-cleanup-untraced')
    stages = range(1, 7) if partial else (0,)
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_CLEANUP_')]
    check(len(lines) == repetitions * len(stages), 'missing or duplicated cleanup observations')
    observations = []
    owner_thread = None
    for row, line in enumerate(lines):
        match = re.fullmatch(r'PHASE91_CLEANUP_OBS ' + r'(\d+) ' * 11 + r'(\d+)', line)
        check(match is not None, 'invalid cleanup observation marker')
        (iteration, stage, owner, cleanup, callbacks, source, compiled, arena,
         runs, collected, polls, elapsed) = map(int, match.groups())
        expected_iteration, offset = divmod(row, len(stages))
        check((iteration, stage) == (expected_iteration, stages[offset]), 'cleanup observation order')
        check(owner > 0 and cleanup > 0, 'invalid cleanup thread')
        check(owner_thread is None or owner == owner_thread, 'cleanup owner thread changed')
        owner_thread = owner
        check((cleanup != owner) == cleaner, 'wrong cleanup execution thread')
        check(callbacks == int(case in ('compile-cleanup-traced', 'compile-cleanup-explicit')),
              'unexpected cleanup callback count')
        check((source, compiled, arena, runs) ==
              (int(stage not in (1, 2)), int(stage not in (1, 2, 3)), 1, 1),
              'wrong cleanup release counts')
        check(collected == int(cleaner), 'cleanup collection proof missing or unexpected')
        if cleaner:
            check(0 < elapsed <= CLEANER_MAX_ELAPSED_NANOS
                  and 0 <= polls <= CLEANER_MAX_POLLS and elapsed >= polls * 10_000_000
                  and (polls > 0 or elapsed <= CLEANER_ZERO_POLL_MAX_NANOS),
                  'invalid cleanup detection timing')
        else:
            check(polls == 0 and elapsed == 0, 'unexpected cleanup detection timing')
        observations.append(dict(iteration=iteration, stage=stage, owner_thread=owner,
                                 cleanup_thread=cleanup, callbacks=callbacks,
                                 source_frees=source, compiled_frees=compiled,
                                 arena_closes=arena, cleanup_runs=runs,
                                 collection_verified=bool(collected), polls=polls,
                                 elapsed_nanos=elapsed))
    return observations


def delayed_gpu_failure_observations(stdout, repetitions, case, schema=SCHEMA_14):
    """Schemas 12 to 14: attempt-counted, GPU-only delayed failure observations.

    Schema 12 printed a constant before the CPU-drain flag. Schemas 13 and 14 print both
    observe drain results and the number of raced attempts that drained dirty. Schema 14
    renames the retained-input field.
    """
    check(case in ('failure-metal', 'failure-cache'), 'unknown failure case')
    lines = [line for line in stdout.splitlines() if line.startswith('PHASE91_FAILURE_')]
    check(len(lines) == repetitions, 'missing or duplicated failure observations')
    observations = []
    drains = (r'1 (?P<cpu>[01])' if schema == SCHEMA_12
              else r'(?P<gpu>[01]) (?P<cpu>[01]) (?P<raced>[0-3])')
    for i, line in enumerate(lines):
        match = re.fullmatch(r'PHASE91_FAILURE_OBS (\d+) ([1-9]\d*) ([1-4]) gpu '
                             r'([A-Za-z0-9+/=]+) ' + drains + r'( 1)?', line)
        check(match is not None, 'invalid failure observation marker')
        groups = match.groupdict()
        iteration, thread, attempts, encoded = match.groups()[:4]
        cpu_drain, committed = groups['cpu'], match.groups()[-1]
        check(int(iteration) == i, 'failure observation order')
        check(cpu_drain == '1', 'CPU drain did not rethrow the original cause')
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
                                 cpu_drain_rethrew=True))
        retained = 'retained_input_intact' if schema == SCHEMA_14 else 'committed_state_verified'
        observations[-1][retained] = case == 'failure-cache'
        if schema != SCHEMA_12:
            check(groups['gpu'] == '1', 'GPU drain rethrew after the observe')
            check(int(groups['raced']) < int(attempts),
                  'more dirty raced drains than raced attempts')
            observations[-1].update(gpu_drain_clean=True,
                                    raced_dirty_drains=int(groups['raced']))
    return observations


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
    check(case in ('stream-owner', 'stream-workers', 'stream-foreign', 'stream-virtual'),
          'unknown stream case')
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



def verify(root=None, producer='51a519a5c8cc6729ccbef2b8d87f9d8b07a7c8e9',
           require_compiled=False):
    root = Path(__file__).resolve().parent if root is None else Path(root)
    # The findings live outside the evidence bundle. Git additionally binds tracked
    # source digests to the recorded producer, rather than to today's working tree.
    checkout = next((parent for parent in Path(__file__).resolve().parents
                     if (parent / 'req/plans/phase9-1-wp1-async-findings.md').is_file()),
                    Path.cwd())
    try:
        checkout = Path(subprocess.check_output(
            ['git', '-C', str(checkout), 'rev-parse', '--show-toplevel'], stderr=subprocess.DEVNULL,
            text=True).strip())
        has_git = True
    except (OSError, subprocess.CalledProcessError):
        has_git = False
    findings = checkout / 'req/plans/phase9-1-wp1-async-findings.md'
    anchor = f"{root.name}/index.json SHA-256: `{hashlib.sha256((root / 'index.json').read_bytes()).hexdigest()}`"

    index = json.loads((root / 'index.json').read_text())
    check(index['schema'] == 'jmlx-phase91-async-evidence-1', 'evidence index schema')
    expected = set(index['files']) | {'README.md', 'index.json', 'verify-evidence.py'}
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    check(actual == expected, 'missing or unexpected evidence file')
    for name, pin in index['files'].items():
        path = root / name
        check(not path.is_symlink(), name)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == pin['sha256'], name)
    report = json.loads((root / 'report.json').read_text())
    cleaner_timing = report['schema'] in SCHEMA_5_PLUS
    scope_cases = ('cleaner-child', 'cleaner-tree')
    runtime_identity = report['schema'] in {
        'jmlx-phase91-async-probes-2', 'jmlx-phase91-async-probes-3'} | SCHEMA_4_PLUS
    check(report['head'] == producer, 'producer commit')
    check(report['status'] == 'passed', 'probe run did not pass')
    check(report['qualification'] == 'partial-wp1-evidence', 'qualification overclaim')
    check(report['default_enablement'] is False, 'default enablement overclaim')
    check(report['compile_environment'] == {'present': False, 'value': None},
          'inherited compile environment')
    required_files = REQUIRED_FILES
    if report['schema'] in SCHEMA_4_PLUS:
        required_files = required_files | {
            'jmlx-core/src/main/java/se/alipsa/jmlx/memory/MLXScope.java',
            'jmlx-ffi/src/testFixtures/java/se/alipsa/jmlx/ffi/NativeMemoryProbe.java',
            'native/scratch/mlx-c/mlx/c/array.cpp',
            'native/scratch/mlx-c/mlx/c/private/array.h'}
    if report['schema'] in SCHEMA_8_PLUS:
        required_files = required_files | {
            'jmlx-core/src/test/java/se/alipsa/jmlx/memory/ScopeProbeAccess.java'}
    if report['schema'] in {'jmlx-phase91-async-probes-9', 'jmlx-phase91-async-probes-10',
                            SCHEMA_11, SCHEMA_12, SCHEMA_13, SCHEMA_14}:
        required_files = required_files | {
            'native/scratch/mlx-c/mlx/c/stream.cpp',
            'native/scratch/mlx-release-audit/mlx/stream.cpp',
            'native/scratch/mlx-release-audit/mlx/backend/metal/device.cpp',
            'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXArray.java',
            'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLX.java',
            'jmlx-core/src/main/java/se/alipsa/jmlx/core/NativeOps.java'}
    if report['schema'] == 'jmlx-phase91-async-probes-10':
        required_files = required_files | {
            'jmlx-ffi/src/main/java/se/alipsa/jmlx/ffi/NativeLoader.java',
            'native/scratch/mlx-c/mlx/c/linalg.cpp',
            'native/scratch/mlx-release-audit/mlx/backend/cpu/encoder.h',
            'native/scratch/mlx-release-audit/mlx/backend/cpu/inverse.cpp',
            'native/scratch/mlx-release-audit/mlx/error.h',
            'native/scratch/mlx-release-audit/mlx/linalg.cpp',
            'native/scratch/mlx-release-audit/mlx/scheduler.cpp',
        }
    if report['schema'] in {SCHEMA_11, SCHEMA_12, SCHEMA_13, SCHEMA_14}:
        # Cross-stream event poisoning: CPU task error -> poisoned CPU event ->
        # poisoned GPU encoder -> Error::check throws and clears at synchronize.
        required_files = required_files | {
            'jmlx-ffi/src/main/java/se/alipsa/jmlx/ffi/NativeLoader.java',
            'native/scratch/mlx-c/mlx/c/linalg.cpp',
            'native/scratch/mlx-c/mlx/c/stream.cpp',
            'native/scratch/mlx-release-audit/mlx/backend/cpu/encoder.h',
            'native/scratch/mlx-release-audit/mlx/backend/cpu/inverse.cpp',
            'native/scratch/mlx-release-audit/mlx/backend/metal/device.cpp',
            'native/scratch/mlx-release-audit/mlx/backend/metal/event.cpp',
            'native/scratch/mlx-release-audit/mlx/backend/metal/event.h',
            'native/scratch/mlx-release-audit/mlx/error.h',
            'native/scratch/mlx-release-audit/mlx/event.h',
            'native/scratch/mlx-release-audit/mlx/linalg.cpp',
            'native/scratch/mlx-release-audit/mlx/scheduler.cpp',
        }
    if report['schema'] in {SCHEMA_13, SCHEMA_14}:
        required_files = required_files | {
            'native/scratch/mlx-release-audit/mlx/backend/metal/fence.cpp',
            'native/scratch/mlx-release-audit/mlx/utils.h'}
    if report['schema'] in {SCHEMA_15, SCHEMA_16, SCHEMA_17, SCHEMA_18, SCHEMA_19, SCHEMA_20,
                            SCHEMA_21}:
        required_files = required_files | {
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
        }
    if report['schema'] in {SCHEMA_19, SCHEMA_20}:
        required_files = required_files | MEMORY_IDENTITY_FILES
    if report['schema'] == SCHEMA_21:
        # The reload suite applies the same compile facade and native sources.
        required_files = required_files | RELOAD_IDENTITY_FILES
    if report['schema'] == SCHEMA_22:
        required_files = required_files | PIPE_IDENTITY_FILES
    if report['schema'] == SCHEMA_23:
        required_files = required_files | PIPE_IDENTITY_FILES_V23
    if report['schema'] == SCHEMA_16:
        required_files = required_files | {'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXShape.java'}
    if report['schema'] == SCHEMA_18:
        required_files = required_files | {'native/scratch/mlx-c/mlx/c/compile.h'}
    if report['schema'] == SCHEMA_17:
        required_files = required_files | {
            'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91CompileCleanupProbe.java',
            'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXGrad.java'}
    check(set(report['file_sha256']) == required_files, 'source/native digest file set')
    for name, value in report['file_sha256'].items():
        check(sha256(value), f'missing or invalid source/native digest: {name}')
        if has_git and name in {
                'jmlx-models/src/phase91/java/se/alipsa/jmlx/core/Phase91PipelineProbe.java',
                'jmlx-models/src/main/java/se/alipsa/jmlx/models/DecoderModel.java',
                'jmlx-models/src/main/java/se/alipsa/jmlx/models/GenerationLoop.java',
                'jmlx-core/src/main/java/se/alipsa/jmlx/nn/KVCache.java',
                'jmlx-models/src/phase91/java/se/alipsa/jmlx/core/Phase91ModelReloadProbe.java',
                'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXIO.java',
                'tools/hf-reference/goldens/mistral-window.json',
                'tools/hf-reference/goldens/checkpoints/mistral/config.json',
                'tools/hf-reference/goldens/checkpoints/mistral/generation_config.json',
                'tools/hf-reference/goldens/checkpoints/mistral/model.safetensors',
                'jmlx-ffi/src/main/java/se/alipsa/jmlx/ffi/NativeLoader.java',
                'tools/decode-performance/async_probe.py',
                'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91AsyncProbe.java',
                'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91CompileMemoryProbe.java',
                'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXMemory.java',
                'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91CompileProbe.java',
                'jmlx-core/src/test/java/se/alipsa/jmlx/core/Phase91CompileCleanupProbe.java',
                'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXGrad.java',
                'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXOps.java',
                'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXShape.java',
                'jmlx-core/src/main/java/se/alipsa/jmlx/memory/MLXScope.java',
                'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLXArray.java',
                'jmlx-core/src/main/java/se/alipsa/jmlx/core/MLX.java',
                'jmlx-core/src/main/java/se/alipsa/jmlx/core/NativeOps.java',
                'jmlx-core/src/test/java/se/alipsa/jmlx/memory/ScopeProbeAccess.java',
                'jmlx-ffi/src/testFixtures/java/se/alipsa/jmlx/ffi/NativeMemoryProbe.java'}:
            try:
                source = subprocess.check_output(['git', '-C', str(checkout), 'show',
                                                  f'{producer}:{name}'],
                                                 stderr=subprocess.DEVNULL)
            except (OSError, subprocess.CalledProcessError):
                raise ValueError(f'producer source unavailable: {producer}:{name}; '
                                 'fetch producer history before verification') from None
            check(hashlib.sha256(source).hexdigest() == value,
                  f'producer source digest mismatch: {name}')
    check(findings.is_file(), 'findings anchor document missing')
    findings_text = findings.read_text()
    check(anchor in findings_text, 'evidence index differs from findings anchor')
    verifier_pins = re.findall(r'^Shared WP1 verifier SHA-256: `([0-9a-f]{64})`$',
                               findings_text, re.MULTILINE)
    check(verifier_pins == [hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],
          'shared verifier differs from findings anchor (expected exactly one pin)')
    if root.name != 'phase9-1-wp1-async-2026-12-15':
        prefix = f'WP1 launcher {root.name}/verify-evidence.py SHA-256: `'
        launcher_pins = re.findall(rf'^{re.escape(prefix)}([0-9a-f]{{64}})`$',
                                   findings_text, re.MULTILINE)
        launcher_digest = hashlib.sha256((root / 'verify-evidence.py').read_bytes()).hexdigest()
        check(launcher_pins == [launcher_digest], 'bundle launcher differs from findings pin')
    host = report.get('host')
    check(isinstance(host, list) and len(host) > 1 and host[1] == '<operator-host>',
          'hostname not normalized')
    for name in sorted(expected):
        text = (root / name).read_text()
        # Decode every JSON file so escaped slashes cannot hide local paths.
        if name.endswith('.json'):
            text += '\n' + json.dumps(json.loads(text))
        check(not re.search(r'/(?:Users|home)/[^/<]', text, re.IGNORECASE),
              f'unnormalized absolute home path: {name}')
        # This heuristic detects only .local hostnames. The normalized report no
        # longer identifies the original host, so bare hostnames need manual review.
        check(not re.search(r'\b[A-Za-z0-9][A-Za-z0-9-]*\.local\b', text, re.IGNORECASE),
              f'unnormalized local hostname: {name}')
    if report['schema'] in {SCHEMA_13, SCHEMA_14}:
        check('MLX_METAL_FAST_SYNCH' not in report['inherited_environment'],
              'fast fence environment')
    if runtime_identity:
        check(isinstance(report['inherited_environment'], dict)
              and all(isinstance(k, str) and isinstance(v, str)
                      for k, v in report['inherited_environment'].items()),
              'inherited environment missing or invalid')
        check('MLX_DISABLE_COMPILE' not in report['inherited_environment'],
              'inherited compile environment')
        check(not any(re.search('TOKEN|SECRET|PASSWORD|KEY', key, re.IGNORECASE)
                      for key in report['inherited_environment']),
              'secret-bearing inherited environment key')
        check(not any(re.search(r'(?:PASSWORD|SECRET|TOKEN|KEY)\s*=|\bhf_[A-Za-z0-9]{20,}',
                                value, re.IGNORECASE)
                      for value in report['inherited_environment'].values()),
              'secret-bearing inherited environment value')
        check(report['precision_environments'] == [{'MLX_ENABLE_TF32': p} for p in ('1', '0')],
              'precision environments')
        check(sha256(report['java']['sha256']) and report['java']['path'], 'java identity')
        check(type(report['repetitions']) is int and report['repetitions'] > 0,
              'invalid repetitions')
    else:
        check(report['schema'] == 'jmlx-phase91-async-probes-1', 'unknown report schema')
    if report['schema'] in {'jmlx-phase91-async-probes-3'} | SCHEMA_4_PLUS:
        check('workload' in report, 'workload identity missing from report')
    if 'workload' in report:
        check(runtime_identity
              and report['workload'] in {'MATMUL_128', 'MATMUL_16', 'MATMUL_512',
                                         'TRANSPOSED_128', 'FANOUT_128'},
              'unknown async workload')
    if require_compiled:
        compiled = report['compiled_identity']
        check(sha256(compiled['probe_class_sha256']), 'compiled probe digest missing')
        for entry in compiled['entries']:
            if entry['kind'] == 'jar':
                check(sha256(entry['sha256']), 'classpath jar digest missing')
            elif entry['kind'] == 'directory':
                check(sha256(entry['files_sha256']), 'directory digest missing')
                check(type(entry['file_count']) is int and entry['file_count'] >= 0,
                      'invalid file count')
            elif entry['kind'] == 'class-directory':
                check(sha256(entry['classes_sha256']), 'class directory digest missing')
                check(type(entry['class_count']) is int and entry['class_count'] >= 0,
                      'invalid class count')
            else:
                check(entry['kind'] == 'absent-directory', 'unknown classpath entry kind')
        for module in ('jmlx-core', 'jmlx-ffi'):
            check(any((e['path'].endswith(module + '/build/classes/java/main')
                       and e.get('file_count', e.get('class_count', 0)) > 0)
                      or (e['kind'] == 'jar' and Path(e['path']).name.startswith(module + '-')
                          and not e['path'].endswith('-test-fixtures.jar'))
                      for e in compiled['entries']), f'compiled main classes/jar missing: {module}')
    cases = ('vector', 'inputs', 'output', 'parent')
    if report['schema'] in SCHEMA_4_PLUS:
        suites = {'ownership', 'cleaner'}
        if report['schema'] in SCHEMA_6_PLUS:
            suites.add('cleaner-scopes')
        if report['schema'] in SCHEMA_8_PLUS:
            suites.add('cleaner-retention')
        if report['schema'] == 'jmlx-phase91-async-probes-9':
            suites = {'streams'}
            check(report['repetitions'] == 64, 'stream suite requires 64 repetitions')
        if report['schema'] == 'jmlx-phase91-async-probes-10':
            suites = {'failures'}
            check(report['repetitions'] == 64, 'failure suite requires 64 repetitions')
        if report['schema'] in {SCHEMA_11, SCHEMA_12, SCHEMA_13, SCHEMA_14}:
            suites = {'failures-metal'}
            check(report['repetitions'] == 64, 'failure suite requires 64 repetitions')
        if report['schema'] == SCHEMA_15:
            suites = {'compile-lifecycle'}
            check(report['repetitions'] == 64, 'compile suite requires 64 repetitions')
        if report['schema'] == SCHEMA_16:
            suites = {'compile-specialization'}
            check(report['repetitions'] == 64, 'specialization suite requires 64 repetitions')
        if report['schema'] in {SCHEMA_19, SCHEMA_20}:
            suites = {'compile-memory'}
            check(report['repetitions'] == 64, 'memory suite requires 64 repetitions')
        if report['schema'] == SCHEMA_21:
            suites = {'compile-reload'}
            check(report['repetitions'] == 64, 'reload suite requires 64 repetitions')
        if report['schema'] in PIPE_SCHEMAS:
            suites = {'pipeline'}
            check(report['repetitions'] == 64, 'pipeline suite requires 64 repetitions')
            check('MLX_METAL_FAST_SYNCH' not in report['inherited_environment'],
                  'fast synchronization removes the fence this suite depends on')
        if report['schema'] == SCHEMA_18:
            suites = {'compile-modes'}
            check(report['repetitions'] == 64, 'mode suite requires 64 repetitions')
        if report['schema'] == SCHEMA_17:
            suites = {'compile-cleanup'}
            check(report['repetitions'] == 64, 'cleanup suite requires 64 repetitions')
        check(report.get('probe_suite') in suites, 'unknown async probe suite')
        if report['probe_suite'] == 'compile-memory':
            check(report['workload'] == 'MATMUL_128', 'memory suite requires MATMUL_128')
            cases = MEMORY_CASES_V19 if report['schema'] == SCHEMA_19 else MEMORY_CASES
        if report['probe_suite'] == 'compile-reload':
            check(report['workload'] == 'MATMUL_128', 'reload suite requires MATMUL_128')
            cases = RELOAD_CASES
        if report['probe_suite'] == 'pipeline':
            check(report['workload'] == 'MATMUL_128', 'pipeline suite requires MATMUL_128')
            cases = PIPE_CASES
        if report['probe_suite'] == 'compile-modes':
            check(report['workload'] == 'MATMUL_128', 'mode suite requires MATMUL_128')
            cases = MODE_CASES
        if report['probe_suite'] == 'compile-cleanup':
            check(report['workload'] == 'MATMUL_128', 'cleanup suite requires MATMUL_128')
            cases = CLEANUP_CASES
        if report['probe_suite'] == 'compile-specialization':
            check(report['workload'] == 'MATMUL_128', 'specialization suite requires MATMUL_128')
            cases = SPECIALIZATION_CASES
        if report['probe_suite'] == 'compile-lifecycle':
            check(report['workload'] == 'MATMUL_128', 'compile suite requires MATMUL_128')
            cases = COMPILE_CASES
        if report['probe_suite'] == 'failures':
            check(report['workload'] == 'MATMUL_128', 'failure suite requires MATMUL_128')
            cases = ('failure-input', 'failure-async')
        if report['probe_suite'] == 'failures-metal':
            check(report['workload'] == 'MATMUL_128', 'failure suite requires MATMUL_128')
            cases = ('failure-metal', 'failure-cache')
        if report['probe_suite'] == 'streams':
            check(report['workload'] == 'MATMUL_128', 'stream suite requires MATMUL_128')
            cases = ('stream-owner', 'stream-workers', 'stream-foreign', 'stream-virtual')
        if report['probe_suite'] == 'cleaner-scopes':
            check(report['workload'] == 'MATMUL_128', 'Cleaner suite requires MATMUL_128')
            cases = scope_cases
        if report['probe_suite'] == 'cleaner':
            check(report['workload'] == 'MATMUL_128', 'Cleaner suite requires MATMUL_128')
            cases = ('cleaner',)
        if report['probe_suite'] == 'cleaner-retention':
            check(report['workload'] == 'MATMUL_128', 'Cleaner suite requires MATMUL_128')
            cases = ('cleaner-retained-parent',)
    expected_cases = {(p, c) for p in ('1', '0') for c in cases}
    check(len(report['cases']) == len(expected_cases), 'case count')
    check({(r['precision'], r['case']) for r in report['cases']} == expected_cases, 'case set')
    check(report['prelaunch_memory']['free_percentage'] >= 50, 'prelaunch memory gate')
    for row in report['cases']:
        command = row['command']
        if report['schema'] in SCHEMA_4_PLUS:
            check(command[-3:] == ['se.alipsa.jmlx.core.Phase91AsyncProbe',
                                   row['case'], str(report['repetitions'])],
                  'probe case or repetitions differ from executed command')
        if runtime_identity:
            check(bool(command) and command[0] == report['java']['path'],
                  'java path differs from executed command')
        if require_compiled:
            check(command.count('-cp') == 1 and command.index('-cp') + 1 < len(command),
                  'executed command classpath missing or invalid')
            check(command[command.index('-cp') + 1].split(':')
                  == [entry['path'] for entry in compiled['entries']],
                  'classpath differs from compiled identity')
        if report['schema'] == SCHEMA_21:
            check(all(command.count(flag) == 1 for flag in RELOAD_JVM_FLAGS),
                  'reload heap flags missing from executed command')
        workload_args = [arg for arg in command if arg.startswith('-Djmlx.phase91.workload=')]
        check(not workload_args or 'workload' in report, 'workload identity missing from report')
        if 'workload' in report:
            check(workload_args == ['-Djmlx.phase91.workload=' + report['workload']],
                  'workload differs from executed command')
        check(row['status'] == 'passed' and row['exit_code'] == 0, 'case did not pass')
        check(row['memory_after']['free_percentage'] >= 40, 'in-run memory floor')
        stdout = (root / f"tf32-{row['precision']}-{row['case']}" / 'stdout.txt').read_text()
        check(f"TF32={row['precision']}; default device GPU" in stdout, 'GPU/precision marker')
        size = {'MATMUL_16': 16, 'MATMUL_512': 512}.get(report.get('workload'), 128)
        check(re.findall(r'default device GPU; matrix size (\d+)$', stdout, re.MULTILINE)
              == [str(size)], 'matrix size marker')
        check(f"PHASE91_ASYNC_OK {row['case']} {report.get('repetitions', 64)}" in stdout,
              'completion marker')
        if 'workload' in report:
            check([line for line in stdout.splitlines() if line.startswith('PHASE91_WORKLOAD ')]
                  == ['PHASE91_WORKLOAD ' + report['workload']],
                  'workload marker missing or differs from report')
        if runtime_identity and row['case'] in {
                'inputs', 'output', 'parent'}:
            pending = row.get('pending_at_close')
            check(isinstance(pending, dict) and set(pending) == {'pending', 'total'}
                  and type(pending['pending']) is int and type(pending['total']) is int
                  and pending['total'] == report['repetitions']
                  and 0 <= pending['pending'] <= pending['total'],
                  'missing or invalid pending-at-close counts')
            lines = [line for line in stdout.splitlines()
                     if line.startswith('PHASE91_PENDING_AT_CLOSE ')]
            check(lines == [f"PHASE91_PENDING_AT_CLOSE {row['case']} "
                            f"{pending['pending']}/{pending['total']}"],
                  'pending-at-close marker missing or differs from report')
        elif runtime_identity:
            check('pending_at_close' not in row,
                  f"unexpected {row['case']} pending-at-close observation")
            check(not any(line.startswith('PHASE91_PENDING_AT_CLOSE')
                          for line in stdout.splitlines()),
                  f"unexpected {row['case']} pending-at-close marker")
        retained_parent = row['case'] == 'cleaner-retained-parent'
        if row['case'] == 'cleaner' or row['case'] in scope_cases or retained_parent:
            scoped = row['case'] in scope_cases or retained_parent
            child_only = row['case'] == 'cleaner-child' or retained_parent
            parent_delta = child_only and report['schema'] in SCHEMA_7_PLUS
            scope_count = 2 if row['case'] == 'cleaner-tree' else 1
            observations = row.get('cleaner_observations')
            check(isinstance(observations, list) and len(observations) == report['repetitions'],
                  'missing or duplicated Cleaner observations')
            expected_lines = []
            for i, observation in enumerate(observations):
                check(isinstance(observation, dict) and set(observation) == {
                    'iteration', 'pending_before_drop', 'scope_collected', 'baseline_bytes',
                    'before_drop_bytes', 'after_cleaner_bytes'} |
                    ({'elapsed_nanos', 'polls'} if cleaner_timing else set()) |
                    ({'collected_scopes', 'parent_verified'} if scoped else set()) |
                    ({'pre_parent_bytes'} if parent_delta else set()) |
                    ({'registered_children', 'remaining_children'} if retained_parent else set()),
                    'invalid Cleaner observation')
                check(type(observation['iteration']) is int and observation['iteration'] == i
                      and type(observation['pending_before_drop']) is bool
                      and observation['scope_collected'] is True
                      and all(type(observation[k]) is int and observation[k] >= 0 for k in (
                          'baseline_bytes', 'before_drop_bytes', 'after_cleaner_bytes')),
                      'invalid Cleaner observation')
                baseline = observation['baseline_bytes']
                before = observation['before_drop_bytes']
                after = observation['after_cleaner_bytes']
                check(before - baseline >= scope_count * 4_000_000 and after <= baseline + 16_384,
                      'Cleaner native memory reclamation not observed')
                expected_lines.append(f"PHASE91_CLEANER_OBS {i} "
                                      f"{int(observation['pending_before_drop'])} 1 "
                                      f"{baseline} {before} {after}")
                if cleaner_timing:
                    elapsed, polls = observation['elapsed_nanos'], observation['polls']
                    # Assumes the pinned HotSpot JDK 25 sleeps at least 10 ms per poll.
                    check(type(elapsed) is int and type(polls) is int
                          and 0 < elapsed <= CLEANER_MAX_ELAPSED_NANOS
                          and 0 <= polls <= CLEANER_MAX_POLLS and elapsed >= polls * 10_000_000
                          and (polls > 0 or elapsed <= CLEANER_ZERO_POLL_MAX_NANOS),
                          'invalid Cleaner detection timing')
                    expected_lines[-1] += f' {elapsed} {polls}'
                if scoped:
                    check(type(observation['collected_scopes']) is int
                          and observation['collected_scopes'] == scope_count
                          and type(observation['parent_verified']) is bool
                          and observation['parent_verified'] == child_only,
                          'invalid Cleaner scope/parent observation')
                    if child_only:
                        check(baseline >= 128 * 128 * 4 and after >= baseline - 16_384,
                              'retained parent allocation missing')
                    expected_lines[-1] += f' {scope_count} {int(child_only)}'
                    if parent_delta:
                        pre_parent = observation['pre_parent_bytes']
                        check(type(pre_parent) is int and pre_parent >= 0
                              and baseline - pre_parent >= 128 * 128 * 4,
                              'parent allocation delta missing or invalid')
                        expected_lines[-1] += f' {pre_parent}'
                    if retained_parent:
                        check(type(observation['registered_children']) is int
                              and type(observation['remaining_children']) is int
                              and observation['registered_children'] == 1
                              and observation['remaining_children'] == 0,
                              'retained parent child-holder counts invalid')
                        check(baseline == observations[0]['baseline_bytes']
                              and pre_parent == observations[0]['pre_parent_bytes'],
                              'retained parent baseline changed')
                        expected_lines[-1] += ' 1 0'
            check([line for line in stdout.splitlines() if line.startswith('PHASE91_CLEANER_OBS')]
                  == expected_lines, 'Cleaner markers missing or differ from report')
        else:
            check('cleaner_observations' not in row and 'PHASE91_CLEANER_OBS' not in stdout,
                  'unexpected Cleaner observations in ownership case')
        if report['schema'] == 'jmlx-phase91-async-probes-9':
            expected_streams = stream_observations(stdout, report['repetitions'], row['case'])
            check(json.dumps(row.get('stream_observations'), sort_keys=True)
                  == json.dumps(expected_streams, sort_keys=True),
                  'stream observations missing or differ from stdout')
        else:
            check('stream_observations' not in row and 'PHASE91_STREAM_' not in stdout,
                  'unexpected stream observations outside streams suite')
        if report['schema'] in {'jmlx-phase91-async-probes-10', SCHEMA_11}:
            expected_failures = failure_observations(stdout, report['repetitions'], row['case'])
            check(json.dumps(row.get('failure_observations'), sort_keys=True)
                  == json.dumps(expected_failures, sort_keys=True),
                  'failure observations missing or differ from stdout')
        elif report['schema'] in {SCHEMA_12, SCHEMA_13, SCHEMA_14}:
            expected_failures = delayed_gpu_failure_observations(
                stdout, report['repetitions'], row['case'], report['schema'])
            check(json.dumps(row.get('failure_observations'), sort_keys=True)
                  == json.dumps(expected_failures, sort_keys=True),
                  'failure observations missing or differ from stdout')
        else:
            check('failure_observations' not in row and 'PHASE91_FAILURE_' not in stdout,
                  'unexpected failure observations outside failures suite')
        if report['schema'] == SCHEMA_15:
            expected_compile = compile_observations(stdout, report['repetitions'], row['case'])
            check(json.dumps(row.get('compile_observations'), sort_keys=True)
                  == json.dumps(expected_compile, sort_keys=True),
                  'compile observations missing or differ from stdout')
        else:
            check('compile_observations' not in row and 'PHASE91_COMPILE_' not in stdout,
                  'unexpected compile observations outside compile suite')
        if report['schema'] == SCHEMA_16:
            expected_specialization = specialization_observations(
                stdout, report['repetitions'], row['case'])
            check(json.dumps(row.get('specialization_observations'), sort_keys=True)
                  == json.dumps(expected_specialization, sort_keys=True),
                  'specialization observations missing or differ from stdout')
        else:
            check('specialization_observations' not in row and 'PHASE91_SPECIALIZATION_' not in stdout,
                  'unexpected specialization observations outside specialization suite')
        if report['schema'] in {SCHEMA_19, SCHEMA_20}:
            expected_memory = memory_observations(
                stdout, report['repetitions'], row['case'], report['schema'])
            check(json.dumps(row.get('memory_observations'), sort_keys=True)
                  == json.dumps(expected_memory, sort_keys=True),
                  'memory observations missing or differ from stdout')
        else:
            check('memory_observations' not in row and 'PHASE91_MEMORY_' not in stdout,
                  'unexpected memory observations outside memory suite')
        if report['schema'] == SCHEMA_21:
            expected_reload = reload_observations(stdout, report['repetitions'], row['case'])
            check(json.dumps(row.get('reload_observations'), sort_keys=True)
                  == json.dumps(expected_reload, sort_keys=True),
                  'reload observations missing or differ from stdout')
        else:
            check('reload_observations' not in row and 'PHASE91_RELOAD_' not in stdout,
                  'unexpected reload observations outside reload suite')
        if report['schema'] in PIPE_SCHEMAS:
            expected_pipeline = pipeline_observations(stdout, report['repetitions'], row['case'])
            check(json.dumps(row.get('pipeline_observations'), sort_keys=True)
                  == json.dumps(expected_pipeline, sort_keys=True),
                  'pipeline observations missing or differ from stdout')
        else:
            check('pipeline_observations' not in row and 'PHASE91_PIPE_' not in stdout,
                  'unexpected pipeline observations outside pipeline suite')
        if report['schema'] == SCHEMA_18:
            expected_modes = mode_observations(stdout, report['repetitions'], row['case'])
            check(json.dumps(row.get('mode_observations'), sort_keys=True)
                  == json.dumps(expected_modes, sort_keys=True),
                  'mode observations missing or differ from stdout')
        else:
            check('mode_observations' not in row and 'PHASE91_MODE_' not in stdout,
                  'unexpected mode observations outside mode suite')
        if report['schema'] == SCHEMA_17:
            expected_cleanup = cleanup_observations(stdout, report['repetitions'], row['case'])
            check(json.dumps(row.get('cleanup_observations'), sort_keys=True)
                  == json.dumps(expected_cleanup, sort_keys=True),
                  'cleanup observations missing or differ from stdout')
        else:
            check('cleanup_observations' not in row and 'PHASE91_CLEANUP_' not in stdout,
                  'unexpected cleanup observations outside cleanup suite')
    if report['schema'] in {SCHEMA_12, SCHEMA_13, SCHEMA_14}:
        # One lost enqueue race anywhere in the suite exercises the retry path.
        check(any(o['attempts'] > 1 for row in report['cases']
                  for o in row['failure_observations']), 'no enqueue-race retry observed')
    receipt = json.loads((root / 'budget-receipt.json').read_text())
    entry = receipt['entry']
    check(report['reservation_outcome'] == 'finalized', 'reservation not finalized')
    check(entry['id'] == report['reservation_id'], 'reservation identity')
    check(entry['state'] == 'finished' and entry['bucket'] == 'shared_other', 'ledger disposition')
    check(entry['reserved_seconds'] == report['reserved_seconds'] == 300, 'reserved allowance')
    check(0 < entry['charged_seconds'] == report['charged_seconds'], 'elapsed charge')
    if report['schema'] == 'jmlx-phase91-async-probes-1':
        check(entry['charged_seconds'] < 300, 'historical elapsed charge')
    else:
        check(report['reservation_limit'] == 'soft', 'reservation semantics')
    check(receipt['open_reservations'] == 0, 'open reservations at inspection')
    print(f"WP1 async evidence verified: {len(report['cases'])} cases; partial WP1 only.")
    if not has_git:
        print('Producer-source check skipped: Git unavailable or checkout has no Git metadata; '
              'findings anchor and file checks only.')


def main(*args, **kwargs):
    try:
        verify(*args, **kwargs)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
