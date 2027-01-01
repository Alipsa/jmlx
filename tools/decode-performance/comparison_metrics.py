"""Phase 9.1 WP5 comparison metric contract and per-worker reductions (pure Python 3.9+).

Never edits or replaces v1/metrics.json (pinned by the frozen v1/protocol.json). Python arm P is
the frozen uninstrumented controlled Python worker; Java arms B/A/C/AC run the separately named
production-pipeline adapter and report native allocator and RSS samples outside timed intervals.
"""

import hashlib
import math

from metrics import number, paired_comparison, quantile, quantiles
from protocol import HERE, check, load_protocol, read_json

CONTRACT_PATH = HERE / 'v1/comparison-metrics.json'
CONTRACT_SHA256 = '5449f36dd544de09c5c7f30336beddd5b726ce9bbaa10b7344b9fb63b6ac8291'

METRIC_DEFINITIONS = {
    'streaming_decode_tps': ('tokens/second', True, '127 / (event_s[127] - event_s[0])'),
    'ttft_s': ('seconds', False, 'event_s[0]'),
    'full_generation_s': ('seconds', False, 'event_s[127]'),
    'inter_token_p50_s': ('seconds', False, 'type7P50(event_s[i] - event_s[i-1], i=1..127)'),
    'inter_token_p90_s': ('seconds', False, 'type7P90(event_s[i] - event_s[i-1], i=1..127)'),
}
TIMING_METRICS = tuple(METRIC_DEFINITIONS)
MEMORY_DEFINITIONS = {
    'active_bytes': ('bytes', False, 'median'),
    'cached_bytes': ('bytes', False, 'median'),
    'peak_active_bytes': ('bytes', False, 'max'),
    'sampled_rss_max_bytes': ('bytes', False, 'max'),
}
MEMORY_METRICS = tuple(MEMORY_DEFINITIONS)
ARM_OPTIONS = {
    'B': {'async_decode': False, 'compiled_activations': False},
    'A': {'async_decode': True, 'compiled_activations': False},
    'C': {'async_decode': False, 'compiled_activations': True},
    'AC': {'async_decode': True, 'compiled_activations': True},
}


def load_contract():
    raw = CONTRACT_PATH.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == CONTRACT_SHA256,
          'comparison metric contract sha256 pin')
    contract = read_json(CONTRACT_PATH)
    check(contract['schema'] == 'jmlx-decode-performance-comparison-metric-contract-1' and
          contract['status'] == 'preparatory-unfrozen' and
          contract['adapter'] == 'production-pipeline', 'comparison metric contract schema/status')
    check(contract['metrics'] == {
        key: {'unit': unit, 'higher_is_better': direction, 'request_statistic': statistic}
        for key, (unit, direction, statistic) in METRIC_DEFINITIONS.items()},
        'comparison timing metric definitions')
    expected_memory = {key: {'unit': unit, 'higher_is_better': direction, 'reducer': reducer,
                            'worker_statistic': contract['memory_metrics'][key]['worker_statistic']}
                       for key, (unit, direction, reducer) in MEMORY_DEFINITIONS.items()}
    check(contract['memory_metrics'] == expected_memory and
          set(contract['memory_metrics']) == set(MEMORY_DEFINITIONS), 'memory metric definitions')
    for key, (_, _, reducer) in MEMORY_DEFINITIONS.items():
        check(reducer in ('median', 'max') and
              contract['memory_metrics'][key]['unit'] == 'bytes', 'memory reducer/unit')
    check(contract['java_arm_options'] == ARM_OPTIONS and
          contract['arms'] == ['B', 'A', 'C', 'AC', 'P'], 'arm flag table')
    check(contract['quantile'] == 'type-7' and
          contract['worker_statistic'] ==
          'type7P50 of the 20 measured request statistics for timing metrics' and
          contract['first_and_warmups_included'] is False and
          contract['pool_sessions'] is False and contract['blocks'] == 6 and
          contract['sessions_per_precision'] == 2 and
          contract['minimum_relative_threshold'] == .05 and
          contract['qualification_status'] == 'pending' and
          contract['default_enablement'] is False, 'comparison metric reduction policy')
    protocol, _ = load_protocol()
    check(protocol['metric_contract']['sha256'] != CONTRACT_SHA256,
          'comparison contract must be distinct from baseline metrics.json')
    return contract


def request_timing(request, index):
    """Java production-pipeline request timing checks and recomputed request statistics."""
    kind = 'first' if index == 0 else 'warmup' if index < 6 else 'measured'
    check(type(request.get('index')) is int and request['index'] == index and
          request.get('kind') == kind, 'request index/kind')
    check(request.get('prime_excluded') is True and
          request.get('finish_reason') == 'max-tokens',
          'fixed 128-token max-tokens finish contract')
    tokens, events = request.get('tokens'), request.get('event_s')
    check(type(request.get('emitted')) is int and request['emitted'] == 128 and
          isinstance(tokens, list) and isinstance(events, list) and
          len(tokens) == len(events) == 128 and
          all(type(token) is int and 0 <= token < 2 ** 31 for token in tokens), '128 tokens/events')
    for value in events:
        number(value, 'event time')
    check(all(end > start for start, end in zip(events, events[1:])), 'event times must increase')
    gaps = [end - start for start, end in zip(events, events[1:])]
    throughput = number(127 / (events[-1] - events[0]), 'recomputed decode throughput')
    check(type(request.get('streaming_decode_tps')) in (int, float) and
          math.isclose(request['streaming_decode_tps'], throughput, rel_tol=1e-12, abs_tol=1e-9),
          'decode throughput differs from token event times')
    check(request.get('ttft_s') == events[0] and
          request.get('full_generation_s') == events[-1] and
          type(request.get('return_s')) in (int, float) and
          math.isfinite(request['return_s']) and request['return_s'] >= events[-1] and
          request.get('prefill_s') is None and
          number(request.get('prime_s'), 'prime_s', zero=True) >= 0,
          'latency differs from production-pipeline event/return boundaries')
    check(type(request.get('io_affected')) is bool, 'request I/O label required')
    return {'tokens': list(tokens),
            'metrics': {'streaming_decode_tps': throughput,
                        'ttft_s': number(request['ttft_s'], 'ttft_s'),
                        'full_generation_s': number(request['full_generation_s'],
                                                    'full_generation_s'),
                        'inter_token_p50_s': quantile(gaps, .5),
                        'inter_token_p90_s': quantile(gaps, .9)},
            'io_affected': request['io_affected']}


def python_request_timing(request, index):
    """Frozen Python controlled worker has no return_s field; check its own boundaries."""
    kind = 'first' if index == 0 else 'warmup' if index < 6 else 'measured'
    check(type(request.get('index')) is int and request['index'] == index and
          request.get('kind') == kind, 'request index/kind')
    check(request.get('prime_excluded') is True and
          request.get('finish_reason') == 'controlled-max-tokens' and
          request.get('unused_lookahead_forwards') == 0 and request.get('memory') is None,
          'python controlled timing contract')
    tokens, events = request.get('tokens'), request.get('event_s')
    check(type(request.get('emitted')) is int and request['emitted'] == 128 and
          isinstance(tokens, list) and isinstance(events, list) and
          len(tokens) == len(events) == 128 and
          all(type(token) is int and token >= 0 for token in tokens), 'python 128 tokens/events')
    for value in events:
        number(value, 'event time')
    check(all(end > start for start, end in zip(events, events[1:])), 'python event times increase')
    gaps = [end - start for start, end in zip(events, events[1:])]
    throughput = number(127 / (events[-1] - events[0]), 'recomputed decode throughput')
    check(type(request.get('streaming_decode_tps')) in (int, float) and
          math.isclose(request['streaming_decode_tps'], throughput, rel_tol=1e-12, abs_tol=1e-9) and
          request.get('ttft_s') == events[0] and request.get('full_generation_s') == events[-1] and
          request.get('prefill_s') <= events[0] and
          type(request.get('io_affected')) is bool and
          request['prefill_s'] > 0, 'python controlled latency boundaries')
    number(request['prefill_s'], 'prefill_s')
    return {'tokens': list(tokens),
            'metrics': {'streaming_decode_tps': throughput,
                        'ttft_s': events[0],
                        'full_generation_s': events[-1],
                        'inter_token_p50_s': quantile(gaps, .5),
                        'inter_token_p90_s': quantile(gaps, .9)},
            'io_affected': request['io_affected']}


def memory_summary(memory):
    # Section 7 allows zero-valued memory fields (a zero baseline gets absolute-only
    # reporting downstream); RSS of a live process must still be positive.
    check(type(memory) is dict and
          all(type(memory.get(field)) is int and memory[field] >= 0 for field in
              ('active_bytes', 'peak_active_bytes', 'cached_bytes')) and
          type(memory.get('rss_bytes')) is int and memory['rss_bytes'] > 0,
          'non-negative integer native memory and positive RSS sample required')
    check(memory['peak_active_bytes'] >= memory['active_bytes'],
          'per-request peak_active_bytes must cover active_bytes')
    values = {
        'active_bytes': memory['active_bytes'],
        'cached_bytes': memory['cached_bytes'],
        'peak_active_bytes': memory['peak_active_bytes'],
        'sampled_rss_max_bytes': memory['rss_bytes'],
    }
    return values


def memory_worker_value(samples, key):
    reducer = MEMORY_DEFINITIONS[key][2]
    values = [sample[key] for sample in samples]
    value = quantile(values, .5) if reducer == 'median' else max(values)
    return number(value, key, zero=True)


def runtime_identity(worker):
    runtime = worker['runtime']
    identity = worker['identity']
    fields = ('version', 'vendor') if runtime == 'java' else (
        'version', 'mlx', 'mlx_metal', 'mlx_lm')
    versions = {key: identity[runtime][key] for key in fields}
    check(all(type(value) is str and value.strip() for value in versions.values()),
          f'invalid {runtime} version identity')
    if runtime == 'java':
        flags = identity['java'].get('flags')
        check(type(flags) is str, 'Java JVM flags required')
        instrumentation_flags = ('-javaagent', '-agentlib', '-agentpath', '-Xrun',
                                 '-XX:StartFlightRecording', '-XX:+FlightRecorder')
        check(not any(flag.startswith(instrumentation_flags) for flag in flags.split()),
              'Java JVM agents forbidden')
        # Raw flags remain in worker evidence; per-worker paths are not runtime identity.
    device = identity['device']
    check(type(device) is dict and type(device['device_name']) is str and
          device['device_name'].strip(), f'invalid {runtime} device name')
    for key in ('memory_size_bytes', 'max_recommended_working_set_bytes'):
        if runtime == 'java' and key == 'max_recommended_working_set_bytes' and device[key] is None:
            continue
        check(type(device[key]) is int and device[key] >= 0, f'invalid device {key}')
    check(device['memory_size_bytes'] > 0, 'device memory size required')
    return {'runtime': runtime, 'versions': versions, 'device': device}


def worker_metrics(raw, job, moe_cell):
    arm = job['identity']['arm']
    java = arm != 'P'
    check(raw['schema'] == ('jmlx-decode-comparison-1' if java else 'jmlx-decode-baseline-1'),
          'raw report schema for arm')
    worker = raw['worker']
    inner = job['inner_job']
    check(worker['status'] == 'ok' and worker['failure_reason'] is None, 'raw worker failed')
    check(worker['runtime'] == ('java' if java else 'python') and
          worker['mode'] == 'headline', 'raw runtime/mode')
    for key in ('case', 'prompt_length', 'adapter'):
        check(worker[key] == inner[key], f'raw {key} differs from inner job')
    identity = worker['identity']
    check(identity['code']['sha'] == job['git_sha'] and identity['code']['dirty'] is False and
          identity['manifest_sha256'] == inner['manifest_sha256'] and
          identity['instrumented'] is False and
          identity['precision_env'] == 'MLX_ENABLE_TF32=' + inner['precision_env'],
          'raw code/manifest/precision identity')
    check(type(identity['io_affected']) is bool, 'worker I/O label required')
    requests = worker['requests']
    check(isinstance(requests, list) and len(requests) == 26, '26 requests required')

    if java:
        check(worker['arm'] == arm and worker['adapter'] == 'production-pipeline' and
              worker['instrumentation'] == 'none' and
              worker['execution_options'] == ARM_OPTIONS[arm] and
              worker['load_state'] == 'materialized',
              'Java arm options/adapter/instrumentation mismatch')
        load_memory = memory_summary(worker['load_memory'])
        measurements = []
        req_async = ARM_OPTIONS[arm]['async_decode']
        req_comp = ARM_OPTIONS[arm]['compiled_activations']
        exp_comp = req_comp and not moe_cell
        for index, request in enumerate(requests):
            row = request_timing(request, index)
            execution = request['execution']
            check(type(execution) is dict and
                  set(execution) == {'requested_async', 'effective_async', 'async_fallback',
                                     'requested_compiled', 'effective_compiled',
                                     'compiled_fallback'} and
                  execution['requested_async'] is req_async and
                  execution['effective_async'] is req_async and
                  execution['async_fallback'] is None and
                  execution['requested_compiled'] is req_comp and
                  execution['effective_compiled'] is exp_comp and
                  ((execution['compiled_fallback'] is None) == (exp_comp or not req_comp)),
                  'execution decisions differ from expected arm behavior')
            row['memory'] = memory_summary(request['memory'])
            measurements.append(row)
        load_s = number(worker['load_s'], 'load time', zero=True)
        io_affected = identity['io_affected'] or any(m['io_affected'] for m in measurements)
        return {'identity': job['identity'], 'adapter': 'production-pipeline',
                'runtime_identity': runtime_identity(worker), 'load_s': load_s,
                'load_memory': load_memory,
                'first': measurements[0]['metrics'],
                'warm': {key: quantiles([m['metrics'][key] for m in measurements[6:]])
                         for key in TIMING_METRICS},
                'm': {**{key: quantile([m['metrics'][key] for m in measurements[6:]], .5)
                         for key in TIMING_METRICS},
                      **{key: memory_worker_value([m['memory'] for m in measurements[6:]], key)
                         for key in MEMORY_METRICS}},
                'io_affected': io_affected,
                'tokens': [m['tokens'] for m in measurements]}

    # Frozen Python P worker (controlled adapter, uninstrumented).
    check(worker['adapter'] == 'controlled', 'Python P adapter must be controlled')
    measurements = [python_request_timing(r, i) for i, r in enumerate(requests)]
    io_affected = identity['io_affected'] or any(m['io_affected'] for m in measurements)
    return {'identity': job['identity'], 'adapter': 'controlled',
            'runtime_identity': runtime_identity(worker),
            'load_s': number(worker['load_s'], 'load time', zero=True),
            'load_memory': None,
            'first': measurements[0]['metrics'],
            'warm': {key: quantiles([m['metrics'][key] for m in measurements[6:]])
                     for key in TIMING_METRICS},
            'm': {key: quantile([m['metrics'][key] for m in measurements[6:]], .5)
                  for key in TIMING_METRICS},
            'io_affected': io_affected,
            'tokens': [m['tokens'] for m in measurements]}


def java_only_pairing(blocks, higher_is_better):
    """Same direct X/B math as metrics.paired_comparison for Java-only memory metrics (no P).

    Section 7 zero-baseline rule: a zero baseline (B) memory field gets absolute reporting
    only (ratio_available=False on direct) and cannot satisfy the ratio gate. Zero numerators
    still yield finite ratios (ratio 0). Auxiliary AC/A and AC/C ratios are published only
    when their own denominators and the interaction denominator are positive.
    """
    check(type(higher_is_better) is bool, 'metric direction must be boolean')
    check(len(blocks) == 6 and
          all(type(block) is dict and set(block) == {'B', 'A', 'C', 'AC'} for block in blocks),
          'Java-only pairing requires six complete B/A/C/AC blocks')
    for block in blocks:
        for value in block.values():
            number(value, 'memory block value', zero=True)
    absolute = {arm: quantiles([block[arm] for block in blocks])
                for arm in ('B', 'A', 'C', 'AC')}
    direct_available = all(block['B'] > 0 for block in blocks)
    if not direct_available:
        direct = {arm: {'block_ratios': None, 'median_ratio': None,
                        'improvement': None, 'regression': None}
                  for arm in ('A', 'C', 'AC')}
    else:
        direct = {}
        for arm in ('A', 'C', 'AC'):
            ratios = [block[arm] / block['B'] for block in blocks]
            ratio = quantile(ratios, .5)
            improvement = ratio - 1 if higher_is_better else 1 - ratio
            direct[arm] = {'block_ratios': ratios, 'median_ratio': ratio,
                           'improvement': improvement, 'regression': -improvement}
    ac_over_a = ([number(b['AC'] / b['A'], 'AC/A') for b in blocks]
                 if all(b['A'] > 0 for b in blocks) else None)
    ac_over_c = ([number(b['AC'] / b['C'], 'AC/C') for b in blocks]
                 if all(b['C'] > 0 for b in blocks) else None)
    interaction = (number(direct['AC']['median_ratio'] /
                          number(direct['A']['median_ratio'] * direct['C']['median_ratio'],
                                 'interaction denominator'), 'interaction')
                   if direct_available and direct['A']['median_ratio'] > 0 and
                   direct['C']['median_ratio'] > 0 else None)
    return {'ratio_available': direct_available, 'absolute_only': not direct_available,
            'absolute': absolute, 'direct': direct, 'interaction_factor': interaction,
            'AC_over_A': quantiles(ac_over_a) if ac_over_a is not None else None,
            'AC_over_C': quantiles(ac_over_c) if ac_over_c is not None else None}
