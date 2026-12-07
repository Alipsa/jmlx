"""Deterministic Phase 9.1 statistics; no native imports, execution or default decisions."""

import math

from protocol import HERE, check, read_json


METRIC_DEFINITIONS = {
    'streaming_decode_tps': ('tokens/second', True, '127 / (event_s[127] - event_s[0])'),
    'ttft_s': ('seconds', False, 'event_s[0]'),
    'prefill_s': ('seconds', False, 'prefill_s'),
    'full_generation_s': ('seconds', False, 'event_s[127]'),
    'inter_token_p50_s': ('seconds', False, 'type7P50(event_s[i] - event_s[i-1], i=1..127)'),
    'inter_token_p90_s': ('seconds', False, 'type7P90(event_s[i] - event_s[i-1], i=1..127)'),
}


def load_contract():
    contract = read_json(HERE / 'v1/metrics.json')
    check(contract['schema'] == 'jmlx-decode-performance-metric-contract-1' and
          contract['status'] == 'preparatory-unfrozen', 'metric contract schema/status')
    check(contract['metrics'] == {key: {'unit': unit, 'higher_is_better': direction,
                                       'request_statistic': statistic}
                                  for key, (unit, direction, statistic)
                                  in METRIC_DEFINITIONS.items()}, 'metric definitions')
    check(contract['worker_statistic'] == 'type7P50 of the 20 measured request statistics' and
          contract['quantile'] == 'type-7' and contract['first_and_warmups_included'] is False and
          contract['pool_sessions'] is False and contract['baseline_blocks'] == 6 and
          contract['baseline_sessions_per_precision'] == 2 and
          contract['minimum_relative_threshold'] == .05, 'metric reduction policy')
    return contract


def number(value, name, zero=False):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    check(valid and (value >= 0 if zero else value > 0), f'invalid {name}')
    return value


def quantile(values, probability):
    check(values and type(probability) in (int, float) and 0 <= probability <= 1,
          'quantile requires samples and a probability in [0, 1]')
    ordered = sorted(number(value, 'quantile sample', zero=True) for value in values)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def quantiles(values):
    return {'n': len(values), 'p10': quantile(values, .1),
            'median': quantile(values, .5), 'p90': quantile(values, .9)}


def spread(values):
    check(len(values) == 6, 'repeatability requires six baseline workers')
    stats = quantiles(values)
    denominator = number(stats['median'], 'baseline median')
    return number((stats['p90'] - stats['p10']) / denominator,
                  'baseline spread', zero=True)


def paired_comparison(blocks, higher_is_better):
    """One metric/cell/session: paired X/B ratios, signed effects and interaction."""
    check(type(higher_is_better) is bool, 'metric direction must be boolean')
    check(len(blocks) == 6 and all(type(block) is dict and set(block) == {'B', 'A', 'C', 'AC', 'P'}
                                  for block in blocks), 'comparison requires six complete blocks')
    for block in blocks:
        for value in block.values():
            number(value, 'paired metric')
    direct = {}
    for arm in ('A', 'C', 'AC'):
        ratios = [number(block[arm] / block['B'], 'direct ratio') for block in blocks]
        ratio = quantile(ratios, .5)
        improvement = ratio - 1 if higher_is_better else 1 - ratio
        direct[arm] = {'block_ratios': ratios, 'median_ratio': ratio,
                       'improvement': improvement, 'regression': -improvement}
    denominator = number(direct['A']['median_ratio'] * direct['C']['median_ratio'],
                         'interaction denominator')
    interaction = number(direct['AC']['median_ratio'] / denominator, 'interaction')
    return {'direct': direct, 'interaction_factor': interaction,
            'AC_over_A': quantiles([number(b['AC'] / b['A'], 'AC/A') for b in blocks]),
            'AC_over_C': quantiles([number(b['AC'] / b['C'], 'AC/C') for b in blocks])}
