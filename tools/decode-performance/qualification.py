"""Offline, preparatory logit evidence checks; never runs a model or accepts a baseline."""

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import journal
from protocol import HERE, check, load_protocol

CAPTURE_SCHEMA = 'jmlx-decode-performance-logit-capture-1'
POLICY_SCHEMA = 'jmlx-decode-performance-qualification-policy-1'
CODE_SHA = re.compile(r'[0-9a-f]{40}')
# phase8-2 findings §2.4: a fixed-continuation step whose top-2 gap is below this
# inherited bound is tie-eligible; an argmax flip there is not a hard mismatch.
# §2.4 does not say whose gap counts, and the only cross-runtime margin comparison
# (§16.3) showed differences <= 8.9e-4, far below the bound; applying the bound to
# both runtimes' own gaps is this verifier's deliberate conservative reading.
INHERITED_TIE_BOUND = .05
# Per-row out-of-bound detail is capped so a widely failing capture cannot put one
# record per element into the report; verify recomputes every element.
MISMATCH_DETAIL_LIMIT = 8
# Verification arithmetic spans all three files, so the report pins all three.
VERIFIER_SOURCES = ('qualification.py', 'journal.py', 'protocol.py')


def finite(value, name, nonnegative=False):
    check(journal.numeric(value) and (not nonnegative or value >= 0), f'invalid {name}')
    return value


def verifier_sources():
    """SHA-256 of every source file whose code decides what passes verification."""
    return {name: journal.sha256((HERE / name).read_bytes()) for name in VERIFIER_SOURCES}


def code_sha(value):
    check(type(value) is str and CODE_SHA.fullmatch(value), 'invalid capture code SHA')


def inputs():
    protocol, workloads = load_protocol()
    return protocol, workloads, {
        'protocol_sha256': journal.sha256((HERE / 'v1/protocol.json').read_bytes()),
        'workloads_sha256': protocol['inherited_inputs']['workloads.json']['sha256']}


def case_named(workloads, name):
    matches = [case for case in workloads['text_cases'] if case['name'] == name]
    check(len(matches) == 1, 'unknown qualification case')
    return matches[0]


def context(case):
    return {'prompt_ids': case['prompts']['per_length']['32']['ids'],
            'fixed_continuation_ids': case['prompts']['per_length']['512']['ids'][32:64],
            'fixed_logit_rows': 33, 'greedy_logit_rows': 16,
            'vocab_size': case['prompts']['vocab_size']}


def plan():
    protocol, workloads, pins = inputs()
    # The status echoes the protocol's lifecycle status, like every session plan;
    # it is not a preparatory marker (executable/qualification_status carry that).
    # The fourth gate was 'pilot, final pairing recheck and baseline freeze', all
    # three closed by the 2026-12-12 freeze act; the successor names what remains
    # after the freeze act and stays true at and after the merge (naming the
    # owner's review here would go stale the moment the merge performs it, and
    # rewording this file later would change its verifier-source digest again).
    return {'schema': 'jmlx-decode-performance-qualification-plan-1',
            'status': protocol['status'], 'executable': False,
            'qualification_status': 'pending', 'default_enablement': False,
            **pins, 'verifier_sources_sha256': verifier_sources(),
            'adapter': 'historical-controlled',
            'precision_modes': protocol['precision_modes'],
            'cases': [{key: case[key] for key in ('name', 'role', 'revision', 'identity_claim')}
                      | context(case) | {'model_files': case['files'],
                                         'stored_dtype_histogram': case['expected_dtype_histogram']}
                      for case in workloads['text_cases']],
            'tolerance_policy': 'explicit per-case/per-precision reviewed policy; no defaults',
            'capture_schema': CAPTURE_SCHEMA, 'policy_schema': POLICY_SCHEMA,
            'scope': '32-token prompt, 32 fixed continuation steps plus prefill, 16 greedy tokens',
            'remaining_gates': ['native capture workers and runtime/model provenance review',
                                'complete three-case, two-precision qualification evidence',
                                'stock divergence observations, longer-prompt coverage review',
                                'four complete no-optimization baseline sessions']}


def validate_policy(policy, protocol, workloads, pins):
    check(type(policy) is dict and set(policy) == {
        'schema', 'case', 'precision', 'code_sha', 'protocol_sha256', 'workloads_sha256',
        'absolute_tolerance', 'relative_tolerance', 'minimum_greedy_margin',
        'reviewed_by', 'reason'},
          'qualification policy fields')
    check(policy['schema'] == POLICY_SCHEMA, 'qualification policy schema')
    case = case_named(workloads, policy['case'])
    check(type(policy['precision']) is int and policy['precision'] in protocol['precision_modes'],
          'qualification policy precision')
    for key, value in pins.items():
        check(policy[key] == value, f'policy {key}')
    code_sha(policy['code_sha'])
    for key in ('absolute_tolerance', 'relative_tolerance', 'minimum_greedy_margin'):
        finite(policy[key], key, nonnegative=True)
    check(policy['minimum_greedy_margin'] >= .05, 'greedy margin below inherited 0.05 bound')
    for key in ('reviewed_by', 'reason'):
        journal.text(policy[key], f'policy {key}')
    return case


def token_ids(tokens, count, vocab_size, name):
    check(type(tokens) is list and len(tokens) == count and
          all(type(token) is int and 0 <= token < vocab_size for token in tokens), name)


def logit_rows(rows, count, vocab_size):
    check(type(rows) is list and len(rows) == count, 'logit row count')
    result = []
    for row in rows:
        check(type(row) is list and len(row) == vocab_size, 'full vocabulary logit row required')
        for value in row:
            finite(value, 'logit')
        # max() keeps the first maximum, including exact ties.
        argmax = max(range(vocab_size), key=row.__getitem__)
        runner_up = max(value for index, value in enumerate(row) if index != argmax)
        margin = finite(row[argmax] - runner_up, 'top-2 margin', nonnegative=True)
        result.append({'argmax_id': argmax, 'top2_margin': margin})
    return result


def validate_capture(capture, runtime, case, policy, policy_digest):
    check(type(capture) is dict and set(capture) == {
        'schema', 'runtime', 'adapter', 'case', 'precision', 'code_sha', 'dirty',
        'protocol_sha256', 'workloads_sha256', 'policy_sha256', 'model_revision',
        'model_files', 'stored_dtype_histogram', 'runtime_version', 'producer_source_sha256',
        'compile_environment', 'prompt_ids', 'fixed_continuation_ids', 'fixed_logits',
        'greedy_tokens', 'greedy_logits'}, 'logit capture fields')
    check(capture['schema'] == CAPTURE_SCHEMA, 'logit capture schema')
    check(capture['runtime'] == runtime, 'capture runtime/order')
    check(capture['adapter'] == 'historical-controlled',
          'controlled capture required; stock is separate')
    check(capture['dirty'] is False, 'capture checkout must be clean')
    check(type(capture['precision']) is int, 'capture precision must be integer')
    for key in ('case', 'precision', 'code_sha', 'protocol_sha256', 'workloads_sha256'):
        check(capture[key] == policy[key], f'capture {key}')
    check(capture['policy_sha256'] == policy_digest, 'capture reviewed policy digest')
    check(capture['model_revision'] == case['revision'] and
          journal.canonical(capture['model_files']) == journal.canonical(case['files']),
          'capture model revision/file inventory')
    # Compare canonical bytes so booleans and floating counts cannot masquerade as integers.
    check(journal.canonical(capture['stored_dtype_histogram']) ==
          journal.canonical(case['expected_dtype_histogram']), 'capture stored dtype inventory')
    journal.text(capture['runtime_version'], 'capture runtime version')
    journal.digest_text(capture['producer_source_sha256'])
    check(journal.canonical(capture['compile_environment']) ==
          journal.canonical({'present': False, 'value': None}),
          'MLX_DISABLE_COMPILE must be absent in capture process')
    expected = context(case)
    token_ids(capture['prompt_ids'], 32, expected['vocab_size'], 'capture prompt IDs')
    token_ids(capture['fixed_continuation_ids'], 32, expected['vocab_size'],
              'capture continuation IDs')
    check(capture['prompt_ids'] == expected['prompt_ids'] and
          capture['fixed_continuation_ids'] == expected['fixed_continuation_ids'],
          'capture context differs from pinned prompt/continuation')
    fixed = logit_rows(capture['fixed_logits'], 33, expected['vocab_size'])
    greedy = logit_rows(capture['greedy_logits'], 16, expected['vocab_size'])
    token_ids(capture['greedy_tokens'], 16, expected['vocab_size'], '16 greedy tokens required')
    check(capture['greedy_tokens'] == [row['argmax_id'] for row in greedy],
          'greedy tokens differ from first-maximum argmax')
    check(capture['fixed_logits'][0] == capture['greedy_logits'][0],
          'fixed and greedy prefill logits differ')
    return fixed, greedy


def compare_rows(java, python, java_facts, python_facts, policy):
    rows = []
    for index, (left, right, left_fact, right_fact) in enumerate(
            zip(java, python, java_facts, python_facts)):
        # Retain a bounded detail set: the count and the digest of the complete
        # out-of-bound list (index order, canonical JSON) plus the worst elements.
        # verify recomputes every element from the captures.
        mismatch_count = 0
        max_absolute_error = 0
        worst = []
        digest = hashlib.sha256(b'[')
        first = True
        for token_id, (actual, reference) in enumerate(zip(left, right)):
            error = finite(abs(actual - reference), 'absolute logit error', nonnegative=True)
            bound = finite(policy['absolute_tolerance'] +
                           policy['relative_tolerance'] * abs(reference), 'logit error bound',
                           nonnegative=True)
            max_absolute_error = max(max_absolute_error, error)
            if error > bound:
                mismatch_count += 1
                entry = {'token_id': token_id, 'java': actual, 'python': reference,
                         'absolute_error': error, 'allowed_error': bound}
                if not first:
                    digest.update(b',')
                digest.update(journal.canonical(entry))
                first = False
                if (len(worst) < MISMATCH_DETAIL_LIMIT or
                        # Admission is an optimization only; the sort-and-cut
                        # below keeps the output right either way. The tuple
                        # compares in the sort key's winning direction: a
                        # higher error wins, an equal error the smaller id.
                        (error, -token_id) > (worst[-1]['absolute_error'],
                                              -worst[-1]['token_id'])):
                    worst.append(entry)
                    worst.sort(key=lambda item: (-item['absolute_error'], item['token_id']))
                    del worst[MISMATCH_DETAIL_LIMIT:]
        digest.update(b']')
        # below_margin_bound gates the greedy claim: either runtime below the
        # policy margin trips it. Tie eligibility excuses a fixed flip only
        # when both runtimes' own gaps are below the inherited bound, so a
        # flip against a clearly separated top two is never excused.
        min_margin = min(left_fact['top2_margin'], right_fact['top2_margin'])
        max_margin = max(left_fact['top2_margin'], right_fact['top2_margin'])
        rows.append({'row': index, 'java': left_fact, 'python': right_fact,
                     'argmax_match': left_fact['argmax_id'] == right_fact['argmax_id'],
                     'below_margin_bound': min_margin < policy['minimum_greedy_margin'],
                     'tie_eligible': max_margin < INHERITED_TIE_BOUND,
                     'max_absolute_error': max_absolute_error,
                     'mismatch_count': mismatch_count,
                     'mismatches_sha256': digest.hexdigest(),
                     'worst_mismatches': worst})
    return rows


def compare(policy, java, python, policy_digest):
    """Recompute the comparison result from validated captures.

    `policy_digest` must be the digest both captures bound to in their `policy_sha256`
    field; `compare_files` derives it from the policy file's exact bytes, so a CLI
    run cannot compare under a digest other than the reviewed policy file's. The
    function cannot re-derive the digest from the parsed policy dict (byte order and
    whitespace are lost), so direct callers own that binding.
    """
    protocol, workloads, pins = inputs()
    case = validate_policy(policy, protocol, workloads, pins)
    java_fixed, java_greedy = validate_capture(java, 'java', case, policy, policy_digest)
    python_fixed, python_greedy = validate_capture(python, 'python', case, policy, policy_digest)
    fixed = compare_rows(java['fixed_logits'], python['fixed_logits'], java_fixed, python_fixed,
                         policy)
    # Include the first divergent decision, then stop comparing different generated contexts.
    comparable = next((index + 1 for index, (left, right) in enumerate(
        zip(java['greedy_tokens'], python['greedy_tokens'])) if left != right), 16)
    greedy = compare_rows(java['greedy_logits'][:comparable], python['greedy_logits'][:comparable],
                          java_greedy[:comparable], python_greedy[:comparable], policy)
    fixed_close = not any(row['mismatch_count'] for row in fixed)
    greedy_exact = java['greedy_tokens'] == python['greedy_tokens']
    hard_matched = sum(row['argmax_match'] for row in fixed)
    tie_eligible_mismatches = sum(not row['argmax_match'] and row['tie_eligible']
                                  for row in fixed)
    # Inherited phase 8.2 §2.4 rule: a fixed-continuation argmax flip is allowed only
    # where the step was tie-eligible; the strict exact flag stays available separately.
    fixed_identity = hard_matched + tie_eligible_mismatches == len(fixed)
    return {'schema': 'jmlx-decode-performance-logit-comparison-1',
            'qualification_status': 'pending', 'baseline_eligible': False,
            'default_enablement': False, **pins,
            'verifier_sources_sha256': verifier_sources(),
            'case': case['name'],
            'precision': policy['precision'], 'code_sha': policy['code_sha'],
            'historical_identity_claim': case['identity_claim'], 'policy': policy,
            'fixed_logits_within_tolerance': fixed_close,
            'fixed_argmax_exact': hard_matched == len(fixed),
            'fixed_argmax_hard_matched': hard_matched,
            'fixed_argmax_tie_eligible_mismatches': tie_eligible_mismatches,
            'fixed_continuation_identity_matches': fixed_identity,
            'greedy_tokens_exact': greedy_exact,
            'greedy_tokens': {'java': java['greedy_tokens'], 'python': python['greedy_tokens']},
            'greedy_token_mismatches': [
                {'index': index, 'java': left, 'python': right}
                for index, (left, right) in enumerate(
                    zip(java['greedy_tokens'], python['greedy_tokens'])) if left != right],
            'matched_greedy_checks_passed': greedy_exact and fixed_close and fixed_identity and
            not any(row['mismatch_count'] or row['below_margin_bound'] for row in greedy),
            'fixed_rows': fixed, 'greedy_rows': greedy,
            # Per-runtime argmax/margin facts for all 16 greedy rows: only the
            # cross-runtime logit comparison stops at the divergence, not these facts.
            'greedy_runtime_facts': {'java': java_greedy, 'python': python_greedy},
            'greedy_rows_not_compared_after_divergence': 16 - comparable,
            'runtime_versions': {'java': java['runtime_version'],
                                 'python': python['runtime_version']},
            'stock_comparison': {'status': 'unavailable',
                                 'reason': 'requires separate stock evidence'},
            'scope': ('32-token prompt only; capture metadata is producer attestation, '
                      'not runtime proof')}


def read_source(path):
    check(not path.is_symlink(), f'evidence symlink: {path.name}')
    try:
        # O_NOFOLLOW closes the swap window between the check above and the read;
        # the fallback keeps non-POSIX hosts at the pre-check's behavior.
        descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f'evidence symlink: {path.name}') from exc
        raise
    with os.fdopen(descriptor, 'rb') as stream:
        source = stream.read()
    return journal.decode(source), journal.sha256(source)


def compare_files(paths):
    check(len({path.resolve() for path in paths}) == 3, 'three distinct evidence files required')
    (policy, policy_digest), (java, java_digest), (python, python_digest) = (
        read_source(path) for path in paths)
    result = compare(policy, java, python, policy_digest)
    result['evidence_sha256'] = {'policy': policy_digest, 'java': java_digest,
                                 'python': python_digest}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('plan')
    for name in ('compare', 'verify'):
        command = commands.add_parser(name)
        command.add_argument('policy', type=Path)
        command.add_argument('java', type=Path)
        command.add_argument('python', type=Path)
        if name == 'compare':
            command.add_argument('--output', type=Path, required=True)
        else:
            command.add_argument('comparison', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'plan':
            print(json.dumps(plan(), indent=2, allow_nan=False))
            return
        paths = (args.policy, args.java, args.python)
        result = compare_files(paths)
        if args.command == 'verify':
            recorded, _ = read_source(args.comparison)
            check(journal.canonical(recorded) == journal.canonical(result),
                  'comparison differs from recomputed evidence')
            print('VERIFIED preparatory logit comparison; qualification remains pending')
        else:
            check(args.output.resolve() not in {path.resolve() for path in paths},
                  'comparison output must differ from evidence inputs')
            # Serialize before creating the file, and remove a partial file when the
            # write fails, so a failed run cannot block a rerun to the same path.
            payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
            stream = args.output.open('x', encoding='utf-8')
            try:
                with stream:
                    stream.write(payload)
            except BaseException:
                args.output.unlink(missing_ok=True)
                raise
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        parser.exit(1, f'FAILED: {exc}\n')


if __name__ == '__main__':
    main()
