"""Synthetic offline qualification arithmetic/provenance checks; no native imports."""

from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/decode-performance'))
import journal
import qualification


class QualificationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # Tiny synthetic vocabulary tests the verifier, not any real model's qualification.
        self.case = {'name': 'synthetic', 'role': 'dense-unquantized',
                     'revision': 'b' * 40, 'identity_claim': 'greedy',
                     'files': {'model.safetensors': {'bytes': 12, 'sha256': '1' * 64}},
                     'expected_dtype_histogram': {'F32': 1},
                     'prompts': {'vocab_size': 4, 'per_length': {
                         '32': {'ids': [0, 1] * 16}, '512': {'ids': [0, 1] * 256}}}}
        self.pins = {'protocol_sha256': '3' * 64, 'workloads_sha256': '4' * 64}
        replacement = ({'precision_modes': [1, 0]}, {'text_cases': [self.case]}, self.pins)
        mocked = patch.object(qualification, 'inputs', return_value=replacement)
        mocked.start()
        self.addCleanup(mocked.stop)
        self.policy = {'schema': qualification.POLICY_SCHEMA, 'case': 'synthetic',
                       'precision': 1, 'code_sha': 'a' * 40, **self.pins,
                       'absolute_tolerance': .125, 'relative_tolerance': 0,
                       'minimum_greedy_margin': .05, 'reviewed_by': 'fixture reviewer',
                       'reason': 'analytic test policy, not a model tolerance'}
        self.java = self.capture('java')
        self.python = self.capture('python')

    def capture(self, runtime):
        return {'schema': qualification.CAPTURE_SCHEMA, 'runtime': runtime,
                'adapter': 'historical-controlled', 'case': 'synthetic', 'precision': 1,
                'code_sha': 'a' * 40, 'dirty': False, **self.pins,
                'policy_sha256': journal.sha256(journal.canonical(self.policy)),
                'model_revision': self.case['revision'],
                'model_files': copy.deepcopy(self.case['files']),
                'stored_dtype_histogram': {'F32': 1}, 'runtime_version': 'fixture version',
                'producer_source_sha256': '2' * 64,
                'compile_environment': {'present': False, 'value': None},
                'prompt_ids': [0, 1] * 16, 'fixed_continuation_ids': [0, 1] * 16,
                'fixed_logits': [[4, 1, -1, 0] for _ in range(33)],
                'greedy_tokens': [0] * 16,
                'greedy_logits': [[4, 1, -1, 0] for _ in range(16)]}

    def compare(self):
        return qualification.compare(self.policy, self.java, self.python,
                                     journal.sha256(journal.canonical(self.policy)))

    def bind_policy(self):
        for capture in (self.java, self.python):
            capture['policy_sha256'] = journal.sha256(journal.canonical(self.policy))

    def write_sources(self):
        paths = [self.root / name for name in ('policy.json', 'java.json', 'python.json')]
        for path, value in zip(paths, (self.policy, self.java, self.python)):
            path.write_bytes(journal.canonical(value))
        return paths

    def main(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        self.last_stdout, self.last_stderr = stdout, stderr
        with patch.object(sys, 'argv', ['qualification.py', *map(str, arguments)]), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            qualification.main()
        return stdout.getvalue(), stderr.getvalue()

    def test_exact_capture_recomputes_facts_without_accepting_a_baseline(self):
        result = self.compare()
        self.assertTrue(result['fixed_logits_within_tolerance'])
        self.assertTrue(result['fixed_argmax_exact'])
        self.assertEqual(33, result['fixed_argmax_hard_matched'])
        self.assertEqual(0, result['fixed_argmax_tie_eligible_mismatches'])
        self.assertTrue(result['fixed_continuation_identity_matches'])
        self.assertTrue(result['greedy_tokens_exact'])
        self.assertTrue(result['matched_greedy_checks_passed'])
        self.assertEqual({'argmax_id': 0, 'top2_margin': 3}, result['fixed_rows'][0]['java'])
        self.assertEqual(33, len(result['fixed_rows']))
        self.assertEqual(16, len(result['greedy_rows']))
        self.assertEqual('pending', result['qualification_status'])
        self.assertFalse(result['baseline_eligible'])
        self.assertFalse(result['default_enablement'])
        self.assertEqual('unavailable', result['stock_comparison']['status'])

    def test_absolute_boundary_retains_count_digest_and_worst_detail(self):
        self.java['fixed_logits'][1] = [4.125, 1.25, -1.5, 0]
        result = self.compare()
        row = result['fixed_rows'][1]
        self.assertFalse(result['fixed_logits_within_tolerance'])
        self.assertFalse(result['matched_greedy_checks_passed'])
        self.assertEqual(2, row['mismatch_count'])
        # Worst-first order: token 2 (error .5) precedes token 1 (error .25).
        self.assertEqual([2, 1], [item['token_id'] for item in row['worst_mismatches']])
        self.assertEqual([.5, .25], [item['absolute_error'] for item in row['worst_mismatches']])
        self.assertEqual(.5, row['max_absolute_error'])
        # The digest pins the complete list in index order, as canonical JSON.
        complete = [{'token_id': 1, 'java': 1.25, 'python': 1, 'absolute_error': .25,
                     'allowed_error': .125},
                    {'token_id': 2, 'java': -1.5, 'python': -1, 'absolute_error': .5,
                     'allowed_error': .125}]
        self.assertEqual(journal.sha256(journal.canonical(complete)), row['mismatches_sha256'])

    def test_worst_detail_ordering_is_by_error_then_token_id(self):
        self.java['fixed_logits'][1] = [4.5, 2.0, -1, .25]
        row = self.compare()['fixed_rows'][1]
        self.assertEqual(3, row['mismatch_count'])
        self.assertEqual([1, 0, 3], [item['token_id'] for item in row['worst_mismatches']])
        self.assertEqual([1.0, .5, .25],
                         [item['absolute_error'] for item in row['worst_mismatches']])
        self.assertEqual(1.0, row['max_absolute_error'])
        complete = [{'token_id': 0, 'java': 4.5, 'python': 4, 'absolute_error': .5,
                     'allowed_error': .125},
                    {'token_id': 1, 'java': 2.0, 'python': 1, 'absolute_error': 1.0,
                     'allowed_error': .125},
                    {'token_id': 3, 'java': .25, 'python': 0, 'absolute_error': .25,
                     'allowed_error': .125}]
        self.assertEqual(journal.sha256(journal.canonical(complete)), row['mismatches_sha256'])

    def test_relative_tolerance_uses_python_reference_magnitude(self):
        self.policy.update(absolute_tolerance=0, relative_tolerance=.25)
        self.bind_policy()
        self.java['fixed_logits'][1] = [5, 1.25, -1.25, .001]
        row = self.compare()['fixed_rows'][1]
        self.assertEqual([{'token_id': 3, 'java': .001, 'python': 0,
                           'absolute_error': .001, 'allowed_error': 0}], row['worst_mismatches'])
        # A negative reference uses its magnitude for the relative bound.
        self.python['fixed_logits'][2] = [4, -4, -1, 0]
        self.java['fixed_logits'][2] = [4, -5.5, -1, 0]
        row = self.compare()['fixed_rows'][2]
        self.assertEqual(1, row['mismatch_count'])
        self.assertEqual([{'token_id': 1, 'java': -5.5, 'python': -4,
                           'absolute_error': 1.5, 'allowed_error': 1.0}],
                         row['worst_mismatches'])

    def test_fixed_argmax_mismatch_is_retained_even_inside_reviewed_logit_tolerance(self):
        self.policy['absolute_tolerance'] = 5
        # Changing a reviewed policy alone cannot reinterpret captures made under its old bytes.
        with self.assertRaisesRegex(ValueError, 'capture reviewed policy digest'):
            self.compare()
        self.bind_policy()
        self.java['fixed_logits'][1] = [1, 4, -1, 0]
        result = self.compare()
        self.assertTrue(result['fixed_logits_within_tolerance'])
        self.assertFalse(result['fixed_argmax_exact'])
        self.assertFalse(result['matched_greedy_checks_passed'])

    def test_historical_fixed_continuation_claim_is_not_upgraded(self):
        self.case['identity_claim'] = 'fixed-continuation'
        result = self.compare()
        self.assertTrue(result['matched_greedy_checks_passed'])
        self.assertEqual('fixed-continuation', result['historical_identity_claim'])
        self.assertEqual('pending', result['qualification_status'])
        self.assertFalse(result['baseline_eligible'])

    def test_exact_ties_keep_first_maximum_and_withhold_matched_greedy_checks(self):
        for capture in (self.java, self.python):
            capture['fixed_logits'][0] = [4, 4, 0, 0]
            capture['greedy_logits'][0] = [4, 4, 0, 0]
        result = self.compare()
        self.assertEqual(0, result['greedy_rows'][0]['java']['argmax_id'])
        self.assertEqual(0, result['greedy_rows'][0]['java']['top2_margin'])
        self.assertTrue(result['greedy_tokens_exact'])
        self.assertFalse(result['matched_greedy_checks_passed'])

    def test_greedy_divergence_keeps_mismatch_and_stops_comparing_different_contexts(self):
        self.python['greedy_logits'][3] = [1, 4, -1, 0]
        self.python['greedy_tokens'][3] = 1
        # An exact tie past the divergence stays visible in that runtime's facts;
        # only the cross-runtime logit comparison stops at the divergent context.
        self.python['greedy_logits'][10] = [4, 4, -1, 0]
        result = self.compare()
        self.assertTrue(result['fixed_logits_within_tolerance'])
        self.assertFalse(result['greedy_tokens_exact'])
        self.assertFalse(result['matched_greedy_checks_passed'])
        self.assertEqual([{'index': 3, 'java': 0, 'python': 1}],
                         result['greedy_token_mismatches'])
        self.assertEqual(4, len(result['greedy_rows']))
        self.assertFalse(result['greedy_rows'][-1]['argmax_match'])
        self.assertEqual(12, result['greedy_rows_not_compared_after_divergence'])
        self.assertEqual(2, len(result['greedy_rows'][-1]['worst_mismatches']))
        facts = result['greedy_runtime_facts']
        self.assertEqual(16, len(facts['java']))
        self.assertEqual(16, len(facts['python']))
        self.assertEqual({'argmax_id': 0, 'top2_margin': 0}, facts['python'][10])
        self.assertEqual({'argmax_id': 0, 'top2_margin': 3}, facts['java'][10])

    def test_fixed_argmax_flips_follow_the_inherited_tie_eligible_rule(self):
        # phase8-2 findings §2.4: a fixed-continuation flip at a top-2 gap below
        # the inherited 0.05 bound is tie-eligible, not a hard mismatch; the
        # qwen3-8b-4bit claim rests on exactly this rule (31 hard + 2 tie-eligible).
        for index in (1, 2):
            self.java['fixed_logits'][index] = [4, 3.98, -1, 0]
            self.python['fixed_logits'][index] = [3.98, 4, -1, 0]
        result = self.compare()
        self.assertTrue(result['fixed_logits_within_tolerance'])
        self.assertFalse(result['fixed_argmax_exact'])
        self.assertEqual(31, result['fixed_argmax_hard_matched'])
        self.assertEqual(2, result['fixed_argmax_tie_eligible_mismatches'])
        self.assertTrue(result['fixed_continuation_identity_matches'])
        self.assertTrue(result['matched_greedy_checks_passed'])
        row = result['fixed_rows'][1]
        self.assertFalse(row['argmax_match'])
        self.assertTrue(row['tie_eligible'])
        self.assertTrue(row['below_margin_bound'])
        # A flip at or above the inherited bound is a hard failure whatever the
        # logit tolerance says; these .1 errors stay inside the .125 tolerance.
        self.java['fixed_logits'][3] = [4, 3.9, -1, 0]
        self.python['fixed_logits'][3] = [3.9, 4, -1, 0]
        result = self.compare()
        self.assertTrue(result['fixed_logits_within_tolerance'])
        self.assertEqual(30, result['fixed_argmax_hard_matched'])
        self.assertEqual(2, result['fixed_argmax_tie_eligible_mismatches'])
        self.assertFalse(result['fixed_continuation_identity_matches'])
        self.assertFalse(result['matched_greedy_checks_passed'])
        self.assertFalse(result['fixed_rows'][3]['tie_eligible'])

    def test_tie_eligibility_requires_both_runtimes_below_the_bound(self):
        # phase8-2 §2.4 never recorded per-runtime margins for this
        # classification (its §16.3 cross-runtime margin diffs were <= 8.9e-4),
        # so the verifier applies the inherited bound to both runtimes' own
        # gaps: a flip against a clearly separated top two is a hard mismatch
        # even when the other runtime's gap is tiny.
        self.policy['absolute_tolerance'] = 1.0
        self.bind_policy()
        # Java nearly ties tokens 0/1 (gap .001) and picks 0; the Python
        # reference separates them by .2 and picks 1.
        self.java['fixed_logits'][1] = [4, 3.999, -1, 0]
        self.python['fixed_logits'][1] = [3.8, 4, -1, 0]
        # The mirror direction: Java confidently picks 0; Python nearly ties.
        self.java['fixed_logits'][2] = [4, 3.8, -1, 0]
        self.python['fixed_logits'][2] = [3.999, 4, -1, 0]
        result = self.compare()
        self.assertTrue(result['fixed_logits_within_tolerance'])
        for index in (1, 2):
            row = result['fixed_rows'][index]
            self.assertFalse(row['argmax_match'])
            self.assertFalse(row['tie_eligible'], f'row {index}')
        self.assertEqual(31, result['fixed_argmax_hard_matched'])
        self.assertEqual(0, result['fixed_argmax_tie_eligible_mismatches'])
        self.assertFalse(result['fixed_continuation_identity_matches'])
        self.assertFalse(result['matched_greedy_checks_passed'])

    def test_greedy_near_tie_above_zero_withholds_matched_checks(self):
        # The inherited bound's real boundary: a positive margin below 0.05.
        for capture in (self.java, self.python):
            for row in capture['greedy_logits'][1:]:
                row[:] = [4, 3.98, -1, 0]
        result = self.compare()
        self.assertTrue(result['greedy_tokens_exact'])
        self.assertTrue(result['fixed_logits_within_tolerance'])
        row = result['greedy_rows'][1]
        self.assertTrue(row['below_margin_bound'])
        self.assertTrue(row['tie_eligible'])
        self.assertFalse(result['matched_greedy_checks_passed'])

    def test_comparison_pins_every_verifier_source_file(self):
        result = self.compare()
        self.assertEqual({'qualification.py', 'journal.py', 'protocol.py'},
                         set(result['verifier_sources_sha256']))
        for name, recorded in result['verifier_sources_sha256'].items():
            self.assertEqual(journal.sha256((qualification.HERE / name).read_bytes()), recorded)

    def test_malformed_context_shapes_logits_and_token_claims_are_refused(self):
        mutations = [
            lambda c: c['prompt_ids'].__setitem__(0, True),
            lambda c: c['fixed_continuation_ids'].__setitem__(0, 2),
            lambda c: c['fixed_logits'].pop(),
            lambda c: c['fixed_logits'][1].pop(),
            lambda c: c['fixed_logits'][1].__setitem__(0, float('nan')),
            lambda c: c['fixed_logits'][1].__setitem__(0, True),
            lambda c: c['greedy_tokens'].__setitem__(0, 1),
            lambda c: c['greedy_tokens'].__setitem__(0, 4),
            lambda c: c['greedy_logits'][0].__setitem__(0, 5),
        ]
        original = copy.deepcopy(self.java)
        for mutation in mutations:
            self.java = copy.deepcopy(original)
            mutation(self.java)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.compare()

    def test_metadata_mismatch_cannot_be_pooled_with_matching_logits(self):
        variants = [
            {'runtime': 'python'}, {'adapter': 'stock'}, {'dirty': True},
            {'precision': True}, {'precision': 0}, {'case': 'other'},
            {'code_sha': 'b' * 40}, {'protocol_sha256': '0' * 64},
            {'workloads_sha256': '0' * 64}, {'policy_sha256': '0' * 64},
            {'model_revision': '0' * 40}, {'model_files': {}},
            {'model_files': {'model.safetensors': {'bytes': 12.0, 'sha256': '1' * 64}}},
            {'stored_dtype_histogram': {'F32': True}}, {'runtime_version': ''},
            {'producer_source_sha256': 'bad'},
            {'compile_environment': {'present': True, 'value': ''}},
            {'compile_environment': {'present': 0, 'value': None}},
        ]
        original = self.java
        for mutation in variants:
            self.java = {**original, **mutation}
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.compare()

    def test_reviewed_policy_is_required_and_finite_with_no_weaker_margin(self):
        variants = [{'absolute_tolerance': -1}, {'relative_tolerance': float('inf')},
                    {'minimum_greedy_margin': 0}, {'relative_tolerance': True},
                    {'reviewed_by': ''}, {'reason': ''}, {'precision': True},
                    {'protocol_sha256': '0' * 64}, {'code_sha': 'short'}]
        original = self.policy
        for mutation in variants:
            self.policy = {**original, **mutation}
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.compare()
        self.policy = dict(original)
        del self.policy['absolute_tolerance']
        with self.assertRaisesRegex(ValueError, 'policy fields'):
            self.compare()

    def test_source_pins_verification_read_only_inputs_and_output_creation(self):
        paths = self.write_sources()
        source_bytes = [path.read_bytes() for path in paths]
        for path in paths:
            path.chmod(0o444)
        self.addCleanup(lambda: [path.chmod(0o644) for path in paths])
        output = self.root / 'comparison.json'
        self.main('compare', *paths, '--output', output)
        result = json.loads(output.read_text())
        self.assertEqual(dict(zip(('policy', 'java', 'python'),
                                  map(journal.sha256, source_bytes))), result['evidence_sha256'])
        stdout, stderr = self.main('verify', *paths, output)
        self.assertIn('VERIFIED preparatory', stdout)
        self.assertEqual('', stderr)
        self.assertEqual(source_bytes, [path.read_bytes() for path in paths])
        with self.assertRaises(SystemExit) as failure:
            self.main('compare', *paths, '--output', output)
        self.assertEqual(1, failure.exception.code)
        result['fixed_logits_within_tolerance'] = False
        output.write_text(json.dumps(result))
        with self.assertRaises(SystemExit):
            self.main('verify', *paths, output)

    def test_comparison_output_must_differ_from_every_evidence_input(self):
        paths = self.write_sources()
        before = [path.read_bytes() for path in paths]
        for target in paths:
            with self.subTest(target=target.name), self.assertRaises(SystemExit) as failure:
                self.main('compare', *paths, '--output', target)
            self.assertEqual(1, failure.exception.code)
            self.assertIn('comparison output must differ from evidence inputs',
                          self.last_stderr.getvalue())
        self.assertEqual(before, [path.read_bytes() for path in paths])

    def test_duplicate_and_aliasing_evidence_paths_are_refused(self):
        paths = self.write_sources()
        output = self.root / 'comparison.json'
        with self.assertRaises(SystemExit) as failure:
            self.main('compare', paths[0], paths[0], paths[2], '--output', output)
        self.assertEqual(1, failure.exception.code)
        self.assertIn('three distinct evidence files required', self.last_stderr.getvalue())
        # The same file reached through a different path spelling is the same input.
        (self.root / 'nested').mkdir()
        alias = self.root / 'nested' / '..' / paths[0].name
        with self.assertRaises(SystemExit):
            self.main('compare', paths[0], alias, paths[2], '--output', output)
        self.assertIn('three distinct evidence files required', self.last_stderr.getvalue())
        self.assertFalse(output.exists())

    def test_failed_report_write_removes_the_partial_file(self):
        paths = self.write_sources()
        output = self.root / 'comparison.json'

        class PartialStream:
            def __init__(self, stream):
                self.stream = stream

            def write(self, data):
                self.stream.write(data[:16])
                self.stream.flush()
                raise OSError(28, 'No space left on device')

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self.stream.close()
                return False

        original = Path.open

        def patched_open(path, mode='r', *args, **kwargs):
            stream = original(path, mode, *args, **kwargs)
            return PartialStream(stream) if mode == 'x' and path == output else stream

        with patch.object(Path, 'open', patched_open):
            with self.assertRaises(SystemExit) as failure:
                self.main('compare', *paths, '--output', output)
        self.assertEqual(1, failure.exception.code)
        self.assertIn('No space left', self.last_stderr.getvalue())
        self.assertFalse(output.exists())
        # The rerun to the same path is no longer blocked by a leftover partial file.
        self.main('compare', *paths, '--output', output)
        self.assertTrue(output.exists())

    def test_widely_failing_capture_keeps_the_report_bounded(self):
        # A row failing on every element must not put one record per element into
        # the report: the count, the digest of the complete list and a capped
        # worst-detail set stand in, and verify recomputes every element. The
        # width stands in for the real 151,936 vocabulary; full-size captures at
        # that width would need hundreds of MB of Python floats in a unit test.
        vocab = 1024
        case = {'name': 'synthetic', 'role': 'dense-unquantized', 'revision': 'b' * 40,
                'identity_claim': 'greedy', 'files': self.case['files'],
                'expected_dtype_histogram': {'F32': 1},
                'prompts': {'vocab_size': vocab,
                            'per_length': self.case['prompts']['per_length']}}
        replacement = ({'precision_modes': [1, 0]}, {'text_cases': [case]}, self.pins)
        mocked = patch.object(qualification, 'inputs', return_value=replacement)
        mocked.start()
        self.addCleanup(mocked.stop)
        policy = {**self.policy, 'absolute_tolerance': .001, 'relative_tolerance': 0}
        digest = journal.sha256(journal.canonical(policy))
        reference = [float(value % 5) for value in range(vocab)]
        shifted = [value + .01 for value in reference]

        def capture(runtime, row):
            return {'schema': qualification.CAPTURE_SCHEMA, 'runtime': runtime,
                    'adapter': 'historical-controlled', 'case': 'synthetic', 'precision': 1,
                    'code_sha': 'a' * 40, 'dirty': False, **self.pins,
                    'policy_sha256': digest,
                    'model_revision': case['revision'],
                    'model_files': copy.deepcopy(case['files']),
                    'stored_dtype_histogram': {'F32': 1}, 'runtime_version': 'fixture version',
                    'producer_source_sha256': '2' * 64,
                    'compile_environment': {'present': False, 'value': None},
                    'prompt_ids': [0, 1] * 16, 'fixed_continuation_ids': [0, 1] * 16,
                    'fixed_logits': [list(row) for _ in range(33)],
                    'greedy_tokens': [4] * 16,
                    'greedy_logits': [list(row) for _ in range(16)]}

        result = qualification.compare(policy, capture('java', shifted),
                                       capture('python', reference), digest)
        for row in result['fixed_rows'] + result['greedy_rows']:
            self.assertEqual(vocab, row['mismatch_count'])
            self.assertEqual(qualification.MISMATCH_DETAIL_LIMIT, len(row['worst_mismatches']))
            # The retained worst entry is the global maximum whenever anything fails.
            self.assertEqual(row['max_absolute_error'],
                             row['worst_mismatches'][0]['absolute_error'])
        complete = [{'token_id': token, 'java': shifted[token], 'python': reference[token],
                     'absolute_error': abs(shifted[token] - reference[token]),
                     'allowed_error': .001} for token in range(vocab)]
        self.assertEqual(journal.sha256(journal.canonical(complete)),
                         result['fixed_rows'][0]['mismatches_sha256'])
        # The whole report stays small no matter how many elements fail.
        self.assertLess(len(journal.canonical(result)), 200_000)

    def test_real_vocabulary_width_row_keeps_bounded_detail(self):
        # The real qwen3-0.6b vocabulary width at compare_rows level: bounded
        # detail plus a digest that still covers the complete failing list.
        vocab = 151_936
        reference = [float(value % 7) for value in range(vocab)]
        shifted = [value + .01 for value in reference]
        policy = {**self.policy, 'absolute_tolerance': .001, 'relative_tolerance': 0}
        facts = {'argmax_id': 6, 'top2_margin': 1.0}
        row = qualification.compare_rows([shifted], [reference], [facts], [facts], policy)[0]
        self.assertEqual(vocab, row['mismatch_count'])
        self.assertEqual(qualification.MISMATCH_DETAIL_LIMIT, len(row['worst_mismatches']))
        self.assertLess(len(journal.canonical([row])), 20_000)
        complete = [{'token_id': token, 'java': shifted[token], 'python': reference[token],
                     'absolute_error': abs(shifted[token] - reference[token]),
                     'allowed_error': .001} for token in range(vocab)]
        self.assertEqual(journal.sha256(journal.canonical(complete)), row['mismatches_sha256'])

    def test_changed_evidence_is_detected_even_when_numerical_results_are_identical(self):
        paths = self.write_sources()
        output = self.root / 'comparison.json'
        self.main('compare', *paths, '--output', output)
        paths[1].write_bytes(paths[1].read_bytes() + b'\n')
        with self.assertRaises(SystemExit):
            self.main('verify', *paths, output)

    def test_duplicate_keys_nonfinite_json_and_symlinks_are_rejected(self):
        path = self.root / 'invalid.json'
        for source in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":1e999}'):
            path.write_bytes(source)
            with self.subTest(source=source), self.assertRaises(ValueError):
                qualification.read_source(path)
        link = self.root / 'link.json'
        link.symlink_to(path)
        with self.assertRaisesRegex(ValueError, 'evidence symlink'):
            qualification.read_source(link)

    def test_real_plan_cli_lists_three_cases_and_both_precisions_without_execution(self):
        command = [sys.executable, '-I', '-O', str(qualification.HERE / 'qualification.py'), 'plan']
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        value = json.loads(result.stdout)
        self.assertEqual(['qwen3-0.6b', 'tinymistral-6x248m', 'qwen3-8b-4bit'],
                         [case['name'] for case in value['cases']])
        self.assertEqual([1, 0], value['precision_modes'])
        self.assertFalse(value['executable'])
        self.assertEqual('pending', value['qualification_status'])
        self.assertEqual({'qualification.py', 'journal.py', 'protocol.py'},
                         set(value['verifier_sources_sha256']))
        for case in value['cases']:
            self.assertEqual(32, len(case['prompt_ids']))
            self.assertEqual(32, len(case['fixed_continuation_ids']))


if __name__ == '__main__':
    unittest.main()
