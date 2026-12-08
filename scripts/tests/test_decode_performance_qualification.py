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
        with patch.object(sys, 'argv', ['qualification.py', *map(str, arguments)]), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            qualification.main()
        return stdout.getvalue(), stderr.getvalue()

    def test_exact_capture_recomputes_facts_without_accepting_a_baseline(self):
        result = self.compare()
        self.assertTrue(result['fixed_logits_within_tolerance'])
        self.assertTrue(result['fixed_argmax_exact'])
        self.assertTrue(result['greedy_tokens_exact'])
        self.assertTrue(result['matched_greedy_checks_passed'])
        self.assertEqual({'argmax_id': 0, 'top2_margin': 3}, result['fixed_rows'][0]['java'])
        self.assertEqual(33, len(result['fixed_rows']))
        self.assertEqual(16, len(result['greedy_rows']))
        self.assertEqual('pending', result['qualification_status'])
        self.assertFalse(result['baseline_eligible'])
        self.assertFalse(result['default_enablement'])
        self.assertEqual('unavailable', result['stock_comparison']['status'])

    def test_absolute_boundary_and_every_mismatch_are_retained(self):
        self.java['fixed_logits'][1] = [4.125, 1.25, -1.5, 0]
        result = self.compare()
        row = result['fixed_rows'][1]
        self.assertFalse(result['fixed_logits_within_tolerance'])
        self.assertFalse(result['matched_greedy_checks_passed'])
        self.assertEqual([1, 2], [item['token_id'] for item in row['mismatches']])
        self.assertEqual([.25, .5], [item['absolute_error'] for item in row['mismatches']])
        self.assertEqual(.5, row['max_absolute_error'])

    def test_relative_tolerance_uses_python_reference_and_handles_zero(self):
        self.policy.update(absolute_tolerance=0, relative_tolerance=.25)
        self.bind_policy()
        self.java['fixed_logits'][1] = [5, 1.25, -1.25, .001]
        row = self.compare()['fixed_rows'][1]
        self.assertEqual([{'token_id': 3, 'java': .001, 'python': 0,
                           'absolute_error': .001, 'allowed_error': 0}], row['mismatches'])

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
        result = self.compare()
        self.assertTrue(result['fixed_logits_within_tolerance'])
        self.assertFalse(result['greedy_tokens_exact'])
        self.assertFalse(result['matched_greedy_checks_passed'])
        self.assertEqual([{'index': 3, 'java': 0, 'python': 1}],
                         result['greedy_token_mismatches'])
        self.assertEqual(4, len(result['greedy_rows']))
        self.assertFalse(result['greedy_rows'][-1]['argmax_match'])
        self.assertEqual(12, result['greedy_rows_not_compared_after_divergence'])
        self.assertEqual(2, len(result['greedy_rows'][-1]['mismatches']))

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
        for case in value['cases']:
            self.assertEqual(32, len(case['prompt_ids']))
            self.assertEqual(32, len(case['fixed_continuation_ids']))


if __name__ == '__main__':
    unittest.main()
