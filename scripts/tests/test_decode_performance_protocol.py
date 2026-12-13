"""Offline Phase 9.1 protocol regressions; Python 3.9+, no native environment required."""

import importlib.util
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/decode-performance/protocol.py"
SPEC = importlib.util.spec_from_file_location("decode_protocol", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.protocol, self.workloads = MODULE.load_protocol()
        self.clean_env = {key: value for key, value in os.environ.items()
                          if key != "MLX_DISABLE_COMPILE"}

    def plan(self, kind, session=1, precision=1):
        with patch.dict(os.environ, self.clean_env, clear=True):
            return MODULE.session_plan(self.protocol, self.workloads, kind, session, precision)

    def test_schedules_and_predecessors(self):
        baseline = [["B", "P"], ["P", "B"]] * 3
        comparison = [["B", "A", "C", "AC", "P"], ["A", "C", "AC", "P", "B"],
                      ["C", "AC", "P", "B", "A"], ["AC", "P", "B", "A", "C"],
                      ["P", "B", "A", "C", "AC"], ["P", "AC", "C", "A", "B"]]
        cells = [f'{case["name"]}/{length}' for case in self.workloads["text_cases"]
                 for length in (32, 512, 2048)]
        for kind, orders in (("baseline", baseline), ("comparison", comparison)):
            for session in (1, 2):
                for precision in (0, 1):
                    with self.subTest(kind=kind, session=session, precision=precision):
                        plan = self.plan(kind, session, precision)
                        expected = [{"arm": arm, "block": block, "cell": cell}
                                    for cell in (cells if session == 1 else cells[::-1])
                                    for block, order in enumerate(orders, 1)
                                    for arm in (order if session == 1 else order[::-1])]
                        actual = plan["workers"]
                        self.assertEqual(expected, [w["identity"] for w in actual])
                        self.assertEqual([None] + expected[:-1],
                                         [w["predecessor"] for w in actual])
                        for worker in actual:
                            order = orders[worker["identity"]["block"] - 1]
                            self.assertEqual(order if session == 1 else order[::-1],
                                             worker["worker_order"])
                            name, length = worker["identity"]["cell"].split("/")
                            case = next(c for c in self.workloads["text_cases"] if c["name"] == name)
                            self.assertEqual(case["prompts"]["per_length"][length]["sha256"],
                                             worker["prompt_sha256"])
                        self.assertFalse(plan["executable"])
                        self.assertEqual({"MLX_ENABLE_TF32": str(precision)}, plan["precision_env"])
                        self.assertEqual(["MLX_DISABLE_COMPILE"], plan["required_unset_env"])

    def test_api_rejects_non_integer_session_and_precision(self):
        for value in (True, False, 1.0, 0.0, "1", None):
            with self.subTest(field="session", value=value):
                with self.assertRaisesRegex(ValueError, "session must be integer"):
                    self.plan("baseline", session=value)
            with self.subTest(field="precision", value=value):
                with self.assertRaisesRegex(ValueError, "precision must be integer"):
                    self.plan("baseline", precision=value)

    def test_autocrlf_checkout_preserves_both_sides_of_pins(self):
        with tempfile.TemporaryDirectory() as temp:
            repository = Path(temp) / "repository"
            repository.mkdir()
            shutil.copyfile(ROOT / ".gitattributes", repository / ".gitattributes")
            shutil.copytree(ROOT / "tools/decode-performance",
                            repository / "tools/decode-performance",
                            ignore=shutil.ignore_patterns("__pycache__"))
            baseline = repository / "tools/decode-baseline"
            baseline.mkdir()
            for name in list(self.protocol["inherited_inputs"]) + [
                    "verify.sh", "worker.py", "controlled.py"]:
                shutil.copyfile(ROOT / "tools/decode-baseline" / name, baseline / name)
            git = ["git", "-C", str(repository)]
            for arguments in (["init", "--quiet"], ["config", "core.autocrlf", "true"],
                              ["config", "core.safecrlf", "false"], ["add", "."]):
                subprocess.run(git + arguments, check=True, capture_output=True)
            checkout = Path(temp) / "checkout"
            subprocess.run(git + ["checkout-index", "--all", f"--prefix={checkout.as_posix()}/"],
                           check=True, capture_output=True)
            result = subprocess.run(
                [sys.executable, str(checkout / "tools/decode-performance/protocol.py")],
                capture_output=True, text=True, env=self.clean_env)
            self.assertEqual(0, result.returncode, result.stderr)

    def test_policy_limits_and_budget(self):
        self.assertEqual({"first": 1, "warmup": 5, "measured": 20, "emitted_tokens": 128},
                         self.protocol["requests"])
        self.assertEqual({"worker": 1800, "cell": 14400, "session": 43200},
                         self.plan("baseline")["limits_seconds"])
        self.assertEqual({"worker": 3600, "cell": 28800, "session": 86400},
                         self.plan("comparison")["limits_seconds"])
        budget = self.protocol["reservation_budget_seconds"]
        self.assertEqual({"baseline": 48 * 3600, "comparison": 96 * 3600,
                          "shared_other": 16 * 3600, "total": 160 * 3600}, budget)
        for kind in ("baseline", "comparison"):
            self.assertEqual(4 * self.protocol["limits_seconds"][kind]["session"], budget[kind])

    def test_compile_override_refused_even_empty(self):
        for value in ("", "0", "1"):
            with self.subTest(value=value), patch.dict(os.environ, {"MLX_DISABLE_COMPILE": value}):
                with self.assertRaisesRegex(ValueError, "MLX_DISABLE_COMPILE"):
                    MODULE.session_plan(self.protocol, self.workloads, "baseline", 1, 1)

    def test_frozen_status_enforced_and_plan_echo(self):
        # The protocol froze at the 2026-12-12 freeze act. The committed file must
        # equal the frozen digest protocol.py pins and the status must be "frozen";
        # every emitted session plan echoes the protocol's status. A silent revert
        # to preparatory-unfrozen is refused by the status check, and any byte
        # drift that keeps "frozen" - a re-serialization of the same semantic
        # document, or an edit of a field the semantic checks do not cover - is
        # refused by the frozen-digest check. Unknown/empty statuses stay refused.
        self.assertEqual("frozen", self.protocol["status"])
        self.assertEqual(MODULE.FROZEN_PROTOCOL_SHA256,
                         hashlib.sha256((ROOT / "tools/decode-performance/v1/protocol.json")
                                        .read_bytes()).hexdigest())
        self.assertEqual(self.protocol["status"], self.plan("baseline")["status"])
        self.assertEqual(self.protocol["status"], self.plan("comparison", 2, 0)["status"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / "tools/decode-performance",
                            root / "tools/decode-performance",
                            ignore=shutil.ignore_patterns("__pycache__"))
            baseline = root / "tools/decode-baseline"
            baseline.mkdir()
            for name in list(self.protocol["inherited_inputs"]) + [
                    "verify.sh", "worker.py", "controlled.py"]:
                shutil.copyfile(ROOT / "tools/decode-baseline" / name, baseline / name)
            script = root / "tools/decode-performance/protocol.py"
            protocol_path = script.parent / "v1/protocol.json"
            original = protocol_path.read_bytes()
            command = [sys.executable, str(script)]
            refusals = [
                # A silent revert hits the status check first.
                (original.replace(b'"status": "frozen"', b'"status": "preparatory-unfrozen"'),
                 "protocol status"),
                # The same semantic document, different bytes: the digest check.
                (json.dumps(json.loads(original)).encode("utf-8"),
                 "frozen protocol digest"),
                # A byte edit keeping the frozen status in a field the semantic
                # checks do not cover: only the digest pin can refuse it.
                (original.replace(b'"quantiles": "type-7"', b'"quantiles": "type-8"'),
                 "frozen protocol digest"),
                # A structurally legal limit edit (positive, worker <= cell <=
                # session) that passes every semantic check: only the pin refuses.
                (original.replace(b'"worker": 1800,', b'"worker": 1799,'),
                 "frozen protocol digest"),
            ]
            for status in ("draft", ""):
                doc = json.loads(original)
                doc["status"] = status
                refusals.append((json.dumps(doc).encode("utf-8"), "protocol status"))
            try:
                for index, (payload, expected) in enumerate(refusals):
                    with self.subTest(case=index, expected=expected):
                        protocol_path.write_bytes(payload)
                        result = subprocess.run(command, capture_output=True, text=True,
                                                env=self.clean_env)
                        self.assertNotEqual(0, result.returncode)
                        self.assertIn(expected, result.stderr)
            finally:
                protocol_path.write_bytes(original)

    def test_relocated_inputs_and_drift_rejected_with_optimized_python(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / "tools/decode-performance",
                            root / "tools/decode-performance",
                            ignore=shutil.ignore_patterns("__pycache__"))
            baseline = root / "tools/decode-baseline"
            baseline.mkdir()
            for name in list(self.protocol["inherited_inputs"]) + [
                    "verify.sh", "worker.py", "controlled.py"]:
                shutil.copyfile(ROOT / "tools/decode-baseline" / name, baseline / name)
            script = root / "tools/decode-performance/protocol.py"
            command = [sys.executable, "-O", str(script)]
            run = lambda: subprocess.run(command, capture_output=True, text=True, env=self.clean_env)
            self.assertEqual(0, run().returncode)
            for directory in (baseline, script.parent / "v1"):
                for name in self.protocol["inherited_inputs"]:
                    path = directory / name
                    original = path.read_bytes()
                    try:
                        path.write_bytes(original + b" ")
                        result = run()
                        self.assertNotEqual(0, result.returncode, str(path))
                        self.assertIn("input digest:", result.stderr)
                    finally:
                        path.write_bytes(original)
            metric_path = script.parent / "v1/metrics.json"
            metric_bytes = metric_path.read_bytes()
            try:
                metric_path.write_bytes(metric_bytes + b" ")
                self.assertIn("metric contract digest", run().stderr)
            finally:
                metric_path.write_bytes(metric_bytes)
            protocol_path = script.parent / "v1/protocol.json"
            original = protocol_path.read_bytes()
            mutations = [
                ("worker", 0), ("worker", -1), ("worker", True), ("worker", "1800"),
                ("session", 1),
            ]
            try:
                for field, value in mutations:
                    with self.subTest(field=field, value=value):
                        doc = copy.deepcopy(self.protocol)
                        doc["limits_seconds"]["baseline"][field] = value
                        protocol_path.write_text(json.dumps(doc), encoding="utf-8")
                        self.assertNotEqual(0, run().returncode)
                doc = copy.deepcopy(self.protocol)
                doc["reservation_budget_seconds"]["total"] += 1
                protocol_path.write_text(json.dumps(doc), encoding="utf-8")
                self.assertIn("total reservation budget", run().stderr)
            finally:
                protocol_path.write_bytes(original)
            for arguments in (["--kind", "baseline"],
                              ["--kind", "baseline", "--session", "1", "--precision", "1"]):
                result = subprocess.run(command + arguments, capture_output=True, text=True,
                                        env=self.clean_env)
                if len(arguments) == 2:
                    self.assertNotEqual(0, result.returncode)
                else:
                    self.assertEqual(108, len(json.loads(result.stdout)["workers"]))


if __name__ == "__main__":
    unittest.main()
