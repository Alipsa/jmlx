"""Validate preparatory inputs and emit session plans; never launches workers (Python 3.9+)."""

import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# The 2026-12-12 freeze act froze v1/protocol.json at this digest; the status line
# was the only byte change from the pre-freeze file. The freeze is enforced here:
# the status must be "frozen" (a revert to preparatory-unfrozen is refused) and the
# file's bytes must equal this digest, so any later edit - budgets, limits,
# schedules, or an unchecked field - fails protocol validation even with the status
# left at "frozen". A future protocol change is a new dated owner amendment that
# bumps this constant deliberately, together with the plan/record syncs.
FROZEN_PROTOCOL_SHA256 = "a402a4f864e4ca47f32aef60da1a6024b2131bacf7ccaed189b50258fb8d86db"


def filtered_environment():
    return {key: value for key, value in os.environ.items()
            if key.startswith(('MLX_', 'JMLX_', 'JAVA_', 'PYTHON', 'MTL_', 'METAL_', 'DYLD_',
                               'OMP_', 'HF_'))
            or key in ('JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'VECLIB_MAXIMUM_THREADS')}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_protocol():
    directory = HERE / "v1"
    protocol_bytes = (directory / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    check(protocol["schema"] == "jmlx-decode-performance-protocol-1", "protocol schema")
    check(protocol["status"] == "frozen",
          "protocol status must be frozen; the 2026-12-12 freeze act does not "
          "unfreeze by a status edit (a change requires a new dated amendment)")
    check(protocol["budget_ledger"] == {
        "id": "jmlx-phase9-1-budget-1",
        "path": "~/jmlx-evidence-archive/phase9-1/reservation-budget.json"},
        "experiment ledger binding requires protocol review")
    contract = protocol['metric_contract']
    check(contract['source'] == 'tools/decode-performance/v1/metrics.json', 'metric contract path')
    check(hashlib.sha256((ROOT / contract['source']).read_bytes()).hexdigest() ==
          contract['sha256'], 'metric contract digest')
    expected = {"workloads.json", "requirements.in", "requirements.lock",
                "installed-distributions.txt", "installed-source-digests.json"}
    check(set(protocol["inherited_inputs"]) == expected, "inherited input file set")
    for name, pin in protocol["inherited_inputs"].items():
        check(pin["source"] == f"tools/decode-baseline/{name}", f"source path: {name}")
        for path in (directory / name, ROOT / pin["source"]):
            check(hashlib.sha256(path.read_bytes()).hexdigest() == pin["sha256"],
                  f"input digest: {path.relative_to(ROOT).as_posix()}")
    environment = protocol["reference_environment"]
    check(environment["verification"] == "tools/decode-baseline/verify.sh", "verifier path")
    verifier = ROOT / environment["verification"]
    check(hashlib.sha256(verifier.read_bytes()).hexdigest() == environment["verification_sha256"],
          "historical environment verifier digest")
    pins = dict(line.split("==") for line in
                (directory / "requirements.in").read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#"))
    for name in ("mlx", "mlx-metal", "mlx-lm"):
        check(environment[name] == pins[name], f"reference version: {name}")
    workloads = read_json(directory / "workloads.json")
    for name, pin in workloads["worker_sources"].items():
        check(name in ("worker.py", "controlled.py"), "historical worker source name")
        check(hashlib.sha256((ROOT / "tools/decode-baseline" / name).read_bytes()).hexdigest()
              == pin, f"historical worker source digest: {name}")
    check(protocol["requests"] == {"first": 1, "warmup": 5, "measured": 20,
                                   "emitted_tokens": 128}, "request policy")
    check(protocol["prompt_lengths"] == [32, 512, 2048], "prompt lengths")
    check(protocol["blocks"] == 6 and protocol["sessions_per_mode"] == 2, "session policy")
    check(protocol["precision_modes"] == [1, 0], "precision modes")
    check(protocol["session_2"] == {"reverse_cells": True, "reverse_each_block": True},
          "session reversal")
    for kind, arms in (("baseline", {"B", "P"}), ("comparison", {"B", "A", "C", "AC", "P"})):
        orders = protocol[f"{kind}_orders"]
        check(len(orders) == 6 and all(len(order) == len(arms) and set(order) == arms
                                     for order in orders), f"{kind} orders")
        limits = protocol["limits_seconds"][kind]
        check(set(limits) == {"worker", "cell", "session"}, f"{kind} limit fields")
        check(all(type(value) is int and value > 0 for value in limits.values()),
              f"{kind} limits must be positive integer seconds")
        check(limits["worker"] <= limits["cell"] <= limits["session"], f"{kind} limit order")
    budget = protocol["reservation_budget_seconds"]
    check(set(budget) == {"baseline", "comparison", "shared_other", "total"}, "budget fields")
    check(all(type(value) is int and value > 0 for value in budget.values()),
          "budgets must be positive integer seconds")
    check(budget["total"] == sum(budget[k] for k in ("baseline", "comparison", "shared_other")),
          "total reservation budget")
    for kind in ("baseline", "comparison"):
        check(budget[kind] == 4 * protocol["limits_seconds"][kind]["session"],
              f"{kind} budget must cover four complete sessions")
    # The frozen-digest pin runs last so every semantic check above still reports
    # its own message for a mutated structure; it is the backstop that catches any
    # byte drift the semantic checks do not cover (the whole point of the freeze).
    check(hashlib.sha256(protocol_bytes).hexdigest() == FROZEN_PROTOCOL_SHA256,
          "frozen protocol digest")
    return protocol, workloads


def session_plan(protocol, workloads, kind, session, precision, *, check_environment=True):
    """Include a session-wide predecessor chain, including across cells and blocks."""
    if check_environment:
        check("MLX_DISABLE_COMPILE" not in os.environ,
              "MLX_DISABLE_COMPILE is present (even empty); unset it before preparing a session")
    check(kind in ("baseline", "comparison"), "session kind")
    check(type(session) is int and session in (1, 2), "session must be integer 1 or 2")
    check(type(precision) is int and precision in (0, 1), "precision must be integer 0 or 1")
    cells = [(case, length) for case in workloads["text_cases"]
             for length in protocol["prompt_lengths"]]
    if session == 2:
        cells.reverse()
    workers = []
    predecessor = None
    for case, length in cells:
        prompt = case["prompts"]["per_length"][str(length)]
        for block, original in enumerate(protocol[f"{kind}_orders"], start=1):
            order = list(reversed(original)) if session == 2 else original
            for arm in order:
                identity = {"arm": arm, "block": block, "cell": f'{case["name"]}/{length}'}
                workers.append({"identity": identity, "predecessor": predecessor,
                                "worker_order": list(order), "prompt_sha256": prompt["sha256"]})
                predecessor = identity
    return {"schema": "jmlx-decode-performance-session-plan-1", "status": protocol["status"],
            "executable": False, "kind": kind, "session": session,
            "precision_env": {"MLX_ENABLE_TF32": str(precision)},
            "required_unset_env": ["MLX_DISABLE_COMPILE"],
            "protocol_sha256": hashlib.sha256((HERE / "v1/protocol.json").read_bytes()).hexdigest(),
            "limits_seconds": protocol["limits_seconds"][kind],
            "reservation_budget_seconds": protocol["reservation_budget_seconds"],
            "requests": protocol["requests"],
            "metric_contract_sha256": protocol["metric_contract"]["sha256"], "workers": workers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("baseline", "comparison"))
    parser.add_argument("--session", type=int, choices=(1, 2))
    parser.add_argument("--precision", type=int, choices=(0, 1))
    args = parser.parse_args()
    try:
        protocol, workloads = load_protocol()
        if args.kind is None and args.session is None and args.precision is None:
            print("VERIFIED preparatory input copies; runtime and models not verified")
        else:
            check(all(value is not None for value in (args.kind, args.session, args.precision)),
                  "--kind, --session and --precision are required together")
            print(json.dumps(session_plan(protocol, workloads, args.kind, args.session,
                                          args.precision), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"FAILED: {exc}\n")


if __name__ == "__main__":
    main()
