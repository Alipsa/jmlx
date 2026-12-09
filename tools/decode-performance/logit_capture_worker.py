#!/usr/bin/env python3
"""Phase 9.1 WP0 native logit capture worker (Python reference runtime).

Consumes a ``capture.py``-built job file (schema
``jmlx-decode-performance-capture-job-1``) and writes one
``jmlx-decode-performance-logit-capture-1`` capture for the Python reference
side of the WP0 requalification (req/plans/phase9-1-plan.md WP0 step 4).
Run under the frozen reference venv::

    tools/decode-baseline/.venv/bin/python -I \
        tools/decode-performance/logit_capture_worker.py <job.json>

Frozen contracts enforced here:

- the historical-controlled adapter shape: one full-prompt forward with
  last-position-only projection through the model's own output head
  (``controlled.own_head``), then cached one-token steps; no lookahead, no
  async pipeline, no periodic cache clearing;
- one evaluated prefill shared by both sequences: the fixed and greedy row 0
  are the same read-back list, so the capture's two prefill rows are
  bit-identical by construction (``qualification.py`` refuses any capture
  whose prefill rows differ, and repeated independent prefills are not
  assumed bit-identical);
- the greedy sequence runs on a fresh per-request cache forked from the
  post-prefill state. ``KVCache.update_and_fetch`` writes its slot buffer in
  place, so the fork copies the key/value arrays (``astype`` to the same dtype
  is the pinned mlx 0.32.4 bit-preserving copy) and evaluates the copies
  before either sequence advances;
- every step evaluates its logits and cache state before the row is read
  back; the fed greedy token is the first-maximum (lowest index) of the
  read-back host row, the verifier's own tie-break;
- ``MLX_DISABLE_COMPILE`` must be absent before anything else runs, and
  ``MLX_ENABLE_TF32`` is set from the job before any mlx import, so a
  shell-inherited precision mode can never select the run;
- the venv pins (versions and the full installed ``mlx_lm`` source freeze)
  are re-checked from the versioned ``tools/decode-performance/v1`` copies
  before any model work;
- the artifact's pinned files are digest- and size-verified, its safetensors
  set must equal the pinned set exactly, and the stored dtype histogram is
  recomputed from the real safetensors headers;
- the checkout must be clean at the policy's ``code_sha``, and this worker's
  own source must hash to the job's ``producer_source_sha256``;
- the assembled capture is re-validated with the frozen
  ``qualification.validate_capture`` before it is written, and the write is
  exclusive (serialized first, temp file created with O_EXCL|O_NOFOLLOW and
  fsynced, hard-linked into place, never overwriting): a killed worker leaves
  no capture and a partial capture cannot exist.

The capture is producer attestation evidence, not WP0 acceptance: every
downstream output keeps ``qualification_status: pending``.
"""

import importlib.util
import json
import os
from importlib.metadata import version as pkg_version
from pathlib import Path
import subprocess
import sys

# -I (isolated mode) keeps this file's directory off sys.path; the sibling
# offline modules must be importable either way. Appended (not prepended) so a
# stray module file next to the worker can never shadow stdlib or installed
# packages.
_TOOL_DIR = str(Path(__file__).resolve().parent)
sys.path.append(_TOOL_DIR)

import capture
import journal
import qualification
from protocol import check

# capture.py and qualification.py prepend the tool directory to sys.path when
# they are imported (that is how they find each other), and git status does
# not list ignored files — a stray ignored module there (say, numpy.py) would
# shadow real packages for the native imports that follow. Drop every
# tool-directory entry once the siblings are imported: nothing after this
# point imports from the tool directory by name (load_controlled loads
# controlled.py by explicit path).
while _TOOL_DIR in sys.path:
    sys.path.remove(_TOOL_DIR)

EXIT_OK = 0
EXIT_FAILED = 1
PINNED_DISTRIBUTIONS = ('mlx', 'mlx-metal', 'mlx-lm')


def canonical_repo():
    """The repository this worker runs from, anchored on its own location."""
    return Path(__file__).resolve().parents[2]


def repo_identity(repo_dir):
    def git(*args):
        return subprocess.run(
            ['git', '-C', str(repo_dir), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    # git status runs with check=True like every other git call: a failed
    # status must never read as a clean tree — an empty stdout from a crashed
    # or locked-index git would otherwise pass the clean-tree check.
    dirty = bool(git('status', '--porcelain'))
    return {'sha': git('rev-parse', 'HEAD'), 'dirty': dirty}


def check_job_shape(job):
    """Field-set and basic type checks; no plan, policy or filesystem access."""
    check(type(job) is dict, 'job must be a JSON object')
    check(job.get('schema') == capture.JOB_SCHEMA, f'job schema must be {capture.JOB_SCHEMA}')
    check(job.get('runtime') == 'python', 'this worker produces python captures only')
    check(set(job) == capture.JOB_FIELDS, 'job field set')
    check(type(job.get('case')) is str and job['case'], 'case is required')
    precision = job.get('precision')
    check(type(precision) is int and precision in (0, 1), 'precision must be integer 0 or 1')
    for key in ('policy_path', 'artifact_dir', 'output_path', 'producer_source_path',
                'model_revision', 'code_sha'):
        check(type(job.get(key)) is str and job[key], f'{key} is required')
    vocab_size = job.get('vocab_size')
    check(type(vocab_size) is int and vocab_size > 0, 'vocab_size must be a positive integer')
    for key in ('prompt_ids', 'fixed_continuation_ids'):
        ids = job.get(key)
        check(type(ids) is list and len(ids) == 32 and
              all(type(token) is int and 0 <= token < vocab_size for token in ids),
              f'{key} must be 32 in-range token ids')
    check(type(job.get('model_files')) is dict and job['model_files'], 'model_files is required')
    histogram = job.get('expected_dtype_histogram')
    check(type(histogram) is dict and histogram and
          all(type(value) is int and value > 0 for value in histogram.values()),
          'expected_dtype_histogram must carry positive integer counts')
    for key in ('protocol_sha256', 'workloads_sha256'):
        check(type(job.get(key)) is str and job[key], f'{key} is required')
    return precision


def check_job_matches_policy(job, policy, pins):
    """The job must equal the reviewed policy field for field, plus the plan pins."""
    # The same draft-attestation guard the job builder enforces, so a
    # hand-written job cannot bypass it either (the builder's job would fail
    # here anyway; this makes the refusal explicit at capture time too).
    capture.require_reviewed_attestation(policy)
    for key, value in pins.items():
        check(job.get(key) == value, f'job {key} differs from the current plan pins')
    check(job['case'] == policy['case'] and job['precision'] == policy['precision'] and
          job['code_sha'] == policy['code_sha'], 'job differs from the reviewed policy')


def check_job_matches_plan(job, case, expected):
    """The plan context is re-derived from the pinned workloads, not trusted
    from the job: prompt/continuation ids, vocab, revision, file inventory and
    expected histogram must all equal the planned values."""
    check(job['prompt_ids'] == expected['prompt_ids'] and
          job['fixed_continuation_ids'] == expected['fixed_continuation_ids'] and
          job['vocab_size'] == expected['vocab_size'], 'job context differs from the pinned plan')
    check(job['model_revision'] == case['revision'], 'job model revision differs from the plan')
    check(journal.canonical(job['model_files']) == journal.canonical(case['files']),
          'job model file inventory differs from the plan')
    check(journal.canonical(job['expected_dtype_histogram']) ==
          journal.canonical(case['expected_dtype_histogram']),
          'job expected dtype histogram differs from the plan')


def validate(job):
    """Every check that needs no native runtime, before any mlx import.

    Raises ValueError (via ``protocol.check``) on the first violation. Returns
    the validated run coordinates.
    """
    precision = check_job_shape(job)

    # The reviewed policy binds the case, precision, code SHA and pins; the
    # job must equal it field for field, and the policy file's exact bytes are
    # the pinned digest (the same binding qualification.compare_files uses).
    policy_path = Path(job['policy_path'])
    check(policy_path.is_file(), f'policy file missing: {policy_path}')
    policy, policy_digest = qualification.read_source(policy_path)
    check(policy_digest == job['policy_sha256'], 'policy SHA-256 differs from the job pin')
    protocol, workloads, pins = qualification.inputs()
    case = qualification.validate_policy(policy, protocol, workloads, pins)
    check_job_matches_policy(job, policy, pins)
    expected = qualification.context(case)
    check_job_matches_plan(job, case, expected)

    artifact_dir = Path(job['artifact_dir'])
    check(artifact_dir.is_dir(), f'artifact_dir does not exist: {artifact_dir}')
    stored_histogram = capture.verify_artifact(
        job['model_files'], artifact_dir, job['expected_dtype_histogram'])

    # Venv pins: the versions and the full installed mlx_lm source freeze,
    # re-checked from the versioned v1 copies (protocol.load_protocol has
    # already pinned those copies to the historical 8.2 environment).
    tool_dir = Path(__file__).resolve().parent
    required_pins = dict(
        line.split('==')
        for line in (tool_dir / 'v1/requirements.in').read_text(encoding='utf-8').splitlines()
        if line.strip() and not line.startswith('#')
    )
    for name in PINNED_DISTRIBUTIONS:
        check(pkg_version(name) == required_pins[name],
              f'installed {name} != {required_pins[name]} (v1 requirements.in)')
    freeze = json.loads((tool_dir / 'v1/installed-source-digests.json').read_bytes())
    spec = importlib.util.find_spec('mlx_lm')
    check(spec is not None and spec.origin, 'installed mlx_lm is not importable')
    install_root = Path(spec.origin).parent
    for rel, digest in sorted(freeze['files'].items()):
        check(capture.sha256_file(install_root / rel) == digest,
              f'installed mlx_lm source drifted: {rel}')

    # The producer attestation names this worker's own source, re-hashed from
    # the anchored checkout.
    repo_dir = canonical_repo()
    producer = repo_dir / job['producer_source_path']
    check(producer.is_file(), f'producer source missing: {producer}')
    check(capture.sha256_file(producer) == job['producer_source_sha256'],
          'producer source SHA-256 differs from the job pin')
    check(producer.resolve() == Path(__file__).resolve(),
          'the job producer source is not this running worker')

    identity = repo_identity(repo_dir)
    check(identity['sha'] == job['code_sha'],
          f"checkout HEAD {identity['sha']} differs from the policy code SHA {job['code_sha']}")
    check(not identity['dirty'], 'checkout is dirty; the capture must run from a clean tree')

    output_path = Path(job['output_path'])
    check(output_path.is_absolute(), 'output_path must be absolute')
    check(output_path.parent.is_dir(), f'output parent directory missing: {output_path.parent}')
    check(not output_path.exists(), f'refusing to overwrite an existing capture: {output_path}')

    return {
        'case': case,
        'policy': policy,
        'policy_digest': policy_digest,
        'context': expected,
        'precision': precision,
        'prompt_ids': expected['prompt_ids'],
        'fixed_continuation_ids': expected['fixed_continuation_ids'],
        'greedy_steps': expected['greedy_logit_rows'] - 1,
        'model_revision': job['model_revision'],
        'model_files': job['model_files'],
        'stored_histogram': stored_histogram,
        'artifact_dir': artifact_dir,
        'output_path': output_path,
    }


def load_controlled():
    """Load the frozen controlled-loop module by explicit path.

    ``qualification.inputs()`` (called earlier by ``validate``) has already
    digest-pinned ``tools/decode-baseline/controlled.py`` against the plan's
    ``worker_sources``, so loading by path is safe and keeps the frozen
    ``tools/decode-baseline`` directory off ``sys.path`` entirely. The module
    imports ``mlx.core`` at load time, so this must run after the job's
    precision environment is set.
    """
    import importlib.util

    path = capture.ROOT / 'tools/decode-baseline/controlled.py'
    check(path.is_file(), f'frozen controlled module missing: {path}')
    spec = importlib.util.spec_from_file_location('controlled', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture_rows(model, prompt_ids, continuation_ids, greedy_steps):
    """Run the shared-prefill capture loop; native imports happen here only.

    Returns ``(prefill_row, fixed_step_rows, greedy_step_rows)``: the one
    evaluated prefill projection row plus the 32 fixed and 15 greedy
    post-prefill full-vocabulary rows, each read back after its step's logits
    and cache state are evaluated.
    """
    import mlx.core as mx

    controlled = load_controlled()
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    head = controlled.own_head(model)
    cache = make_prompt_cache(model)
    check(all(isinstance(entry, KVCache) for entry in cache),
          'expected the default KVCache for every layer; the fork contract does not apply')

    hidden = model.model(mx.array(prompt_ids, dtype=mx.int32)[None], cache)
    logits = head(hidden[:, -1:, :])
    mx.eval(logits, *controlled.cache_states(cache))
    prefill_row = logits[0, 0].tolist()

    # The greedy fork: independent, bit-preserving copies of the post-prefill
    # state, materialized before either sequence advances (the fixed steps
    # write their slot buffer in place).
    forked = [
        KVCache.from_state(
            (keys.astype(keys.dtype), values.astype(values.dtype), offset))
        for keys, values, offset in (entry.state for entry in cache)
    ]
    mx.eval(*controlled.cache_states(forked))

    fixed_step_rows = []
    for fed in continuation_ids:
        tok = mx.array([int(fed)], dtype=mx.int32)
        hidden = model.model(tok[None], cache)
        logits = head(hidden[:, -1:, :])
        mx.eval(logits, *controlled.cache_states(cache))
        fixed_step_rows.append(logits[0, 0].tolist())

    greedy_step_rows = []
    fed_token = capture.first_maximum(prefill_row)
    for _ in range(greedy_steps):
        tok = mx.array([fed_token], dtype=mx.int32)
        hidden = model.model(tok[None], forked)
        logits = head(hidden[:, -1:, :])
        mx.eval(logits, *controlled.cache_states(forked))
        row = logits[0, 0].tolist()
        greedy_step_rows.append(row)
        fed_token = capture.first_maximum(row)
    return prefill_row, fixed_step_rows, greedy_step_rows


def write_capture(capture_document, output_path):
    """Serialize before creating the file; exclusive hard-link, no overwrite.

    The exclusive temp creation (O_EXCL|O_NOFOLLOW) sits inside the failure
    cleanup but is guarded by a ``created`` flag, giving the same effect as
    ``capture.write_job``'s open-outside-cleanup structure: a pre-placed file
    or symlink at the temp name raises a refusal without being written through
    or deleted by this call, and a write that fails or is interrupted removes
    only this call's own partial temp file. Either way no capture exists at
    the final path, so a killed worker can never present partial evidence. A
    SIGKILL skips the cleanup entirely, so it can leave a stale temp file
    behind; it is safe to delete, and only a rerun reusing the killed worker's
    PID is refused until it is removed.

    The temp file is fsynced before the link, and the link's directory entry
    is fsynced afterwards (best effort — the capture is already linked and
    readable if a filesystem refuses a directory fsync). A plain fsync does
    not flush the drive's write cache on macOS (that would need F_FULLFSYNC),
    so the guarantee is flush-to-the-OS, not flush-to-the-drive.
    """
    payload = json.dumps(capture_document, separators=(',', ':'), allow_nan=False) + '\n'
    tmp = output_path.with_name(f'.{output_path.name}.tmp.{os.getpid()}')
    created = False
    try:
        try:
            descriptor = os.open(
                tmp,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0),
                0o644,
            )
        except FileExistsError:
            # from None: the message is self-contained; the FileExistsError
            # context would only add a confusing chained traceback.
            raise ValueError(f'refusing to write through an existing temp path: {tmp}') from None
        created = True
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp, output_path)
        except FileExistsError:
            raise ValueError(f'refusing to overwrite an existing capture: {output_path}') from None
        # Best effort: persist the link's directory entry after a system crash.
        try:
            directory = os.open(str(output_path.parent), os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError:
            pass
    finally:
        # Only this call's own temp file is ever removed; a pre-placed file or
        # symlink at the temp name survives a refused call untouched.
        if created:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def main():
    check(len(sys.argv) == 2, 'usage: logit_capture_worker.py <job.json>')
    # Must precede every other step and any native initialization.
    check('MLX_DISABLE_COMPILE' not in os.environ,
          'MLX_DISABLE_COMPILE is present (even empty); unset it before capturing')
    job = journal.decode(Path(sys.argv[1]).read_bytes())
    v = validate(job)

    # Set before any mlx import (the frozen worker's rule): the job's precision
    # selects the run, not a shell-inherited mode.
    os.environ['MLX_ENABLE_TF32'] = str(v['precision'])
    import mlx.core as mx

    device = mx.default_device()
    check(device == mx.gpu, f'default device is {device}, expected gpu')

    from mlx_lm import load

    model, _tokenizer = load(str(v['artifact_dir']))
    prefill_row, fixed_step_rows, greedy_step_rows = capture_rows(
        model, v['prompt_ids'], v['fixed_continuation_ids'], v['greedy_steps'])

    attestation = {
        'model_revision': v['model_revision'],
        'model_files': v['model_files'],
        'stored_dtype_histogram': v['stored_histogram'],
        'runtime_version': (
            f"python {'.'.join(map(str, sys.version_info[:3]))} / "
            f"mlx {pkg_version('mlx')} / mlx-metal {pkg_version('mlx-metal')} / "
            f"mlx-lm {pkg_version('mlx-lm')}"
        ),
        'producer_source_sha256': job['producer_source_sha256'],
        'dirty': False,
    }
    capture_document = capture.assemble_capture(
        'python', v['case'], v['policy'], v['policy_digest'], attestation, v['context'],
        prefill_row, fixed_step_rows, greedy_step_rows)
    # The frozen verifier's own capture rules run before the file exists.
    qualification.validate_capture(
        capture_document, 'python', v['case'], v['policy'], v['policy_digest'])
    write_capture(capture_document, v['output_path'])
    print(f"WROTE capture {v['output_path']} for case {v['case']['name']} "
          f"precision {v['precision']} runtime python")


if __name__ == '__main__':
    try:
        main()
        sys.exit(EXIT_OK)
    except Exception as exc:  # the worker must never present a partial run as success
        print(f'FAILED: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(EXIT_FAILED)