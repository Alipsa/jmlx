"""Offline capture job building and capture assembly; imports no native runtime.

This module is the shared, testable half of the Phase 9.1 WP0 logit-capture
pipeline (req/plans/phase9-1-plan.md WP0 step 4). It:

- builds the native capture worker job (schema
  ``jmlx-decode-performance-capture-job-1``) mechanically from the pinned
  ``tools/decode-performance/v1`` plan and the reviewed qualification policy,
  so no prompt id, revision, file inventory or digest is ever retyped;
- verifies a candidate artifact directory against a job's pinned inventory
  (per-file SHA-256/size, exact safetensors set, recomputed stored dtype
  histogram);
- assembles the ``jmlx-decode-performance-logit-capture-1`` document the
  native workers emit, deriving ``greedy_tokens`` with the verifier's own
  first-maximum rule and structurally sharing the one evaluated prefill row
  between the fixed and greedy sequences (``qualification.py`` refuses a
  capture whose two prefill rows differ).

The native workers (``logit_capture_worker.py`` for the Python reference and
``se.alipsa.jmlx.models.LogitCaptureWorker`` for Java) own the model work and
the producer attestations; this module decides nothing about tolerance, never
accepts a baseline and keeps every downstream output's
``qualification_status: pending`` semantics intact.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import journal
import qualification
from protocol import ROOT, check

JOB_SCHEMA = 'jmlx-decode-performance-capture-job-1'
RUNTIMES = ('java', 'python')
# The producer source each runtime's capture attests to, repo-relative. The job
# builder hashes these files as the blobs committed at the policy's bound
# code_sha (git_blob); each native worker re-hashes its own source from its
# clean capture checkout at that commit and refuses a mismatch, so the
# attestation names the code that ran.
PRODUCER_SOURCES = {
    'java': 'jmlx-models/src/test/java/se/alipsa/jmlx/models/LogitCaptureWorker.java',
    'python': 'tools/decode-performance/logit_capture_worker.py',
}
# The exact capture field set, mirroring qualification.validate_capture.
CAPTURE_FIELDS = {
    'schema', 'runtime', 'adapter', 'case', 'precision', 'code_sha', 'dirty',
    'protocol_sha256', 'workloads_sha256', 'policy_sha256', 'model_revision',
    'model_files', 'stored_dtype_histogram', 'runtime_version',
    'producer_source_sha256', 'compile_environment', 'prompt_ids',
    'fixed_continuation_ids', 'fixed_logits', 'greedy_tokens', 'greedy_logits',
}
# The exact job field set. Both workers refuse any other field set.
JOB_FIELDS = {
    'schema', 'runtime', 'case', 'precision', 'policy_path', 'policy_sha256',
    'code_sha', 'protocol_sha256', 'workloads_sha256', 'model_revision',
    'model_files', 'expected_dtype_histogram', 'vocab_size', 'prompt_ids',
    'fixed_continuation_ids', 'artifact_dir', 'output_path',
    'producer_source_path', 'producer_source_sha256',
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob(repo_root, code_sha, rel_path):
    """The bytes of ``rel_path`` as committed at ``code_sha`` in ``repo_root``'s history.

    The job pins the producer-source digest the capture workers re-hash from
    their own clean checkout at the policy's bound ``code_sha``, so the builder
    must hash the committed blob at that exact commit — never the working tree
    of an arbitrary checkout. This makes the documented builder rule
    self-enforcing: a builder run from a checkout at the wrong commit, or with
    modified worker files, still pins the ``code_sha`` bytes the workers
    verify. ``repo_root`` must be a git work tree whose history contains
    ``code_sha``; its own HEAD and working-tree state are irrelevant. Raises
    ValueError otherwise.

    The read uses ``git cat-file blob``, the guaranteed-raw form of a blob
    (``git show`` is not guaranteed conversion-free). The committed blob and
    the file the workers hash in their checkout are then the same bytes as
    long as no checkout-time conversion touches the path. Two conditions,
    one per side of that gap: the repository has no ``.gitattributes`` rules
    for the ``.py``/``.java`` producer sources (a repository fact), and the
    capture host must not check those paths out with CRLF conversion, a
    per-user/per-clone requirement no repository can guarantee.
    ``core.autocrlf=true`` is the setting that converts; ``core.eol=crlf``
    alone does not (it applies only where git treats a path as text, via a
    text attribute or ``autocrlf=true``, and ``git check-attr`` reports the
    text and eol attributes unspecified for the producers).
    ``core.autocrlf=input`` and unset both leave checkout bytes untouched.
    A converting host would check out CRLF bytes the workers hash and
    refuse — a safe failure, but a confusing cause. Recorded in the README.
    """
    try:
        result = subprocess.run(
            ['git', '-C', str(repo_root), 'cat-file', 'blob', f'{code_sha}:{rel_path}'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        raise ValueError(
            f'git is required to hash the producer source at {code_sha}: {exc}') from exc
    if result.returncode != 0:
        message = result.stderr.decode('utf-8', 'replace').strip()
        check(False,
              f'producer source {rel_path} not found at {code_sha} in '
              f'{repo_root} git history: {message}')
    return result.stdout


def first_maximum(row):
    """Index of the row's first maximum — the verifier's own tie-break rule.

    ``qualification.logit_rows`` derives every argmax fact with
    ``max(range(vocab_size), key=row.__getitem__)``, which keeps the lowest
    index on exact ties. The workers select the token they feed with this same
    rule over the read-back host row, so a capture's ``greedy_tokens`` cannot
    disagree with the recomputed argmax facts.
    """
    best = 0
    for index in range(1, len(row)):
        if row[index] > row[best]:
            best = index
    return best


def stored_dtype_histogram(artifact_dir):
    """Count the tensors stored in every safetensors file of a checkpoint.

    Parses each file's safetensors header directly (little-endian u64 length
    plus the JSON header); no safetensors library dependency. The result must
    equal the case's planned ``expected_dtype_histogram`` before a capture is
    assembled, which is what ties the attestation to the artifact's real bytes.
    """
    histogram = {}
    for path in sorted(Path(artifact_dir).glob('*.safetensors')):
        with open(path, 'rb') as stream:
            header_length = int.from_bytes(stream.read(8), 'little')
            header = json.loads(stream.read(header_length))
        for name, entry in header.items():
            if name.startswith('__'):
                continue
            check(type(entry) is dict and 'dtype' in entry,
                  f'malformed safetensors header entry: {path.name}:{name}')
            histogram[entry['dtype']] = histogram.get(entry['dtype'], 0) + 1
    return histogram


def verify_artifact(model_files, artifact_dir, expected_histogram):
    """Verify a candidate artifact against a job's pinned inventory.

    Every pinned file must exist with the pinned SHA-256 and size; the
    directory's safetensors set must equal the pinned set exactly (an unpinned
    weight file would be loaded unverified); and the stored dtype histogram
    recomputed from the real safetensors headers must equal the expected one.
    Raises ValueError on the first mismatch.
    """
    artifact_dir = Path(artifact_dir)
    check(artifact_dir.is_dir(), f'artifact_dir does not exist: {artifact_dir}')
    for name, pin in model_files.items():
        path = artifact_dir / name
        check(path.is_file(), f'checkpoint file missing: {name}')
        check(sha256_file(path) == pin['sha256'], f'checkpoint digest mismatch for {name}')
        if 'bytes' in pin:
            # Strict int parity with the Java worker's 64-bit size-pin comparison:
            # ``==`` alone would accept 12.0 or True for a size pin.
            check(type(pin['bytes']) is int,
                  f'checkpoint size pin must be an integer: {name}')
            check(path.stat().st_size == pin['bytes'], f'checkpoint size mismatch for {name}')
    pinned_st = {name for name in model_files if name.endswith('.safetensors')}
    present_st = {path.name for path in artifact_dir.glob('*.safetensors')}
    check(present_st == pinned_st,
          'artifact_dir safetensors set differs from the pinned set (extra='
          f'{sorted(present_st - pinned_st)}, missing={sorted(pinned_st - present_st)}); '
          'unpinned weight files would be loaded unverified')
    histogram = stored_dtype_histogram(artifact_dir)
    check(journal.canonical(histogram) == journal.canonical(expected_histogram),
          'recomputed stored dtype histogram differs from the planned expectation')
    return histogram


def require_reviewed_attestation(policy):
    """Refuse a draft attestation, making the approval step enforced, not convention.

    ``qualification.validate_policy`` only requires non-empty ``reviewed_by``
    and ``reason`` text, so the frozen validator alone would let a job be
    built for a draft policy. Approval is its own commit that rewrites both
    fields — changing the bytes and therefore the ``policy_sha256`` every
    capture binds — and until that commit is merged both fields carry their
    draft markers, which this guard rejects. The comparison strips
    surrounding whitespace and ignores case, so ``" Pending"``, ``"PENDING"``
    and ``" draft …"`` are refused like the exact markers. The capture workers
    call the same guard through ``check_job_matches_policy`` / their policy
    bindings, so a hand-written job cannot bypass the builder either.
    """
    check(not policy['reviewed_by'].strip().lower().startswith('pending'),
          'policy reviewed_by still carries the draft attestation; no job may be '
          'built until the approval commit replaces it')
    check(not policy['reason'].strip().lower().startswith('draft'),
          'policy reason still carries the draft marker; no job may be built '
          'until the approval commit rewrites it')


def build_job(case_name, precision, runtime, policy_path, artifact_dir, output_path,
              repo_root=None):
    """Build one native capture worker job from the pinned plan and the policy.

    Every planned value (case, revision, file inventory, expected histogram,
    vocab size, prompt and continuation ids, protocol/workload pins) is read
    from ``qualification.inputs()`` and the reviewed policy — never retyped.
    The policy must fully validate (``qualification.validate_policy``) and
    carry no draft attestation (``require_reviewed_attestation``), so a job
    cannot be built for an unreviewed or stale-bound policy, and the artifact
    directory must verify against the case's pinned inventory (the workers
    re-verify it at capture time), so a job can never be built for a missing,
    wrong or drifted checkpoint. The producer source is hashed as the blob
    committed at the policy's ``code_sha`` in ``repo_root``'s git history
    (``git_blob``), so the job pins the exact bytes the workers re-hash from
    their clean capture checkout regardless of this builder's own checkout.
    Raises ValueError on any inconsistency.
    """
    check(runtime in RUNTIMES, f'runtime must be one of {RUNTIMES}')
    root = Path(repo_root) if repo_root is not None else ROOT
    protocol, workloads, pins = qualification.inputs()
    policy_path = Path(policy_path)
    check(not policy_path.is_symlink(), f'policy must not be a symlink: {policy_path}')
    policy, policy_digest = qualification.read_source(policy_path)
    case = qualification.validate_policy(policy, protocol, workloads, pins)
    require_reviewed_attestation(policy)
    check(case['name'] == case_name,
          f'job case {case_name!r} differs from the policy case {case["name"]!r}')
    check(type(precision) is int and precision == policy['precision'],
          'job precision must be the integer the reviewed policy binds')
    context = qualification.context(case)
    # The producer pin is resolved before the artifact is verified: a repo
    # whose history lacks the bound code_sha is refused by name immediately,
    # instead of after hashing the multi-GB checkpoint.
    producer_rel = PRODUCER_SOURCES[runtime]
    producer_bytes = git_blob(root, policy['code_sha'], producer_rel)
    verify_artifact(case['files'], artifact_dir, case['expected_dtype_histogram'])
    return {
        'schema': JOB_SCHEMA,
        'runtime': runtime,
        'case': case['name'],
        'precision': policy['precision'],
        'policy_path': str(policy_path.resolve()),
        'policy_sha256': policy_digest,
        'code_sha': policy['code_sha'],
        'protocol_sha256': pins['protocol_sha256'],
        'workloads_sha256': pins['workloads_sha256'],
        'model_revision': case['revision'],
        'model_files': case['files'],
        'expected_dtype_histogram': case['expected_dtype_histogram'],
        'vocab_size': context['vocab_size'],
        'prompt_ids': context['prompt_ids'],
        'fixed_continuation_ids': context['fixed_continuation_ids'],
        'artifact_dir': str(Path(artifact_dir).resolve()),
        'output_path': str(Path(output_path).resolve()),
        'producer_source_path': producer_rel,
        'producer_source_sha256': journal.sha256(producer_bytes),
    }


def assemble_capture(runtime, case, policy, policy_digest, attestation, context,
                     prefill_row, fixed_step_rows, greedy_step_rows):
    """Assemble the capture document from the worker's evaluated rows.

    ``prefill_row`` is the single evaluated prefill projection, shared
    structurally by both sequences (the fixed and greedy captures' row 0 are
    the same list object, so they cannot differ). ``fixed_step_rows`` and
    ``greedy_step_rows`` are the 32 and 15 post-prefill rows in feed order.
    ``attestation`` carries the worker-verified producer attestations
    (``model_revision``, ``model_files``, ``stored_dtype_histogram``,
    ``runtime_version``, ``producer_source_sha256``, ``dirty``). ``greedy_tokens``
    is derived here with the verifier's first-maximum rule; every row must be
    a full, finite vocabulary row. Raises ValueError on any violation.
    """
    check(runtime in RUNTIMES, f'runtime must be one of {RUNTIMES}')
    vocab_size = context['vocab_size']
    fixed_rows = context['fixed_logit_rows']
    greedy_rows = context['greedy_logit_rows']
    check(len(fixed_step_rows) == fixed_rows - 1,
          f'fixed sequence must supply {fixed_rows - 1} post-prefill rows')
    check(len(greedy_step_rows) == greedy_rows - 1,
          f'greedy sequence must supply {greedy_rows - 1} post-prefill rows')
    for label, row in (('prefill', prefill_row), *
                       ((f'fixed[{index}]', row) for index, row in enumerate(fixed_step_rows)),
                       *((f'greedy[{index}]', row) for index, row in enumerate(greedy_step_rows))):
        check(type(row) is list and len(row) == vocab_size,
              f'{label}: full {vocab_size}-entry vocabulary row required')
        for value in row:
            check(journal.numeric(value), f'{label}: non-finite logit {value!r}')
    fixed_logits = [prefill_row, *fixed_step_rows]
    greedy_logits = [prefill_row, *greedy_step_rows]
    check(attestation['dirty'] is False, 'capture checkout must be clean')
    check(attestation['model_revision'] == case['revision'], 'capture model revision')
    check(journal.canonical(attestation['model_files']) == journal.canonical(case['files']),
          'capture model file inventory')
    check(journal.canonical(attestation['stored_dtype_histogram']) ==
          journal.canonical(case['expected_dtype_histogram']),
          'capture stored dtype inventory')
    journal.text(attestation['runtime_version'], 'capture runtime version')
    journal.digest_text(attestation['producer_source_sha256'])
    capture = {
        'schema': qualification.CAPTURE_SCHEMA,
        'runtime': runtime,
        'adapter': 'historical-controlled',
        'case': case['name'],
        'precision': policy['precision'],
        'code_sha': policy['code_sha'],
        'dirty': False,
        'protocol_sha256': policy['protocol_sha256'],
        'workloads_sha256': policy['workloads_sha256'],
        'policy_sha256': policy_digest,
        'model_revision': attestation['model_revision'],
        'model_files': attestation['model_files'],
        'stored_dtype_histogram': attestation['stored_dtype_histogram'],
        'runtime_version': attestation['runtime_version'],
        'producer_source_sha256': attestation['producer_source_sha256'],
        'compile_environment': {'present': False, 'value': None},
        'prompt_ids': context['prompt_ids'],
        'fixed_continuation_ids': context['fixed_continuation_ids'],
        'fixed_logits': fixed_logits,
        'greedy_tokens': [first_maximum(row) for row in greedy_logits],
        'greedy_logits': greedy_logits,
    }
    check(set(capture) == CAPTURE_FIELDS, 'capture field set')
    return capture


def write_job(job, output_path):
    """Serialize a job before creating its file; exclusive creation, no overwrite.

    The exclusive open sits outside the failure cleanup (the same rule as
    ``qualification.py``'s comparison output): a pre-existing target raises
    without being touched, while a write failure removes only this call's
    partial file, so a failed run cannot block a rerun to the same path.
    """
    output_path = Path(output_path)
    payload = json.dumps(job, indent=2, allow_nan=False) + '\n'
    stream = output_path.open('x', encoding='utf-8')
    try:
        with stream:
            stream.write(payload)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    job = commands.add_parser('job', help='build one native capture worker job')
    job.add_argument('--case', required=True)
    job.add_argument('--precision', type=int, required=True)
    job.add_argument('--runtime', required=True, choices=RUNTIMES)
    job.add_argument('--policy', type=Path, required=True)
    job.add_argument('--artifact-dir', type=Path, required=True)
    job.add_argument('--output', type=Path, required=True,
                     help='the new job file to write')
    job.add_argument('--capture-output', type=Path, required=True,
                     help='the new, exclusive capture output path bound into '
                          'the job (its output_path field); both workers '
                          'refuse an existing file there, so it must differ '
                          'from --output, which receives the job file itself')
    job.add_argument(
        '--repo-root', type=Path, default=None,
        help="git repository whose history must contain the policy's bound "
             "code_sha (default: this tool's own repository). The producer "
             "source is hashed as the blob committed at that commit, never "
             "from a working tree, so this checkout's own HEAD and state are "
             "irrelevant.")
    args = parser.parse_args()
    try:
        # Refuse every dead-on-arrival condition visible before build_job's
        # artifact verification (minutes of checkpoint hashing on real plans):
        # both workers re-check the same output conditions at capture time, so
        # these pre-checks exist to fail a mistaken invocation early, not to
        # add a boundary the workers do not already enforce. The job file and
        # the capture output are distinct paths: the job file necessarily
        # exists at --output by the time a worker reads it, and every worker
        # refuses an existing output_path. exists() follows symlinks, so a
        # dangling symlink would read as absent while its directory entry
        # exists - and the workers refuse the occupied path at link() time,
        # after a full capture - so is_symlink() is checked alongside it.
        # Two conditions stay invisible until after the write (a volume alias
        # of the job file, a capture path created concurrently); the
        # post-write check below handles both.
        check(not args.output.exists() and not args.output.is_symlink(),
              f'refusing to overwrite an existing job file: {args.output}')
        check(args.output.parent.is_dir(),
              f'job file parent directory missing: {args.output.parent}')
        check(args.capture_output.parent.is_dir(),
              f'output parent directory missing: {args.capture_output.parent}')
        check(not args.capture_output.exists() and not args.capture_output.is_symlink(),
              f'refusing to overwrite an existing capture: {args.capture_output}')
        # resolve() follows symlinks, so this catches path-spelling aliases
        # of the one path (symlinks themselves are already refused above). A
        # case- or Unicode-variant spelling of the job file is invisible to
        # that string comparison on an insensitive volume, so the capture
        # path is checked again after write_job below, when the job file
        # makes it observable.
        check(args.output.resolve() != args.capture_output.resolve(),
              '--output (the job file) and --capture-output (the capture the '
              'worker writes) must be different paths; both workers refuse an '
              'existing output_path')
        built = build_job(args.case, args.precision, args.runtime, args.policy,
                          args.artifact_dir, args.capture_output, repo_root=args.repo_root)
        write_job(built, args.output)
        # The is_symlink() mirrors the pre-checks: a symlink created at the
        # capture path during the build - including one pointing at a
        # missing file, which exists() alone reads as absent - occupies the
        # path the same way, and the workers would refuse it at link() time.
        if args.capture_output.exists() or args.capture_output.is_symlink():
            # The capture path is occupied now. Confirm why before naming
            # it: either it is an alias of the job file on this volume (a
            # case- or normalization-insensitive spelling the resolve()
            # comparison could not see), or another process created it
            # concurrently. The job is dead on arrival either way - every
            # worker refuses an existing output_path - so the job file is
            # removed in both cases, keeping it out of the evidence trail:
            # on an alias that removal is the capture path's own file,
            # leaving the volume as the pre-checks found it; on a concurrent
            # creation it removes only this builder's file and leaves the
            # other process's file untouched. samefile() follows symlinks, so
            # a dangling link - or a path that vanished in the window between
            # this check and the stat - raises; the cause is then
            # unconfirmable (the path may even be free again - refusing
            # anyway is the safer choice, and the workers re-check at capture
            # time), so the neutral refusal wording names both possibilities
            # and this builder's file is still removed: the removal promise
            # holds whatever the window did.
            try:
                alias = args.output.samefile(args.capture_output)
            except OSError:
                alias = False
            args.output.unlink(missing_ok=True)
            if alias:
                check(False, '--capture-output is an alias of the job file on this '
                      'volume (a case- or normalization-insensitive spelling); it '
                      'must name a different, new path: '
                      f'{args.capture_output}')
            check(False, '--capture-output changed during the build '
                  '(appeared concurrently, or could not be confirmed); the '
                  'job would be dead on arrival, so the job file was removed: '
                  f'{args.capture_output}')
        print(f'WROTE capture job {args.output} for case {built["case"]} '
              f'precision {built["precision"]} runtime {built["runtime"]}')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f'FAILED: {exc}\n')


if __name__ == '__main__':
    main()