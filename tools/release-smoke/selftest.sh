#!/usr/bin/env bash
# Regression tests for run.sh's argument parsing and candidate preflight. Everything runs in
# subshells against disposable fixtures (JMLX_SMOKE_TUPLE_FILE, JMLX_SMOKE_PRODUCER_VERSIONS).
# One test runs the real 8.4 candidate path against checkout versions with a failing override
# and a disposable JMLX_SMOKE_REPO_DIR. Producer versions and tuple files are never modified.
# A real offline Gradle fixture also exercises unresolved-dependency diagnostics.
# Run it with ./tools/release-smoke/selftest.sh; CI's Java job runs it as a step.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fail=0

# expect <description> <expected-status> <command...>
expect() {
  local desc="$1" want="$2" status=0
  shift 2
  "$@" >/dev/null 2>&1 || status=$?
  if [ "$status" -eq "$want" ]; then
    echo "ok: $desc"
  else
    echo "FAIL: $desc (got $status, want $want)"
    fail=1
  fi
}

tmp="$(mktemp -d)"
# The state marker lives outside $tmp (in the real, gitignored consumer build directory); the
# trap removes it too so an interrupted run leaves nothing behind.
trap 'rm -rf "$tmp"; rm -f "$here/build/e2e-preflight-state"' EXIT

# Source run.sh in a subshell and run a body against it. The body may export the test hooks first.
body() {
  bash -c "source '$here/run.sh'; smoke_paths; $1"
}

# --- parse_args: valid combinations ---
expect "mode only defaults to all" 0 body 'parse_args ci; [ "$MODE" = ci ] && [ "$PROFILE" = all ] && [ "$RECORD" = false ]'
expect "explicit all profile" 0 body 'parse_args candidate --profile all; [ "$MODE" = candidate ] && [ "$PROFILE" = all ]'
expect "pure profile" 0 body 'parse_args ci --profile pure-java; [ "$PROFILE" = pure-java ]'
expect "equals-form profile" 0 body 'parse_args central --profile=pure-java; [ "$MODE" = central ] && [ "$PROFILE" = pure-java ]'
expect "record on ci all" 0 body 'parse_args ci --record; [ "$RECORD" = true ]'
expect "explicit historical Central selection" 0 body 'parse_args central --profile pure-java --release 8.1; [ "$RELEASE" = 8.1 ]'
expect "release defaults to 8.4" 0 body 'parse_args candidate; [ "$RELEASE" = 8.4 ]'
expect "bundle mode requires all identity inputs" 2 body 'parse_args candidate --bundle bundle.zip'
expect "bundle mode rejects CI" 2 body 'parse_args ci --bundle bundle.zip --bundle-record record.json --bundle-record-sha256 abc'
expect "historical release rejects candidate" 2 body 'parse_args candidate --profile pure-java --release 8.1'
expect "historical release rejects full profile" 2 body 'parse_args central --release 8.1'
expect "unknown release" 2 body 'parse_args central --release 8.2'
expect "duplicate release" 2 body 'parse_args central --release 8.4 --release 8.4'

# --- parse_args: rejections ---
expect "missing mode" 2 body 'parse_args'
expect "unknown mode" 2 body 'parse_args bogus'
expect "duplicate mode" 2 body 'parse_args ci candidate'
expect "unknown profile" 2 body 'parse_args ci --profile bogus'
expect "profile without value" 2 body 'parse_args ci --profile'
expect "empty --profile value" 2 body 'parse_args ci --profile ""'
expect "empty --profile= value" 2 body 'parse_args ci --profile='
expect "empty --profile= then --profile pure-java" 2 body 'parse_args ci --profile= --profile pure-java'
expect "duplicate profile" 2 body 'parse_args ci --profile all --profile pure-java'
expect "unexpected trailing argument" 2 body 'parse_args ci extra'
expect "duplicate record" 2 body 'parse_args ci --record --record'
expect "record on candidate" 2 body 'parse_args candidate --record'
expect "record on central" 2 body 'parse_args central --record'
expect "record on pure profile" 2 body 'parse_args ci --profile pure-java --record'

# --- preflight_candidate: pure profile ---
tuple="$tmp/released.properties"
producers="$tmp/producers"
producers_release="$tmp/producers-release"
printf 'jmlxJinjaVersion=0.6.0\njmlxTokenizerVersion=0.1.0\njmlxVisionVersion=0.1.0\n' > "$tuple"
printf 'jmlx-jinja=0.6.0-SNAPSHOT\njmlx-tokenizer=0.1.0-SNAPSHOT\njmlx-vision=0.1.0-SNAPSHOT\n' > "$producers"
printf 'jmlx-jinja=0.6.0\njmlx-tokenizer=0.1.0\njmlx-vision=0.1.0\n' > "$producers_release"

expect "pure preflight passes (release producers match the tuple)" 0 body \
  "export JMLX_SMOKE_TUPLE_FILE='$tuple' JMLX_SMOKE_PRODUCER_VERSIONS='$producers_release'; MODE=candidate PROFILE=pure-java RECORD=false; preflight_candidate"
expect "pure preflight passes with a repeating override" 0 body \
  "export JMLX_SMOKE_TUPLE_FILE='$tuple' JMLX_SMOKE_PRODUCER_VERSIONS='$producers_release' JMLX_JINJA_VERSION=0.6.0; MODE=candidate PROFILE=pure-java RECORD=false; preflight_candidate"
expect "pure preflight rejects snapshot producers" 2 body \
  "export JMLX_SMOKE_TUPLE_FILE='$tuple' JMLX_SMOKE_PRODUCER_VERSIONS='$producers'; MODE=candidate PROFILE=pure-java RECORD=false; preflight_candidate"
expect "pure preflight rejects a missing tuple file" 2 body \
  "export JMLX_SMOKE_TUPLE_FILE='$tmp/absent.properties' JMLX_SMOKE_PRODUCER_VERSIONS='$producers'; MODE=candidate PROFILE=pure-java RECORD=false; preflight_candidate"
expect "pure preflight rejects a missing tuple entry" 2 body \
  "printf 'jmlxJinjaVersion=0.6.0\njmlxTokenizerVersion=0.1.0\n' > '$tmp/missing-entry.properties'; export JMLX_SMOKE_TUPLE_FILE='$tmp/missing-entry.properties' JMLX_SMOKE_PRODUCER_VERSIONS='$producers'; MODE=candidate PROFILE=pure-java RECORD=false; preflight_candidate"
expect "pure preflight rejects a snapshot tuple entry" 2 body \
  "printf 'jmlxJinjaVersion=0.6.0-SNAPSHOT\njmlxTokenizerVersion=0.1.0\njmlxVisionVersion=0.1.0\n' > '$tmp/snapshot-tuple.properties'; export JMLX_SMOKE_TUPLE_FILE='$tmp/snapshot-tuple.properties' JMLX_SMOKE_PRODUCER_VERSIONS='$producers'; MODE=candidate PROFILE=pure-java RECORD=false; preflight_candidate"
expect "pure preflight rejects a mismatched producer" 2 body \
  "printf 'jmlx-jinja=0.7.0\njmlx-tokenizer=0.1.0\njmlx-vision=0.1.0\n' > '$tmp/mismatched.properties'; export JMLX_SMOKE_TUPLE_FILE='$tuple' JMLX_SMOKE_PRODUCER_VERSIONS='$tmp/mismatched.properties'; MODE=candidate PROFILE=pure-java RECORD=false; preflight_candidate"
expect "pure preflight rejects a non-repeating override" 2 body \
  "export JMLX_SMOKE_TUPLE_FILE='$tuple' JMLX_SMOKE_PRODUCER_VERSIONS='$producers_release' JMLX_JINJA_VERSION=0.0.0-selftest-never-valid; MODE=candidate PROFILE=pure-java RECORD=false; preflight_candidate"
expect "pure preflight rejects a whitespace tuple value" 2 body \
  "printf 'jmlxJinjaVersion=0.6.0 \njmlxTokenizerVersion=0.1.0\njmlxVisionVersion=0.1.0\n' > '$tmp/whitespace-tuple.properties'; export JMLX_SMOKE_TUPLE_FILE='$tmp/whitespace-tuple.properties' JMLX_SMOKE_PRODUCER_VERSIONS='$producers_release'; MODE=candidate PROFILE=pure-java RECORD=false; preflight_candidate"
expect "pure preflight rejects a CRLF tuple file" 2 body \
  "printf 'jmlxJinjaVersion=0.6.0\r\njmlxTokenizerVersion=0.1.0\r\njmlxVisionVersion=0.1.0\r\n' > '$tmp/crlf-tuple.properties'; export JMLX_SMOKE_TUPLE_FILE='$tmp/crlf-tuple.properties' JMLX_SMOKE_PRODUCER_VERSIONS='$producers_release'; MODE=candidate PROFILE=pure-java RECORD=false; preflight_candidate"

# --- preflight_candidate: legacy all-profile function, with isolated released defaults ---
all_producers="$tmp/all-producers"
# Isolate this legacy function's consumer defaults from the next development versions.
# Real 8.4 candidate mode uses release_inputs.py and the frozen manifest directly.
all_smoke="$tmp/all-smoke"
PYTHONDONTWRITEBYTECODE=1 python3 - "$here/released-8.4.json" "$all_smoke" "$all_producers" <<'PYTHON'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent.parent / "release-all"))
from release_inputs import MODULE_KEYS, manifest
entries = manifest(Path(sys.argv[1]))
fixture = Path(sys.argv[2])
fixture.mkdir()
(fixture / "gradle.properties").write_text("".join(
    f"{MODULE_KEYS[name]}={entry['version']}\n" for name, entry in entries.items()))
Path(sys.argv[3]).write_text("".join(
    f"{name}={entry['version']}\n" for name, entry in entries.items()))
PYTHON
all_core="$(sed -n 's/^jmlxCoreVersion=//p' "$all_smoke/gradle.properties")"
all_spring="$(sed -n 's/^jmlxSpringAiVersion=//p' "$all_smoke/gradle.properties")"
all_langchain="$(sed -n 's/^jmlxLangchain4jVersion=//p' "$all_smoke/gradle.properties")"

expect "all preflight passes (release producers match isolated released defaults)" 0 body \
  "SMOKE_DIR='$all_smoke'; export JMLX_SMOKE_PRODUCER_VERSIONS='$all_producers'; MODE=candidate PROFILE=all RECORD=false; preflight_candidate"
expect "all preflight passes with a matching override" 0 body \
  "SMOKE_DIR='$all_smoke'; export JMLX_SMOKE_PRODUCER_VERSIONS='$all_producers' JMLX_CORE_VERSION=$all_core; MODE=candidate PROFILE=all RECORD=false; preflight_candidate"
expect "all preflight rejects a snapshot producer" 2 body \
  "SMOKE_DIR='$all_smoke'; sed 's/^jmlx-jinja=.*/jmlx-jinja=0.0.0-SNAPSHOT/' '$all_producers' > '$tmp/all-snapshot.properties'; export JMLX_SMOKE_PRODUCER_VERSIONS='$tmp/all-snapshot.properties'; MODE=candidate PROFILE=all RECORD=false; preflight_candidate"
expect "all preflight rejects an override that moves the expectation" 2 body \
  "SMOKE_DIR='$all_smoke'; export JMLX_SMOKE_PRODUCER_VERSIONS='$all_producers' JMLX_CORE_VERSION=0.4.0; MODE=candidate PROFILE=all RECORD=false; preflight_candidate"

expect "all preflight accepts matching adapter overrides" 0 body \
  "SMOKE_DIR='$all_smoke'; export JMLX_SMOKE_PRODUCER_VERSIONS='$all_producers' JMLX_SPRING_AI_VERSION=$all_spring JMLX_LANGCHAIN4J_VERSION=$all_langchain; MODE=candidate PROFILE=all RECORD=false; preflight_candidate"
expect "all preflight rejects an adapter override that moves the expectation" 2 body \
  "SMOKE_DIR='$all_smoke'; export JMLX_SMOKE_PRODUCER_VERSIONS='$all_producers' JMLX_SPRING_AI_VERSION=0.2.0; MODE=candidate PROFILE=all RECORD=false; preflight_candidate"
expect "all preflight rejects a missing adapter producer" 2 body \
  "SMOKE_DIR='$all_smoke'; sed '/^jmlx-langchain4j=/d' '$all_producers' > '$tmp/no-adapter.properties'; export JMLX_SMOKE_PRODUCER_VERSIONS='$tmp/no-adapter.properties'; MODE=candidate PROFILE=all RECORD=false; preflight_candidate"

# --- a failing preflight is side-effect-free: main runs the preflight immediately after argument
# parsing, so a failing candidate run must exit 2 before the smoke repository or the consumer's
# project state is touched. Runs the real run.sh, not the function: the property under test is
# main's ordering, not the function. The 8.4 preflight reads the actual build.gradle files, so
# a release-ready tree would pass version validation; the JMLX_JINJA_VERSION override forces
# failure when producer versions match the manifest. After a development bump, the producer
# mismatch fails first instead. stderr must carry either preflight message: other early paths
# (e.g. a missing wrapper distribution) also exit 2, so status alone would pass a preflight
# that never ran. The state marker lives in this
# checkout's real consumer build directory (gitignored), created and removed by the test. ---
repo="$tmp/repo"
state_marker="$here/build/e2e-preflight-state"
mkdir -p "$repo"
touch "$repo/marker"
mkdir -p "$here/build"
touch "$state_marker"
err="$tmp/e2e.err"
status=0
JMLX_SMOKE_REPO_DIR="$repo" \
  JMLX_JINJA_VERSION=0.0.0-selftest-never-valid \
  bash "$here/run.sh" candidate --profile pure-java >/dev/null 2>"$err" || status=$?
if [ "$status" -eq 2 ] && [ -f "$repo/marker" ] && [ -f "$state_marker" ] \
  && grep -Eq "JMLX_JINJA_VERSION must repeat manifest version|producer jmlx-jinja version .* != manifest" "$err"; then
  echo "ok: failing preflight exits 2 with its own message before touching the repository or consumer state"
else
  echo "FAIL: preflight ran with side effects or the wrong exit (status $status; repo marker $([ -f "$repo/marker" ] && echo present || echo gone); state marker $([ -f "$state_marker" ] && echo present || echo gone); stderr: $(head -1 "$err"))"
  fail=1
fi
rm -f "$state_marker"

# --- task input isolation: the verification tasks declare mode, profile, versions, tuple and repo ---
for needle in "inputs.property('mode'" "inputs.property('profile'" "inputs.property('versions'" \
  "inputs.property('repo'" "inputs.file(tupleFile)"; do
  if grep -qF "$needle" "$here/smoke-conventions.gradle"; then
    echo "ok: verification task inputs declare $needle"
  else
    echo "FAIL: smoke-conventions.gradle does not declare $needle"
    fail=1
  fi
done

# Exercise the real traversal without repositories, producer builds or external dependencies.
# Isolate Gradle user state so local init scripts/credentials cannot affect the fixture.
fixture="$tmp/unresolved-dependency"
mkdir -p "$fixture"
printf "rootProject.name = 'smoke-resolution-fixture'\n" > "$fixture/settings.gradle"
cp "$here/tests/unresolved-dependency.gradle" "$fixture/build.gradle"
if "$here/../../gradlew" -p "$fixture" --offline --no-daemon --no-configuration-cache \
    --no-build-cache --gradle-user-home "$tmp/gradle-home" \
    "-PsmokeConventions=$here/smoke-conventions.gradle" verifyUnresolvedDependency \
    >"$tmp/unresolved-dependency.log" 2>&1; then
  echo "ok: unresolved dependency reports concise diagnostics and preserves the resolver cause"
else
  echo "FAIL: unresolved dependency diagnostics"
  cat "$tmp/unresolved-dependency.log"
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  echo "selftest FAILED" >&2
  exit 1
fi
echo "selftest passed"
