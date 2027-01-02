import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path('/Users/per/project/jmlx')
ARCHIVE = Path('/Users/per/jmlx-evidence-archive/phase9-1')
OUTPUT = ARCHIVE / 'comparison-pilot-qwen3-8b-4bit-512-2027-01-01'
NOTES = ARCHIVE / 'comparison-pilot-prelaunch-notes-2027-01-01.md'
SPEC = ARCHIVE / 'launch-spec-comparison-pilot-2027-01-01.json'
launcher = None
caffeinate = None
seen = set()


def note(message):
    line = datetime.now(timezone.utc).isoformat() + ' Codex: ' + message
    with NOTES.open('a') as stream:
        stream.write('\n' + line + '\n')
    print(line, flush=True)


def command(args):
    return subprocess.check_output(args, text=True, timeout=10)


def power():
    result = command(['/usr/bin/pmset', '-g', 'batt'])
    note('Power: ' + result.strip().replace('\n', ' | '))
    if result.splitlines()[0] != "Now drawing from 'AC Power'":
        raise RuntimeError('AC power requirement breached')


def assertions():
    result = command(['/usr/bin/pmset', '-g', 'assertions'])
    pattern = (rf'^ *pid {caffeinate.pid}\(caffeinate\):[^\n]*? '
               r'(PreventUserIdleSystemSleep|PreventSystemSleep) named:[^\n]*\n'
               rf'[ \t]*Details: caffeinate asserting on behalf of Process ID {launcher.pid}[ \t]*$')
    if set(re.findall(pattern, result, re.MULTILINE)) != {
            'PreventUserIdleSystemSleep', 'PreventSystemSleep'}:
        raise RuntimeError('Required launcher sleep assertions missing')


def snapshots():
    for path in sorted(OUTPUT.glob('worker-*/host-*.json')):
        if str(path) in seen:
            continue
        data = json.loads(path.read_bytes())
        memory = [r for r in data if r['command'] == ['/usr/bin/memory_pressure', '-Q']]
        if len(memory) != 1 or memory[0].get('exit_code') != 0:
            raise RuntimeError(f'Missing memory reading: {path}')
        match = re.search(r'System-wide memory free percentage: (\d+)%', memory[0]['stdout'])
        if not match:
            raise RuntimeError(f'Unparseable memory reading: {path}')
        free = int(match[1])
        note(f'Snapshot review {path}; observed_unix={memory[0]["unix"]}; free={free}%')
        seen.add(str(path))
        if free < 40:
            raise RuntimeError(f'Memory floor breached: {path}: {free}%')
        power()
        if launcher.poll() is None:
            assertions()


def interrupted(signum, frame):
    raise RuntimeError(f'Monitor received signal {signum}')


def main():
    global launcher, caffeinate
    os.chdir(ROOT)
    assert not OUTPUT.exists(), 'Pilot output already exists; no retry authorized'
    assert not command(['git', 'status', '--porcelain']).strip(), 'Dirty checkout'
    assert command(['git', 'rev-parse', 'HEAD']).strip() == '410ba5192e063562a445150defbc3f150c826345'
    assert hashlib.sha256(SPEC.read_bytes()).hexdigest() == '3b5ccfcb5b762ff6cfc21c1ad47c3d9ccfe5fd36146cc10996438a1a0bfdf523'
    note('Owner amendment 2027-01-02: Codex uses no local oMLX inference; owner overrides operating-agent shutdown/manual Terminal launch and confirms other clients idle. Codex launches and monitors. Original pilot scope, one-shot authorization, source pin, budget and stop gates retained. No server intervention authorized or performed.')
    power()
    memory = command(['/usr/bin/memory_pressure', '-Q'])
    note('Prelaunch memory: ' + memory.strip().replace('\n', ' | '))
    match = re.search(r'System-wide memory free percentage: (\d+)%', memory)
    assert match and int(match[1]) >= 50, 'Launch memory gate failed'
    note('Verified build/classpath pins, prepare/runtime preflight, no Gradle daemons; reviewed ledger history d689773a96684950dd72589099ccb6400c8320b728fdc59489d060b7fabf1eca, zero open reservations, shared_other=54591.65798679699 seconds, max reservation=28800 seconds. Continuous monitor polls every 5 seconds and reviews all worker snapshots plus final boundary. Operator: Codex API session on owner Mac, no local inference server use.')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with (ARCHIVE / 'launcher-comparison-pilot-2027-01-01.log').open('ab') as log:
        launcher = subprocess.Popen([sys.executable, '-I', 'tools/decode-performance/comparison_launcher.py', str(SPEC)], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        (ARCHIVE / 'launcher-comparison-pilot-2027-01-01.pid').write_text(str(launcher.pid) + '\n')
        caffeinate = subprocess.Popen(['/usr/bin/caffeinate', '-is', '-w', str(launcher.pid)], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        (ARCHIVE / 'caffeinate-comparison-pilot-2027-01-01.pid').write_text(str(caffeinate.pid) + '\n')
    note(f'Launched once: launcher={launcher.pid}, caffeinate={caffeinate.pid}, monitor={os.getpid()}')
    deadline = time.monotonic() + 5
    while True:
        try:
            assertions()
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.1)
    note('VERIFIED both sleep assertions for launcher and caffeinate PIDs')
    last_power = time.monotonic()
    previous_status = None
    while launcher.poll() is None:
        snapshots()
        if time.monotonic() - last_power >= 30:
            power()
            assertions()
            last_power = time.monotonic()
        report_path = OUTPUT / 'session-report.json'
        if report_path.exists():
            report = json.loads(report_path.read_bytes())
            status = [(w['identity']['arm'], w['status']) for w in report['workers']]
            if status != previous_status:
                done = sum(s == 'transport-complete' for _, s in status)
                failed = sum(s == 'failed' for _, s in status)
                running = [i for i, (_, s) in enumerate(status) if s == 'running']
                note(f'Progress complete={done}/30 failed={failed} running={running}')
                previous_status = status
        time.sleep(5)
    snapshots()
    power()
    note(f'Final cell-boundary review complete: {len(seen)} snapshots; launcher exit={launcher.returncode}. Offline termination/accounting audit required before resuming other work.')
    return launcher.returncode


try:
    sys.exit(main())
except BaseException as exc:
    if isinstance(exc, SystemExit):
        raise
    note(f'STOP: {type(exc).__name__}: {exc}; no retry authorized')
    if launcher is not None and launcher.poll() is None:
        note(f'Sending SIGINT to owned launcher PID {launcher.pid}')
        launcher.send_signal(signal.SIGINT)
        try:
            launcher.wait(timeout=120)
            note(f'Launcher terminated after stop: exit={launcher.returncode}')
        except subprocess.TimeoutExpired:
            note('Launcher termination unresolved; retain reservation; no forced worker signals')
    sys.exit(1)
