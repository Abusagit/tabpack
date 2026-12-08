#!/usr/bin/env python3
"""One FIFO for all experimental worktrees; every GPU command uses this entry."""

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STATE = ROOT / 'artifacts/gpu-queue'
SHARED = (
    'gpu_run.py',
    'gpu_queue_worker.py',
    'hypothesis_entry.py',
    'hypothesis_suite.py',
)
GPU_UUID = 'GPU-fe2d8dfd-06f2-a5c4-a7fd-4a5f23947005'


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def connect(state):
    state.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(state / 'queue.sqlite', timeout=30)
    db.execute(
        'CREATE TABLE IF NOT EXISTS jobs '
        '(id INTEGER PRIMARY KEY, label TEXT, pid INTEGER, worktree TEXT, '
        'command TEXT, status TEXT, submitted REAL, started REAL, ended REAL, '
        'exit_code INTEGER)'
    )
    return db


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state', type=Path, default=STATE)
    sub = p.add_subparsers(dest='action', required=True)
    sub.add_parser('status')
    run = sub.add_parser('run')
    run.add_argument('--worktree', type=Path, required=True)
    run.add_argument('--label', required=True)
    run.add_argument(
        '--target-profile',
        type=Path,
        help='Explicit fixed hardware profile for a new matched series',
    )
    run.add_argument('--local-test', action='store_true', help=argparse.SUPPRESS)
    run.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    db = connect(a.state)
    if a.action == 'status':
        for row in db.execute(
            'SELECT id,label,status,pid,exit_code FROM jobs ORDER BY id'
        ):
            print(json.dumps(row))
        return 0
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command:
        p.error('supply Python arguments after --')
    wt = a.worktree.resolve()
    with db:
        ticket = db.execute(
            'INSERT INTO jobs(label,pid,worktree,command,status,submitted) '
            'VALUES(?,?,?,?,?,?)',
            (
                a.label,
                os.getpid(),
                str(wt),
                json.dumps(command),
                'waiting',
                time.time(),
            ),
        ).lastrowid
    print(f'[queue] ticket={ticket} label={a.label} waiting', flush=True)
    proc = None
    code = 130
    try:
        while True:
            db.execute('BEGIN IMMEDIATE')
            for jid, pid in db.execute(
                "SELECT id,pid FROM jobs WHERE status IN ('waiting','running')"
            ):
                if not alive(pid):
                    db.execute(
                        "UPDATE jobs SET status='lost',ended=? WHERE id=?",
                        (time.time(), jid),
                    )
            first = db.execute(
                "SELECT id FROM jobs WHERE status IN ('waiting','running') "
                'ORDER BY id LIMIT 1'
            ).fetchone()
            acquired = first and first[0] == ticket
            if acquired:
                db.execute(
                    "UPDATE jobs SET status='running',started=? WHERE id=?",
                    (time.time(), ticket),
                )
            db.commit()
            if acquired:
                break
            time.sleep(2)
        print(
            f'[queue] ticket={ticket} running (server GPU lock is also mandatory)',
            flush=True,
        )
        if a.local_test:
            full = [sys.executable, *command]
        else:
            target = {
                'host': 'ysda_imladris',
                'gpu_index': '2',
                'gpu_uuid': GPU_UUID,
                'remote_python': '~/tabpack-envs/torch214/bin/python',
                'torch_version': '2.14.0+cu126',
            }
            if a.target_profile:
                target.update(json.loads(a.target_profile.read_text()))
            scripts = wt / 'dev/veleboks/scripts'
            scripts.mkdir(parents=True, exist_ok=True)
            for name in SHARED:
                source = ROOT / 'dev/veleboks/scripts' / name
                if source.resolve() != (scripts / name).resolve():
                    shutil.copy2(source, scripts / name)
            canonical = (
                ROOT
                / 'dev/veleboks/configs'
                / 'homecredit-default-diverse-embeddings-grouped.json'
            )
            dest = (
                wt
                / 'dev/veleboks/configs'
                / 'homecredit-default-diverse-embeddings-grouped.json'
            )
            if canonical.resolve() != dest.resolve():
                shutil.copy2(canonical, dest)
            full = [
                sys.executable,
                str(wt / 'dev/veleboks/scripts/gpu_run.py'),
                '--host',
                target['host'],
                '--gpu',
                str(target['gpu_index']),
                '--remote-python',
                target['remote_python'],
                '--detached',
                '--',
                'dev/veleboks/scripts/gpu_queue_worker.py',
                '--gpu-uuid',
                target['gpu_uuid'],
                '--torch-version',
                target['torch_version'],
                '--idle-timeout',
                str(target.get('idle_timeout', 900)),
                '--',
                *command,
            ]
        proc = subprocess.Popen(full, cwd=wt, start_new_session=True)
        code = proc.wait()
    except KeyboardInterrupt:
        if proc and proc.poll() is None:
            import signal

            os.killpg(proc.pid, signal.SIGINT)
            proc.wait()
    finally:
        with db:
            db.execute(
                'UPDATE jobs SET status=?,ended=?,exit_code=? WHERE id=?',
                ('done' if code == 0 else 'failed', time.time(), code, ticket),
            )
        print(f'[queue] ticket={ticket} exit={code}', flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
