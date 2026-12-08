#!/usr/bin/env python3
"""Read-only local health snapshot. Run manually on the machine hosting the job.

No Torch imports, remote access, inference, process control, or automatic retries.
Exit 0: no detected issue; 1: investigate; 2: no worker status evidence.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import socket
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.protocols.evaluation_progress import process_identity


def read_optional(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def inspect_worker(directory, *, now, stale_seconds, progress_seconds):
    status = read_optional(directory / 'status.json')
    beat = read_optional(directory / 'heartbeat.json')
    if not status or 'process_start' not in status:
        return None
    result = dict(directory=str(directory), status=status.get('status'),
        stage=status.get('active_stage', status.get('stage')), pid=status.get('pid'), host=status.get('host'),
        completed=status.get('completed', 0), total=status.get('total'),
        eta_seconds=status.get('eta_seconds'), elapsed_seconds=now - status.get('started_unix', now),
        warnings=status.get('warnings', 0), errors=status.get('errors', 0),
        progress_log=str(directory / 'progress.log'), findings=[])
    problems = result['findings']
    timestamp = (beat or {}).get('time_unix', status.get('time_unix', now))
    result['heartbeat_age_seconds'] = now - timestamp
    result['progress_age_seconds'] = now - status.get('last_progress_unix', now)
    exit_record = read_optional(directory / 'exit.json')
    result['returncode'] = exit_record.get('returncode') if exit_record else None
    result['validation_present'] = (directory / 'validated.json').is_file()
    gate = read_optional(directory / 'report.json')
    result['gate_status'] = gate.get('status') if gate else None
    if result['status'] == 'failed' or result['errors'] or result['returncode'] not in (None, 0):
        problems.append('ERROR_RECORDED: inspect progress.log, run.log and exit/report files')
    if result['status'] == 'running':
        if beat is None:
            problems.append('HEARTBEAT_UNAVAILABLE: missing or unreadable liveness evidence')
        if result['host'] != socket.gethostname():
            result['process'] = 'unknown: snapshot belongs to another host'
            problems.append('FOREIGN_HOST: run this command on the worker host for liveness evidence')
        else:
            identity = process_identity(result['pid'])
            result['process'] = 'alive' if identity is not None and identity == status['process_start'] else 'missing_or_reused'
            if result['process'] != 'alive':
                problems.append('PROCESS_MISSING: may have exited, been killed, or reused its PID')
        if result['heartbeat_age_seconds'] > stale_seconds:
            problems.append('STALE_HEARTBEAT: investigate; does not prove a hang')
        if result['progress_age_seconds'] > progress_seconds:
            problems.append('NO_RECENT_STAGE_PROGRESS: compare stage/elapsed time with input size and process/GPU activity')
        if min(result['heartbeat_age_seconds'], result['progress_age_seconds']) < -5:
            problems.append('CLOCK_MISMATCH: timestamps are ahead of this snapshot clock')
    if result['warnings']:
        problems.append('WARNINGS_RECORDED: review messages; warnings need not imply failure')
    return result


def snapshot(root, *, stale_seconds=90., progress_seconds=300., now=None):
    if any(not math.isfinite(value) or value <= 0 for value in (stale_seconds, progress_seconds)):
        raise ValueError('Health thresholds must be positive and finite')
    now = time.time() if now is None else now
    paths = sorted(root.rglob('status.json')) if root.is_dir() else []
    rows, unreadable = [], []
    for path in paths:
        row = inspect_worker(path.parent, now=now, stale_seconds=stale_seconds, progress_seconds=progress_seconds)
        if row:
            rows.append(row)
        elif read_optional(path) is None:
            unreadable.append(str(path))
    # Worker startup/import failures can predate the first progress record.
    known = {row['directory'] for row in rows}
    for path in sorted(root.rglob('exit.json')) if root.is_dir() else []:
        record = read_optional(path)
        if str(path.parent) not in known and record and record.get('returncode') not in (None, 0):
            rows.append(dict(directory=str(path.parent), status='failed', stage='before_progress_available',
                returncode=record['returncode'], findings=['ERROR_RECORDED: inspect run.log'],
                progress_log=str(path.parent / 'run.log')))
    issues = bool(unreadable) or any(row['findings'] for row in rows)
    return dict(snapshot_utc=dt.datetime.fromtimestamp(now, dt.timezone.utc).isoformat(),
        root=str(root), workers=rows, unreadable_status=unreadable,
        assessment='no_worker_status' if not rows else 'investigate' if issues else 'no_detected_issue',
        limitation='Liveness/progress snapshot only; does not certify numerical correctness or successful benchmark completion.',
        next_action='Inspect flagged log paths and share this snapshot plus relevant log tail; do not automatically restart or terminate jobs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Current attempt, matrix output, or experiment outputs directory')
    parser.add_argument('--json', action='store_true', help='Print compact shareable JSON to stdout')
    parser.add_argument('--save', type=Path, help='Save a small JSON snapshot; does not modify worker files')
    parser.add_argument('--stale-seconds', type=float, default=90.)
    parser.add_argument('--progress-seconds', type=float, default=300.)
    args = parser.parse_args()
    report = snapshot(args.output, stale_seconds=args.stale_seconds, progress_seconds=args.progress_seconds)
    if args.save:
        if args.save.name in ('status.json', 'heartbeat.json', 'report.json', 'exit.json', 'validated.json', 'COMPLETE.json'):
            parser.error('--save must not overwrite a worker evidence filename')
        with args.save.open('x') as stream:
            stream.write(json.dumps(report, indent=2) + '\n')
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{report['snapshot_utc']} {report['assessment']}")
        for row in report['workers']:
            print(f"{row['status']} {row.get('completed', '?')}/{row.get('total', '?')} stage={row['stage']} "
                  f"heartbeat_age={row.get('heartbeat_age_seconds', 0):.0f}s {row['directory']}")
            for finding in row['findings']:
                print(f'  {finding}')
        print(report['limitation'])
    return 2 if not report['workers'] else 1 if report['assessment'] == 'investigate' else 0


if __name__ == '__main__':
    raise SystemExit(main())
