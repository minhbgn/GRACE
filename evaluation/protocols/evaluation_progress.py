"""Readable worker progress and CPU-only liveness; never a correctness verdict."""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
from pathlib import Path
import socket
import threading
import time
import traceback
import warnings


def process_identity(pid):
    """Linux process start ticks distinguish a live worker from PID reuse."""
    try:
        return (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def atomic_json(path, payload):
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    temporary.write_text(json.dumps(payload, default=str) + '\n')
    temporary.replace(path)


class ProgressLog:
    def __init__(self, directory, *, total=None, interval=None, **context):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.interval = float(interval if interval is not None else os.environ.get('GRACE_HEARTBEAT_SECONDS', '30'))
        if not math.isfinite(self.interval) or self.interval <= 0:
            raise ValueError('Heartbeat interval must be positive and finite')
        self.context = context
        self.started = time.time()
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.thread = None
        self.state = dict(status='running', stage='initializing', pid=os.getpid(),
            process_start=process_identity(os.getpid()), host=socket.gethostname(),
            started_unix=self.started, last_progress_unix=self.started,
            completed=0, total=total, warnings=0, errors=0, processing_seconds=0.)

    def event(self, stage, *, level='INFO', **details):
        with self.lock:
            now = time.time()
            if level == 'WARNING':
                self.state['warnings'] += 1
            if level in ('ERROR', 'CRITICAL'):
                self.state['errors'] += 1
            if stage != 'heartbeat' and level == 'INFO':
                self.state['last_progress_unix'] = now
                self.state['stage'] = stage
            if 'total' in details:
                self.state['total'] = details['total']
            if 'completed' in details:
                self.state['completed'] = details['completed']
                self.state['processing_seconds'] += details.get('request_seconds', 0.)
            record = dict(self.context, **self.state)
            record.update(details, stage=stage, level=level, time_unix=now,
                active_stage=self.state['stage'],
                time_utc=dt.datetime.fromtimestamp(now, dt.timezone.utc).isoformat(),
                elapsed_seconds=now - self.started)
            completed, total = self.state['completed'], self.state['total']
            if completed and total is not None:
                record['eta_seconds'] = max(0, total - completed) * self.state['processing_seconds'] / completed
            line = f"{record['time_utc']} {level} pid={record['pid']} {stage}"
            line += f" completed={completed}/{total if total is not None else '?'}"
            line += f" warnings={self.state['warnings']} errors={self.state['errors']}"
            if stage == 'heartbeat':
                line += f" active_stage={self.state['stage']} (alive; progress not guaranteed)"
            for key in ('index', 'repeat', 'modules_done', 'modules_total', 'generated_tokens',
                        'input_visual_tokens', 'request_seconds', 'eta_seconds', 'message'):
                if key in record:
                    line += f' {key}={record[key]}'
            with (self.directory / 'progress.log').open('a') as stream:
                stream.write(line + '\n')
                if details.get('traceback'):
                    stream.write(details['traceback'] + '\n')
                stream.flush()
            with (self.directory / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(record, default=str) + '\n'); stream.flush()
            atomic_json(self.directory / ('heartbeat.json' if stage == 'heartbeat' else 'status.json'), record)
            print(line, flush=True)

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            self.event('heartbeat')

    def __enter__(self):
        self.event('worker_start')
        self.event('heartbeat')
        owner = self
        class LibraryHandler(logging.Handler):
            def emit(self, record):
                details = dict(message=record.getMessage(), logger=record.name)
                if record.exc_info:
                    details['traceback'] = ''.join(traceback.format_exception(*record.exc_info))
                owner.event('library_log', level=record.levelname, **details)
        self.handler = LibraryHandler(level=logging.WARNING)
        logging.getLogger().addHandler(self.handler)
        self.previous_warning = warnings.showwarning
        def showwarning(message, category, filename, lineno, file=None, line=None):
            self.event('python_warning', level='WARNING',
                message=f'{category.__name__}: {message} ({filename}:{lineno})')
        warnings.showwarning = showwarning
        self.thread = threading.Thread(target=self._heartbeat, daemon=True, name='evaluation-heartbeat')
        self.thread.start()
        return self

    def __exit__(self, kind, error, tb):
        self.stop.set()
        self.thread.join(timeout=5)
        warnings.showwarning = self.previous_warning
        logging.getLogger().removeHandler(self.handler)
        with self.lock:
            self.state['status'] = 'failed' if error is not None else 'completed'
            if error is not None:
                self.event('worker_failed', level='ERROR', message=f'{kind.__name__}: {error}',
                    traceback=''.join(traceback.format_exception(kind, error, tb)))
            else:
                self.event('worker_complete')
        return False
