"""Replay the staged decisions from bounded numeric payloads, including interrupted attempts."""
from pathlib import Path
import re

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.protocols.video_fastv_contract import require_environment
from experiments.video_inference_optimization.adaptive_audit import identity, inventory, numeric, positive
from . import study
from .report import render

audit = p.audit


def validate(state, records):
    require(set(state) == {'plan', 'run', 'device', 'exit', 'decision', 'failure', 'files'}
            and state['plan'] == study.plan(state['plan']['calibration']), 'Invalid plan or source drift')
    run, device, status = state['run'], state['device'], state['exit']
    require(set(run) == {'gpu', 'minutes', 'checkouts'} and run['gpu'] >= 0 and 1 <= run['minutes'] <= 90
            and set(run['checkouts']) == {'GRACE', 'LLMC', 'Distillation'}
            and all(set(c) == {'source_commit', 'dirty'} and type(c['dirty']) is bool
                    and re.fullmatch('[a-f0-9]{40}', c['source_commit']) for c in run['checkouts'].values()),
            'Invalid checkout or budget')
    require(set(status) == {'elapsed', 'host_peak', 'device_peak_sampled', 'compute_samples', 'status'}
            and positive(status['elapsed']) and numeric(status[k] for k in
            ('host_peak', 'device_peak_sampled', 'compute_samples'))
            and (status['status'] is None or type(status['status']) is int), 'Exit telemetry drift')
    require(not records or device, 'Missing device')
    if device:
        expected = p.read(p.SMOKE/'gate.json')['environment']
        require_environment(device['environment'], expected)
        ids = device['identities']
        require(set(device) == {'limit', 'total', 'gpu_uuid_hash', 'identities', 'environment', 'packages'}
                and set(ids) == {'preflight', 'videos', 'policy', 'bf16', 'w8', 'gate'}
                and all(identity(v) for v in ids.values()) and identity(device['gpu_uuid_hash'])
                and all(ids[k] == v for k, v in state['plan']['controls'].items() if k != 'preflight')
                and 0 < device['limit'] == min(int(.9*device['total']), 36*t.GIB)
                and device['environment'] == expected
                and device['packages'] == p.read(p.SMOKE/'protocol.json')['environment']['packages'],
                'Runtime or identity mismatch')
    failure = state['failure']
    result = study.replay(records, state['plan'], device['limit'] if device else 0, failure is not None)
    if failure is not None:
        require(failure in {'timeout', 'interrupted', 'worker', 'supervisor'} and state['decision'] is None,
                'Invalid incomplete receipt')
    else:
        require(status['status'] == 0 and status['compute_samples'] > 0 and result == state['decision']
                and status['host_peak'] <= 48*t.GIB and status['device_peak_sampled'] < .9*device['total'],
                'Invalid completion or decision')


def payloads(root, private):
    require(not root.is_symlink(), 'Symlink root')
    path = audit.safe(root, 'result.json' if private else 'manifest.json')
    size = path.stat().st_size
    require(size <= audit.MAX_FILE, 'Oversized manifest')
    state = p.read(path)
    files = state['files']
    require(len(files) <= 20 and set(files) == {f'stage-{i:02}.json' for i in range(len(files))},
            'Noncontiguous inventory')
    if not private:
        require({x.name for x in root.iterdir()} == {'manifest.json', 'summary.md', *files}, 'Unexpected files')
    records = []
    for name in sorted(files):
        path = audit.safe(root, name)
        size += path.stat().st_size
        require(size <= audit.MAX_TOTAL and path.stat().st_size <= audit.MAX_FILE
                and inventory(path) == files[name], 'Size or hash mismatch')
        records.append(p.read(path))
    validate(state, records)
    if not private:
        report = audit.safe(root, 'summary.md')
        require(report.stat().st_size <= audit.MAX_FILE and size + report.stat().st_size <= audit.MAX_TOTAL
                and report.read_bytes() == render(state, records).encode(), 'Report drift')
    return state, records


def verify(folder):
    state, records = payloads(folder, False)
    print('Verified', len(records), 'stages', state['decision'] or state['failure'], flush=True)
    return state


def export(root):
    state, records = payloads(root, True)
    folder = audit.safe(p.ROOT, Path('reports/native_ptq') / audit.default_bundle_name(root))
    folder.mkdir(parents=True, exist_ok=False)
    for name, record in zip(sorted(state['files']), records, strict=True):
        t.write(folder/name, record)
    t.write(folder/'manifest.json', state)
    with (folder/'summary.md').open('xb') as stream:
        stream.write(render(state, records).encode())
    verify(folder)
    print('Review bundle', folder, flush=True)
    return folder
