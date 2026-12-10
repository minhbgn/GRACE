#!/usr/bin/env python3
"""Reviewed continuation: retain completed evidence, evaluate pending cells once."""
from contextlib import ExitStack
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import socket
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.paths import GRACE_ROOT as ROOT
from evaluation.audits import export_run_audit as audit
from evaluation.protocols import pilot_continuation as continuation
from evaluation.protocols.image_pilot import identity

DEFAULT = ROOT / 'experiments/qat_w8a16_fastv_576_seed42/pilot_followup.json'


def read(path):
    return json.loads(Path(path).read_text())


def original_gate(folder, expected, override=None):
    if override is not None:
        return Path(override)
    try:
        return audit.find_gate(folder, expected)
    except ValueError:
        candidate = os.environ.get('W8_GATE')
        if candidate and Path(candidate).is_file() and audit.sha(Path(candidate)) == expected:
            return Path(candidate)
        raise


def source_plan(spec, source, *, verify=True):
    protocol, comparison, reused, pending = continuation.inspect_source(source, ROOT, verify_artifacts=verify)
    if (identity(protocol) != spec['source_protocol_identity'] or
            identity(comparison) != spec['source_comparison_identity']):
        raise ValueError('Source differs from the returned, reviewed evidence')
    if len(reused) != spec['reviewed_complete_cells'] or len(pending) != spec['pending_cells']:
        raise ValueError('Reviewed completed/pending counts differ')
    return protocol, comparison, reused, pending


def preflight(source, protocol, reused, gate, gpu):
    """All expensive correctness/provenance checks here are CPU-only."""
    from evaluation.runners import run_token_reduction_matrix as matrix
    from evaluation.runners.run_lmms_matrix import environment
    from evaluation.protocols.image_pilot import build_pilot
    from evaluation.protocols.qat_w8_runtime import validate_w8_gate
    import importlib.metadata
    exp = matrix.Experiment(ROOT / 'experiments/qat_w8a16_fastv_576_seed42/experiment.json')
    if exp.spec != protocol['experiment']:
        raise ValueError('Experiment specification changed')
    actual = environment()
    if actual != protocol['environment'] or importlib.metadata.version('triton') != protocol['triton_version']:
        raise ValueError('Environment differs from reused controls')
    if audit.sha(gate) != protocol['policy']['w8_gate_sha256']:
        raise ValueError('Gate is not the exact original passed report')
    validate_w8_gate(read(gate), exp.paths['qat_w8'], 'sdpa', 'packed', 1, allow_fp16=False)
    matrix.source_check()
    subset = build_pilot(32, 42, continuation.SUITES)
    frozen_subset = protocol['policy']['image_pilot']
    if subset != {k: v for k, v in frozen_subset.items() if k != 'max_profile_generations'}:
        raise ValueError('Pilot source/eligibility/indices changed')
    if matrix.dataset_fingerprint() != read(source / 'datasets/image_assets.json'):
        raise ValueError('Image asset fingerprints changed')
    for suite in continuation.SUITES:
        expected = dict(questions=len(matrix.source_samples(suite)),
            sample_identity=matrix.digest(matrix.source_samples(suite)), pilot_subset=frozen_subset['suites'][suite])
        if expected != read(source / 'datasets' / (suite + '.json')):
            raise ValueError('Dataset receipt changed: ' + suite)
    export_validation = exp.validate_export('qat_w8')
    provenance = exp.provenance('qat_w8')
    provenance['export_validation'] = export_validation
    if provenance != read(source / 'qat_w8/model_provenance.json'):
        raise ValueError('Model provenance differs from reused controls')
    for row in reused:
        _, job = continuation.check_cell(source, row, protocol)
        attempt = source / continuation.configuration(row) / row['result']['attempt']
        status = read(attempt / 'status.json')
        if str(job['gpu']) != gpu or status['host'] != socket.gethostname():
            raise ValueError('Use the original worker host and physical GPU for timing comparability')
    return exp


def run_pending(output, protocol, rows, gpu, exp):
    from evaluation.runners import run_token_reduction_matrix as matrix
    from evaluation.workers.video_runtime import gpu_lock, ensure_gpu_idle
    from evaluation.protocols.gpu_reservation import GPUReservations, run_reserved_worker
    configs = [('baseline', 1.), ('fastv', .5)]
    with gpu_lock(gpu), ExitStack() as resources:
        ensure_gpu_idle(gpu)
        reservations = GPUReservations()
        resources.callback(reservations.close)
        for row in rows:
            directory = output / continuation.configuration(row)
            existing = matrix.verified_completion(directory)
            if existing is not None:
                continuation.check_cell(output, dict(row, status='complete', result=existing), protocol)
                print('REUSE ' + str(continuation.configuration(row)), flush=True)
                continue
            if row['status'] == 'complete':
                raise ValueError('Imported completed cell is missing; refusing to rerun it')
            # Failed GPU attempts require review; do not launch automatic retries.
            if list(directory.glob('attempt_*')):
                raise ValueError('Unfinished attempt requires human review: ' + str(directory))
            reservations.acquire(gpu)
            attempt = directory / dt.datetime.now(dt.timezone.utc).strftime('attempt_%Y%m%dT%H%M%S_%fZ')
            attempt.mkdir(parents=True)
            job = dict(model=row['model'], suite=row['suite'], method=row['method'], retention=row['retention'],
                model_path=str(exp.paths['qat_w8']), policy=protocol['policy'], limit=None, w8_runtime='packed',
                gpu=gpu, reserve_gpus=True, controller_pid=os.getpid())
            matrix.write(attempt / 'job.json', job)
            env = {k: v for k, v in os.environ.items() if k not in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE')}
            env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1',
                TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
                PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                TRITON_CACHE_DIR=str(exp.directory / 'outputs/cache/triton'))
            print('RUN ' + str(continuation.configuration(row)) + ': ' + str(attempt / 'run.log'), flush=True)
            with (attempt / 'run.log').open('w') as log:
                command = [sys.executable, '-u', str(ROOT / 'evaluation/runners/run_token_reduction_matrix.py'),
                           '--worker', str(attempt / 'job.json')]
                rc = run_reserved_worker(command, env, log, attempt, gpu, reservations)
            matrix.write(attempt / 'exit.json', dict(returncode=rc))
            if rc or not (attempt / 'validated.json').is_file():
                matrix.summary(output, ['qat_w8'], continuation.SUITES, configs)
                raise RuntimeError('Worker failed; inspect ' + str(attempt / 'run.log'))
            done = matrix.read(attempt / 'validated.json')
            done.update(attempt=attempt.name, sha256={f.name: matrix.sha(f) for f in attempt.iterdir()
                        if f.is_file() and f.name != 'run.log'})
            matrix.pin(directory / 'COMPLETE.json', done)
            continuation.check_cell(output, dict(row, status='complete', result=done), protocol)
            print(f'COMPLETE {row["suite"]}/{row["method"]}: cutoffs={done["output_cutoffs"]} (recorded for review)', flush=True)
            matrix.summary(output, ['qat_w8'], continuation.SUITES, configs)


def collect(output, gate):
    """One complete bundle includes quality diagnostics and CPU video preparation."""
    from evaluation.runners import run_token_reduction_matrix as matrix
    matrix.summary(output, ['qat_w8'], continuation.SUITES, [('baseline', 1.), ('fastv', .5)])
    comparison = read(output / 'comparison.json')
    quality = continuation.quality_review(output, comparison['rows'])
    matrix.write(output / 'quality_review.json', quality)
    if not quality['execution_complete']:
        raise ValueError('Matrix incomplete; use the health diagnostic workflow, not a completed audit export')
    destination = ROOT / 'reports/run_audits' / audit.default_bundle_name(output)
    audit.export(output, destination, gate, repo=ROOT)
    count = audit.verify(destination)
    print(f'RETURN THIS ENTIRE BUNDLE: {destination} ({count} verified payloads)', flush=True)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'check', 'run', 'export'], nargs='?', default='plan')
    parser.add_argument('--spec', type=Path, default=DEFAULT)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--gate', type=Path, help='Optional exact original gate; otherwise find by hash')
    args = parser.parse_args(argv)
    if not args.gpu.isdigit():
        parser.error('--gpu must be a nonnegative physical GPU index')
    args.gpu = str(int(args.gpu))
    spec = read(args.spec)
    source, output = ROOT / spec['source'], ROOT / spec['output']
    if args.action == 'plan' and not source.exists():
        print(json.dumps(dict(spec, asset_machine_preflight_required=True), indent=2))
        return
    if args.action == 'export':
        gate = original_gate(output, read(output / 'protocol.json')['policy']['w8_gate_sha256'], args.gate)
        collect(output, gate)
        return
    # Lock the original against native resume while reading/importing it.
    with (source / '.matrix.lock').open('r') as source_lock:
        fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        protocol, comparison, reused, pending = source_plan(spec, source)
        if args.action == 'plan':
            print(json.dumps(dict(spec, verified_reused=len(reused), pending=len(pending)), indent=2))
            return
        gate = original_gate(source, protocol['policy']['w8_gate_sha256'], args.gate)
        exp = preflight(source, protocol, reused, gate, args.gpu)
        print('CPU preflight passed; original gate reused without new GPU correctness tests', flush=True)
        if args.action == 'check':
            return
        controller_files = [Path(__file__).resolve(), ROOT / 'evaluation/protocols/pilot_continuation.py',
            ROOT / 'evaluation/protocols/video_representative.py', args.spec.resolve(),
            ROOT / 'experiments/qat_w8a16_fastv_576_seed42/run_static_followup.sh']
        # A separate parent lock also protects atomic creation of a fresh output.
        output.parent.mkdir(parents=True, exist_ok=True)
        with (output.parent / '.continuation.lock').open('a') as output_lock:
            fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            frozen = continuation.initialize(source, output, protocol, comparison, ROOT, controller_files)
            with (output / '.matrix.lock').open('a') as matrix_lock:
                fcntl.flock(matrix_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                from evaluation.protocols.video_representative import prepare
                from evaluation.runners import run_token_reduction_matrix as matrix
                video_path = output / 'video_cpu_preparation.json'
                if not video_path.exists():
                    matrix.write(video_path, prepare(ROOT))
                print('CPU video preparation recorded; no video inference scheduled', flush=True)
                run_pending(output, frozen, comparison['rows'], args.gpu, exp)
                collect(output, gate)


if __name__ == '__main__':
    main()
