#!/usr/bin/env python3
"""Resumable released-BF16 control and five packed W8 reducers on matched images and optional video."""
import argparse
from contextlib import ExitStack
import datetime as dt
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.protocols.postquant_images import require, read, digest
from evaluation.protocols.gpu_job_queue import gpu_indices
from evaluation.runners.run_lmms_matrix import pin, sha

DEFAULT = p.EXP / 'outputs/postquant_images_001'


def prepare(root, original, with_video=False, gate: Path | None = None, recover=False, retention=None,
            *, video_only=False, videommmu_50=False):
    from evaluation.runners import run_token_reduction_matrix as matrix
    from evaluation.runners.run_lmms_matrix import environment
    from evaluation.protocols.postquant_static import full_image_manifests
    from evaluation.protocols.qat_w8_runtime import validate_w8_gate
    from evaluation.protocols.feature_reduction_contract import validate_gate

    smoke, previous, code = p.review(followup=retention is not None)
    matrix.source_check()
    require(environment() == smoke['environment'], 'Restore the smoke environment')
    exp = matrix.Experiment(p.EXP / 'experiment.json')
    model = exp.paths['qat_w8']
    policy = dict(smoke['policy'], methods=list(p.METHODS), retentions=[.5],
                  cutoff_policy='record_and_continue')
    for name, key in [('w8','w8_gate_sha256'), ('features','feature_reduction_gate_sha256')]:
        report = original / name / 'report.json'
        require(sha(report) == policy[key], 'Expected original passed report: ' + str(report))
    w8_report = read(original / 'w8/report.json')
    validate_w8_gate(w8_report, model, 'sdpa', 'packed', 1, dynamic_fastv=True)
    validate_gate(read(original / 'features/report.json'), methods=p.METHODS[1:], ratios=[.5],
                  options=policy['feature_reduction'], w8_gate_hash=policy['w8_gate_sha256'],
                  attention='sdpa', runtime='packed', allow_fp16=False)
    provenance = exp.provenance('qat_w8')
    provenance['export_validation'] = exp.validate_export('qat_w8')
    images = full_image_manifests()
    for suite in p.COUNTS:
        require(p.audit.curate(images['suites'][suite]) == previous['policy']['image_pilot']['suites'][suite],
                'Single-image population changed: ' + suite)
    if retention is not None:
        from constrained_experiment import check_processor_compatibility
        require(not recover and 0 < retention < 1, 'Expected a fresh fractional retention')
        dense = exp.provenance('released_bf16')
        check_processor_compatibility([model, exp.paths['released_bf16']])
        policy.update(methods=list(p.FOLLOWUP), retentions=[1., retention], optimized_prefill=True,
                      baseline_model='released_bf16', reducer_model='qat_w8')
        # The archived feature report is historical evidence only.
        policy['historical_feature_gate_sha256'] = policy.pop('feature_reduction_gate_sha256')
    images['max_scored_requests'] = sum(p.COUNTS.values()) * len(policy['methods'])
    policy['image_pilot'] = images
    assets = matrix.dataset_fingerprint()
    require(p.audit.curate(assets) == read(p.STATIC / 'datasets/image_assets.json'), 'Image assets drift')
    frozen = dict(kind=p.CONTRACT, policy=policy, model_identity=w8_report['model_identity'],
                  environment=environment(), triton_version=w8_report['environment']['triton'],
                  code=code, image_asset_identity=digest(assets), experiment=exp.spec,
                  controls_manifest_sha256=p.RECEIPTS[p.STATIC], smoke_manifest_sha256=p.RECEIPTS[p.SMOKE],
                  quality_pass=False, deployment_validated=False)
    if retention is not None:
        fixture = p.ROOT / 'qwen-vl-finetune/demo/images/10149.png'
        require(sha(fixture) == read(p.SMOKE/'feature_reduction_gate.json')['image_sha256'],
                'Gate fixture changed')
        frozen.update(retention=retention, bf16_identity=dense['files_sha256'],
                      model_paths={m:str(exp.paths[m]) for m in ('released_bf16','qat_w8')},
                      fixture_sha256=sha(fixture))
    if videommmu_50:
        require(video_only and with_video and retention is not None and not recover, 'Expected video-only screening')
        frozen['videommmu_50'] = True
    if with_video:
        v.prepare(frozen,previous)
        if recover:
            from evaluation.protocols import joint_recovery
            joint_recovery.prepare(root, frozen)
    if video_only:
        require(with_video and retention is not None and not recover, 'Invalid video-only protocol')
        frozen['video_only'] = True
        p.cells(frozen)  # Validate population before binding the gate.
    if retention is not None:
        frozen['kind'] = p.FOLLOWUP_CONTRACT
        if not with_video:
            frozen['video_code'] = v.sources()  # Shared gate implementation.
    if root is None:  # CPU-only import preview, before any protocol or gate is pinned.
        require(videommmu_50 and gate is None, 'Expected a screening preflight')
        return frozen, model
    if videommmu_50 and p.audit.safe(root.parent, 'reuse').exists():
        from evaluation.runners.reuse_video_r010 import verify_snapshot
        receipt = verify_snapshot(root.parent, frozen)
        frozen['video_reuse'] = receipt
        print('Verified staged scored answers:', receipt['count'], flush=True)
    if gate is not None:
        require(gate.is_file(), 'Run the joint video gate before starting the queue' if with_video
                else 'Run the image gate before starting the queue')
        v.validate_gate(frozen,read(gate))
        frozen['video_gate_sha256'] = sha(gate)
    require(not (root / 'protocol.json').exists() or read(root / 'protocol.json') == frozen,
            'Protocol changed. Preserve the existing run and review differences.')
    pin(root / 'protocol.json', frozen)
    pin(root / 'qat_w8/model_provenance.json', provenance)
    if retention is not None:
        pin(root / 'released_bf16/model_provenance.json', dense)
    pin(root / 'datasets/image_assets.json', assets)
    for suite, manifest in images['suites'].items():
        pin(root / 'datasets' / (suite + '.json'), manifest)
    return frozen, model


def stamp():
    return dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def launch(root, frozen, model, task, gpu, device, lock_fd):
    suite, method = task
    folder = root / p.cell(*task, frozen)
    attempt = folder / ('attempt_' + stamp())
    attempt.mkdir(parents=True)
    name, ratio, runtime = p.arm(frozen, method)
    path = frozen['model_paths'][name] if 'retention' in frozen else str(model)
    job = dict(protocol_identity=digest(frozen), model=name, model_path=path,
               method=method, suite=suite, retention=ratio, policy=frozen['policy'], limit=None,
               gpu=gpu, gpu_uuid_sha256=digest(device[1]), gpu_name=device[2], gpu_memory_mib=int(device[4]),
               reserve_gpus=True, controller_pid=os.getpid(), w8_runtime=runtime)
    if source := p.prior(frozen, suite, method):
        require(not source['complete'], 'Refusing to rerun a recovered cell')
        job['prior'] = source
    worker = 'postquant_images.py'
    if suite in frozen.get('videos',{}):
        worker = 'postquant_videos.py'
        job.update(video_manifest=frozen['videos'][suite],video_prompt_hashes=frozen['video_prompt_hashes'][suite])
    pin(attempt / 'job.json', job)
    env = {k:v for k,v in os.environ.items() if k not in ('RANK','LOCAL_RANK','WORLD_SIZE')}
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               TRITON_CACHE_DIR=str(p.EXP / 'outputs/cache/triton'))
    command = [sys.executable, '-u', str(p.ROOT / 'evaluation/workers' / worker),
               str(attempt / 'job.json')]
    print('GPU', gpu, 'RUN', suite, method, attempt / 'run.log', flush=True)
    with (attempt / 'run.log').open('x') as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, pass_fds=(lock_fd,))
    return process, attempt, task


def finish(root, frozen, item):
    process, attempt, task = item
    pin(attempt / 'exit.json', dict(returncode=process.returncode, interrupted=False))
    if process.returncode:
        raise RuntimeError('Worker failed, inspect ' + str(attempt / 'run.log'))
    done = read(attempt / 'validated.json')
    done.update(attempt=attempt.name, sha256={f.name:sha(f) for f in attempt.iterdir()
                                           if f.is_file() and f.name != 'run.log'})
    pin(attempt.parent / 'COMPLETE.json', done)
    p.completion(root, frozen, *task)
    print('COMPLETE', *task, done['count'], 'cutoffs', done['output_cutoffs'], flush=True)


def cancel(active):
    """Signal only the child groups that this controller created."""
    for process, _, _ in active.values():
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 20
    for process, attempt, _ in active.values():
        try:
            process.wait(timeout=max(0, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        pin(attempt / 'exit.json', dict(returncode=process.returncode, interrupted=process.returncode < 0))


def dispatch(root, frozen, model, tasks, devices, lock_fd, deadline, stop, reservations, idle):
    queue, active = list(tasks), {}
    try:
        while queue or active:
            if stop() or time.monotonic() >= deadline:
                raise InterruptedError('Operator stop or budget reached')
            for gpu, item in list(active.items()):
                process, attempt, task = item
                if process.poll() is not None:
                    del active[gpu]
                    reservations.release(gpu)
                    finish(root, frozen, item)
                elif (attempt / 'GPU_READY').exists() and not (attempt / 'GPU_GO').exists():
                    reservations.release(gpu)
                    idle(gpu)
                    (attempt / 'GPU_GO').touch(exist_ok=False)
            for gpu, device in devices.items():
                if not queue or stop() or time.monotonic() >= deadline:
                    break
                # Keep the expensive replay phase isolated, even with uneven suite lengths.
                if (frozen.get('video_only') and queue[0][1] == 'dynamic_fastv'
                        and any(task[1] != 'dynamic_fastv' for _, _, task in active.values())):
                    break
                if gpu not in active:
                    reservations.acquire(gpu)
                    if stop() or time.monotonic() >= deadline:
                        break
                    active[gpu] = launch(root, frozen, model, queue.pop(0), gpu, device, lock_fd)
            if active:
                time.sleep(.1)
    finally:
        cancel(active)


def run(root, frozen, model, tasks, gpus, lock_fd, hours):
    from evaluation.workers.video_runtime import gpu_lock, ensure_gpu_idle
    from evaluation.protocols.gpu_reservation import GPUReservations
    stopped = []
    deadline = time.monotonic() + hours * 3600
    with ExitStack() as stack:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous = signal.signal(sig, lambda signum, frame: stopped.append(signum))
            stack.callback(signal.signal, sig, previous)
        devices = {}
        for gpu in gpus:
            stack.enter_context(gpu_lock(gpu))
            fields = [s.strip() for s in ensure_gpu_idle(gpu)['device'].split(',')]
            require(fields[0] == gpu and fields[2] == read(p.SMOKE / 'gate.json')['environment']['gpu']
                    and all(d[4] == fields[4] and d[1] != fields[1] for d in devices.values()),
                    'Expected distinct idle devices matching the smoke A100 model and memory')
            devices[gpu] = fields
        pin(root / 'sessions' / (stamp() + '.json'), dict(budget_hours=hours,
            devices=[dict(gpu=int(g), uuid_sha256=digest(d[1]), name=d[2], memory_mib=int(d[4]))
                     for g, d in devices.items()], pending=len(tasks),
            source_commit=subprocess.check_output(['git','-C',str(p.ROOT),'rev-parse','HEAD'], text=True).strip()))
        reservations = GPUReservations()
        stack.callback(reservations.close)
        dispatch(root, frozen, model, tasks, devices, lock_fd, deadline, lambda: bool(stopped),
                 reservations, ensure_gpu_idle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan','check','gate','run','status','export'])
    parser.add_argument('--output', type=Path)
    scope_group = parser.add_mutually_exclusive_group()
    scope_group.add_argument('--with-video',action='store_true',help='Include all five Static 004 video subsets')
    scope_group.add_argument('--video-only',action='store_true',help='Only the five video subsets, dynamic FastV last')
    parser.add_argument('--videommmu-50',action='store_true',
                        help='Screen on 50 matched questions per Video-MMMU suite with --video-only')
    parser.add_argument('--defer-dynamic',action='store_true',
                        help='Stop this video-only run after the other 25 jobs. Resume without this flag.')
    parser.add_argument('--original', type=Path, default=p.ORIGINAL, help='Original server smoke directory')
    parser.add_argument('--gpus', type=gpu_indices)
    parser.add_argument('--budget-hours', type=float)
    parser.add_argument('--retry-failed', action='store_true', help='Only after diagnosing worker failure')
    parser.add_argument('--recover-002', action='store_true', help='Joint 003 using read-only joint 002 checkpoints')
    parser.add_argument('--retention', type=float, metavar='FRACTION',
                        help='Nominal W8 retention in (0,1), default 0.10. Released BF16 stays unpruned.')
    parser.add_argument('--legacy-r50', action='store_true', help='Historical four-method 50%% queue only')
    args = parser.parse_args()
    legacy = args.recover_002 or args.legacy_r50
    if args.videommmu_50 and not args.video_only:
        parser.error('--videommmu-50 requires --video-only')
    if args.video_only and legacy:
        parser.error('--video-only requires the BF16/W8 follow-up')
    if args.defer_dynamic and (not args.video_only or args.action != 'run'):
        parser.error('--defer-dynamic applies only to run --video-only')
    args.with_video = args.with_video or args.video_only
    if legacy and args.retention is not None:
        parser.error('Historical queues have fixed retention. Omit --retention.')
    if not legacy:
        if args.retention is None:
            args.retention = .10
        if not 0 < args.retention < 1:
            parser.error('--retention must be a fraction strictly between 0 and 1, e.g. 0.10')
        scope = 'videos' if args.video_only else 'joint' if args.with_video else 'images'
        if args.output is None:
            suffix = '_videommmu50' if args.videommmu_50 else ''
            args.output = p.EXP / 'outputs' / f'postquant_{scope}_bf16_w8_{p.ratio_tag(args.retention)}{suffix}'
        if any(args.output.resolve() == (p.EXP/'outputs'/name).resolve() for name in
               ('postquant_joint_001','postquant_joint_002','postquant_joint_003','postquant_images_001','postquant_static_004')):
            parser.error('Preserve existing runs. Choose a fresh output.')
        print(f'Unpruned released BF16 and five packed W8 reducers at {args.retention:.8g}. Output {args.output}',flush=True)
    needs_gate = args.with_video or not legacy
    recovery_output = p.EXP / 'outputs/postquant_joint_003'
    if args.recover_002:
        if args.output is not None or not args.with_video:
            parser.error('--recover-002 requires --with-video and uses a fixed, separate output')
        args.output = recovery_output
    elif args.output is not None and args.output.resolve() == recovery_output.resolve():
        parser.error('Joint 003 requires --recover-002')
    if args.recover_002 and any(path.is_symlink() for path in
            (recovery_output, recovery_output/'full', recovery_output/'preflight', recovery_output/'video_gate')):
        parser.error('Expected a separate joint 003 directory')
    if args.output is None:
        args.output = p.EXP/'outputs/postquant_joint_002' if args.with_video else DEFAULT
    if args.action == 'gate':
        if not needs_gate or not args.gpus or len(args.gpus) != 1:
            parser.error('gate requires one --gpus index and a gated queue')
        os.environ.update(CUDA_VISIBLE_DEVICES=args.gpus[0], CUDA_DEVICE_ORDER='PCI_BUS_ID',
                          HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                          TRITON_CACHE_DIR=str(p.EXP / 'outputs/cache/triton'),
                          PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    elif needs_gate:
        # Keep lmms CPU harness probes off all accelerators. Each worker receives its own mask.
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if not args.output.resolve().is_relative_to((p.EXP / 'outputs').resolve()):
        parser.error('Keep private data inside this experiment’s ignored outputs directory')
    if args.action == 'plan':
        _,previous,_ = p.review(followup=not legacy)
        if args.with_video:
            v.review(previous)
        scope = dict(previous) if args.with_video else {}
        if args.videommmu_50:
            scope.update(v.screen(previous))
        if not legacy:
            scope['retention'] = args.retention
        if args.video_only:
            scope['video_only'] = True
        tasks = p.cells(scope)
        if args.recover_002:
            print('Full scope before joint 002 reuse. Run check to verify the saved questions.')
        print('Verified historical smoke and control receipts. FIFO order:', tasks)
        counts = {s:len(m['selected']) for s,m in scope.get('videos',{}).items()}
        if counts:
            print('Video questions per arm:', counts)
        print(len(tasks), 'jobs,', sum((p.COUNTS | counts)[s] for s,m in tasks), 'scored requests')
        return
    root = args.output.resolve() / 'full'
    for protocol in (root/'protocol.json', root.parent/'preflight/protocol.json'):
        if protocol.exists():
            existing = read(protocol)
            require(existing.get('retention') == args.retention and ('videos' in existing) == args.with_video
                    and existing.get('video_only', False) == args.video_only
                    and existing.get('videommmu_50', False) == args.videommmu_50,
                    'Output belongs to a different retention or scope')
    if args.action == 'status':
        protocol = root/'protocol.json'
        if not protocol.exists():
            protocol = root.parent/'preflight/protocol.json'
        require(protocol.exists(), 'No prepared run')
        frozen = read(protocol)
        for task in p.cells(frozen):
            source = p.prior(frozen, *task)
            if source and source['complete']:
                print(*task, 'complete (joint 002)', source['count'])
                continue
            directory = root / p.cell(*task, frozen)
            attempts = sorted(directory.glob('attempt_*'))
            state = f"pending (joint 002 prefix {source['count']})" if source else 'pending'
            if (directory / 'COMPLETE.json').exists():
                state = 'complete'
            elif attempts:
                last = attempts[-1]
                status = read(last/'status.json') if (last/'status.json').exists() else {}
                suite = task[0]
                total = p.COUNTS[suite] if suite in p.COUNTS else len(frozen['videos'][suite]['selected'])
                state = f"{last.name} {status.get('stage')} {status.get('completed',0)}/{total}"
                if (last/'exit.json').exists():
                    state += ' ' + str(read(last/'exit.json'))
            print(*task, state)
        return
    if args.action == 'run' and (not args.gpus or not args.budget_hours or
            not math.isfinite(args.budget_hours) or args.budget_hours <= 0):
        parser.error('run needs --gpus and positive --budget-hours')
    if args.action == 'export':
        require((root / 'protocol.json').exists(), 'No prepared run')
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.matrix.lock').open('a') as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.recover_002:
            from evaluation.protocols.joint_recovery import source_root
            old_lock = stack.enter_context((source_root(root) / '.matrix.lock').open('rb'))
            fcntl.flock(old_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if args.action == 'export':
            from evaluation.audits.export_postquant_images import export
            print('Verified bundle:', export(root, args.original))
            return
        gate = root.parent/'video_gate/report.json'
        if needs_gate and args.action in ('check','gate'):
            if args.action == 'gate' and not gate.exists():
                from evaluation.workers.video_runtime import gpu_lock, ensure_gpu_idle
                gpu = args.gpus[0]
                stack.enter_context(gpu_lock(gpu))
                ensure_gpu_idle(gpu)
            frozen,model = prepare(root.parent/'preflight',args.original,args.with_video,
                                   recover=args.recover_002,retention=args.retention,video_only=args.video_only,
                                   videommmu_50=args.videommmu_50)
            if gate.exists():
                v.validate_gate(frozen,read(gate))
                print('Verified existing gate',gate)
            elif args.action == 'gate':
                from evaluation.tests.check_video_reducers import run_gate
                # Retain numerical evidence even if a later gate assertion fails.
                diagnostic = gate.parent / ('vision_' + stamp() + '.json')
                if args.with_video:
                    print('Vision diagnostics:', diagnostic, flush=True)
                report = run_gate(model,frozen,gpu,save_vision=lambda value: pin(diagnostic,value))
                v.validate_gate(frozen,report)
                pin(gate,report)
                print('Gate passed',gate)
            else:
                print('CPU preflight passed. Run gate before benchmarking.')
            if not (root/'protocol.json').exists():
                return
        frozen, model = prepare(root,args.original,args.with_video,gate if needs_gate else None,
                                args.recover_002,args.retention,video_only=args.video_only,
                                videommmu_50=args.videommmu_50)
        tasks = p.pending(root, frozen, args.retry_failed)
        if args.defer_dynamic:
            tasks = [task for task in tasks if task[1] != 'dynamic_fastv']
            print('Dynamic FastV deferred. Resume without --defer-dynamic before full export.')
        print('Pending in order:', tasks, flush=True)
        if args.action == 'run' and tasks:
            try:
                run(root, frozen, model, tasks, args.gpus, lock.fileno(), args.budget_hours)
            except InterruptedError as exc:
                print(exc, 'Workers stopped. Resume with the same output and remaining devices.')
                raise SystemExit(130)
            remaining = p.pending(root, frozen)
            if args.defer_dynamic and remaining:
                require(all(m == 'dynamic_fastv' for _, m in remaining), 'Incomplete non-dynamic queue')
                print('Other jobs verified. Dynamic FastV remains pending.')
                return
            require(not remaining, 'Incomplete queue')
            print('All jobs verified. Run export.')


if __name__ == '__main__':
    main()
