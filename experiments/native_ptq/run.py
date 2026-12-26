"""EXP-025. Supervised W8A8 PTQ from released BF16 SFT. No scoring, resume or answer reuse."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import signal
import tempfile
import time

from evaluation.protocols import postquant_images as p, postquant_videos as v, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.runners import run_video_trial as runner
from experiments.video_inference_optimization import adaptive as a, parallel_workers as guards
from experiments.video_inference_optimization.adaptive_worker import log, setup
from experiments.packed_w8_speed import initialize
from . import calibration, evidence, study


def publish(path, data):
    # A killed writer can only leave a private .part file. Never replace a receipt.
    part = path.with_suffix('.part')
    t.write(part, data)
    os.link(part, path)


# Keep admission and termination equivalent to the frozen EXP-022 supervisor.
def worker(root, cpus, uuid, scratch):
    os.setsid()
    os.umask(0o077)
    os.sched_setaffinity(0, cpus)
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'PYTORCH_ALLOC_CONF'):
        os.environ.pop(key, None)
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TMPDIR=scratch,
                      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TRITON_CACHE_DIR=str(root/'triton'))
    for name, model in [('BASE_MODEL_DIR', 'Qwen3-VL-2B-GRACE-BF16'),
                        ('QAT_W8_MODEL_DIR', 'Qwen3-VL-2B-LoRA-QAT-W8A16')]:
        os.environ.setdefault(name, str(p.ROOT/'models'/model))
    import torch
    from evaluation.tests.check_fastv_w8 import environment
    from evaluation.protocols.video_fastv_contract import require_environment
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(42)
    plan = p.read(root/'plan.json')
    stats = p.read(root/'calibration.json') if plan['calibration'] else None
    require(plan == study.plan(calibration.receipt(stats)), 'Plan differs from worker')
    _, pipeline = initialize.load(root/'init.json')
    log('Checking frozen models, gates, environment and ordered video fixtures')
    frozen, rows = setup()
    live = environment()
    require_environment(live, p.read(p.SMOKE/'gate.json')['environment'])
    require(torch.cuda.device_count() == 1 and live['gpu'] == 'NVIDIA A100-SXM4-40GB', 'Expected one A100')
    total = torch.cuda.get_device_properties(0).total_memory
    limit = min(36*t.GIB, int(.9*total))
    torch.cuda.set_per_process_memory_fraction(limit/total, 0)
    ids = dict(preflight=p.digest(frozen), policy=p.digest(frozen['policy']), videos=p.digest(frozen['videos']),
               bf16=p.digest(frozen['bf16_identity']), w8=p.digest(frozen['model_identity']),
               gate=frozen['policy']['w8_gate_sha256'])
    require(all(ids[k] == h for k, h in plan['controls'].items() if k != 'preflight'),
            'Frozen model, W8 gate, policy or video drift')
    publish(root/'device.json', dict(total=total, limit=limit, environment=live, identities=ids,
                                    gpu_uuid_hash=p.digest(uuid), packages=frozen['environment']['packages']))
    from .worker import Study
    from evaluation.protocols.w8_parity_diagnostics import precision_settings
    require(precision_settings() == p.read(p.SMOKE/'gate.json')['precision_settings'], 'Precision settings drift')
    count = 0
    stamp = time.monotonic()

    def save(stage, data):
        nonlocal count, stamp
        require(study.sources() == plan['sources'], 'Source drift during execution')
        elapsed = time.monotonic()-stamp
        publish(root/f'stage-{count:02}.json', dict(stage=stage, data=data, elapsed=elapsed))
        log(f'[{count+1}] {stage} {elapsed:.1f}s')
        count += 1
        stamp = time.monotonic()

    decision = Study(root, frozen, rows, limit).execute(plan, pipeline, save, stats)
    publish(root/'decision.json', decision)


def supervise(root, gpu, deadline, status):
    with ExitStack() as stack:
        stopped = []
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous = signal.signal(sig, lambda number, frame: stopped.append(number))
            stack.callback(signal.signal, sig, previous)
        lock = stack.enter_context(open(f'/tmp/grace-video-trial-{os.getuid()}.lock', 'a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpus = sorted(os.sched_getaffinity(0))[:6]
        require(len(cpus) == 6 and runner.memory() > 52*t.GIB, 'Need six cores and >52 GiB available')
        stack.enter_context(runner.gpu_lock(gpu))
        device = guards.device(gpu, runner.ensure_gpu_idle(gpu))
        scratch = stack.enter_context(tempfile.TemporaryDirectory(prefix='grace-ptq-'))
        proc = multiprocessing.get_context('spawn').Process(target=worker, args=(root, cpus, device['uuid'], scratch))
        guards.check_stop(stopped, deadline)
        previous = signal.signal(signal.SIGALRM, guards.expired)
        stack.callback(signal.signal, signal.SIGALRM, previous)
        proc.start()
        try:
            signal.setitimer(signal.ITIMER_REAL, max(.001, deadline-time.monotonic()))
            while proc.is_alive():
                guards.check_stop(stopped, deadline)
                require(runner.memory() > 4*t.GIB, 'Host memory pressure')
                try:
                    lines = Path(f'/proc/{proc.pid}/status').read_text().splitlines()
                except FileNotFoundError:
                    proc.join(.5)
                    continue
                for line in lines:
                    if line.startswith('VmHWM:'):
                        status['host_peak'] = max(status['host_peak'], int(line.split()[1])*1024)
                require(status['host_peak'] <= 48*t.GIB, 'Exceeded host cap')
                state = runner.gpu_state(gpu)
                require(guards.device(gpu, state) == device, 'GPU changed')
                used = runner.check_gpu(state, proc.pid)
                status['device_peak_sampled'] = max(status['device_peak_sampled'], used)
                status['compute_samples'] += int(bool(state['processes']))
                proc.join(.5)
            guards.check_stop(stopped, deadline)
            require(proc.exitcode == 0 and status['compute_samples'] > 0, 'Worker failed or GPU unseen')
            require(p.read(root/'device.json')['gpu_uuid_hash'] == p.digest(device['uuid']), 'GPU mismatch')
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            guards.cancel([proc])
            status['status'] = proc.exitcode


def reviewed_plan(stats=None):
    _, previous, _ = p.review(followup=True)
    v.review(previous)
    require(a.fixtures(v.screen(previous)) == a.controls(), 'Control drift')
    return study.plan(calibration.receipt(stats))


def attempt(name):
    return p.audit.safe(study.HERE, Path('outputs') / p.audit.component(name))


def run(args):
    require(os.environ.get('TRITON_INTERPRET', '0') == '0', 'Interpreter mode forbidden for CUDA execution')
    require(args.gpu >= 0 and 1 <= args.minutes <= 90, 'Invalid GPU index or time budget')
    stats = p.read(args.calibration) if args.calibration else None
    plan = reviewed_plan(stats)
    require(args.digest == p.digest(plan), 'Inspect plan digest before dispatch')
    repos = {}
    for name, path in [('Distillation', p.ROOT.parent.parent), ('GRACE', p.ROOT), ('LLMC', p.ROOT.parent/'LLMC')]:
        checkout = p.audit.checkout_identity(path)
        repos[name] = dict(source_commit=checkout['head'], dirty=checkout['dirty'])
    root = attempt(args.name)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    log(f'Private attempt {root}')
    if stats:
        t.write(root/'calibration.json', stats)
    t.write(root/'init.json', plan['init'])
    t.write(root/'plan.json', plan)
    status = dict(host_peak=0, device_peak_sampled=0, compute_samples=0, status=None)
    state = dict(plan=plan, run=dict(minutes=args.minutes, gpu=args.gpu, checkouts=repos),
                 exit=status, failure=None, decision=None)
    start = time.monotonic()
    try:
        supervise(root, str(args.gpu), start+60*args.minutes, status)
        state['decision'] = p.read(root/'decision.json')
    except (Exception, KeyboardInterrupt) as error:
        state['failure'] = ('timeout' if isinstance(error, TimeoutError) else
                            'interrupted' if isinstance(error, (InterruptedError, KeyboardInterrupt)) else
                            'worker' if status['status'] else 'supervisor')
        log(f'STOP {error}')
        raise
    finally:
        status['elapsed'] = time.monotonic()-start
        state['device'] = p.read(root/'device.json') if (root/'device.json').is_file() else None
        state['files'] = {path.name: evidence.inventory(path) for path in sorted(root.glob('stage-*.json'))}
        t.write(root/'result.json', state)
        evidence.export(root)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest='action', required=True)
    preview = cmd.add_parser('plan')
    launch = cmd.add_parser('run')
    for command in (preview, launch):
        command.add_argument('--calibration', type=Path, help='B8 only. Approved private activation statistics')
    launch.add_argument('--name', required=True)
    launch.add_argument('--digest', required=True)
    launch.add_argument('--minutes', type=int, required=True)
    launch.add_argument('--gpu', type=int, required=True)
    cmd.add_parser('verify').add_argument('folder', type=Path)
    cmd.add_parser('export').add_argument('name')
    args = cli.parse_args()
    if args.action == 'plan':
        plan = reviewed_plan(p.read(args.calibration) if args.calibration else None)
        print(json.dumps(dict(contract=plan['contract'], digest=p.digest(plan),
            calibration=plan['calibration'], precision=plan['precision'], a4=plan['a4'],
            pipeline=plan['init']['video_pipeline']['preset'], probes=plan['probes'],
            rounds=plan['rounds'], configurations=len(plan['configs']), scoring=False,
            max_minutes=plan['minutes_cap']), indent=2))
    elif args.action == 'run':
        run(args)
    elif args.action == 'verify':
        evidence.verify(args.folder)
    else:
        evidence.export(attempt(args.name))


if __name__ == '__main__':
    main()
