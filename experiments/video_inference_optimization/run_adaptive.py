"""Manual one-GPU adaptive validation. No scoring, resume or answer reuse."""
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
from . import adaptive as a, adaptive_audit as audit, parallel_workers as guards
from .adaptive_worker import Trial, log, setup
from .run_validation import attempt


def publish(path, data):
    # A killed writer can only leave a private .part file. Never replace a receipt.
    part = path.with_suffix('.part')
    t.write(part, data)
    os.link(part, path)


def execute(root, plan, trial):
    validator = audit.Validator(trial.limit)
    completed = 0

    def dispatch(job):
        nonlocal completed
        start = time.monotonic()
        prefix = f"[{job['method']} {job['stage']}]"
        publish(root/f'job-{completed:02}.json', job)
        log(f"\n{completed+1}/13 {prefix} START " + ' vs '.join(a.describe(a.BY_NAME[n]) for n in job['configs']))
        require(plan['sources'] == a.source_map(), 'Source drift before stage')
        evidence = trial.run(job)
        decision = validator.evaluate(job, evidence)
        require(plan['sources'] == a.source_map(), 'Source drift during stage')
        result = dict(job=job, evidence=evidence, decision=decision, elapsed=time.monotonic()-start)
        publish(root/f'stage-{completed:02}.json', result)
        completed += 1
        a.announce(job, decision, log)
        log(f"{prefix} verified in {result['elapsed']/60:.1f} min")
        return a.BY_NAME[decision['carry']]

    winners = a.schedule(dispatch)
    publish(root/'winners.json', winners)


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
    require(plan == a.plan(), 'Plan differs from worker')
    log('Checking frozen models, gates, environment and ordered video fixtures')
    frozen, rows = setup()
    live = environment()
    require_environment(live, p.read(p.SMOKE/'gate.json')['environment'])
    require(torch.cuda.device_count() == 1 and 'A100' in live['gpu'], 'Expected one A100')
    total = torch.cuda.get_device_properties(0).total_memory
    limit = min(36*t.GIB, int(.9*total))
    torch.cuda.set_per_process_memory_fraction(limit/total, 0)
    ids = dict(preflight=p.digest(frozen), policy=p.digest(frozen['policy']), videos=p.digest(frozen['videos']),
               bf16=p.digest(frozen['bf16_identity']), w8=p.digest(frozen['model_identity']),
               gate=frozen['policy']['w8_gate_sha256'])
    require(all(ids[k] == h for k, h in a.frozen_ids().items()), 'Frozen model or W8 gate drift')
    publish(root/'device.json', dict(total=total, limit=limit, environment=live, identities=ids,
                                    gpu_uuid_hash=p.digest(uuid), packages=frozen['environment']['packages']))
    execute(root, plan, Trial(root, frozen, rows, limit))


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
        scratch = stack.enter_context(tempfile.TemporaryDirectory(prefix='grace-adaptive-'))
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


def reviewed_plan():
    _, previous, _ = p.review(followup=True)
    v.review(previous)
    require(a.fixtures(v.screen(previous)) == a.controls(), 'Control drift')
    return a.plan()


def run(args):
    require(args.gpu >= 0 and 1 <= args.minutes <= 300, 'Invalid GPU index or budget')
    plan = reviewed_plan()
    checkouts = {}
    for repo, path in [('Distillation', p.ROOT.parent.parent), ('GRACE', p.ROOT), ('LLMC', p.ROOT.parent/'LLMC')]:
        checkout = p.audit.checkout_identity(path)
        checkouts[repo] = dict(source_commit=checkout['head'], dirty=checkout['dirty'])
    root = attempt(args.name)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    log(f'Private attempt {root}')
    t.write(root/'plan.json', plan)
    started = time.monotonic()
    status = dict(host_peak=0, device_peak_sampled=0, compute_samples=0, status=None)
    state = dict(plan=plan, run=dict(minutes=args.minutes, gpu=args.gpu, checkouts=checkouts),
                 exit=status, status='incomplete', failure=None, winners=None)
    try:
        supervise(root, str(args.gpu), started+60*args.minutes, status)
        state.update(winners=p.read(root/'winners.json'), status='complete')
    except (Exception, KeyboardInterrupt) as error:
        kind = ('timeout' if isinstance(error, TimeoutError) else
                'interrupted' if isinstance(error, (InterruptedError, KeyboardInterrupt)) else
                'worker' if status['status'] else 'validation' if isinstance(error, ValueError) else 'supervisor')
        state['failure'] = dict(kind=kind, job=None)
        log(f'STOP {error}')
        raise
    finally:
        status['elapsed'] = time.monotonic()-started
        files = {path.name: audit.inventory(path) for path in sorted(root.glob('stage-*.json'))}
        state.update(files=files, completed=len(files), device=p.read(root/'device.json')
                     if (root/'device.json').is_file() else None)
        if state['failure'] and (root/f'job-{len(files):02}.json').is_file():
            job = p.read(root/f'job-{len(files):02}.json')
            state['failure']['job'] = job
            log(f"FAILED [{job['method']} {job['stage']}] configurations {job['configs']}")
        t.write(root/'result.json', state)
        audit.export(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('plan')
    launch = commands.add_parser('run')
    launch.add_argument('--name', required=True)
    launch.add_argument('--minutes', required=True, type=int)
    launch.add_argument('--gpu', required=True, type=int)
    commands.add_parser('export').add_argument('name')
    commands.add_parser('verify').add_argument('folder', type=Path)
    args = parser.parse_args()
    if args.action == 'plan':
        plan = reviewed_plan()
        log(json.dumps(dict(contract=plan['contract'], digest=p.digest(plan), blocks=plan['blocks'],
                            primary=plan['primary'], transfer=plan['transfer'], minimum_ratio=a.MINIMUM,
                            configurations=list(a.BY_NAME), max_minutes=300, benchmark_authorized=False), indent=2))
    elif args.action == 'verify':
        audit.verify(args.folder)
    elif args.action == 'export':
        audit.export(attempt(args.name))
    else:
        run(args)


if __name__ == '__main__':
    main()
