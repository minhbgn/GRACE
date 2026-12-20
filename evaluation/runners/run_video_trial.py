"""Manual, single-candidate video diagnostic. No queue, resume, reuse or benchmark dispatch."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import signal
import time
import tempfile

from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.protocols.postquant_images import require
from evaluation.protocols import video_trial as t
from evaluation.workers.video_runtime import ensure_gpu_idle, gpu_lock, gpu_state

ROOT = p.EXP/'outputs/video_trials'


def bound_name(value):
    return p.audit.safe(ROOT, p.audit.component(value))


def worker(root, args):
    os.setsid()
    os.umask(0o077)
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    import torch
    from evaluation.audits.export_video_trial import read_completed, validate_inputs
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.set_grad_enabled(False)
    spec, frozen, cases = t.setup(args.candidate)
    t.write(root/'protocol.json', spec)
    if args.action == 'inputs':
        data = t.cpu_compare(spec, frozen, cases)
        validate_inputs(data)
        t.write(root/'inputs.json', data)
        return
    from evaluation.tests.check_fastv_w8 import environment
    from evaluation.protocols.video_fastv_contract import require_environment
    receipt = read_completed(bound_name(args.inputs), 'inputs')
    require(receipt['protocol'] == spec, 'CPU and pilot source, model, data or candidate differ')
    data = receipt['inputs']
    t.write(root/'inputs.json', data)
    live = environment()
    require_environment(live, p.read(p.SMOKE/'gate.json')['environment'])
    total = torch.cuda.get_device_properties(0).total_memory
    limit = min(36*t.GIB, int(.9*total))
    require(torch.cuda.device_count() == 1 and 'A100' in live['gpu'], 'Expected one A100')
    torch.cuda.set_per_process_memory_fraction(limit/total, 0)
    t.write(root/'device.json', dict(environment=live, total=total, limit=limit))
    for method in t.METHODS:
        result = t.run_method(root, spec, frozen, cases, data, method, limit)
        t.write(root/(method+'.json'), result)
        torch.cuda.empty_cache()


def check_gpu(state, pid):
    fields = state['device'].split(',')
    used, total = (int(value)*1024**2 for value in fields[-2:])
    require(all(int(line.split(',')[0]) == pid for line in state['processes'].splitlines()),
            'Another compute process appeared')
    require(used < .9*total, 'Whole-device headroom exhausted')
    return used


def memory():
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:')))*1024
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if 'memory' in line.split(':')[1].split(','):
            folder = Path('/sys/fs/cgroup/memory')/line.split(':', 2)[2].lstrip('/')
            if (folder/'memory.limit_in_bytes').is_file():
                available = min(available, int((folder/'memory.limit_in_bytes').read_text()) -
                                int((folder/'memory.usage_in_bytes').read_text()))
        if line.startswith('0::'):
            folder = Path('/sys/fs/cgroup')/line[3:].lstrip('/')
            if (folder/'memory.max').is_file():
                cap = (folder/'memory.max').read_text().strip()
                if cap != 'max':
                    available = min(available, int(cap)-int((folder/'memory.current').read_text()))
    return available


def supervise(args):
    from evaluation.audits.export_video_trial import read_completed, summary
    started = time.monotonic()
    deadline = started + args.minutes*60
    root = bound_name(args.name)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    print('Private attempt', root, flush=True)
    for name in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'PYTORCH_ALLOC_CONF'):
        os.environ.pop(name, None)
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu or '', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                      TRITON_CACHE_DIR=str(p.EXP/'outputs/cache/triton'))
    for name, default in [('BASE_MODEL_DIR', 'Qwen3-VL-2B-GRACE-BF16'),
                          ('QAT_W8_MODEL_DIR', 'Qwen3-VL-2B-LoRA-QAT-W8A16')]:
        os.environ.setdefault(name, str(p.ROOT/'models'/default))
    with ExitStack() as stack:
        def stop(*_):
            raise KeyboardInterrupt
        previous_term = signal.signal(signal.SIGTERM, stop)
        stack.callback(signal.signal, signal.SIGTERM, previous_term)
        def expired(*_):
            raise TimeoutError('Trial wall-time budget expired')
        previous = signal.signal(signal.SIGALRM, expired)
        stack.callback(signal.signal, signal.SIGALRM, previous)
        signal.setitimer(signal.ITIMER_REAL, max(.001, deadline-time.monotonic()))
        stack.callback(signal.setitimer, signal.ITIMER_REAL, 0)
        # One trial per account on this host, even across separate checkout roots.
        lock = stack.enter_context(open(f'/tmp/grace-video-trial-{os.getuid()}.lock', 'a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(1 <= args.minutes <= 60 and args.host_gib >= 1, 'Invalid time/RAM limits')
        require(memory() > (args.host_gib+4)*t.GIB, 'Insufficient available host RAM for requested budget')
        cpus = sorted(os.sched_getaffinity(0))
        require(len(cpus) >= t.CANDIDATES[args.candidate].threads, 'Insufficient assigned CPU cores')
        os.sched_setaffinity(0, cpus[:6])
        checkout = p.audit.checkout_identity(p.ROOT)
        checkout.pop('recorded_at')
        device = None
        if args.gpu is not None:
            stack.enter_context(gpu_lock(args.gpu))
            state = ensure_gpu_idle(args.gpu)
            device = p.digest(state['device'].split(',')[1])
        # The supervisor owns extraction scratch even if a codec hangs and the child must be killed.
        os.environ['TMPDIR'] = stack.enter_context(tempfile.TemporaryDirectory(prefix='grace-trial-'))
        process = multiprocessing.get_context('spawn').Process(target=worker, args=(root, args))
        peak = peak_device = 0
        process.start()
        try:
            while process.is_alive():
                require(time.monotonic() < deadline, 'Pilot budget expired')
                require(memory() > 4*t.GIB, 'Host memory pressure')
                status = Path(f'/proc/{process.pid}/status')
                try:
                    rss = max([int(x.split()[1])*1024 for x in status.read_text().splitlines()
                               if x.startswith('VmHWM:')], default=0)
                except FileNotFoundError:
                    break
                peak = max(peak, rss)
                require(peak <= args.host_gib*t.GIB, 'Worker host budget exceeded')
                if args.gpu is not None:
                    used = check_gpu(gpu_state(args.gpu), process.pid)
                    peak_device = max(used, peak_device)
                process.join(.5)
            process.join(1)
            require(process.exitcode == 0 and time.monotonic() < deadline, 'Incomplete diagnostic')
        finally:
            if process.is_alive():
                if os.getpgid(process.pid) == process.pid:
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
                process.join(3)
                if process.is_alive():
                    process.kill()
                    process.join()
            signal.setitimer(signal.ITIMER_REAL, 0)
            t.write(root/'exit.json', dict(status=process.exitcode, elapsed=time.monotonic()-started,
                    seconds_allowed=args.minutes*60, host_limit=args.host_gib*t.GIB, host_peak=peak,
                    device_peak_sampled=peak_device, gpu_uuid_hash=device,
                    cpu_cores=len(os.sched_getaffinity(0)), checkout=checkout))
        require(t.sources() == p.read(root/'protocol.json')['sources'], 'Source changed during diagnostic')
        files = {f.name:p.audit.sha(f) for f in root.glob('*.json')}
        t.write(root/'receipt.json', dict(action=args.action, files=files))
        result = read_completed(root, args.action)
        print(json.dumps(summary(result) if args.gpu is not None else {'input_pairs': 8}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('plan', 'inputs', 'pilot'):
        sub = commands.add_parser(action)
        sub.add_argument('candidate', choices=sorted(t.CANDIDATES))
        if action != 'plan':
            sub.add_argument('--name', required=True)
            sub.add_argument('--host-gib', required=True, type=int)
            sub.add_argument('--minutes', type=int, choices=range(1, 61), default=60, metavar='1..60')
        sub.set_defaults(gpu=None)
        if action == 'pilot':
            sub.add_argument('--inputs', required=True)
            sub.add_argument('--gpu', required=True, type=int)
    args = parser.parse_args()
    if args.action == 'plan':
        _, previous, _ = p.review(followup=True)
        v.review(previous)
        spec = t.protocol(args.candidate, v.screen(previous))
        print(json.dumps(dict(contract=t.CONTRACT, execution=spec['execution'],
            fixtures=[(x['suite'], x['source_index'], x['original_input_visual_tokens']+x['input_text_tokens'])
                      for x in spec['cases']], methods=t.METHODS, source_digest=p.digest(spec['sources']),
            benchmark_authorized=False), indent=2))
        return
    if args.gpu is not None:
        require(args.gpu >= 0, 'Expected one physical GPU index')
        args.gpu = str(args.gpu)
        require(bound_name(args.inputs).is_dir(), 'Missing CPU input comparison')
    try:
        supervise(args)
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == '__main__':
    main()
