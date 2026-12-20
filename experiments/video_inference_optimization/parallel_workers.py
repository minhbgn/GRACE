"""One host lock and two isolated, supervised v1 diagnostic workers."""
from argparse import Namespace
from contextlib import ExitStack, contextmanager
from functools import cache
import fcntl
import multiprocessing
import os
from pathlib import Path
import signal
import tempfile
import time

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.runners import run_video_trial as runner


@cache
def expected_gpu():
    return p.read(p.SMOKE/'gate.json')['environment']['gpu']


def device(gpu, state):
    index, uuid, model, _, total = (s.strip() for s in state['device'].split(','))
    require(index == gpu and uuid.startswith('GPU-') and
            model == expected_gpu(), 'Wrong GPU index or model')
    return dict(uuid=uuid, memory_mib=int(total), model=model)


def cpu_sets(cpus):
    width = min(6, len(cpus)//2)
    require(width >= 4, 'Two workers require at least eight assigned CPUs')
    return [sorted(cpus)[i*width:(i+1)*width] for i in range(2)]


def admission(host_gib):
    require(host_gib > 0 and runner.memory() > (2*host_gib+4)*t.GIB,
            'Insufficient host or cgroup memory for both workers and 4 GiB headroom')


@contextmanager
def allocation(gpus, host_gib):
    """Reserve both devices for this experiment, including the CPU comparisons."""
    with ExitStack() as stack:
        stopped = []
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous = signal.signal(sig, lambda number, frame: stopped.append(number))
            stack.callback(signal.signal, sig, previous)
        lock = stack.enter_context(open(f'/tmp/grace-video-trial-{os.getuid()}.lock', 'a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpus = cpu_sets(os.sched_getaffinity(0))
        admission(host_gib)
        devices = {}
        for gpu in gpus:
            stack.enter_context(runner.gpu_lock(gpu))
            devices[gpu] = device(gpu, runner.ensure_gpu_idle(gpu))
        a, b = devices.values()
        require(a['uuid'] != b['uuid'] and a['memory_mib'] == b['memory_mib'],
                'Expected two distinct, matched GPUs')
        yield devices, dict(zip(gpus, cpus, strict=True)), stopped


def worker(root, args, cpus, uuid, scratch):
    """Only the spawned child changes its affinity, CUDA visibility and scratch paths."""
    os.umask(0o077)
    with (root/'worker.log').open('xb') as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    os.sched_setaffinity(0, cpus)
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'PYTORCH_ALLOC_CONF'):
        os.environ.pop(key, None)
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid if args.action == 'pilot' else '',
                      CUDA_DEVICE_ORDER='PCI_BUS_ID', TOKENIZERS_PARALLELISM='false',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TMPDIR=scratch,
                      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                      TRITON_CACHE_DIR=str(root.parent/'cache'/args.gpu))
    for key, model in [('BASE_MODEL_DIR', 'Qwen3-VL-2B-GRACE-BF16'),
                       ('QAT_W8_MODEL_DIR', 'Qwen3-VL-2B-LoRA-QAT-W8A16')]:
        os.environ.setdefault(key, str(p.ROOT/'models'/model))
    runner.ROOT = root.parent
    runner.worker(root, args)


def cancel(processes):
    """Signal only sessions created by these workers, including during early startup."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for proc in processes:
            if proc.is_alive():
                try:
                    if os.getpgid(proc.pid) == proc.pid:
                        os.killpg(proc.pid, sig)
                    else:
                        os.kill(proc.pid, sig)
                except ProcessLookupError:
                    pass
        for proc in processes:
            proc.join(3 if sig == signal.SIGTERM else None)


def check_stop(stopped, deadline):
    if stopped:
        raise InterruptedError('Operator stop requested')
    if time.monotonic() >= deadline:
        raise TimeoutError('Validation time budget expired')


def expired(*_):
    raise TimeoutError('Validation phase time budget expired')


def phase(root, jobs, action, allocation_info, host_gib, deadline, checkout):
    """Finish the pair before advancing. Only successful workers receive receipts."""
    devices, cpus, stopped = allocation_info
    admission(host_gib)
    started = time.monotonic()
    seconds = min(3600, int(deadline-started))
    require(seconds >= 60, 'Less than a minute left for next phase')
    end = started + seconds
    processes, records = {}, {}
    overlap_samples = 0
    with ExitStack() as stack:
        previous = signal.signal(signal.SIGALRM, expired)
        stack.callback(signal.signal, signal.SIGALRM, previous)
        try:
            for gpu, name in jobs.items():
                check_stop(stopped, end)
                require(device(gpu, runner.ensure_gpu_idle(gpu)) == devices[gpu], 'GPU changed before launch')
                check_stop(stopped, end)
                path = root/(name+'-'+action)
                path.mkdir(mode=0o700, exist_ok=False)
                scratch = stack.enter_context(tempfile.TemporaryDirectory(prefix='grace-video-pair-'))
                args = Namespace(candidate=name, action=action, gpu=gpu, inputs=name+'-inputs')
                uuid = devices[gpu]['uuid']
                proc = multiprocessing.get_context('spawn').Process(
                    target=worker, args=(path, args, cpus[gpu], uuid, scratch))
                proc.start()
                processes[gpu] = proc
                records[gpu] = dict(seconds_allowed=seconds, host_limit=host_gib*t.GIB, host_peak=0,
                                    device_peak_sampled=0, cpu_cores=len(cpus[gpu]), checkout=checkout,
                                    compute_samples=0,
                                    gpu_uuid_hash=p.digest(uuid) if action == 'pilot' else None)
                print(f'GPU {gpu}  {name} {action}  pid {proc.pid}  {path}/worker.log', flush=True)
            active = set(processes)
            # A stalled device query must not extend the running workers' budget.
            signal.setitimer(signal.ITIMER_REAL, max(.001, end-time.monotonic()))
            while active:
                check_stop(stopped, end)
                require(runner.memory() > 4*t.GIB, 'Host memory pressure')
                occupied = 0
                for gpu in list(active):
                    proc = processes[gpu]
                    info = records[gpu]
                    if not proc.is_alive():
                        proc.join()
                        info['elapsed'] = time.monotonic()-started
                        require(proc.exitcode == 0, f'GPU {gpu} {jobs[gpu]} {action} failed, inspect worker.log')
                        active.remove(gpu)
                        continue
                    try:
                        status = Path(f'/proc/{proc.pid}/status').read_text()
                    except FileNotFoundError:
                        continue
                    for line in status.splitlines():
                        if line.startswith('VmHWM:'):
                            info['host_peak'] = max(info['host_peak'], int(line.split()[1])*1024)
                    require(info['host_peak'] <= info['host_limit'], f'GPU {gpu} worker exceeded RAM cap')
                    state = runner.gpu_state(gpu)
                    require(device(gpu, state) == devices[gpu], 'GPU identity drift')
                    used = runner.check_gpu(state, proc.pid if action == 'pilot' else -1)
                    if action == 'pilot':
                        info['device_peak_sampled'] = max(used, info['device_peak_sampled'])
                        if state['processes']:
                            info['compute_samples'] += 1
                            occupied += 1
                overlap_samples += int(occupied == 2)
                if active:
                    time.sleep(.5)
            check_stop(stopped, end)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            cancel(list(processes.values()))
            for gpu, proc in processes.items():
                info = records[gpu]
                info.setdefault('elapsed', time.monotonic()-started)
                info['status'] = proc.exitcode
                info['paired_compute_samples'] = overlap_samples
                path = root/(jobs[gpu]+'-'+action)
                t.write(path/'exit.json', info)
    for gpu, name in jobs.items():
        require(action != 'pilot' or records[gpu]['compute_samples'] > 0,
                f'No worker compute PID observed on GPU {gpu}')
        path = root/(name+'-'+action)
        require(t.sources() == p.read(path/'protocol.json')['sources'], 'Trial source drift')
        t.write(path/'receipt.json', dict(action=action, files={
            f.name:p.audit.sha(f) for f in path.glob('*.json')}))
