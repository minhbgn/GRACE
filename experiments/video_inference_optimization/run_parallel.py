"""Run the video inference comparisons in pairs on two allocated A100s."""
import argparse
import json
import sys
from pathlib import Path
import time

from evaluation.audits import export_video_trial as trial
from evaluation.protocols import gpu_job_queue, postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from experiments.video_inference_optimization import parallel_workers as workers, run_validation as single

CONTRACT = 'grace_video_inference_two_gpu_v3'
V2_CONTRACT = 'grace_video_inference_two_gpu_v2'
V2_CONTROLLER = '018c9e0c5735a00e789467b353418348ed72876b30745e065045a178160f7260'
V1_CONTRACT = 'grace_video_inference_two_gpu_v1'
V1_CONTROLLER = 'f7170b3f7b0d29dff1e4ac2abcb4f4386a38be934ab3053367bb4283710fffd2'
# Keep dependent shapes on the same device. Each column has its own reference profile.
PAIRS = (('reader', 'threads-2'), ('threads-4', 'indexed-2'),
         ('indexed-4', 'resize-2'), ('resize-4', 'vision-buffers'),
         ('features', 'boundary'), ('append-kv', 'mask'),
         ('prefill-1024', 'vision-2'), ('prefill-2048', 'vision-4'))
audit = p.audit


def sources():
    return dict(single.sources(), controller=audit.sha(Path(__file__)),
                supervisor=audit.sha(Path(workers.__file__)), gpu_queue=audit.sha(Path(gpu_job_queue.__file__)))


def valid_sources(state):
    expected = sources()
    if state['contract'] in (V1_CONTRACT, V2_CONTRACT):
        first = state['contract'] == V1_CONTRACT
        expected.update(controller=V1_CONTROLLER if first else V2_CONTROLLER,
                        launcher=single.V1_LAUNCHER if first else single.V2_LAUNCHER,
                        trial=p.digest(trial.previous_sources(t.sources())))
    return state['contract'] in (CONTRACT, V1_CONTRACT, V2_CONTRACT) and state['sources'] == expected


def schedule(gpus, names):
    require(len(gpus) == 2 and gpu_job_queue.gpu_indices(','.join(gpus)) == gpus, 'Specify two distinct physical GPUs')
    selected = single.selection(names, None)
    pairs = []
    seen = set()
    for pair in PAIRS:
        jobs = {gpu:name for gpu, name in zip(gpus, pair, strict=True) if name in selected}
        for gpu, name in jobs.items():
            require(name not in single.PROFILE or gpu in seen, f'Include an earlier reference profile on GPU {gpu}')
            seen.add(gpu)
        if jobs:
            pairs.append(jobs)
    require(sum(map(len, pairs)) == len(selected), 'Candidate schedule drift')
    return pairs


def plan(args):
    require(args.host_gib > 0, 'Expected a positive per-worker host budget')
    pairs = schedule(args.gpus, args.candidates)
    base = single.plan(argparse.Namespace(candidates=args.candidates, reviewed_vision_4=None))
    return dict(base, contract=CONTRACT, sources=sources(), gpus=args.gpus, pairs=pairs,
                host_gib_per_worker=args.host_gib, required_free_gib_exclusive=2*args.host_gib+4,
                minimum_assigned_cpus=8, timing='concurrent_independent_workers')


def check_binding(state, gpu, name, report, bindings):
    require(report['protocol']['candidate'] == name and
            report['exit']['gpu_uuid_hash'] == state['uuid_hashes'][gpu], 'Candidate or GPU mismatch')
    require(all(report[key]['host_limit'] == state['host_gib_per_worker']*t.GIB
                and report[key]['cpu_cores'] == len(state['cpus'][gpu]) for key in ('exit', 'cpu_exit')),
            'Worker allocation mismatch')
    require(report['exit']['compute_samples'] > 0 and
            0 <= report['exit']['paired_compute_samples'] <= report['exit']['compute_samples'],
            'Missing worker GPU samples')
    pair = next(i for i, jobs in enumerate(state['pairs']) if jobs.get(gpu) == name)
    overlap = report['exit']['paired_compute_samples']
    require(bindings['overlap'].setdefault(pair, overlap) == overlap, 'Inconsistent GPU overlap samples')
    inputs = single.input_binding(report)
    bindings.setdefault('inputs', inputs)
    shared = p.digest([inputs, report['device']])
    require(bindings.setdefault('shared', shared) == shared, 'Model, data, device type or protocol drift')
    costs = bindings['costs'].setdefault(gpu, single.reference_costs(report))
    if name in single.PROFILE:
        single.require_cost(costs, name, legacy=state['contract'] == V1_CONTRACT)


def read_prefix(state, attempt):
    """Revalidate the v1 admission failure without editing or rerunning its accepted pairs."""
    root = single.attempt(attempt)
    result = audit.safe(root, 'result.json')
    old = p.read(result)
    require(old['contract'] == V1_CONTRACT and valid_sources(old), 'Unexpected previous sources')
    require(old['sources']['trial'] == state['sources']['trial'],
            'Cannot mix profiler versions. Use the original v2 checkout for v1 recovery.')
    count = old['completed_pairs']
    require(old['status'] == 'incomplete' and old['phase'] == 'admission' and old['failure_type'] == 'ValueError'
            and 0 < count < len(old['pairs']) and old['pair'] == count+1
            and set(old['pairs'][count].values()) <= set(single.PROFILE),
            'Expected a v1 stop before the KV/mask pair')
    require(all(state[key] == old[key] for key in ('gpus', 'pairs', 'candidates', 'fixtures', 'methods',
                'host_gib_per_worker', 'timing', 'quality_pass', 'benchmark_authorized')),
            'Restore the previous schedule, GPU order and host limit')
    require(p.read(audit.safe(root, 'allocation.json')) == dict(cpus=old['cpus'], uuid_hashes=old['uuid_hashes']),
            'Previous allocation drift')
    bindings = dict(costs={}, overlap={})
    receipts = {}
    for jobs in old['pairs'][:count]:
        for gpu, name in jobs.items():
            data = single.validate_pair(root, name)
            check_binding(old, gpu, name, data, bindings)
            receipts[name] = receipt_identity(data)
    for gpu, name in old['pairs'][count].items():
        single.require_cost(bindings['costs'][gpu], name)
    prior = dict(contract=old['contract'], sources=old['sources'], result_sha256=audit.sha(result),
                 checkouts=old['checkouts'], elapsed_seconds=old['elapsed_seconds'], cpus=old['cpus'],
                 uuid_hashes=old['uuid_hashes'], completed_pairs=count, receipts=receipts)
    print(f'Validated {len(receipts)} previous comparisons. Next pair {count+1}/{len(old["pairs"])}.',
          file=sys.stderr, flush=True)
    return prior, bindings, old['include_lookahead']


def receipt_identity(data):
    return p.digest([data['cpu_evidence'], data['evidence']])


def verify(folder):
    require(not folder.is_symlink(), 'Symlink bundle')
    manifest = audit.safe(folder, 'manifest.json')
    total = manifest.stat().st_size
    require(total <= audit.MAX_FILE, 'Oversized manifest')
    state = p.read(manifest)
    require(valid_sources(state)
            and state['timing'] == 'concurrent_independent_workers'
            and state['quality_pass'] is False and state['benchmark_authorized'] is False,
            'Parallel contract or source drift')
    gpus = state['gpus']
    pairs = schedule(gpus, state['candidates'])
    completed = state['completed_pairs']
    require(pairs == state['pairs'] and type(completed) is int and 0 <= completed <= len(pairs)
            and state['status'] == ('complete' if completed == len(pairs) else 'incomplete'),
            'Invalid parallel coverage')
    prior = state.get('prior')
    if prior:
        count = prior['completed_pairs']
        require(state['contract'] in (CONTRACT, V2_CONTRACT) and prior['contract'] == V1_CONTRACT and valid_sources(prior)
                and prior['sources']['trial'] == state['sources']['trial']
                and 0 < count <= completed and prior['uuid_hashes'] == state['uuid_hashes']
                and set(prior['receipts']) == {n for jobs in pairs[:count] for n in jobs.values()}
                and audit.HEX.fullmatch(prior['result_sha256']), 'Invalid prior comparison provenance')
    if completed:
        hashes = [state['uuid_hashes'][gpu] for gpu in gpus]
        a, b = [state['cpus'][gpu] for gpu in gpus]
        require(len(set(hashes)) == 2 and all(audit.HEX.fullmatch(h) for h in hashes)
                and 4 <= len(a) == len(b) <= 6 and len(set(a+b)) == len(a+b), 'GPU or CPU allocation drift')
    jobs = [(gpu, pair[gpu]) for pair in pairs[:completed] for gpu in gpus if gpu in pair]
    if state['include_lookahead']:
        jobs.append((None, 'lookahead'))
    require(set(state['files']) == {name+'.json' for _, name in jobs}
            and {f.name for f in folder.iterdir()} == {'manifest.json', *state['files']},
            'Incorrect parallel inventory')
    bindings = dict(costs={}, overlap={})
    for gpu, name in jobs:
        path = audit.safe(folder, name+'.json')
        size = path.stat().st_size
        total += size
        require(size <= audit.MAX_FILE and total <= audit.MAX_TOTAL and
                state['files'][path.name] == dict(bytes=size, sha256=audit.sha(path)), 'Bad transfer size or hash')
        report = p.read(path)
        single.check_report(name, report, historical=state['contract'] != CONTRACT)
        if gpu is not None:
            if prior and name in prior['receipts']:
                require(receipt_identity(report) == prior['receipts'][name], 'Previous receipt changed')
                check_binding(dict(state, cpus=prior['cpus']), gpu, name, report, bindings)
            else:
                check_binding(state, gpu, name, report, bindings)
        for method, summary in report['summary'].items():
            speed = summary['paired_speedup']
            print(f"{'GPU '+gpu if gpu else 'prior'} {name:16} {method:8} "
                  f"{speed['minimum']:.3f}–{speed['maximum']:.3f}x  "
                  f"peak allocated {summary['peak_allocated_delta_gib']:+.2f} GiB  "
                  f"reserved {summary['peak_reserved_delta_gib']:+.2f} GiB")
    print(state['status'], sum(map(len, pairs[:completed])), '/', len(state['candidates']), 'new comparisons')
    return state


def export(root):
    state = p.read(audit.safe(root, 'result.json'))
    require(state['sources'] == sources() and state['contract'] == CONTRACT,
            'Source drift before export. Use the original checkout for historical attempts.')
    folder = audit.safe(p.ROOT, Path('reports/video_inference_optimization') / audit.default_bundle_name(root))
    folder.mkdir(parents=True, exist_ok=False)
    files = {}
    names = [name for pair in state['pairs'][:state['completed_pairs']] for name in pair.values()]
    if state['include_lookahead']:
        names.append('lookahead')
    for name in names:
        if name == 'lookahead':
            prior = audit.safe(single.LEGACY, audit.component(state['include_lookahead']))
            data = trial.read_completed(prior, 'pilot')
        else:
            require(name in single.DEFAULT, 'Unexpected parallel candidate')
            if name in state.get('prior', {}).get('receipts', {}):
                previous = single.attempt(state['prior_attempt'])
                require(audit.sha(audit.safe(previous, 'result.json')) == state['prior']['result_sha256'],
                        'Previous result changed')
                data = single.validate_pair(previous, name)
                require(receipt_identity(data) == state['prior']['receipts'][name], 'Previous receipt changed')
            else:
                data = single.validate_pair(root, name)
        require(data['protocol']['candidate'] == name, 'Mismatched trial')
        path = folder/(name+'.json')
        t.write(path, single.curated(data))
        files[path.name] = dict(bytes=path.stat().st_size, sha256=audit.sha(path))
    state.pop('prior_attempt', None)
    t.write(folder/'manifest.json', dict(state, files=files, include_lookahead=bool(state['include_lookahead'])))
    verify(folder)
    print('Review bundle', folder, flush=True)
    return folder


def execute(root, state, allocation, deadline, prefix=None):
    devices, cpus, stopped = allocation
    state.update(cpus=cpus, uuid_hashes={g:p.digest(d['uuid']) for g,d in devices.items()})
    t.write(root/'allocation.json', dict(cpus=cpus, uuid_hashes=state['uuid_hashes']))
    bindings = dict(costs={}, overlap={})
    inputs = None
    if prefix:
        prior, bindings = prefix
        inputs = bindings['inputs']
        require(prior['uuid_hashes'] == state['uuid_hashes'], 'Restore the original physical GPUs')
        state.update(prior=prior, completed_pairs=prior['completed_pairs'])
    start = state['completed_pairs']
    for i, jobs in enumerate(state['pairs'][start:], start+1):
        state.update(pair=i, phase='admission')
        for gpu, name in jobs.items():
            if name in single.PROFILE:
                single.require_cost(bindings['costs'][gpu], name)
        for action in ('inputs', 'pilot'):
            state['phase'] = action
            workers.check_stop(stopped, deadline)
            require(sources() == state['sources'], 'Source drift before dispatch')
            print(f"Pair {i}/{len(state['pairs'])} {action} {jobs}", flush=True)
            workers.phase(root, jobs, action, allocation, state['host_gib_per_worker'], deadline,
                          state['checkouts']['GRACE'])
            require(sources() == state['sources'], 'Source drift during phase')
            state['phase'] = action+'-validation'
            for gpu, name in jobs.items():
                if action == 'inputs':
                    data = trial.read_completed(audit.safe(root, name+'-inputs'), 'inputs')
                    require(data['protocol']['candidate'] == name, 'Wrong CPU comparison')
                    current = single.input_binding(data)
                    if inputs is None:
                        inputs = current
                    require(current == inputs, 'Input drift before GPU execution')
                else:
                    data = single.validate_pair(root, name)
                    check_binding(state, gpu, name, data, bindings)
            if action == 'inputs':
                print('Verified 8 input pairs per candidate', flush=True)
        state['completed_pairs'] = i
        print(f"Pair {i}/{len(state['pairs'])} verified, "
              f"both GPU PIDs observed in {bindings['overlap'][i-1]} polls", flush=True)
        if len(jobs) == 2 and not bindings['overlap'][i-1]:
            print('Warning: no overlapping GPU processes observed in this pair', flush=True)
    state.update(status='complete', phase='finished')


def run(args):
    started = time.monotonic()
    require(args.host_gib > 0 and args.minutes > 0, 'Expected positive budgets')
    state = plan(args)
    state.update(minutes=args.minutes, include_lookahead=args.include_lookahead, status='incomplete',
                 completed_pairs=0, phase='allocation', checkouts={})
    for repo, path in [('Distillation', p.ROOT.parent.parent), ('GRACE', p.ROOT), ('LLMC', p.ROOT.parent/'LLMC')]:
        checkout = audit.checkout_identity(path)
        state['checkouts'][repo] = dict(head=checkout['head'], dirty=checkout['dirty'])
    prefix = None
    if getattr(args, 'continue_from', None):
        prior, bindings, lookahead = read_prefix(state, args.continue_from)
        require(not args.include_lookahead or args.include_lookahead == lookahead, 'Lookahead attempt changed')
        prefix = prior, bindings
        state.update(prior_attempt=args.continue_from, include_lookahead=lookahead)
    if state['include_lookahead']:
        prior = trial.read_completed(audit.safe(single.LEGACY, audit.component(state['include_lookahead'])), 'pilot')
        require(prior['protocol']['candidate'] == 'lookahead', 'Expected original lookahead pilot')
    root = single.attempt(args.name)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    print('Private attempt', root, flush=True)
    t.write(root/'plan.json', state)
    try:
        with workers.allocation(args.gpus, args.host_gib) as allocation:
            execute(root, state, allocation, started+args.minutes*60, prefix)
    except (Exception, KeyboardInterrupt) as error:
        state['failure_type'] = type(error).__name__
        state['failed_exits'] = {}
        if state['phase'] in ('inputs','pilot'):
            for name in state['pairs'][state['pair']-1].values():
                path = audit.safe(root, name+'-'+state['phase']+'/exit.json')
                if path.is_file():
                    state['failed_exits'][name] = audit.curate(p.read(path))
        raise
    finally:
        state['elapsed_seconds'] = time.monotonic()-started
        t.write(root/'result.json', state)
        export(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('plan', 'run'):
        sub = commands.add_parser(action)
        sub.add_argument('--gpus', required=True, type=gpu_job_queue.gpu_indices, metavar='INDEX,INDEX')
        sub.add_argument('--host-gib', required=True, type=int, help='Worker RSS limit per GPU')
        sub.add_argument('--continue-from', metavar='V1_ATTEMPT', help='Verify and carry forward pairs before the v1 KV admission stop')
        sub.add_argument('--candidates', nargs='+', choices=single.DEFAULT, default=single.DEFAULT)
        if action == 'run':
            sub.add_argument('--name', required=True)
            sub.add_argument('--minutes', required=True, type=int, help='Shared wall time in minutes')
            sub.add_argument('--include-lookahead', metavar='OLD_PILOT')
    commands.add_parser('export').add_argument('name')
    commands.add_parser('verify').add_argument('folder', type=Path)
    args = parser.parse_args()
    if args.action == 'plan':
        state = plan(args)
        if args.continue_from:
            state['prior'], _, _ = read_prefix(state, args.continue_from)
            state['pending_pairs'] = state['pairs'][state['prior']['completed_pairs']:]
        print(json.dumps(state, indent=2))
    elif args.action == 'run':
        run(args)
    elif args.action == 'verify':
        verify(args.folder)
    else:
        export(single.attempt(args.name))


if __name__ == '__main__':
    main()
