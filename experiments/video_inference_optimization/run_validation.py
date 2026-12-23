"""Run paired video diagnostics serially, with one private attempt and one review bundle."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time

from evaluation.audits import export_video_trial as trial
from evaluation.protocols import postquant_images as p, postquant_videos as v, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.runners import run_video_trial as runner

CONTRACT = 'grace_video_inference_optimization_v3'
V2_CONTRACT = 'grace_video_inference_optimization_v2'
V2_LAUNCHER = '77b9d25df2862c9abb62eb18f878d4c271f74ebd8227e2752c8c2bd81d9459f4'
V1_CONTRACT = 'grace_video_inference_optimization_v1'
V1_LAUNCHER = '921120537838b0b905bdb309e21911cf0c24bd6c217e18b3fb49968849b044c4'
HERE = Path(__file__).resolve().parent
LEGACY = p.EXP / 'outputs/video_trials'
DEFAULT = ('reader', 'threads-2', 'threads-4', 'indexed-2', 'indexed-4', 'resize-2', 'resize-4',
           'vision-buffers', 'features', 'boundary', 'append-kv', 'mask',
           'prefill-1024', 'prefill-2048', 'vision-2', 'vision-4')
ALL = (*DEFAULT, 'vision-8')
PARENTS = {'prefill-2048': 'prefill-1024', 'vision-4': 'vision-2', 'vision-8': 'vision-4'}
PROFILE = {'append-kv': 'trial.DynamicLayer.update', 'mask': 'trial.chunk_attention_mask'}
audit = p.audit


def attempt(name):
    return audit.safe(HERE, Path('outputs') / audit.component(name))


def sources():
    return dict(launcher=audit.sha(Path(__file__)), trial=p.digest(t.sources()))


def selection(names, reviewed):
    require(names and len(set(names)) == len(names) and set(names) <= set(ALL), 'Invalid candidate list')
    require(('vision-8' in names) == bool(reviewed), 'vision-8 requires --reviewed-vision-4 ATTEMPT')
    for name, parent in PARENTS.items():
        if name in names and name != 'vision-8':
            require(parent in names, f'Include {parent} before {name}')
    ordered = [name for name in ALL if name in names]
    require(ordered[0] not in PROFILE, 'Include an earlier comparison to measure reference KV and mask costs')
    return ordered


def plan(args):
    names = selection(args.candidates, args.reviewed_vision_4)
    with redirect_stdout(sys.stderr):
        _, previous, _ = p.review(followup=True)
    v.review(previous)
    spec = t.protocol(names[0], v.screen(previous))
    return dict(contract=CONTRACT, sources=sources(), candidates=names, methods=list(t.METHODS),
                fixtures=[[c['suite'], c['source_index'], c['original_input_visual_tokens']+c['input_text_tokens']]
                          for c in spec['cases']], input_pairs_per_candidate=len(t.METHODS)*len(t.FIXTURES),
                max_phase_minutes=60, quality_pass=False, benchmark_authorized=False)


def validate_pair(root, name):
    cpu = trial.read_completed(audit.safe(root, name+'-inputs'), 'inputs')
    gpu = trial.read_completed(audit.safe(root, name+'-pilot'), 'pilot')
    require(gpu['protocol']['candidate'] == name and cpu['protocol'] == gpu['protocol']
            and cpu['inputs'] == gpu['inputs'], 'Mismatched CPU and GPU receipts')
    gpu['cpu_exit'] = cpu['exit']
    gpu['cpu_evidence'] = cpu['evidence']
    return gpu


def input_binding(data):
    spec = data['protocol']
    return p.digest([spec[k] for k in ('sources', 'cases', 'preflight', 'bf16', 'w8', 'policy', 'parent_gate')]
                    + [[row['reference']['identity'] for row in data['inputs'][m]] for m in t.METHODS])


def binding(data):
    return p.digest([input_binding(data), data['device'], data['exit']['gpu_uuid_hash']])


def reference_costs(data):
    ops = data['fastv']['checks'][1]['reference']['kernels']['operators']
    return {name: ops.get(key, {}) for name, key in PROFILE.items()}


def require_cost(costs, name, *, legacy=False):
    """An observed scope may have only device time. Never sum overlapping clocks."""
    scope = costs[name]
    cpu = scope.get('cpu_us')
    if legacy:
        require(trial.positive(cpu), 'Missing v1 reference CPU time for '+name)
        return
    calls, device = scope.get('calls'), scope.get('device_us', 0)
    require(type(calls) is int and calls > 0 and
            all(type(value) in (int, float) and 0 <= value < float('inf') for value in (cpu, device))
            and (cpu > 0 or device > 0),
            f'Missing measured reference cost for {name}: {PROFILE[name]} '
            f'calls={calls}, cpu_us={cpu}, device_us={device}')
    print(f'{name} reference {PROFILE[name]} calls={calls} cpu_us={cpu:.3f} device_us={device:.3f}',
          file=sys.stderr, flush=True)


def valid_sources(state):
    expected = sources()
    if state['contract'] in (V1_CONTRACT, V2_CONTRACT):
        expected.update(launcher=V1_LAUNCHER if state['contract'] == V1_CONTRACT else V2_LAUNCHER,
                        trial=p.digest(trial.previous_sources(t.sources())))
    return state['contract'] in (CONTRACT, V1_CONTRACT, V2_CONTRACT) and state['sources'] == expected


def curated(data):
    report = audit.curate(data)
    for key in ('cpu_exit', 'exit'):
        if key in data and 'checkout' in data[key]:
            report[key]['checkout']['source_commit'] = data[key]['checkout']['head']
    report['protocol']['candidate'] = data['protocol']['candidate']
    report['protocol']['order'] = [list(pair) for pair in t.ORDER]
    report['summary'] = trial.summary(data)
    return report


def check_report(name, report, *, historical=False):
    spec = report['protocol']
    expected = trial.expected_protocol(name, spec, historical=historical)
    require(all(spec[k] == value for k, value in expected.items()), 'Wrong trial configuration or sources')
    trial.validate_inputs(report['inputs'])
    for key in (['exit'] if name == 'lookahead' else ['cpu_exit', 'exit']):
        status = report[key]
        require(status['status'] == 0 and 0 < status['elapsed'] <= status['seconds_allowed'] <= 3600
                and 0 < status['host_peak'] <= status['host_limit'], 'Invalid exit or resource usage')
    device = report['device']
    require(device['limit'] == min(36*t.GIB, int(.9*device['total'])) and
            0 < report['exit']['device_peak_sampled'] < .9*device['total'], 'Device limit drift')
    for method in t.METHODS:
        trial.validate_method(method, report[method], spec, report['device']['limit'])
    require(report['summary'] == trial.summary(report), 'Paired summary drift')


def verify(folder):
    require(not folder.is_symlink(), 'Symlink bundle')
    manifest = p.read(audit.safe(folder, 'manifest.json'))
    require(valid_sources(manifest)
            and manifest['quality_pass'] is False and manifest['benchmark_authorized'] is False,
            'Unexpected experiment or source drift')
    names = selection(manifest['candidates'], manifest.get('reviewed_vision_4'))
    completed = manifest['completed']
    require(names == manifest['candidates'] and completed == names[:len(completed)]
            and manifest['status'] == ('complete' if completed == names else 'incomplete'),
            'Invalid completion coverage')
    if 'vision-8' in names:
        require(audit.HEX.fullmatch(manifest['vision_4_evidence']), 'Missing reviewed vision evidence')
    expected = completed + (['lookahead'] if manifest['include_lookahead'] else [])
    require(set(manifest['files']) == {name+'.json' for name in expected}
            and {f.name for f in folder.iterdir()} == {'manifest.json', *manifest['files']},
            'Invalid bundle inventory')
    identity = costs = None
    total = (folder/'manifest.json').stat().st_size
    require(total <= audit.MAX_FILE, 'Manifest exceeds size limit')
    for name in expected:
        path = audit.safe(folder, name+'.json')
        size = path.stat().st_size
        total += size
        require(size <= audit.MAX_FILE and total <= audit.MAX_TOTAL
                and manifest['files'][path.name] == dict(bytes=size, sha256=audit.sha(path)),
                'Invalid transfer size or hash')
        data = p.read(path)
        check_report(name, data, historical=manifest['contract'] != CONTRACT)
        if name != 'lookahead':
            if identity is None:
                identity, costs = binding(data), reference_costs(data)
            require(identity == binding(data), 'Inconsistent device, model, data or protocol')
            if name in PROFILE:
                require_cost(costs, name, legacy=manifest['contract'] == V1_CONTRACT)
        for method in t.METHODS:
            summary = data['summary'][method]
            speed = summary['paired_speedup']
            print(f"{name:16} {method:8} {speed['minimum']:.3f}–{speed['maximum']:.3f}x  "
                  f"peak allocated {summary['peak_allocated_delta_gib']:+.2f} GiB  "
                  f"reserved {summary['peak_reserved_delta_gib']:+.2f} GiB")
    print(manifest['status'], len(completed), '/', len(names), 'new comparisons')
    return manifest


def export(root):
    state = p.read(audit.safe(root, 'result.json'))
    require(state['sources'] == sources() and state['contract'] == CONTRACT,
            'Source drift before export. Use the original checkout for historical attempts.')
    folder = audit.safe(p.ROOT, Path('reports/video_inference_optimization') / audit.default_bundle_name(root))
    folder.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in state['completed'] + (['lookahead'] if state['include_lookahead'] else []):
        if name == 'lookahead':
            data = trial.read_completed(audit.safe(LEGACY, audit.component(state['include_lookahead'])), 'pilot')
        else:
            require(name in ALL, 'Unknown trial')
            data = validate_pair(root, name)
        require(data['protocol']['candidate'] == name, 'Wrong candidate')
        path = folder / (name+'.json')
        t.write(path, curated(data))
        files[path.name] = dict(bytes=path.stat().st_size, sha256=audit.sha(path))
    # Local attempt names and arbitrary error text stay private.
    manifest = dict(state, files=files, include_lookahead=bool(state['include_lookahead']),
                    reviewed_vision_4=bool(state['reviewed_vision_4']))
    t.write(folder/'manifest.json', manifest)
    verify(folder)
    print('Review bundle', folder, flush=True)
    return folder


def phase(args, name, action, deadline):
    remaining = int((deadline-time.monotonic()) // 60)
    require(remaining >= 1, 'Overall time budget exhausted')
    runner.supervise(argparse.Namespace(
        action=action, candidate=name, name=name+'-'+action, inputs=name+'-inputs',
        gpu=str(args.gpu) if action == 'pilot' else None, minutes=min(60, remaining),
        host_gib=args.host_gib))
    require(time.monotonic() < deadline, 'Overall time budget expired')


def run(args):
    started = time.monotonic()
    require(args.gpu >= 0 and args.host_gib > 0 and args.minutes > 0, 'Invalid GPU, host or time budget')
    state = plan(args)
    state.update(minutes=args.minutes, host_gib=args.host_gib, gpu=args.gpu,
                 include_lookahead=args.include_lookahead, reviewed_vision_4=args.reviewed_vision_4,
                 completed=[], status='incomplete')
    state['checkouts'] = {}
    for repo, path in [('Distillation', p.ROOT.parent.parent), ('GRACE', p.ROOT), ('LLMC', p.ROOT.parent/'LLMC')]:
        checkout = audit.checkout_identity(path)
        state['checkouts'][repo] = dict(source_commit=checkout['head'], dirty=checkout['dirty'])
    if args.include_lookahead:
        prior = trial.read_completed(audit.safe(LEGACY, audit.component(args.include_lookahead)), 'pilot')
        require(prior['protocol']['candidate'] == 'lookahead', 'Expected original lookahead attempt')
    if args.reviewed_vision_4:
        prior = validate_pair(attempt(args.reviewed_vision_4), 'vision-4')
        state['vision_4_evidence'] = p.digest(prior['evidence'])
    root = attempt(args.name)
    require(runner.ROOT == root, 'Use the experiment module to bind the private output directory')
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    t.write(root/'plan.json', state)
    deadline = started + args.minutes*60
    costs = identity = inputs = None
    try:
        for name in state['candidates']:
            state.update(current=name, phase='admission')
            if name in PROFILE:
                require_cost(costs, name)
            for action in ('inputs', 'pilot'):
                state['phase'] = action
                require(sources() == state['sources'], 'Sources changed between phases')
                print('Starting', name, action, flush=True)
                phase(args, name, action, deadline)
                if action == 'inputs':
                    cpu = trial.read_completed(audit.safe(root, name+'-inputs'), 'inputs')
                    require(cpu['protocol']['candidate'] == name, 'Wrong input comparison')
                    if inputs is None:
                        inputs = input_binding(cpu)
                    require(inputs == input_binding(cpu), 'Input or protocol drift before GPU phase')
            state['phase'] = 'validation'
            data = validate_pair(root, name)
            if identity is None:
                identity, costs = binding(data), reference_costs(data)
            require(identity == binding(data), 'Device, model, data or protocol changed')
            state['completed'].append(name)
        state.update(status='complete', phase='finished')
    except (Exception, KeyboardInterrupt) as error:
        state['failure_type'] = type(error).__name__
        if state.get('phase') in ('inputs', 'pilot'):
            path = audit.safe(root, state['current']+'-'+state['phase']+'/exit.json')
            if path.is_file():
                state['failed_exit'] = audit.curate(p.read(path))
        raise
    finally:
        state['elapsed_seconds'] = time.monotonic()-started
        t.write(root/'result.json', state)
        export(root)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('plan', 'run'):
        sub = commands.add_parser(action)
        sub.add_argument('--candidates', nargs='+', choices=ALL, default=DEFAULT)
        sub.add_argument('--reviewed-vision-4', metavar='ATTEMPT')
        if action == 'run':
            sub.add_argument('--name', required=True)
            sub.add_argument('--gpu', type=int, required=True)
            sub.add_argument('--host-gib', type=int, required=True)
            sub.add_argument('--minutes', type=int, required=True, help='Overall execution budget including CPU checks')
            sub.add_argument('--include-lookahead', metavar='OLD_PILOT')
    commands.add_parser('export').add_argument('name')
    commands.add_parser('verify').add_argument('folder', type=Path)
    return parser.parse_args()


if __name__ in ('__main__', '__mp_main__'):
    args = arguments()
    if args.action == 'run':
        # Both the supervisor and its spawned worker resolve the CPU receipt here.
        # Leave the v1 source hashes and the original lookahead export path intact.
        runner.ROOT = attempt(args.name)
    if __name__ == '__main__':
        if args.action == 'plan':
            print(json.dumps(plan(args), indent=2))
        elif args.action == 'verify':
            verify(args.folder)
        elif args.action == 'export':
            export(attempt(args.name))
        else:
            run(args)
