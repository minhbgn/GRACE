"""Replay the staged decisions from bounded numeric payloads, including interrupted attempts."""
from pathlib import Path
import re

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.protocols.video_fastv_contract import require_environment
from experiments.video_inference_optimization.adaptive_audit import identity, inventory, numeric, positive
from . import study

audit = p.audit


def validate(state, records):
    require(set(state) == {'plan', 'run', 'device', 'exit', 'decision', 'failure', 'files'}
            and state['plan'] == study.plan(state['plan']['backend']), 'Invalid plan or source drift')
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
        require(set(device) == {'limit', 'total', 'gpu_uuid_hash', 'identities', 'environment', 'packages', 'assets'}
                and set(ids) == {'preflight', 'videos', 'policy', 'bf16', 'w8', 'gate'}
                and all(identity(v) for v in ids.values()) and identity(device['gpu_uuid_hash'])
                and all(ids[k] == v for k, v in state['plan']['identities'].items())
                and 0 < device['limit'] == min(int(.9*device['total']), 36*t.GIB)
                and device['environment'] == expected
                and device['packages'] == p.read(p.SMOKE/'protocol.json')['environment']['packages'],
                'Runtime or identity mismatch')
        assets = device['assets']
        ext = assets['extension']
        require(set(assets) == {'local', 'release', 'extension'}
                and set(assets['local']) == {'model.safetensors', 'config.json', 'run_summary.json',
                                             'launch_recipe.json', 'qat_quantized_weights.bin'}
                and set(assets['release']) == {'model.safetensors', 'config.json', 'awq_quantized_modules.json'}
                and all(identity(v) for k in ('local', 'release') for v in assets[k].values())
                and (ext is None if state['plan']['backend'] == 'triton' else
                     ext and set(ext) == {'version', 'sha256'} and identity(ext['sha256'])
                     and re.fullmatch(r'[A-Za-z0-9.+_-]{1,64}', ext['version'])), 'AWQ asset receipt drift')
    failure = state['failure']
    result = study.replay(state['plan'], records, device['limit'] if device else 0, failure is not None)
    if failure is not None:
        require(failure in {'timeout', 'interrupted', 'worker', 'supervisor'} and state['decision'] is None,
                'Invalid incomplete receipt')
    else:
        require(device and status['status'] == 0 and status['compute_samples'] > 0 and result == state['decision']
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
    print('Verified', len(records), 'stages', state['failure'] or state['decision']['action'], flush=True)
    return state


def export(root):
    state, records = payloads(root, True)
    folder = audit.safe(p.ROOT, Path('reports/awq_speed') / audit.default_bundle_name(root))
    folder.mkdir(parents=True, exist_ok=False)
    for name, record in zip(sorted(state['files']), records, strict=True):
        t.write(folder/name, record)
    t.write(folder/'manifest.json', state)
    with (folder/'summary.md').open('xb') as stream:
        stream.write(render(state, records).encode())
    verify(folder)
    print('Review bundle', folder, flush=True)
    return folder


def render(state, records):
    decision = state['decision']
    lines = ['# EXP-023B and EXP-024B · AWQ video speed', '',
             f"Backend selection **{state['plan']['backend']}**. Completed {len(records)} stages in "
             f"{state['exit']['elapsed']/60:.1f} supervised minutes.",
             'One A100, B+C2+D, batch one, full retention, BF16 SDPA. Each window covers six '
             'TempCompass requests and VideoMME 14, including preparation, inference and drain. '
             'Natural output and fixed 32-token windows are separate. No quality measurement.', '']
    if state['failure']:
        lines.append(f"**Incomplete ({state['failure']}). No speed decision.**")
        return '\n'.join(lines)+'\n'
    lines += ['## EXP-024B · End-to-end', '',
              'BF16 is the released SFT checkpoint. Local is our W4 QAT export. Release is the '
              'authors’ W4G128-AWQ snapshot. Only release_cuda uses the authors’ fused extension.', '',
              '| Order | Checkpoint and kernel | Output | Seconds | Requests/s | Vision s | Prefill s | Decode s | Output tokens | Peak allocated GiB |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for i, group in enumerate(decision['rounds'], 1):
        for arm in state['plan']['rounds'][i-1]:
            for mode in study.MODES:
                r = group[arm][mode]
                lines.append(f"| {i} | {arm} | {mode} | {r['seconds']:.3f} | {r['requests_s']:.5f} | "
                             f"{r['vision']:.3f} | {r['prefill']:.3f} | {r['decode']:.3f} | "
                             f"{sum(r['lengths'])} | {r['peak_gib']:.3f} |")
    lines += ['', '## Throughput ratios', '',
              'Ratios above one favor the named arm. Reference is BF16 except for cuda_vs_triton, '
              'which holds the release weights fixed. Target requires 1.02× natural throughput, '
              'equal per-request lengths and lower peak allocation in both orders.', '',
              '| Arm | Natural × (1 / 2) | Fixed × (1 / 2) | Matched lengths | GiB saved (1 / 2) | Verdict | Target |',
              '|---|---|---|---|---|---|---|']
    for name, result in decision['comparisons'].items():
        x, y = result['pairs']
        lines.append(f"| {name} | {x['natural']:.4f} / {y['natural']:.4f} | "
                     f"{x['fixed32']:.4f} / {y['fixed32']:.4f} | {x['same_lengths'] and y['same_lengths']} | "
                     f"{x['saved_gib']:.3f} / {y['saved_gib']:.3f} | {result['verdict']} | {result['target']} |")
    lines += ['', '## EXP-023B · AWQ projection checks', '',
              'Weighted sums of median CUDA event times on synthetic inputs, in ms per decoder pass. '
              'These estimates exclude vision, attention and cache work.', '',
              '| Order | Arm | Decode M=1 | Partial M=67 | Full M=512 | Worst relative L2 |',
              '|---|---|---:|---:|---:|---:|']
    for record in records:
        rows = record['data']['micro']
        if rows:
            i, arm = record['stage'].split('-', 1)
            cost = study.micro_summary(rows)
            lines.append(f"| {i} | {arm} | {cost['1']:.3f} | {cost['67']:.3f} | {cost['512']:.3f} | "
                         f"{max(r['relative_l2'] for r in rows):.5f} |")
    lines += ['', '## Output and cache checks', '',
              'Repeated within each arm across orders — ' + ', '.join(
                  f"{arm} {decision['repeatable'][arm]}" for arm in state['plan']['rounds'][0]) + '.']
    matches = decision['same_weight_trace_matches']
    if matches:
        lines.append(f"Release CUDA and Triton output and cache hashes matched on {matches[0]}/14 "
                     f"and {matches[1]}/14 requests. This check does not measure accuracy.")
    advice = dict(continue_EXP025='The fused release was slower in both orders. Continue to EXP-025.',
                  review_W4_runtime='The fused release matched or beat BF16. Review same-weight kernel timings before EXP-025.',
                  inconclusive='Check output lengths, repeatability and speed directions. Hold the decision.',
                  fused_unmeasured='Both W4 models ran on Triton. The fused deployment decision remains open.')
    lines += ['', '## Next step', '', advice[decision['action']],
              'Both W4 paths use the same AWQ layout. These timings cannot establish a W8 packing effect.', '']
    return '\n'.join(lines)
