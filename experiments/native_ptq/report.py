"""Single deterministic EXP-025 review derived from verified stage payloads."""
from statistics import median
from evaluation.protocols.video_trial import GIB
from . import study


def render(state, records):
    plan, status, decision = state['plan'], state['exit'], state['decision']
    lines = [
        '# EXP-025 · Native decoder PTQ on released BF16 SFT', '',
        f"{plan['method']}. Full retention, B+C2+D, batch one, seed 42, 2 fps, BF16 SDPA, 512 rows. "
        'Fast is the trained EXP-023 W8A16 control. Accuracy pending. No answer import or training. '
        'Native W4A4 unavailable in this Triton path.', '',
        f"Supervised {status['elapsed']/3600:.3f} h including setup, "
        f"sampled peak {status['device_peak_sampled']/GIB:.3f} GiB, host peak {status['host_peak']/GIB:.3f} GiB. "
        f"Exit {status['status']}.", '',
    ]
    if state['failure']:
        lines.append(f"**Incomplete ({state['failure']}). No timing decision.**")
    else:
        lines.append(f"**{decision['outcome']}** · Projection screen {decision['screen']}.")
    if records:
        screen = records[0]['data']
        lines.extend(['', '## Projection screen', '',
                      f"Packed 196 modules in {screen['pack_seconds']:.3f} s. "
                      'Signed INT8 operands, full-width INT32 accumulation, FP32 rescaling and BF16 output. '
                      'One measured first-layer group × 28 estimates a decoder chunk. '
                      'Component medians are diagnostic and do not sum to a request time.', '',
                      '| Path | Full chunk ms | All ten tails ms | One decode step ms |',
                      '|---|---:|---:|---:|'])
        for arm, rows in screen['groups'].items():
            ms = [28*median(row['ms']) for row in rows]
            lines.append(f'| {arm} | {ms[0]:.3f} | {sum(ms[1:-1]):.3f} | {ms[-1]:.3f} |')
        lines += ['', '| K×N | Tile | Encode µs | Dot and rescale µs | Direct total µs |',
                  '|---|---|---:|---:|---:|']
        for shape, cfg in screen['screen']['choices'].items():
            trial = next(x for x in screen['trials'][shape] if x['config'] == cfg)
            values = ' | '.join(f'{1000*median(trial[k]):.2f}' for k in ('encode','scaled_dot','total'))
            lines.append(f'| {shape} | {cfg} | {values} |')
        if screen['launches']:
            lines += ['', f"Untimed CUDA launch counts for one shared layer {screen['launches']}."]
        if not screen['screen']['proceed']:
            lines += ['', 'Skipped video timing. EXP-025V remains required.']
    for stage in records:
        if stage['stage'] == 'gate':
            g = stage['data']
            lines += ['', f"Exact two-step {g['case']} check against {g['reference']}. "
                      f"Dispatch {g['dispatch']}. Verified {len(g['cubins'])} kernel binaries."]
    data = [r['data'] for r in records if r['stage'] == 'round']
    if data:
        lines += ['', '## Matched natural requests', '',
                  'Walls include preparation through drain. Loading, tuning, probes and fixed generation are separate. '
                  'Short, medium and long columns give summed decoder prefill by suite in seconds.', '',
                  '| Order | Arm | Wall s | req/h | TempCompass | VideoMME | MMMU 172 | Vision s | Wait s | Decode s | Mean TTFT s | Tokens | Alloc / reserved GiB | Fixed tok/s |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in data:
            windows = [w for w in arm['windows'] if not w['fixed']]
            seconds = sum(w['seconds'] for w in windows)
            natural = [r for w in windows for r in w['rows']]
            fixed = [r for w in arm['windows'] if w['fixed'] for r in w['rows']]
            prefill = ' | '.join(f"{sum(r['prefill'] for r in w['rows']):.3f}" for w in windows)
            sums = {k: sum(r[k] for r in natural) for k in ('vision','wait','decode','ttft','steps')}
            alloc, reserved = [max(r[k] for r in natural)/GIB for k in ('peak','reserved')]
            rate = sum(r['steps']-1 for r in fixed)/sum(r['decode'] for r in fixed)
            lines.append(f"| {arm['number']} | {arm['arm']} | {seconds:.3f} | {36000/seconds:.2f} | "
                         f"{prefill} | {sums['vision']:.3f} | {sums['wait']:.3f} | {sums['decode']:.3f} | "
                         f"{sums['ttft']/10:.3f} | {sums['steps']} | {alloc:.3f} / {reserved:.3f} | {rate:.2f} |")
        if decision:
            lines += ['', 'Require ≥1.02× against both controls and ≥1 GiB lower allocation on 172 '
                      'in each order with matching lengths. Ten requests give pilot evidence only.', '']
            for i, r in enumerate(decision['rounds'], 1):
                ratios = ', '.join(f'{k} {v:.3f}×' for k, v in r['prefill_vs_bf16'].items())
                lines.append(f'- Order {i} prefill speedup over BF16 by suite, {ratios}.')
                lines.append(f"- Order {i} throughput {r['vs_bf16']:.5f}× BF16 and {r['vs_fast']:.5f}× fast. "
                             f"Saved {r['gib_saved']:.4f} GiB ({r['gib_saved']-1.271484375:+.4f} vs EXP-024). "
                             f"Matched lengths {r['matched_steps']}.")
    lines += ['', '## Provenance', '', '[Manifest](manifest.json) binds the model and input receipts, '
              'pipeline, source files, arithmetic and stage hashes. Private assets remain on the asset machine.', '']
    for name, repo in sorted(state['run']['checkouts'].items()):
        lines.append(f"- {name} `{repo['source_commit']}` (dirty {repo['dirty']})")
    if state['device']:
        env = state['device']['environment']
        lines.append(f"- {env['gpu']}, Torch {env['torch']}, CUDA {env['cuda']}, Triton {env['triton']}")
    return '\n'.join(lines)+'\n'
