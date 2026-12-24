"""Deterministic, public-safe summary derived from verified numeric records."""
from statistics import median
from evaluation.protocols.video_trial import GIB
from . import study


def render(state, records):
    plan, status = state['plan'], state['exit']
    decision = state['decision']
    lines = ['# EXP-024 · W8 video feasibility', '',
             'Full retention, B+C2+D, seed 42, batch one, 2 fps, 512-position chunks, BF16 SDPA. '
             'The ten natural requests include preparation, waits, output decoding and drain. '
             'Fixed-32 diagnostics and profiles are separate. No scoring or training.', '',
             'BF16 is released SFT. Fast is EXP-023 W8A16. Tail adds masked partial rows. '
             'A8 uses integer full chunks, masked W8A16 tails and the original single-row decoder.', '',
             f"Completed stages {len(records)}. Supervised time {status['elapsed']:.1f} s "
             f"({status['elapsed']/3600:.3f} h). Sampled GPU peak {status['device_peak_sampled']/GIB:.2f} GiB. "
             f"Host peak {status['host_peak']/GIB:.2f} GiB.", '']
    if state['failure']:
        lines += [f"**Incomplete attempt ({state['failure']}). No target decision.**", '']
    elif decision:
        lines += ['## Decision', '', 'Both orders must reach 1.02× throughput against BF16 and fast '
                  'with ≥1 GiB lower peak allocation on Video-MMMU 172 and matching natural output lengths.', '',
                  '| Candidate | Decision | Round | vs BF16 | vs fast | vs tail | Seconds above target | GiB saved | Same lengths |',
                  '|---|---|---|---|---|---|---|---|---|']
        for arm, outcome in decision['candidates'].items():
            for i, r in enumerate(outcome['rounds'], 1):
                lines.append(f"| {arm} | {outcome['outcome']} | {i} | {r['vs_bf16']:.5f} | {r['vs_fast']:.5f} | "
                             f"{r['vs_tail']:.5f} | {r['gap_s']:.3f} | {r['gib_saved']:.4f} | {r['matched_steps']} |")
        passed = decision['candidates'].get('a8', {}).get('outcome') == 'pilot_target'
        lines += ['', ('A8 clears this timing pilot. Review scored quality separately before considering QAT.'
                       if passed else 'No demonstrated A8 case for retraining on this implementation.'), '']
    windows = [r['data'] for r in records if r['stage'] == 'round']
    if windows:
        lines += ['## Natural windows and separate fixed decode rate', '',
                  '| Round | Arm | s | req/h | Wait s | Vision s | Prefill s | Decode s | Mean TTFT s | Tokens | Peak alloc/res GiB | Fixed tok/s |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for row in windows:
            ws = row['windows']
            seconds = sum(w['seconds'] for w in ws if w['fixed'] is None)
            natural = [r for w in ws if w['fixed'] is None for r in w['rows']]
            fixed = [r for w in ws if w['fixed'] for r in w['rows']]
            sums = {k: sum(r[k] for r in natural) for k in ('wait','vision','prefill','decode','ttft','steps')}
            peaks = [max(r[k] for r in natural)/GIB for k in ('peak','reserved')]
            rate = sum(r['steps']-1 for r in fixed)/sum(r['decode'] for r in fixed)
            lines.append(f"| {row['number']} | {row['arm']} | {seconds:.3f} | {36000/seconds:.2f} | "
                         f"{sums['wait']:.3f} | {sums['vision']:.3f} | {sums['prefill']:.3f} | {sums['decode']:.3f} | "
                         f"{sums['ttft']/10:.3f} | {sums['steps']} | {peaks[0]:.3f}/{peaks[1]:.3f} | {rate:.2f} |")
        lines += ['', 'Per-suite natural seconds in TempCompass / VideoMME / Video-MMMU order', '']
        for row in windows:
            values = ' / '.join(f"{w['seconds']:.3f}" for w in row['windows'] if w['fixed'] is None)
            lines.append(f"- Round {row['number']} {row['arm']}   {values}")
        if decision:
            lines += ['', 'Pooled throughput and natural digest agreement with fast across both rounds', '']
            reference = [r['identity'] for row in windows if row['arm'] == 'fast'
                         for w in row['windows'] if w['fixed'] is None for r in w['rows']]
            for arm in study.ARMS:
                blocks = [w for row in windows if row['arm'] == arm for w in row['windows'] if w['fixed'] is None]
                if blocks:
                    rows = [r for w in blocks for r in w['rows']]
                    matches = sum(r['identity'] == ref for r, ref in zip(rows, reference, strict=True))
                    rate = len(rows)*3600/sum(w['seconds'] for w in blocks)
                    lines.append(f"- {arm}   {rate:.2f} requests/h, {matches}/{len(rows)} matching digests.")
            for arm, outcome in decision['candidates'].items():
                minimum = min(r['gib_saved'] for r in outcome['rounds'])
                lines.append(f"- {arm}   minimum allocation saving {minimum:.4f} GiB "
                             f"({minimum-1.271484375:+.4f} GiB relative to EXP-023).")
    lines += ['', '## Diagnostics', '', 'CUDA projection, attention and KV samples are inclusive and may overlap. '
              'Stream spans include host dispatch gaps. Copy times cover one isolated temporal group.', '']
    for record in records:
        stage, d = record['stage'], record['data']
        if stage == 'diagnostic':
            v = d['vision']
            lines.append(f"- {d['arm']} on 172, one group GPU {v['group_cuda_us']/1000:.3f} ms "
                         f"including {v['group_copy_us']/1000:.3f} ms reported memcpy.")
            for extra in (False, True):
                runs = [r for r in v['runs'] if r['extra'] == extra]
                if runs:
                    times = [median(r[k] for r in runs) for k in ('wall','thread','stream_ms')]
                    lines.append(f"- {d['arm']} {'with added guards' if extra else 'as loaded'}, "
                                 f"median wall {times[0]:.3f} s, host thread {times[1]:.3f} s, stream {times[2]:.1f} ms.")
            for tr in d['traces']:
                ops = tr['operators']
                attention = sum(op['device_us'] for k,op in ops.items() if k.startswith('aten::_scaled_dot_product'))
                lines.append(f"- {d['arm']} VideoMME 14 chunk {tr['chunk']}, projections "
                             f"{study.base.profile_us(tr,tr['chunk'])/1000:.3f} ms, SDPA {attention/1000:.3f} ms, "
                             f"KV update {ops['cache.update']['device_us']/1000:.3f} ms.")
        elif stage == 'tune':
            s = d['screen']
            integer = 'unavailable' if s['integer_ms'] is None else f"{s['integer_ms']:.3f} ms"
            lines += ['', '## Projection screen', '',
                      f"**{s['reason']}**. Weighted median costs per full chunk are {s['fast_ms']:.3f} ms "
                      f"for fast and {integer} for A8. The ten tail estimates sum to {s['old_tail_ms']:.3f} ms "
                      f"before masking and {s['new_tail_ms']:.3f} ms after. These synthetic activation estimates "
                      'exclude shared attention and cache work. Scaling and BF16 store are fused into the dot.', '']
            for shape, row in sorted(d['results'].items()):
                win = next((r for r in row['trials'] if r['config'] == s['choices'].get(shape)), None)
                if win:
                    lines.append(f"- {shape} INT8 MMA {win['config']}, activation {median(row['quant'])*1000:.2f} µs, "
                                 f"scaled dot {median(win['scaled_dot'])*1000:.2f} µs, separately timed total "
                                 f"{median(win['total'])*1000:.2f} µs, scratch {row['workspace']} bytes.")
                else:
                    lines.append(f"- {shape} has no eligible integer configuration.")
            lines += ['', '## Fixed checks', '', 'Tail requires W8 output and cache identity. A8 differences '
                      'are descriptive. Its arithmetic is checked against an independent grouped oracle.', '']
        elif stage == 'gate':
            lines.append(f"- {d['arm']} {d['case']}, digest agreement {d['control']==d['fast']}, "
                         f"maximum logit difference {max(c['max_abs'] for c in d['logits']):.5g}, "
                         f"integer calls {d['integer']}, masked calls {d['tails']}.")
    lines += ['', '## Provenance', '', f"Protocol `{plan['contract']}`. [Manifest](manifest.json) includes model, "
              'video, runtime, policy and source identities. Raw predictions and assets stay private.', '']
    for name, repo in sorted(state['run']['checkouts'].items()):
        lines.append(f"- {name} `{repo['source_commit']}` (dirty {repo['dirty']})")
    if state['device']:
        env = state['device']['environment']
        lines.append(f"- {env['gpu']}, Torch {env['torch']}, CUDA {env['cuda']}, Triton {env['triton']}")
    return '\n'.join(lines)+'\n'
