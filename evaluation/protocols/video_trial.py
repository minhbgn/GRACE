"""Source-bound, paired diagnostics on four fixed development questions."""
from contextlib import nullcontext
from pathlib import Path
import resource
from threading import Event
from time import perf_counter

from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.protocols.postquant_images import digest, require
from evaluation.protocols.video_trial_inputs import CANDIDATES, REFERENCE, ordered, prepare

CONTRACT = 'grace_video_execution_trial_v1'
FIXTURES = (('tempcompass', 0), ('tempcompass', 21), ('videomme', 14), ('videommmu_comprehension', 172))
METHODS = ('baseline', 'fastv')
ORDER = (('reference', 'candidate'), ('candidate', 'reference'))
GIB = 1024**3


def sources():
    extra = ('protocols/video_trial', 'protocols/video_trial_inputs', 'protocols/video_trial_runtime',
             'protocols/video_trial_profile', 'tests/check_video_trial', 'runners/run_video_trial',
             'audits/export_video_trial', 'protocols/video_protocol', 'workers/video_runtime',
             'audits/export_run_audit')
    return p.sources(followup=True) | v.sources() | {
        f'evaluation/{name}.py': p.audit.sha(p.ROOT / f'evaluation/{name}.py') for name in extra}


def protocol(candidate, frozen):
    cases = []
    for suite, index in FIXTURES:
        manifest = frozen['videos'][suite]
        control, = (row for row in v.job_controls(dict(suite=suite, video_manifest=manifest))
                    if row['source_index'] == index)
        cases.append(dict(suite=suite, **control, prompt_sha256=frozen['video_prompt_hashes'][suite][control['index']]))
    return dict(contract=CONTRACT, candidate=candidate, execution=CANDIDATES[candidate].receipt(),
                reference=REFERENCE.receipt(), sources=sources(), cases=cases,
                seed=42, bf16_retention=1., fastv_retention=.1, output_cap=256,
                fixed_tokens=2, order=[list(pair) for pair in ORDER], quality_pass=False,
                benchmark_authorized=False)


def write(path, data):
    with path.open('xb') as stream:
        stream.write(p.audit.encode(data))


def setup(candidate):
    from evaluation.runners.run_postquant_images import prepare as preflight
    from evaluation.protocols.postquant_video_worker import resolved_rows, rendered_rows
    frozen, _ = preflight(None, p.ORIGINAL, with_video=True, retention=.1, video_only=True, videommmu_50=True)
    spec = protocol(candidate, frozen)
    spec.update(preflight=digest(frozen), environment=frozen['environment'],
                bf16=digest(frozen['bf16_identity']), w8=digest(frozen['model_identity']),
                policy=digest(frozen['policy']), parent_gate=frozen['policy']['w8_gate_sha256'])
    rows = []
    for case in spec['cases']:
        suite = case['suite']
        selected, _ = resolved_rows(suite, frozen['videos'][suite])
        rendered, _ = rendered_rows(suite, selected, frozen['policy'])
        row = rendered[case['index']]
        require(digest(row['prompt']) == case['prompt_sha256'], 'Pilot harness prompt drift')
        rows.append((case, row))
    return spec, frozen, rows


def processor(path):
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    proc.tokenizer.pad_token_id = proc.tokenizer.eos_token_id
    return proc


def check_case(case, meta):
    require(v.sampling(meta) == case['baseline_sampling_identity']
            and meta['visual_tokens'] == case['original_input_visual_tokens']
            and meta['adaptation']['exact_text_tokens'] == case['input_text_tokens']
            and meta['grid'][0] == case['groups'], 'Frozen video geometry or sampling drift')


def cpu_compare(spec, frozen, cases):
    output = {}
    for method in METHODS:
        path = frozen['model_paths'][p.arm(frozen, method)[0]]
        left, right = processor(path), processor(path)
        rows = []
        for case, row in cases:
            print('Comparing inputs', method, case['suite'], case['source_index'], flush=True)
            result = {}
            for proc, name, config in ((left, 'reference', REFERENCE),
                                       (right, 'candidate', CANDIDATES[spec['candidate']])):
                inputs, meta, stats, witness = prepare(proc, row, frozen['policy'], method, config, Event(),
                                                        witness=True, instrument=name == 'candidate')
                check_case(case, meta)
                del inputs
                result[name] = dict(identity=digest(witness), stages=stats)
                if name == 'reference':
                    expected = witness
                else:
                    require(witness == expected, 'CPU input mismatch in ' +
                            str([k for k in expected if expected[k] != witness.get(k)]))
            rows.append(result)
        output[method] = rows
    return output


def load(frozen, method):
    from transformers import GenerationConfig
    from evaluation.protocols.qat_w8_runtime import load_w8
    from evaluation.protocols.token_reduction_runtime import load_model
    path = frozen['model_paths'][p.arm(frozen, method)[0]]
    if method == 'baseline':
        model, audit = load_model(path, False, 'sdpa')
    else:
        model, audit = load_w8(path, 'sdpa', packed=True)
        require(audit['converted_modules'] == 196 and audit['exact_export_reconstruction'] and
                audit['sidecar_sha256'] == frozen['model_identity']['qat_quantized_weights.bin'],
                'Unexpected W8 reconstruction')
    proc = processor(path)
    model.generation_config = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.,
        use_cache=True, eos_token_id=proc.tokenizer.eos_token_id, pad_token_id=proc.tokenizer.pad_token_id)
    return model, audit, proc, processor(path)


def measure(model, audit, method, inputs, case, execution, frozen, limit, *, fixed=False):
    import torch
    from evaluation.protocols.video_trial_runtime import generate
    from evaluation.tests.check_video_fastv_w8 import capture_logits
    from evaluation.tests.check_video_trial import trace_identity
    before = audit['fused_calls']
    torch.cuda.reset_peak_memory_stats()
    features, first = [], []
    def check_output(module, args, output):
        require(torch.isfinite(output).all(), 'Nonfinite generation logits')
        if not first:
            # Synchronize the first greedy decision without retaining its logits.
            output.argmax(-1).item()
            first.append(perf_counter()-started)
    started = perf_counter()
    with model.lm_head.register_forward_hook(check_output), (
            capture_logits(model) if fixed else nullcontext()) as logits:
        ids, trace = generate(model, inputs, method, frozen['policy']['feature_reduction'], execution,
                              cap=2 if fixed else 256, fixed=fixed, limit=limit,
                              capture=features.append if fixed else None)
    peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    calls = audit['fused_calls'] - before
    require(0 < peak <= limit and (calls == 0 if method == 'baseline' else calls > 0),
            'Allocation limit or packed execution failed')
    require(trace['original_input_visual_tokens'] == case['original_input_visual_tokens']
            and trace['input_text_tokens'] == case['input_text_tokens'], 'Prompt token drift')
    if fixed:
        require(len(logits) == ids.numel() == 2 and len(features) == 1, 'Fixed-output coverage')
    else:
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        require((ids.numel() == 256 or int(ids[0, -1]) in eos) and
                not any(x in eos for x in ids[0, :-1].tolist()), 'Natural EOS policy changed')
    identity = trace_identity(method, trace, ids, execution, case['groups'])
    metrics = {k: trace[k] for k in ('vision_and_embedding_seconds', 'staging_seconds_before_decoder',
               'prefill_seconds', 'decode_seconds', 'model_seconds', 'output_text_tokens',
               'input_visual_tokens', 'final_kv_bytes')}
    metrics.update(first_logits_seconds=first[0], peak_allocated=peak, peak_reserved=reserved, packed_calls=calls, identity=identity,
                   selector_seconds=trace.get('selector_seconds', 0.), staging_seconds=trace.get('staging_seconds', 0.))
    return ids, metrics, (features[0], logits) if fixed else None


def gate(root, spec, frozen, cases, receipts, method, worker, limit):
    import torch
    from evaluation.tests.check_video_trial import arithmetic, compare_tensors, kernel_trace
    model, audit, proc, other = worker
    execution = CANDIDATES[spec['candidate']]
    checks = []
    for index, (case, row) in enumerate(cases):
        print('Fixed parity', method, case['suite'], case['source_index'], flush=True)
        check = {}
        for name, cpu, config in [('reference', proc, REFERENCE), ('candidate', other, execution)]:
            inputs, meta, _, witness = prepare(cpu, row, frozen['policy'], method, config, Event(), witness=True)
            check_case(case, meta)
            require(digest(witness) == receipts[method][index][name]['identity'], 'CPU receipt drift')
            inputs = inputs.to('cuda:0')
            with kernel_trace() if index == 1 else nullcontext() as kernels:
                _, metrics, captured = measure(model, audit, method, inputs, case, config, frozen, limit, fixed=True)
            if kernels is not None:
                operators = kernels['operators']
                cache = 'AppendLayer' if config.append_kv else 'DynamicLayer'
                require('trial.'+cache+'.update' in operators, 'Expected KV implementation not observed')
                if method == 'fastv':
                    require(operators['trial.QATW8Linear.forward']['calls'] == metrics['packed_calls'],
                            'Missing traced packed calls')
                metrics['kernels'] = kernels
            check[name] = metrics
            if name == 'reference':
                expected = captured
            else:
                require(metrics['identity'] == check['reference']['identity'], 'Fixed token/selection/cache mismatch')
                check['max_abs'] = compare_tensors(expected, captured, method, same_vision=execution.groups == 1)
                if index == 1 and method == 'fastv':
                    path = Path(frozen['model_paths']['qat_w8'])/'qat_quantized_weights.bin'
                    sidecar = torch.load(path, map_location='cpu', weights_only=True)
                    torch.cuda.reset_peak_memory_stats()
                    summary, records = arithmetic(model, captured[0], sidecar, execution)
                    require(torch.cuda.max_memory_allocated() <= limit, 'W8 diagnostic memory exceeded')
                    write(root/'arithmetic.json', records)
                    check['arithmetic'] = summary
                    del sidecar, records
                del expected
            del inputs, captured
        write(root/f'{method}-fixed-{index}.json', check)
        checks.append(check)
    return checks


def window(frozen, cases, method, worker, limit, execution, expected):
    import torch
    model, audit, proc, other = worker
    results = []

    def build(i, pair, stop):
        case, row = pair
        value = prepare(other if execution.ahead else proc, row, frozen['policy'], method, execution, stop)
        check_case(case, value[1])
        return value

    def consume(i, pair, mode, value, wait):
        case, _ = pair
        start = perf_counter()
        inputs = value[0].to('cuda:0')
        torch.cuda.synchronize()
        transfer = perf_counter() - start
        ids, metrics, _ = measure(model, audit, method, inputs, case, execution, frozen, limit)
        if expected is not None:
            require(metrics['identity'] == expected[i], 'Natural EOS, cache or selection mismatch')
        proc.tokenizer.decode(ids[0], skip_special_tokens=True)
        service = perf_counter()-start
        prep = value[2]['total']
        first = metrics['first_logits_seconds']
        metrics.update(cpu_seconds=prep, wait_seconds=wait, transfer_seconds=transfer,
                       ttft_seconds=wait+transfer+first, request_seconds=wait+service,
                       serial_service_seconds=prep+service, cpu_stages=value[2],
                       host_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        results.append(metrics)

    torch.cuda.synchronize()
    start = perf_counter()
    ordered(cases, build, consume, ahead=execution.ahead)
    return dict(seconds=perf_counter()-start, rows=results)


def run_method(root, spec, frozen, cases, receipts, method, limit):
    import torch
    started = perf_counter()
    worker = load(frozen, method)
    executions = dict(reference=REFERENCE, candidate=CANDIDATES[spec['candidate']])
    profile = perf_counter()
    checks = gate(root, spec, frozen, cases, receipts, method, worker, limit)
    overhead = perf_counter()-profile
    rounds = []
    expected = None
    for i, order in enumerate(ORDER):
        pair = {}
        for name in order:
            print('Natural EOS', method, i+1, name, flush=True)
            # Reset unused allocator blocks symmetrically outside each timed window.
            torch.cuda.empty_cache()
            result = window(frozen, cases, method, worker, limit, executions[name], expected)
            current = [r['identity'] for r in result['rows']]
            if expected is None:
                expected = current
            pair[name] = result
            write(root/f'{method}-{i}-{name}.json', result)
        rounds.append(pair)
    return dict(setup_seconds=profile-started, diagnostic_seconds=overhead,
                wall_seconds=perf_counter()-started, checks=checks, rounds=rounds)
