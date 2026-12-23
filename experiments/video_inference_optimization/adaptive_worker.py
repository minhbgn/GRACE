"""Asset-machine worker. All output receipts are numeric or fixed vocabulary."""
from contextlib import nullcontext
import gc
import os
from pathlib import Path
import resource
from threading import Event
from time import perf_counter

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.protocols.video_trial_inputs import ordered, prepare
from . import adaptive as a


def log(message):
    print(message, flush=True)


def setup():
    from evaluation.runners.run_postquant_images import prepare as preflight
    from evaluation.protocols.postquant_video_worker import resolved_rows, rendered_rows
    frozen, _ = preflight(None, p.ORIGINAL, with_video=True, retention=.1, video_only=True, videommmu_50=True)
    require(a.fixtures(frozen) == a.controls(), 'Preflight fixture drift')
    rows = {}
    for suite in sorted({case['suite'] for case in a.controls().values()}):
        selected, _ = resolved_rows(suite, frozen['videos'][suite])
        rendered, _ = rendered_rows(suite, selected, frozen['policy'])
        for k, case in a.controls().items():
            if case['suite'] == suite:
                row = rendered[case['index']]
                require(p.digest(row['prompt']) == case['prompt_sha256'], 'Rendered prompt drift')
                rows[k] = row
    return frozen, rows


def route(method):
    # Model selection is independent of decoder selection. Dense W8 uses the
    # same full-retention geometry and cache checks as the BF16 decoder.
    return 'baseline' if method == 'unpruned_w8' else method


def measure(worker, method, inputs, case, config, policy, limit, fixed):
    import torch
    from evaluation.protocols.video_trial_runtime import generate
    from evaluation.tests.check_video_fastv_w8 import capture_logits
    from evaluation.tests.check_video_trial import trace_identity
    model, audit, _, _ = worker
    _, execution, _ = a.split(config)
    decoder = route(method)
    before = audit['fused_calls']
    torch.cuda.reset_peak_memory_stats()
    features, first = [], []

    def check_output(module, args, output):
        require(torch.isfinite(output).all(), 'Nonfinite logits')
        if not first:
            output.argmax(-1).item()
            first.append(perf_counter()-started)

    started = perf_counter()
    with model.lm_head.register_forward_hook(check_output), (
            capture_logits(model) if fixed else nullcontext()) as logits:
        ids, trace = generate(model, inputs, decoder, policy['feature_reduction'], execution,
                              cap=2 if fixed else 256, fixed=fixed, limit=limit,
                              capture=features.append if fixed else None)
    calls = audit['fused_calls'] - before
    peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    require(0 < peak <= limit and (calls == 0 if method == 'baseline' else calls > 0),
            'Allocation or packed execution failed')
    require(trace['original_input_visual_tokens'] == case['original_input_visual_tokens']
            and trace['input_text_tokens'] == case['input_text_tokens'], 'Prompt drift')
    if fixed:
        require(len(logits) == ids.numel() == 2 and len(features) == 1, 'Fixed coverage')
    else:
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        require((ids.numel() == 256 or int(ids[0, -1]) in eos) and
                not any(x in eos for x in ids[0, :-1].tolist()), 'Natural EOS drift')
    identity = trace_identity(decoder, trace, ids, execution, case['groups'])
    events = [dict(layer=e['score_layer'], before=e['input_visual_tokens'], after=e['output_visual_tokens'],
                   clusters=len(e['recycled_groups']), recycled=e.get('recycled_source_tokens', 0))
              for e in trace.get('selection_events', [])]
    metrics = {k: trace[k] for k in ('vision_and_embedding_seconds', 'staging_seconds_before_decoder',
               'prefill_seconds', 'decode_seconds', 'model_seconds', 'output_text_tokens',
               'input_visual_tokens', 'final_kv_bytes')}
    metrics.update(first_logits_seconds=first[0], peak_allocated=peak, peak_reserved=reserved,
                   packed_calls=calls, identity=identity, events=events,
                   selector_seconds=trace.get('selector_seconds', 0.), staging_seconds=trace.get('staging_seconds', 0.))
    return ids, metrics, (features[0], logits) if fixed else None


class Trial:
    def __init__(self, root, frozen, rows, limit):
        self.root, self.frozen, self.rows, self.limit = root, frozen, rows, limit
        self.worker = self.method = None
        self.policy = frozen['policy']
        self.expected = {}

    def build(self, name, k, stop, witness=False):
        cpu, _, ahead = a.split(a.BY_NAME[name])
        proc = self.worker[3 if ahead else 2]
        value = prepare(proc, self.rows[k], self.policy, route(self.method), cpu, stop, witness=witness)
        t.check_case(a.controls()[k], value[1])
        return value

    def inputs(self, name, keys):
        result = []

        def consume(i, k, mode, value, wait):
            identity = p.digest(value[3])
            require(self.expected.setdefault(k, identity) == identity, f'CPU parity failed for {k}')
            result.append(dict(case=k, identity=identity, seconds=value[2]['total']))

        ordered(keys, lambda i, k, stop: self.build(name, k, stop, True), consume,
                ahead=a.BY_NAME[name].ahead)
        return result

    def fixed(self, k, names, profile):
        import torch
        from evaluation.tests.check_video_trial import arithmetic, compare_tensors, kernel_trace
        check = dict(case=k, rows=[])
        # The CPU witness has already checked all configurations. Run one fixed
        # comparison per distinct model path on the exact same input.
        inputs, _, _, witness = self.build('A', k, Event(), True)
        require(p.digest(witness) == self.expected[k], 'Input changed before fixed gate')
        inputs = inputs.to('cuda:0')
        for name in names:
            config = a.BY_NAME[name]
            with kernel_trace() if profile else nullcontext() as kernels:
                _, row, captured = measure(self.worker, self.method, inputs, a.controls()[k],
                                            config, self.policy, self.limit, True)
            check['rows'].append(dict(row, config=name))
            if name == 'A':
                expected = captured
            else:
                require(row['identity'] == check['rows'][0]['identity'], 'Fixed ID/selection/cache mismatch')
                check['max_abs'] = compare_tensors(expected, captured, self.method, same_vision=True)
                # Absolute maxima alone cannot establish a combined relative/absolute tolerance.
                check['scaled_logit_error'] = [
                    ((x.float()-y.float()).abs() / (1 + y.float().abs())).max().item()
                    for x, y in zip(expected[1], captured[1], strict=True)]
            if profile:
                check['kernels'] = kernels
                for op in ('trial.DynamicLayer.update', 'trial.QATW8Linear.forward', 'trial.chunk_attention_mask'):
                    info = kernels['operators'][op]
                    log(f"[fastv A] {op} calls={info['calls']} CPU={info['cpu_us']:.2f}us "
                        f"device={info['device_us']:.2f}us")
                path = Path(self.frozen['model_paths']['qat_w8'])/'qat_quantized_weights.bin'
                sidecar = torch.load(path, map_location='cpu', weights_only=True)
                torch.cuda.reset_peak_memory_stats()
                summary, records = arithmetic(self.worker[0], captured[0], sidecar, config)
                require(torch.cuda.max_memory_allocated() <= self.limit, 'Arithmetic memory pressure')
                t.write(self.root/'arithmetic.json', records)
                check['arithmetic'] = summary
        return check

    def window(self, name, block, keys):
        import torch
        rows = []
        config = a.BY_NAME[name]

        def consume(i, k, mode, value, wait):
            start = perf_counter()
            inputs = value[0].to('cuda:0')
            torch.cuda.synchronize()
            transfer = perf_counter()-start
            ids, row, _ = measure(self.worker, self.method, inputs, a.controls()[k],
                                   config, self.policy, self.limit, False)
            self.worker[2].tokenizer.decode(ids[0], skip_special_tokens=True)
            service = perf_counter()-start
            require(self.natural.setdefault(k, row['identity']) == row['identity'],
                    f'Natural generation, selection or cache mismatch at {k}')
            row.update(case=k, cpu_seconds=value[2]['total'], wait_seconds=wait, transfer_seconds=transfer,
                       ttft_seconds=wait+transfer+row['first_logits_seconds'], request_seconds=wait+service,
                       host_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            rows.append(row)

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        start = perf_counter()
        ordered(keys, lambda i, k, stop: self.build(name, k, stop), consume, ahead=config.ahead)
        return dict(block=block, config=name, seconds=perf_counter()-start, rows=rows)

    def run(self, job):
        import torch
        method = job['method']
        if self.method != method:
            self.worker = None
            gc.collect()
            torch.cuda.empty_cache()
            self.method, self.expected, self.natural = method, {}, {}
            # Check the CPU path before allocating this model on the device.
            path = self.frozen['model_paths'][p.arm(self.frozen, method)[0]]
            self.worker = (None, None, t.processor(path), t.processor(path))
        prefix = f"[{method} {job['stage']}]"
        blocks = {b: [a.key(*pair) for pair in a.BLOCKS[b]] for b in job['blocks']}
        inputs = {}
        for name in a.input_paths(job):
            log(f'{prefix} CPU parity {a.describe(a.BY_NAME[name])}')
            inputs[name] = [row for keys in blocks.values() for row in self.inputs(name, keys)]
        if self.worker[0] is None:
            self.worker = t.load(self.frozen, method)
        checks = []
        paths = a.fixed_paths(job)
        if paths:
            for keys in blocks.values():
                for k in keys:
                    log(f"{prefix} fixed warmup {' vs '.join(paths)} {k}")
                    checks.append(self.fixed(k, paths, method == 'fastv' and job['stage'] == 'A'))
        rounds = []
        for number, order in enumerate(job['orders'], 1):
            windows = []
            for name in order:
                for block, keys in blocks.items():
                    log(f'{prefix} round {number}/2 {block} {a.describe(a.BY_NAME[name])}')
                    window = self.window(name, block, keys)
                    windows.append(window)
                    log(f"{prefix} {name} {window['seconds']:.3f}s  "
                        f"{3600*len(keys)/window['seconds']:.2f} questions/GPU-hour")
            rounds.append(windows)
        return dict(inputs=inputs, checks=checks, rounds=rounds)
