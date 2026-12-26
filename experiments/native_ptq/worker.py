"""A100-only manual pilot. Reuse video preparation, dense generation and cache validation."""
from contextlib import ExitStack, nullcontext
from time import perf_counter

import torch
from evaluation.protocols import video_pipeline as video
from evaluation.protocols.postquant_images import require
from evaluation.protocols.qat_w8_runtime import _guard_linear_precision
from evaluation.protocols.video_trial_inputs import ordered
from experiments.packed_w8_speed import backend as old
from experiments.packed_w8_speed.diagnostics import samples
from experiments.packed_w8_speed.worker import Study as Pilot
from experiments.video_inference_optimization import adaptive as a
from experiments.video_inference_optimization.adaptive_worker import log
from . import arithmetic, backend, calibration, study


def capture(model, probe):
    """Freeze a real first-layer BF16 projection workload for every backend."""
    values = {}
    layers = old.projections(model)[:7]

    def collect(layer, args):
        if layer not in values:
            values[layer] = args[0]

    with ExitStack() as stack:
        for layer in layers:
            stack.enter_context(layer.register_forward_pre_hook(collect))
        probe()
    xs = [values[m] for m in layers]
    require(xs[0] is xs[1] is xs[2] and xs[4] is xs[5], 'Model graph no longer shares inputs')
    result = [xs[i].reshape(512, -1).contiguous().clone() for i in (0, 3, 4, 6)]
    require([x.shape[1] for x in result] == [2048, 2048, 2048, 6144]
            and all(x.dtype == torch.bfloat16 and torch.isfinite(x).all() for x in result),
            'Unexpected first-layer input')
    return result


def arguments(inputs, m):
    q, o, gate, down = [x[:m] for x in inputs]
    return q, q, q, o, gate, gate, down


def tune(model, inputs):
    from triton.runtime.errors import OutOfResources
    from .kernels import encode, project
    trials = {}
    for layer, x in zip(old.projections(model)[:7], arguments(inputs, 512), strict=True):
        if layer.name in trials:
            continue
        rows = trials[layer.name] = []
        a8, r = encode(x)
        q, s = arithmetic.codes(x)
        require(torch.equal(a8, q) and torch.equal(r, s), 'Activation code mismatch')
        expected = arithmetic.reference(x, layer.qweight, layer.scales, layer.bias)
        quant = samples(lambda: encode(x))
        for cfg in study.CONFIGS:
            try:
                actual, compiled = project(a8, r, layer, cfg)
                digest = backend.proof(compiled)
                require(torch.equal(actual, expected), 'Integer GEMM mismatch')
                rows.append(dict(config=cfg, exact=True, signed_mma=True, cubin=digest, encode=quant,
                                 scaled_dot=samples(lambda: project(a8, r, layer, cfg)),
                                 total=samples(lambda: project(*encode(x), layer, cfg))))
            except OutOfResources:
                rows.append(dict(config=cfg, failure='resources'))
    return trials


def groups(model, inputs, plan, audit=None):
    """One entire layer's seven projections, with input conversion inside the event interval."""
    layers = old.projections(model)[:7]
    rows = []
    for m in [512, *plan['tails'], 1]:
        xs = arguments(inputs, m)

        def invoke():
            return [layer(x) for layer, x in zip(layers, xs, strict=True)]

        before = sum(audit[k] for k in audit if k.startswith('encode_')) if audit is not None else 0
        actual = invoke()
        require(all(torch.isfinite(y).all() for y in actual), 'Invalid projection')
        row = dict(rows=m, finite=True)
        if audit is not None:
            row['encodes'] = sum(audit[k] for k in audit if k.startswith('encode_')) - before
            for layer, x, y in zip(layers, xs, actual, strict=True):
                # Full shape verified during tuning. Cover the start and masked boundary here.
                idx = [0, m-1]
                ref = arithmetic.reference(x[idx], layer.qweight, layer.scales, layer.bias)
                require(torch.equal(y[idx], ref), 'Projection boundary mismatch')
            row['exact'] = True
        row['ms'] = samples(invoke)
        rows.append(row)
    return rows


def kernel_trace(model, inputs):
    """One untimed layer. Reject unexpected launch counts or a missing native kernel."""
    from torch.profiler import ProfilerActivity, profile
    layers = old.projections(model)[:7]
    xs = arguments(inputs, 512)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for layer, x in zip(layers, xs, strict=True):
            layer(x)
        torch.cuda.synchronize()
    events = [e for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA]
    return {name: sum(e.count for e in events if name in e.key and e.device_time_total > 0)
            for name in ('_encode', '_w8a8')}


def counts(audit):
    return {k: audit[k] for k in study.expected_counts([], [])}


def delta(audit, before):
    return {k: audit[k]-v for k, v in before.items()}


class Study(Pilot):
    def load(self, arm):
        require(arm in study.ARMS, 'Unknown arm')
        super().load('bf16' if arm == 'ptq' else arm)
        model, audit, processor, producer = self.worker
        if arm == 'ptq':
            if self.norms:
                for (norm, _), weight in zip(calibration.groups(model), self.norms, strict=True):
                    norm.weight.copy_(weight)
            audit = backend.install(model, self.packed)
            self.worker = model, audit, processor, producer
        # The learned W8 loader already protects its floating point linears.
        if arm != 'fast':
            for layer in model.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer._w8_allow_fp16 = False
                    layer.register_forward_pre_hook(_guard_linear_precision, with_kwargs=True)
        require(all(m.config._attn_implementation == 'sdpa' for m in
                    (model.model.language_model, model.model.visual))
                and model.lm_head.weight.dtype == model.model.language_model.embed_tokens.weight.dtype
                == next(model.model.visual.parameters()).dtype == torch.bfloat16, 'BF16 interface drift')

    def bind(self, arm, mode='shared'):
        model, audit = self.worker[:2]
        if arm == 'fast':
            return old.optimized(model, audit, self.plan['winners'], old.PRECISION)
        if arm == 'ptq':
            return backend.dispatch(model, self.choices, mode)
        return nullcontext()

    def screen(self):
        self.load('bf16')
        case = study.base.PROBES[0]
        witnesses = self.inputs(self.pipeline.name, [case])
        inputs = capture(self.worker[0], lambda: self.probe(case, self.input(case)))
        results = {'bf16': groups(self.worker[0], inputs, self.plan)}
        start = perf_counter()
        self.norms = calibration.fold(self.worker[0], self.stats) if self.stats else []
        self.packed, digest = backend.pack(self.worker[0], self.norms)
        pack_seconds = perf_counter() - start
        self.load('fast')
        with self.bind('fast'):
            results['fast'] = groups(self.worker[0], inputs, self.plan)
        self.load('ptq')
        trials = tune(self.worker[0], inputs)
        self.choices = study.select(trials)
        launches = {}
        if len(self.choices) == len(study.SHAPES):
            for mode in ('independent', 'shared'):
                with self.bind('ptq', mode):
                    results[mode] = groups(self.worker[0], inputs, self.plan, self.worker[1])
                    if mode == 'shared':
                        launches = kernel_trace(self.worker[0], inputs)
        else:
            results = {}
        data = dict(packed_sha256=digest, pack_seconds=pack_seconds, modules=len(self.packed),
                    inputs=witnesses, groups=results, trials=trials, launches=launches)
        data['screen'] = study.screen(data, self.plan)
        return data

    def gate(self, case):
        from evaluation.protocols.video_trial_runtime import generate
        from evaluation.tests.check_video_fastv_w8 import capture_logits
        from evaluation.tests.check_video_trial import trace_identity, compare_tensors
        model, audit = self.worker[:2]
        witnesses = self.inputs(self.pipeline.name, [case])
        inputs = self.input(case)
        _, execution, _ = a.split(self.pipeline.execution)

        def run(mode):
            features = []
            with self.bind('ptq', mode), capture_logits(model) as logits:
                ids, trace = generate(model, inputs, 'baseline', self.policy['feature_reduction'],
                                      execution, cap=2, fixed=True, limit=self.limit, capture=features.append)
            require(ids.numel() == len(logits) == 2 and len(features) == 1, 'Missing fixed steps')
            witness = trace_identity('baseline', trace, ids, execution, a.controls()[case]['groups'])
            return witness, (features[0], logits)

        short = case == study.base.PROBES[0]
        ref, expected = run('oracle' if short else 'independent')
        before = counts(audit)
        trace, actual = run('shared')
        differences = compare_tensors(expected, actual, 'baseline', same_vision=True)
        observed = delta(audit, before)
        require(trace == ref and max(differences['logits']) == 0 and
                observed == study.expected_counts([case], [2]), 'Real PTQ gate failed')
        cubins = sorted({h for layer in old.projections(model) for h in layer.verified.values()})
        return dict(inputs=witnesses, case=case, trace=trace, exact=True, logit_max=differences['logits'],
                    dispatch=observed, cubins=cubins, reference='fp64' if short else 'independent')

    def window(self, arm, names, fixed):
        # A versioned full-retention adapter. The original run_suite only admits BF16/sidecar W8.
        model, audit, processor, _ = self.worker
        _, gpu, ahead = a.split(self.pipeline.execution)
        require(self.pipeline.name == 'B+C2+D' and len({a.controls()[n]['suite'] for n in names}) == 1,
                'Reset lookahead between suites')
        rows, first = [], []
        initial = counts(audit) if arm == 'ptq' else {}

        def first_token(module, args, output):
            require(torch.isfinite(output).all(), 'Nonfinite logits')
            if not first:
                output.argmax(-1).item()
                first.append(perf_counter())

        def consume(i, name, mode, value, wait):
            nonlocal start
            case = a.controls()[name]
            before = counts(audit) if arm == 'ptq' else {}
            packed, fast = audit.get('fused_calls', 0), audit.get('optimized_calls', 0)
            ids, trace = video._generate(model, value[0].to('cuda:0'), 'baseline',
                                        self.policy['feature_reduction'], gpu, cap=fixed or 256,
                                        fixed=fixed is not None, limit=self.limit)
            tokens = ids[0].tolist()
            eos = model.generation_config.eos_token_id
            require(fixed or ((len(tokens) == 256 or tokens[-1] == eos) and eos not in tokens[:-1]),
                    'Natural EOS drift')
            processor.tokenizer.decode(ids[0], skip_special_tokens=True)
            end = perf_counter()
            require(trace['input_visual_tokens'] == case['original_input_visual_tokens']
                    and trace['input_text_tokens'] == case['input_text_tokens'], 'Prompt drift')
            if arm == 'ptq':
                calls = delta(audit, before)
                require(calls == study.expected_counts([name], [len(tokens)]), 'Unexpected PTQ calls')
                packed_calls = sum(calls[k] for k in ('full', 'tail', 'decode'))
            else:
                packed_calls = audit['fused_calls']-packed
            rows.append(dict(case=name, identity=trace['trace_identity'], steps=len(tokens),
                prompt=trace['input_visual_tokens']+trace['input_text_tokens'], kv_bytes=trace['final_kv_bytes'],
                packed=packed_calls, fast=audit.get('optimized_calls', 0)-fast, peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(), wait=wait, cpu=value[2]['total'],
                request=end-start, ttft=first.pop()-start, vision=trace['vision_and_embedding_seconds'],
                staging=trace['staging_seconds_before_decoder'], prefill=trace['prefill_seconds'],
                decode=trace['decode_seconds'], model=trace['model_seconds']))
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with model.lm_head.register_forward_hook(first_token):
            begin = start = perf_counter()
            ordered(names, lambda i, n, stop: self.build(self.pipeline.name, n, stop), consume, ahead=ahead)
            torch.cuda.synchronize()
            seconds = perf_counter()-begin
        return dict(arm=arm, fixed=fixed, seconds=seconds, rows=rows, dispatch=delta(audit, initial))

    def execute(self, plan, pipeline, save, stats=None):
        self.stats = stats
        self.plan, self.pipeline = plan, pipeline
        records = []

        def emit(stage, data):
            records.append(dict(stage=stage, data=data, elapsed=1.))
            result = study.replay(records, plan, self.limit, incomplete=True)
            save(stage, data)
            return result

        log('Comparing fresh BF16, optimized W8A16 and per-channel W8A8')
        screen = self.screen()
        decision = emit('screen', screen)
        log(f"Projection screen {screen['screen']}")
        if not screen['screen']['proceed']:
            return decision
        for case in plan['probes']:
            log(f'Checking arithmetic and sharing on {case}')
            emit('gate', self.gate(case))
        for number, order in enumerate(plan['rounds'], 1):
            for arm in order:
                log(f'Round {number}, fresh {arm}')
                start = perf_counter()
                self.load(arm)
                load_seconds = perf_counter()-start
                with self.bind(arm):
                    witnesses = [r for b in study.base.BLOCKS for r in
                                 self.inputs(pipeline.name, plan['init']['queues'][b])]
                    self.window(arm, [plan['probes'][0]], 2)
                    windows = []
                    for names, fixed in study.base.schedule(plan):
                        w = self.window(arm, names, fixed)
                        windows.append(w)
                        log(f"  {names[0]} fixed={fixed} {w['seconds']:.3f}s")
                    decision = emit('round', dict(number=number, arm=arm, load_seconds=load_seconds,
                                                  inputs=witnesses, windows=windows))
        return decision
