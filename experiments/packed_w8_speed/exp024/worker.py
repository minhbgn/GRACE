"""EXP-024 diagnostics, gates and unprofiled windows on the user-selected device."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter, thread_time

import torch

from evaluation.protocols.postquant_images import require
from evaluation.protocols.qat_w8_runtime import _guard_linear_precision
from evaluation.protocols.w8_parity_diagnostics import comparison_stats
from experiments.video_inference_optimization.adaptive_worker import log
from .. import backend as old, diagnostics, study as base
from ..worker import Study as Pilot
from . import backend, study


@contextmanager
def extra_guards(visual, enabled):
    with ExitStack() as stack:
        if enabled:
            for m in visual.modules():
                if isinstance(m, torch.nn.Linear):
                    require(not hasattr(m, '_w8_allow_fp16'), 'Unexpected existing precision guard')
                    m._w8_allow_fp16 = False
                    stack.callback(delattr, m, '_w8_allow_fp16')
                    stack.enter_context(m.register_forward_pre_hook(_guard_linear_precision, with_kwargs=True))
        yield


def vision_probe(model, inputs, arm):
    from evaluation.protocols.postquant_video_worker import streamed_vision
    from evaluation.protocols.token_reduction_runtime import prepare_features
    from evaluation.protocols.video_memory_runtime import stream_video_features
    from torch.profiler import profile, ProfilerActivity

    core = model.model
    visual = core.visual
    pixels, grid = inputs['pixel_values_videos'], inputs['video_grid_thw']
    groups, h, w = grid[0].tolist()
    require(groups == base.a.controls()[study.LONG]['groups'], 'Long fixture drift')
    # Sample one complete group including streamed H2D and D2H operations.
    def one_group():
        return stream_video_features(core.get_video_features, visual, pixels[:h*w], grid.new_tensor([[1,h,w]]))
    one_group()
    runs = []
    for extra in ([False, True, True, False] if arm == 'bf16' else [False, False]):
        with extra_guards(visual, extra), streamed_vision(model, 1):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            before, cpu = perf_counter(), thread_time()
            start.record()
            features = prepare_features(model, inputs)
            end.record()
            torch.cuda.synchronize()
            runs.append(dict(extra=extra, wall=perf_counter()-before, thread=thread_time()-cpu,
                             stream_ms=start.elapsed_time(end)))
            require(features[0].shape[1] == base.prompt(study.LONG), 'Vision shape drift')
            del features
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        one_group()
        torch.cuda.synchronize()
    events = [e for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA]
    return dict(groups=groups, runs=runs,
                group_cuda_us=sum(e.device_time_total for e in events),
                group_copy_us=sum(e.device_time_total for e in events if 'memcpy' in e.key.lower()))


@contextmanager
def real_oracle(model, checks):
    # Compare four actual rows of the first full call in each of 196 modules.
    def inspect(module, args, output):
        x = args[0].reshape(-1, module.in_features)
        if len(x) != 512 or module in seen:
            return
        seen.add(module)
        ref = backend.reference(x[:4], module)
        if module.bias is not None:
            ref += module.bias.to(ref.dtype)
        check = comparison_stats(output.reshape(512, -1)[:4], ref, rtol=.01, atol=.001)
        require(check['passed'], 'Real A8 arithmetic mismatch')
        checks.append(check)
    seen = set()
    with ExitStack() as stack:
        for module in old.projections(model):
            stack.enter_context(module.register_forward_hook(inspect))
        yield
    require(len(seen) == 196, 'Incomplete real A8 arithmetic')


class Study(Pilot):
    def diagnose(self, arm):
        self.load(arm)
        name = base.PROBES[1]
        witnesses = [self.inputs(self.pipeline.name, [case])[0] for case in (study.LONG, name)]
        vision = vision_probe(self.worker[0], self.input(study.LONG), arm)
        inputs = self.input(name)
        traces = []
        with backend.dispatch(*self.worker[:2], self.plan, arm):
            _, warm, _ = self.probe(name, inputs)
            for index in study.CHUNKS:
                trace = {}
                with diagnostics.trace_chunk(self.worker[0], index, trace):
                    _, row, _ = self.probe(name, inputs)
                require(warm['identity'] == row['identity'], 'Profiling changed trace')
                base.profile_us(trace, index)
                traces.append(trace)
        result = dict(arm=arm, inputs=witnesses, vision=vision, traces=traces)
        study.validate_diagnostic(result, arm)
        return result

    def gate(self, name, arm, choices):
        from evaluation.tests.check_video_trial import arithmetic, compare_tensors
        model, audit = self.worker[:2]
        inputs = self.input(name)
        with backend.dispatch(model, audit, self.plan, 'fast'):
            _, control, expected = self.probe(name, inputs)
        short = name == base.PROBES[0]
        trace, checks = {}, []
        with backend.dispatch(model, audit, self.plan, arm, choices):
            with ExitStack() as stack:
                if arm == 'tail':
                    stack.enter_context(diagnostics.trace_chunk(model, 1 if short else 128, trace))
                elif short:
                    stack.enter_context(real_oracle(model, checks))
                _, row, actual = self.probe(name, inputs)
            result = dict(case=name, arm=arm, control=control['identity'], fast=row['identity'],
                          optimized=audit['optimized_calls'], integer=audit['integer_calls'],
                          tails=audit['tail_calls'], packed=row['packed_calls'], witness=self.expected[name],
                          logits=[comparison_stats(x, y, rtol=.03, atol=.03)
                                  for x, y in zip(actual[1], expected[1], strict=True)])
            if arm == 'tail':
                result.update(trace=trace, differences=compare_tensors(expected, actual, self.method, same_vision=True))
                if short:
                    path = Path(self.frozen['model_paths']['qat_w8'])/'qat_quantized_weights.bin'
                    sidecar = torch.load(path, map_location='cpu', weights_only=True)
                    summary, records = arithmetic(model, actual[0], sidecar, self.pipeline.execution)
                    result.update(arithmetic=summary, records=records)
            else:
                # A8 logits can differ. Compare only the unchanged model inputs exactly.
                for x, y in zip([*expected[0][:3], *expected[0][3]], [*actual[0][:3], *actual[0][3]], strict=True):
                    require(torch.equal(x, y), 'A8 features or positions drift')
                result.update(features_exact=True, oracle=checks)
        study.validate_gate(result, name, arm)
        return result

    def measured(self, arm, names, fixed):
        # The inherited window checks 512-row dispatch separately from tails.
        audit = self.worker[1]
        before = study.counts(audit)
        result = self.window('bf16' if arm == 'bf16' else 'fast', names, fixed)
        after = study.counts(audit)
        result.update(arm=arm, dispatch={k: after[k]-before[k] for k in after})
        study.check_dispatch(result)
        return result

    def execute(self, plan, pipeline, save):
        self.plan, self.pipeline = plan, pipeline
        for arm in ('bf16', 'fast'):
            log('Isolated vision and decoder diagnostics ' + arm)
            save('diagnostic', self.diagnose(arm))
        self.inputs(pipeline.name, [base.PROBES[0]])
        torch.manual_seed(42)
        results = backend.tune(self.worker[0], plan)
        screen = study.screen(results, plan)
        save('tune', dict(results=results, screen=screen))
        log(f'Integer feasibility {screen}')
        choices = screen['choices']
        for arm in study.candidates(screen):
            for name in base.PROBES:
                log(f'Gate {arm} {name}')
                save('gate', self.gate(name, arm, choices))
        rounds, identities = [], {'a8': {}, 'controls': {}}
        for number, order in enumerate(study.orders(plan, screen), 1):
            arms = {}
            for arm in order:
                log(f'Round {number} loading {arm}')
                self.load('bf16' if arm == 'bf16' else 'fast')
                self.identities = identities['a8' if arm == 'a8' else 'controls']
                with backend.dispatch(*self.worker[:2], plan, arm, choices):
                    witnesses = [r for block in base.BLOCKS for r in
                                 self.inputs(pipeline.name, plan['init']['queues'][block])]
                    self.probe(base.PROBES[0], self.input(base.PROBES[0]))
                    windows = []
                    for names, fixed in base.schedule(plan):
                        w = self.measured(arm, names, fixed)
                        log(f"  {names[0]} fixed={fixed} {w['seconds']:.3f}s")
                        windows.append(w)
                    arms[arm] = windows
                    save('round', dict(number=number, arm=arm, inputs=witnesses, windows=windows))
            rounds.append(arms)
        return study.decision(rounds, screen)
