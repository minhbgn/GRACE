"""User-launched GPU experiment. Model, media, logits and raw traces stay private."""
from contextlib import nullcontext
import gc
from pathlib import Path
from threading import Event
from time import perf_counter

import torch

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.protocols.w8_parity_diagnostics import comparison_stats
from experiments.video_inference_optimization import adaptive as a
from experiments.video_inference_optimization.adaptive_worker import Trial, log, measure
from . import backend, diagnostics, study


class Study(Trial):
    def load(self, arm):
        from transformers import GenerationConfig
        from evaluation.protocols.qat_w8_runtime import load_w8
        self.worker = None
        gc.collect()
        torch.cuda.empty_cache()
        self.method = 'unpruned_w8' if arm in ('packed', 'fast') else 'baseline'
        if arm == 'dense_qat':
            path = self.frozen['model_paths']['qat_w8']
            model, audit = load_w8(path, 'sdpa', packed=False)
            require(audit['runtime'].startswith('BF16-storage W8') and not audit['converted_modules'],
                    'Dense QAT diagnostic requires floating linears')
            proc = t.processor(path)
            model.generation_config = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.,
                use_cache=True, eos_token_id=proc.tokenizer.eos_token_id, pad_token_id=proc.tokenizer.pad_token_id)
            self.worker = model, audit, proc, t.processor(path)
        else:
            self.worker = t.load(self.frozen, self.method)
        backend.projections(self.worker[0])

    def input(self, name):
        inputs, _, _, witness = self.build(self.pipeline.name, name, Event(), True)
        require(self.expected[name] == p.digest(witness), 'Input witness drift')
        return inputs.to('cuda:0')

    def probe(self, name, inputs):
        return measure(self.worker, self.method, inputs, a.controls()[name],
                       self.pipeline.execution, self.policy, self.limit, True)

    def diagnose(self, arm):
        self.load(arm)
        out = []
        for i, name in enumerate(study.PROBES):
            self.inputs(self.pipeline.name, [name])
            inputs = self.input(name)
            self.probe(name, inputs)
            _, row, tensors = self.probe(name, inputs)
            del tensors
            trace = {}
            index = study.prompt(name)//512 if i else 1
            with diagnostics.trace_chunk(self.worker[0], index, trace):
                _, profiled, tensors = self.probe(name, inputs)
            del tensors, inputs
            require(profiled['identity'] == row['identity'], 'Profiler changed generation')
            study.profile_us(trace, index)
            out.append(dict(row, case=name, trace=trace, witness=self.expected[name]))
        return out

    def gate(self, name, choices):
        from evaluation.tests.check_video_trial import arithmetic, compare_tensors
        model, audit = self.worker[:2]
        inputs = self.input(name)
        _, control, expected = self.probe(name, inputs)
        with backend.optimized(model, audit, choices, self.plan['precision']):
            trace = {}
            index = 1 if name == study.PROBES[0] else study.prompt(name)//512
            with diagnostics.trace_chunk(model, index, trace):
                _, row, actual = self.probe(name, inputs)
            study.profile_us(trace, index)
            count = audit['optimized_calls']
            require((row['packed_calls'], count) == study.calls(name, 2, 'fast'), 'Optimized dispatch drift')
            result = dict(case=name, trace=trace, control=control['identity'], fast=row['identity'], optimized=count,
                          logits=[comparison_stats(x, y, rtol=.03, atol=.03)
                                  for x, y in zip(actual[1], expected[1], strict=True)])
            if name == study.PROBES[0]:
                sidecar = torch.load(Path(self.frozen['model_paths']['qat_w8'])/'qat_quantized_weights.bin',
                                     map_location='cpu', weights_only=True)
                summary, records = arithmetic(model, actual[0], sidecar, self.pipeline.execution)
                require(audit['optimized_calls'] == 2*count, 'Missing optimized arithmetic checks')
                result.update(arithmetic=summary, records=records)
                del sidecar
            result['differences'] = compare_tensors(expected, actual, self.method, same_vision=True)
        require(result['control'] == result['fast'], 'Greedy tokens or KV history changed')
        return result

    def window(self, arm, names, fixed):
        model, audit, processor, _ = self.worker
        rows, first = [], []
        before = audit.get('optimized_calls', 0)

        def first_token(module, args, output):
            require(torch.isfinite(output).all(), 'Nonfinite logits')
            if not first:
                output.argmax(-1).item()
                first.append(perf_counter())

        def consume(i, case, ids, trace, stages, wait):
            nonlocal start, before
            tokens = ids[0].tolist()
            eos = model.generation_config.eos_token_id
            require(fixed or ((len(tokens) == 256 or tokens[-1] == eos) and eos not in tokens[:-1]),
                    'Natural EOS drift')
            processor.tokenizer.decode(ids[0], skip_special_tokens=True)
            end = perf_counter()
            fast = audit.get('optimized_calls', 0)
            require(trace['input_visual_tokens'] == case['original_input_visual_tokens']
                    and trace['input_text_tokens'] == case['input_text_tokens'], 'Prompt drift')
            rows.append(dict(case=names[i], identity=trace['trace_identity'], steps=len(tokens),
                prompt=trace['input_visual_tokens']+trace['input_text_tokens'], kv_bytes=trace['final_kv_bytes'],
                packed=trace['packed_calls'], fast=fast-before, peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(), wait=wait, cpu=stages['total'],
                request=end-start, ttft=first.pop()-start, vision=trace['vision_and_embedding_seconds'],
                staging=trace['staging_seconds_before_decoder'], prefill=trace['prefill_seconds'],
                decode=trace['decode_seconds'], model=trace['model_seconds']))
            before = fast
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()

        requests = [(a.controls()[name], self.rows[name]) for name in names]
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with model.lm_head.register_forward_hook(first_token):
            begin = start = perf_counter()
            self.pipeline.run_suite(self.worker, self.method, requests, self.policy, consume,
                                    limit=self.limit, retention=1., fixed_tokens=fixed)
            seconds = perf_counter()-begin
        window = dict(arm=arm, fixed=fixed, seconds=seconds, rows=rows)
        study.check_window(window, arm, names, fixed, self.limit, self.identities)
        return window

    def execute(self, plan, pipeline, save):
        self.plan, self.pipeline, self.identities = plan, pipeline, {}
        diagnoses = {}
        for arm in study.DIAGNOSTICS:
            log('Warmup, fixed probes and untimed profiling ' + arm)
            diagnoses[arm] = self.diagnose(arm)
            save('diagnostic', dict(arm=arm, probes=diagnoses[arm]))
        result = study.attribution(diagnoses)
        log(f"Sampled linear attribution {result}")
        save('attribution', result)
        if not result['proceed']:
            return dict(outcome='insufficient_attribution')
        torch.manual_seed(42)
        choices = diagnostics.tune(self.worker[0], save)
        log(f"Frozen W8A16 configurations {choices}")
        for name in study.PROBES:
            log('Arithmetic and generation parity ' + name)
            save('gate', self.gate(name, choices))
        rounds = []
        for number, order in enumerate(plan['rounds'], 1):
            arms = {}
            for arm in order:
                log(f'Round {number} loading {arm}')
                self.load(arm)
                ctx = (backend.optimized(*self.worker[:2], choices, plan['precision'])
                       if arm == 'fast' else nullcontext())
                with ctx:
                    witnesses = [r for block in study.BLOCKS for r in
                                 self.inputs(pipeline.name, plan['init']['queues'][block])]
                    self.probe(study.PROBES[0], self.input(study.PROBES[0]))
                    windows = []
                    for names, fixed in study.schedule(plan):
                        log(f'Round {number} {arm} {names[0]} fixed={fixed}')
                        window = self.window(arm, names, fixed)
                        windows.append(window)
                        log(f"  {window['seconds']:.3f} seconds for {len(names)} requests")
                    arms[arm] = windows
                    save('round', dict(number=number, arm=arm, inputs=witnesses, windows=windows))
            rounds.append(arms)
        return study.decision(rounds)
