#!/usr/bin/env python3
"""Retention matrix with compact tokens, strict W4 and opt-in W8/static FastV."""
from __future__ import annotations
import argparse
import copy
from contextlib import ExitStack, contextmanager
import datetime as dt
import fcntl
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.paths import GRACE_ROOT as ROOT
sys.path.insert(0, str(ROOT / 'qwen-vl-finetune'))
from evaluation.runners.run_lmms_matrix import (Experiment, read, write, digest, pin, sha,
    selected, verified_completion, VIDEO_TASKS, video_task, video_documents,
    source_check, video_no_network, validate_result)
from evaluation.runners.run_local_development import command as image_command, source_samples, metadata
from evaluation.runners.run_constrained_matrix_evals import dataset_fingerprint
from evaluation.audits.summarize_constrained_evals import SUITES as IMAGE_SUITES, EXPECTED, ID_FIELDS
from evaluation.protocols.video_protocol import DEFAULT_DATA, load_suite, local_video
from evaluation.protocols.video_population import select_population
from evaluation.protocols.local_scoring import score_rows, corrected_summary, METRICS
from evaluation.protocols.token_reduction_runtime import (BudgetProcessor, MeasuredGenerator,
    load_model, video_inputs)
from evaluation.protocols.gpu_job_queue import gpu_indices, run_gpu_queue
DEFAULT = ROOT / 'experiments/qat_int4_token_reduction_576_seed42/experiment.json'
SUITES = {**{s:'image' for s in IMAGE_SUITES}, **{s:'video' for s in VIDEO_TASKS}}


def configurations(methods, ratios):
    result = [('baseline', 1.)] if 1. in ratios else []
    result += [(method, ratio) for method in methods for ratio in ratios if ratio != 1.]
    return result


def configuration_id(method, ratio):
    return f'{method}_r{round(ratio * 100):03d}'


def load_video(suite, limit):
    rows, info = load_suite(suite, DEFAULT_DATA)
    rows, info = select_population(suite, rows, info, True)
    if info['status'] != 'ready':
        raise ValueError(f'{suite}: {info["status"]}')
    return rows[:limit] if limit else rows, info


def image_validation(attempt, suite, limit, subset=None):
    payload = read(attempt / 'results.json')
    rows = payload['results']
    source = source_samples(suite)
    if len(source) != EXPECTED[suite]:
        raise ValueError('Image source population changed')
    if subset:
        from evaluation.protocols.image_pilot import identity
        if identity(source) != subset['source_identity']:
            raise ValueError('Pilot source identity changed')
        source = [source[i] for i in subset['indices']]
    else:
        source = source[:limit] if limit else source
    actual = [(tuple(r[k] for k in ID_FIELDS[suite]), r['gold']) for r in rows]
    if sorted(source, key=str) != sorted(actual, key=str) or any(r.get('error') for r in rows):
        raise ValueError('Incomplete/relabelled/failed image population')
    if subset and actual != source:
        raise ValueError('Pilot question order differs from frozen source indices')
    meta = metadata(suite)
    if subset and suite == 'mmbench':
        from evaluation.protocols.image_pilot import mmbench_subset_metadata
        meta = mmbench_subset_metadata(rows, meta)
    scored = score_rows(suite, copy.deepcopy(rows), meta)
    summary = corrected_summary(suite, scored, meta, partial=bool(limit))
    if subset:
        from evaluation.protocols.image_pilot import pilot_score_scope
        pilot_score_scope(suite, summary)
    if any(a['correct'] != b['correct'] for a,b in zip(payload['results'],scored)):
        raise ValueError('Image scoring mismatch')
    return dict(count=len(rows), score_percent=100 * summary['primary_score'] if summary['primary_score'] is not None else None,
                metric=summary['primary_metric'], sample_identity=digest(sorted(actual, key=str)), scoring=summary)


def worker(job_path):
    from evaluation.protocols.evaluation_progress import ProgressLog
    job_path = Path(job_path)
    job = read(job_path)
    expected = EXPECTED.get(job['suite'])
    total = min(expected, job['limit']) if expected and job.get('limit') else expected
    pilot = job.get('policy', {}).get('image_pilot')
    if pilot:
        total = pilot['suites'][job['suite']]['count']
    with ProgressLog(job_path.parent, total=total, model=job['model'],
            suite=job['suite'], method=job['method'], retention=job['retention']) as progress:
        return worker_body(job_path, progress)


def worker_body(job_path, progress):
    job_path = Path(job_path)
    job, attempt = read(job_path), job_path.parent
    progress.event('importing_libraries')
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    import torch
    torch.manual_seed(job['policy']['seed'])
    torch.set_grad_enabled(False)
    before_device = None
    if job.get('reserve_gpus'):
        from evaluation.protocols.gpu_reservation import await_gpu_handoff
        before_device = lambda: await_gpu_handoff(attempt, job['controller_pid'])
    progress.event('loading_model')
    if job.get('w8_runtime'):
        from evaluation.protocols.qat_w8_runtime import load_w8
        model, audit = load_w8(job['model_path'], job['policy']['attention'],
            packed=job['w8_runtime'] == 'packed', before_device=before_device, progress=progress,
            allow_fp16=job['policy']['w8_precision_policy']['allow_fp16'])
    else:
        model, audit = load_model(job['model_path'], job['model'] == 'qat_w4', job['policy']['attention'],
            job.get('packed_cache'), job.get('sidecar_sha256'), before_device=before_device)
    progress.event('loading_processor')
    generator_class = MeasuredGenerator
    if job['method'] in ('dart', 'sparsevlm_fixed', 'sparsevlm'):
        from evaluation.protocols.feature_reduction_runtime import FeatureMeasuredGenerator
        generator_class = FeatureMeasuredGenerator
    generator = generator_class(model, job, attempt, audit, progress=progress)
    model.generate = generator
    processor = AutoProcessor.from_pretrained(job['model_path'], local_files_only=True)
    processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    processor = BudgetProcessor(processor, job['method'], job['retention'], job['policy']['image_max_pixels'])
    from transformers import GenerationConfig
    model.generation_config = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.,
        eos_token_id=processor.tokenizer.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id,
        use_cache=True)
    try:
        progress.event('evaluating')
        if SUITES[job['suite']] == 'image':
            cmd = image_command(job['model'], job['suite'], {job['model']:Path(job['model_path'])},
                attempt, 'local_native_greedy256_v1', job['policy']['attention'], job['limit'])
            subset = job['policy'].get('image_pilot', {}).get('suites', {}).get(job['suite'])
            if subset:
                cmd += ['--subset-indices', json.dumps(subset['indices'])]
            # Reuse exact dataset iteration, prompt builders and deterministic local scoring.
            sys.argv = cmd[1:]
            with patch.object(Qwen3VLForConditionalGeneration, 'from_pretrained', return_value=model), \
                 patch.object(AutoProcessor, 'from_pretrained', return_value=processor), video_no_network():
                runpy.run_path(cmd[1], run_name='__main__')
            validated = image_validation(attempt, job['suite'], job['limit'], subset)
        else:
            source_check()
            from lmms_eval import evaluator
            from lmms_eval.api.model import lmms
            from lmms_eval.tasks import TaskManager
            from lmms_eval.utils import handle_non_serializable
            rows, info = load_video(job['suite'], None)
            progress.event('population_ready', total=min(len(rows), job['limit']) if job['limit'] else len(rows))
            docs = video_documents(job['suite'], rows, DEFAULT_DATA)
            # Keep full task population; lmms applies the smoke limit after construction.
            with video_no_network():
                task = video_task(job['suite'], job['policy'], docs)
            class Adapter(lmms):
                def loglikelihood(self, requests):
                    raise NotImplementedError
                def generate_until_multi_round(self, requests):
                    raise NotImplementedError
                def generate_until(self, requests):
                    answers = []
                    for req in requests:
                        prompt, _, _, doc_id, task_name, split = req.args
                        doc = self.task_dict[task_name][split][doc_id]
                        row = dict(json.loads(doc['_grace_row']), prompt=prompt)
                        with local_video(row['asset']) as path:
                            inputs, meta = video_inputs(processor, row, path, job['policy'], job['method'], job['retention'])
                        baseline = inputs.pop('_baseline_visual_tokens')
                        inputs = inputs.to('cuda:0')
                        inputs['_baseline_visual_tokens'] = baseline
                        generated = model.generate(**inputs, max_new_tokens=job['policy']['max_new_tokens'])
                        answers.append(processor.tokenizer.decode(generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True))
                        with (attempt / 'video_inputs.jsonl').open('a') as stream:
                            stream.write(json.dumps(dict(id=row['id'], doc_id=doc_id, sampling=meta)) + '\n')
                    return answers
            with video_no_network():
                result = evaluator.simple_evaluate(model=Adapter(), tasks=[task],
                    task_manager=TaskManager(model_name='qwen3_vl'), batch_size=1, num_fewshot=0,
                    limit=job['limit'], bootstrap_iters=0, log_samples=True,
                    random_seed=42, numpy_random_seed=42, torch_random_seed=42, fewshot_random_seed=42,
                    cli_args=SimpleNamespace(output_path=str(attempt), process_with_media=False))
            samples = result.pop('samples')[VIDEO_TASKS[job['suite']][0]]
            (attempt / 'results.json').write_text(json.dumps(result, default=handle_non_serializable, indent=2)+'\n')
            (attempt / 'samples.jsonl').write_text(''.join(json.dumps(s, default=handle_non_serializable)+'\n' for s in samples))
            validated = validate_result(result, samples, job['suite'], job['limit'], VIDEO_TASKS)
            write(attempt / 'dataset.json', info)
        progress.event('validating_results')
        telemetry = [json.loads(line) for line in (attempt / 'telemetry.jsonl').read_text().splitlines()]
        if len(telemetry) != validated['count'] or [t['index'] for t in telemetry] != list(range(len(telemetry))):
            raise ValueError('Telemetry coverage mismatch')
        eos = processor.tokenizer.eos_token_id
        eos = eos if isinstance(eos,list) else [eos]
        validated['output_cutoffs'] = sum(t['generated_token_ids'][-1] not in eos for t in telemetry)
        if job['model'] == 'qat_w4' and any(t['fused_int4_calls'] <= 0 for t in telemetry):
            raise ValueError('Missing strict INT4 kernel evidence')
        if job['policy'].get('image_pilot'):
            from evaluation.protocols.image_pilot import validate_execution
            validate_execution(job, telemetry)
        validated['telemetry'] = aggregate_telemetry(telemetry)
        write(attempt / 'validated.json', validated)
        progress.event('validation_passed', message=f"{validated['count']} scored questions; score={validated['score_percent']}")
    finally:
        write(attempt / 'runtime.json', audit)


def aggregate_telemetry(rows):
    keys = ('original_input_visual_tokens','input_visual_tokens','input_text_tokens','output_text_tokens',
            'vision_and_embedding_seconds','reduction_seconds','prefill_seconds','decode_seconds',
            'model_seconds','peak_gpu_allocated_bytes')
    result = {key:dict(mean=sum(r[key] for r in rows)/len(rows), total=sum(r[key] for r in rows),
                      max=max(r[key] for r in rows)) for key in keys}
    # First-prefill counts alone hide full-prefix dynamic decode recomputation.
    for key in ('selector_seconds', 'selection_calls', 'prefix_evaluations',
                'recomputed_prefix_tokens', 'prefix_assembly_seconds',
                'decoder_token_layer_workload', 'decode_recompute_token_layer_workload'):
        if all(key in row for row in rows):
            values = [row[key] for row in rows]
            result[key] = dict(mean=sum(values)/len(values), total=sum(values), max=max(values))
    profiles = [sum(r['fixed_output_profile_seconds']) / len(r['fixed_output_profile_seconds'])
                for r in rows if r['fixed_output_profile_seconds']]
    result['fixed_output_profile'] = dict(samples=len(profiles), mean_seconds=sum(profiles)/len(profiles) if profiles else None)
    original=sum(r['original_input_visual_tokens'] for r in rows)
    result['actual_retention']=sum(r['input_visual_tokens'] for r in rows)/original if original else None
    return result


def summary(output, models, suites, configs):
    entries=[]
    for model in models:
        for suite in suites:
            baseline = verified_completion(output / model / suite / 'baseline_r100')
            for method, ratio in configs:
                done = verified_completion(output / model / suite / configuration_id(method,ratio))
                speedup=None
                paired={}
                if done and baseline:
                    if done['sample_identity'] != baseline['sample_identity']:
                        raise ValueError('Cannot compare different question populations')
                    base=baseline['telemetry']['fixed_output_profile']['mean_seconds']
                    val=done['telemetry']['fixed_output_profile']['mean_seconds']
                    if base and val:
                        speedup=base/val
                    base_seconds=baseline['telemetry']['model_seconds']['mean']
                    seconds=done['telemetry']['model_seconds']['mean']
                    paired=dict(baseline_score_percent=baseline['score_percent'],
                        score_delta_pp=(done['score_percent'] - baseline['score_percent'])
                        if done['score_percent'] is not None and baseline['score_percent'] is not None else None,
                        actual_generation_speedup=base_seconds / seconds if seconds else None,
                        model_seconds_delta=seconds - base_seconds)
                entries.append(dict(model=model,suite=suite,method=method,retention=ratio,
                    status='complete' if done else ('failed' if list((output/model/suite/configuration_id(method,ratio)).glob('attempt_*/exit.json')) else 'pending'), fixed_output_speedup=speedup,result=done,**paired))
    note=('Within-model paired task scores and runtime. Score delta is method minus control (percentage points); '
          'speedup is control seconds / method seconds (>1 is faster). Actual generation includes vision, '
          'selection, prefill and decode, excludes data loading/processor/model loading, and depends on answer length. '
          'Fixed-output profiles use equal token counts and include selector cost. No means across unlike benchmarks.')
    protocol = read(output/'protocol.json') if (output/'protocol.json').exists() else {}
    contract = protocol.get('policy', {}).get('w8_gate_contract')
    if protocol.get('policy', {}).get('image_pilot'):
        note += ' Seeded single-image development subsets; these are not full benchmark scores or quality equivalence proof.'
    evidence = {}
    if contract:
        note += ' W8 arithmetic/adapter validation does not establish dense/packed quality equivalence or deployment performance.'
        evidence = dict(w8_gate_contract=contract, quality_equivalence='requires separate paired evidence',
                        deployment_validated=False)
    write(output/'comparison.json',dict(rows=entries, note=note, **evidence))
    lines=['# Token reduction matrix','', note, '', '| Model | Suite | Method | Target retained | Score % | Score delta pp | Visual tokens | Text in / out | Model seconds | Actual generation speedup | Fixed-output speedup | Cutoffs | Status |',
           '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for e in entries:
        d=e['result']; t=d['telemetry'] if d else None
        score=d['score_percent'] if d else None
        values=[e['model'],e['suite'],e['method'],str(e['retention']),
            f'{score:.3f}' if score is not None else '—',
            f'{e["score_delta_pp"]:+.3f}' if e.get('score_delta_pp') is not None else '—',
            f'{t["input_visual_tokens"]["mean"]:.1f}' if t else '—',
            f'{t["input_text_tokens"]["mean"]:.1f} / {t["output_text_tokens"]["mean"]:.1f}' if t else '—',
            f'{t["model_seconds"]["mean"]:.4f}' if t else '—',
            f'{e["actual_generation_speedup"]:.3f}x' if e.get('actual_generation_speedup') else '—',
            f'{e["fixed_output_speedup"]:.3f}x' if e['fixed_output_speedup'] else '—',
            str(d['output_cutoffs']) if d else '—',e['status']]
        lines.append('| '+' | '.join(values)+' |')
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')
    print(output/'comparison.md')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','check','kernel-check','run','summarize'],nargs='?',default='plan')
    p.add_argument('--experiment',type=Path,default=DEFAULT)
    p.add_argument('--output',type=Path)
    p.add_argument('--models')
    p.add_argument('--suites')
    p.add_argument('--methods',default='resolution,uniform,merge')
    p.add_argument('--fastv-score-layer', type=int, help='Zero-based scoring layer; prune before the next layer')
    p.add_argument('--w8-runtime', choices=['reference', 'packed'], help='Explicit W8 storage/execution path')
    p.add_argument('--w8-gate', type=Path, help='Passed check_fastv_w8.py report for this exact model/code/backend')
    p.add_argument('--reduction-config', type=Path, help='Explicit DART/SparseVLM event/pivot/rank/recycling settings')
    p.add_argument('--reduction-gate', type=Path, help='Passed supplemental check_feature_reduction.py report')
    p.add_argument('--allow-fp16', action='store_true', default=False,
        help='Permit W8 FP16 execution; requires a matching gate with FP16 synthetic checks')
    p.add_argument('--retentions',default='1,.5,.25,.1')
    p.add_argument('--smoke',type=int)
    p.add_argument('--image-pilot-samples', type=int,
        help='Seeded single-image units per suite (1..128); all seven suites, packed W8, static r50/control only')
    gpu_options=p.add_mutually_exclusive_group()
    gpu_options.add_argument('--gpu', help='One physical GPU index (legacy single-GPU mode)')
    gpu_options.add_argument('--gpus', help='Physical GPU indices, e.g. 0,1; one concurrent job per GPU')
    p.add_argument('--reserve-gpus', action=argparse.BooleanOptionalAction, default=True, help='Hold VRAM during CPU preflight and loading; release just before CUDA allocation')
    p.add_argument('--attn',choices=['flash_attention_2','sdpa'],default='flash_attention_2')
    p.add_argument('--profile-samples',type=int)
    p.add_argument('--profile-repeats',type=int)
    p.add_argument('--profile-tokens',type=int)
    args=p.parse_args()
    try:
        gpu_value=args.gpus if args.gpus is not None else args.gpu
        gpus=gpu_indices(gpu_value) if gpu_value is not None else []
    except ValueError as error:
        p.error(str(error))
    exp=Experiment(args.experiment)
    models=selected(args.models,exp.models); suites=selected(args.suites,SUITES)
    methods=selected(args.methods,['resolution','uniform','merge','fastv','dynamic_fastv',
                                  'dart','sparsevlm_fixed','sparsevlm'])
    feature_methods = [m for m in methods if m in ('dart','sparsevlm_fixed','sparsevlm')]
    if feature_methods:
        if models != ['qat_w8'] or any(SUITES[s] != 'image' for s in suites) or args.w8_runtime is None:
            p.error('DART/SparseVLM require qat_w8, image suites and explicit --w8-runtime')
        if args.reduction_config is None:
            p.error('DART/SparseVLM require explicit --reduction-config')
    elif args.reduction_config is not None or args.reduction_gate is not None:
        p.error('Reduction configuration/gate requires DART or SparseVLM')
    has_fastv = bool({'fastv', 'dynamic_fastv'} & set(methods))
    if has_fastv:
        if args.fastv_score_layer is None or args.fastv_score_layer < 0:
            p.error('FastV requires an explicit nonnegative --fastv-score-layer')
        if models != ['qat_w8'] or any(SUITES[s] != 'image' for s in suites):
            p.error('Initial FastV matrix supports only qat_w8 and image suites')
        if args.w8_runtime is None:
            p.error('FastV requires --w8-runtime reference or packed')
    if args.w8_runtime and models != ['qat_w8']:
        p.error('--w8-runtime requires only --models qat_w8')
    if args.allow_fp16 and not args.w8_runtime:
        p.error('--allow-fp16 requires --w8-runtime')
    ratios=[float(x) for x in args.retentions.split(',')]
    if len(set(ratios))!=len(ratios) or any(r not in (1.,.75,.5,.25,.1) for r in ratios):
        p.error('Choose unique retentions from 1,.75,.5,.25,.1')
    if args.smoke is not None and args.smoke<=0:
        p.error('--smoke must be positive')
    if args.image_pilot_samples is not None:
        if (not 1 <= args.image_pilot_samples <= 128 or args.smoke is not None or
                models != ['qat_w8'] or set(suites) != set(IMAGE_SUITES) or
                methods != ['fastv'] or ratios != [1., .5] or args.w8_runtime != 'packed' or
                args.fastv_score_layer != 1 or args.allow_fp16 or len(gpus) > 1 or args.attn != 'sdpa'):
            p.error('Image pilot requires 1..128 units, all seven image suites, qat_w8/packed/BF16/SDPA, fastv layer 1, retentions 1,.5, no --smoke and at most one GPU')
    policy=dict(exp.spec['design'], attention=args.attn)
    if args.w8_runtime:
        policy['w8_runtime'] = args.w8_runtime
        from evaluation.protocols.w8_gate_contract import W8_GATE_CONTRACT, precision_policy
        policy.update(w8_gate_contract=W8_GATE_CONTRACT,
            w8_precision_policy=precision_policy(args.allow_fp16),
            w8_quality_status='requires separate paired dense/packed evaluation',
            deployment_validated=False)
    if args.w8_gate is not None:
        policy['w8_gate_sha256'] = sha(args.w8_gate)
    if has_fastv:
        policy['fastv_score_layer'] = args.fastv_score_layer
    if 'dynamic_fastv' in methods:
        policy['dynamic_fastv_mode'] = 'uncached_full_prefix'
    if feature_methods:
        from evaluation.protocols.feature_selectors import config_from_policy
        policy['feature_reduction'] = read(args.reduction_config)
        for method in feature_methods:
            for ratio in ratios:
                setting = config_from_policy(method, ratio, policy['feature_reduction'], args.allow_fp16)
                # Structural check without reading server-only model bytes;
                # the loaded decoder validates the actual layer bound again.
                setting.validate(max(setting.score_layers, default=0) + 2)
        policy['feature_reduction_budget_semantics'] = {
            'dart': 'per-pivot quota plus image pivots; record actual K/N',
            'sparsevlm_fixed': 'single-event exact rounded budget; no recycling/rank adaptation',
            'sparsevlm': 'r controls lambda=1-r per event; final K/N is measured'}
        if args.reduction_gate is not None:
            policy['feature_reduction_gate_sha256'] = sha(args.reduction_gate)
    for key in ('profile_samples','profile_repeats','profile_tokens'):
        if getattr(args,key) is not None:
            policy[key]=getattr(args,key)
    if policy['profile_samples']<0 or min(policy['profile_repeats'],policy['profile_tokens'])<1:
        p.error('Invalid profiling settings')
    if args.image_pilot_samples is not None and (
            tuple(policy[k] for k in ('seed', 'image_min_pixels', 'image_max_pixels', 'max_new_tokens',
                                     'profile_samples', 'profile_tokens', 'profile_warmup', 'profile_repeats'))
            != (42, 4096, 589824, 256, 3, 32, 1, 3)):
        p.error('Pilot freezes seed 42, pixels 4096..589824, cap 256 and profiles at 3 questions, 32 tokens, 1 warmup, 3 repeats')
    configs=configurations(methods,ratios)
    child=('pilot_'+str(args.image_pilot_samples) if args.image_pilot_samples is not None else
           'smoke_'+str(args.smoke) if args.smoke else 'full')
    output=(args.output or exp.directory/'outputs/reruns/direct_matrix')/child
    jobs=[dict(model=m,suite=s,method=method,retention=r,model_path=str(exp.paths[m]),
               policy=policy,limit=args.smoke) for m in models for s in suites for method,r in configs]
    if args.w8_runtime:
        for job in jobs:
            job['w8_runtime'] = args.w8_runtime
    if args.action=='plan':
        print(json.dumps(dict(jobs=len(jobs),models={m:str(exp.paths[m]) for m in models},suites=suites,
            configurations=configs,policy=policy,output=str(output),gpus=gpus,
            pilot_units_per_suite=args.image_pilot_samples,
            pilot_max_scored_requests=20 * args.image_pilot_samples if args.image_pilot_samples else None),indent=2)); return
    if args.action=='kernel-check':
        if args.w8_runtime:
            p.error('Use evaluation/tests/check_fastv_w8.py for the W8 numerical gate')
        if not gpus:
            p.error('kernel-check requires --gpu N or --gpus N,M')
        from evaluation.workers.video_runtime import gpu_lock,ensure_gpu_idle
        with ExitStack() as stack:
            for gpu in sorted(gpus, key=int):
                stack.enter_context(gpu_lock(gpu))
                ensure_gpu_idle(gpu)
            for gpu in gpus:
                env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=gpu,
                         TRITON_CACHE_DIR=str(exp.directory/'outputs/cache/triton'))
                print(f'INT4 numerical gate: GPU {gpu}',flush=True)
                subprocess.run([sys.executable,str(ROOT/'evaluation/tests/check_int4_kernel.py')],env=env,check=True)
        return
    if args.action=='summarize':
        if (output/'protocol.json').exists():
            frozen=read(output/'protocol.json')
            if args.image_pilot_samples is not None:
                pilot=frozen['policy']['image_pilot']
                if pilot['units_per_suite'] != args.image_pilot_samples:
                    raise ValueError('Pilot sampling units differ')
                policy['image_pilot']=pilot
            if frozen['policy']!=policy or frozen['experiment']!=exp.spec or frozen['limit']!=args.smoke:
                raise ValueError('Summary settings differ from saved protocol')
        summary(output,models,suites,configs); return
    if args.action=='run' and not gpus:
        p.error('run requires --gpu N or --gpus N,M; inspect ownership first')
    if args.image_pilot_samples is not None:
        from evaluation.protocols.image_pilot import build_pilot
        policy['image_pilot']=build_pilot(args.image_pilot_samples, policy['seed'], suites)
        policy['image_pilot']['max_profile_generations'] = (sum(
            min(policy['image_pilot']['suites'][job['suite']]['count'], policy['profile_samples']) for job in jobs) *
            (policy['profile_warmup'] + policy['profile_repeats']))
        print('PILOT frozen single-image subset: ' + json.dumps(policy['image_pilot']), flush=True)
    if args.action == 'run' and args.w8_runtime:
        if args.w8_gate is None:
            p.error('W8 run requires --w8-gate from the manual conversion/FastV check')
        from evaluation.protocols.qat_w8_runtime import validate_w8_gate
        print(f'{dt.datetime.now(dt.timezone.utc).isoformat()} PREFLIGHT validating W8 gate/model hashes', flush=True)
        validate_w8_gate(read(args.w8_gate), exp.paths['qat_w8'], args.attn,
            args.w8_runtime, args.fastv_score_layer if has_fastv else None,
            allow_fp16=args.allow_fp16, dynamic_fastv='dynamic_fastv' in methods)
        if feature_methods:
            if args.reduction_gate is None:
                p.error('DART/SparseVLM run requires --reduction-gate from check_feature_reduction.py')
            from evaluation.protocols.feature_reduction_contract import validate_gate
            validate_gate(read(args.reduction_gate), methods=feature_methods, ratios=ratios,
                options=policy['feature_reduction'], w8_gate_hash=sha(args.w8_gate),
                attention=args.attn, runtime=args.w8_runtime, allow_fp16=args.allow_fp16)
    with ExitStack() as resources:
        reservations=None
        if args.action=='run':
            from evaluation.workers.video_runtime import gpu_lock, ensure_gpu_idle
            for gpu in sorted(gpus,key=int):
                resources.enter_context(gpu_lock(gpu))
                ensure_gpu_idle(gpu)
            if args.reserve_gpus:
                from evaluation.protocols.gpu_reservation import GPUReservations
                reservations=GPUReservations()
                resources.callback(reservations.close)
                for gpu in gpus:
                    reservations.acquire(gpu)
        # No weights/GPU are loaded by check. Validate real local source populations.
        datasets={}
        for suite in suites:
            print(f'{dt.datetime.now(dt.timezone.utc).isoformat()} PREFLIGHT dataset {suite}', flush=True)
            if SUITES[suite]=='image':
                source=source_samples(suite)
                if len(source)!=EXPECTED[suite]:
                    raise ValueError(f'{suite}: unexpected image population')
                datasets[suite]=dict(questions=len(source),sample_identity=digest(source))
            else:
                _,datasets[suite]=load_video(suite,None)
        if any(SUITES[s]=='image' for s in suites):
            print(f'{dt.datetime.now(dt.timezone.utc).isoformat()} PREFLIGHT image asset fingerprint', flush=True)
            datasets['image_assets']=dataset_fingerprint()
        if policy.get('image_pilot'):
            for suite in suites:
                datasets[suite]['pilot_subset']=policy['image_pilot']['suites'][suite]
        from constrained_experiment import checkpoint_files
        export_validation = {}
        for model in models:
            print(f'{dt.datetime.now(dt.timezone.utc).isoformat()} PREFLIGHT export {model}', flush=True)
            checkpoint_files(exp.paths[model])
            if exp.models[model].get('kind') in ('trained','export'):
                export_validation[model] = exp.validate_export(model)
        if args.w8_runtime == 'packed':
            if not (exp.paths['qat_w8'] / 'qat_quantized_weights.bin').is_file():
                raise FileNotFoundError('W8 learned-scale sidecar is required')
        if 'qat_w4' in models:
            if not (exp.paths['qat_w4']/'qat_quantized_weights.bin').is_file():
                raise FileNotFoundError('QAT sidecar missing; cannot preserve trained INT4 codes/scales')
            from evaluation.protocols.int4_gemm import int4_matmul  # Import/JIT support only; no CUDA allocation.
        print(f'{dt.datetime.now(dt.timezone.utc).isoformat()} PREFLIGHT pinned evaluation harness', flush=True)
        source_check()
        if args.attn=='flash_attention_2' and importlib.util.find_spec('flash_attn') is None:
            raise SystemExit('flash_attn is unavailable; select --attn sdpa in a separate protocol/output')
        if args.action=='check':
            print(json.dumps(dict(status='CPU checks passed; fused CUDA execution still requires GPU smoke',
                datasets=datasets, export_validation=export_validation),indent=2)); return
        output.mkdir(parents=True,exist_ok=True)
        from evaluation.workers.video_runtime import gpu_lock, ensure_gpu_idle
        from evaluation.runners.run_lmms_matrix import environment
        own_files=[ROOT/'evaluation/protocols/artifact_layout.py',
            ROOT/'evaluation/protocols/image_pilot.py',
            ROOT/'evaluation/protocols/evaluation_progress.py',
            ROOT/'evaluation/provenance/output_layout_20261125/paths.json',
            ROOT/'evaluation/provenance/output_layout_20261125/sources.json',Path(__file__),ROOT/'evaluation/protocols/gpu_job_queue.py',ROOT/'evaluation/protocols/gpu_reservation.py',ROOT/'evaluation/tests/check_int4_kernel.py',ROOT/'evaluation/protocols/token_reduction_runtime.py',
            ROOT/'evaluation/protocols/int4_gemm.py',ROOT/'evaluation/protocols/video_protocol.py',ROOT/'evaluation/protocols/video_population.py',
            ROOT/'evaluation/protocols/local_scoring.py',ROOT/'evaluation/runners/run_lmms_matrix.py',
            ROOT/'evaluation/runners/run_local_development.py',ROOT/'evaluation/protocols/matched_protocol.py',ROOT/'evaluation/paths.py',
            ROOT/'evaluation/runners/run_constrained_matrix_evals.py',
            ROOT/'evaluation/audits/summarize_constrained_evals.py',ROOT/'qwen-vl-finetune/scripts/constrained_experiment.py',
            ROOT/'qwen-vl-finetune/qwenvl/quantize/qat_to_awq.py',ROOT/'qwen-vl-finetune/qwenvl/quantize/awq_linear.py']
        from evaluation.runners.run_constrained_matrix_evals import suites as image_scripts
        own_files += [ROOT/'evaluation'/item[0] for item in image_scripts().values()]
        if args.w8_runtime:
            own_files += [ROOT/'evaluation/protocols'/name for name in ('fastv_runtime.py', 'qat_w8_runtime.py', 'int8_gemm.py')]
        if 'dynamic_fastv' in methods:
            own_files.append(ROOT/'evaluation/protocols/dynamic_fastv_runtime.py')
        if feature_methods:
            from evaluation.protocols.feature_reduction_contract import SOURCES
            own_files += [ROOT / name for name in SOURCES]
        if args.image_pilot_samples is not None:
            own_files += [ROOT/'evaluation/audits/rescore_saved_protocols.py',
                ROOT/'experiments/qat_w8a16_fastv_576_seed42/run_static_pilot.sh']
        frozen=dict(policy=policy,experiment=exp.spec,limit=args.smoke,environment=environment(),triton_version=importlib.metadata.version('triton'),
                    dataset_policy='Per-suite locked annotations/assets; subset runs share the same protocol',
                    code={str(f.relative_to(ROOT)):sha(f) for f in own_files})
        with (output/'.matrix.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pin(output/'protocol.json',frozen)
            for suite,info in datasets.items():
                pin(output/'datasets'/f'{suite}.json',info)
            sidecar_sha256=None
            for model in models:
                print(f'{dt.datetime.now(dt.timezone.utc).isoformat()} PREFLIGHT provenance hashes {model}', flush=True)
                provenance=exp.provenance(model)
                if model in export_validation:
                    provenance['export_validation'] = export_validation[model]
                if model=='qat_w4':
                    sidecar_sha256=sha(exp.paths[model]/'qat_quantized_weights.bin')
                    provenance['qat_sidecar_sha256']=sidecar_sha256
                pin(output/model/'model_provenance.json',provenance)
            if 'qat_w4' in models:
                for gpu in gpus:
                    if reservations is None:
                        ensure_gpu_idle(gpu)
                    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=gpu,
                             TRITON_CACHE_DIR=str(exp.directory/'outputs/cache/triton'))
                    gate_log=output/f'int4_kernel_validation_gpu{gpu}.log'
                    print(f'INT4 numerical gate: GPU {gpu}: {gate_log}',flush=True)
                    with gate_log.open('w') as log:
                        command=[sys.executable,str(ROOT/'evaluation/tests/check_int4_kernel.py')]
                        if reservations is not None:
                            from tempfile import TemporaryDirectory
                            from evaluation.protocols.gpu_reservation import run_reserved_worker
                            with TemporaryDirectory(prefix=f'kernel_handoff_gpu{gpu}_',dir=output) as gate_dir:
                                command += ['--handoff-dir',gate_dir,'--controller-pid',str(os.getpid())]
                                rc=run_reserved_worker(command,env,log,Path(gate_dir),gpu,reservations)
                            if rc:
                                raise subprocess.CalledProcessError(rc,command)
                        else:
                            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    if reservations is not None:
                        reservations.acquire(gpu)
            def run_job(job, gpu):
                if job['model']=='qat_w4':
                    job.update(packed_cache=str(exp.directory/'outputs/cache/packed_qat_w4'), sidecar_sha256=sidecar_sha256)
                directory=output/job['model']/job['suite']/configuration_id(job['method'],job['retention'])
                if verified_completion(directory):
                    return None
                if reservations is None:
                    ensure_gpu_idle(gpu)
                job.update(reserve_gpus=reservations is not None, controller_pid=os.getpid())
                attempt=directory/dt.datetime.now(dt.timezone.utc).strftime('attempt_%Y%m%dT%H%M%S_%fZ')
                attempt.mkdir(parents=True); write(attempt/'job.json',dict(job,gpu=gpu))
                env={k:v for k,v in os.environ.items() if k not in ('RANK','LOCAL_RANK','WORLD_SIZE')}
                env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE='1',
                    PYTHONUNBUFFERED='1',
                    TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                    TRITON_CACHE_DIR=str(exp.directory/'outputs/cache/triton'))
                print(f'GPU {gpu} RUN {job["model"]}/{job["suite"]}/{directory.name}: {attempt/"run.log"}',flush=True)
                with (attempt/'run.log').open('w') as log:
                    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(attempt/'job.json')]
                    if reservations is not None:
                        from evaluation.protocols.gpu_reservation import run_reserved_worker
                        rc=run_reserved_worker(command,env,log,attempt,gpu,reservations)
                    else:
                        rc=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
                if reservations is not None and gpu not in reservations.processes:
                    reservations.acquire(gpu)
                write(attempt/'exit.json',dict(returncode=rc))
                print(f'{dt.datetime.now(dt.timezone.utc).isoformat()} FINISHED GPU {gpu} '
                    f'{job["model"]}/{job["suite"]}/{directory.name} returncode={rc} log={attempt/"run.log"}', flush=True)
                if rc or not (attempt/'validated.json').exists():
                    return str(directory)
                done=read(attempt/'validated.json')
                artifacts=[f for f in attempt.iterdir() if f.is_file() and f.name!='run.log']
                done.update(attempt=attempt.name,sha256={f.name:sha(f) for f in artifacts})
                pin(directory/'COMPLETE.json',done)
            if args.image_pilot_samples is not None:
                from evaluation.protocols.image_pilot import run_paired_jobs
                failed=run_paired_jobs(jobs, lambda job: run_job(job,gpus[0]),
                    lambda job: verified_completion(output/job['model']/job['suite']/configuration_id(job['method'],job['retention'])))
            else:
                failed=run_gpu_queue(jobs,gpus,run_job)
            summary(output,models,suites,configs)
        if failed:
            raise SystemExit('Incomplete jobs: '+', '.join(failed))


if __name__=='__main__':
    if '--worker' in sys.argv:
        worker(sys.argv[sys.argv.index('--worker')+1])
    else:
        main()
