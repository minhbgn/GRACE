"""Offline scoring worker for frozen video subsets and actual packed W8."""
from contextlib import contextmanager
import json
import math
import resource
import tempfile
from pathlib import Path
import time

from evaluation.protocols.postquant_static import digest, numerical_video_check, read


def configure_tasks():
    from evaluation.runners import run_lmms_matrix as lmms
    lmms.VIDEO_TASKS = dict(lmms.VIDEO_TASKS,
        tempcompass=('tempcompass_multi_choice', 'tempcompass/tempcompass_mc.yaml', 'avg_accuracy,none', 1))
    return lmms


def resolved_rows(suite, manifest):
    from evaluation.protocols.video_protocol import DEFAULT_DATA, load_suite
    from evaluation.protocols.video_population import select_population
    rows, info = load_suite(suite, DEFAULT_DATA)
    rows, info = select_population(suite, rows, info, True)
    identity = digest([(r['id'], r['video_id'], r['gold'], r['category']) for r in rows])
    if (info['status'] != 'ready' or len(rows) != manifest['population_count'] or
            identity != manifest['population_identity'] or
            sorted(info.get('annotation_sha256', {}).values()) != sorted(manifest['annotation_sha256'].values())):
        raise ValueError('Video annotation/population/assets differ from frozen reference')
    chosen = []
    for item in manifest['selected']:
        row = rows[item['index']]
        if digest(row['id']) != item['question_identity'] or digest(row['video_id']) != item['video_identity']:
            raise ValueError('Selected question/video identity changed')
        chosen.append(row)
    return chosen, info


def rendered_rows(suite, rows, policy):
    from evaluation.protocols.video_protocol import DEFAULT_DATA
    lmms = configure_tasks()
    docs = lmms.video_documents(suite, rows, DEFAULT_DATA)
    with lmms.video_no_network():
        task = lmms.video_task(suite, policy, docs)
        result = [dict(row, prompt=task.doc_to_text(doc)) for row, doc in zip(rows, docs)]
    if any(not isinstance(row['prompt'], str) or not row['prompt'] for row in result):
        raise ValueError('Expected a nonempty pinned harness question string')
    return result, docs


def preflight_harness(suite, docs, expected_prompts, policy):
    """Exercise real pinned request construction/scoring with fixed CPU answers.

    This is an interface check, not inference or an accuracy result. The same
    manifest order and prompt identities must reach generate_until on the server.
    The nonempty response is independent of targets: pinned Video-MMMU treats
    an empty response as API Error, which its aggregate scorer excludes.
    """
    from lmms_eval import evaluator
    from lmms_eval.api.model import lmms as LmmsModel
    from lmms_eval.tasks import TaskManager
    from types import SimpleNamespace
    lmms = configure_tasks()
    seen = []
    class Probe(LmmsModel):
        def loglikelihood(self, requests):
            raise NotImplementedError
        def generate_until_multi_round(self, requests):
            raise NotImplementedError
        def generate_until(self, requests):
            replies = []
            for req in requests:
                prompt, _, _, doc_id, _, _ = req.args
                if doc_id != len(seen) or digest(prompt) != expected_prompts[doc_id]:
                    raise ValueError('Pinned harness request order/prompt differs from frozen manifest')
                seen.append(doc_id)
                replies.append('A')
            return replies
    with tempfile.TemporaryDirectory(prefix='grace-harness-preflight-') as scratch, lmms.video_no_network():
        task = lmms.video_task(suite, policy, docs)
        result = evaluator.simple_evaluate(model=Probe(), tasks=[task],
            task_manager=TaskManager(model_name='qwen3_vl'), batch_size=1, num_fewshot=0,
            limit=None, bootstrap_iters=0, log_samples=True,
            random_seed=42, numpy_random_seed=42, torch_random_seed=42, fewshot_random_seed=42,
            cli_args=SimpleNamespace(output_path=scratch, process_with_media=False))
    samples = result.pop('samples')[lmms.VIDEO_TASKS[suite][0]]
    validated = lmms.validate_result(result, samples, suite, None, lmms.VIDEO_TASKS)
    if seen != list(range(len(expected_prompts))) or validated['count'] != len(expected_prompts):
        raise ValueError('Pinned harness preflight coverage mismatch')
    from evaluation.protocols.video_representative import load_videommmu_scorers
    helpers = load_videommmu_scorers(lmms.SOURCE / 'lmms_eval/tasks/videommmu/utils.py') if suite.startswith('videommmu') else None
    estimates = weighted_result(suite, samples, [dict(expansion_weight=1.)] * len(samples), len(samples), helpers)
    if not math.isclose(validated['score_percent'], estimates['sample_accuracy_percent'], abs_tol=.00051):
        raise ValueError('Pinned scalar/native aggregate scorer disagreement in CPU preflight')
    return dict(status='passed', requests=len(seen), sample_identity=validated['sample_identity'], inference_executed=False,
                prompt_identity=digest(expected_prompts), scalar_aggregate_consistent=True,
                synthetic_response_nonempty=True)


@contextmanager
def streamed_vision(model, chunk=1):
    from evaluation.protocols.video_memory_runtime import install_streamed_vision
    original = model.model.get_video_features
    install_streamed_vision(model, chunk)
    try:
        yield
    finally:
        model.model.get_video_features = original


def measured_once(model, inputs, method, cap, *, fixed=False, memory_limit_bytes=None,
                  retention=.5, capture_features=None):
    import torch
    from evaluation.protocols.token_reduction_runtime import prepare_features
    from evaluation.protocols.video_memory_runtime import decoder_greedy_chunked, host_features
    from evaluation.protocols.video_fastv_runtime import (
        EXECUTION, FastVConfig, validate_video_inputs, video_fastv_greedy, unpack_indices,
    )
    if method not in ('baseline', 'fastv'):
        raise ValueError('Unsupported video method')
    validate_video_inputs(model, inputs)
    sync = lambda: torch.cuda.synchronize() if model.model.get_input_embeddings().weight.device.type == 'cuda' else None
    sync(); started = time.perf_counter()
    prepared = prepare_features(model, inputs)
    sync(); encoded = time.perf_counter()
    original, text = int(prepared[2].sum()), inputs['input_ids'].numel() - int(prepared[2].sum())
    prepared = host_features(prepared)
    from evaluation.protocols.video_fastv_runtime import validate_features
    validate_features(model, prepared, cap)
    if capture_features is not None:
        capture_features(prepared)
    sync(); staged = time.perf_counter()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    if method == 'baseline':
        generated, stats = decoder_greedy_chunked(model, prepared, cap, eos, fixed, chunk_size=512)
        stats['decoder_layer_visual_tokens'] = [original] * len(model.model.language_model.layers)
        stats['input_visual_tokens'] = original
        cache_length = stats['final_kv_tokens']
        cfg = model.config.text_config
        per_token = 2 * cfg.num_key_value_heads * cfg.head_dim * prepared[0].element_size()
        stats.update(final_kv_tokens_by_layer=[cache_length] * cfg.num_hidden_layers,
            final_kv_bytes_by_layer=[cache_length * per_token] * cfg.num_hidden_layers,
            final_kv_bytes=cache_length * per_token * cfg.num_hidden_layers)
    else:
        generated, stats = video_fastv_greedy(model, prepared, cap, eos, FastVConfig(retention, 1), fixed,
            memory_limit_bytes=memory_limit_bytes)
        groups = inputs['_video_adaptation']['temporal_groups']
        if original % groups:
            raise ValueError('Temporal groups do not cover adapted visual IDs')
        visual_ids = torch.tensor(unpack_indices(stats['selected_visual_ids']), dtype=torch.long)
        stats['retained_visual_tokens_by_temporal_group'] = torch.bincount(
            visual_ids // (original // groups), minlength=groups).tolist()
    sync(); elapsed = time.perf_counter() - started
    return generated, dict(stats, original_input_visual_tokens=original, input_text_tokens=text,
        output_text_tokens=generated.numel(), vision_and_embedding_seconds=encoded - started,
        initial_host_staging_seconds=staged - encoded, reduction_seconds=stats.get('selector_seconds', 0.),
        model_seconds=elapsed, execution=EXECUTION, video_adaptation=inputs['_video_adaptation'])


def weighted_result(suite, samples, selected, population_count, scoring_helpers):
    from evaluation.protocols.video_representative import sample_score
    if len(samples) != len(selected):
        raise ValueError('Weighted scoring coverage mismatch')
    indexed = {row['doc_id']: row for row in samples}
    if set(indexed) != set(range(len(selected))):
        raise ValueError('Weighted scoring document identity mismatch')
    correctness = [sample_score(suite, indexed[i], scoring_helpers) for i in range(len(selected))]
    if any(value is None for value in correctness):
        missing = [i for i, value in enumerate(correctness) if value is None]
        raise ValueError(f'Unsupported/missing saved scalar correctness at doc IDs {missing[:10]} '
                         f'({len(missing)} total); no judge fallback')
    return dict(weighted_estimated_accuracy_percent=100 * sum(item['expansion_weight'] * correct
        for item, correct in zip(selected, correctness)) / population_count,
        sample_accuracy_percent=100 * sum(correctness) / len(correctness),
        population_questions=population_count, sampled_questions=len(correctness),
        correctness_by_doc=correctness,
        estimator='Horvitz_Thompson_known_population_total', fresh_w8_full_population_validated=False)


def video_worker(job_path, progress, *, measure=measured_once, validate=numerical_video_check, journal=None):
    import torch
    from transformers import AutoProcessor, GenerationConfig
    from lmms_eval.api.model import lmms as LmmsModel
    from lmms_eval import evaluator
    from lmms_eval.tasks import TaskManager
    from lmms_eval.utils import handle_non_serializable
    from types import SimpleNamespace
    from evaluation.protocols.qat_w8_runtime import load_w8
    from evaluation.protocols.video_protocol import local_video
    from evaluation.protocols.video_memory_runtime import adaptive_video_inputs
    from evaluation.protocols.video_representative import load_videommmu_scorers
    from evaluation.runners.run_token_reduction_matrix import aggregate_telemetry
    from evaluation.runners.run_lmms_matrix import write

    job_path = Path(job_path)
    job, attempt = read(job_path), job_path.parent
    lmms = configure_tasks()
    torch.manual_seed(42)
    torch.set_grad_enabled(False)
    before_device = None
    if job.get('reserve_gpus'):
        from evaluation.protocols.gpu_reservation import await_gpu_handoff
        before_device = lambda: await_gpu_handoff(attempt, job['controller_pid'])
    dense = job.get('model') == 'released_bf16'
    if dense:
        from evaluation.protocols.token_reduction_runtime import load_model
        if job['method'] != 'baseline' or job['retention'] != 1. or job['w8_runtime'] is not None:
            raise ValueError('BF16 is the unpruned reference only')
        model, audit = load_model(job['model_path'], False, 'sdpa', before_device=before_device)
    else:
        model, audit = load_w8(job['model_path'], 'sdpa', packed=True, allow_fp16=False,
            before_device=before_device, progress=progress)
    processor = AutoProcessor.from_pretrained(job['model_path'], local_files_only=True)
    processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    model.generation_config = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.,
        use_cache=True, eos_token_id=processor.tokenizer.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id)
    manifest, policy = job['video_manifest'], job['policy']
    rows, info = resolved_rows(job['suite'], manifest)
    rendered, docs = rendered_rows(job['suite'], rows, policy)
    if [digest(row['prompt']) for row in rendered] != job['video_prompt_hashes']:
        raise ValueError('Pinned harness prompt changed after preflight')
    with lmms.video_no_network():
        task = lmms.video_task(job['suite'], policy, docs)
    telemetry = []
    memory_limit = min(36 * 1024**3, int(.9 * torch.cuda.get_device_properties(0).total_memory))
    eos = processor.tokenizer.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]

    class Adapter(LmmsModel):
        def loglikelihood(self, requests):
            raise NotImplementedError

        def generate_until_multi_round(self, requests):
            raise NotImplementedError

        def generate_until(self, requests):
            answers = []
            for req in requests:
                request_started = time.perf_counter()
                prompt, _, _, doc_id, task_name, split = req.args
                if doc_id != len(telemetry):
                    raise ValueError('Harness request order differs from frozen question manifest')
                row = dict(json.loads(self.task_dict[task_name][split][doc_id]['_grace_row']), prompt=prompt)
                if digest(prompt) != job['video_prompt_hashes'][doc_id]:
                    raise ValueError('Actual harness request prompt differs from CPU preflight')
                restored = journal is not None and doc_id < len(journal.saved)
                imported = journal is not None and doc_id < len(journal.imported)
                needs_profile = (imported and doc_id < policy['profile_samples']
                                 and not journal.imported[doc_id][1]['fixed_output_profile_records'])
                if restored or (imported and not needs_profile):
                    raw, result = journal.saved[doc_id] if restored else journal.reuse(doc_id)
                    telemetry.append(result)
                    answers.append(raw)
                    with (attempt / 'telemetry.jsonl').open('a') as stream:
                        stream.write(json.dumps(result) + '\n')
                    progress.event('restored_prefix', index=doc_id, completed=len(telemetry))
                    continue
                progress.event('request_preprocessing', index=doc_id, total=len(rows))
                with local_video(row['asset']) as path:
                    inputs, meta = adaptive_video_inputs(processor, row, path, policy,
                        job['method'], job['retention'], decoder_token_cap=131072)
                if imported and digest(meta) != journal.imported[doc_id][1]['sampling_identity']:
                    raise ValueError('Reused input changed before profiling')
                inputs = inputs.to('cuda:0')
                preprocessed = time.perf_counter() - request_started
                profile, profile_records, profile_started = [], [], time.perf_counter()
                def profile_once(kind, repeat):
                    calls = audit['fused_calls']
                    torch.cuda.reset_peak_memory_stats()
                    _, measured = measure(model, inputs, job['method'], policy['profile_tokens'], fixed=True,
                        memory_limit_bytes=memory_limit)
                    measured.update(kind=kind, repeat=repeat, fused_w8_calls=audit['fused_calls'] - calls,
                        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
                    if ((measured['fused_w8_calls'] != 0 if dense else measured['fused_w8_calls'] <= 0)
                            or measured['peak_gpu_allocated_bytes'] > memory_limit):
                        raise RuntimeError('Video profile packing/memory validation failed')
                    profile_records.append(measured)
                    return measured['model_seconds']
                if doc_id < policy['profile_samples']:
                    for repeat in range(policy['profile_warmup']):
                        progress.event('profile_warmup', index=doc_id)
                        profile_once('warmup', repeat)
                    for repeat in range(policy['profile_repeats']):
                        progress.event('profile_repeat', index=doc_id, repeat=repeat + 1)
                        profile.append(profile_once('measured_repeat', repeat))
                profile_wall = time.perf_counter() - profile_started
                if imported:
                    # This input moved into the first three. Only its fixed-length diagnostic was missing.
                    raw, result = journal.reuse(doc_id, profile=(meta, profile, profile_records, profile_wall))
                    telemetry.append(result)
                    answers.append(raw)
                    with (attempt / 'telemetry.jsonl').open('a') as stream:
                        stream.write(json.dumps(result) + '\n')
                    progress.event('restored_prefix', index=doc_id, completed=len(telemetry))
                    continue
                torch.cuda.reset_peak_memory_stats()
                before = audit['fused_calls']
                progress.event('generation_start', index=doc_id)
                generated, result = measure(model, inputs, job['method'], 256, memory_limit_bytes=memory_limit)
                raw = processor.tokenizer.decode(generated[0], skip_special_tokens=True)
                elapsed = time.perf_counter() - request_started
                result.update(index=doc_id, source_index=manifest['selected'][doc_id]['index'],
                    question_identity=manifest['selected'][doc_id]['question_identity'],
                    expansion_weight=manifest['selected'][doc_id]['expansion_weight'],
                    preprocessing_seconds=preprocessed, profiling_overhead_seconds=profile_wall,
                    request_wall_including_profiles=elapsed, request_seconds=elapsed - profile_wall,
                    fixed_output_profile_seconds=profile, fixed_output_profile_tokens=policy['profile_tokens'],
                    fixed_output_profile_records=profile_records, sampling_identity=digest(meta),
                    baseline_sampling_identity=digest(dict(meta, adaptation={k: v for k, v in
                        meta['adaptation'].items() if k not in ('requested_method', 'requested_retention')})),
                    worker_peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                    fused_w8_calls=audit['fused_calls'] - before, fused_int4_calls=0,
                    generated_token_ids=generated[0].tolist(), max_new_tokens=256,
                    hit_token_cap=generated.numel() == 256 and int(generated[0, -1]) not in eos,
                    actual_retention=result['input_visual_tokens'] / result['original_input_visual_tokens'])
                if result['peak_gpu_allocated_bytes'] > memory_limit:
                    raise RuntimeError('Peak video memory exceeds declared budget')
                if journal is not None:
                    journal.persist(raw, result, meta)
                telemetry.append(result)
                with (attempt / 'telemetry.jsonl').open('a') as stream:
                    stream.write(json.dumps(result) + '\n')
                with (attempt / 'video_inputs.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(id=row['id'], doc_id=doc_id, sampling=meta)) + '\n')
                progress.event('request_complete', index=doc_id, completed=len(telemetry),
                    generated_tokens=generated.numel(), request_seconds=result['request_seconds'])
                if result['hit_token_cap']:
                    progress.event('output_cap_reached', level='WARNING', index=doc_id)
                answers.append(raw)
            return answers

    try:
        with streamed_vision(model), lmms.video_no_network():
            result = evaluator.simple_evaluate(model=Adapter(), tasks=[task],
                task_manager=TaskManager(model_name='qwen3_vl'), batch_size=1, num_fewshot=0,
                limit=None, bootstrap_iters=0, log_samples=True,
                random_seed=42, numpy_random_seed=42, torch_random_seed=42, fewshot_random_seed=42,
                cli_args=SimpleNamespace(output_path=str(attempt), process_with_media=False))
        samples = result.pop('samples')[lmms.VIDEO_TASKS[job['suite']][0]]
        (attempt / 'results.json').write_text(json.dumps(result, default=handle_non_serializable, indent=2) + '\n')
        (attempt / 'samples.jsonl').write_text(''.join(json.dumps(row, default=handle_non_serializable) + '\n' for row in samples))
        validated = lmms.validate_result(result, samples, job['suite'], None, lmms.VIDEO_TASKS)
        if validated['count'] != len(rows):
            raise ValueError('Video selected population was not fully evaluated')
        validate(job, telemetry, len(model.model.language_model.layers))
        helpers = load_videommmu_scorers(lmms.SOURCE / 'lmms_eval/tasks/videommmu/utils.py') if job['suite'].startswith('videommmu') else None
        estimates = weighted_result(job['suite'], samples, manifest['selected'], manifest['population_count'], helpers)
        correctness = estimates.pop('correctness_by_doc')
        with (attempt / 'scoring_numeric.jsonl').open('x') as stream:
            for ordinal, (item, correct) in enumerate(zip(manifest['selected'], correctness, strict=True)):
                stream.write(json.dumps(dict(index=ordinal, source_index=item['index'],
                    question_identity=item['question_identity'], expansion_weight=item['expansion_weight'],
                    correct=correct)) + '\n')
        if not math.isclose(validated['score_percent'], estimates['sample_accuracy_percent'], abs_tol=.00051):
            raise ValueError('Pinned aggregate scorer disagrees with saved scalar correctness')
        estimates.update(projected_model_seconds=sum(r['expansion_weight'] * r['model_seconds'] for r in telemetry),
            projected_request_seconds=sum(r['expansion_weight'] * r['request_seconds'] for r in telemetry),
            subset_identity=manifest['subset_identity'])
        validated.update(metric='sample_accuracy_and_weighted_population_estimate',
            population_estimates=estimates, output_cutoffs=sum(r['hit_token_cap'] for r in telemetry),
            telemetry=aggregate_telemetry(telemetry), quality_pass=False)
        if journal is not None:
            validated['restored_rows'] = len(journal.saved)
            if journal.imported:
                validated['imported_rows'] = len(journal.imported)
        write(attempt / 'dataset.json', info)
        write(attempt / 'validated.json', validated)
        progress.event('validation_passed', count=len(rows), score=validated['score_percent'])
    finally:
        write(attempt / 'runtime.json', audit)
