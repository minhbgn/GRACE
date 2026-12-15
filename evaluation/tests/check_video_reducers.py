"""Bounded real-clip gate for global video adapters, run via the joint controller."""
import torch

from evaluation.protocols import postquant_images as p
from evaluation.protocols.feature_selectors import config_from_policy, dart_select, select_raters, sparse_plan
from evaluation.protocols.feature_reduction_runtime import apply_groups
from evaluation.protocols.video_reducers import video_generate
from evaluation.tests.video_fastv_checks import extend_prefix, reconstructed_prefix_reference, reference_selection


def reference_transform(model, features, method, policy):
    """Independent dense priority table, original image selectors and group application."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv
    decoder = model.model.language_model
    device = decoder.embed_tokens.weight.device
    config = config_from_policy(method, .5, policy)
    raters = select_raters(features[0][0].to(device), features[2][0].to(device))
    original = torch.arange(features[0].shape[1], device=device)
    plans = []

    def transform(i, previous, hidden, positions, mask, deep, n, keys):
        nonlocal original
        if i not in config.score_layers:
            return hidden, positions, mask, deep, n
        layer = decoder.layers[i]
        k = torch.cat(keys, dim=-2)[..., :n, :]
        visual = mask[0,:n]
        if method == 'dart':
            ids, _ = dart_select(decoder.norm(hidden[:,:n])[0], k.transpose(1,2).reshape(n,-1),
                                 visual, config)
            keep = (visual.long().cumsum(0)-1)[ids[visual[ids]]]
            groups, centers = [], []
        else:
            attn = layer.self_attn
            physical = torch.searchsorted(original, raters)
            queries = []
            for ids in physical.split(8):
                raw = previous[:,ids]
                q = attn.q_proj(layer.input_layernorm(raw)).view(1,len(ids),-1,attn.head_dim)
                q = attn.q_norm(q).transpose(1,2)
                q, _ = apply_rotary_pos_emb(q, q, *decoder.rotary_emb(raw, positions[...,ids]))
                queries.append(q)
            q = torch.cat(queries, dim=-2)
            logits = q.float() @ repeat_kv(k, attn.num_key_value_groups).float().transpose(-1,-2)
            logits *= attn.scaling
            logits.masked_fill_(torch.arange(n,device=device)[None] > physical[:,None], -torch.inf)
            priority = logits.softmax(-1)[0,:,:,visual].mean(0)
            keep, groups, centers, _ = sparse_plan(priority, hidden[0,:n][visual], config)
        plans.append((i, keep.tolist(), list(zip(centers, [g.tolist() for g in groups]))))
        combined = [x[None] for x in keep] + groups
        parts, ids, _ = apply_groups(hidden, positions, mask, deep, combined, keep.tolist()+centers)
        new_count = len(ids) - (hidden.shape[1]-n)
        original = original[ids[:new_count]]
        return *parts, new_count

    return transform, plans


@torch.inference_mode()
def adapter_checks(model, features, policy, method, groups, chunk=512, cap=3):
    checks = []
    for retention in (1., .5):
        actual, plans, indices = [], [], []
        def observe(step, state, logits):
            actual.append(logits.cpu())
            indices.append(state.indices.tolist())
            if not step and method != 'dynamic_fastv':
                plans.extend((i,k.tolist(),g) for i,k,g in state.plans)

        def run(observer=None):
            return video_generate(model, features, method, cap, set(), policy, fixed=True,
                retention=retention, groups=groups, chunk_size=chunk,
                require_bf16=features[0].dtype == torch.bfloat16, observe=observer)

        tokens, trace = run(observe)
        again, repeated = run()
        p.require(torch.equal(tokens, again) and all(trace.get(k) == repeated.get(k) for k in
            ('selected_visual_ids_by_step','selection_events','selected_positions','cache_lengths_by_step')),
            'Video repeat changed')
        ids = tokens[0].tolist()
        expected = []
        if method == 'dynamic_fastv':
            for step in range(cap):
                prefix = extend_prefix(model, features, ids[:step])
                full = reconstructed_prefix_reference(model, prefix, chunk_size=chunk)
                selected = reference_selection(full['scores'], prefix[2][0], retention)
                p.require(indices[step] == selected, 'Dynamic global selection mismatch')
                ref = full if retention == 1 else reconstructed_prefix_reference(
                    model, prefix, indices=selected, chunk_size=chunk)
                expected.append(ref['logits'][0])
        else:
            transform, reference = (reference_transform(model, features, method, policy)
                                    if retention < 1 else (None, []))
            ref = reconstructed_prefix_reference(model, features, tokens=ids[:-1],
                                                   chunk_size=chunk, transform=transform)
            p.require(reference == plans, 'Dense and tiled selection plans differ')
            expected = ref['logits']
        if retention == 1:
            from evaluation.tests.check_video_fastv_w8 import capture_logits
            from evaluation.protocols.video_memory_runtime import decoder_greedy_chunked
            with capture_logits(model) as native:
                if method == 'dynamic_fastv':
                    for step in range(cap):
                        decoder_greedy_chunked(model,extend_prefix(model,features,ids[:step]),
                                               1,set(),fixed=True,chunk_size=chunk)
                else:
                    decoder_greedy_chunked(model,features,cap,set(),fixed=True,chunk_size=chunk)
            for a,b in zip(actual,native,strict=True):
                torch.testing.assert_close(a,b,rtol=.01,atol=.01)
                p.require(torch.equal(a.argmax(-1),b.argmax(-1)), 'Native no-op greedy mismatch')
        tolerance = .01 if retention == 1 else .03
        errors = []
        for a,b in zip(actual,expected,strict=True):
            torch.testing.assert_close(a,b,rtol=tolerance,atol=tolerance)
            p.require(torch.equal(a.argmax(-1),b.argmax(-1)), 'Reference greedy token mismatch')
            errors.append(float((a.float()-b.float()).abs().max()))
        checks.append(dict(retention=retention, native_steps=cap if retention == 1 else 0, repeat_exact=True, greedy_exact=True,
            reference_steps=len(errors), max_abs_error=max(errors), selection_calls=trace['selection_calls']))
    return checks, trace


@torch.inference_mode()
def check_priority_storage(model, features, policy, method, groups, trace, chunk=512):
    """Exercise the large-matrix destination on the same bounded gate input."""
    from unittest.mock import patch
    from evaluation.protocols import video_reducers
    with patch.object(video_reducers, 'CAT_LIMIT_BYTES', 0):
        _, alternate = adapter_checks(model, features, policy, method, groups, chunk=chunk)
    for a,b in zip(trace['selection_events'], alternate['selection_events'], strict=True):
        p.require(not a['priority_preallocated'] and b['priority_preallocated']
                  and dict(a, priority_preallocated=True) == b, 'Priority storage changed selection or rank')
    return True


def _vision_features(visual, pixels, grid):
    """Native vision calls on a preloaded clip, independent of streaming and its offsets."""
    result = visual(pixels, grid_thw=grid, return_dict=True)
    return [result.pooler_output, *result.deepstack_features]


def _grouped_reference(visual, pixels, grid):
    groups, h, w = grid[0].tolist()
    group_grid = grid.new_tensor([[1, h, w]])
    outputs = [_vision_features(visual, part, group_grid)
               for part in pixels.reshape(groups, h*w, -1).unbind()]
    return [torch.cat(parts).cpu() for parts in zip(*outputs, strict=True)]


def _fp32_control(visual, pixels, grid):
    """Compare both launch geometries on a separate vision-only copy of the stored weights."""
    import copy
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from evaluation.protocols.w8_parity_diagnostics import fp32_reference_precision

    cudnn = torch.backends.cudnn
    with fp32_reference_precision(pixels.device.type), sdpa_kernel(SDPBackend.MATH), cudnn.flags(
            enabled=cudnn.enabled, benchmark=cudnn.benchmark, deterministic=cudnn.deterministic,
            allow_tf32=False):
        reference = copy.deepcopy(visual).float().eval()
        rounded = pixels.float()
        whole = [x.cpu() for x in _vision_features(reference, rounded, grid)]
        grouped = _grouped_reference(reference, rounded, grid)
    return grouped, whole


def _vision_stats(actual, expected, tolerance):
    from evaluation.protocols.w8_parity_diagnostics import comparison_stats
    return [comparison_stats(a, b, atol=tolerance, rtol=tolerance)
            for a, b in zip(actual, expected, strict=True)]


@torch.no_grad()
def check_vision(model, inputs):
    """Separate streaming correctness from native BF16 batch-shape sensitivity."""
    from contextlib import ExitStack
    from evaluation.protocols import postquant_videos as v
    from evaluation.protocols.postquant_video_worker import streamed_vision
    from evaluation.protocols.video_memory_runtime import host_features
    from evaluation.protocols.token_reduction_runtime import prepare_features
    from evaluation.protocols.w8_parity_diagnostics import full_precision_reduction, precision_settings

    grid = inputs['video_grid_thw']
    groups, height, width = grid[0].tolist()
    pixels = inputs['pixel_values_videos'].to(grid.device)
    visual = model.model.visual
    rounded = pixels.to(torch.bfloat16)
    # Capture where the two *native* launches first differ. Keep activations
    # only for this small clip and only on the host. No tensors go in reports.
    stages = [('patch_embed', visual.patch_embed)]
    stages.extend((f'block_{i}', block) for i,block in enumerate(visual.blocks))
    stages.append(('merger', visual.merger))
    snapshots = {name: [] for name,_ in stages}

    def capture(name):
        def hook(module, args, output):
            snapshots[name].append(output.detach().cpu())
        return hook

    with ExitStack() as stack:
        for name,module in stages:
            stack.callback(module.register_forward_hook(capture(name)).remove)
        full = host_features(prepare_features(model, dict(inputs,pixel_values_videos=pixels)))
        grouped = _grouped_reference(visual, rounded, grid)
    stage_stats = []
    for name,_ in stages:
        whole,*parts = snapshots.pop(name)
        p.require(len(parts) == groups, 'Incomplete vision probe: ' + name)
        diff = (torch.cat(parts).float()-whole.float()).abs()
        stage_stats.append(dict(name=name, max_abs=float(diff.max()), different=int(diff.count_nonzero())))
    with streamed_vision(model):
        features = host_features(prepare_features(model, inputs))
    with streamed_vision(model, chunk=groups):
        uncut = host_features(prepare_features(model, inputs))

    mask = inputs['input_ids'].cpu() == model.config.video_token_id
    text = model.model.get_input_embeddings()(inputs['input_ids']).cpu()
    p.require(all(torch.equal(x[2],mask) and torch.equal(x[1],full[1])
                  and torch.equal(x[0][~mask],text[~mask]) for x in (features,uncut,full)),
              'Video mask, positions or text embeddings changed')
    n = int(mask.sum())
    p.require(n == groups*height*width//visual.spatial_merge_size**2 and
              len(grouped) == 1 + len(visual.deepstack_visual_indexes),
              'Incomplete visual or DeepStack coverage')
    # Native per-group outputs must match in their original temporal order.
    # Also exercise the entire streaming path with one whole-clip chunk.
    def rows(x):
        return [x[0][mask], *x[3]]
    # Repeat the historical GEMM diagnostic on native vision alone. Never
    # change the precision settings used to produce the decoder input.
    settings = precision_settings()
    with full_precision_reduction():
        precise = _grouped_reference(visual, rounded, grid)
        precise_full = [x.cpu() for x in _vision_features(visual, rounded, grid)]
    split32, full32 = _fp32_control(visual, rounded, grid)
    p.require(precision_settings() == settings, 'Vision diagnostic altered matmul settings')
    report = dict(contract=v.VISION_CONTRACT, grid=grid[0].tolist(), structure_exact=True,
                  precision_settings=settings,
                  bf16_reduced_reduction_disabled=_vision_stats(precise,precise_full,.01),
                  grouped_bf16=_vision_stats(rows(features),grouped,0.),
                  whole_bf16=_vision_stats(rows(uncut),rows(full),0.),
                  cross_shape_fp32=_vision_stats(split32,full32,.01),
                  cross_shape_bf16=_vision_stats([features[0],*features[3]],[full[0],*full[3]],.01),
                  stages=stage_stats)
    return features,report


def run_gate(model_path, frozen, gpu, *, save_vision=None):
    from transformers import AutoProcessor
    from evaluation.protocols import postquant_videos as v
    from evaluation.protocols.postquant_video_worker import resolved_rows, rendered_rows
    from evaluation.protocols.video_protocol import local_video
    from evaluation.protocols.video_memory_runtime import adaptive_video_inputs
    from evaluation.protocols.video_fastv_runtime import validate_video_inputs
    from evaluation.protocols.video_fastv_contract import require_environment
    from evaluation.protocols.qat_w8_runtime import load_w8
    from evaluation.tests.check_fastv_w8 import environment

    suite = 'tempcompass'
    policy = frozen['policy']
    saved = p.read(p.SMOKE / 'gate.json')['environment']
    live = environment()
    require_environment(live, saved)
    torch.manual_seed(42)
    torch.set_grad_enabled(False)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    rows, _ = resolved_rows(suite, frozen['videos'][suite])
    rendered, _ = rendered_rows(suite, rows, policy)
    row = rendered[0]
    p.require(p.digest(row['prompt']) == frozen['video_prompt_hashes'][suite][0], 'Gate prompt changed')
    with local_video(row['asset']) as path:
        inputs, meta = adaptive_video_inputs(processor,row,path,policy,'baseline',1.,131072)
    control = next(v.controls(suite))
    p.require(v.sampling(meta) == control['baseline_sampling_identity'], 'Gate sampling changed')
    model, audit = load_w8(str(model_path), 'sdpa', packed=True, allow_fp16=False)
    inputs = inputs.to('cuda:0')
    validate_video_inputs(model, inputs)
    p.require(inputs['video_grid_thw'].tolist() == [[7,18,36]] and inputs['input_ids'].numel() == 1234,
              'Expected bounded Static 004 gate fixture')
    features,vision = check_vision(model,inputs)
    if save_vision is not None:
        save_vision(vision)
    for name in v.VISION_CHECKS:
        print(name, 'mismatched elements', [r.get('mismatched_elements') for r in vision[name]],
              'max abs', [r.get('max_abs') for r in vision[name]], flush=True)
    print('First native BF16 difference:', next((s for s in vision['stages'] if s['different']),None),flush=True)
    v.validate_vision(vision)
    if not all(r['passed'] for r in vision['cross_shape_bf16']):
        print('Native BF16 cross-shape disagreement. Inspect the vision diagnostics before benchmarking.',
              flush=True)
    p.require(audit['converted_modules'] == 196 and audit['exact_export_reconstruction']
              and audit['sidecar_sha256'] == frozen['model_identity']['qat_quantized_weights.bin'],
              'Video gate packing or model mismatch')
    n = int(features[2].sum())
    text = features[0].shape[1]-n
    groups = meta['adaptation']['temporal_groups']
    p.require((n,text,groups) == (1134,100,7), 'Expected bounded Static 004 gate fixture')
    results = {}
    for method in p.METHODS:
        print('Checking',method,flush=True)
        torch.cuda.reset_peak_memory_stats()
        before = audit['fused_calls']
        checks, trace = adapter_checks(model,features,policy['feature_reduction'],method,groups)
        v.validate_generation(method,trace,n,text,3,groups)
        if 'recovery' in frozen and method.startswith('sparsevlm'):
            check_priority_storage(model, features, policy['feature_reduction'], method, groups, trace)
        results[method] = dict(checks=checks, fused_w8_calls=audit['fused_calls']-before,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), trace=trace)
    return dict(status='passed', priority_storage_checked='recovery' in frozen, binding=v.binding(frozen), environment=live, gpu=int(gpu),
                baseline_sampling_identity=v.sampling(meta), vision=vision, adapter_checks=results, quality_pass=False)
