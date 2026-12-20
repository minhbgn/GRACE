"""Isolated execution experiments. No changes to the source-pinned reference adapters."""
from contextlib import contextmanager
from time import perf_counter
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

from evaluation.protocols.fastv_runtime import FastVConfig
from evaluation.protocols.feature_selectors import config_from_policy
from evaluation.protocols.postquant_images import FOLLOWUP, require
from evaluation.protocols.postquant_video_worker import measured_once, streamed_vision
from evaluation.protocols.token_reduction_runtime import prepare_features
from evaluation.protocols.video_fastv_runtime import (
    ChunkedStaticFastV, chunk_attention_mask, unpack_indices, validate_features, validate_video_inputs,
)
from evaluation.protocols.video_memory_runtime import decoder_greedy_chunked, host_features
from evaluation.protocols.video_reducers import VideoFeatures
from evaluation.protocols.video_trial_inputs import CANDIDATES, REFERENCE


@contextmanager
def vision(model, execution):
    if not execution.pooled_device:
        with streamed_vision(model, execution.groups):
            yield
        return

    core = model.model
    original = core.get_video_features
    weight = next(core.visual.parameters())
    merge = model.config.vision_config.spatial_merge_size

    def buffered(pixels, grid, *, return_dict=True):
        require(return_dict and pixels.device.type == 'cpu' and grid.shape == (1, 3), 'Invalid video stream')
        t, h, w = grid[0].tolist()
        require(min(t, h, w) > 0 and h % merge == w % merge == 0 and len(pixels) == t*h*w,
                'Invalid video coverage')
        rows = h*w // merge**2
        buffers = None
        for i, part in enumerate(pixels.split(h*w)):
            result = original(part.to(weight), grid.new_tensor([[1, h, w]]), return_dict=True)
            pooled, = result.pooler_output
            levels = (pooled, *result.deepstack_features)
            if buffers is None:
                require(len(levels) == 4, 'Expected pooled features and three DeepStack levels')
                buffers = [x.new_empty((rows*t, x.shape[-1])) for x in levels]
            for target, x in zip(buffers, levels, strict=True):
                require(x.shape == (rows, target.shape[-1]) and x.dtype == target.dtype and
                        x.device == weight.device, 'Vision level drift')
                target.narrow(0, rows*i, rows).copy_(x)
            del result, levels, pooled, x
        return SimpleNamespace(pooler_output=(buffers[0],), deepstack_features=buffers[1:])

    core.get_video_features = buffered
    try:
        yield
    finally:
        core.get_video_features = original


class AppendLayer(DynamicLayer):
    """Full attention only. Never return capacity padding to attention or selection."""
    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity

    def update(self, key_states, value_states, *args, **kwargs):
        start = self.get_seq_length()
        end = start + key_states.shape[-2]
        require(start < end <= self.capacity and key_states.shape == value_states.shape
                and key_states.ndim == 4 and key_states.shape[0] == 1, 'KV capacity or shape violation')
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            self.storage = [x.new_empty((1, x.shape[1], self.capacity, x.shape[3]))
                            for x in (key_states, value_states)]
        for store, x in zip(self.storage, (key_states, value_states), strict=True):
            target = store[..., start:end, :]
            require(target.shape == x.shape and store.dtype == x.dtype and store.device == x.device,
                    'KV append layout drift')
            target.copy_(x)
        self.keys, self.values = [x[..., :end, :] for x in self.storage]
        return self.keys, self.values


def allocate(cache, first, stop, count):
    for i in range(first, stop):
        require(type(cache.layers[i]) is DynamicLayer and not cache.get_seq_length(i),
                'Expected an unused full-attention layer')
        cache.layers[i] = AppendLayer(count + 256)


def device_features(model, features, cap):
    """Only the wide tensors stay resident. Metadata and stable selectors stay on CPU."""
    import transformers
    h, pos, mask, deep = features
    device = model.model.get_input_embeddings().weight.device
    require(transformers.__version__ == '5.9.0' and not model.training and not torch.is_grad_enabled()
            and h.ndim == 3 and h.shape[0] == 1 and h.shape[1] > 0 and 1 <= cap <= 256
            and mask.shape == h.shape[:2] and mask.dtype == torch.bool and mask.any() and not mask[0, -1]
            and pos.shape == (3, 1, h.shape[1]) and pos.dtype == torch.long and int(pos.min()) >= 0
            and max(h.shape[1], int(pos.max())+1) + cap <= model.config.text_config.max_position_embeddings,
            'Invalid device features, positions or context')
    require(len(deep) == 3 and all(x.shape == (int(mask.sum()), h.shape[-1]) for x in deep)
            and all(x.device == device and x.dtype == torch.bfloat16 and torch.isfinite(x).all()
                    for x in (h, *deep)), 'Invalid device feature precision, DeepStack or values')
    return h, pos.cpu(), mask.cpu(), deep


class TrialSegments:
    """Reuse original selection, gathering, cache checks and token decoding."""
    def __init__(self, model, features, config, *, execution, cap, limit):
        self.execution, self.replay = execution, False
        self.decoder = model.model.language_model
        self.device = self.decoder.embed_tokens.weight.device
        require(self.decoder.embed_tokens.weight.dtype == torch.bfloat16 and
                self.decoder.config._attn_implementation == 'sdpa' and
                all(kind == 'full_attention' for kind in getattr(self.decoder.config, 'layer_types', [])),
                'Expected native BF16 SDPA full attention')
        config.validate(len(self.decoder.layers))
        if execution.features_device:
            features = device_features(model, features, cap)
        else:
            validate_features(model, features, cap)
        self.model, self.features, self.chunk_size = model, features, execution.chunk
        self.config = config
        if isinstance(self, VideoFeatures):
            self.setting = config
            self.config = FastVConfig(1., config.score_layers[0])
            self.events, self.plans = [], []
        self.allow_fp16, self.require_bf16 = False, True
        self.cache = DynamicCache(config=self.decoder.config)
        self.original_count, self.original_visual = features[0].shape[1], int(features[2].sum())
        self.next_position = int(features[1].max()) + 1
        self.indices = torch.arange(self.original_count)
        self.memory_limit_bytes, self.steps = limit, 0
        self.scores = self.score_input = self.score_rope = None
        self.selection_calls = 0
        self.cache_history = []
        self.times = dict(prefix_prefill_seconds=0., suffix_prefill_seconds=0., selector_seconds=0., staging_seconds=0.)
        self.layer_visual_tokens = [self.original_visual] * len(self.decoder.layers)

    def segment(self, features, first, stop, *, capture):
        e = self.execution
        hidden, positions, visual, deep = features
        count = hidden.shape[1]
        if e.append_kv:
            allocate(self.cache, first, stop, count)
        if not (e.reuse_mask or e.boundary_device or e.features_device):
            return super().segment(features, first, stop, capture=capture)
        ranks = torch.nn.functional.pad(visual[0].long().cumsum(0), (1, 0))
        output_device = self.device if e.boundary_device else 'cpu'
        result = torch.empty_like(hidden, device=output_device) if capture else None
        for start in range(0, count, self.chunk_size):
            end = min(count, start + self.chunk_size)
            self.sync()
            stamp = perf_counter()
            local = hidden[:, start:end].to(self.device)
            pos = positions[..., start:end].to(self.device)
            mask = visual[:, start:end].to(self.device)
            a, b = int(ranks[start]), int(ranks[end])
            levels = {i: deep[i][a:b].to(self.device) for i in range(first, min(stop, len(deep))) if a < b}
            self.sync()
            self.times['staging_seconds'] += perf_counter() - stamp
            rope = self.decoder.rotary_emb(local, pos)
            # Reuse is scoped to this exact chunk, never across physical prefixes.
            cached = None
            for i in range(first, stop):
                layer = self.decoder.layers[i]
                require(self.cache.get_seq_length(i) == start, 'Physical prefix drift')
                if i == self.config.score_layer and end == count and self.config.retention < 1:
                    self.score_input = layer.input_layernorm(local[:, -1:]).clone()
                    self.score_rope = tuple(part[:, -1:].clone() for part in rope)
                key = (start, end, self.decoder.config._attn_implementation, local.device, local.dtype)
                if cached is None or cached[0] != key:
                    cached = key, chunk_attention_mask(end-start, start, backend=key[2],
                                                       device=local.device, dtype=local.dtype)
                local = layer(local, position_embeddings=rope, attention_mask=cached[1][0],
                              past_key_values=self.cache, use_cache=True, is_causal=cached[1][1])
                if not e.reuse_mask:
                    cached = None
                if i in levels:
                    local = self.decoder._deepstack_process(local, mask, levels.pop(i))
            del cached
            if capture:
                self.sync()
                stamp = perf_counter()
                result[:, start:end].copy_(local)
                self.sync()
                self.times['staging_seconds'] += perf_counter() - stamp
            last = local[:, -1:].clone()
            del local, rope
            self.memory_check()
        # Dynamic FastV needs the original levels again on its next prefix.
        if e.features_device and not self.replay:
            for i in range(first, min(stop, len(deep))):
                deep[i] = None
                self.features[3][i] = None
        return result if capture else last


class TrialFastV(TrialSegments, ChunkedStaticFastV):
    pass


class TrialFeatures(TrialSegments, VideoFeatures):
    pass


def dense(model, features, cap, eos, fixed, execution):
    decoder = model.model.language_model
    count = features[0].shape[1]
    history = []

    def supply_cache(module, args, kwargs):
        if kwargs.get('past_key_values') is None:
            cache = DynamicCache(config=decoder.config)
            allocate(cache, 0, len(decoder.layers), count)
            kwargs['past_key_values'] = cache

    def record(module, args, outputs):
        cache = outputs.past_key_values
        lengths = [cache.get_seq_length(i) for i in range(len(decoder.layers))]
        if lengths[0] >= count:
            require(lengths == [count+len(history)] * len(lengths), 'Dense cache drift')
            history.append(lengths)

    hook = decoder.register_forward_hook(record)
    setup = decoder.register_forward_pre_hook(supply_cache, with_kwargs=True) if execution.append_kv else None
    try:
        ids, stats = decoder_greedy_chunked(model, features, cap, eos, fixed, execution.chunk)
    finally:
        hook.remove()
        if setup:
            setup.remove()
    cfg = decoder.config
    size = 2 * cfg.num_key_value_heads * cfg.head_dim * features[0].element_size()
    n = int(features[2].sum())
    require(len(history) == ids.numel(), 'Dense cache history missing')
    stats.update(input_visual_tokens=n, decoder_layer_visual_tokens=[n]*len(decoder.layers),
                 cache_lengths_by_step=history, final_kv_tokens_by_layer=history[-1],
                 final_kv_bytes_by_layer=[x*size for x in history[-1]], final_kv_bytes=sum(history[-1])*size)
    return ids, stats


def reduced(model, features, method, policy, cap, eos, fixed, execution, limit):
    dynamic = method == 'dynamic_fastv'
    fast = dynamic or method == 'fastv'
    config = FastVConfig(.1, 1) if fast else config_from_policy(method, .1, policy)
    cls = TrialFastV if fast else TrialFeatures
    h, pos, mask, deep = features
    prefix = features
    device = model.model.get_input_embeddings().weight.device
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    ids, selections, reentry, lengths = [], [], [], []
    times, previous = {}, set()
    sync()
    start = perf_counter()
    for step in range(cap):
        if not step or dynamic:
            state = cls(model, prefix, config, execution=execution, cap=cap-step, limit=limit)
            state.replay = dynamic
            logits = state.prefill()
        else:
            logits = state.decode(embedding)
        require(torch.isfinite(logits).all(), 'Nonfinite logits')
        token = logits.argmax(-1)
        ids.append(token[0, 0])
        if dynamic:
            stats = state.telemetry()
            selections.append(stats['selected_visual_ids'])
            active = set(unpack_indices(selections[-1]))
            reentry.append(len(active - previous) if step else 0)
            previous = active
            lengths.append(state.cache_history[0])
            for key, value in state.times.items():
                times[key] = times.get(key, 0.) + value
            del state
        if not step:
            sync()
            prefill = perf_counter() - start
        if step+1 == cap or (not fixed and int(token[0, 0]) in eos):
            break
        embedding = model.model.get_input_embeddings()(token)
        if dynamic:
            if not step:
                n = h.shape[1]
                expanded = h.new_empty((1, n+cap-1, h.shape[-1]))
                expanded[:, :n].copy_(h)
                positions = pos.new_empty((3, 1, n+cap-1))
                positions[..., :n].copy_(pos)
                visual = mask.new_zeros((1, n+cap-1))
                visual[:, :n].copy_(mask)
                next_position = int(pos.max()) + 1
            end = n+step+1
            expanded[:, end-1:end].copy_(embedding)
            positions[..., end-1] = next_position + step
            prefix = expanded[:, :end], positions[..., :end], visual[:, :end], deep
    if dynamic:
        zeros = [0]*len(lengths[0])
        stats.update(times, video_contract='global_video_reducers_v1',
                     generation_mode='full_prefix_temporary_chunk_kv', selected_visual_ids_by_step=selections,
                     reentered_visual_tokens_by_step=reentry, prefix_evaluations=len(ids), selection_calls=len(ids),
                     recomputed_prefix_tokens=sum(h.shape[1]+i for i in range(1, len(ids))),
                     cache_lengths_by_step=[zeros]*len(ids), final_kv_tokens_by_layer=zeros,
                     final_kv_bytes_by_layer=zeros, final_kv_bytes=0, final_kv_tokens=0,
                     temporary_kv_tokens_by_step=lengths, decoder_token_layer_workload=sum(map(sum, lengths)),
                     decode_recompute_token_layer_workload=sum(map(sum, lengths[1:])))
    else:
        stats = state.telemetry()
        stats.update(decoder_token_layer_workload=sum(state.cache_history[0])+(len(ids)-1)*len(state.decoder.layers),
                     decode_recompute_token_layer_workload=0)
    sync()
    elapsed = perf_counter()-start
    stats.update(method_variant=method, prefill_seconds=prefill, decode_seconds=elapsed-prefill, decoder_seconds=elapsed)
    return torch.stack(ids)[None], stats


def generate(model, inputs, method, policy, execution, *, cap=256, fixed=False, limit=None, capture=None):
    """Diagnostic only. The old adapter contract remains independently testable."""
    require(method in FOLLOWUP and (execution == REFERENCE or execution in CANDIDATES.values())
            and 1 <= cap <= 256 and inputs['input_ids'].numel()+256 <= 131072, 'Invalid trial')
    changed_decoder = (execution.chunk != 512 or execution.append_kv or execution.features_device or
                       (method != 'baseline' and (execution.boundary_device or execution.reuse_mask)))
    if method in ('baseline', 'fastv') and not changed_decoder:
        # Keep the original generation and timing boundaries for all input and vision experiments.
        history = []
        def record(module, args, outputs):
            cache = outputs.past_key_values
            if cache.get_seq_length() >= inputs['input_ids'].numel():
                history.append([cache.get_seq_length(i) for i in range(len(module.layers))])
        hook = model.model.language_model.register_forward_hook(record) if method == 'baseline' else None
        try:
            with vision(model, execution):
                ids, stats = measured_once(model, inputs, method, cap, fixed=fixed, memory_limit_bytes=limit,
                                           retention=1. if method == 'baseline' else .1, capture_features=capture)
        finally:
            if hook:
                hook.remove()
        if method == 'baseline':
            stats['cache_lengths_by_step'] = history
        del stats['execution']
        stats.update(staging_seconds_before_decoder=stats['initial_host_staging_seconds'],
                     prefill_chunk_tokens=512, trial_execution=execution.receipt())
        return ids, stats
    validate_video_inputs(model, inputs)
    sync = torch.cuda.synchronize if inputs['input_ids'].is_cuda else lambda: None
    sync()
    start = perf_counter()
    with vision(model, execution):
        prepared = prepare_features(model, inputs)
    sync()
    encoded = perf_counter()
    features = device_features(model, prepared, cap) if execution.features_device else host_features(prepared)
    del prepared
    if not execution.features_device and method in ('baseline', 'fastv'):
        validate_features(model, features, cap)
    if capture is not None:
        capture(host_features(features))
    n = int(features[2].sum())
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    sync()
    staged = perf_counter()
    if method == 'baseline':
        ids, stats = dense(model, features, cap, eos, fixed, execution)
    else:
        ids, stats = reduced(model, features, method, policy, cap, eos, fixed, execution, limit)
        groups = inputs['_video_adaptation']['temporal_groups']
        selected = torch.tensor(unpack_indices(stats['selected_visual_ids']), dtype=torch.long)
        stats['retained_visual_tokens_by_temporal_group'] = torch.bincount(
            selected // (n//groups), minlength=groups).tolist()
    sync()
    stats.update(original_input_visual_tokens=n, input_text_tokens=features[0].shape[1]-n,
                 output_text_tokens=ids.numel(), vision_and_embedding_seconds=encoded-start,
                 staging_seconds_before_decoder=staged-encoded, model_seconds=perf_counter()-start,
                 prefill_chunk_tokens=execution.chunk, trial_execution=execution.receipt())
    return ids, stats
