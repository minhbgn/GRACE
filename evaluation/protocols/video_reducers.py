"""Global video selection with host-staged Qwen3-VL decoder segments."""
import math
import time

import torch

from evaluation.protocols.fastv_runtime import FastVConfig
from evaluation.protocols.feature_selectors import config_from_policy, dart_select, finite, rank_ids
from evaluation.protocols.video_fastv_runtime import (
    ChunkedStaticFastV, pack_indices, unpack_indices, validate_video_inputs,
)

CONTRACT = 'global_video_reducers_v1'


def raters_for_video(hidden, mask, device):
    """Match the image suffix rule. Inter-frame timestamps are never question raters."""
    visual = mask.nonzero().flatten()
    text = torch.arange(int(visual[-1]) + 1, len(mask))
    if not len(text):
        raise ValueError('Missing post-video query')
    suffix = hidden[text].to(device).float()
    relevance = torch.zeros(len(text), device=device)
    for ids in visual.split(512):
        relevance += (hidden[ids].to(device).float() @ suffix.T).softmax(-1).sum(0)
    relevance /= len(visual)
    finite(relevance)
    selected = text[(relevance > relevance.mean()).cpu()]
    return selected if len(selected) else text[rank_ids(relevance, 1).cpu()]


# Keep the original list + cat path through the joint 002 boundary.
CAT_LIMIT_BYTES = 256 * 1024**2


def priority_buffer(rows, columns, device, memory_limit_bytes):
    size = rows * columns * 4
    if size <= CAT_LIMIT_BYTES:
        return None
    if device.type == 'cuda':
        limit = min(36 * 1024**3, int(.9 * torch.cuda.get_device_properties(device).total_memory))
        if memory_limit_bytes is not None:
            limit = min(limit, memory_limit_bytes)
        available = limit - torch.cuda.memory_allocated(device)
        # Admission estimate for priority, rank work buffers and attention
        # scratch. The worker separately enforces measured peak allocation.
        if 4 * size + 1024**3 > available:
            raise RuntimeError(f'SparseVLM GPU headroom insufficient: raters={rows} visual={columns} '
                               f'priority_bytes={size} available_budget_bytes={available}')
    return torch.empty((rows, columns), dtype=torch.float32, device=device)


def global_attention(layer, decoder, hidden, positions, raters, keys, mask, *, memory_limit_bytes=None):
    """Read rotated K once per head group. Softmax includes every visible text key."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
    attention = layer.self_attn
    device = keys.device
    buffer = priority_buffer(len(raters), int(mask.sum()), device, memory_limit_bytes)
    start = 0
    visual = mask.nonzero().flatten().to(device)
    result = []
    for ids in raters.split(8):
        raw = hidden[:, ids].to(device)
        rope = decoder.rotary_emb(raw, positions[..., ids].to(device))
        query = attention.q_proj(layer.input_layernorm(raw)).view(1, len(ids), -1, attention.head_dim)
        query = attention.q_norm(query).transpose(1, 2)
        query, _ = apply_rotary_pos_emb(query, query, *rope)
        groups = attention.num_key_value_groups
        if keys.shape[-2] != len(mask) or query.shape[1] != groups * keys.shape[1]:
            raise ValueError('Global K/Q coverage mismatch')
        invalid = torch.arange(len(mask), device=device)[None] > ids.to(device)[:, None]
        heads = []
        for i in range(keys.shape[1]):
            q = query[0, i*groups:(i+1)*groups].float()
            logits = (q @ keys[0, i].float().T) * attention.scaling
            heads.append(logits.masked_fill_(invalid, -torch.inf).softmax(-1)[:, :, visual])
        if buffer is None:
            result.append(torch.cat(heads).mean(0))
        else:
            buffer[start:start+len(ids)].copy_(torch.cat(heads).mean(0))
            start += len(ids)
    return torch.cat(result) if buffer is None else buffer


def cluster_tiled(features, count, tile=256):
    """Global density peaks in three passes with bounded distance workspace."""
    finite(features)
    if not 1 <= count <= len(features):
        raise ValueError('Invalid recycled cluster count')
    x = features.float()
    n = len(x)
    def distances(start):
        return torch.cdist(x[start:start+tile], x) / math.sqrt(x.shape[1])
    density = torch.cat([(-distances(start).topk(count, largest=False, sorted=True).values
                          .square().mean(-1)).exp() for start in range(0, n, tile)])
    order = rank_ids(density, n)
    priority = torch.empty_like(order)
    priority[order] = torch.arange(n, device=x.device)
    deltas = []
    for start in range(0, n, tile):
        d = distances(start)
        higher = priority[None] < priority[start:start+tile, None]
        deltas.append(torch.where(priority[start:start+tile] == 0, d.max(-1).values,
                                  d.masked_fill(~higher, torch.inf).min(-1).values))
    centers = rank_ids(density * torch.cat(deltas), count)
    # Use the same distance calculation (including torch.cdist's shape dispatch).
    assignment = torch.cat([distances(start)[:, centers].argmin(-1) for start in range(0, n, tile)])
    assignment[centers] = torch.arange(count, device=x.device)
    return centers, assignment


def sparse_selection(priority, visual_hidden, config, *, measure_fixed_rank=True):
    """Fixed budgets need only the ranking. Keep rank diagnostics available for audits."""
    finite(priority)
    n = priority.shape[1]
    adaptive = config.method == 'sparsevlm'
    if adaptive or measure_fixed_rank:
        rank = int(torch.linalg.matrix_rank(priority, atol=config.rank_atol, rtol=config.rank_rtol))
        evidence = dict(priority_rank=rank)
    else:
        evidence = dict(priority_rank_computed=False)
    keep = (n - min(n-1, math.floor((1-config.retention)*(n-rank))) if adaptive
            else max(1, round(n*config.retention)))
    ranked = rank_ids(priority.mean(0), n).cpu()
    dropped = n-keep
    recycle = min(dropped, math.floor(dropped*config.recycle_fraction)+1) if (
        adaptive and config.recycle_fraction and config.cluster_fraction) else 0
    centers = min(recycle, math.floor(recycle*config.cluster_fraction)+1)
    merged = []
    if centers:
        pool = ranked[keep:keep+recycle]
        selected, groups = cluster_tiled(visual_hidden[pool].to(priority.device), centers)
        parts = [[] for _ in range(centers)]
        for source, target in zip(pool.tolist(), groups.tolist(), strict=True):
            parts[target].append(source)
        merged = list(zip(pool[selected.cpu()].tolist(), parts, strict=True))
    return ranked[:keep].sort().values, merged, dict(**evidence,
        deleted_visual_tokens=dropped, ranked_kept_visual_tokens=keep,
        recycled_source_tokens=recycle, recycled_clusters=centers)


def compact_video(boundary, features, kept, merged, layer):
    """Keep all text, gather by center and sum each disjoint group in FP32."""
    _, positions, mask, deep = features
    visual = mask[0].nonzero().flatten()
    centers = [center for center, _ in merged]
    anchors = torch.cat((kept, torch.tensor(centers, dtype=torch.long))).sort().values
    used = torch.cat((kept, torch.tensor([x for _, g in merged for x in g], dtype=torch.long)))
    if (not anchors.numel() or used.min() < 0 or used.max() >= len(visual) or
            len(used.unique()) != len(used) or any(c not in g for c,g in merged)):
        raise ValueError('Invalid or overlapping recycling plan')
    include = ~mask[0]
    include[visual[anchors]] = True
    ids = include.nonzero().flatten()
    new_mask = mask[:, ids]
    output = boundary[:, ids]
    pending = [level[anchors] if i > layer else None for i,level in enumerate(deep)]
    if not merged:
        return (output, positions[..., ids], new_mask, pending), ids, anchors
    target = new_mask[0].nonzero().flatten()
    destinations = torch.searchsorted(anchors, torch.tensor(centers)).tolist()
    for destination, (_, group) in zip(destinations, merged, strict=True):
        output[:, target[destination]] = boundary[:, visual[group]].float().sum(1).to(boundary.dtype)
        for i in range(layer+1, len(deep)):
            pending[i][destination] = deep[i][group].float().sum(0).to(deep[i].dtype)
    return (output, positions[..., ids], new_mask, pending), ids, anchors


class VideoFeatures(ChunkedStaticFastV):
    """Each segment processes all chunks before the next global selection."""
    def __init__(self, model, features, config, **options):
        super().__init__(model, features, FastVConfig(1., config.score_layers[0]), **options)
        config.validate(len(self.decoder.layers))
        self.setting = config
        self.events = []
        self.plans = []

    def check_cache(self):
        text = self.original_count - self.original_visual
        actual = [self.cache.get_seq_length(i) for i in range(len(self.decoder.layers))]
        if actual != [text+n+self.steps-1 for n in self.layer_visual_tokens]:
            raise RuntimeError('Physical cache length mismatch after global video selection')
        self.cache_history.append(actual)

    def prefill(self):
        if self.steps:
            raise ValueError('Cannot prefill twice')
        features, first = self.features, 0
        visual_ids = torch.arange(self.original_visual)
        config = self.setting
        schedule = config.score_layers if config.retention < 1 else ()
        self.sync()
        stamp = time.perf_counter()
        if schedule and config.method != 'dart':
            raters = raters_for_video(features[0][0], features[2][0], self.device)
        self.sync()
        self.times['selector_seconds'] += time.perf_counter()-stamp
        for index in schedule:
            stamp = time.perf_counter()
            if index > first:
                hidden = self.segment(features, first, index, capture=True)
                features = (hidden, *features[1:])
                del hidden
            boundary = self.segment(features, index, index+1, capture=True)
            self.sync()
            self.times['prefix_prefill_seconds'] += time.perf_counter()-stamp
            stamp = time.perf_counter()
            hidden, positions, mask, _ = features
            keys = self.cache.layers[index].keys
            if config.method == 'dart':
                normalized = self.decoder.norm(boundary.to(self.device))[0]
                flat = keys.transpose(1,2).reshape(len(positions[0,0]), -1)
                selected, evidence = dart_select(normalized, flat, mask[0].to(self.device), config)
                selected = selected.cpu()
                ranks = mask[0].long().cumsum(0)-1
                kept, groups = ranks[selected[mask[0,selected]]], []
                del normalized, flat
            else:
                physical = torch.searchsorted(self.indices, raters)
                if not torch.equal(self.indices[physical], raters):
                    raise RuntimeError('Lost a frozen rater')
                priority = global_attention(self.decoder.layers[index], self.decoder, hidden,
                    positions, physical, keys, mask[0], memory_limit_bytes=self.memory_limit_bytes)
                # For a fixed budget, neither clustering nor a copy of all visual
                # hidden states is needed. Adaptive retains the full rank and pool.
                visual = boundary[0, mask[0]] if config.method == 'sparsevlm' else None
                kept, groups, evidence = sparse_selection(priority, visual, config, measure_fixed_rank=False)
                del visual
                evidence['rater_original_positions'] = raters.tolist()
                evidence['priority_bytes'] = priority.numel() * priority.element_size()
                evidence['priority_preallocated'] = evidence['priority_bytes'] > CAT_LIMIT_BYTES
                del priority
            features, gather, anchors = compact_video(boundary, features, kept, groups, index)
            self.indices = self.indices[gather]
            # Each edge links original visual anchors to the preceding event.
            # Unchanged singleton anchors need no extra lineage record.
            links = [[int(visual_ids[c]), visual_ids[g].tolist()] for c,g in groups]
            self.plans.append((index, kept, groups))
            before = len(visual_ids)
            visual_ids = visual_ids[anchors]
            self.events.append(dict(evidence, score_layer=index, input_visual_tokens=before,
                output_visual_tokens=len(visual_ids), recycled_groups=links,
                selected_visual_ids=pack_indices(visual_ids, self.original_visual)))
            first = index+1
            self.layer_visual_tokens[first:] = [len(anchors)]*(len(self.decoder.layers)-first)
            self.selection_calls += 1
            del keys, hidden, boundary
            self.sync()
            self.times['selector_seconds'] += time.perf_counter()-stamp
            self.memory_check()
        stamp = time.perf_counter()
        last = self.segment(features, first, len(self.decoder.layers), capture=False)
        self.sync()
        self.times['suffix_prefill_seconds'] = time.perf_counter()-stamp
        self.steps = 1
        self.check_cache()
        return self.model.lm_head(self.decoder.norm(last))

    def telemetry(self):
        out = super().telemetry()
        for name in ('score_layer','pruning_boundary','budget_rounding'):
            del out[name]
        out.update(video_contract=CONTRACT, generation_mode='global_cached_prefill',
                   method_config=self.setting.payload(), selection_events=self.events)
        return out


def video_generate(model, features, method, cap, eos, policy, *, fixed=False, retention=.5,
                   groups=1, chunk_size=512, require_bf16=True, memory_limit_bytes=None, observe=None):
    if type(cap) is not int or cap < 1 or features[0].shape[1] + cap > 131072:
        raise ValueError('Invalid video context or output reserve')
    if method not in ('dynamic_fastv', 'dart', 'sparsevlm_fixed', 'sparsevlm'):
        raise ValueError('Unknown video method')
    dynamic = method == 'dynamic_fastv'
    config = FastVConfig(retention, 1) if dynamic else config_from_policy(method, retention, policy)
    hidden, positions, mask, deep = features
    original = int(mask.sum())
    if type(groups) is not int or groups <= 0 or original % groups:
        raise ValueError('Invalid temporal coverage')
    options = dict(chunk_size=chunk_size, require_bf16=require_bf16, memory_limit_bytes=memory_limit_bytes)
    prefix, tokens, receipts, reentry, workloads = features, [], [], [], []
    prior = None
    state = None
    timings = {}
    next_position = int(positions.max()) + 1 if dynamic else None
    device = model.model.get_input_embeddings().weight.device
    sync = lambda: torch.cuda.synchronize(device) if device.type == 'cuda' else None
    sync()
    started = time.perf_counter()
    for step in range(cap):
        if not step or dynamic:
            cls = ChunkedStaticFastV if dynamic else VideoFeatures
            state = cls(model, prefix, config, cap=cap-step, **options)
            logits = state.prefill()
        else:
            logits = state.decode(embedding)
        finite(logits)
        token = logits.argmax(-1)
        if observe is not None:
            observe(step, state, logits)
        tokens.append(token[0,0])
        if dynamic:
            stats = state.telemetry()
            receipt = stats['selected_visual_ids']
            active = set(unpack_indices(receipt))
            receipts.append(receipt)
            reentry.append(len(active-prior) if prior is not None else 0)
            prior = active
            workloads.append(sum(state.cache_history[0]))
            for k,v in state.times.items():
                timings[k] = timings.get(k,0.) + v
            # The temporary per-prefix KV exists only for causal chunking.
            del state
        sync()
        if not step:
            prefill = time.perf_counter()-started
        if (not fixed and int(token[0,0]) in eos) or step+1 == cap:
            break
        embedding = model.model.get_input_embeddings()(token)
        if dynamic:
            # Append only the new embedding. Never copy the whole video again or
            # carry decoder state across decisions. Allocate lazily after the EOS check.
            if step == 0:
                prompt = hidden.shape[1]
                capacity = prompt + cap - 1
                h = hidden.new_empty((1, capacity, hidden.shape[-1]))
                h[:, :prompt].copy_(hidden)
                pos = positions.new_empty((3, 1, capacity))
                pos[..., :prompt].copy_(positions)
                m = mask.new_zeros((1, capacity))
                m[:, :prompt].copy_(mask)
            end = prompt + step + 1
            h[:, end-1:end].copy_(embedding)
            pos[..., end-1] = next_position + step
            prefix = (h[:, :end], pos[..., :end], m[:, :end], deep)
    if dynamic:
        zeros = [0]*len(stats['decoder_layer_visual_tokens'])
        stats.update(timings)
        stats['recomputed_prefix_tokens'] = sum(hidden.shape[1]+i for i in range(1,len(tokens)))
        stats.update(video_contract=CONTRACT, generation_mode='full_prefix_temporary_chunk_kv',
            selected_visual_ids_by_step=receipts, reentered_visual_tokens_by_step=reentry,
            prefix_evaluations=len(tokens), selection_calls=len(tokens) if retention < 1 else 0,
            cache_lengths_by_step=[zeros]*len(tokens), final_kv_tokens_by_layer=zeros,
            final_kv_bytes_by_layer=zeros, final_kv_bytes=0, final_kv_tokens=0,
            decoder_token_layer_workload=sum(workloads), decode_recompute_token_layer_workload=sum(workloads[1:]))
        text = hidden.shape[1]-original
        stats['temporary_kv_tokens_by_step'] = [[v+text+i for v in stats['decoder_layer_visual_tokens']]
                                              for i in range(len(tokens))]
    else:
        stats = state.telemetry()
        stats.update(decoder_token_layer_workload=sum(state.cache_history[0])+
                     (len(tokens)-1)*len(state.decoder.layers), decode_recompute_token_layer_workload=0)
    ids = torch.tensor(unpack_indices(stats['selected_visual_ids']), dtype=torch.long)
    temporal = torch.bincount(ids // (original//groups), minlength=groups).tolist()
    sync()
    elapsed = time.perf_counter()-started
    stats.update(method_variant=method, retained_visual_tokens_by_temporal_group=temporal,
        prefill_seconds=prefill, decoder_seconds=elapsed, decode_seconds=elapsed-prefill)
    return torch.stack(tokens)[None], stats


def measured_video(model, inputs, method, cap, policy, *, retention=.5, fixed=False, memory_limit_bytes=None):
    from evaluation.protocols.token_reduction_runtime import prepare_features
    from evaluation.protocols.video_memory_runtime import host_features
    validate_video_inputs(model, inputs)
    sync = torch.cuda.synchronize if inputs["input_ids"].is_cuda else lambda: None
    sync()
    start = time.perf_counter()
    features = prepare_features(model, inputs)
    sync()
    encoded = time.perf_counter()
    features = host_features(features)
    sync()
    staged = time.perf_counter()
    eos = model.generation_config.eos_token_id
    tokens, stats = video_generate(model, features, method, cap,
        set(eos if isinstance(eos,list) else [eos]), policy, fixed=fixed, retention=retention,
        groups=inputs['_video_adaptation']['temporal_groups'], memory_limit_bytes=memory_limit_bytes)
    return tokens, dict(stats, original_input_visual_tokens=int(features[2].sum()),
        input_text_tokens=features[0].shape[1]-int(features[2].sum()), output_text_tokens=tokens.numel(),
        vision_and_embedding_seconds=encoded-start, initial_host_staging_seconds=staged-encoded,
        reduction_seconds=stats['selector_seconds'], model_seconds=time.perf_counter()-start,
        video_adaptation=inputs['_video_adaptation'])
