"""Follow-up only. Reuse the gated image adapters for validation and cached decode.

One contiguous visual span, batch one, Qwen3-VL SDPA. Cache reads below are
restricted to the just-completed prefill layer. No hook or model mutation.
"""
import time

import torch

from evaluation.protocols.dynamic_fastv_runtime import DynamicFastV
from evaluation.protocols.fastv_runtime import (FastVConfig, StaticFastV, final_query_scores,
                                                validate_fastv_inputs)
from evaluation.protocols.feature_reduction_runtime import FeatureReduction, validate_precision
from evaluation.protocols.feature_selectors import config_from_policy, dart_select, finite, rank_ids
from evaluation.protocols.token_reduction_runtime import prepare_features
from evaluation.protocols.video_reducers import sparse_selection


def cached_priority(layer, before, rope, keys, raters):
    """Same query shapes, causal mask, normalization and accumulation as the original probes."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv
    attn = layer.self_attn
    n = before.shape[1]
    if keys.shape[-2] != n:
        raise RuntimeError('Expected the current prefill keys only')
    query_ids = slice(-1, None) if raters is None else raters
    normalized = layer.input_layernorm(before)[:, query_ids]
    q = attn.q_norm(attn.q_proj(normalized).view(1, normalized.shape[1], -1, attn.head_dim)).transpose(1, 2)
    q, _ = apply_rotary_pos_emb(q, q, rope[0][:, query_ids], rope[1][:, query_ids])
    k = repeat_kv(keys, attn.num_key_value_groups)
    if raters is None:
        logits = (q @ k.transpose(-1, -2)) * attn.scaling
        return logits.softmax(-1, dtype=torch.float32).to(q.dtype).mean(1)[0, 0].float()
    logits = (q.float() @ k.float().transpose(-1, -2)) * attn.scaling
    future = torch.arange(n, device=q.device)[None] > raters[:, None]
    return logits.masked_fill_(future[None, None], -torch.inf).softmax(-1).mean(1)[0]


def compact(hidden, mask, deep, rope, layer, start, count, kept, merges):
    """Bulk gathers for all text and anchors. Only real clusters require sums.

    Build the small plan once on the host. Keep original per-cluster FP32 sum
    order, including pending DeepStack, without atomic scatter reductions.
    """
    used = kept + [i for _, group in merges for i in group]
    if (not used or len(set(used)) != len(used) or min(used) < 0 or max(used) >= count
            or any(center not in group for center, group in merges)):
        raise ValueError('Invalid disjoint visual plan')
    groups = dict(merges)
    anchors = sorted(kept + list(groups))
    indices = [*range(start), *(start + i for i in anchors), *range(start + count, hidden.shape[1])]
    ids = torch.tensor(indices, device=hidden.device)
    out = hidden.index_select(1, ids)
    pending = [None] * len(deep)
    if layer + 1 < len(deep):
        ranks = ids[start:start + len(anchors)] - start
        for i in range(layer + 1, len(deep)):
            pending[i] = deep[i].index_select(0, ranks)
    if merges:
        destinations = {anchor: i for i, anchor in enumerate(anchors)}
        sources = torch.tensor(used[len(kept):], device=hidden.device)
        for (anchor, group), source in zip(merges, sources.split([len(g) for _, g in merges]), strict=True):
            if len(group) == 1:
                continue
            dest = destinations[anchor]
            out[:, start + dest] = hidden[:, source + start].float().sum(1).to(out.dtype)
            for i in range(layer + 1, len(deep)):
                pending[i][dest] = deep[i][source].float().sum(0).to(deep[i].dtype)
    return (out, mask.index_select(1, ids), pending, tuple(x.index_select(1, ids) for x in rope),
            indices, anchors, ids)


def prefill(state, dynamic=False):
    hidden, positions, mask, deep = state.features
    decoder, config = state.decoder, state.config
    if decoder.config._attn_implementation != 'sdpa' or state.steps or not state.original_visual:
        raise ValueError('Expected fresh SDPA single-image state')
    fast = isinstance(config, FastVConfig)
    schedule = (config.score_layer,) if fast else config.score_layers
    sync = torch.cuda.synchronize if hidden.is_cuda else lambda: None
    start = int(mask[0].long().argmax())
    n = state.original_visual
    original = list(range(hidden.shape[1]))
    lineage = None if fast else state.members[start:start+n]
    rope = decoder.rotary_emb(hidden, positions)
    sizes, counts = [], []
    for index, layer in enumerate(decoder.layers):
        sizes.append(hidden.shape[1])
        counts.append(n)
        before = hidden
        hidden = layer(hidden, position_embeddings=rope, attention_mask=None, is_causal=True,
                       past_key_values=None if dynamic else state.cache, use_cache=not dynamic)
        if index < len(deep):
            hidden = decoder._deepstack_process(hidden, mask, deep[index])
        if index not in schedule:
            continue
        sync()
        stamp = time.perf_counter()
        merges = []
        span = slice(start, start+n)
        if fast:
            if dynamic:
                scores = final_query_scores(layer.self_attn, layer.input_layernorm(before), rope)
            else:
                scores = cached_priority(layer, before, rope, state.cache.layers[index].keys, None)
            finite(scores)
            kept = rank_ids(scores[span], max(1, round(n * config.retention))).tolist()
            state.selection_calls += 1
        elif config.method == 'dart':
            keys = state.cache.layers[index].keys.transpose(1, 2).reshape(hidden.shape[1], -1)
            selected, evidence = dart_select(decoder.norm(hidden)[0], keys, mask[0], config)
            kept = [i-start for i in selected.tolist() if start <= i < start+n]
        else:
            # Raters are all after the visual span. Only that span shrinks.
            physical = state.raters - (state.original_visual - n)
            priority = cached_priority(layer, before, rope, state.cache.layers[index].keys, physical)
            visual = hidden[0, span]
            finite(visual)
            kept, merges, evidence = sparse_selection(priority[:, span].contiguous(), visual, config,
                                                       measure_fixed_rank=False)
            del visual, priority
            kept = kept.tolist()
            evidence.update(rater_original_positions=state.raters.tolist(),
                rank_rtol=config.rank_rtol, rank_atol=config.rank_atol, lambda_value=1-config.retention,
                output_visual_tokens=len(kept)+len(merges), reconstruction='sum',
                budget_rule=('max(1, round(N*r))' if config.method == 'sparsevlm_fixed' else
                             'N-floor((1-r)*(N-rank(P))), minimum one, plus recycled clusters'),
                priority_feature='score-layer pre-attention Q/K, causal all-key softmax, FP32')
        hidden, mask, deep, rope, ids, anchors, gather = compact(
            hidden, mask, deep, rope, index, start, n, kept, merges)
        original = [original[i] for i in ids]
        n = len(anchors)
        if not fast:
            groups = dict(merges)
            lineage = [[p for i in groups.get(a, [a]) for p in lineage[i]] for a in anchors]
            state.events.append(dict(evidence, score_layer=index, pruning_boundary=index+1,
                input_tokens=sizes[-1], output_tokens=hidden.shape[1],
                anchor_original_positions=original, visual_lineage=lineage))
        sync()
        state.selector_seconds += time.perf_counter()-stamp
    state.steps = 1
    if not dynamic:
        actual = [state.cache.get_seq_length(i) for i in range(len(sizes))]
        if actual != sizes:
            raise RuntimeError('Wrong prefill cache lengths')
        state.cache_history.append(actual)
    if fast:
        state.indices = gather  # FastV compacts exactly once.
        state.layer_visual_tokens = counts
    else:
        state.layer_visual, state.layer_tokens = counts, sizes
    logits = state.model.lm_head(decoder.norm(hidden)[:, -1:])
    return logits, original, [p-start for p in original[start:start+n]], sizes


def dynamic_step(state, embedding):
    """Re-evaluate every full prefix, including all original visual candidates."""
    if embedding is not None:
        sync = torch.cuda.synchronize if embedding.is_cuda else lambda: None
        sync()
        stamp = time.perf_counter()
        h, p, m, deep = state.prefix
        state.prefix = (torch.cat((h, embedding), 1),
                        torch.cat((p, p.new_full((3,1,1), state.next_position+state.steps-1)), -1),
                        torch.cat((m, m.new_zeros((1,1))), 1), deep)
        sync()
        state.prefix_assembly_seconds += time.perf_counter()-stamp
    current = StaticFastV(state.model, state.prefix, state.config)
    logits, ids, visual, sizes = prefill(current, dynamic=True)
    previous = state.visual_ids_by_step[-1] if state.steps else visual
    state.reentered_by_step.append(len(set(visual).difference(previous)))
    state.visual_ids_by_step.append(visual)
    state.positions_by_step.append([i for i in ids if i < state.original_count])
    state.prefix_lengths.append(sizes[0])
    state.layer_visual_by_step.append(current.layer_visual_tokens)
    state.layer_tokens_by_step.append(sizes)
    state.selector_seconds += current.selector_seconds
    state.selection_calls += current.selection_calls
    state.steps += 1
    return logits


def generate(model, features, method, cap, eos, policy, retention, fixed=False):
    """Optimized prefill with the original per-layer cached decode or uncached replay."""
    if type(cap) is not int or cap < 1 or not 0 < retention < 1:
        raise ValueError('Expected a positive output budget and fractional retention')
    if max(features[0].shape[1], int(features[1].max())+1)+cap > model.config.text_config.max_position_embeddings:
        raise ValueError('Original context exceeds native limit')
    sync = torch.cuda.synchronize if features[0].is_cuda else lambda: None
    sync()
    started = time.perf_counter()
    dynamic = method == 'dynamic_fastv'
    fast = dynamic or method == 'fastv'
    if fast:
        config = FastVConfig(retention, policy['fastv_score_layer'])
        state = (DynamicFastV if dynamic else StaticFastV)(model, features, config)
    else:
        config = config_from_policy(method, retention, policy['feature_reduction'])
        state = FeatureReduction(model, features, config)
    tokens, embedding = [], None
    for i in range(cap):
        if dynamic:
            logits = dynamic_step(state, embedding)
        elif i == 0:
            logits, ids, visual, sizes = prefill(state)
        else:
            logits = state.forward(embedding)
        finite(logits)
        token = logits.argmax(-1)
        tokens.append(token[0, 0])
        if i == 0:
            sync()
            first = time.perf_counter()-started
        if i+1 == cap or (not fixed and int(token[0, 0]) in eos):
            break
        embedding = model.model.get_input_embeddings()(token)
    sync()
    elapsed = time.perf_counter()-started
    if dynamic:
        stats = state.telemetry()
    else:
        memory = [sum(t.numel()*t.element_size() for t in (layer.keys, layer.values))
                  for layer in state.cache.layers]
        stats = dict(selector_seconds=state.selector_seconds, retained_original_positions=ids,
            retained_original_visual_ids=visual, input_visual_tokens=len(visual),
            cache_lengths_by_step=state.cache_history, final_kv_tokens_by_layer=state.cache_history[-1],
            final_kv_tokens=state.cache_history[-1][-1], final_kv_bytes_by_layer=memory, final_kv_bytes=sum(memory))
        if fast:
            stats.update(score_layer=config.score_layer, pruning_boundary=config.score_layer+1,
                selection_calls=state.selection_calls, decoder_layer_visual_tokens=state.layer_visual_tokens,
                budget_rounding='max(1, round(N * retention)); stable ID ties')
        else:
            stats.update(method_variant=method, method_config=config.payload(), generation_mode='cached_prefill_selection',
                selection_calls=len(state.events), selection_events=state.events, decoder_layer_tokens=sizes,
                decoder_layer_visual_tokens=state.layer_visual,
                decoder_token_layer_workload=sum(sizes)+(state.steps-1)*len(sizes),
                decode_recompute_token_layer_workload=0)
    return torch.stack(tokens)[None], dict(stats, prefill_seconds=first, decoder_seconds=elapsed,
                                         decode_seconds=elapsed-first)


def measured_once(self, inputs, cap, fixed=False):
    """Bound only to a follow-up image generator instance in its isolated worker."""
    validate_fastv_inputs(self.model, inputs)
    validate_precision(self.model, False, *[t for t in inputs.values() if isinstance(t, torch.Tensor)])
    torch.cuda.synchronize()
    started = time.perf_counter()
    features = prepare_features(self.model, inputs)
    torch.cuda.synchronize()
    encoded = time.perf_counter()
    eos = self.model.generation_config.eos_token_id
    tokens, stats = generate(self.model, features, self.job['method'], cap,
        set(eos if isinstance(eos, list) else [eos]), self.job['policy'], self.job['retention'], fixed)
    original = int(features[2].sum())
    torch.cuda.synchronize()
    return tokens, dict(stats, original_input_visual_tokens=original, input_text_tokens=inputs['input_ids'].numel()-original,
        output_text_tokens=tokens.numel(), vision_and_embedding_seconds=encoded-started,
        reduction_seconds=0., model_seconds=time.perf_counter()-started)
