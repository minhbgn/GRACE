"""Frozen Qwen3-VL DART / SparseVLM, single image, cached autoregressive decode.

Separate from the source-bound FastV runtime. Earlier KV is never rewritten;
each later layer caches its own compacted physical sequence. Cluster centers
anchor original M-RoPE; pending DeepStack features follow identical sum groups.
"""
from __future__ import annotations
import time

import torch

from evaluation.protocols.fastv_runtime import FastVConfig, StaticFastV, validate_fastv_inputs
from evaluation.protocols.feature_selectors import (
    config_from_policy, dart_select, select_raters, sparse_plan, finite,
)
from evaluation.protocols.token_reduction_runtime import MeasuredGenerator, prepare_features


def validate_precision(model, allow_fp16, *tensors):
    if not allow_fp16 and (any(t.dtype == torch.float16 for t in tensors)
                          or any(p.dtype == torch.float16 for p in model.parameters())):
        raise ValueError('FP16 execution requires --allow-fp16')
    from evaluation.protocols.qat_w8_runtime import check_activation_precision
    for tensor in tensors:
        check_activation_precision(tensor, allow_fp16)


def projected_keys(attention, normalized, rope):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
    n, dim = normalized.shape[1], attention.head_dim
    keys = attention.k_norm(attention.k_proj(normalized).view(1, n, -1, dim)).transpose(1, 2)
    _, keys = apply_rotary_pos_emb(keys, keys, *rope)
    return keys


def rater_attention(attention, normalized, rope, raters):
    """Read-only rater queries; causal all-key softmax with Q/K norm, RoPE/GQA.

    Scores are averaged across heads after softmax, before taking visual keys.
    Extra Q/K projections and scratch space belong to measured selector cost.
    """
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv
    n, dim = normalized.shape[1], attention.head_dim
    q = attention.q_norm(attention.q_proj(normalized[:, raters]).view(1, len(raters), -1, dim)).transpose(1, 2)
    q, _ = apply_rotary_pos_emb(q, q, rope[0][:, raters], rope[1][:, raters])
    k = repeat_kv(projected_keys(attention, normalized, rope), attention.num_key_value_groups)
    logits = q.float() @ k.float().transpose(-1, -2) * attention.scaling
    causal = torch.arange(n, device=q.device)[None, :] > raters[:, None]
    logits.masked_fill_(causal[None, None], -float('inf'))
    return logits.softmax(-1).mean(1)[0]


def apply_groups(hidden, positions, mask, deep, visual_groups, anchors):
    """Sum disjoint visual groups and gather text; sort by original centers.

    Groups/anchors are ranks within current visual tokens, not token positions.
    Fresh tensors avoid mutating input features or already-injected DeepStack.
    """
    visual = mask[0].nonzero().flatten()
    flat = [int(i) for group in visual_groups for i in group.tolist()]
    if (len(visual_groups) != len(anchors) or not visual_groups or
            len(flat) != len(set(flat)) or any(i < 0 or i >= len(visual) for i in flat) or
            any(not len(g) or anchor not in g.tolist() for g, anchor in zip(visual_groups, anchors))):
        raise ValueError('Visual merge groups must be nonempty, disjoint, in range and contain their anchor')
    entries = [(int(p), [int(p)]) for p in (~mask[0]).nonzero().flatten()]
    for group, anchor in zip(visual_groups, anchors, strict=True):
        entries.append((int(visual[anchor]), visual[group].tolist()))
    entries.sort(key=lambda item: item[0])
    indices = torch.tensor([p for p, _ in entries], device=hidden.device)
    out = hidden[:, indices].clone()
    selected_mask = mask[:, indices]
    ranks = mask[0].long().cumsum(0) - 1
    new_deep = [level[ranks[indices[selected_mask[0]]]].clone() for level in deep]
    visual_index = 0
    for output, (anchor, group) in enumerate(entries):
        if bool(mask[0, anchor]):
            ids = torch.tensor(group, device=hidden.device)
            if len(group) > 1:
                out[:, output] = hidden[:, ids].float().sum(1).to(hidden.dtype)
                for source, target in zip(deep, new_deep):
                    target[visual_index] = source[ranks[ids]].float().sum(0).to(source.dtype)
            visual_index += 1
    return (out, positions[..., indices], selected_mask, new_deep), indices, [g for _, g in entries]


class FeatureReduction:
    def __init__(self, model, features, config):
        config.validate(len(model.model.language_model.layers))
        validate_precision(model, config.allow_fp16, features[0], *features[3])
        # Reuse existing architecture/version/inference/shape guards without
        # modifying FastV or its gate-critical source files.
        checked = StaticFastV(model, features, FastVConfig(1., config.score_layers[0]))
        finite(features[0], *features[3])
        self.model, self.decoder, self.features, self.config = model, checked.decoder, features, config
        self.cache, self.next_position = checked.cache, checked.next_position
        self.original_count, self.original_visual = checked.original_count, checked.original_visual
        self.indices = checked.indices
        self.members = [[i] for i in range(self.original_count)]
        self.steps, self.events, self.replay_events = 0, [], []
        self.layer_tokens, self.layer_visual, self.cache_history = [], [], []
        self.selector_seconds = 0.
        self.raters = None
        if self.original_visual and config.retention < 1 and config.method != 'dart':
            sync = torch.cuda.synchronize if features[0].is_cuda else lambda: None
            sync(); started = time.perf_counter()
            self.raters = select_raters(features[0][0], features[2][0])
            sync(); self.selector_seconds += time.perf_counter() - started

    def forward(self, embedding=None, *, use_cache=True, replay_events=None):
        prefill = embedding is None
        if prefill:
            if self.steps:
                raise ValueError('A request cannot prefill twice')
            hidden, positions, mask, deep = self.features
        else:
            if not self.steps or embedding.shape != (1, 1, self.features[0].shape[-1]):
                raise ValueError('Decode requires prefill and one embedded token')
            if not use_cache:
                raise ValueError('Uncached decode must replay the whole prefix')
            hidden = embedding
            positions = torch.full((3, 1, 1), self.next_position + self.steps - 1,
                                   device=hidden.device, dtype=torch.long)
            mask, deep = None, []
        if hidden.dtype == torch.float16 and not self.config.allow_fp16:
            raise ValueError('FP16 execution requires --allow-fp16')
        from evaluation.protocols.qat_w8_runtime import check_activation_precision
        check_activation_precision(hidden, self.config.allow_fp16)
        rope = self.decoder.rotary_emb(hidden, positions)
        sync = torch.cuda.synchronize if hidden.is_cuda else lambda: None
        for index, layer in enumerate(self.decoder.layers):
            active = (prefill and index in self.config.score_layers and self.original_visual
                      and self.config.retention < 1)
            evidence, selection = {}, None
            if prefill:
                self.layer_tokens.append(hidden.shape[1])
                self.layer_visual.append(int(mask.sum()))
            if active and replay_events is None:
                sync(); started = time.perf_counter()
                normalized = layer.input_layernorm(hidden)
                if self.config.method == 'dart':
                    keys = projected_keys(layer.self_attn, normalized, rope)
                    selection = keys.transpose(1, 2).reshape(hidden.shape[1], -1)
                else:
                    # Raters are frozen original prompt IDs, mapped to current
                    # physical positions after every previous compaction.
                    raters = torch.where(torch.isin(self.indices, self.raters))[0]
                    selection = rater_attention(layer.self_attn, normalized, rope, raters)[:, mask[0]]
                sync(); self.selector_seconds += time.perf_counter() - started
            causal = prefill and hidden.shape[1] > 1
            attention_mask = None
            if self.decoder.config._attn_implementation == 'eager' and causal:
                attention_mask = torch.full((hidden.shape[1], hidden.shape[1]), torch.finfo(hidden.dtype).min,
                    device=hidden.device, dtype=hidden.dtype).triu(1)[None, None]
            hidden = layer(hidden, position_embeddings=rope, attention_mask=attention_mask,
                past_key_values=self.cache if use_cache else None, use_cache=use_cache, is_causal=causal)
            if prefill and index < len(deep):
                hidden = self.decoder._deepstack_process(hidden, mask, deep[index])
            if active:
                sync(); started = time.perf_counter()
                visual = mask[0].nonzero().flatten()
                if replay_events is not None:
                    plan = next(p for p in replay_events if p['score_layer'] == index)
                    groups = [torch.tensor(g, device=hidden.device) for g in plan['visual_groups']]
                    anchors = plan['anchors']
                    evidence = dict(replayed=True)
                elif self.config.method == 'dart':
                    keep, evidence = dart_select(self.decoder.norm(hidden)[0], selection, mask[0], self.config)
                    visual_ranks = mask[0].long().cumsum(0) - 1
                    anchors = visual_ranks[keep[mask[0, keep]]].tolist()
                    groups = [torch.tensor([i], device=hidden.device) for i in anchors]
                else:
                    kept, recycled, centers, evidence = sparse_plan(selection, hidden[0, visual], self.config)
                    groups = [k[None] for k in kept] + recycled
                    anchors = kept.tolist() + centers
                    evidence['rater_original_positions'] = self.raters.tolist()
                    evidence['priority_feature'] = 'score-layer pre-attention Q/K, causal all-key softmax, FP32'
                self.replay_events.append(dict(score_layer=index,
                    visual_groups=[g.tolist() for g in groups], anchors=anchors))
                before = hidden.shape[1]
                features, gathered, memberships = apply_groups(hidden, positions, mask, deep, groups, anchors)
                hidden, positions, mask, deep = features
                rope = tuple(part[:, gathered] for part in rope)
                self.indices = self.indices[gathered]
                self.members = [[original for old in group for original in self.members[old]] for group in memberships]
                sync(); self.selector_seconds += time.perf_counter() - started
                self.events.append(dict(evidence, score_layer=index, pruning_boundary=index + 1,
                    input_tokens=before, output_tokens=hidden.shape[1],
                    anchor_original_positions=self.indices.tolist(),
                    visual_lineage=[g for g, flag in zip(self.members, mask[0].tolist()) if flag]))
        self.steps += 1
        if use_cache:
            lengths = [self.cache.get_seq_length(i) for i in range(len(self.decoder.layers))]
            expected = [n + self.steps - 1 for n in self.layer_tokens]
            if lengths != expected:
                raise RuntimeError(f'Feature reduction KV length mismatch: {lengths} != {expected}')
            self.cache_history.append(lengths)
        return self.model.lm_head(self.decoder.norm(hidden)[:, -1:])

    def telemetry(self):
        sizes = [sum(t.numel() * t.element_size() for t in (layer.keys, layer.values))
                 for layer in self.cache.layers] if self.cache_history else [0] * len(self.decoder.layers)
        return dict(method_variant=self.config.method, method_config=self.config.payload(),
            generation_mode='cached_prefill_selection', selector_seconds=self.selector_seconds,
            selection_calls=len(self.events), selection_events=self.events,
            retained_original_positions=self.indices.tolist(),
            retained_original_visual_ids=[i for i, p in enumerate(self.features[2][0].nonzero().flatten().tolist())
                                          if p in self.indices.tolist()],
            decoder_layer_visual_tokens=self.layer_visual, decoder_layer_tokens=self.layer_tokens,
            input_visual_tokens=self.layer_visual[-1],
            cache_lengths_by_step=self.cache_history,
            final_kv_tokens_by_layer=self.cache_history[-1] if self.cache_history else [0] * len(sizes),
            final_kv_tokens=self.cache_history[-1][-1] if self.cache_history else 0,
            final_kv_bytes_by_layer=sizes, final_kv_bytes=sum(sizes),
            decoder_token_layer_workload=sum(self.layer_tokens) + (self.steps - 1) * len(sizes),
            decode_recompute_token_layer_workload=0)


def feature_greedy(model, features, cap, eos_ids, config, fixed=False):
    if type(cap) is not int or cap <= 0:
        raise ValueError('Generation cap must be positive')
    if max(features[0].shape[1], int(features[1].max()) + 1) + cap > model.config.text_config.max_position_embeddings:
        raise ValueError('Original prompt plus generation exceeds native context')
    sync = torch.cuda.synchronize if features[0].is_cuda else lambda: None
    tokens, embedding, prefill_seconds = [], None, 0.
    sync(); started = time.perf_counter()
    state = FeatureReduction(model, features, config)
    for step in range(cap):
        logits = state.forward(embedding)
        finite(logits)
        token = logits.argmax(-1)
        tokens.append(token[0, 0])
        if step == 0:
            sync(); prefill_seconds = time.perf_counter() - started
        if (not fixed and int(token[0, 0]) in eos_ids) or step + 1 == cap:
            break
        embedding = model.model.get_input_embeddings()(token)
    sync(); total = time.perf_counter() - started
    return torch.stack(tokens)[None], dict(state.telemetry(), prefill_seconds=prefill_seconds,
        decode_seconds=total - prefill_seconds, decoder_seconds=total)


class FeatureMeasuredGenerator(MeasuredGenerator):
    """Matrix integration without changing existing FastV gate-critical code."""
    def once(self, inputs, cap, fixed=False):
        if self.job['method'] not in ('dart', 'sparsevlm_fixed', 'sparsevlm'):
            return super().once(inputs, cap, fixed)
        validate_fastv_inputs(self.model, inputs)
        policy = self.job['policy']
        config = config_from_policy(self.job['method'], self.job['retention'],
            policy['feature_reduction'], policy['w8_precision_policy']['allow_fp16'])
        # Guard BEFORE vision encoding as well as before decoder execution.
        validate_precision(self.model, config.allow_fp16, *[v for v in inputs.values() if isinstance(v, torch.Tensor)])
        torch.cuda.synchronize(); started = time.perf_counter()
        features = prepare_features(self.model, inputs)
        torch.cuda.synchronize(); encoded = time.perf_counter()
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        tokens, timing = feature_greedy(self.model, features, cap, eos, config, fixed)
        torch.cuda.synchronize()
        original = int(features[2].sum())
        return tokens, dict(timing, original_input_visual_tokens=original,
            input_text_tokens=inputs['input_ids'].numel() - original, output_text_tokens=tokens.numel(),
            vision_and_embedding_seconds=encoded - started, reduction_seconds=0.,
            model_seconds=time.perf_counter() - started)
