"""Static FastV for frozen Qwen3-VL, Transformers 5.9.0.

Independent method adaptation: no upstream FastV code is vendored. Selection
and compaction are separate from the architecture-specific decoder/cache loop.
Only batch-one, unpadded, single-image inference is supported initially.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import torch


def validate_fastv_inputs(model, inputs):
    ids = inputs['input_ids']
    if ids.ndim != 2 or ids.shape[0] != 1 or not bool(inputs.get('attention_mask', torch.ones_like(ids)).all()):
        raise ValueError('FastV requires batch one without padding')
    if inputs.get('pixel_values_videos') is not None or bool((ids == model.config.video_token_id).any()):
        raise ValueError('Static FastV video/chunked prefill is not implemented')
    grid = inputs.get('image_grid_thw')
    if grid is not None and (tuple(grid.shape) != (1, 3) or int(grid[0, 0]) != 1):
        raise ValueError('Initial FastV supports exactly one image')
    if bool((ids == model.config.image_token_id).any()) and inputs.get('pixel_values') is None:
        raise ValueError('Image placeholders require image pixels')


@dataclass(frozen=True)
class FastVConfig:
    retention: float
    score_layer: int  # zero based; compact BEFORE score_layer + 1

    def validate(self, layers):
        if not math.isfinite(self.retention) or not 0 < self.retention <= 1:
            raise ValueError('FastV retention must be in (0, 1]')
        if type(self.score_layer) is not int or not 0 <= self.score_layer < layers - 1:
            raise ValueError('FastV score_layer must leave at least one later layer')


def retained_indices(scores, visual_mask, retention):
    """Reference round(N * retained fraction), minimum one; stable ties by ID.

    All nonvisual positions survive. The returned indices restore input order.
    Stable tie breaking and the minimum-one guard are explicit adaptations.
    """
    if scores.ndim != 1 or scores.shape != visual_mask.shape or visual_mask.dtype != torch.bool:
        raise ValueError('Expected matching one-dimensional scores and boolean mask')
    if not math.isfinite(retention) or not 0 < retention <= 1:
        raise ValueError('Invalid retention')
    if not bool(torch.isfinite(scores).all()):
        raise ValueError('Nonfinite FastV scores')
    visual = visual_mask.nonzero(as_tuple=False).flatten()
    if retention == 1 or visual.numel() == 0:
        return torch.arange(scores.numel(), device=scores.device)
    count = max(1, round(visual.numel() * retention))
    ranked = torch.argsort(scores[visual], descending=True, stable=True)[:count]
    keep = ~visual_mask.clone()
    keep[visual[ranked]] = True
    return keep.nonzero(as_tuple=False).flatten()


def gather_sequence(hidden, positions, visual_mask, deepstack, indices):
    """Gather original positions and pending DeepStack features with the same IDs."""
    visual_ranks = visual_mask[0].long().cumsum(0) - 1
    selected_mask = visual_mask[:, indices]
    ranks = visual_ranks[indices][selected_mask[0]]
    return (hidden[:, indices], positions[..., indices], selected_mask,
            [level[ranks] for level in deepstack])


def final_query_scores(attention, normalized_hidden, position_embeddings):
    """Read-only one-query probe: Q/K norm, M-RoPE, GQA, all-key softmax.

    No attention forward or cache update; extra Q/K projection cost is measured.
    The last unpadded prompt position can attend to every prompt key causally.
    """
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv
    length, dim = normalized_hidden.shape[1], attention.head_dim
    query = attention.q_norm(attention.q_proj(normalized_hidden[:, -1:]).view(1, 1, -1, dim)).transpose(1, 2)
    key = attention.k_norm(attention.k_proj(normalized_hidden).view(1, length, -1, dim)).transpose(1, 2)
    cos, sin = position_embeddings
    # Separate calls avoid rotating the one query at every key coordinate.
    query, _ = apply_rotary_pos_emb(query, query, cos[:, -1:], sin[:, -1:])
    _, key = apply_rotary_pos_emb(key, key, cos, sin)
    key = repeat_kv(key, attention.num_key_value_groups)
    logits = torch.matmul(query, key.transpose(-1, -2)) * attention.scaling
    probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32).to(query.dtype)
    return probabilities.mean(dim=1)[0, 0].float()


class StaticFastV:
    """Request-local state; no model hooks, global patches, or live-cache probes.

    Each layer appends to its own physical KV sequence. Earlier layers retain
    the full prompt; later layers store only the selected prompt. Logical RoPE
    positions always refer to the original prompt. Decode accepts one token.
    """
    def __init__(self, model, features, config):
        import transformers
        from transformers.cache_utils import DynamicCache
        self.model, self.decoder, self.config = model, model.model.language_model, config
        config.validate(len(self.decoder.layers))
        if transformers.__version__ != '5.9.0':
            raise ValueError('StaticFastV currently requires transformers==5.9.0')
        if model.training or torch.is_grad_enabled():
            raise ValueError('StaticFastV requires eval mode and inference/no_grad context')
        backend = self.decoder.config._attn_implementation
        if backend not in ('eager', 'sdpa', 'flash_attention_2'):
            raise ValueError(f'Unsupported FastV attention backend: {backend}')
        if any(t != 'full_attention' for t in getattr(self.decoder.config, 'layer_types', [])):
            raise ValueError('FastV supports full-attention layers only')
        embeds, positions, mask, deepstack = features
        if embeds.ndim != 3 or embeds.shape[0] != 1 or mask.shape != embeds.shape[:2] or mask.dtype != torch.bool:
            raise ValueError('FastV requires batch-one features and a boolean visual mask')
        if positions.shape != (3, 1, embeds.shape[1]) or embeds.shape[1] == 0:
            raise ValueError('Invalid original multimodal positions')
        if bool(mask[0, -1]):
            raise ValueError('The final prompt query must be nonvisual')
        visual = mask[0].nonzero(as_tuple=False).flatten()
        if visual.numel() and int(visual[-1] - visual[0] + 1) != visual.numel():
            raise ValueError('Initial FastV supports one contiguous image span')
        if len(deepstack) > len(self.decoder.layers) or any(level.shape != (visual.numel(), embeds.shape[-1]) for level in deepstack):
            raise ValueError('DeepStack feature alignment mismatch')
        self.features = features
        self.cache = DynamicCache(config=self.decoder.config)
        self.original_count, self.original_visual = embeds.shape[1], visual.numel()
        self.next_position = int(positions.max()) + 1
        self.indices = torch.arange(self.original_count, device=embeds.device)
        self.layer_visual_tokens = []
        self.cache_history = []
        self.selector_seconds = 0.
        self.selection_calls = 0
        self.steps = 0

    def forward(self, embedding=None, *, use_cache=True, fixed_indices=None):
        """One prefill or one decode step. Uncached replay is a test reference.

        fixed_indices forces the SAME boundary/subset during full-prompt replay,
        never raw-input pruning. No reranking takes place in cached decode.
        """
        prefill = embedding is None
        if prefill:
            if self.steps:
                raise ValueError('A request cannot prefill twice')
            hidden, positions, mask, deepstack = self.features
        else:
            if not self.steps or embedding.shape != (1, 1, self.features[0].shape[-1]):
                raise ValueError('Decode requires prefill and exactly one embedded token')
            hidden = embedding
            positions = torch.full((3, 1, 1), self.next_position + self.steps - 1,
                                   device=hidden.device, dtype=torch.long)
            mask, deepstack = None, []
        rope = self.decoder.rotary_emb(hidden, positions)
        sync = torch.cuda.synchronize if hidden.is_cuda else lambda: None
        for index, layer in enumerate(self.decoder.layers):
            scores = None
            if prefill:
                self.layer_visual_tokens.append(int(mask.sum()))
                if index == self.config.score_layer and self.original_visual and self.config.retention < 1 and fixed_indices is None:
                    sync(); started = time.perf_counter()
                    scores = final_query_scores(layer.self_attn, layer.input_layernorm(hidden), rope)
                    sync(); self.selector_seconds += time.perf_counter() - started
                    self.selection_calls += 1
            # Unpadded full prefill: causal triangle. Single-token decode: all
            # stored keys are past/current, even when physical layer lengths differ.
            causal = prefill and hidden.shape[1] > 1
            attention_mask = None
            if self.decoder.config._attn_implementation == 'eager' and causal:
                attention_mask = torch.full((hidden.shape[1], hidden.shape[1]),
                    torch.finfo(hidden.dtype).min, device=hidden.device, dtype=hidden.dtype).triu(1)[None, None]
            hidden = layer(hidden, position_embeddings=rope, attention_mask=attention_mask,
                past_key_values=self.cache if use_cache else None, use_cache=use_cache,
                is_causal=causal)
            if prefill and index < len(deepstack):
                hidden = self.decoder._deepstack_process(hidden, mask, deepstack[index])
            if prefill and index == self.config.score_layer:
                if fixed_indices is not None:
                    self.indices = fixed_indices
                elif scores is not None:
                    sync(); started = time.perf_counter()
                    self.indices = retained_indices(scores, mask[0], self.config.retention)
                    sync(); self.selector_seconds += time.perf_counter() - started
                if self.indices.numel() != hidden.shape[1]:
                    hidden, positions, mask, deepstack = gather_sequence(hidden, positions, mask, deepstack, self.indices)
                    rope = tuple(part[:, self.indices] for part in rope)
        self.steps += 1
        if use_cache:
            lengths = [self.cache.get_seq_length(i) for i in range(len(self.decoder.layers))]
            expected = [self.original_count if i <= self.config.score_layer else self.indices.numel()
                        for i in range(len(lengths))]
            expected = [count + self.steps - 1 for count in expected]
            if lengths != expected:
                raise RuntimeError(f'FastV cache length mismatch: {lengths} != {expected}')
            self.cache_history.append(lengths)
        return self.model.lm_head(self.decoder.norm(hidden)[:, -1:])


def fastv_greedy(model, features, cap, eos_ids, config, fixed=False):
    if type(cap) is not int or cap <= 0:
        raise ValueError('Generation cap must be positive')
    count = features[0].shape[1]
    if max(count, int(features[1].max()) + 1) + cap > model.config.text_config.max_position_embeddings:
        raise ValueError('Original prompt + generation reserve exceeds native context')
    state = StaticFastV(model, features, config)
    sync = torch.cuda.synchronize if features[0].is_cuda else lambda: None
    generated, embedding = [], None
    sync(); started = time.perf_counter()
    prefill_seconds = 0.
    for step in range(cap):
        logits = state.forward(embedding)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('Nonfinite FastV logits')
        token = logits.argmax(-1)
        generated.append(token[0, 0])
        if step == 0:
            sync(); prefill_seconds = time.perf_counter() - started
        if not fixed and int(token[0, 0]) in eos_ids:
            break
        embedding = model.model.get_input_embeddings()(token)
    sync(); total = time.perf_counter() - started
    selected_positions = set(state.indices.tolist())
    cache_bytes = [sum(tensor.numel() * tensor.element_size() for tensor in (layer.keys, layer.values))
                   for layer in state.cache.layers]
    return torch.stack(generated)[None], dict(
        prefill_seconds=prefill_seconds, decode_seconds=total - prefill_seconds,
        decoder_seconds=total, selector_seconds=state.selector_seconds,
        selection_calls=state.selection_calls, score_layer=config.score_layer,
        pruning_boundary=config.score_layer + 1, budget_rounding='max(1, round(N * retention)); stable ID ties',
        retained_original_positions=state.indices.tolist(),
        retained_original_visual_ids=[i for i, p in enumerate(features[2][0].nonzero().flatten().tolist())
                                      if p in selected_positions],
        decoder_layer_visual_tokens=state.layer_visual_tokens,
        cache_lengths_by_step=state.cache_history,
        final_kv_tokens_by_layer=state.cache_history[-1],
        final_kv_bytes_by_layer=cache_bytes, final_kv_bytes=sum(cache_bytes),
        final_kv_tokens=state.cache_history[-1][-1],
        input_visual_tokens=state.layer_visual_tokens[-1])
