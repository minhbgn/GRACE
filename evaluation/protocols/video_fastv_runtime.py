"""Global static FastV with host-staged, two-stage Qwen3-VL prefill.

No toolkit hooks or global model changes. The full prompt traverses the score
layer before any later-layer prefill. Physical KV lengths are layer-specific.
"""
from __future__ import annotations

import time

import torch

from evaluation.protocols.fastv_runtime import FastVConfig, retained_indices
from evaluation.protocols.qat_w8_runtime import check_activation_precision

from evaluation.protocols.video_fastv_contract import VIDEO_CONTRACT, EXECUTION, pack_indices, unpack_indices


def offset_causal_mask(length, prefix, *, device, dtype):
    if type(length) is not int or type(prefix) is not int or length < 1 or prefix < 0:
        raise ValueError('Invalid causal chunk lengths')
    # A decode token and a one-token prefill tail both see every stored key.
    if length == 1:
        return None
    q = torch.arange(length, device=device)[:, None] + prefix
    k = torch.arange(prefix + length, device=device)[None, :]
    return torch.zeros((length, prefix + length), dtype=dtype, device=device).masked_fill_(
        k > q, torch.finfo(dtype).min)[None, None]


def chunk_attention_mask(length, prefix, *, backend, device, dtype):
    """Match native Qwen3-VL's pinned mask/SDPA dispatch at physical offsets.

    A float causal mask and an implicit/boolean mask have the same visibility,
    but select different GQA and SDPA arithmetic. A layer's physical prefix is
    essential here: upper FastV layers have shorter caches after compaction.
    """
    if type(length) is not int or type(prefix) is not int or length < 1 or prefix < 0:
        raise ValueError('Invalid causal chunk lengths')
    if backend == 'eager':
        return offset_causal_mask(length, prefix, device=device, dtype=dtype), False
    if backend != 'sdpa':
        raise ValueError('Unsupported video attention backend')
    from transformers.masking_utils import sdpa_mask
    mask = sdpa_mask(batch_size=1, q_length=length, kv_length=prefix + length,
        q_offset=prefix, device=device)
    # Native SDPA uses implicit causality only for the initial multi-token
    # chunk. Cached multi-token chunks need their offset boolean mask; single
    # queries see all keys, including a one-token ragged prefill tail.
    return mask, mask is None and length > 1


def cached_final_query_scores(attention, normalized_query, rope, keys):
    """Read existing rotated keys without a cache write or repeated full K tensor."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
    dim = attention.head_dim
    query = attention.q_norm(attention.q_proj(normalized_query).view(1, 1, -1, dim)).transpose(1, 2)
    query, _ = apply_rotary_pos_emb(query, query, rope[0], rope[1])
    groups = attention.num_key_value_groups
    if keys.ndim != 4 or keys.shape[0] != 1 or query.shape[1] != keys.shape[1] * groups:
        raise ValueError('Cached score head mapping mismatch')
    # Preserve original head order, BF16 logits, FP32 all-key softmax, then
    # BF16 cast and head mean. Never normalize separate temporal/chunk spans.
    logits = torch.cat([torch.matmul(query[:, h * groups:(h + 1) * groups],
        keys[:, h:h + 1].transpose(-1, -2)) * attention.scaling
        for h in range(keys.shape[1])], dim=1)
    probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32).to(query.dtype)
    return probabilities.mean(dim=1)[0, 0].float()


def validate_video_inputs(model, inputs):
    ids, grid = inputs['input_ids'], inputs.get('video_grid_thw')
    if ids.ndim != 2 or ids.shape[0] != 1 or not bool(inputs.get('attention_mask', torch.ones_like(ids)).all()):
        raise ValueError('Video FastV requires batch one without padding')
    if grid is None or tuple(grid.shape) != (1, 3) or not bool((grid > 0).all()):
        raise ValueError('Video FastV requires exactly one positive video grid')
    if inputs.get('pixel_values_videos') is None or inputs['pixel_values_videos'].device.type != 'cpu':
        raise ValueError('Video pixels must be host staged')
    if inputs.get('pixel_values') is not None or bool((ids == model.config.image_token_id).any()):
        raise ValueError('Separate images plus video are outside this video contract')
    merge = model.config.vision_config.spatial_merge_size
    t, h, w = grid[0].tolist()
    if h % merge or w % merge or int((ids == model.config.video_token_id).sum()) != t * h * w // merge**2:
        raise ValueError('Video grid/placeholder coverage mismatch')
    if len(inputs['pixel_values_videos']) != t * h * w:
        raise ValueError('Video pixels/grid coverage mismatch')


def validate_features(model, features, cap, *, require_bf16=True, allow_fp16=False):
    import transformers
    if transformers.__version__ != '5.9.0':
        raise ValueError('Video FastV requires transformers==5.9.0')
    if model.training or torch.is_grad_enabled():
        raise ValueError('Video FastV requires eval and inference/no_grad mode')
    if type(cap) is not int or cap < 1:
        raise ValueError('Positive integer generation cap required')
    hidden, positions, mask, deep = features
    if (hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] == 0 or
            positions.shape != (3, 1, hidden.shape[1]) or mask.shape != hidden.shape[:2] or
            mask.dtype != torch.bool or positions.dtype != torch.long):
        raise ValueError('Invalid host feature shapes/types')
    if any(x.device.type != 'cpu' for x in [hidden, positions, mask, *deep]):
        raise ValueError('Complete decoder features must remain on CPU')
    if bool(mask[0, -1]) or not bool(mask.any()):
        raise ValueError('Need visual tokens and a nonvisual final prompt query')
    if int(positions.min()) < 0 or max(hidden.shape[1], int(positions.max()) + 1) + cap > model.config.text_config.max_position_embeddings:
        raise ValueError('Original prompt/position plus generation exceeds context')
    if len(deep) > len(model.model.language_model.layers) or any(
            level.shape != (int(mask.sum()), hidden.shape[-1]) or level.dtype != hidden.dtype for level in deep):
        raise ValueError('DeepStack feature alignment mismatch')
    check_activation_precision(hidden, allow_fp16)
    if require_bf16 and hidden.dtype != torch.bfloat16:
        raise ValueError('Video packet requires BF16 features')
    if any(not bool(torch.isfinite(x).all()) for x in [hidden, *deep]):
        raise ValueError('Nonfinite prepared features')


class ChunkedStaticFastV:
    def __init__(self, model, features, config, *, chunk_size=512, cap=256,
                 require_bf16=True, allow_fp16=False, memory_limit_bytes=None):
        from transformers.cache_utils import DynamicCache
        validate_features(model, features, cap, require_bf16=require_bf16, allow_fp16=allow_fp16)
        self.model, self.decoder, self.config = model, model.model.language_model, config
        config.validate(len(self.decoder.layers))
        if type(chunk_size) is not int or not 1 <= chunk_size <= 512:
            raise ValueError('Chunk size must be in 1..512')
        if self.decoder.config._attn_implementation not in ('eager', 'sdpa') or any(
                kind != 'full_attention' for kind in getattr(self.decoder.config, 'layer_types', [])):
            raise ValueError('Video adapter requires eager/SDPA full-attention layers')
        self.features, self.chunk_size = features, chunk_size
        self.device = self.decoder.embed_tokens.weight.device
        self.allow_fp16, self.require_bf16 = allow_fp16, require_bf16
        check_activation_precision(self.decoder.embed_tokens.weight, allow_fp16)
        if require_bf16 and self.decoder.embed_tokens.weight.dtype != torch.bfloat16:
            raise ValueError('Video packet requires a BF16 model')
        self.cache = DynamicCache(config=self.decoder.config)
        self.original_count, self.original_visual = features[0].shape[1], int(features[2].sum())
        self.next_position = int(features[1].max()) + 1
        self.indices = torch.arange(self.original_count)
        self.memory_limit_bytes, self.steps = memory_limit_bytes, 0
        self.scores = self.score_input = self.score_rope = None
        self.selection_calls = 0
        self.cache_history = []
        self.times = dict(prefix_prefill_seconds=0., suffix_prefill_seconds=0., selector_seconds=0., staging_seconds=0.)
        self.layer_visual_tokens = [self.original_visual] * len(self.decoder.layers)

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def memory_check(self):
        if self.device.type == 'cuda' and self.memory_limit_bytes is not None:
            if torch.cuda.memory_allocated(self.device) > self.memory_limit_bytes:
                raise RuntimeError('Declared video GPU memory budget exceeded')

    def segment(self, features, first, stop, *, capture):
        hidden, positions, visual, deep = features
        count = hidden.shape[1]
        ranks = torch.cat((torch.zeros(1, dtype=torch.long), visual[0].long().cumsum(0)))
        result = torch.empty_like(hidden) if capture else None
        last = None
        for start in range(0, count, self.chunk_size):
            end = min(count, start + self.chunk_size)
            self.sync(); stamp = time.perf_counter()
            local = hidden[:, start:end].to(self.device)
            local_positions = positions[..., start:end].to(self.device)
            local_visual = visual[:, start:end].to(self.device)
            local_deep = {i: deep[i][int(ranks[start]):int(ranks[end])].to(self.device)
                          for i in range(first, min(stop, len(deep))) if int(ranks[end]) > int(ranks[start])}
            self.sync(); self.times['staging_seconds'] += time.perf_counter() - stamp
            rope = self.decoder.rotary_emb(local, local_positions)
            for index in range(first, stop):
                layer = self.decoder.layers[index]
                prefix = self.cache.get_seq_length(index)
                if prefix != start:
                    raise RuntimeError('Prefill physical cache prefix differs from chunk offset')
                if index == self.config.score_layer and end == count and self.config.retention < 1:
                    self.score_input = layer.input_layernorm(local[:, -1:]).clone()
                    self.score_rope = tuple(part[:, -1:].clone() for part in rope)
                attention_mask, is_causal = chunk_attention_mask(end - start, prefix,
                    backend=self.decoder.config._attn_implementation, device=self.device, dtype=local.dtype)
                local = layer(local, position_embeddings=rope, attention_mask=attention_mask,
                    past_key_values=self.cache, use_cache=True, is_causal=is_causal)
                if index in local_deep:
                    local = self.decoder._deepstack_process(local, local_visual, local_deep[index])
                del attention_mask
            if capture:
                self.sync(); stamp = time.perf_counter()
                result[:, start:end].copy_(local.cpu())
                self.sync(); self.times['staging_seconds'] += time.perf_counter() - stamp
            last = local[:, -1:].clone()
            del local, local_deep, rope
            self.memory_check()
        return result if capture else last

    def prefill(self, *, fixed_indices=None):
        if self.steps:
            raise ValueError('A request cannot prefill twice')
        self.sync(); stamp = time.perf_counter()
        boundary = self.segment(self.features, 0, self.config.score_layer + 1, capture=True)
        self.sync(); self.times['prefix_prefill_seconds'] = time.perf_counter() - stamp
        self.sync(); stamp = time.perf_counter()
        if fixed_indices is not None:
            wanted = self.original_visual if self.config.retention == 1 else max(1, round(self.original_visual * self.config.retention))
            ids = torch.as_tensor(fixed_indices, dtype=torch.long, device='cpu')
            if (ids.ndim != 1 or ids.tolist() != sorted(set(ids.tolist())) or len(ids) == 0 or
                    int(ids.min()) < 0 or int(ids.max()) >= self.original_count or
                    int(self.features[2][0, ids].sum()) != wanted or
                    int((~self.features[2][0, ids]).sum()) != self.original_count - self.original_visual):
                raise ValueError('Fixed replay subset must preserve all text and the exact budget')
            self.indices = ids
        elif self.config.retention < 1:
            layer = self.decoder.layers[self.config.score_layer]
            self.scores = cached_final_query_scores(layer.self_attn, self.score_input, self.score_rope,
                self.cache.layers[self.config.score_layer].keys).cpu()
            self.indices = retained_indices(self.scores, self.features[2][0], self.config.retention)
            self.selection_calls = 1
        self.score_input = self.score_rope = None
        indices = self.indices
        selected_visual = self.features[2][:, indices]
        visual_ranks = self.features[2][0].long().cumsum(0) - 1
        retained_ranks = visual_ranks[indices][selected_visual[0]]
        # Already consumed DeepStack levels are never staged again.
        deep = [level[retained_ranks] if i > self.config.score_layer else None
                for i, level in enumerate(self.features[3])]
        selected = (boundary[:, indices], self.features[1][..., indices], selected_visual, deep)
        del boundary
        self.sync(); self.times['selector_seconds'] = time.perf_counter() - stamp
        self.sync(); stamp = time.perf_counter()
        last = self.segment(selected, self.config.score_layer + 1, len(self.decoder.layers), capture=False)
        self.sync(); self.times['suffix_prefill_seconds'] = time.perf_counter() - stamp
        self.layer_visual_tokens[self.config.score_layer + 1:] = [len(retained_ranks)] * (
            len(self.decoder.layers) - self.config.score_layer - 1)
        self.steps = 1
        self.check_cache()
        return self.model.lm_head(self.decoder.norm(last))

    def decode(self, embedding):
        if not self.steps or embedding.shape != (1, 1, self.features[0].shape[-1]):
            raise ValueError('Decode requires completed prefill and one token')
        check_activation_precision(embedding, self.allow_fp16)
        position = torch.full((3, 1, 1), self.next_position + self.steps - 1, dtype=torch.long, device=self.device)
        rope = self.decoder.rotary_emb(embedding, position)
        hidden = embedding
        for layer in self.decoder.layers:
            hidden = layer(hidden, position_embeddings=rope, attention_mask=None,
                past_key_values=self.cache, use_cache=True, is_causal=False)
        self.steps += 1
        self.check_cache()
        self.memory_check()
        return self.model.lm_head(self.decoder.norm(hidden))

    def check_cache(self):
        expected = [self.original_count if i <= self.config.score_layer else len(self.indices)
                    for i in range(len(self.decoder.layers))]
        actual = [self.cache.get_seq_length(i) for i in range(len(self.decoder.layers))]
        if actual != [n + self.steps - 1 for n in expected]:
            raise RuntimeError('Video FastV per-layer physical KV lengths disagree')
        self.cache_history.append(actual)

    def telemetry(self):
        sizes = [sum(x.numel() * x.element_size() for x in (layer.keys, layer.values)) for layer in self.cache.layers]
        selected_mask = torch.zeros(self.original_count, dtype=torch.bool)
        selected_mask[self.indices] = True
        visual_ids = selected_mask[self.features[2][0]].nonzero().flatten()
        return dict(video_contract=VIDEO_CONTRACT, **self.times, selection_calls=self.selection_calls,
            score_layer=self.config.score_layer, pruning_boundary=self.config.score_layer + 1,
            budget_rounding='max(1, round(N * retention)); stable ID ties',
            original_input_visual_tokens=self.original_visual, input_visual_tokens=len(visual_ids),
            selected_positions=pack_indices(self.indices, self.original_count),
            selected_visual_ids=pack_indices(visual_ids, self.original_visual),
            decoder_layer_visual_tokens=self.layer_visual_tokens, cache_lengths_by_step=self.cache_history,
            final_kv_tokens_by_layer=self.cache_history[-1], final_kv_bytes_by_layer=sizes,
            final_kv_bytes=sum(sizes), final_kv_tokens=self.cache_history[-1][-1],
            prefill_chunk_tokens=self.chunk_size, generation_mode='static_cached_two_stage_prefill')


def video_fastv_greedy(model, features, cap, eos_ids, config, fixed=False, **options):
    state = ChunkedStaticFastV(model, features, config, cap=cap, **options)
    state.sync(); started = time.perf_counter()
    ids, embedding = [], None
    prefill_seconds = 0.
    for step in range(cap):
        logits = state.prefill() if step == 0 else state.decode(embedding)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('Nonfinite video FastV logits')
        token = logits.argmax(-1)
        ids.append(token[0, 0])
        if step == 0:
            state.sync(); prefill_seconds = time.perf_counter() - started
        if not fixed and int(token[0, 0]) in eos_ids:
            break
        embedding = model.model.get_input_embeddings()(token)
    state.sync(); elapsed = time.perf_counter() - started
    return torch.stack(ids)[None], dict(state.telemetry(), prefill_seconds=prefill_seconds,
        decode_seconds=elapsed - prefill_seconds, decoder_seconds=elapsed,
        decode_recompute_token_layer_workload=0)
