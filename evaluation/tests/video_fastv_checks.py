"""Independent references; numerical comparisons must identify query shapes."""
import torch


def extend_prefix(model, features, tokens):
    hidden, positions, mask, deep = features
    if not tokens:
        return features
    ids = torch.tensor([tokens], dtype=torch.long, device=model.model.get_input_embeddings().weight.device)
    embedded = model.model.get_input_embeddings()(ids).to(hidden.device)
    extra = torch.arange(int(positions.max()) + 1, int(positions.max()) + 1 + len(tokens),
                         dtype=torch.long, device=positions.device).expand(3, 1, -1)
    return (torch.cat((hidden, embedded), dim=1), torch.cat((positions, extra), dim=-1),
            torch.cat((mask, torch.zeros((1, len(tokens)), dtype=torch.bool, device=mask.device)), dim=1), deep)


def full_prefix_reference(model, features, *, indices=None, score_layer=1, tokens=()):
    """No cache; never prune raw input or rerank generated prefixes."""
    original_count = features[0].shape[1]
    hidden, positions, mask, deep = extend_prefix(model, features, tokens)
    device = model.model.get_input_embeddings().weight.device
    hidden, positions, mask = hidden.to(device), positions.to(device), mask.to(device)
    deep = [level.to(device) for level in deep]
    decoder = model.model.language_model
    for index, layer in enumerate(decoder.layers):
        count = hidden.shape[1]
        # Match native unpadded SDPA dispatch, independently of the chunked
        # adapter: explicit float masks change GQA/kernel selection.
        causal = (torch.full((count, count), torch.finfo(hidden.dtype).min,
            device=device, dtype=hidden.dtype).triu(1)[None, None]
            if decoder.config._attn_implementation == 'eager' else None)
        hidden = layer(hidden, position_embeddings=decoder.rotary_emb(hidden, positions),
            attention_mask=causal, past_key_values=None, use_cache=False, is_causal=count > 1)
        if index < len(deep):
            hidden = decoder._deepstack_process(hidden, mask, deep[index])
        if index == score_layer and indices is not None:
            selected = torch.cat((torch.as_tensor(indices, device=device),
                torch.arange(original_count, original_count + len(tokens), device=device)))
            ranks = mask[0].long().cumsum(0) - 1
            kept_mask = mask[:, selected]
            visual_ranks = ranks[selected][kept_mask[0]]
            hidden, positions, mask = hidden[:, selected], positions[..., selected], kept_mask
            deep = [level[visual_ranks] for level in deep]
    return model.lm_head(decoder.norm(hidden)[:, -1:])


def score_layer_inputs(model, features, score_layer):
    """Cache-free, full prompt activation/QK-probe reference on a small case."""
    hidden, positions, mask, deep = features
    device = model.model.get_input_embeddings().weight.device
    hidden, positions, mask = hidden.to(device), positions.to(device), mask.to(device)
    deep = [level.to(device) for level in deep]
    decoder = model.model.language_model
    for index, layer in enumerate(decoder.layers):
        rope = decoder.rotary_emb(hidden, positions)
        if index == score_layer:
            return layer.input_layernorm(hidden), rope
        count = hidden.shape[1]
        causal = (torch.full((count, count), torch.finfo(hidden.dtype).min,
            device=device, dtype=hidden.dtype).triu(1)[None, None]
            if decoder.config._attn_implementation == 'eager' else None)
        hidden = layer(hidden, position_embeddings=rope, attention_mask=causal,
            past_key_values=None, use_cache=False, is_causal=count > 1)
        if index < len(deep):
            hidden = decoder._deepstack_process(hidden, mask, deep[index])
    raise ValueError('Missing scoring layer')


def reference_selection(scores, visual_mask, retention):
    """Independent stable global ranking; preserve every text position."""
    visual = visual_mask.nonzero().flatten().tolist()
    keep = max(1, round(len(visual) * retention))
    ranked = sorted(visual, key=lambda index: (-float(scores[index]), index))[:keep]
    return sorted([*ranked, *(~visual_mask).nonzero().flatten().tolist()])


def reconstructed_prefix_reference(model, features, *, indices=None, score_layer=1, tokens=(), chunk_size=512,
                                   native_final_norm=False, transform=None):
    """Layer-major teacher-forced replay with independent prefix reconstruction.

    No DynamicCache, production decoder/layer forward, adapter mask builder or
    selector is used. Reproject each layer's prompt in its original chunks and
    generated inputs one at a time. For every query, construct ALL preceding K/V
    directly from that layer's independent projections. No cache is updated or
    shared with generation. This matches numerical shapes as well as causality.
    Only the bounded small fixture uses this reference, outside runtime profiles.
    """
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        ALL_ATTENTION_FUNCTIONS, eager_attention_forward, apply_rotary_pos_emb,
    )
    hidden, positions, mask, deep = extend_prefix(model, features, tokens)
    decoder = model.model.language_model
    device = decoder.embed_tokens.weight.device
    hidden, positions, mask = hidden.to(device), positions.to(device), mask.to(device)
    deep = [level.to(device) for level in deep]
    prompt_count = features[0].shape[1]
    backend = decoder.config._attn_implementation
    if type(chunk_size) is not int or not 1 <= chunk_size <= 512 or backend not in ('eager', 'sdpa'):
        raise ValueError('Unsupported reference chunk/backend')
    if indices is not None:
        selected = torch.as_tensor(indices, device=device, dtype=torch.long)
        values = selected.tolist()
        if (not values or values != sorted(set(values)) or values[0] < 0 or values[-1] >= prompt_count or
                not set((~mask[0, :prompt_count]).nonzero().flatten().tolist()) <= set(values)):
            raise ValueError('Reference subset must preserve all prompt text and original order')
    query_shapes, prompt_lengths, scores = [], [], None
    for layer_index, layer in enumerate(decoder.layers):
        windows = [(start, min(start + chunk_size, prompt_count)) for start in range(0, prompt_count, chunk_size)]
        windows += [(start, start + 1) for start in range(prompt_count, hidden.shape[1])]
        query_shapes.append([stop - start for start, stop in windows])
        prompt_lengths.append(prompt_count)
        attention = layer.self_attn
        interface = ALL_ATTENTION_FUNCTIONS.get_interface(backend, eager_attention_forward)
        projected, keys, values = [], [], []
        for start, stop in windows:
            raw = hidden[:, start:stop]
            normalized = layer.input_layernorm(raw)
            shape = (1, stop - start, -1, attention.head_dim)
            q = attention.q_norm(attention.q_proj(normalized).view(shape)).transpose(1, 2)
            k = attention.k_norm(attention.k_proj(normalized).view(shape)).transpose(1, 2)
            v = attention.v_proj(normalized).view(shape).transpose(1, 2)
            rope = decoder.rotary_emb(raw, positions[..., start:stop].contiguous())
            q, k = apply_rotary_pos_emb(q, k, *rope)
            projected.append((raw, q, rope))
            keys.append(k)
            values.append(v)
        if layer_index == score_layer:
            prompt_parts = sum(stop <= prompt_count for _, stop in windows)
            prefix_keys = torch.cat(keys[:prompt_parts], dim=-2)
            query_input = layer.input_layernorm(hidden[:, prompt_count - 1:prompt_count])
            query = attention.q_norm(attention.q_proj(query_input).view(1, 1, -1, attention.head_dim)).transpose(1, 2)
            rope = tuple(part[:, -1:].clone() for part in projected[prompt_parts - 1][2])
            query, _ = apply_rotary_pos_emb(query, query, *rope)
            # Group/head ordering and softmax dtype are part of the scoring
            # contract. K derives independently from the original chunks.
            grouped = [torch.matmul(query[:, h * attention.num_key_value_groups:(h + 1) * attention.num_key_value_groups],
                prefix_keys[:, h:h + 1].transpose(-1, -2)) * attention.scaling for h in range(prefix_keys.shape[1])]
            scores = torch.softmax(torch.cat(grouped, dim=1), dim=-1, dtype=torch.float32).to(query.dtype).mean(dim=1)[0, 0].float().cpu()
            del prefix_keys, query_input, query, grouped
        output, visual_offset = [], 0
        for ordinal, (start, stop) in enumerate(windows):
            # Rebuild a fresh complete prefix, rather than trusting a stateful
            # cache length, previous cache write or the adapter's retained KV.
            # Even the first prefix is contiguous, matching native DynamicLayer
            # concatenation with its empty initial tensor. A transposed K/V view
            # can otherwise change CUDA SDPA dispatch despite identical values.
            k = torch.cat(keys[:ordinal + 1], dim=-2)
            v = torch.cat(values[:ordinal + 1], dim=-2)
            raw, q, _ = projected[ordinal]
            allowed = torch.arange(stop, device=device)[None, :] <= torch.arange(start, stop, device=device)[:, None]
            if backend == 'sdpa':
                causal = start == 0 and stop - start > 1
                bias = None if start == 0 or stop - start == 1 else allowed[None, None]
            else:
                causal = False
                bias = (torch.zeros_like(allowed, dtype=raw.dtype).masked_fill_(~allowed,
                    torch.finfo(raw.dtype).min)[None, None] if stop - start > 1 else None)
            attended, _ = interface(attention, q, k, v, bias, dropout=0., scaling=attention.scaling, is_causal=causal)
            residual = raw + attention.o_proj(attended.reshape(1, stop - start, -1).contiguous())
            local = residual + layer.mlp(layer.post_attention_layernorm(residual))
            visual_count = int(mask[:, start:stop].sum())
            if layer_index < len(deep) and visual_count:
                local = decoder._deepstack_process(local, mask[:, start:stop],
                    deep[layer_index][visual_offset:visual_offset + visual_count])
            visual_offset += visual_count
            output.append(local)
        previous = hidden
        hidden = torch.cat(output, dim=1)
        if transform is not None:
            hidden, positions, mask, deep, prompt_count = transform(layer_index, previous, hidden,
                positions, mask, deep, prompt_count, keys)
        del previous
        if layer_index == score_layer and indices is not None:
            gather = torch.cat((selected, torch.arange(prompt_count, hidden.shape[1], device=device)))
            ranks = mask[0].long().cumsum(0) - 1
            retained_mask = mask[:, gather]
            visual_ranks = ranks[gather][retained_mask[0]]
            hidden, positions, mask = hidden[:, gather], positions[..., gather], retained_mask
            deep = [level[visual_ranks] for level in deep]
            prompt_count = len(selected)
        # Projections/output from one layer are not a persistent inference KV.
        del projected, keys, values, output, k, v, raw, q, residual, local, attended
    # Native TextModel normalizes the entire last prefill chunk before the
    # one-query LM head; the adapter normalizes only its last query. Preserve
    # that row shape too, rather than introducing another numerical confound.
    norm_rows = (prompt_count % chunk_size or chunk_size) if native_final_norm else 1
    last = decoder.norm(hidden[:, prompt_count - norm_rows:prompt_count])[:, -1:]
    logits = [model.lm_head(last).cpu()]
    logits += [model.lm_head(decoder.norm(hidden[:, index:index + 1])).cpu()
        for index in range(prompt_count, hidden.shape[1])]
    return dict(logits=logits, scores=scores, query_shapes_by_layer=query_shapes,
        prompt_tokens_by_layer=prompt_lengths, score_layer=score_layer, prefill_chunk_tokens=chunk_size,
        generated_prefix_tokens=len(tokens), dynamic_cache_used=False, prefill_final_norm_rows=norm_rows)
