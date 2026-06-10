# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

LLADA2_BLOCK_LENGTH = 32
LLADA2_STEPS = 32
LLADA2_THRESHOLD = 0.95
LLADA2_EOS_TOKEN_ID = 156892
LLADA2_MASK_TOKEN_ID = 156895


def _compute_default_rope_parameters(config=None, device=None, seq_len=None, layer_type=None):
    del seq_len, layer_type
    base = config.rope_theta
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, 1.0


def ensure_llada2_rope_compat():
    try:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    except ImportError:
        return
    ROPE_INIT_FUNCTIONS.setdefault("default", _compute_default_rope_parameters)


ensure_llada2_rope_compat()


def is_llada2_model(model_or_config) -> bool:
    config = getattr(model_or_config, "config", model_or_config)
    return getattr(config, "model_type", None) == "llada2_moe"


def get_llada2_special_token_ids(tokenizer) -> tuple[int, int, int]:
    mask_token_id = getattr(tokenizer, "mask_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    return (
        LLADA2_MASK_TOKEN_ID if mask_token_id is None else mask_token_id,
        LLADA2_EOS_TOKEN_ID if eos_token_id is None else eos_token_id,
        LLADA2_EOS_TOKEN_ID if pad_token_id is None else pad_token_id,
    )


@dataclass
class LLaDA2CacheLayer:
    keys: Optional[torch.Tensor] = None
    values: Optional[torch.Tensor] = None


class LLaDA2KVPressCache:
    is_compileable = False

    def __init__(self, num_hidden_layers: Optional[int] = None):
        self.layers = [LLaDA2CacheLayer() for _ in range(num_hidden_layers or 0)]
        self.replace_position: Optional[tuple[int, int]] = None
        self.tail_positions: dict[int, Optional[tuple[int, int]]] = {}
        self._kvpress_force_attention_mask = False
        self._kvpress_block_length: Optional[int] = None

    def __len__(self) -> int:
        return len(self.layers)

    def _ensure_layer(self, layer_idx: int) -> LLaDA2CacheLayer:
        while len(self.layers) <= layer_idx:
            self.layers.append(LLaDA2CacheLayer())
        return self.layers[layer_idx]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        layer_idx = 0 if layer_idx is None else layer_idx
        if layer_idx >= len(self.layers) or self.layers[layer_idx].keys is None:
            return 0
        return int(self.layers[layer_idx].keys.shape[-2])

    def get_layer_seq_length(self, layer_idx: int) -> int:
        return self.get_seq_length(layer_idx)

    def get_max_cache_shape(self) -> None:
        return None

    def set_forward_context(self, replace_position: Optional[tuple[int, int]] = None):
        self.replace_position = replace_position

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
        replace_position: Optional[tuple[int, int]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cache_kwargs
        layer = self._ensure_layer(layer_idx)
        replace_position = replace_position if replace_position is not None else self.replace_position
        tail_position = self.tail_positions.get(layer_idx)

        if layer.keys is None or layer.values is None:
            new_key_states = key_states
            new_value_states = value_states
        elif replace_position is not None and tail_position == tuple(replace_position):
            block_length = key_states.shape[-2]
            start = layer.keys.shape[-2] - block_length
            new_key_states = layer.keys.slice_scatter(key_states, dim=2, start=start, end=layer.keys.shape[-2])
            new_value_states = layer.values.slice_scatter(value_states, dim=2, start=start, end=layer.values.shape[-2])
        else:
            new_key_states = torch.cat([layer.keys, key_states], dim=2)
            new_value_states = torch.cat([layer.values, value_states], dim=2)

        layer.keys = new_key_states.contiguous()
        layer.values = new_value_states.contiguous()
        self.tail_positions[layer_idx] = tuple(replace_position) if replace_position is not None else None
        return layer.keys, layer.values

    def clone(self) -> "LLaDA2KVPressCache":
        cloned = LLaDA2KVPressCache()
        cloned.replace_position = self.replace_position
        cloned.tail_positions = dict(self.tail_positions)
        cloned._kvpress_force_attention_mask = self._kvpress_force_attention_mask
        cloned._kvpress_block_length = self._kvpress_block_length
        cloned.layers = [
            LLaDA2CacheLayer(
                keys=None if layer.keys is None else layer.keys.clone(),
                values=None if layer.values is None else layer.values.clone(),
            )
            for layer in self.layers
        ]
        return cloned


def build_llada2_block_attention_mask(
    seq_len: int,
    block_length: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    num_blocks = (seq_len + block_length - 1) // block_length
    block_mask = torch.tril(torch.ones(num_blocks, num_blocks, device=device))
    mask = (
        block_mask.repeat_interleave(block_length, dim=0)
        .repeat_interleave(block_length, dim=1)[:seq_len, :seq_len]
        .unsqueeze(0)
        .unsqueeze(0)
    )
    return mask.log().to(dtype)


def build_llada2_cached_block_attention_mask(
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    block_length: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    query_blocks = query_positions.to(device=device) // block_length
    key_blocks = key_positions.to(device=device) // block_length
    mask = key_blocks.unsqueeze(0) <= query_blocks.unsqueeze(1)
    return mask.unsqueeze(0).unsqueeze(0).to(dtype).log()


def get_model_input_device(model) -> torch.device:
    embeddings = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if embeddings is not None:
        return embeddings.weight.device
    return next(model.parameters()).device


def _run_sdpa_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float,
) -> tuple[torch.Tensor, None]:
    attn_mask = None
    if attention_mask is not None:
        attn_mask = attention_mask[:, :, :, : key_states.shape[-2]].contiguous()
    if query_states.device.type == "cuda":
        query_states = query_states.contiguous()
        key_states = key_states.contiguous()
        value_states = value_states.contiguous()
    attn_output = F.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=attn_mask,
        dropout_p=dropout,
        is_causal=False,
    )
    return attn_output.transpose(1, 2).contiguous(), None


def _apply_masked_key_attention_mask(
    module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    if getattr(module, "masked_key_indices", None) is None:
        return attention_mask

    bsz, num_heads, q_len, head_dim = query_states.shape
    del head_dim
    num_key_value_heads = key_states.shape[1]
    num_groups = num_heads // num_key_value_heads
    k_len = key_states.shape[-2]

    if attention_mask is None:
        attention_mask = torch.zeros(
            (bsz, num_heads, q_len, k_len),
            dtype=query_states.dtype,
            device=query_states.device,
        )
    else:
        attention_mask = attention_mask[:, :, :, :k_len].to(device=query_states.device, dtype=query_states.dtype)
        if attention_mask.shape[1] == 1:
            attention_mask = attention_mask.expand(bsz, num_heads, q_len, k_len)
        attention_mask = attention_mask.clone()

    batch_indices, head_indices, seq_indices = module.masked_key_indices
    batch_indices = batch_indices.to(key_states.device)
    head_indices = head_indices.to(key_states.device)
    seq_indices = seq_indices.to(key_states.device)
    mask_value = torch.finfo(attention_mask.dtype).min
    for group_idx in range(num_groups):
        query_head_indices = head_indices * num_groups + group_idx
        attention_mask[batch_indices, query_head_indices, :, seq_indices] = mask_value
    return attention_mask


def install_llada2_attention_patch(model):
    if not is_llada2_model(model):
        return None

    attention_cls = model.model.layers[0].attention.__class__
    if getattr(attention_cls, "_kvpress_llada2_cache_patch", False):
        return attention_cls._kvpress_original_forward

    modeling_module = sys.modules[attention_cls.__module__]
    original_forward = attention_cls.forward
    apply_rotary_pos_emb = modeling_module.apply_rotary_pos_emb
    repeat_kv = modeling_module.repeat_kv

    def cached_forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        if not isinstance(past_key_value, LLaDA2KVPressCache):
            return original_forward(
                self,
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        del output_attentions, use_cache, kwargs

        input_shape = hidden_states.shape[:-1]
        bsz, q_len, _ = hidden_states.size()

        qkv = self.query_key_value(hidden_states)
        qkv = qkv.view(bsz, q_len, self.num_heads + 2 * self.num_key_value_heads, self.head_dim)
        query_states, key_states, value_states = qkv.split(
            [self.num_heads, self.num_key_value_heads, self.num_key_value_heads], dim=-2
        )
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if self.config.use_qk_norm:
            query_states = self.query_layernorm(query_states)
            key_states = self.key_layernorm(key_states)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        layer_was_empty = past_key_value.get_layer_seq_length(self.layer_idx) == 0
        key_states, value_states = past_key_value.update(
            key_states,
            value_states,
            self.layer_idx,
            replace_position=past_key_value.replace_position,
        )
        use_prefill_mask = layer_was_empty and past_key_value.replace_position is None
        force_attention_mask = bool(getattr(past_key_value, "_kvpress_force_attention_mask", False))
        block_length = getattr(past_key_value, "_kvpress_block_length", None)
        if force_attention_mask and block_length is not None:
            if position_ids is None:
                raise ValueError("LLaDA2 KVPress block attention requires position_ids.")
            key_positions = torch.arange(key_states.shape[-2], device=key_states.device)
            attention_mask = build_llada2_cached_block_attention_mask(
                position_ids.reshape(-1),
                key_positions,
                block_length,
                key_states.device,
                query_states.dtype,
            )
        elif not use_prefill_mask:
            attention_mask = None
        attention_mask = _apply_masked_key_attention_mask(self, query_states, key_states, attention_mask)

        attention_key_states = repeat_kv(key_states, self.num_key_value_groups)
        attention_value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_output, attn_weights = _run_sdpa_attention(
            query_states,
            attention_key_states,
            attention_value_states,
            attention_mask,
            0.0 if not self.training else self.attention_dropout,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.dense(attn_output)
        return attn_output, attn_weights, past_key_value

    attention_cls._kvpress_original_forward = original_forward
    attention_cls._kvpress_llada2_cache_patch = True
    attention_cls.forward = cached_forward
    return original_forward


def llada2_forward_with_cache(
    model,
    tokens: torch.Tensor,
    cache: LLaDA2KVPressCache,
    position_ids: torch.Tensor,
    replace_position: Optional[tuple[int, int]] = None,
    block_length: int = LLADA2_BLOCK_LENGTH,
):
    old_force_attention_mask = cache._kvpress_force_attention_mask
    old_block_length = cache._kvpress_block_length
    cache._kvpress_force_attention_mask = True
    cache._kvpress_block_length = block_length
    cache.set_forward_context(replace_position=replace_position)
    attention_mask = build_llada2_block_attention_mask(
        tokens.shape[-1],
        block_length,
        tokens.device,
        next(model.parameters()).dtype,
    )
    try:
        return model(
            input_ids=tokens.contiguous(),
            attention_mask=attention_mask,
            position_ids=position_ids.contiguous(),
            past_key_values=cache,
            use_cache=True,
        )
    finally:
        cache._kvpress_force_attention_mask = old_force_attention_mask
        cache._kvpress_block_length = old_block_length


def llada2_prefill_context(
    model,
    input_ids: torch.Tensor,
    cache: LLaDA2KVPressCache,
    block_length: int = LLADA2_BLOCK_LENGTH,
):
    install_llada2_attention_patch(model)
    if input_ids.shape[-1] == 0:
        return
    position_ids = torch.arange(input_ids.shape[-1], device=input_ids.device).unsqueeze(0)
    llada2_forward_with_cache(model, input_ids, cache, position_ids, block_length=block_length)


def llada2_generate_answer(
    model,
    tokenizer,
    prompt_tail_ids: torch.Tensor,
    cache: LLaDA2KVPressCache,
    base_position: int,
    max_new_tokens: int,
    block_length: int = LLADA2_BLOCK_LENGTH,
    steps: int = LLADA2_STEPS,
    threshold: float = LLADA2_THRESHOLD,
) -> str:
    install_llada2_attention_patch(model)
    input_device = get_model_input_device(model)
    prompt_tail_ids = prompt_tail_ids.to(input_device)
    mask_token_id, eos_token_id, pad_token_id = get_llada2_special_token_ids(tokenizer)

    prompt_tail_length = prompt_tail_ids.shape[-1]
    total_tail_length = prompt_tail_length + max_new_tokens
    num_blocks = (total_tail_length + block_length - 1) // block_length
    total_length = max(block_length, num_blocks * block_length)

    x = torch.full(
        (prompt_tail_ids.shape[0], total_length),
        mask_token_id,
        dtype=torch.long,
        device=input_device,
    )
    x[:, :prompt_tail_length] = prompt_tail_ids

    num_transfer_tokens = _get_num_transfer_tokens(block_length, steps).to(input_device)
    for block_idx in range(num_blocks):
        block_start = block_idx * block_length
        block_end = block_start + block_length
        absolute_start = base_position + block_start
        absolute_end = base_position + block_end
        position_ids = torch.arange(absolute_start, absolute_end, device=input_device).unsqueeze(0)

        for step in range(steps):
            block_tokens = x[:, block_start:block_end]
            mask_index = block_tokens == mask_token_id
            if not mask_index.any():
                break

            output = llada2_forward_with_cache(
                model,
                block_tokens,
                cache,
                position_ids,
                replace_position=(absolute_start, absolute_end),
                block_length=block_length,
            )
            x0, transfer_index = _llada2_threshold_transfer(
                output.logits,
                mask_index,
                block_tokens,
                threshold,
                mask_token_id,
                int(num_transfer_tokens[step].item()),
            )
            if transfer_index.any():
                x[:, block_start:block_end] = torch.where(transfer_index, x0, block_tokens)

        llada2_forward_with_cache(
            model,
            x[:, block_start:block_end],
            cache,
            position_ids,
            replace_position=(absolute_start, absolute_end),
            block_length=block_length,
        )

        generated_so_far = x[0, prompt_tail_length : min(block_end, prompt_tail_length + max_new_tokens)]
        if (generated_so_far == eos_token_id).any() or (generated_so_far == pad_token_id).any():
            break

    generated = x[:, prompt_tail_length : prompt_tail_length + max_new_tokens]
    stop_positions = ((generated[0] == eos_token_id) | (generated[0] == pad_token_id)).nonzero(as_tuple=True)[0]
    if len(stop_positions) > 0:
        generated = generated[:, : stop_positions[0].item()]
    return str(tokenizer.decode(generated[0], skip_special_tokens=True))


def _get_num_transfer_tokens(block_length: int, steps: int) -> torch.Tensor:
    base = block_length // steps
    remainder = block_length % steps
    num_transfer_tokens = torch.zeros(steps, dtype=torch.int64) + base
    num_transfer_tokens[:remainder] += 1
    return num_transfer_tokens


def _llada2_threshold_transfer(
    logits: torch.Tensor,
    mask_index: torch.Tensor,
    current_tokens: torch.Tensor,
    threshold: float,
    mask_token_id: int,
    num_to_transfer: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_for_sample = logits.float()
    x0 = torch.argmax(logits_for_sample, dim=-1)
    probs = torch.softmax(logits_for_sample, dim=-1, dtype=torch.float32)
    x0_p = torch.gather(probs, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)

    candidate_mask = mask_index & (x0 != mask_token_id)
    confidence = torch.where(candidate_mask, x0_p, -torch.inf)
    transfer_index = torch.zeros_like(x0, dtype=torch.bool)
    high_confidence = confidence[0] > threshold

    if high_confidence.sum().item() >= num_to_transfer:
        transfer_index[0] = high_confidence
    else:
        _, idx = torch.topk(confidence[0], k=min(num_to_transfer, int(candidate_mask.sum().item())))
        transfer_index[0, idx] = True

    x0 = torch.where(candidate_mask, x0, current_tokens)
    transfer_index = transfer_index & mask_index
    return x0, transfer_index
