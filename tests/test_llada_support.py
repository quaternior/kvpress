# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch
from torch import nn

from kvpress.llada import (
    LLaDA2KVPressCache,
    build_llada2_block_attention_mask,
    build_llada2_cached_block_attention_mask,
    ensure_llada2_rope_compat,
)
from kvpress.presses.kvzip_press import KVzipPress
from kvpress.utils import (
    apply_rotary_to_query_states,
    get_attention_modules,
    get_prerope_key_states,
    get_prerope_query_states,
)


def test_llada2_block_attention_mask_is_block_causal():
    mask = build_llada2_block_attention_mask(5, 2, torch.device("cpu"), torch.float32)

    assert mask.shape == (1, 1, 5, 5)
    assert torch.isfinite(mask[0, 0, 0, 1])
    assert torch.isneginf(mask[0, 0, 0, 2])
    assert torch.isfinite(mask[0, 0, 2, 0])
    assert torch.isfinite(mask[0, 0, 2, 3])
    assert torch.isneginf(mask[0, 0, 2, 4])
    assert torch.isfinite(mask[0, 0, 4, 0])


def test_llada2_cached_block_attention_mask_uses_absolute_positions():
    query_positions = torch.tensor([4, 5, 6, 7])
    key_positions = torch.arange(8)
    mask = build_llada2_cached_block_attention_mask(
        query_positions,
        key_positions,
        block_length=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert mask.shape == (1, 1, 4, 8)
    assert torch.isfinite(mask[0, 0, 0, 5])
    assert torch.isneginf(mask[0, 0, 0, 6])
    assert torch.isfinite(mask[0, 0, 2, 4])
    assert torch.isfinite(mask[0, 0, 2, 7])


def test_kvzip_llada2_block_scoring_mask_allows_same_block_and_masks_future_blocks():
    press = KVzipPress(llada2_block_length=2)
    attn_weights = torch.zeros(1, 1, 1, 5, 8)
    position_ids = torch.arange(4, 9).unsqueeze(0)

    press._mask_block_causal(attn_weights, position_ids, window_size=5)
    repeat_window = attn_weights[0, 0, 0, :, -5:]
    mask_value = torch.finfo(attn_weights.dtype).min

    assert repeat_window[0, 1].item() == 0.0
    assert repeat_window[0, 2].item() == mask_value
    assert repeat_window[2, 0].item() == 0.0
    assert repeat_window[2, 3].item() == 0.0
    assert repeat_window[2, 4].item() == mask_value


def test_kvzip_llada2_block_scoring_mask_bl1_matches_causal_mask():
    position_ids = torch.arange(5).unsqueeze(0)
    block_attn = torch.zeros(1, 1, 1, 5, 5)
    causal_attn = torch.zeros_like(block_attn)

    KVzipPress(llada2_block_length=1)._mask_block_causal(block_attn, position_ids, window_size=5)
    KVzipPress()._mask_causal(causal_attn, window_size=5)

    assert torch.equal(block_attn, causal_attn)


def test_llada2_rope_default_compat_is_registered():
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    ensure_llada2_rope_compat()

    assert "default" in ROPE_INIT_FUNCTIONS


def test_llada2_cache_appends_replaces_and_clones():
    cache = LLaDA2KVPressCache(num_hidden_layers=2)
    key = torch.arange(1 * 2 * 4 * 3, dtype=torch.float32).view(1, 2, 4, 3)
    value = key + 100

    cache.update(key, value, layer_idx=0)
    assert cache.get_seq_length() == 4
    assert cache.get_layer_seq_length(1) == 0

    block_key = torch.full((1, 2, 2, 3), 7.0)
    block_value = torch.full((1, 2, 2, 3), 8.0)
    cache.set_forward_context(replace_position=(4, 6))
    cache.update(block_key, block_value, layer_idx=0)
    assert cache.get_seq_length() == 6

    replacement_key = torch.full((1, 2, 2, 3), 9.0)
    replacement_value = torch.full((1, 2, 2, 3), 10.0)
    cache.update(replacement_key, replacement_value, layer_idx=0)
    assert cache.get_seq_length() == 6
    assert torch.equal(cache.layers[0].keys[:, :, -2:], replacement_key)
    assert torch.equal(cache.layers[0].values[:, :, -2:], replacement_value)

    cloned = cache.clone()
    cloned.layers[0].keys[:, :, -1:] = -1
    assert not torch.equal(cloned.layers[0].keys, cache.layers[0].keys)


def test_llada2_attention_modules_are_discovered():
    attention_a = nn.Identity()
    attention_b = nn.Identity()
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="llada2_moe"),
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(attention=attention_a),
                SimpleNamespace(attention=attention_b),
            ]
        ),
    )

    assert get_attention_modules(model) == [attention_a, attention_b]


class FakeLLaDAAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = 4
        self.num_key_value_heads = 2
        self.head_dim = 3
        self.config = SimpleNamespace(
            num_attention_heads=self.num_heads,
            num_key_value_heads=self.num_key_value_heads,
            use_qk_norm=False,
        )
        self.query_key_value = nn.Linear(5, (self.num_heads + 2 * self.num_key_value_heads) * self.head_dim)


def test_llada2_fused_qkv_query_and_key_extraction():
    module = FakeLLaDAAttention()
    hidden_states = torch.randn(2, 7, 5)

    query_states = get_prerope_query_states(module, hidden_states)
    key_states = get_prerope_key_states(module, hidden_states)

    assert query_states.shape == (2, 4, 7, 3)
    assert key_states.shape == (2, 2, 7, 3)


def test_partial_rotary_query_application_keeps_pass_through_dims():
    query_states = torch.randn(1, 2, 4, 6)
    cos = torch.ones(1, 4, 4)
    sin = torch.zeros(1, 4, 4)

    rotated = apply_rotary_to_query_states(query_states, (cos, sin))

    assert torch.equal(rotated, query_states)
