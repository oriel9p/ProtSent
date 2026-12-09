"""Tests for AMPLIFY additive-mask dtype handling."""

from __future__ import annotations

import torch

from model_utils import _prepare_amplify_inputs


def test_prepare_amplify_inputs_uses_requested_dtype() -> None:
    """AMPLIFY additive masks should match the caller-requested compute dtype."""

    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 0]])

    _, additive_mask, orig_len, pad_len = _prepare_amplify_inputs(
        input_ids,
        attention_mask,
        dtype=torch.bfloat16,
    )

    assert orig_len == 5
    assert pad_len == 3
    assert additive_mask.dtype == torch.bfloat16
    assert torch.equal(
        additive_mask[:, :4],
        torch.zeros((1, 4), dtype=torch.bfloat16),
    )
    assert torch.isinf(additive_mask[:, 4:]).all()
