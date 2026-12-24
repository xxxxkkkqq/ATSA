# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Adapted from TorchAO torchao/optim/adam.py::_AdamBase.step (BSD 3-Clause, see src/TORCHAO_LICENSE).
# Copyright 2026 Keqin Xie (SPDX-License-Identifier: Apache-2.0)

"""Lazily compiled single-Parameter AdamW8bit step bound once per optimizer instance."""

from __future__ import annotations

import types

import torch
from torch import Tensor
from torchao.optim import AdamW8bit
from torchao.optim.adam import single_param_adam

_CACHE_ATTRIBUTE = "_compiled_single_parameter_update"


def resume_config_with_rounding(config: dict) -> dict:
    """Restore the CPT/SFT rounding mode, which TorchAO omits from state_dict."""
    if not isinstance(config, dict):
        raise ValueError("Missing optimizer resume configuration")
    # Checkpoints predating this field used round-to-nearest.
    rounding = config.get("bf16_stochastic_round", False)
    if not isinstance(rounding, bool):
        raise ValueError("Invalid bf16_stochastic_round in checkpoint")
    return {**config, "bf16_stochastic_round": rounding}


def _cached_update(optimizer):
    compiled = optimizer.__dict__.get(_CACHE_ATTRIBUTE)
    if compiled is None:
        compiled = torch.compile(single_param_adam, fullgraph=True, dynamic=False)
        optimizer.__dict__[_CACHE_ATTRIBUTE] = compiled
    return compiled


@torch.no_grad()
def step(self, closure=None):
    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()

    with torch._dynamo.utils.disable_cache_limit():
        compiled = _cached_update(self)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Sparse gradient is not supported")
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.tensor(0.0)
                    state["exp_avg"] = self._new_buffer(p, True)
                    state["exp_avg_sq"] = self._new_buffer(p, False)
                    if group["amsgrad"]:
                        state["max_exp_avg_sq"] = self._new_buffer(p, False)
                state["step"] += 1
                if not isinstance(group["lr"], Tensor):
                    raise RuntimeError(
                        "lr was changed to a non-Tensor object; use param_groups[i]['lr'].fill_(new_lr)"
                    )
                compiled(
                    p.detach(),
                    grad,
                    state["step"],
                    state["exp_avg"],
                    state["exp_avg_sq"],
                    state.get("max_exp_avg_sq", None),
                    group["lr"],
                    group["betas"][0],
                    group["betas"][1],
                    group["weight_decay"],
                    group["eps"],
                    self.is_adamw,
                    self.bf16_stochastic_round and p.dtype is torch.bfloat16,
                )
    return loss


_HOOKED_STEP = torch.optim.Optimizer.profile_hook_step(step)


def bind_adamw8bit(optimizer: AdamW8bit) -> AdamW8bit:
    optimizer.__dict__[_CACHE_ATTRIBUTE] = None
    optimizer.__dict__["step"] = types.MethodType(_HOOKED_STEP, optimizer)
    return optimizer
