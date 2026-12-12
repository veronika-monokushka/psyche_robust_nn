"""Exact scalar forms from Sivak Table 2.1 / practice, not normalized substitutes."""
import math

import numpy as np
import torch
from torch.nn import functional as F


def class_weights(y, phase):
    k = 5 if phase == 1 else 2
    counts = np.bincount(np.asarray(y, dtype=int), minlength=k)
    if not counts.any():
        raise ValueError("Training set is empty")
    # Missing training classes have no examples and do not receive infinite weights.
    present = counts > 0
    weights = np.zeros(k, dtype=np.float32)
    weights[present] = len(y)/(present.sum()*counts[present])
    return weights


def residual_loss(r, name, beta=None):
    if name == "log_cosh":
        return torch.logaddexp(r, -r)-math.log(2)
    if beta is None or beta <= 0:
        raise ValueError(f"Positive beta required for {name}")
    z = r/beta
    if name == "andrews":
        # Sivak Table 2.1: beta*(1-cos(r/beta)), capped at 2*beta.
        clipped = z.clamp(-math.pi, math.pi)
        return 2*beta*torch.sin(clipped/2).square()
    if name == "charbonnier":
        return torch.sqrt(1+z.square())
    if name == "cauchy":
        return torch.log1p(0.5*z.square())
    if name == "welsch":
        return -torch.expm1(-0.5*z.square())
    raise ValueError(f"Unknown residual loss {name}")


def loss_value(logits, targets, weights, phase, name, beta=None):
    y = targets.long()
    if name == "ce":
        if phase == 1:
            per_sample = F.cross_entropy(logits, y, reduction="none")
        else:
            per_sample = F.binary_cross_entropy_with_logits(logits[:, 0], y.to(logits.dtype), reduction="none")
    else:
        if phase == 1:
            p = logits.softmax(dim=1)
            r = p-F.one_hot(y, num_classes=5).to(p.dtype)
            per_sample = residual_loss(r, name, beta).sum(dim=1)
        else:
            r = logits[:, 0].sigmoid()-y.to(logits.dtype)
            per_sample = residual_loss(r, name, beta)
    # Deliberately mean by B, not sum of weights (PyTorch weighted CE mean differs).
    return (weights[y]*per_sample).mean()
