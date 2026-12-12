"""Feed-forward networks; models emit logits, not already-normalized CE inputs."""
import random

import numpy as np
import torch
from torch import nn


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class MLP(nn.Module):
    def __init__(self, input_dim, hidden, phase):
        super().__init__()
        sizes = [input_dim, *hidden, 5 if phase == 1 else 1]
        blocks = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            blocks.append(nn.Linear(a, b))
            if i < len(sizes)-2:
                blocks.append(nn.ReLU())
        self.net = nn.Sequential(*blocks)
        self.phase = phase

    def forward(self, x):
        return self.net(x)

    def probabilities(self, x):
        logits = self(x)
        return logits.softmax(dim=1) if self.phase == 1 else logits[:, 0].sigmoid()
