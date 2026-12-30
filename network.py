# SPDX-License-Identifier: MIT
"""The two frozen Expert CNNs and their shared scoring function, in PyTorch."""

from pathlib import Path

import torch
from torch import nn


def layer(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
    )


class Block(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.mix = layer(48, 48)
        self.finish = layer(48, 48)
        self.context = nn.Linear(48, 48) if context else None

    def forward(self, x):
        y = self.finish(torch.relu(self.mix(x)))
        if self.context is not None:
            y = y + self.context(x.mean((2, 3)))[:, :, None, None]
        return torch.relu(x + y)


class Board(nn.Module):
    def __init__(self):
        super().__init__()
        self.enter = layer(32, 48)
        self.blocks = nn.ModuleList(Block(i in (1, 3)) for i in range(5))
        self.read = nn.Conv2d(48, 11, 1)

    def forward(self, x):
        h = torch.relu(self.enter(x))
        for block in self.blocks:
            h = block(h)
        return self.read(h)


class Network(nn.Module):
    """Pass float32 features [batch, 32, 16, 30] with training-time rounding."""

    def __init__(self):
        super().__init__()
        self.joint = Board()
        self.teacher = Board()

    def forward(self, features):
        joint = self.joint(features)
        # Only channel 0 received direct supervision in the preference-only fit.
        preference = self.teacher(features)[:, 0]
        wide = features[:, 25]
        prior = 6 * wide - 1.25 * torch.relu(features[:, 24] - 0.32)
        value = 0.55 * (1 - features[:, 17]) + 0.075 * wide + 0.04 * joint[:, 1]
        mean = 0.5 * ((joint[:, 0] + prior) + (preference + prior))
        scores = mean + 16 * value
        eligible = features[:, 23] > 0.5
        return scores, eligible, joint, preference


def load(path=Path(__file__).with_name("model.safetensors")):
    """Load all tensors strictly, including frozen batch-normalization statistics."""
    from safetensors.torch import load_file

    model = Network()
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return model.eval()
