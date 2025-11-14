from __future__ import annotations
import torch
import torch.nn as nn

class MergeGate(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
        )
        self.head_score = nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid())
        self.head_theta = nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid())

    def forward(self, feat: torch.Tensor):
        h = self.backbone(feat)
        s = self.head_score(h).squeeze(-1)
        th = self.head_theta(h).squeeze(-1)
        return s, th
