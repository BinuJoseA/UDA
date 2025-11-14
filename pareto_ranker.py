from __future__ import annotations
from typing import List, Dict, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import torch_kmeans

class ParetoRankNet(nn.Module):
    def __init__(self, M: int, K: int, hidden: List[int] = [128, 64], bottleneck: int = 32, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = M
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(inplace=True)]
            if dropout > 0.0:
                layers += [nn.Dropout(dropout)]
            in_dim = h
        layers += [nn.Linear(in_dim, bottleneck), nn.ReLU(inplace=True)]
        self.trunk = nn.Sequential(*layers)
        self.cls_head = nn.Linear(bottleneck, K)
        self.score_head = nn.Linear(bottleneck, 1)

    def forward(self, x: torch.Tensor):
        z = self.trunk(x)
        logits = self.cls_head(z)
        score = self.score_head(z).squeeze(-1)
        return logits, score

class DeepParetoRanker:
    def __init__(
        self,
        M: int,
        K: int,
        device: Union[str, torch.device] = "cpu",
        hidden: List[int] = [128, 64],
        bottleneck: int = 32,
        dropout: float = 0.0,
    ):
        self.device = torch.device(device)
        self.model = ParetoRankNet(M, K, hidden=hidden, bottleneck=bottleneck, dropout=dropout).to(self.device)
        self.K = K

    def fit(self, X_np: np.ndarray, epochs: int = 50, lr: float = 1e-3, beta0: float = 1.0, beta_decay: float = 0.01, update_positions: bool = True, seed: int = 0) -> Dict[str, torch.Tensor]:
        X = torch.from_numpy(X_np).float().to(self.device)
        N, M = X.shape
        X_emb = nn.Parameter(X.clone()) if update_positions else None
        opt = torch.optim.Adam(([p for p in self.model.parameters()] + ([X_emb] if X_emb is not None else [])), lr=lr)
        ce = torch.nn.CrossEntropyLoss()
        beta = beta0
        for ep in range(epochs):
            Xk = X_emb if X_emb is not None else X
            labels, _ = torch_kmeans(Xk.detach(), self.K, iters=30, seed=seed + ep)
            logits, score = self.model(Xk)
            loss_cls = ce(logits, labels)
            loss_embed = torch.tensor(0.0, device=self.device)
            if X_emb is not None:
                loss_embed = F.mse_loss(X_emb, X)
            w_pos = beta; w_net = 1.0 - beta
            loss = (w_net * loss_cls) + (w_pos * loss_embed)
            opt.zero_grad(); loss.backward(); opt.step()
            beta = beta * (1.0 - beta_decay)
        with torch.no_grad():
            Xk = X_emb if X_emb is not None else X
            logits, score = self.model(Xk)
            fronts_lab, _ = torch_kmeans(score.unsqueeze(1), self.K, iters=30, seed=seed + 999)
            means = []
            for j in range(self.K):
                mask = fronts_lab == j
                means.append(score[mask].mean().item() if mask.any() else -1e9)
            order = torch.argsort(torch.tensor(means, device=self.device), descending=True)
            raw2rank = {int(order[i].item()): i + 1 for i in range(self.K)}
            pareto_rank = torch.tensor([raw2rank[int(j.item())] for j in fronts_lab], device=self.device)
        return dict(score=score.detach(), logits=logits.detach(), pareto_rank=pareto_rank.detach())
