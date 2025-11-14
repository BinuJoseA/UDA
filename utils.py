from __future__ import annotations
import torch
import torch.nn.functional as F

def pairwise_dist(x: torch.Tensor, y: torch.Tensor, metric: str = "euclidean") -> torch.Tensor:
    if metric == "euclidean":
        x2 = (x**2).sum(dim=1, keepdim=True)
        y2 = (y**2).sum(dim=1, keepdim=True).T
        return ((x2 + y2 - 2 * x @ y.T).clamp_min_(0.0)).sqrt_()
    elif metric == "cosine":
        x_ = F.normalize(x, dim=1)
        y_ = F.normalize(y, dim=1)
        return 1.0 - x_ @ y_.T
    else:
        raise ValueError(f"Unknown metric: {metric}")

def torch_kmeans(x: torch.Tensor, k: int, iters: int = 50, seed: int = 0):
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    N, d = x.shape
    perm = torch.randperm(N, generator=g, device=x.device)
    c = x[perm[:k]].clone()
    labels = torch.zeros(N, dtype=torch.long, device=x.device)
    for _ in range(iters):
        D = pairwise_dist(x, c)
        labels = D.argmin(dim=1)
        new_c = torch.zeros_like(c)
        for j in range(k):
            mask = labels.eq(j)
            if mask.any():
                new_c[j] = x[mask].mean(dim=0)
            else:
                new_c[j] = x[torch.randint(0, N, (1,), device=x.device)]
        if torch.allclose(new_c, c):
            break
        c = new_c
    return labels, c
