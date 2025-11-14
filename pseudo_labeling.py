from __future__ import annotations
from typing import Iterable, List, Optional, Union, Dict
import torch
import torch.nn.functional as F
from .utils import pairwise_dist

class PseudoLabeler:
    def __init__(self, metric: str = "euclidean", device: Union[str, torch.device] = "cpu"):
        self.metric = metric
        self.device = torch.device(device)

    def compute_threshold_tau_c(self, mu_c: torch.Tensor, mu_s_all: torch.Tensor, alpha: float) -> float:
        D = pairwise_dist(mu_c, mu_s_all, self.metric).squeeze(0)
        tau = alpha * (1.0 / (1.0 + float(D.min().item())))
        return float(tau)

    def compute_confidence_gamma_c(self, mu_c: torch.Tensor, mu_s_star: torch.Tensor) -> float:
        D = pairwise_dist(mu_c, mu_s_star, self.metric).squeeze()
        gamma = 1.0 / (1.0 + float(D.item()))
        return float(gamma)

    def reliability_score(self, mu_c: torch.Tensor, mu_s_star: torch.Tensor, C_size: int, mu_s_all: torch.Tensor) -> float:
        cos = F.cosine_similarity(F.normalize(mu_c, dim=1), F.normalize(mu_s_star, dim=1)).item()
        Dsum = pairwise_dist(mu_c, mu_s_all, self.metric).sum().item()
        Dsum = max(Dsum, 1e-6)
        return float(cos * C_size / Dsum)

    def run(self, Fs: torch.Tensor, Ys: torch.Tensor, Ft: torch.Tensor, clusters: List[Iterable[int]], alpha: float = 1.0, refine_iters: int = 2) -> Dict[str, object]:
        device = Fs.device
        S = int(Ys.max().item()) + 1
        mu_s = torch.stack([Fs[Ys == s].mean(dim=0) for s in range(S)], dim=0).to(device)
        mu_c_list = []
        for C in clusters:
            C_idx = torch.tensor(list(C), device=device, dtype=torch.long)
            mu_c_list.append(Ft[C_idx].mean(dim=0))
        mu_c = torch.stack(mu_c_list, dim=0)
        D_cs = pairwise_dist(mu_c, mu_s, self.metric)
        Lc = D_cs.argmin(dim=1)
        cluster_valid = []
        tau_c = []
        gamma_c = []
        for c in range(mu_c.size(0)):
            mu_c1 = mu_c[c : c+1]
            s_star = int(Lc[c].item())
            mu_s_star = mu_s[s_star : s_star+1]
            tau = self.compute_threshold_tau_c(mu_c1, mu_s, alpha)
            gam = self.compute_confidence_gamma_c(mu_c1, mu_s_star)
            tau_c.append(tau); gamma_c.append(gam)
            cluster_valid.append(gam >= tau)
        Nt = Ft.size(0)
        pseudo_labels = torch.full((Nt,), -1, dtype=torch.long, device=device)
        soft_probs: List[Optional[torch.Tensor]] = [None for _ in range(Nt)]
        reliability = torch.zeros(Nt, dtype=torch.float, device=device)
        index2cluster = {}
        for c, C in enumerate(clusters):
            for idx in C:
                index2cluster[int(idx)] = c
        for idx in range(Nt):
            c = index2cluster.get(idx, None)
            if c is None or not cluster_valid[c]:
                continue
            mu_c1 = mu_c[c : c+1]
            D = pairwise_dist(mu_c1, mu_s, self.metric).squeeze(0)
            probs = torch.softmax(-D, dim=0)
            soft_probs[idx] = probs
            pseudo_labels[idx] = probs.argmax()
        for _ in range(refine_iters):
            new_mu_c = []
            for c, C in enumerate(clusters):
                C_idx = torch.tensor(list(C), device=device, dtype=torch.long)
                new_mu_c.append(Ft[C_idx].mean(dim=0))
            mu_c = torch.stack(new_mu_c, dim=0)
        for idx in range(Nt):
            c = index2cluster.get(idx, None)
            if c is None or pseudo_labels[idx] < 0:
                continue
            C_size = len(list(clusters[c]))
            s_star = int(pseudo_labels[idx].item())
            mu_c1 = mu_c[c : c+1]
            mu_s_star = mu_s[s_star : s_star+1]
            reliability[idx] = self.reliability_score(mu_c1, mu_s_star, C_size, mu_s)
        return dict(
            pseudo_labels=pseudo_labels,
            soft_probs=soft_probs,
            cluster_labels=[int(l.item()) for l in Lc],
            cluster_valid_mask=cluster_valid,
            tau_c=tau_c,
            gamma_c=gamma_c,
            reliability=reliability,
        )
