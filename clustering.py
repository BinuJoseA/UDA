from __future__ import annotations
from typing import Callable, List, Optional, Tuple, Union
import random
import torch
import torch.nn.functional as F
from .utils import pairwise_dist
from .merge_gate import MergeGate

class EnhancedAdaptiveClusterer:
    def __init__(
        self,
        gamma: float,
        u1u2: Tuple[int, int],
        u3u4: Tuple[int, int],
        metric: str = "euclidean",
        merge_feature_fn: Optional[Callable] = None,
        merge_gate: Optional[MergeGate] = None,
        device: Union[str, torch.device] = "cpu",
    ):
        self.gamma = float(gamma)
        self.u1, self.u2 = u1u2
        self.u3, self.u4 = u3u4
        self.metric = metric
        self.device = torch.device(device)
        self.clusters: List[set] = []
        self.outliers: set = set()
        self.merge_feature_fn = merge_feature_fn or self._default_merge_features
        self.merge_gate = merge_gate
        self.X: Optional[torch.Tensor] = None
        self.tau: Optional[float] = None

    def initialize(self, X: torch.Tensor):
        X = X.to(self.device).contiguous()
        self.X = X
        N = X.size(0)
        D = pairwise_dist(X, X, metric=self.metric)
        self.tau = float(D.sum().item() / (N * (N - 1)))
        self.clusters = []
        self.outliers = set()

    def process_point(self, idx: int):
        assert self.X is not None and self.tau is not None
        X = self.X
        z = X[idx:idx+1]
        Dz = pairwise_dist(X, z, metric=self.metric).squeeze(1)
        mean_dz = float(Dz.mean().item())
        if mean_dz <= self.tau:
            k_z = random.randint(self.u1, self.u2)
        else:
            k_z = random.randint(self.u3, self.u4)
        order = torch.argsort(Dz)
        k_idx = order[min(k_z-1, order.numel()-1)]
        eps_z = float(Dz[k_idx].item())
        neigh = order[:k_z].tolist()
        k_count = len(neigh)
        eps_safe = max(eps_z, 1e-8)
        rho_z = k_count / eps_safe
        min_pts = self.gamma * rho_z
        I = self._intersecting_clusters(neigh)
        if k_count >= min_pts:
            if len(I) == 0:
                self.clusters.append({idx})
            elif len(I) == 1:
                (ci,) = I
                self.clusters[ci].add(idx)
            else:
                merges = []
                for a_i in range(len(I)):
                    for b_i in range(a_i+1, len(I)):
                        A, B = I[a_i], I[b_i]
                        feat = self.merge_feature_fn(self._cluster_indices(A), self._cluster_indices(B), idx)
                        if self.merge_gate is not None:
                            s, th = self.merge_gate(feat)
                            if float(s.item()) >= float(th.item()):
                                merges.append((A, B))
                self._apply_merges(merges)
                best_c = self._best_overlap_cluster(neigh)
                if best_c is None:
                    self.clusters.append({idx})
                else:
                    self.clusters[best_c].add(idx)
        else:
            I = self._intersecting_clusters(neigh)
            if len(I) == 0:
                self.outliers.add(idx)
            else:
                nearest = int(order[0].item())
                best_c = self._cluster_of_point(nearest)
                if best_c is None:
                    self.outliers.add(idx)
                else:
                    self.clusters[best_c].add(idx)

    def recheck_outliers(self):
        if not self.outliers:
            return
        recheck = list(self.outliers)
        self.outliers.clear()
        for idx in recheck:
            self.process_point(idx)

    def _cluster_indices(self, c_idx: int):
        return list(self.clusters[c_idx])

    def _cluster_of_point(self, idx: int):
        for ci, C in enumerate(self.clusters):
            if idx in C:
                return ci
        return None

    def _intersecting_clusters(self, neigh):
        I = []
        set_neigh = set(neigh)
        for ci, C in enumerate(self.clusters):
            if set_neigh.intersection(C):
                I.append(ci)
        return I

    def _best_overlap_cluster(self, neigh):
        set_neigh = set(neigh)
        best, best_sz = None, -1
        for ci, C in enumerate(self.clusters):
            ov = len(set_neigh.intersection(C))
            if ov > best_sz:
                best, best_sz = ci, ov
        return best

    def _apply_merges(self, merges):
        parent = list(range(len(self.clusters)))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
        for a, b in merges:
            if 0 <= a < len(self.clusters) and 0 <= b < len(self.clusters):
                union(a, b)
        new_map = {}
        for i, C in enumerate(self.clusters):
            ri = find(i)
            if ri not in new_map:
                new_map[ri] = set()
            new_map[ri].update(C)
        self.clusters = list(new_map.values())

    def _default_merge_features(self, A, B, z_idx: int) -> torch.Tensor:
        assert self.X is not None
        X = self.X
        A = torch.tensor(A, device=X.device, dtype=torch.long)
        B = torch.tensor(B, device=X.device, dtype=torch.long)
        z = torch.tensor([z_idx], device=X.device, dtype=torch.long)
        XA = X[A]; XB = X[B]; xz = X[z]
        ca = XA.mean(dim=0, keepdim=True)
        cb = XB.mean(dim=0, keepdim=True)
        d_ab = pairwise_dist(ca, cb, self.metric).squeeze()
        d_az = pairwise_dist(ca, xz, self.metric).squeeze()
        d_bz = pairwise_dist(cb, xz, self.metric).squeeze()
        den_a = pairwise_dist(XA, XA, self.metric).mean()
        den_b = pairwise_dist(XB, XB, self.metric).mean()
        cos = 1.0 - pairwise_dist(F.normalize(ca, dim=1), F.normalize(cb, dim=1), "cosine")
        cos = cos.squeeze()
        feat = torch.stack([
            d_ab, d_az, d_bz,
            torch.tensor(float(XA.size(0)), device=X.device),
            torch.tensor(float(XB.size(0)), device=X.device),
            den_a, den_b, cos
        ], dim=0).float().unsqueeze(0)
        return feat
