"""The two-tower model as one export-friendly graph: user history in, top-K movies out.

``TwoTower`` scores users in two steps (user tower, then a dot product with every movie vector)
and uses ``nn.EmbeddingBag`` with per-sample weights, which ONNX exports as a loop. This graph
does the same arithmetic with a gather and a weighted sum over a fixed-length history, then scores
all movies with one matrix product and keeps the top K, so TensorRT sees a gather, a few small
GEMMs, one large GEMM and a TopK.

Inputs, for a batch of B users and the model's history length H:

* ``items``: int32 (B, H), the model's local movie index, 0 where the slot is empty.
* ``stars``: float32 (B, H), the rating, 0 where the slot is empty (real ratings are >= 0.5).

Outputs: ``scores`` float32 (B, K) in descending order and ``ids`` int32 (B, K), local indexes
(``TwoTower.items[ids]`` gives the global ``item_idx``). Movies the user already rated are not
removed here; the caller drops them, as ``Retriever.recommend`` does on the CPU path.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from moviematch.retrieval.base import UserHistories
from moviematch.retrieval.two_tower import NEUTRAL, TwoTower

INPUTS = ("items", "stars")
OUTPUTS = ("scores", "ids")


class RetrievalGraph(nn.Module):
    def __init__(self, model: TwoTower, k: int = 500) -> None:
        super().__init__()
        net = model.net
        dim = model.dim
        self.k = min(k, len(model.items))
        self.history_weight = nn.Parameter(net.history_emb.weight.detach().cpu().clone())
        self.user = _copy(net.user)
        vectors = torch.from_numpy(model.item_vectors)
        # (dim, n_items) so the big product is a plain (B, dim) x (dim, n_items) MatMul.
        self.item_matrix = nn.Parameter(vectors[:, :dim].T.contiguous().clone())
        self.item_bias = nn.Parameter(vectors[:, dim].clone())

    def user_vectors(self, items: torch.Tensor, stars: torch.Tensor) -> torch.Tensor:
        dtype = self.history_weight.dtype
        mask = stars > 0
        centered = torch.where(mask, stars - NEUTRAL, torch.zeros_like(stars))
        emb = self.history_weight[items]  # (B, H, dim); int32 indexes export as int32
        parts = []
        for weight in (centered.clamp(min=0), (-centered).clamp(min=0)):
            weight = weight / weight.sum(dim=1, keepdim=True).clamp(min=1e-6)
            parts.append((emb * weight.to(dtype).unsqueeze(-1)).sum(dim=1))
        length = mask.sum(dim=1, keepdim=True).to(torch.float32)
        parts.append((torch.log1p(length) / 4).to(dtype))
        return F.normalize(self.user(torch.cat(parts, dim=1)), dim=1)

    def forward(
        self, items: torch.Tensor, stars: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.user_vectors(items, stars)
        scores = u @ self.item_matrix + self.item_bias
        top, ids = torch.topk(scores.float(), self.k, dim=1)
        return top, ids.to(torch.int32)


def _copy(module: nn.Module) -> nn.Module:
    import copy

    return copy.deepcopy(module).cpu()


def encode(model: TwoTower, histories: UserHistories) -> tuple[np.ndarray, np.ndarray]:
    """The graph's inputs for ``histories``: each user's last ``model.history`` ratings."""
    items, stars, mask = model._window(
        histories.indptr[1:],
        histories.indptr[:-1],
        model.local[histories.items],
        histories.ratings,
    )
    m = mask.numpy()
    return (
        np.where(m, items.numpy(), 0).astype(np.int32),
        np.where(m, stars.numpy(), 0.0).astype(np.float32),
    )


def known(model: TwoTower, histories: UserHistories) -> np.ndarray:
    """True for users with at least one movie the model knows (others get no scores)."""
    rows = np.repeat(np.arange(len(histories)), histories.sizes())
    counts = np.bincount(rows, weights=model.local[histories.items] >= 0, minlength=len(histories))
    return counts > 0
