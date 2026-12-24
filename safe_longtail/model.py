"""EASE item model (Steck, 2019), truncated so it is small enough to ship and serve."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import linalg, sparse


@dataclass
class ItemModel:
    weights: sparse.csr_matrix   # history item x recommended item
    popularity: np.ndarray       # liked count in training users
    is_tail: np.ndarray

    def candidates(self, history: sparse.csr_matrix, size: int = 200, batch: int = 512):
        """Top unseen items and their scores, best first."""
        if history.shape[1] != self.weights.shape[1]:
            raise ValueError("History and model use different catalogues")
        size = min(size, history.shape[1])
        items = np.empty((history.shape[0], size), np.int32)
        scores = np.empty((history.shape[0], size), np.float32)
        for start in range(0, history.shape[0], batch):
            rows = history[start:start + batch]
            dense = np.asarray((rows @ self.weights).todense(), np.float32)
            dense[rows.nonzero()] = -np.inf
            top = np.argpartition(-dense, size - 1, axis=1)[:, :size]
            value = np.take_along_axis(dense, top, axis=1)
            order = np.argsort(-value, axis=1, kind="stable")
            items[start:start + batch] = np.take_along_axis(top, order, axis=1)
            scores[start:start + batch] = np.take_along_axis(value, order, axis=1)
        return items, scores

    def save(self, path: Path) -> None:
        w = self.weights.tocsr()
        np.savez_compressed(path, data=w.data.astype(np.float16), indices=w.indices.astype(np.uint16),
                            indptr=w.indptr, shape=w.shape, popularity=self.popularity, is_tail=self.is_tail)

    @classmethod
    def load(cls, path: Path) -> "ItemModel":
        with np.load(path) as f:
            weights = sparse.csr_matrix((f["data"].astype(np.float32), f["indices"].astype(np.int32), f["indptr"]),
                                        tuple(f["shape"]))
            return cls(weights, f["popularity"], f["is_tail"])


def tail_mask(popularity: np.ndarray, head_share: float = 0.5) -> np.ndarray:
    """The head is the smallest set of items that collects `head_share` of all likes."""
    order = np.argsort(-popularity, kind="stable")
    before = np.cumsum(popularity[order]) - popularity[order]
    tail = np.ones(len(popularity), bool)
    tail[order[before < head_share * popularity.sum()]] = False
    return tail


def fit_ease(train: sparse.csr_matrix, regularisation: float = 300.0, neighbours: int = 100) -> ItemModel:
    gram = np.asarray((train.T @ train).todense(), dtype=np.float32)
    popularity = gram.diagonal().astype(np.int32).copy()
    gram[np.diag_indices_from(gram)] += regularisation
    factor = linalg.cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
    inverse = linalg.cho_solve(factor, np.eye(len(popularity), dtype=np.float32), overwrite_b=True, check_finite=False)
    del gram, factor
    inverse /= -inverse.diagonal().copy()
    inverse[np.diag_indices_from(inverse)] = 0
    if neighbours < len(popularity):
        # Keep the strongest incoming weights of every recommended item.
        cut = np.partition(np.abs(inverse), -neighbours, axis=0)[-neighbours]
        inverse[np.abs(inverse) < cut] = 0
    return ItemModel(sparse.csr_matrix(inverse), popularity, tail_mask(popularity))
