"""goodbooks-10k: download, positive feedback matrix and user splits."""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

BASE = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
LIKED = 4  # a rating of 4 or 5 counts as a liked book
MIN_LIKED = 10


def download(folder: Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("ratings.csv", "books.csv"):
        target = folder / name
        if not target.exists():
            partial = target.with_suffix(".part")
            urllib.request.urlretrieve(BASE + name, partial)
            partial.rename(target)
    return folder


def liked_matrix(ratings: pd.DataFrame, items: int | None = None) -> sparse.csr_matrix:
    """Binary user x book matrix; books keep their id order, users with few likes are dropped."""
    missing = {"user_id", "book_id", "rating"} - set(ratings.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not ratings.rating.between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5")
    liked = ratings[ratings.rating >= LIKED].drop_duplicates(["user_id", "book_id"])
    if liked.empty or liked.book_id.min() < 1:
        raise ValueError("Need liked books with ids starting at 1")
    items = items or int(liked.book_id.max())
    users, _ = pd.factorize(liked.user_id, sort=True)
    matrix = sparse.csr_matrix((np.ones(len(liked), np.float32), (users, liked.book_id.to_numpy() - 1)),
                               shape=(users.max() + 1, items))
    return matrix[matrix.getnnz(axis=1) >= MIN_LIKED]


@dataclass
class Split:
    train: sparse.csr_matrix
    history: sparse.csr_matrix   # books shown to the model for held-out users
    hidden: sparse.csr_matrix    # liked books it must recover


def split_users(matrix: sparse.csr_matrix, held_out: int, hidden_share: float = 0.2, seed: int = 0) -> Split:
    """Held-out users never contribute to training."""
    if not 0 < held_out < matrix.shape[0]:
        raise ValueError("held_out must be between 1 and the number of users")
    rng = np.random.default_rng(seed)
    order = rng.permutation(matrix.shape[0])
    train, test = matrix[np.sort(order[held_out:])], matrix[order[:held_out]]
    coo = test.tocoo()
    shuffled = np.lexsort((rng.random(coo.nnz), coo.row))
    row, col = coo.row[shuffled], coo.col[shuffled]
    counts = np.bincount(row, minlength=held_out)
    position = np.arange(coo.nnz) - np.repeat(np.cumsum(counts) - counts, counts)
    hide = position < np.maximum(1, np.round(hidden_share * counts)).astype(int)[row]
    make = lambda mask: sparse.csr_matrix((np.ones(mask.sum(), np.float32), (row[mask], col[mask])), test.shape)
    return Split(train, make(~hide), make(hide))
