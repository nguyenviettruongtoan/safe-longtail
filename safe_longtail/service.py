"""Turn a list of liked books into the original list, the adjusted list and an explanation."""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .model import ItemModel
from .rerank import K, penalty

ARTIFACTS = Path(__file__).parents[1] / "artifacts"


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold()).replace("đ", "d")
    return "".join(c for c in text if not unicodedata.combining(c))


class Recommender:
    def __init__(self, folder: Path = ARTIFACTS):
        self.model = ItemModel.load(folder / "model.npz")
        self.policy = json.loads((folder / "policy.json").read_text())
        self.books = pd.read_csv(folder / "books.csv.gz").sort_values("book_id").reset_index(drop=True)
        if len(self.books) != len(self.model.popularity):
            raise ValueError("Book list and model do not match")
        self.search_text = [fold(f"{b.title} {b.authors}") for b in self.books.itertuples()]

    def book(self, index: int) -> dict:
        row = self.books.iloc[index]
        year = row.original_publication_year
        return {"id": int(index) + 1, "title": row.title, "authors": row.authors,
                "year": None if pd.isna(year) else int(year), "goodreads": int(row.goodreads_book_id),
                "likes": int(self.model.popularity[index]), "tail": bool(self.model.is_tail[index])}

    def search(self, query: str, limit: int = 12) -> list[dict]:
        words = fold(query).split()
        if not words:
            return []
        found = [i for i, text in enumerate(self.search_text) if all(word in text for word in words)]
        return [self.book(i) for i in found[:limit]]

    def recommend(self, liked: list[int], limit: str) -> dict:
        if limit not in self.policy["limits"]:
            raise ValueError(f"limit must be one of {list(self.policy['limits'])}")
        index = sorted({int(b) - 1 for b in liked})
        if not 3 <= len(index) <= 200:
            raise ValueError("Choose between 3 and 200 books")
        if index[0] < 0 or index[-1] >= len(self.books):
            raise ValueError("Unknown book id")
        history = sparse.csr_matrix((np.ones(len(index), np.float32), ([0] * len(index), index)), (1, len(self.books)))
        items, scores = self.model.candidates(history)
        share = float(self.model.is_tail[index].mean())
        group = int(np.digitize(share, self.policy["cuts"]))
        strength = self.policy["limits"][limit]["strength"][group]
        order = penalty(scores, self.model.popularity[items], self.model.is_tail[items], strength)[0]
        original, adjusted = items[0, :K], items[0, order]
        weights = self.model.weights[index].tocsc()

        def describe(item, previous):
            effect = np.asarray(weights[:, item].todense()).ravel()
            reasons = [self.books.title[index[i]] for i in np.argsort(-effect)[:2] if effect[i] > 0]
            return {**self.book(item), "because": reasons, "new": bool(item not in previous)}

        return {"group": self.policy["groups"][group], "history_tail_share": share, "strength": strength,
                "original": [describe(i, original) for i in original],
                "adjusted": [describe(i, original) for i in adjusted],
                "tail_before": int(self.model.is_tail[original].sum()), "tail_after": int(self.model.is_tail[adjusted].sum())}
