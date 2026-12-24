"""Three ways to move long-tail books up. strength = 0 always returns the original list."""
from __future__ import annotations

import numpy as np

K = 10


def scale(scores: np.ndarray) -> np.ndarray:
    """Per-user min-max scaling so that one strength means the same for everybody."""
    low, high = scores[:, -1:], scores[:, :1]
    return (scores - low) / np.maximum(high - low, 1e-9)


def _top(values: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-values, axis=1, kind="stable")[:, :k]


def penalty(scores, popularity, tail, strength, k=K):
    """Subtract a penalty that grows with log popularity."""
    log = np.log1p(popularity.astype(float))
    span = np.ptp(log, axis=1, keepdims=True)
    return _top(scale(scores) - strength * (log - log.min(axis=1, keepdims=True)) / np.maximum(span, 1e-9), k)


def slots(scores, popularity, tail, strength, k=K):
    """Guarantee a number of long-tail books, replacing the weakest popular ones."""
    wanted = int(round(strength * k))
    rank = np.arange(scores.shape[1])
    tail_rank = np.cumsum(tail, axis=1)
    chosen_tail = tail & (tail_rank <= np.maximum(wanted, tail[:, :k].sum(axis=1, keepdims=True)))
    need = chosen_tail.sum(axis=1, keepdims=True)
    head_rank = np.cumsum(~tail, axis=1)
    chosen = chosen_tail | (~tail & (head_rank <= k - need))
    # Short lists are completed in the original order.
    return np.argsort(np.where(chosen, rank, rank + len(rank)), axis=1, kind="stable")[:, :k]


def xquad(scores, popularity, tail, strength, k=K, tail_interest=None):
    """Greedy xQuAD with head/tail as aspects (Abdollahpouri et al., 2019)."""
    interest = np.full(len(scores), 0.5) if tail_interest is None else np.asarray(tail_interest, float)
    relevance = scale(scores)
    available = np.ones(scores.shape, bool)
    has_head, has_tail = np.zeros((2, len(scores)), int)
    output = np.empty((len(scores), k), np.int64)
    everyone = np.arange(len(scores))
    for step in range(k):
        share_tail = has_tail / max(step, 1)
        share_head = has_head / max(step, 1)
        bonus = np.where(tail, (interest * (1 - share_tail))[:, None], ((1 - interest) * (1 - share_head))[:, None])
        value = np.where(available, (1 - strength) * relevance + strength * bonus, -np.inf)
        pick = value.argmax(axis=1)
        output[:, step] = pick
        available[everyone, pick] = False
        picked = tail[everyone, pick]
        has_tail += picked
        has_head += ~picked
    return output


METHODS = {"penalty": penalty, "slots": slots, "xquad": xquad}
GRID = {
    "penalty": np.round(np.arange(0, 1.21, 0.05), 2),
    "slots": np.round(np.arange(0, 1.01, 0.1), 1),
    "xquad": np.round(np.arange(0, 0.96, 0.05), 2),
}


def ndcg(relevant: np.ndarray, total: np.ndarray) -> np.ndarray:
    """`relevant` is a users x k hit matrix; `total` is the number of hidden books per user."""
    discount = 1 / np.log2(np.arange(relevant.shape[1]) + 2)
    ideal = np.cumsum(discount)[np.minimum(total, relevant.shape[1]).astype(int) - 1]
    return relevant @ discount / ideal
