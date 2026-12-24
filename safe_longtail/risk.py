"""Choose how hard to push the long tail while limiting the average quality loss.

For each strength we test H0: mean loss >= limit with the betting martingale of
Waudby-Smith & Ramdas (2024), which is valid for any bounded distribution and any sample size.
Strengths are tested in increasing order and testing stops at the first failure (Learn then Test),
so with probability at least 1 - delta the chosen strength respects the limit.
"""
from __future__ import annotations

import numpy as np


def betting_p_value(loss: np.ndarray, limit: float) -> float:
    """p-value for H0: E[loss] >= limit, loss in [-1, 1]. Order of `loss` must be random."""
    loss = np.asarray(loss, float)
    if loss.ndim != 1 or len(loss) < 2 or not np.isfinite(loss).all():
        raise ValueError("Need at least two finite losses")
    if (np.abs(loss) > 1 + 1e-9).any():
        raise ValueError("Losses must lie in [-1, 1]")
    if not -1 < limit < 1:
        raise ValueError("limit must be between -1 and 1")
    x, m = (loss + 1) / 2, (limit + 1) / 2
    n = np.arange(1, len(x) + 1)
    # Bets use only earlier observations, which makes the wealth a supermartingale under H0.
    mean = np.concatenate([[m], (m + np.cumsum(x)) / (n + 1)])[:-1]
    variance = np.concatenate([[0.25], (0.25 + np.cumsum((x - (m + np.cumsum(x)) / (n + 1)) ** 2)) / (n + 1)])[:-1]
    bet = np.clip((m - mean) / (variance + (m - mean) ** 2), 0, 0.5 / (1 - m))
    wealth = np.cumsum(np.log1p(bet * (m - x)))
    return float(min(1.0, np.exp(-max(wealth.max(), 0.0))))


def certify(losses: np.ndarray, limit: float, delta: float) -> int:
    """`losses` is users x strengths, column 0 = unchanged list. Returns the chosen column."""
    if not 0 < delta < 1 or limit <= 0:
        raise ValueError("Need 0 < delta < 1 and limit > 0")
    chosen = 0  # the unchanged list has zero loss, so it is always safe
    for column in range(1, losses.shape[1]):
        if betting_p_value(losses[:, column], limit) > delta:
            break
        chosen = column
    return chosen


def naive(losses: np.ndarray, limit: float) -> int:
    """Common practice: largest strength whose validation average is below the limit."""
    ok = np.flatnonzero(losses.mean(axis=0) <= limit)
    return int(ok.max()) if len(ok) else 0


def certify_groups(losses: np.ndarray, groups: np.ndarray, limit: float, delta: float, count: int) -> np.ndarray:
    """One strength per user group; all limits hold together with probability 1 - delta."""
    return np.array([certify(losses[groups == g], limit, delta / count) if (groups == g).sum() > 1 else 0
                     for g in range(count)])
