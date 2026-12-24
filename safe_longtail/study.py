"""Full experiment: tune, fit, measure trade-offs, validate the guarantee, export the app policy."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import download, liked_matrix, split_users
from .model import fit_ease
from .rerank import GRID, K, METHODS, ndcg
from .risk import certify, certify_groups, naive

GROUPS = ("Chuộng sách nổi tiếng", "Đọc đa dạng", "Chuộng sách ít phổ biến")
LIMITS = (0.005, 0.01, 0.02)
DELTA = 0.1
HELD_OUT = 20_000


def tail_share(history, tail) -> np.ndarray:
    return np.asarray(history @ tail.astype(float)).ravel() / np.maximum(history.getnnz(axis=1), 1)


def hits(hidden, items) -> np.ndarray:
    output = np.empty(items.shape, bool)
    for start in range(0, len(items), 1000):
        dense = np.asarray(hidden[start:start + 1000].todense()) > 0
        output[start:start + 1000] = np.take_along_axis(dense, items[start:start + 1000], axis=1)
    return output


def tune(train, values=(10.0, 30.0, 100.0, 300.0, 1000.0)) -> dict[float, float]:
    """Pick the EASE regularisation on users taken from the training set only."""
    split = split_users(train, 4000, seed=1)
    total = split.hidden.getnnz(axis=1)
    scores = {}
    for value in values:
        items, _ = fit_ease(split.train, value).candidates(split.history, K)
        scores[value] = float(ndcg(hits(split.hidden, items).astype(float), total).mean())
        print(f"  regularisation {value:g}: NDCG@10 {scores[value]:.4f}")
    return scores


def curves(model, split, share):
    """Loss and long-tail share for every method, strength and user."""
    items, scores = model.candidates(split.history)
    hit, total = hits(split.hidden, items), split.hidden.getnnz(axis=1)
    popularity, tail = model.popularity[items], model.is_tail[items]
    base = ndcg(hit[:, :K].astype(float), total)
    output = {}
    for name, method in METHODS.items():
        extra = {"tail_interest": share} if name == "xquad" else {}
        loss, tails, coverage = [], [], []
        for strength in GRID[name]:
            order = method(scores, popularity, tail, strength, **extra)
            loss.append(base - ndcg(np.take_along_axis(hit, order, 1).astype(float), total))
            tails.append(np.take_along_axis(tail, order, 1).mean(axis=1))
            coverage.append(len(np.unique(np.take_along_axis(items, order, 1))))
        output[name] = np.array(loss).T, np.array(tails).T, coverage
    return base, output


def simulate(loss, tails, groups, limit, size, trials=1000, seed=0) -> dict:
    """Treat all held-out users as the population, so the true mean loss of every choice is known."""
    rng = np.random.default_rng(seed)
    count = len(GROUPS)
    truth = np.array([loss[groups == g].mean(axis=0) for g in range(count)])
    tail_truth = np.array([tails[groups == g].mean(axis=0) for g in range(count)])
    weight = np.bincount(groups, minlength=count) / len(groups)
    overall = loss.mean(axis=0)
    names = ("naive_global", "certified_global", "naive_group", "certified_group")
    record = {name: [] for name in names}
    for _ in range(trials):
        sample = rng.integers(0, len(loss), size)
        x, g = loss[sample], groups[sample]
        choices = {
            "naive_global": np.full(count, naive(x, limit)),
            "certified_global": np.full(count, certify(x, limit, DELTA)),
            "naive_group": np.array([naive(x[g == i], limit) for i in range(count)]),
            "certified_group": certify_groups(x, g, limit, DELTA, count),
        }
        for name, choice in choices.items():
            true = truth[np.arange(count), choice]
            average = overall[choice[0]] if name.endswith("global") else float(weight @ true)
            record[name].append((average > limit, (true > limit).any(), true.max(),
                                 weight @ tail_truth[np.arange(count), choice]))
    return {name: dict(zip(("violates_average", "violates_a_group", "worst_group_loss", "tail_share"),
                           np.mean(record[name], axis=0).round(4).tolist())) for name in names}


def run(data_dir: Path, output: Path) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    folder = download(data_dir)
    matrix = liked_matrix(pd.read_csv(folder / "ratings.csv"))
    split = split_users(matrix, HELD_OUT)
    print("Tuning")
    tuning = tune(split.train)
    best = max(tuning, key=tuning.get)
    print("Fitting")
    model = fit_ease(split.train, best)
    cuts = np.quantile(tail_share(split.train, model.is_tail), [1 / 3, 2 / 3])
    share = tail_share(split.history, model.is_tail)
    groups = np.digitize(share, cuts)
    base, result = curves(model, split, share)
    metrics = {
        "users": matrix.shape[0], "likes": int(matrix.nnz), "books": matrix.shape[1],
        "head_books": int((~model.is_tail).sum()), "held_out": HELD_OUT, "regularisation": best,
        "tuning": tuning, "ndcg": float(base.mean()), "delta": DELTA,
        "group_cuts": cuts.tolist(), "group_sizes": np.bincount(groups, minlength=3).tolist(),
        "group_ndcg": [float(base[groups == g].mean()) for g in range(3)], "curves": {}, "simulation": {}}
    for name, (loss, tails, coverage) in result.items():
        metrics["curves"][name] = {
            "strength": GRID[name].tolist(), "loss": loss.mean(axis=0).tolist(), "tail": tails.mean(axis=0).tolist(),
            "coverage": coverage, "group_loss": [loss[groups == g].mean(axis=0).tolist() for g in range(3)],
            "group_tail": [tails[groups == g].mean(axis=0).tolist() for g in range(3)]}
    print("Checking the guarantee")
    for name in METHODS:
        loss, tails, _ = result[name]
        sizes = (1000, 3000, 10000) if name == "penalty" else (3000,)
        metrics["simulation"][name] = {str(limit): {str(n): simulate(loss, tails, groups, limit, n) for n in sizes}
                                       for limit in LIMITS}
    # One final policy: calibrate on half of the held-out users, report on the other half.
    loss, tails, _ = result["penalty"]
    half = HELD_OUT // 2
    policy = {"cuts": cuts.tolist(), "groups": GROUPS, "delta": DELTA, "limits": {}}
    for limit in LIMITS:
        columns = certify_groups(loss[:half], groups[:half], limit, DELTA, 3)
        test = np.arange(half, HELD_OUT)
        chosen = columns[groups[test]]
        policy["limits"][str(limit)] = {
            "strength": GRID["penalty"][columns].tolist(),
            "test_loss": [float(loss[half:][groups[half:] == g][:, c].mean()) for g, c in enumerate(columns)],
            "test_tail_before": float(tails[test, 0].mean()), "test_tail_after": float(tails[test, chosen].mean())}
    model.save(output / "model.npz")
    books = pd.read_csv(folder / "books.csv", usecols=["book_id", "goodreads_book_id", "authors", "title", "original_publication_year"])
    books.sort_values("book_id").to_csv(output / "books.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    (output / "policy.json").write_text(json.dumps(policy, ensure_ascii=False, indent=1) + "\n")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + "\n")
    return metrics
