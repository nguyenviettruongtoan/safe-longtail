import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from safe_longtail.data import liked_matrix, split_users
from safe_longtail.model import ItemModel, fit_ease, tail_mask
from safe_longtail.rerank import METHODS, ndcg, slots
from safe_longtail.risk import betting_p_value, certify, certify_groups, naive


@pytest.fixture(scope="module")
def matrix():
    rng = np.random.default_rng(0)
    likes = rng.random((400, 60)) < np.linspace(0.7, 0.1, 60)
    return sparse.csr_matrix(likes.astype(np.float32))


def test_liked_matrix_filters_and_validates():
    rows = [(1, b, 5) for b in range(1, 12)] + [(2, b, 3) for b in range(1, 12)] + [(3, 1, 4)]
    ratings = pd.DataFrame(rows, columns=["user_id", "book_id", "rating"])
    assert liked_matrix(ratings).toarray().tolist() == [[1.0] * 11]
    with pytest.raises(ValueError):
        liked_matrix(ratings.assign(rating=9))
    with pytest.raises(ValueError):
        liked_matrix(ratings.drop(columns="book_id"))


def test_split_is_disjoint_and_complete(matrix):
    split = split_users(matrix, 100)
    assert split.train.shape[0] == 300
    assert split.history.multiply(split.hidden).nnz == 0
    assert split.hidden.getnnz(axis=1).min() >= 1
    assert split.train.nnz + split.history.nnz + split.hidden.nnz == matrix.nnz


def test_ease_matches_closed_form(matrix):
    model = fit_ease(matrix, 10.0, neighbours=60)
    x = matrix.toarray().astype(float)
    p = np.linalg.inv(x.T @ x + 10 * np.eye(60))
    expected = -p / np.diag(p)
    np.fill_diagonal(expected, 0)
    np.testing.assert_allclose(model.weights.toarray(), expected, atol=1e-4)


def test_candidates_exclude_history_and_are_sorted(matrix, tmp_path):
    model = fit_ease(matrix, 10.0, neighbours=20)
    items, scores = model.candidates(matrix[:30], 8)
    assert not np.take_along_axis(matrix[:30].toarray(), items, axis=1).any()
    assert (np.diff(scores, axis=1) <= 0).all()
    model.save(tmp_path / "m.npz")
    loaded = ItemModel.load(tmp_path / "m.npz")
    np.testing.assert_allclose(loaded.weights.toarray(), model.weights.toarray(), atol=1e-3)


def test_tail_mask():
    assert tail_mask(np.array([10, 1, 5, 4])).tolist() == [False, True, True, True]


@pytest.mark.parametrize("name", METHODS)
def test_rerankers_keep_original_at_zero_and_never_repeat(name):
    rng = np.random.default_rng(1)
    scores = -np.sort(-rng.random((50, 40)), axis=1)
    popularity = rng.integers(1, 1000, (50, 40))
    tail = popularity < 400
    assert (METHODS[name](scores, popularity, tail, 0.0) == np.arange(10)).all()
    strong = METHODS[name](scores, popularity, tail, 0.9)
    assert all(len(set(row)) == 10 for row in strong)
    assert np.take_along_axis(tail, strong, 1).mean() > tail[:, :10].mean()


def test_slots_example_and_shortage():
    scores = np.array([[5.0, 4, 3, 2, 1]])
    popularity = np.ones((1, 5))
    tail = np.array([[False, False, False, True, False]])
    assert slots(scores, popularity, tail, 0.5, k=2).tolist() == [[0, 3]]
    assert slots(scores, popularity, tail & False, 1.0, k=2).tolist() == [[0, 1]]


def test_ndcg_hand_example():
    value = ndcg(np.array([[0.0, 1.0]]), np.array([1]))
    assert value[0] == pytest.approx(1 / np.log2(3))


def test_betting_test_controls_false_alarms_at_the_boundary():
    rng = np.random.default_rng(2)
    # True mean is exactly the limit, so rejecting is an error.
    draws = rng.choice([-0.2, 0.3], p=[0.58, 0.42], size=(1500, 400))
    rate = np.mean([betting_p_value(row, 0.01) <= 0.1 for row in draws])
    assert rate <= 0.1 + 3 * np.sqrt(0.09 / 1500)


def test_betting_test_has_power_and_checks_input():
    assert betting_p_value(np.zeros(5000), 0.01) < 0.01
    assert betting_p_value(np.full(5000, 0.05), 0.01) == 1
    for bad in ([0.1], [2.0, 0.0], [np.nan, 0.0]):
        with pytest.raises(ValueError):
            betting_p_value(np.array(bad), 0.01)


def test_certify_stops_at_first_failure_and_groups_are_independent():
    losses = np.column_stack([np.zeros(4000), np.zeros(4000), np.full(4000, 0.05), np.zeros(4000)])
    assert certify(losses, 0.01, 0.1) == 1
    assert naive(losses, 0.01) == 3
    groups = np.repeat([0, 1], 2000)
    losses[:2000, 1] = 0.05
    assert certify_groups(losses, groups, 0.01, 0.1, 3).tolist() == [0, 1, 0]
