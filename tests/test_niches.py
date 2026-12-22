import numpy as np
import pandas as pd

from mini_imdb.recommend.niches import load_niches, niche_bonus
from scripts.build_niches import _graph, consensus, mutual_knn, second_pass, split


def blobs(sizes, seed=0):
    """Unit vectors in well separated directions."""
    rng = np.random.default_rng(seed)
    X = np.vstack([np.eye(8)[c] + rng.normal(0, 0.05, (n, 8)) for c, n in enumerate(sizes)])
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


def similarity(X):
    return lambda rows: X @ X[rows].T


def test_mutual_knn_drops_one_sided_and_weak_edges():
    # 0 and 1 are close; 2 has 1 as its nearest neighbour, but 1 prefers 0
    X = np.array([[1, 0], [0.99, 0.14], [0.8, 0.6]], np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    nb, _, _, edges, weights = mutual_knn(similarity(X), 3, k=1, floor_q=0)
    assert nb[:, 0].tolist() == [1, 0, 1]
    assert edges.tolist() == [[0, 1]] and len(weights) == 1


def test_consensus_finds_blobs_and_leaves_small_groups_out():
    X = blobs([20, 20, 2])
    _, _, _, edges, weights = mutual_knn(similarity(X), 42, k=8)
    labels, conf = consensus(42, edges, weights, resolution=1.0)
    assert (labels[40:] == -1).all() and (conf[40:] == 0).all()
    first, second = set(labels[:20]) - {-1}, set(labels[20:40]) - {-1}
    assert first and second and not first & second
    assert ((conf >= 0) & (conf <= 1)).all()


def test_split_caps_the_size_even_for_a_clique():
    n = 130
    edges = [(a, b) for a in range(n) for b in range(a + 1, n)]
    groups = split(_graph(range(n), edges, np.ones(len(edges))), max_size=60)
    assert max(map(len, groups)) <= 60
    assert sorted(x for g in groups for x in g) == list(range(n))


def test_second_pass_needs_clear_support_and_respects_the_cap():
    labels = np.array([0, 0, 0, 1, 1, 1, -1, -1, -1])
    nb = np.zeros((9, 4), int)
    nb[6] = [0, 1, 2, 8]   # three of three labelled neighbours in niche 0: placed
    nb[7] = [0, 1, 3, 4]   # split vote: stays out
    nb[8] = [6, 7, 6, 7]   # only unlabelled neighbours: stays out
    out, conf = second_pass(labels, np.zeros(9), nb, np.ones((9, 4)), floor=0.5)
    assert out[6:].tolist() == [0, -1, -1] and conf[6] > 0.4
    assert second_pass(labels, np.zeros(9), nb, np.ones((9, 4)), floor=0.5, max_size=3)[0][6] == -1
    assert second_pass(labels, np.zeros(9), nb, np.zeros((9, 4)), floor=0.5)[0][6] == -1


def test_loader_is_none_until_built(tmp_path):
    assert load_niches(tmp_path / 'missing.parquet') is None
    pd.DataFrame({'id': ['a'], 'niche_id': [-1]}).to_parquet(tmp_path / 'n.parquet')
    assert load_niches(tmp_path / 'n.parquet').loc['a', 'niche_id'] == -1


def test_niche_bonus_never_matches_unassigned():
    table = pd.DataFrame({'niche_id': [0, 0, -1, -1]}, index=list('abcd'))
    bonus = niche_bonus(list('abcde'), [0, 2], table, weight=1)   # 'e' is not in the table
    assert bonus[:, 0].tolist() == [1, 1, 0, 0, 0]
    assert not bonus[:, 1].any()
