"""Re-rank candidates so the k shown are relevant and not all alike. Greedy, numpy only.

The five strategies are the ones offered by the pyversity library, written here from the published algorithms.
"""
import numpy as np


def _mmr(rel, sim, d):
    """Maximal Marginal Relevance (Carbonell & Goldstein, 1998): penalise the closest item already picked."""
    closest = np.zeros(len(rel))

    def gain():
        return (1 - d) * rel - d * closest

    def add(i):
        np.maximum(closest, sim[i], out=closest)

    return gain, add


def _msd(rel, sim, d):
    """Max-Sum Diversification (Borodin et al., 2012): reward total distance to everything picked."""
    distance = np.zeros(len(rel))

    def gain():
        return (1 - d) * rel + d * distance

    def add(i):
        distance[:] += 1 - sim[i]

    return gain, add


def _dpp(rel, sim, d):
    """Determinantal Point Process, fast greedy MAP (Chen et al., 2018): largest growth of the picked volume."""
    quality = np.exp((1 - d) / (2 * d) * (rel - rel.max())) if d < 1 else np.ones(len(rel))
    kernel = quality[:, None] * sim * quality[None, :]
    left = kernel.diagonal().copy()      # each item's squared volume not yet explained by the picks
    basis = np.zeros((0, len(rel)))      # rows of the incremental Cholesky factor

    def gain():
        return left

    def add(i):
        nonlocal basis
        row = (kernel[i] - basis[:, i] @ basis) / np.sqrt(max(left[i], 1e-12))
        basis = np.vstack([basis, row])
        left[:] = np.maximum(left - row ** 2, 0)

    return gain, add


def _ssd(rel, sim, d, vectors):
    """Sliding Spectrum Decomposition (Huang et al., 2021): reward the part orthogonal to the picks."""
    residual = vectors.copy()            # the window is the whole list, as k is small

    def gain():
        return (1 - d) * rel + d * np.linalg.norm(residual, axis=1)

    def add(i):
        length = np.linalg.norm(residual[i])
        if length > 1e-12:
            axis = residual[i] / length
            residual[:] -= np.outer(residual @ axis, axis)

    return gain, add


def _cover(rel, sim, d):
    """Concave coverage, a submodular objective (Puthiya Parambath et al., 2016): represent every candidate."""
    similarity = np.clip(sim, 0, None)
    covered = np.zeros(len(rel))

    def gain():
        return (1 - d) * rel + d * (np.sqrt(covered + similarity) - np.sqrt(covered)).mean(axis=1)

    def add(i):
        covered[:] += similarity[i]

    return gain, add


STRATEGIES = {'mmr': _mmr, 'msd': _msd, 'dpp': _dpp, 'ssd': _ssd, 'cover': _cover}


def diversify(embeddings, scores, k, strategy='mmr', diversity=0.1) -> np.ndarray:
    """Indices of up to k items, in the order to show them.

    embeddings: one row vector per item (cosine similarity is used). scores: relevance, on a cosine-like scale.
    diversity: 0 is plain top-k by score, 1 ignores relevance as far as the strategy allows.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f'unknown strategy {strategy!r}: one of {", ".join(STRATEGIES)}')
    if not 0 <= diversity <= 1:
        raise ValueError('diversity must be between 0 and 1')
    rel = np.asarray(scores, dtype=np.float64)
    k = min(k, len(rel))
    if not diversity or k <= 0:
        return np.argsort(-rel, kind='stable')[:max(k, 0)]
    vectors = np.asarray(embeddings, dtype=np.float64)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    sim = vectors @ vectors.T
    extra = (vectors,) if strategy == 'ssd' else ()
    gain, add = STRATEGIES[strategy](rel, sim, diversity, *extra)
    picked, free = [], np.ones(len(rel), dtype=bool)
    for _ in range(k):
        i = int(np.argmax(np.where(free, gain(), -np.inf)))
        picked.append(i)
        free[i] = False
        add(i)
    return np.array(picked)
