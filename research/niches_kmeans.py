"""Spherical k-means against the graph niches: quality, recommendation effect and fit time at 20k and 100k.

Compares sklearn's MiniBatchKMeans on unit vectors and a small version of E-means (Bessa et al., arXiv
2611.09501: EMA centroid updates on a cosine-annealed step, unused centroids revived by splitting a busy one).
Usage: python research/niches_kmeans.py --movielens <ml-32m dir>
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize

from niches_eval import BONUS, Eval, bcubed, bn, ndcg, one_label

PER_CLUSTER = 40      # k = rows / this, so the mean niche holds 30-60 titles
BIG = 100_000


def assign(X, C, chunk=5000):
    return np.concatenate([(X[s:s + chunk] @ C.T).argmax(1) for s in range(0, len(X), chunk)])


def sklearn_kmeans(X, k, seed=0):
    model = MiniBatchKMeans(k, batch_size=4096, n_init=1, max_iter=50, random_state=seed).fit(X)
    return assign(X, normalize(model.cluster_centers_).astype(np.float32))


def ema_kmeans(X, k, seed=0, steps=300, batch=4096, hi=0.5, lo=0.05, every=20):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    used = np.zeros(k)
    for step in range(steps):
        rate = lo + (hi - lo) * (1 + math.cos(math.pi * step / steps)) / 2
        B = X[rng.integers(0, len(X), min(batch, len(X)))]
        lab = (B @ C.T).argmax(1)
        total, n = np.zeros_like(C), np.bincount(lab, minlength=k)
        np.add.at(total, lab, B)
        hit = n > 0
        C[hit] = normalize((1 - rate) * C[hit] + rate * total[hit] / n[hit, None])
        used += n
        if (step + 1) % every == 0 and step < 0.8 * steps:
            for dead, donor in zip(np.flatnonzero(used == 0), np.argsort(-used)):   # split the busiest
                noise = rng.normal(0, 0.01, C.shape[1]).astype(np.float32)
                C[[dead, donor]] = normalize(np.stack([C[donor] + noise, C[donor] - noise]))
            used[:] = 0
    return assign(X, C)


def timed(f, *a):
    start = time.perf_counter()
    out = f(*a)
    return out, time.perf_counter() - start


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--movielens', type=Path, required=True)
    ev = Eval(args.parse_args().movielens)
    data, tune, test = ev.data, ev.data.tune, ev.data.test
    wikidata = bn.load_wikidata()
    region = bn.regions(ev.R.cat, wikidata)
    subjects = dict(zip(wikidata.id, wikidata.subjects))
    weak = one_label([list(subjects.get(i, [])) for i in ev.cat.id], -1)
    genres = one_label(list(ev.cat.genres), 1)
    X = bn.lang_vectors(ev.R.emb, region)
    k = len(X) // PER_CLUSTER

    graph, t_graph = timed(lambda: bn.build(ev.R, region)[0])
    found = {'graph + consensus (shipped build)': (graph, t_graph)}
    for name, f in (('MiniBatchKMeans', sklearn_kmeans), ('EMA + revival', ema_kmeans)):
        for seed in (0, 1, 2):
            found[f'{name}, k={k}, seed {seed}'] = timed(f, X, k, seed)

    app = ndcg(ev.top(ev.orders(test)), data.truth[:, test])
    print('| method | fit s (20k) | clusters | unassigned | median / max size | subjects B3 P / R / F0.5 | AMI '
          '| genres F0.5 | best bonus (tune) | tune nDCG@10 | held-out nDCG@10 | minus app baseline, 95% CI |\n'
          '|---|---|---|---|---|---|---|---|---|---|---|---|')
    for name, (labels, seconds) in found.items():
        size = np.bincount(labels[labels >= 0])
        size = size[size > 0]
        p, r, f, ami = bcubed(labels, weak, 0.5)
        lab = labels[ev.cand]
        t, b = max((ndcg(ev.top(ev.orders(tune, b, lab)), data.truth[:, tune]).mean(), b) for b in [0] + BONUS)
        x = ndcg(ev.top(ev.orders(test, b, lab)), data.truth[:, test])
        lo, hi = data.ci(x - app)
        print(f'| {name} | {seconds:.0f} | {len(size)} | {(labels < 0).mean():.1%} | {int(np.median(size))} / '
              f'{size.max()} | {p:.3f} / {r:.3f} / {f:.3f} | {ami:.3f} | {bcubed(labels, genres, 0.5)[2]:.3f} '
              f'| {b} | {t:.4f} | {x.mean():.3f} | {(x - app).mean():+.4f} [{lo:+.4f}, {hi:+.4f}] |', flush=True)

    # 100k stand-in: jittered copies of the real vectors (timing only, not quality)
    rng = np.random.default_rng(0)
    big = X[rng.integers(0, len(X), BIG)] + rng.normal(0, 0.02, (BIG, X.shape[1])).astype(np.float32)
    big = normalize(big).astype(np.float32)
    print(f'\n## Fit time at {BIG:,}\n')
    for name, f in (('MiniBatchKMeans', sklearn_kmeans), ('EMA + revival', ema_kmeans)):
        print(f'- {name}, k={BIG // PER_CLUSTER}: {timed(f, big, BIG // PER_CLUSTER)[1]:.0f} s (measured)', flush=True)
    # graph: the kNN is exact, so quadratic in titles; the rest is taken as linear
    _, t_knn = timed(bn.mutual_knn, bn.space(ev.R, region, bn.SPACE), len(X), bn.KNN)
    knn_big = t_knn * (BIG / len(X)) ** 2
    rest = max(t_graph - t_knn, 0) * BIG / len(X)
    print(f'- graph + consensus: kNN {t_knn:.0f} s of {t_graph:.0f} s at {len(X):,}; projected to {BIG:,}: '
          f'{knn_big:.0f} s kNN (quadratic) plus at least {rest:.0f} s for Louvain, split and second pass '
          f'= about {(knn_big + rest) / 60:.0f} min')


if __name__ == '__main__':
    main()
