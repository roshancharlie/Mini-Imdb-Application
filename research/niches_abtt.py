"""Zero-mean and All-but-the-Top (Mu & Viswanath, ICLR 2018, arXiv 1702.01417) on the bge-small embeddings.

For each D (principal components removed after mean-centring; 0 = mean only) it swaps the embedding part of the
shipped blend and rebuilds the niches. Usage: python research/niches_abtt.py --movielens <ml-32m dir>
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize

from niches_eval import BONUS, Eval, bcubed, bn, ndcg, one_label
from mini_imdb.recommend.similar import Recommender

DEPTHS = [0, 1, 2, 3, 5]


def abtt(X, d):
    """(transformed unit vectors, mean, removed components). PCA by the covariance eigenvectors."""
    X = np.asarray(X, np.float64)
    mean = X.mean(0)
    Y = X - mean
    components = np.linalg.eigh(Y.T @ Y)[1][:, ::-1][:, :d].T
    Y = Y - (Y @ components.T) @ components
    return normalize(Y).astype(np.float32), mean, components


def self_check():
    x = np.random.default_rng(0).normal(size=(50, 4)) + 3
    y, _, components = abtt(x, 1)
    assert np.allclose(y @ components[0], 0, atol=1e-5) and np.allclose(np.linalg.norm(y, axis=1), 1)


def compare(ev, variants):
    """Recommendation effect and niche quality of each (label, unit embeddings); the first is the shipped one."""
    data, tune, test = ev.data, ev.data.tune, ev.data.test
    wikidata = bn.load_wikidata()
    region = bn.regions(ev.R.cat, wikidata)
    subjects = dict(zip(wikidata.id, wikidata.subjects))
    weak = one_label([list(subjects.get(i, [])) for i in ev.cat.id], -1)
    genres = one_label(list(ev.cat.genres), 1)
    emb, shipped = ev.R.emb.copy(), ev.S.copy()      # variants[0] must be these raw vectors
    E0 = emb[ev.cand] @ emb[ev.cand].T
    content0 = (ev.R.counts[ev.cand] @ ev.R.counts[ev.cand].T).toarray()

    base = {}
    print('| embedding | tune nDCG@10 | held-out nDCG@10 | minus raw, 95% CI | embedding + year only, held-out '
          '| minus raw, 95% CI |\n|---|---|---|---|---|---|')
    for label, X in variants:
        E = X[ev.cand] @ X[ev.cand].T
        cells = []
        # 'only' drops the word counts, so the effect on the embedding is not diluted by them
        for name, M in (('blend', shipped + ev.R.emb_w * (E - E0)),
                        ('only', shipped - (1 - ev.R.emb_w) * content0 - ev.R.emb_w * E0 + E)):
            ev.S = np.array(M, np.float32)
            np.fill_diagonal(ev.S, -np.inf)
            x = ndcg(ev.top(ev.orders(test, diversity=0)), data.truth[:, test])
            base.setdefault(name, x)
            lo, hi = data.ci(x - base[name])
            cells.append(f'{x.mean():.3f} | {(x - base[name]).mean():+.4f} [{lo:+.4f}, {hi:+.4f}]')
            if name == 'blend':
                t = ndcg(ev.top(ev.orders(tune, diversity=0)), data.truth[:, tune]).mean()
        print(f'| {label} | {t:.4f} | {" | ".join(cells)} |', flush=True)

    print('\n| niches built from | niches | unassigned | median size | at 60 | subjects B3 P / R / F0.5 | AMI '
          '| genres B3 P / R / F0.5 | AMI | best bonus (tune) | with that bonus, held-out nDCG@10 minus app baseline |\n'
          '|---|---|---|---|---|---|---|---|---|---|---|')
    ev.S = shipped      # only the niches change from here on
    app = ndcg(ev.top(ev.orders(test)), data.truth[:, test])
    for label, X in variants:
        labels = bn.build(Recommender(ev.R.cat, ev.R.counts, X), region)[0]
        size = np.bincount(labels[labels >= 0])
        cells = []
        for truth in (weak, genres):
            p, r, f, ami = bcubed(labels, truth, 0.5)
            cells.append(f'{p:.3f} / {r:.3f} / {f:.3f} | {ami:.3f}')
        lab = labels[ev.cand]
        b = max(BONUS, key=lambda b: ndcg(ev.top(ev.orders(tune, b, lab)), data.truth[:, tune]).mean())
        diff = ndcg(ev.top(ev.orders(test, b, lab)), data.truth[:, test]) - app
        lo, hi = data.ci(diff)
        cells.append(f'{b} | {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]')
        print(f'| {label} | {len(size)} | {(labels < 0).mean():.1%} | {int(np.median(size))} | {(size == 60).sum()} '
              f'| {" | ".join(cells)} |', flush=True)
    ev.S = shipped


def main():
    self_check()
    args = argparse.ArgumentParser()
    args.add_argument('--movielens', type=Path, required=True)
    ev = Eval(args.parse_args().movielens)
    emb = ev.R.emb.copy()
    print(f'Length of the mean of the unit embeddings: {np.linalg.norm(emb.mean(0)):.3f}\n')
    compare(ev, [('raw (shipped)', emb)] + [('zero-mean only' if d == 0 else f'zero-mean, remove {d} PC',
                                            abtt(emb, d)[0]) for d in DEPTHS])


if __name__ == '__main__':
    main()
