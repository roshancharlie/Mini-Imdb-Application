"""Chained similarity, borrowed from chemistry: also search from the query's nearest neighbours and fuse the lists.

"Turbo similarity searching" does this when only one active molecule is known (one step). A walk over the
nearest-neighbour graph takes more steps. Same judge, splits and shipped score as research/collected_data.py.

Usage: python research/chained_similarity.py --movielens data/raw/movielens/ml-32m
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval'), str(ROOT / 'scripts'), str(ROOT / 'research')]
import eval_recommender as ev  # noqa: E402
from collected_data import DATA, Report, grid, measure  # noqa: E402
from mini_imdb.recommend import similar  # noqa: E402
from recommender_v2 import Harness, ci  # noqa: E402

QUALITY_W = 0.2


def neighbours(S, start, k):
    """Rows ranked start..start+k-1 per column, best first. The title itself is already excluded."""
    top = np.argpartition(-S, start + k, axis=0)[:start + k]
    order = np.argsort(-np.take_along_axis(S, top, 0), axis=0)
    return np.take_along_axis(top, order, 0)[start:]


def fused(by_query, base, k, how='mean', start=0, near=None):
    """What the query's neighbours score each film: the mean, or the best one."""
    near = neighbours(base, start, k) if near is None else near
    total = by_query[near[0]]                                 # one rank at a time: whole rows, little memory
    for rank in near[1:]:
        (np.add if how == 'mean' else np.maximum)(total, by_query[rank], out=total)
    return (total / k if how == 'mean' else total).T


def walk(h, S, k, steps, restart):
    """Random walk with restart over the k-nearest-neighbour graph; the visit share of each film, scaled to 0..1."""
    near = neighbours(S, 0, k)
    weight = np.take_along_axis(S, near, 0)
    weight = np.maximum(weight - weight.min(0), 1e-6)
    P = csr_matrix(((weight / weight.sum(0)).ravel(), (near.ravel(), np.tile(np.arange(h.n), k))), shape=(h.n, h.n))
    start = np.zeros((h.n, h.m), np.float32)
    start[h.queries, np.arange(h.m)] = 1
    at = start
    for _ in range(steps):
        at = restart * start + (1 - restart) * (P @ at)
    at[h.queries, np.arange(h.m)] = 0
    return (at / at.max(0)).astype(np.float32)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--movielens', type=Path, required=True)
    a = a.parse_args()
    a.data, a.cache = DATA, DATA / 'eval_cache'
    h = Harness(a)
    S = np.concatenate([h.rec.scores(rows)[h.cand] for rows in np.array_split(h.cand, 8)], axis=1).astype(np.float32)
    np.fill_diagonal(S, -1)
    by_query = np.ascontiguousarray(S.T)                      # row = the title searched from
    base = S[:, h.queries].copy()
    first = measure(h, base.copy())
    out = Report(h, [first] * 3)
    workers = Parallel(n_jobs=6, prefer='threads')
    out.say('# Chained similarity (from chemistry)\n')
    out.say(f'Script: `research/chained_similarity.py`. {h.m} query films, films only, before the variety and acclaim re-ranks. '
            '"w" is the weight of the chained score added to the shipped one.\n')
    out.head()
    out.row('shipped', [{}], [first])

    def table_row(name, options, make):
        """make(option) -> chained score; the weight w is tuned with it."""
        trials, runs = [], []
        for option in options:
            X = make(**option)
            ws = (0.1, 0.25, 0.5, 1.0, 2.0)
            runs += workers(delayed(lambda w: measure(h, base + w * X))(w) for w in ws)
            trials += [{**option, 'w': w} for w in ws]
        return [trials[i] for i in out.row(name, trials, runs)]

    ks = grid(k=(3, 5, 10, 20))
    picks = table_row('one step: mean of the k nearest (turbo)', ks, lambda k: fused(by_query, base, k))
    table_row('one step: best of the k nearest', ks, lambda k: fused(by_query, base, k, 'max'))
    other = np.random.default_rng(0).permutation(h.m)
    table_row("placebo: another film's nearest", ks, lambda k: fused(by_query, base, k, near=neighbours(base, 0, k)[:, other]))
    table_row('placebo: films ranked 41st and on', ks, lambda k: fused(by_query, base, k, start=40))
    table_row('many steps: walk on the neighbour graph', grid(k=(10, 30), steps=(2, 3, 6), restart=(0.2, 0.5)),
              lambda **o: walk(h, S, **o))

    p = picks[0]
    new = base + p['w'] * fused(by_query, base, p['k'])
    d = measure(h, new.copy()) - first
    third = np.argsort(np.argsort(h.votes[h.queries])) * 3 // h.m
    out.say(f'\nTurbo at {p}, all queries:\n')
    out.say('- gain by fame of the query film, least / middle / most: '
            + ' / '.join(f'{d[0][third == t].mean():+.3f}' for t in range(3)))
    q01 = similar._quality().reindex(h.rec.ids[h.cand])
    q01 = q01.fillna(similar._quality().median()).to_numpy()
    blended, seen = [], []
    for X in (base, new):
        X = X.copy()
        X[h.queries, np.arange(h.m)] = -np.inf
        pool = np.argsort(-X, axis=0, kind='stable')[:similar.POOL]
        s = np.take_along_axis(X, pool, 0)
        s = (1 - QUALITY_W) * s + QUALITY_W * q01[pool] * s.max(0)
        top = np.take_along_axis(pool, np.argsort(-s, axis=0, kind='stable')[:10], 0)
        blended.append(ev.ndcg(top, h.judges['cos']))
        seen.append(np.bincount(top.ravel(), minlength=h.n))
    held = h.halves[0][1::2]
    x = (blended[1] - blended[0])[held]
    out.say(f'- with the app\'s acclaim blend, held-out half: {blended[0][held].mean():.3f} -> {blended[1][held].mean():.3f}, '
            f'{x.mean():+.3f} {ci(x)}')
    out.say(f'- most lists one film is in: {seen[0].max()} -> {seen[1].max()}; films ever shown: '
            f'{(seen[0] > 0).sum()} -> {(seen[1] > 0).sum()}')
    (ROOT / 'research' / 'results_chained_similarity.md').write_text('\n'.join(out.lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
