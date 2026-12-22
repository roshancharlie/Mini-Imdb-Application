"""'Less like this': does a disliked film help rank a user's other liked films?

    python -m research.dislike_research path/to/ml-32m     # MovieLens data stays local, never commit it

Per user: one liked seed (rated >= 4), one disliked film (<= 2), targets = the other liked films.
"""
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer

from mini_imdb.data.catalog import load_catalog, norm_title

LAMBDAS = (0.1, 0.25, 0.5, 1.0)
TAUS = (0.05, 0.1, 0.2, 0.3)
K = 10


def join(ml_dir):
    """(MovieLens movieId -> row of the similarity matrix, similarity of the matched films, coverage text)."""
    cat = load_catalog()
    cat = cat[cat.type == 'Movie']
    ml = pd.read_csv(f'{ml_dir}/movies.csv')
    parts = ml.title.str.extract(r'^(.*?)\s*\((\d{4})\)\s*$')
    ml['t'] = parts[0].str.replace(r'\s*\([^()]*\)', '', regex=True).map(norm_title, na_action='ignore')
    ml['year'] = pd.to_numeric(parts[1])
    keys = cat.assign(t=cat.title.map(norm_title))
    keys = keys[keys.t != ''].drop_duplicates(['t', 'year'])
    m = ml.dropna(subset=['t', 'year']).merge(keys, on=['t', 'year'], suffixes=('_ml', '')).drop_duplicates('id')
    m = m.drop_duplicates('movieId').reset_index(drop=True)
    text = [f"{d} {' '.join(g.replace(' ', '') for g in gs)}" for d, gs in zip(m.description, m.genres)]
    x = TfidfVectorizer(stop_words='english', sublinear_tf=True).fit_transform(text)
    sim = (x @ x.T).toarray().astype(np.float32)
    return dict(zip(m.movieId, range(len(m)))), sim, f'{len(m)} of {len(cat)} catalogue films matched'


def load_users(ml_dir, row_of):
    """[(liked rows, disliked rows)] for users with >= 3 liked and >= 1 disliked matched films."""
    chunks = pd.read_csv(f'{ml_dir}/ratings.csv', usecols=['userId', 'movieId', 'rating'], chunksize=4_000_000)
    r = pd.concat(c[c.movieId.isin(row_of) & ((c.rating >= 4) | (c.rating <= 2))] for c in chunks)
    r['row'] = r.movieId.map(row_of)
    liked = r[r.rating >= 4].groupby('userId').row.agg(list)
    disliked = r[r.rating <= 2].groupby('userId').row.agg(list)
    both = pd.concat([liked, disliked], axis=1, join='inner')
    both.columns = ['liked', 'disliked']
    return [(np.array(a), np.array(b)) for a, b in zip(both.liked, both.disliked) if len(a) >= 3]


def metrics(score, targets, other_disliked, hidden):
    score = score.copy()
    score[hidden] = -np.inf
    top = np.argsort(-score, kind='stable')[:K]
    hits = np.isin(top, targets)
    discount = 1 / np.log2(np.arange(2, K + 2))
    auc = np.nan
    if len(other_disliked):  # held-out liked against held-out disliked
        ranks = rankdata(np.concatenate([score[targets], score[other_disliked]]))
        n, m = len(targets), len(other_disliked)
        auc = (ranks[:n].sum() - n * (n + 1) / 2) / (n * m)
    return hits.sum() / min(K, len(targets)), (hits * discount).sum() / discount[:min(K, len(targets))].sum(), auc


def evaluate(users, sim, rng, methods):
    """methods: {name: (kind, strength)}. Returns array (users, methods, [recall, ndcg, auc])."""
    out = np.empty((len(users), len(methods), 3))
    for u, (liked, disliked) in enumerate(users):
        seed, bad = rng.choice(liked), rng.choice(disliked)
        control = rng.integers(len(sim))
        like = sim[seed] + rng.random(len(sim)) * 1e-6  # random tie-break: many TF-IDF similarities are 0
        targets, others = liked[liked != seed], disliked[disliked != bad]
        for j, (kind, v) in enumerate(methods.values()):
            score = {'ignore': lambda: like,
                     'subtract': lambda: like - v * sim[bad],
                     'cut': lambda: like - 10 * (sim[bad] > v),
                     'random': lambda: like - v * sim[control]}[kind]()
            out[u, j] = metrics(score, targets, others, [seed, bad])
    return out


def ci(diff, rng, n=2000):
    diff = diff[~np.isnan(diff)]
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return f'{diff.mean():+.4f} [{np.percentile(means, 2.5):+.4f}, {np.percentile(means, 97.5):+.4f}]'


def main(ml_dir):
    row_of, sim, coverage = join(ml_dir)
    users = load_users(ml_dir, row_of)
    print(coverage, f'; {len(users)} eligible users')
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(users))
        tune = [users[i] for i in order[:2000]]
        test = [users[i] for i in order[2000:12000]]
        grid = {'ignore': ('ignore', 0)} | {f'subtract {v}': ('subtract', v) for v in LAMBDAS} \
            | {f'cut {v}': ('cut', v) for v in TAUS}
        ndcg = dict(zip(grid, evaluate(tune, sim, rng, grid)[:, :, 1].mean(0)))
        lam = max(LAMBDAS, key=lambda v: ndcg[f'subtract {v}'])
        tau = max(TAUS, key=lambda v: ndcg[f'cut {v}'])
        methods = {'ignore the dislike': ('ignore', 0), f'subtract dislike (l={lam})': ('subtract', lam),
                   f'cut near dislike (t={tau})': ('cut', tau), f'control: subtract random (l={lam})': ('random', lam)}
        res = evaluate(test, sim, rng, methods)
        print(f'seed={seed}, {len(test)} test users')
        for j, name in enumerate(methods):
            r, n, a = np.nanmean(res[:, j], axis=0)
            line = f'  {name}: recall@10={r:.4f} ndcg@10={n:.4f} auc={a:.4f}'
            if j:
                line += f'  d_ndcg={ci(res[:, j, 1] - res[:, 0, 1], rng)} d_auc={ci(res[:, j, 2] - res[:, 0, 2], rng)}'
            print(line)


if __name__ == '__main__':
    main(sys.argv[1])
