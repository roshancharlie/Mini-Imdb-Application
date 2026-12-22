"""Recommender ideas borrowed from other sciences, scored against MovieLens co-likes (see the results file).

Harness: eval/eval_recommender.py. Every setting is picked on the tuning half and reported on the held-out half.
Usage: python research/recommender_cross_science.py --movielens <ml-32m dir>   (prints markdown; needs
data/ratings.parquet). MovieLens is research-only and IMDb non-commercial: never commit either.
"""
import argparse
import itertools
import re
import string
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix, diags
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'eval')]
import build_index  # noqa: E402
from eval_recommender import K, ground_truth, ndcg, top_k  # noqa: E402
from mini_imdb.data.catalog import load_catalog  # noqa: E402
from mini_imdb.data.ratings import load_ratings  # noqa: E402
from mini_imdb.recommend.similar import Recommender  # noqa: E402

W = [0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]       # year-bonus weights
TAU = [2, 3, 5, 7, 10, 15, 20, 30, 50]             # year-bonus scales, years
EMB = [0, 0.2, 0.35, 0.5, 0.65]                    # embedding share of the hybrid
TAIL = 1000                                        # "long tail": fewer IMDb votes than this
KERNELS = {'exponential': lambda x: np.exp(-x), 'Gaussian': lambda x: np.exp(-x ** 2),
           'Lorentzian': lambda x: 1 / (1 + x ** 2), 'power law 1/(1+x)': lambda x: 1 / (1 + x)}


def baseline_text(c, age_and_directors=True):
    """The baseline's tags: description, genres, 'Movie', top-3 cast, first country; no punctuation or digits.
    As briefed that scores 0.195 on counts alone; adding age rating and directors gives the earlier 0.232.
    """
    def joined(names):
        return ' '.join(n.replace(' ', '') for n in names)

    tags = (f"{d} {' '.join(g)} Movie {joined(ca[:3])} {joined(co[:1])}"
            + f" {age} {joined(di)}" * age_and_directors
            for d, g, ca, co, age, di in zip(c.description, c.genres_raw, c.cast, c.countries, c.age_rating,
                                             c.directors))
    return [re.sub(r'\d+', '', t.translate(str.maketrans('', '', string.punctuation))).lower() for t in tags]


def cosine(X):
    X = normalize(X.astype(np.float32))
    return (X @ X.T).toarray()


def tanimoto(X):
    B = (X > 0).astype(np.float32)
    both = (B @ B.T).toarray()
    size = np.asarray(B.sum(1)).ravel()
    return both / np.maximum(size[:, None] + size[None, :] - both, 1)


class Data:
    def __init__(self, cand_cat, truth, queries):
        self.truth = truth
        perm = np.random.default_rng(0).permutation(queries)
        self.tune, self.test = perm[::2], perm[1::2]
        years = cand_cat.year.to_numpy(np.float32)
        self.gap = np.abs(years[:, None] - years[None, :])
        names = sorted({g for gs in cand_cat.genres for g in gs})
        self.genres = np.array([[g in gs for g in names] for gs in cand_cat.genres], np.float32)
        votes = cand_cat.id.map(load_ratings().set_index('id').num_votes).to_numpy(np.float64)
        self.unrated = int(np.isnan(votes).sum())
        self.votes = np.nan_to_num(votes)          # no IMDb match counts as 0 votes, so also as long tail
        self.mass = (np.log1p(self.votes) / np.log1p(self.votes.max())).astype(np.float32)
        boot = np.random.default_rng(0)
        self.boot = boot.integers(0, len(self.test), (2000, len(self.test)))

    def year(self, w, tau, kernel='exponential'):
        return w * KERNELS[kernel](self.gap / tau)

    def top(self, S, q):
        """Top K per query from a candidates x queries score matrix, the query itself removed."""
        S = np.array(S, np.float32)
        S[q, np.arange(len(q))] = -np.inf
        return top_k(S)

    def acc(self, top, q):
        return ndcg(top, self.truth[:, q])

    def hill(self, top):
        """exp(Shannon entropy) of the genre labels pooled over each list: effective number of genres."""
        n = self.genres[top].sum(0)
        p = n / np.maximum(n.sum(1, keepdims=True), 1)
        return np.exp(-(p * np.log(np.where(p > 0, p, 1))).sum(1))

    def measures(self, top):
        """Per held-out query: nDCG, effective genres, long-tail share."""
        return np.stack([self.acc(top, self.test), self.hill(top), (self.votes[top] < TAIL).mean(0)])

    def ci(self, x):
        lo, hi = np.percentile(x[self.boot].mean(1), [2.5, 97.5])
        return lo, hi


def best(data, settings, score):
    """The setting with the highest mean nDCG on the tuning half; score(setting, q) -> candidates x queries."""
    q = data.tune
    return max(settings, key=lambda s: data.acc(data.top(score(s, q), q), q).mean())


class Table:
    def __init__(self, data, base_top):
        self.data, self.base = data, data.measures(base_top)
        print('| method (settings from the tuning half) | held-out nDCG@10 [95% CI] | minus baseline [95% CI] '
              '| effective genres | long-tail share |\n|---|---|---|---|---|')

    def row(self, label, m):
        """m: measures() array for the held-out queries."""
        d, diff = self.data, m[0] - self.base[0]
        lo, hi = d.ci(m[0])
        dlo, dhi = d.ci(diff)
        print(f'| {label} | {m[0].mean():.3f} [{lo:.3f}, {hi:.3f}] | {diff.mean():+.3f} [{dlo:+.3f}, {dhi:+.3f}] '
              f'| {m[1].mean():.2f} | {m[2].mean():.1%} |', flush=True)

    def scores(self, label, setting, score):
        self.row(f'{label}: {setting}', self.data.measures(self.data.top(score(setting, self.data.test),
                                                                        self.data.test)))


def run(title, data, counts, emb, cand_cat, emb_w=0.35, year_w=0.2, tau=10):
    """All ideas on top of one word-count representation. Returns the baseline's held-out nDCG."""
    C, E = cosine(counts), emb @ emb.T
    content = (1 - emb_w) * C + emb_w * E
    S = content + data.year(year_w, tau)          # the baseline score, all candidates x all candidates
    n = len(S)
    test = data.test
    print(f'\n## {title}\n')
    base_top = data.top(S[:, test], test)
    table = Table(data, base_top)
    table.row('**baseline** (exp. year bonus 0.2, decay 10)', table.base)

    # Retuning alone, so that each idea below is compared with an equally tuned cosine hybrid.
    grid3 = list(itertools.product(EMB, W, [5, 10, 20]))

    def hybrid(words):
        return lambda s, q: (1 - s[0]) * words[:, q] + s[0] * E[:, q] + data.year(s[1], s[2])[:, q]

    s = best(data, grid3, hybrid(C))
    table.scores('control: cosine hybrid retuned (emb share, year w, decay)', s, hybrid(C))

    for name in KERNELS:                                                        # 1 physics: decay shape
        def score(s, q, name=name):
            return content[:, q] + data.year(s[0], s[1], name)[:, q]
        table.scores(f'1 {name} year bonus (w, scale)', best(data, list(itertools.product(W, TAU)), score), score)

    T = tanimoto(counts)                                                        # 2 chemistry
    table.scores('2 Tanimoto instead of count cosine (emb, w, decay)', best(data, grid3, hybrid(T)), hybrid(T))
    del T

    return table.base[0]


def self_check():
    d = Data.__new__(Data)
    d.genres = np.eye(2, dtype=np.float32)
    assert np.allclose(d.hill(np.array([[0, 0], [0, 1]])), [1, 2])
    assert np.isclose(tanimoto(csr_matrix([[2, 1, 0], [1, 0, 1]]))[0, 1], 1 / 3)


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--movielens', type=Path, required=True)
    ml_dir = args.parse_args().movielens
    self_check()

    cat = load_catalog()
    cand, truths, queries, _ = ground_truth(ml_dir, cat)
    sub = cat.iloc[cand].reset_index(drop=True)
    data = Data(sub, truths['all'], queries)
    print(f'{len(cand)} matched films, {len(queries)} queries ({len(data.tune)} tune, {len(data.test)} held out); '
          f'{data.unrated} films without IMDb votes.')
    emb = normalize(build_index.embed(sub).astype(np.float32))
    print('\n## Reproducing the earlier numbers (held-out half)\n\n| text | counts only | hybrid 0.65/0.35 '
          '| hybrid + year bonus |\n|---|---|---|---|')
    E = emb @ emb.T
    for label, full in [('as briefed', False), ('plus age rating and directors (baseline)', True)]:
        counts = CountVectorizer(stop_words='english').fit_transform(baseline_text(sub, full))
        C = cosine(counts)
        scores = [C, 0.65 * C + 0.35 * E, 0.65 * C + 0.35 * E + data.year(0.2, 10)]
        cells = ' | '.join(f'{data.acc(data.top(S[:, data.test], data.test), data.test).mean():.3f}' for S in scores)
        print(f'| {label} | {cells} |', flush=True)

    run('Against the agreed baseline', data, counts, emb, sub)
    run('Same ideas on the shipped config (cast x2, directors x3, age rating, no year token)', data,
        build_index.count_matrix(sub), emb, sub)


if __name__ == '__main__':
    main()
