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


def diffusion_operator(content, k, lam):
    """Zhou et al. 2010 hybrid on a symmetrised k-NN item graph: A_ij / (deg_i^(1-lam) deg_j^lam).
    lam=1 is mass diffusion (ProbS), lam=0 heat diffusion (HeatS). The paper's graph is users-items; this one
    is item-item content similarity."""
    n = len(content)
    C = np.maximum(content, 0)
    np.fill_diagonal(C, 0)
    nb = np.argpartition(-C, k, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    A = csr_matrix((C[rows, nb.ravel()], (rows, nb.ravel())), shape=(n, n))
    A = A.maximum(A.T)
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)
    return (diags(deg ** (lam - 1)) @ A @ diags(deg ** -lam)).astype(np.float32).tocsr()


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

    # 3 physics: spread the query's 100 best scores over the item graph, blend with the score itself
    seed = np.zeros_like(S)
    np.fill_diagonal(S, -np.inf)
    near = np.argpartition(-S, 100, axis=0)[:100]
    np.put_along_axis(seed, near, np.take_along_axis(S, near, 0), 0)
    np.fill_diagonal(S, 0)
    rel = S / S.max(0)
    ops = {(k, lam): diffusion_operator(content, k, lam) for k in (10, 30) for lam in (0, 0.25, 0.5, 0.75, 1)}
    spread = {}

    def diffused(s, q):
        k, lam, steps, alpha = s
        if (k, lam, steps) not in spread:
            f = seed
            for _ in range(steps):
                f = ops[k, lam] @ f
            np.fill_diagonal(f, 0)
            spread[k, lam, steps] = f / np.maximum(f.max(0), 1e-12)
        return (1 - alpha) * rel[:, q] + alpha * spread[k, lam, steps][:, q]

    settings = [(k, lam, steps, a) for (k, lam), steps, a in
                itertools.product(ops, (1, 2), (0.05, 0.1, 0.2, 0.4, 0.7, 1.0))]
    table.scores('3 diffusion, most accurate (k, lambda, steps, alpha)', best(data, settings, diffused), diffused)

    # Frontier: at each diversity target, the most accurate tuning-half setting of diffusion and of the repo's
    # re-rankers (the app already ships DPP).
    R = Recommender(cand_cat, counts, emb, emb_w=emb_w)
    pools = np.argsort(-np.where(np.eye(n, dtype=bool), -np.inf, S), axis=0, kind='stable')[:50]

    def reranked(s, q):
        name, d = s
        return np.array([pools[R.rerank(pools[:, j], S[pools[:, j], j], K, d, name), j] for j in q]).T

    tune = data.tune
    families = {'diffusion': (settings, lambda s, q: data.top(diffused(s, q), q)),
                'MMR/DPP/MSD re-rank': ([(a, d) for a in ('mmr', 'dpp', 'msd') for d in (0.05, 0.1, 0.2, 0.3, 0.5)],
                                        reranked)}
    frontier = {}
    for fam, (candidates, top) in families.items():
        found = []
        for s in candidates:
            t = top(s, tune)
            found.append((data.acc(t, tune).mean(), data.hill(t).mean(), s))
        frontier[fam] = found
    start = data.hill(data.top(S[:, tune], tune)).mean()
    for step in (0.25, 0.5, 1.0):
        for fam, found in frontier.items():
            ok = [f for f in found if f[1] >= start + step]
            if ok:
                s = max(ok, key=lambda f: f[0])[2]
                table.row(f'3 frontier, +{step} genres, {fam}: {s}', data.measures(families[fam][1](s, test)))
            else:
                print(f'| 3 frontier, +{step} genres, {fam}: not reached | | | | |')

    def gravity(a, q):                                                          # 4 gravity
        return S[:, q] + a * data.mass[:, None]

    for a in (0.02, 0.05, 0.1):
        table.scores('4 gravity, fixed a', a, gravity)
    table.scores('4 gravity, tuned a', best(data, [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2], gravity), gravity)
    table.row('4 control: popularity only (no content)',
              data.measures(data.top(np.repeat(data.mass[:, None], len(test), 1), test)))

    dist = np.clip(1 - (content + content.T) / 2, 0, None).astype(np.float64)   # 5 phylogeny
    np.fill_diagonal(dist, 0)
    tree = linkage(squareform(dist, checks=False), method='average')
    del dist
    clades = {m: fcluster(tree, m, criterion='maxclust') for m in (25, 50, 100, 200, 400, 800, 1600, 3200)}

    def sibling(s, q):
        lab = clades[s[0]]
        return S[:, q] + s[1] * (lab[:, None] == lab[q][None, :])

    table.scores('5 sibling bonus (number of clades, bonus)',
                 best(data, list(itertools.product(clades, (0.01, 0.02, 0.05, 0.1, 0.2))), sibling), sibling)

    pool = pools[:, test]                                                       # 6 Boltzmann sampling
    energy = np.take_along_axis(S[:, test], pool, 0)
    for temp in (0.25, 0.5, 1.0):
        runs = []
        for seed_no in range(5):
            noise = np.random.default_rng(seed_no).gumbel(size=energy.shape)
            key = energy / (temp * energy.std(0)) + noise      # Gumbel top-k = softmax without replacement
            runs.append(data.measures(np.take_along_axis(pool, np.argsort(-key, axis=0)[:K], 0)))
        table.row(f'6 surprise me, T = {temp} x score spread, top-50 pool, 5 seeds', np.mean(runs, axis=0))

    idf = cosine(TfidfTransformer().fit_transform(counts))                      # 7 information theory
    table.scores('7 surprisal (IDF) weighted counts (emb, w, decay)', best(data, grid3, hybrid(idf)), hybrid(idf))
    return table.base[0]


def self_check():
    d = Data.__new__(Data)
    d.genres = np.eye(2, dtype=np.float32)
    assert np.allclose(d.hill(np.array([[0, 0], [0, 1]])), [1, 2])
    sim = np.random.default_rng(0).random((20, 20))
    assert np.allclose(diffusion_operator(sim, 3, 1).sum(0), 1, atol=1e-5)   # mass diffusion conserves mass
    assert np.allclose(diffusion_operator(sim, 3, 0).sum(1), 1, atol=1e-5)   # heat diffusion averages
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
