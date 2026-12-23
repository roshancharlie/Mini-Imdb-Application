"""Can the top 10 be more varied at the same relevance? Judged at the app's settings (acclaim blend 0.2, pool of 50).

Variety is measured with text no method sees: the BGE similarity of the picks' Wikipedia intros (lower = more varied),
plus distinct genres. Each method gets the strength that is most varied on the tuning films while losing at most
MAX_LOSS nDCG@10 there; the other half is reported, for three random splits.

Usage: python research/diversity_angles.py --movielens data/raw/movielens/ml-32m   (after collected_data.py ... bge)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval'), str(ROOT / 'scripts'), str(ROOT / 'research')]
import eval_recommender as ev  # noqa: E402
from collected_data import DATA, sources, without_fame  # noqa: E402
from mini_imdb.recommend import similar  # noqa: E402
from mini_imdb.recommend.diversify import diversify  # noqa: E402
from recommender_v2 import Harness  # noqa: E402

QUALITY_W, MAX_LOSS = 0.2, 0.005
STRENGTHS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


class Pools:
    """The 50 titles similar() would re-rank for each query, with their blended scores."""
    def __init__(self, h):
        self.h, R = h, h.rec
        quality = similar._quality()
        q01 = quality.reindex(R.ids[h.cand]).fillna(quality.median()).to_numpy()
        S = R.scores(h.q_rows)[h.cand]
        S[h.queries, np.arange(h.m)] = -np.inf
        self.pool = np.argsort(-S, axis=0, kind='stable')[:similar.POOL].T
        self.score = []
        for j, p in enumerate(self.pool):
            s = S[p, j]
            self.score.append((1 - QUALITY_W) * s + QUALITY_W * q01[p] * s.max())
        intro = sources(h.cat)['summary words'].dropna().map(without_fame)
        self.intro = np.zeros((h.n, 384), np.float32)
        self.intro[[n for n, i in enumerate(R.ids[h.cand]) if intro.get(i)]] = np.load(
            DATA / 'eval_cache' / 'bge_intro_without_fame.npy')
        names = sorted({g for gs in h.genres for g in gs})
        self.G = np.array([[g in gs for g in names] for gs in h.genres], float)
        T = R.topics[h.cand]
        has = T.any(1)
        self.topics = T
        self.topics_centred = unit(np.where(has[:, None], T - T[has].mean(0), 0))

    def measure(self, method, d):
        """(nDCG@10, intro similarity within the list, distinct genres) per query."""
        out = np.zeros((3, self.h.m))
        gains = self.h.judges['cos']
        for j, p in enumerate(self.pool):
            top = p[method(self, j, p, self.score[j], d)]
            ideal = np.sort(gains[:, j])[::-1][:10] @ ev.DISC
            E = self.intro[top]
            E = E[E.any(1)]
            sim = E @ E.T
            n = len(E)
            out[:, j] = (gains[top, j] @ ev.DISC / ideal, (sim.sum() - n) / (n * (n - 1)) if n > 1 else np.nan,
                         (self.G[top].sum(0) > 0).sum())
        return out


def reranker(strategy, vectors):
    return lambda P, j, p, s, d: diversify(vectors(P, p), s, 10, strategy, d)


def shipped_vectors(P, p):
    """What the app compared before this experiment: vectors() without its last block, the topics."""
    return P.h.rec.vectors(P.h.cand[p])[:, :-P.topics.shape[1]]


def with_topics(name):
    w = similar.TOPIC_W
    return lambda P, p: np.hstack([shipped_vectors(P, p), np.sqrt(w) * getattr(P, name)[p]])


def random_swaps(P, j, p, s, d):
    """Baseline: replace 10d of the ten best with random others from the pool."""
    order = np.argsort(-s, kind='stable')
    g = np.random.default_rng(j)
    n = round(10 * d)
    order[g.choice(10, n, replace=False)] = order[10 + g.choice(len(p) - 10, n, replace=False)]
    return order[:10]


def query_genres(P, j, p, s, d):
    """Diversify by intent (xQuAD): each genre of the query title is a possible reason for liking it."""
    A = P.G[p][:, P.G[P.h.queries[j]] > 0]
    left, free, out = np.ones(A.shape[1]), np.ones(len(p), bool), []
    for _ in range(10):
        gain = (1 - d) * s + d * (A * left).mean(1) if A.shape[1] else s
        i = int(np.argmax(np.where(free, gain, -np.inf)))
        out.append(i)
        free[i] = False
        left *= 1 - 0.5 * A[i]
    return np.array(out)


METHODS = {
    'random swaps (baseline)': random_swaps,
    'shipped: DPP, words + story vectors': reranker('dpp', shipped_vectors),
    'DPP, + topic vectors': reranker('dpp', with_topics('topics')),
    'DPP, + centred topic vectors': reranker('dpp', with_topics('topics_centred')),
    'MMR, + centred topic vectors': reranker('mmr', with_topics('topics_centred')),
    'MSD, + centred topic vectors': reranker('msd', with_topics('topics_centred')),
    'MMR, genres only': reranker('mmr', lambda P, p: P.G[p]),
    "cover the query's genres (intent)": query_genres,
}


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--movielens', type=Path, required=True)
    a = a.parse_args()
    a.data, a.cache = DATA, DATA / 'eval_cache'
    h = Harness(a)
    P = Pools(h)
    none = P.measure(lambda P, j, p, s, d: np.argsort(-s, kind='stable')[:10], 0)
    now = P.measure(METHODS['shipped: DPP, words + story vectors'], similar.DIVERSITY)
    jobs = [(m, d) for m in METHODS for d in STRENGTHS]
    runs = dict(zip(jobs, Parallel(n_jobs=6, prefer='threads')(delayed(P.measure)(METHODS[m], d) for m, d in jobs)))
    lines = []

    def say(line=''):
        print(line, flush=True)
        lines.append(line)

    say('# Diversity: fresh angles\n')
    say(f'Script: `research/diversity_angles.py`. {h.m} query films, films only, acclaim blend {QUALITY_W}. Intro similarity: '
        'lower is more varied; no method sees the intros.\n')
    say('## Most variety for at most 0.005 nDCG\n')
    say('| method | strength per split | nDCG@10 | minus none | intro similarity, minus none (per split) | 95% CI, split 0 | genres |')
    say('|---|---|---|---|---|---|---|')
    held = [p[1::2] for p in h.halves]
    for name, r in (('none', none), (f'as shipped ({similar.DIVERSITY})', now)):
        d = [np.nanmean((r - none)[1][q]) for q in held]
        say(f'| {name} | - | {np.mean([r[0][q].mean() for q in held]):.3f} | '
            f'{np.mean([(r - none)[0][q].mean() for q in held]):+.3f} | {" ".join(f"{x:+.4f}" for x in d)} | - | '
            f'{np.mean([r[2][q].mean() for q in held]):.2f} |')
    for m in METHODS:
        picks, rows = [], []
        for perm in h.halves:
            t, q = perm[::2], perm[1::2]
            ok = [d for d in STRENGTHS if (runs[m, d] - none)[0][t].mean() >= -MAX_LOSS]
            best = min(ok, key=lambda d: np.nanmean(runs[m, d][1][t])) if ok else None
            r = runs[m, best] if ok else none
            picks.append(best)
            rows.append((r[0][q].mean(), (r - none)[0][q].mean(), np.nanmean((r - none)[1][q]), r[2][q].mean(), (r - none)[1][q]))
        x = rows[0][4][~np.isnan(rows[0][4])]
        means = x[np.random.default_rng(0).integers(0, len(x), (2000, len(x)))].mean(1)
        say(f'| {m} | {" ".join(str(p) for p in picks)} | {np.mean([r[0] for r in rows]):.3f} | {np.mean([r[1] for r in rows]):+.3f} | '
            f'{" ".join(f"{r[2]:+.4f}" for r in rows)} | [{np.percentile(means, 2.5):+.4f}, {np.percentile(means, 97.5):+.4f}] | '
            f'{np.mean([r[3] for r in rows]):.2f} |')
    say('\n## Every strength, all query films\n')
    say('| method | ' + ' | '.join(f'{d}' for d in STRENGTHS) + ' |')
    say('|---|' + '---|' * len(STRENGTHS))
    for m in METHODS:
        say(f'| {m} | ' + ' | '.join(f'{(runs[m, d] - none)[0].mean():+.3f} / {np.nanmean((runs[m, d] - none)[1]):+.4f}'
                                     for d in STRENGTHS) + ' |')
    say(f'\nCells: change in nDCG@10 / change in intro similarity, against no re-ranking ({none[0].mean():.3f}, '
        f'{np.nanmean(none[1]):.4f}).')
    (ROOT / 'research' / 'results_diversity_angles.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
