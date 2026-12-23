"""Five cheap checks of fresh recommender ideas, always on viewers the model was not trained on.

    python research/fresh_angles.py <picks|exam|fame|transfer|pairs> --small <dir> --one <dir>
"""
import argparse

import technique_showcase as t   # first: it caps the maths threads before numpy loads
import numpy as np

SEEDS, FOLDS = (0, 1, 2), 5
LAM = {'small': 100, '1m': 300}  # EASE settings the showcase picked most often
rng_ci = np.random.default_rng(0)


def models(X, d):
    """Film-to-film weights learned from the training viewers' likes X; a viewer's scores are likes @ weights."""
    lam = LAM[d.name]
    near = t.knn(d.content.T, 20)
    return {'content (5 nearest)': t.knn(d.content.T, 5), 'EASE': t.ease_weights(X, lam),
            'EASE + content': t.ease_weights(X, 300, 0.03 * near)}


def folds(n, seed):
    f = np.random.default_rng(seed).permutation(n) % FOLDS
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(FOLDS)]


def shuffled_rank(L, rng):
    """Random order of each viewer's own likes: 0, 1, 2..., with -1 for films not liked."""
    r = np.where(L > 0, rng.random(L.shape), 2).argsort(1).argsort(1)
    return np.where(L > 0, r, -1)


def score(S, hide, truth):
    return t.ndcg(t.top_k(S, hide), truth)


class Book:
    """Per-viewer results, averaged over seeds before the interval is taken over viewers."""
    def __init__(self, n):
        self.n, self.x = n, {}

    def add(self, name, seed, who, values):
        self.x.setdefault(name, np.full((len(SEEDS), self.n), np.nan))[seed, who] = values

    def show(self, base):
        for name, x in self.x.items():
            ok = ~np.isnan(x).all(0)
            gap = np.nanmean((x - self.x[base])[:, ok], 0)
            gap = gap[~np.isnan(gap)]
            lo, hi = np.percentile(gap[rng_ci.integers(0, len(gap), (1000, len(gap)))].mean(1), [2.5, 97.5])
            print(f'| {name} | {np.nanmean(x):.3f} | {gap.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | '
                  + ' '.join(f'{v:.3f}' for v in np.nanmean(x, 1)) + ' |')


def head(title, base):
    print(f'\n### {title}\n\n| | score | minus {base}, 95% CI | per seed |\n|---|---|---|---|')


def picks(data):
    """How many films must a new viewer pick? Same hidden likes for every number of picks."""
    for d in data:
        X, b = d.matrix(slice(None)), Book(d.nu)
        for s in SEEDS:
            for train, new in folds(d.nu, s):
                new = new[X[new].sum(1) >= 15]
                r = shuffled_rank(X[new], np.random.default_rng(s))
                hide, truth = (r >= 0) & (r < 10), (r >= 10).astype(np.float32)
                b.add('popularity', s, new, score(np.broadcast_to(X[train].sum(0), r.shape), hide, truth))
                for name, W in models(X[train], d).items():
                    for n in (1, 2, 3, 5, 10):
                        S = ((r >= 0) & (r < n)) @ W
                        b.add(f'{name}, {n} picks', s, new, score(S, hide, truth))
                        if name == 'EASE + content':   # equal parts, not tuned
                            b.add(f'{name} + popularity, {n} picks', s, new,
                                  score(t.zscore(S) + t.zscore(X[train].sum(0)[None]), hide, truth))
        head(f'{d.name}: number of picks (viewers with 15+ likes)', 'popularity')
        b.show('popularity')


def exam(data, asks=10):
    """Adaptive testing: which 10 films should we ask a new viewer about? Half of their likes stay hidden.

    Unfair to the '"no" counts too' rows: a hidden like that gets asked about is answered "no".
    """
    for d in data:
        X, b, hits = d.matrix(slice(None)), Book(d.nu), Book(d.nu)
        for s in SEEDS:
            for train, new in folds(d.nu, s):
                r = shuffled_rank(X[new], np.random.default_rng(s))
                half = X[new].sum(1, keepdims=True) // 2
                known, truth = ((r >= 0) & (r < half)).astype(float), (r >= half).astype(np.float32)
                T, mu = X[train], X[train].mean(0)
                W = t.ease_weights(T, LAM[d.name])
                C = np.cov(T.T) + 1e-6 * np.eye(d.ni)
                sets, left = {}, C.copy()
                sets['random films'] = np.random.default_rng(s).choice(d.ni, asks, replace=False)
                sets['most popular films'] = np.argsort(-mu)[:asks]
                best = []
                for _ in range(asks):              # the film whose answer removes most uncertainty about all others
                    i = int(np.argmax((left ** 2).sum(0) / (left.diagonal() + 0.05)))
                    best.append(i)
                    left -= np.outer(left[:, i], left[i]) / (left[i, i] + 0.05)
                sets['most informative films'] = np.array(best)
                b.add('ask nothing (popularity)', s, new, score(np.broadcast_to(mu, known.shape), known, truth))
                for name, q in sets.items():
                    x = known[:, q]
                    b.add(f'{name}, likes only (EASE)', s, new, score(x @ W[q] + 1e-6 * mu, known, truth))
                    G = np.linalg.solve(C[np.ix_(q, q)] + 0.05 * np.eye(asks), C[q])
                    b.add(f'{name}, "no" counts too', s, new, score(mu + (x - mu[q]) @ G, known, truth))
                    hits.add(name, s, new, x.sum(1))
                x, asked, row = np.zeros_like(known), np.zeros(known.shape, bool), np.arange(len(new))
                for _ in range(asks):              # ask each viewer about their own current best guess
                    i = np.where(asked, -np.inf, x @ W + 1e-3 * mu).argmax(1)
                    asked[row, i] = True
                    x[row, i] = known[row, i]
                b.add('personal follow-ups, likes only (EASE)', s, new, score(x @ W + 1e-6 * mu, known, truth))
                hits.add('personal follow-ups', s, new, x.sum(1))
        head(f'{d.name}: 10 questions', 'ask nothing')
        b.show('ask nothing (popularity)')
        print('\nQuestions answered "liked it", of 10:',
              ', '.join(f'{n} {np.nanmean(v):.1f}' for n, v in hits.x.items()))


def fame(data):
    """Is it taste or fame? Films only compete with films about as popular as themselves."""
    for d in data:
        X = d.matrix(slice(None))
        books = {k: Book(d.nu) for k in ('top 10% most liked', 'next 30%', 'least liked 60%')}
        for s in SEEDS:
            for train, new in folds(d.nu, s):
                r = shuffled_rank(X[new], np.random.default_rng(s))
                half = X[new].sum(1, keepdims=True) // 2
                known, truth = (r >= 0) & (r < half), (r >= half).astype(np.float32)
                pop = X[train].sum(0)
                place = np.argsort(np.argsort(-pop, kind='stable')) / d.ni
                S = {'popularity': np.broadcast_to(pop, r.shape), 'random': t.chance(r, d, s)}
                S |= {n: known @ W for n, W in models(X[train], d).items()}
                for band, (lo, hi) in zip(books, ((0, .1), (.1, .4), (.4, 1.01))):
                    out = ~((place >= lo) & (place < hi))
                    for name, v in S.items():
                        books[band].add(name, s, new, score(v, known | out, truth * ~out))
        for band, b in books.items():
            head(f'{d.name}: {band}', 'content')
            b.show('content (5 nearest)')


def transfer(data):
    """Does taste learned from one group of viewers work for another? Films both sets have."""
    for d, other in (data, data[::-1]):
        both = np.intersect1d(d.rows, other.rows)
        here, there = np.searchsorted(d.rows, both), np.searchsorted(other.rows, both)
        X, Y, b = d.matrix(slice(None))[:, here], other.matrix(slice(None))[:, there], Book(d.nu)
        near = t.knn(d.content.T[np.ix_(here, here)], 5)
        far = t.ease_weights(Y, LAM[other.name])
        for s in SEEDS:
            for train, new in folds(d.nu, s):
                new = new[X[new].sum(1) >= 4]
                r = shuffled_rank(X[new], np.random.default_rng(s))
                half = X[new].sum(1, keepdims=True) // 2
                known, truth = (r >= 0) & (r < half), (r >= half).astype(np.float32)
                for name, v in {'content (5 nearest)': known @ near,
                                'popularity, own group': np.broadcast_to(X[train].sum(0), r.shape),
                                'popularity, other group': np.broadcast_to(Y.sum(0), r.shape),
                                'EASE, own group': known @ t.ease_weights(X[train], LAM[d.name]),
                                'EASE, other group': known @ far}.items():
                    b.add(name, s, new, score(v, known, truth))
        head(f'viewers from {d.name}, {len(both)} shared films (other group: {other.name})', 'EASE, own group')
        b.show('EASE, own group')


def pairs(data):
    """Movie night: one list for two strangers. Voting rules, judged by the average and by the less happy viewer."""
    for d in data:
        X, mean, worst = d.matrix(slice(None)), Book(d.nu), Book(d.nu)
        for s in SEEDS:
            for train, new in folds(d.nu, s):
                new = new[:len(new) // 2 * 2]
                r = shuffled_rank(X[new], np.random.default_rng(s))
                half = X[new].sum(1, keepdims=True) // 2
                known, truth = (r >= 0) & (r < half), (r >= half).astype(np.float32)
                S = t.zscore(known @ t.ease_weights(X[train], LAM[d.name]))
                a, b = S[::2], S[1::2]
                R = [1 / (60 + t.ranks(v)) for v in (a, b)]
                rules = {"only the first viewer's list": a, 'average score': a + b, 'least misery (lower score)':
                         np.minimum(a, b), 'rank vote (fusion)': R[0] + R[1],
                         'popularity': np.broadcast_to(X[train].sum(0), a.shape)}
                hide = known[::2] | known[1::2]
                for name, v in rules.items():
                    both = np.array([score(v, hide, truth[::2] * ~hide), score(v, hide, truth[1::2] * ~hide)])
                    mean.add(name, s, new[::2], both.mean(0))
                    worst.add(name, s, new[::2], both.min(0))
        for title, b in (('both viewers, average', mean), ('the less happy viewer', worst)):
            head(f'{d.name}: {title}', 'average score')
            b.show('average score')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('idea', choices=['picks', 'exam', 'fame', 'transfer', 'pairs'])
    p.add_argument('--small', required=True)
    p.add_argument('--one', required=True)
    a = p.parse_args()
    globals()[a.idea]([t.Data('small', a.small), t.Data('1m', a.one)])
