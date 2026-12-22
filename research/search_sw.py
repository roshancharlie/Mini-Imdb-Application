"""Smith-Waterman (keyboard substitution matrix) as TitleIndex's re-ranker. Run: python -m research.search_sw

Only _distances is replaced: shortlist, filters, popularity and bonuses stay. Weights are tuned on query
seeds 2 and 3 and reported on seeds 0 and 1 (the seeds of eval/eval_search.py).
"""
from itertools import product

import numpy as np

from eval.eval_search import evaluate, make_queries
from mini_imdb.data.catalog import load_catalog
from mini_imdb.search.autocomplete import TitleIndex, fold

MATCH = 2.0
ROWS = ('1234567890', 'qwertyuiop', 'asdfghjkl', 'zxcvbnm')


def keys_near():
    """Physical QWERTY neighbours, rows staggered (wider than the eval's same-row typo map)."""
    at = {c: (r, i + 0.5 * r) for r, row in enumerate(ROWS) for i, c in enumerate(row)}
    return {(a, b) for a, (r, x) in at.items() for b, (s, y) in at.items()
            if a != b and abs(r - s) <= 1 and abs(x - y) <= 1}


class SWIndex(TitleIndex):
    gap, near, far, scale, swap = 1.0, -0.5, -1.0, 2.0, 0.0

    def setup(self, **weights):
        self.__dict__.update(weights)
        n = len(self.alphabet) + 1
        self.sub = np.full((n, n), self.far, np.float32)
        for a, b in keys_near():
            if a in self.alphabet and b in self.alphabet:
                self.sub[self.alphabet[a], self.alphabet[b]] = self.near
        np.fill_diagonal(self.sub, MATCH)
        self.sub[0] = self.sub[:, 0] = -100  # padding and characters no title has

    def _distances(self, query, rows):
        """Lost alignment score, in units of `scale`, for (anchored at the title start, local)."""
        codes = self.codes[rows][:, :self.lengths[rows].max()]
        n, width = codes.shape
        g, m = np.float32(self.gap), len(query)
        ramp = g * np.arange(width + 1, dtype=np.float32)
        q = [self.alphabet.get(c, 0) for c in query]
        # H[0]: anchored (no floor, gaps before the title start cost); H[1]: Smith-Waterman
        previous = np.zeros((2, n, width + 1), np.float32)
        previous[0] = -ramp
        before, best = previous, np.zeros((2, n), np.float32)
        best[0] = -g * m
        for i, c in enumerate(q):
            h = np.empty_like(previous)
            h[0, :, 0], h[1, :, 0] = -g * (i + 1), 0
            np.maximum(previous[:, :, :-1] + self.sub[c][codes], previous[:, :, 1:] - g, out=h[:, :, 1:])
            if self.swap and i and width > 1:  # Damerau: 'ab' typed as 'ba' costs `swap`
                crossed = (codes[:, :-1] == c) & (codes[:, 1:] == q[i - 1])
                jump = np.where(crossed, before[:, :, :-2] + 2 * MATCH - self.swap, -np.inf)
                np.maximum(h[:, :, 2:], jump, out=h[:, :, 2:])
            np.maximum(h[1], 0, out=h[1])
            h = np.maximum.accumulate(h + ramp, axis=2) - ramp  # gaps along the title
            np.maximum(best, h.max(axis=2), out=best)
            before, previous = previous, h
        lost = (MATCH * m - best) / self.scale
        return lost[0], lost[1]


def run(index, title_of, seed, per_kind=300):
    scores, ms = evaluate(lambda q: [title_of[i] for i, _ in index.suggest(q)], make_queries(index.cat, seed, per_kind))
    return np.mean(list(scores.values()), axis=0), scores, np.percentile(ms, 95)


def check(index):
    q = fold(index.cat.title.iat[0])
    anchored, local = index._distances(q, np.array([0]))
    assert anchored[0] == local[0] == 0, 'an exact match must lose nothing'


def main():
    cat = load_catalog()
    title_of = dict(zip(cat.id, cat.title))
    current, sw = TitleIndex(cat), SWIndex(cat)
    current.cat = sw.cat = cat
    best = {}
    for gap, near, scale, swap in product((0.5, 1, 2), (0.0, -0.5), (1.5, 2, 3), (0.0, 1.5)):
        sw.setup(gap=gap, near=near, scale=scale, swap=swap)
        mrr = np.mean([run(sw, title_of, seed, 100)[0][2] for seed in (2, 3)])
        name = 'SW + transpositions' if swap else 'SW'
        if mrr > best.get(name, (0,))[0]:
            best[name] = mrr, dict(gap=gap, near=near, scale=scale, swap=swap)
    print('tuned', best)
    rows = [('edit distance (current)', current, None)] + [(k, sw, v[1]) for k, v in best.items()]
    for seed in (0, 1):
        for name, index, weights in rows:
            if weights:
                index.setup(**weights)
                check(index)
            (h1, h5, mrr), kinds, p95 = run(index, title_of, seed)
            print(f'{name} seed={seed} hit@1={h1:.3f} hit@5={h5:.3f} mrr={mrr:.3f} p95={p95:.1f}ms')
            print('   ' + '  '.join(f'{k} {v[0]:.2f}/{v[1]:.2f}' for k, v in kinds.items()))


if __name__ == '__main__':
    main()
