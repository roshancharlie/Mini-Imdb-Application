"""Autocomplete benchmark: noisy queries built from real titles. Run: python -m eval.eval_search"""
import random
import time
from pathlib import Path

import numpy as np

from mini_imdb.data.catalog import load_catalog
from mini_imdb.search.autocomplete import TitleIndex, fold

KEYBOARD = ('qwertyuiop', 'asdfghjkl', 'zxcvbnm')


def neighbour(ch, rng):
    for row in KEYBOARD:
        if ch in row:
            i = row.index(ch)
            return rng.choice(row[max(i - 1, 0):i] + row[i + 1:i + 2])
    return rng.choice('abcdefghijklmnopqrstuvwxyz')


def typo(s, rng):
    i = rng.randrange(1, len(s) - 1)
    op = rng.choice(['insert', 'delete', 'substitute', 'transpose', 'keyboard'])
    if op == 'insert':
        return s[:i] + rng.choice('abcdefghijklmnopqrstuvwxyz') + s[i:]
    if op == 'delete':
        return s[:i] + s[i + 1:]
    if op == 'substitute':
        return s[:i] + rng.choice('abcdefghijklmnopqrstuvwxyz') + s[i + 1:]
    if op == 'transpose':
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    return s[:i] + neighbour(s[i], rng) + s[i + 1:]


def make_queries(cat, seed, per_kind=300):
    """[(kind, query, target title)], targets drawn in proportion to popularity when ratings exist."""
    rng = random.Random(seed)
    titles = list(cat.title)
    weights = np.ones(len(titles))
    ratings = Path(__file__).resolve().parents[1] / 'data' / 'ratings.parquet'
    if ratings.exists():
        import pandas as pd
        votes = pd.read_parquet(ratings).drop_duplicates('id').set_index('id').num_votes
        weights = np.sqrt(votes.reindex(cat.id).fillna(0).to_numpy() + 1)

    def draw(ok, make):
        pool = [i for i, t in enumerate(titles) if ok(t)]
        return [(make(titles[i]), titles[i]) for i in rng.choices(pool, weights=weights[pool], k=per_kind)]

    ascii_long = lambda t: t.isascii() and len(t) >= 6
    kinds = {
        'exact': draw(ascii_long, str.lower),
        'prefix': draw(ascii_long, lambda t: t.lower()[:rng.randint(3, 8)]),
        'typo': draw(ascii_long, lambda t: typo(t.lower(), rng)),
        'typo_prefix': draw(lambda t: t.isascii() and len(t) >= 10, lambda t: typo(t.lower()[:rng.randint(6, 10)], rng)),
        'no_the': draw(lambda t: t.startswith('The ') and len(t) >= 9, lambda t: t.lower()[4:]),
        'no_space': draw(lambda t: ascii_long(t) and (' ' in t or '-' in t), lambda t: t.lower().replace(' ', '').replace('-', '')),
        'word_order': draw(lambda t: t.isascii() and len(t.split()) >= 2, lambda t: ' '.join(reversed(t.lower().split()))),
    }
    return [(k, q, t) for k, qs in kinds.items() for q, t in qs]


def evaluate(search, queries):
    """search(query) -> ranked titles. Returns {kind: (hit@1, hit@5, MRR@10)} and latencies in ms."""
    out, ms = {}, []
    for kind, query, target in queries:
        start = time.perf_counter()
        found = search(query)
        ms.append((time.perf_counter() - start) * 1000)
        rank = next((r for r, t in enumerate(found, 1) if fold(t) == fold(target)), 0)
        out.setdefault(kind, []).append((rank == 1, 0 < rank <= 5, 1 / rank if rank else 0))
    return {k: np.mean(v, axis=0) for k, v in out.items()}, np.array(ms)


def report(name, search, cat):
    for seed in (0, 1):
        scores, ms = evaluate(search, make_queries(cat, seed))
        mean = np.mean(list(scores.values()), axis=0)
        print(f'{name} seed={seed}  hit@1={mean[0]:.3f} hit@5={mean[1]:.3f} mrr={mean[2]:.3f}  '
              f'p50={np.median(ms):.1f}ms p95={np.percentile(ms, 95):.1f}ms')
        print('   ' + '  '.join(f'{k} {v[0]:.2f}/{v[1]:.2f}' for k, v in scores.items()))


def main():
    cat = load_catalog()
    titles, folded = cat.title.tolist(), [fold(t) for t in cat.title]
    index = TitleIndex(cat)
    title_of = dict(zip(cat.id, titles))

    def prefix(query):
        q = fold(query)
        return [t for t, f in zip(titles, folded) if f.startswith(q)][:10]

    report('prefix-baseline', prefix, cat)
    report('TitleIndex', lambda q: [title_of[i] for i, _ in index.suggest(q)], cat)


if __name__ == '__main__':
    main()
