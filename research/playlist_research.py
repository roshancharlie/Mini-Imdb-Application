"""Playlist solvers on the objective of playlist._pick. Run: python -m research.playlist_research [--sets 200]

The original benchmark is not in git, so this is a reconstruction. Budget use = minutes / budget,
quality-minutes (q_per_budget) = sum(quality_scores x minutes) / budget, genres = distinct genres.
Needs data/index, data/ratings.parquet and data/models/mood.parquet.
"""
import argparse
import random
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations

import numpy as np
import pandas as pd

from mini_imdb.data.catalog import load_catalog
from mini_imdb.data.ratings import load_ratings
from mini_imdb.recommend import playlist
from mini_imdb.recommend.quality import quality_scores
from mini_imdb.recommend.similar import Recommender
from mini_imdb.reviews.mood import mood_scores

BUDGET, PEN = 360, playlist._REPEAT_PENALTY


class Problem:
    """One seed set's pool; a solution is a set of pool positions, valued exactly as _pick values it."""

    def __init__(self, pool, score, minutes, genres):
        self.rows = pool
        self.m = [int(minutes[i]) for i in pool]
        self.s = [float(score[i]) for i in pool]
        self.g = [genres[i] for i in pool]
        n = len(pool)
        self.rep = np.array([[len(a & b) / max(1, len(a | b)) for b in self.g] for a in self.g]).reshape(n, n)

    def value(self, picks):
        total, done = 0.0, []
        for i in sorted(picks):
            total += self.s[i] * (1 - PEN * max((self.rep[i, j] for j in done), default=0)) * self.m[i]
            done.append(i)
        return total

    def varied(self, picks):
        return len(picks) < 3 or len(set().union(*(self.g[i] for i in picks))) > 1

    def fitness(self, picks):
        return self.value(picks) if self.varied(picks) else 0.0

    def fill(self, picks, order):
        picks, used = set(picks), sum(self.m[i] for i in picks)
        for i in order:
            if i not in picks and used + self.m[i] <= BUDGET:
                picks.add(i)
                used += self.m[i]
        return frozenset(picks)


def greedy(p, rng):
    return p.fill((), range(len(p.m)))


def knapsack(p, rng):
    """Exact 0/1 knapsack on score x minutes, no genre penalty."""
    best = [(0.0, ())] * (BUDGET + 1)
    for i, m in enumerate(p.m):
        for b in range(BUDGET, m - 1, -1):
            v = best[b - m][0] + p.s[i] * m
            if v > best[b][0]:
                best[b] = (v, best[b - m][1] + (i,))
    return frozenset(best[BUDGET][1])


def beam(p, rng):
    n = range(len(p.rows))
    rows = playlist._pick(list(n), p.s, p.m, dict(enumerate(p.g)), BUDGET)
    return frozenset(rows)


def exact(p, rng, start=frozenset()):
    """Branch and bound. Scores fall along the pool and a penalty only grows as films are added, so filling the
    remaining minutes (fractionally) with today's penalised scores bounds every completion."""
    s, m = np.array(p.s), np.array(p.m)
    best = [p.fitness(start), start]

    def go(k, picks, used, value, worst):
        if value > best[0] and p.varied(picks):
            best[0], best[1] = value, frozenset(picks)
        room = BUDGET - used
        dens = s[k:] * (1 - PEN * worst[k:])
        ok = m[k:] <= room
        idx = np.flatnonzero(ok)
        if not len(idx):
            return
        order = idx[np.argsort(-dens[idx], kind='stable')]
        cum = np.cumsum(m[k:][order])
        take = np.minimum(m[k:][order], np.maximum(room - (cum - m[k:][order]), 0))
        if value + float(dens[order] @ take) <= best[0] + 1e-9:
            return
        for off in idx:
            i = k + int(off)
            go(i + 1, picks + [i], used + p.m[i], value + p.s[i] * (1 - PEN * worst[i]) * p.m[i],
               np.maximum(worst, p.rep[i]))

    go(0, [], 0, 0.0, np.zeros(len(p.m)))
    return best[1]


def _shuffled(rng, n):
    order = list(range(n))
    rng.shuffle(order)
    return order


def genetic(p, rng, pop=60, generations=60, elite=4, mutate=0.4):
    n = len(p.m)
    people = [greedy(p, rng)] + [p.fill((), _shuffled(rng, n)) for _ in range(pop - 1)]
    fit = {x: p.fitness(x) for x in people}
    for _ in range(generations):
        people.sort(key=lambda x: -fit[x])
        children = people[:elite]
        while len(children) < pop:
            a, b = (max(rng.sample(people, 3), key=fit.get) for _ in range(2))
            genes = list(a | b)
            rng.shuffle(genes)
            child = set(p.fill((), genes))
            if child and rng.random() < mutate:
                child.remove(rng.choice(sorted(child)))
                child = p.fill(child, _shuffled(rng, n))
            child = p.fill(child, _shuffled(rng, n))
            fit.setdefault(child, p.fitness(child))
            children.append(child)
        people = children
    return max(people, key=fit.get)


def anneal(p, rng, steps=5000, hot=0.05, cold=0.001):
    """Drop 1-2 films, refill at random; Metropolis on the relative change, geometric cooling."""
    n = len(p.m)
    cur = best = greedy(p, rng)
    cur_v = best_v = p.fitness(cur)
    scale = best_v or 1.0
    for step in range(steps):
        t = hot * (cold / hot) ** (step / steps)
        keep = sorted(cur)
        for _ in range(rng.randint(1, 2)):
            if keep:
                keep.remove(rng.choice(keep))
        new = p.fill(keep, _shuffled(rng, n))
        v = p.fitness(new)
        if v >= cur_v or rng.random() < np.exp((v - cur_v) / scale / t):
            cur, cur_v = new, v
            if v > best_v:
                best, best_v = new, v
    return best


METHODS = {'greedy': greedy, 'knapsack': knapsack, 'beam (current)': beam, 'genetic': genetic,
           'annealing': anneal, 'exact (B&B)': exact}


def hill(p, picks, q):
    """Hill number of order q over genres; each film's minutes are split equally among its genres."""
    share = {}
    for i in picks:
        for g in p.g[i]:
            share[g] = share.get(g, 0) + p.m[i] / len(p.g[i])
    x = np.array(list(share.values())) / (sum(share.values()) or 1)
    if not len(x):
        return 0.0
    return float(len(x)) if q == 0 else float(np.exp(-(x * np.log(x)).sum())) if q == 1 else float(1 / (x ** 2).sum())


def arc_error(order, minutes, intensity):
    """RMSE to rise-peak-resolve: 0 at the start, 1 at 70% of the night, 0.3 at the end; intensity 0..1 per list."""
    m, y = np.array([minutes[i] for i in order]), np.array([intensity[i] for i in order])
    y = (y - y.min()) / (np.ptp(y) or 1)
    mid = (np.cumsum(m) - m / 2) / m.sum()
    return float(np.sqrt(np.mean((y - np.interp(mid, [0, 0.7, 1], [0, 1, 0.3])) ** 2)))


_ctx = {}


def context():
    if not _ctx:
        cat = load_catalog()
        _ctx.update(cat=cat, rec=Recommender.load(), quality=quality_scores(cat), moods=mood_scores(cat))
    return _ctx


def run_one(job):
    seed, number, seed_ids = job
    c = context()
    cat, captured, real = c['cat'], {}, playlist._pick

    def spy(pool, score, minutes, genres, budget):
        captured['args'] = pool, score, minutes, genres
        captured['rows'] = real(pool, score, minutes, genres, budget)
        return captured['rows']

    playlist._pick = spy
    try:
        plan = playlist.weekend_playlist(seed_ids, rec=c['rec'], quality=c['quality'], moods=c['moods'])
    finally:
        playlist._pick = real
    p = Problem(*captured['args'])
    q = c['quality'].reindex(cat.id).to_numpy()
    rng = random.Random(seed * 100_000 + number)

    out, value = [], {}
    for name, solve in METHODS.items():
        start = time.perf_counter()
        picks = solve(p, rng)
        ms = (time.perf_counter() - start) * 1000
        value[name] = p.value(picks)
        minutes = sum(p.m[i] for i in picks)
        qm = sum(q[p.rows[i]] * p.m[i] for i in picks)
        assert minutes <= BUDGET
        out.append({'seed': seed, 'set': number, 'method': name, 'value': value[name], 'use': minutes / BUDGET,
                    'q_per_budget': qm / BUDGET, 'q_per_minute': qm / minutes,
                    'genres': hill(p, picks, 0), 'hill1': hill(p, picks, 1), 'hill2': hill(p, picks, 2), 'ms': ms})
    real_value = p.value([p.rows.index(i) for i in captured['rows']])
    assert abs(real_value - value['beam (current)']) < 1e-6
    for row in out:
        assert row['method'] in ('greedy', 'knapsack') or row['value'] <= value['exact (B&B)'] + 1e-6
        row['of_optimal'] = row['value'] / value['exact (B&B)']

    # pacing: the current _arc order of the beam's films, against every other order
    moods = c['moods'].set_index('id')
    ids = [d['id'] for d in plan]
    arc = None
    if len(ids) >= 3:
        m = {d['id']: d['minutes'] for d in plan}
        mo = moods.loc[ids]
        intensity = dict(zip(ids, (mo.tense + mo.dark + 1 - mo.light) / 3))
        errors = {o: arc_error(o, m, intensity) for o in permutations(ids)}
        arc = {'seed': seed, 'set': number, 'films': len(ids), 'current': errors[tuple(ids)],
               'random': float(np.mean(list(errors.values()))), 'best': min(errors.values())}
    return out, arc


def seed_sets(seed, n):
    """n random draws (uniform) of 3 movies that have an IMDb rating."""
    cat = load_catalog()
    rated = cat.id[(cat.type == 'Movie') & cat.id.isin(load_ratings().id)].to_numpy()
    rng = np.random.default_rng(seed)
    return [(seed, k, rng.choice(rated, 3, replace=False).tolist()) for k in range(n)]


def check_exact():
    """exact() against brute force on small random pools."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        score = sorted(rng.random(12), reverse=True)
        genres = [set(rng.choice(4, rng.integers(1, 3), replace=False)) for _ in range(12)]
        p = Problem(list(range(12)), score, rng.integers(60, 180, 12), genres)
        brute = max(p.fitness(c) for k in range(7) for c in combinations(range(12), k)
                    if sum(p.m[i] for i in c) <= BUDGET)
        assert abs(p.fitness(exact(p, None)) - brute) < 1e-9


def main():
    check_exact()
    args = argparse.ArgumentParser()
    args.add_argument('--sets', type=int, default=200)
    args.add_argument('--workers', type=int, default=8)
    args = args.parse_args()
    jobs = seed_sets(0, args.sets) + seed_sets(1, args.sets)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_one, jobs))
    runs = pd.DataFrame([r for out, _ in results for r in out])
    pd.set_option('display.width', 200)
    mean = runs.drop(columns='set').groupby(['method', 'seed'], sort=False).mean()
    print(mean.drop(columns=['value', 'ms']).round(3).to_string())
    print(runs.groupby('method', sort=False).ms.quantile([.5, .95, 1]).unstack().round(1).to_string())
    short = runs[runs.of_optimal < 1 - 1e-9].groupby('method', sort=False).size()
    print('runs below optimal, of', len(jobs), '\n', short.to_string())
    arcs = pd.DataFrame([a for _, a in results if a])
    print('playlists with 3+ films:', len(arcs))
    print(arcs.drop(columns='set').groupby('seed').mean().round(3).to_string())


if __name__ == '__main__':
    main()
