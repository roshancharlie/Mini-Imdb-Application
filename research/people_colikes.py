"""Do people who like film A also like a film from ANOTHER industry that shares an actor or director with it,
more than an equally popular film of that industry and era with nobody in common?

Usage: python research/people_colikes.py --movielens <ml-32m dir>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from people_common import load_catalog, titles
from eval_recommender import ground_truth

args = argparse.ArgumentParser()
args.add_argument('--movielens', type=Path, required=True)
ml = args.parse_args().movielens

cat = load_catalog()
cand, _, _, _ = ground_truth(ml, cat)
t = titles().set_index('id').reindex(cat.id.iloc[cand])

# users x candidate films, rated >= 4 (the same key ground_truth joins on)
movies = pd.read_csv(ml / 'movies.csv')
from mini_imdb.data.catalog import norm_title  # noqa: E402
year = movies.title.str.extract(r'\((\d{4})\)\s*$')[0]
name = movies.title.str.replace(r'\s*\(\d{4}\)\s*$', '', regex=True).str.replace(r'\s*\(.*?\)\s*$', '', regex=True)
movies['key'] = name.map(norm_title) + '|' + year.fillna('') + '|Movie'
movies = movies[name.map(norm_title) != ''].drop_duplicates('key')
column = pd.Series(np.arange(len(cand)), index=cat.key.iloc[cand].map(movies.set_index('key').movieId).astype(int))
r = pd.read_csv(ml / 'ratings.csv', usecols=['userId', 'movieId', 'rating'])
r = r[(r.rating >= 4) & r.movieId.isin(column.index)]
users = pd.factorize(r.userId)[0]
U = csr_matrix((np.ones(len(r), np.float32), (users, column.loc[r.movieId])), shape=(users.max() + 1, len(cand)))
co = (U.T @ U).toarray()
likes = co.diagonal().copy()
N = U.shape[0]

industry = t.industry.fillna('Unknown').to_numpy()
years = cat.year.iloc[cand].to_numpy()
who = [set() if pd.isna(c) is True else c | d for c, d in
       zip((x if isinstance(x, set) else set() for x in t.cast_ids),
           (x if isinstance(x, set) else set() for x in t.director_ids))]
known = (industry != 'Unknown') & (likes >= 50)
films_of = {}
for i in np.flatnonzero(known):
    for p in sorted(who[i]):
        films_of.setdefault(p, []).append(i)
pairs = {}                                       # (a, b) -> one shared person
for p, films in films_of.items():
    for a in films:
        for b in films:
            if a != b:
                pairs.setdefault((a, b), p)


def lift(a, b):
    return np.log2((co[a, b] + 0.5) * N / (likes[a] * likes[b] + 0.5 * N))


genres = [set(g) for g in cat.genres.iloc[cand]]


def control(a, b, rng):
    """A film like b (industry, +-5 years, similar fans, as many genres in common with a) sharing nobody with a."""
    m = known & (industry == industry[b]) & (np.abs(years - years[b]) <= 5)
    m &= np.abs(np.log(np.maximum(likes, 1) / likes[b])) <= np.log(1.5)
    m[[a, b]] = False
    overlap = len(genres[a] & genres[b])
    pool = [c for c in np.flatnonzero(m) if not who[a] & who[c] and len(genres[a] & genres[c]) == overlap]
    return rng.choice(pool, min(20, len(pool)), replace=False) if pool else None


def summarise(label, chosen):
    rng = np.random.default_rng(0)
    rows = []
    for (a, b), p in chosen:
        c = control(a, b, rng)
        if c is None:
            continue
        rows.append((p, lift(a, b), np.mean([lift(a, x) for x in c]), co[a, b] / likes[a],
                     np.mean(co[a, c] / likes[a])))
    d = pd.DataFrame(rows, columns=['person', 'lift', 'control', 'p', 'p_control'])
    if len(d) < 30:
        print(f'| {label} | {len(d)} | {d.person.nunique()} | underpowered | | | |')
        return
    # bootstrap over people: pairs from one filmography are not independent
    g = d.assign(diff=d.lift - d.control).groupby('person')['diff'].agg(['sum', 'count']).to_numpy()
    pick = rng.integers(0, len(g), (2000, len(g)))
    boot = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    diff = (d.lift - d.control).mean()
    print(f'| {label} | {len(d)} | {d.person.nunique()} | {d.p.mean():.1%} vs {d.p_control.mean():.1%} '
          f'| {2 ** diff:.2f}x | [{2 ** lo:.2f}, {2 ** hi:.2f}] | {(d.lift > d.control).mean():.0%} |')


print(f'{N} users, {known.sum()} films with >= 50 fans and a known industry\n')
print('| pairs (A -> B share a person) | pairs | people | P(like B given like A): shared vs control '
      '| lift ratio (geometric) | 95% CI | pairs beating control |\n|---|---|---|---|---|---|---|')
items = sorted(pairs.items())
cross = [x for x in items if industry[x[0][0]] != industry[x[0][1]]]
same = [x for x in items if industry[x[0][0]] == industry[x[0][1]]]
pick = np.random.default_rng(1)
sample = lambda xs, n=8000: xs if len(xs) <= n else [xs[i] for i in sorted(pick.choice(len(xs), n, replace=False))]  # noqa: E731
summarise('same industry (reference)', sample(same))
summarise('cross industry, all', sample(cross))
directors = [set() if not isinstance(x, set) else x for x in t.director_ids]
summarise('cross industry, shared person is the director of both',
          [((a, b), min(directors[a] & directors[b])) for (a, b), _ in cross if directors[a] & directors[b]])
summarise('cross industry, exactly one person shared', sample([x for x in cross if len(who[x[0][0]] & who[x[0][1]]) == 1]))
named = [x for x in cross if not any(industry[i].startswith('Other') for i in x[0])]
summarise('cross industry, named industries only', sample(named))
summarise('named industries only, exactly one person shared',
          sample([x for x in named if len(who[x[0][0]] & who[x[0][1]]) == 1]))
by = {}
for x in cross:
    by.setdefault((industry[x[0][0]], industry[x[0][1]]), []).append(x)
for (a, b), xs in sorted(by.items(), key=lambda kv: -len(kv[1]))[:12]:
    summarise(f'{a} -> {b}', sample(xs, 3000))
