"""Content-only next-film prediction, judged on MovieLens 32M histories (research use; data never committed).

Questions:
 1. Is a MovieLens rating history a watch sequence, or bulk rating at sign-up?
 2. Does what people rate change with the hour of day (morning / afternoon / evening)?
 3. From a user's liked films so far, which content-only scorer best ranks the next liked film:
    last film only, plain mean, recency-decayed mean (forgetting curve), best match (max-sim), plus a "newer" term?

Every scorer uses only film content (the shipped word-count + embedding + year similarity). Ratings only judge.
Tuned on half of the users, reported on the other half, two user splits, bootstrap 95% CIs.

    python -m research.sequence_content --movielens data/raw/movielens/ml-32m
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mini_imdb.data.catalog import load_catalog, norm_title  # noqa: E402
from mini_imdb.recommend.similar import Recommender  # noqa: E402

K = 10
LAST = 3          # predict each test user's last LAST liked films, one at a time
MIN_HISTORY = 5
GENRES = ['Comedy', 'Drama', 'Action', 'Horror', 'Romance', 'Thriller', 'Children', 'Animation', 'Documentary']


def say(line=''):
    print(line, flush=True)
    OUT.append(line)


OUT = []


def ci(x, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, (1000, len(x))).mean(1)
    return x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def load(ml_dir: Path, cat):
    ml = pd.read_csv(ml_dir / 'movies.csv')
    ml['year'] = ml.title.str.extract(r'\((\d{4})\)\s*$')[0]
    name = ml.title.str.replace(r'\s*\(\d{4}\)\s*$', '', regex=True).str.replace(r'\s*\(.*?\)\s*$', '', regex=True)
    ml['key'] = name.map(norm_title) + '|' + ml.year.fillna('') + '|Movie'
    ml = ml[name.map(norm_title) != ''].drop_duplicates('key')
    row_of = pd.Series(np.arange(len(cat)), index=cat.key).groupby(level=0).first()
    ml['row'] = ml.key.map(row_of)
    r = pd.read_csv(ml_dir / 'ratings.csv', dtype={'userId': np.int32, 'movieId': np.int32, 'rating': np.float32,
                                                    'timestamp': np.int64})
    return ml, r


def sequence_check(r):
    say('## 1. Is a rating history a watch sequence?')
    r = r.sort_values(['userId', 'timestamp'])
    first = r.groupby('userId').timestamp.transform('min')
    gap = r.groupby('userId').timestamp.diff()
    say(f'- ratings given within 24 h of the user\'s first rating: {(r.timestamp - first < 86400).mean():.1%}')
    say(f'- consecutive ratings less than 60 s apart: {(gap < 60).mean():.1%}; '
        f'more than a day apart: {(gap > 86400).mean():.1%}')
    days = r.groupby('userId').timestamp.agg(lambda t: (t.max() - t.min()) / 86400)
    say(f'- users whose whole history spans under one day: {(days < 1).mean():.1%}')
    return days


def hour_check(r, ml):
    say('\n## 2. Does what people rate change with the hour?')
    say('MovieLens stores UTC rating times and no time zone, and a rating time is not a watch time.')
    genres = ml.set_index('movieId').genres.str.split('|')
    liked = r[r.rating >= 4]
    hour = pd.to_datetime(liked.timestamp, unit='s').dt.hour
    share = pd.DataFrame({g: liked.movieId.map(genres).map(lambda x, g=g: isinstance(x, list) and g in x) for g in GENRES})
    by_hour = share.groupby(hour.values).mean()
    overall = share.mean()
    spread = (by_hour.max() - by_hour.min()) / overall
    say('| genre | share of liked films | lowest hour share | highest hour share | spread vs mean |')
    say('|---|---|---|---|---|')
    for g in GENRES:
        say(f'| {g} | {overall[g]:.3f} | {by_hour[g].min():.3f} | {by_hour[g].max():.3f} | {spread[g]:.0%} |')
    say(f'- ratings per UTC hour, fewest vs most: {hour.value_counts().min():,} vs {hour.value_counts().max():,}')


def histories(r, ml, min_history=MIN_HISTORY):
    """{user: (catalogue rows, years of rating)} of liked films in time order, catalogue films only."""
    row = ml.set_index('movieId').row
    liked = r[(r.rating >= 4)].assign(row=lambda d: d.movieId.map(row)).dropna(subset=['row'])
    liked = liked.sort_values(['userId', 'timestamp'])
    out = {}
    for u, g in liked.groupby('userId'):
        if len(g) >= min_history + LAST:
            out[u] = (g.row.to_numpy(int), pd.to_datetime(g.timestamp, unit='s').dt.year.to_numpy())
    return out


def evaluate(S, years, hist, users, scorer):
    """nDCG@10 of the next liked film, for each of each user's last LAST films."""
    gains = []
    for u in users:
        rows, when = hist[u]
        for t in range(len(rows) - LAST, len(rows)):
            past, target = rows[:t], rows[t]
            s = scorer(S, past, years, when[t])
            s[past] = -np.inf
            rank = (s > s[target]).sum()
            gains.append(1 / np.log2(rank + 2) if rank < K else 0.0)
    return np.array(gains)


def scorer(kind, half_life=None, newer=0.0, tau=5.0):
    def score(S, past, years, now):
        if kind == 'last':
            s = S[:, past[-1]].copy()
        elif kind == 'mean':
            s = S[:, past].mean(1)
        elif kind == 'decay':
            w = 0.5 ** (np.arange(len(past))[::-1] / half_life)
            s = S[:, past] @ (w / w.sum())
        elif kind == 'max':
            s = S[:, past[-50:]].max(1)
        elif kind == 'decay+max':
            w = 0.5 ** (np.arange(len(past))[::-1] / half_life)
            s = 0.5 * (S[:, past] @ (w / w.sum())) + 0.5 * S[:, past[-50:]].max(1)
        if newer:
            age = now - years
            s = s + newer * np.where(age >= 0, np.exp(-age / tau), 0.0)  # not yet released at rating time: no bonus
        return s
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--movielens', type=Path, default=ROOT / 'data' / 'raw' / 'movielens' / 'ml-32m')
    p.add_argument('--users', type=int, default=6000, help='sampled users per split half')
    args = p.parse_args()
    cat = load_catalog()
    ml, r = load(args.movielens, cat)
    days = sequence_check(r)
    hour_check(r, ml)

    say('\n## 3. Next liked film from content only')
    rec = Recommender.load()
    hist_all = histories(r, ml)
    rows = np.unique(np.concatenate([h[0] for h in hist_all.values()]))
    say(f'- {len(hist_all):,} users with {MIN_HISTORY + LAST}+ liked catalogue films; {len(rows):,} candidate films')
    S_full = rec.scores(rows)[rows]  # shipped similarity (with year bonus) between candidate films
    local = pd.Series(np.arange(len(rows)), index=rows)
    hist = {u: (local[h[0]].to_numpy(), h[1]) for u, h in hist_all.items()}
    years = rec.years[rows]
    long_users = {u for u in hist if days.get(u, 0) >= 30}  # histories spread over a month or more

    kinds = {'last film': ('last', None), 'mean of all': ('mean', None), 'max-sim (last 50)': ('max', None)}
    for h in (3, 10, 30):
        kinds[f'decay, half-life {h}'] = ('decay', h)
        kinds[f'decay {h} + max-sim'] = ('decay+max', h)
    grid = {n: scorer(*kh) for n, kh in kinds.items()}
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        users = rng.permutation(sorted(hist))
        tune, test = users[:args.users], users[args.users:2 * args.users]
        tuned = {n: evaluate(S_full, years, hist, tune, f).mean() for n, f in grid.items()}
        best = max(tuned, key=tuned.get)
        newer = {(w, tau): scorer(*kinds[best], w, tau) for w in (0.05, 0.1, 0.2, 0.4) for tau in (2, 5)}
        w, tau = max(newer, key=lambda k: evaluate(S_full, years, hist, tune, newer[k]).mean())
        fnew = newer[(w, tau)]
        say(f'\n### Split {seed}: tuned on {len(tune):,} users, reported on {len(test):,}')
        say(f'Best on tuning users: **{best}**; best "newer" term: weight {w}, decay {tau} years')
        say('| scorer | nDCG@10 (test) | 95% CI | users with 30+ day histories |')
        say('|---|---|---|---|')
        test_long = [u for u in test if u in long_users]
        shown = {n: grid[n] for n in ('last film', 'mean of all', 'max-sim (last 50)', best)}
        shown[f'{best} + newer'] = fnew
        for n, f in shown.items():
            m, lo, hi = ci(evaluate(S_full, years, hist, test, f), seed)
            ml_ = evaluate(S_full, years, hist, test_long, f).mean()
            say(f'| {n} | {m:.4f} | [{lo:.4f}, {hi:.4f}] | {ml_:.4f} |')
    (ROOT / 'research' / 'results_sequence_content.md').write_text('\n'.join(OUT) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
