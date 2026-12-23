"""How well does "You may also like" agree with what real viewers co-like?

Ground truth: MovieLens users who rated both films >= 4 (cosine over liked-user sets, >= 5 shared fans), which the
recommender never sees. Settings are chosen on a random half of the query films and reported on the other half.
The MovieLens licence is research-only: pass its folder, never copy it into the repo.

Usage: python eval/eval_recommender.py --movielens <ml-32m dir>        (needs data/index, see scripts/build_index.py)
"""
import argparse
import hashlib
import re
import string
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import build_index  # noqa: E402
from mini_imdb.data.catalog import load_catalog, norm_title  # noqa: E402
from mini_imdb.recommend import similar  # noqa: E402
from mini_imdb.recommend.diversify import STRATEGIES  # noqa: E402

K = 10
DISC = 1 / np.log2(np.arange(2, K + 2))
rng = np.random.default_rng(0)
out_lines = []


def say(line=''):
    print(line, flush=True)
    out_lines.append(line)


def ground_truth(ml_dir: Path, cat):
    """(catalogue rows with MovieLens data, {name: co-like matrix between those rows}, share of users kept)."""
    ml = pd.read_csv(ml_dir / 'movies.csv')
    ml['year'] = ml.title.str.extract(r'\((\d{4})\)\s*$')[0]
    name = ml.title.str.replace(r'\s*\(\d{4}\)\s*$', '', regex=True).str.replace(r'\s*\(.*?\)\s*$', '', regex=True)
    ml['key'] = name.map(norm_title) + '|' + ml.year.fillna('') + '|Movie'
    ml = ml[name.map(norm_title) != ''].drop_duplicates('key')
    mids = cat.key.map(ml.set_index('key').movieId)
    cand = np.flatnonzero(mids.notna())
    column = pd.Series(np.arange(len(cand)), index=mids.iloc[cand].astype(int))

    r = pd.read_csv(ml_dir / 'ratings.csv', usecols=['userId', 'movieId', 'rating'],
                    dtype={'userId': np.int32, 'movieId': np.int32, 'rating': np.float32})
    # Era check: a user who only ever rated films of one period would make "same year" look like taste.
    all_ml = pd.read_csv(ml_dir / 'movies.csv')
    years = all_ml.set_index('movieId').title.str.extract(r'\((\d{4})\)\s*$')[0].astype(float)
    span = r.movieId.map(years).groupby(r.userId).agg(['min', 'max'])
    wide = span.index[span['max'] - span['min'] >= 20]

    r = r[(r.rating >= 4) & r.movieId.isin(column.index)]
    truths, kept = {}, len(wide) / len(span)
    for label, rows in [('all', r), ('wide', r[r.userId.isin(wide)])]:
        U = csr_matrix((np.ones(len(rows), np.float32), (rows.userId, column.loc[rows.movieId])),
                       shape=(r.userId.max() + 1, len(cand)))
        co = (U.T @ U).toarray()
        likes = co.diagonal().copy()
        cos = co / np.sqrt(np.outer(likes, likes) + 1e-9)
        np.fill_diagonal(cos, 0)
        cos[co < 5] = 0
        truths[label] = cos
        if label == 'all':
            queries = np.flatnonzero((likes >= 50) & ((cos > 0).sum(1) >= K))
    return cand, truths, queries, kept


def top_k(S):
    """Row positions of the K best per column, best first."""
    top = np.argpartition(-S, K, axis=0)[:K]
    return np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 0), axis=0), 0)


def ndcg(top, gains):
    """top: (K, n_queries) candidate positions; gains: (n_candidates, n_queries). Queries without fans score 0."""
    ideal = (-np.sort(-gains, axis=0)[:K] * DISC[:, None]).sum(0)
    return (np.take_along_axis(gains, top, 0) * DISC[:, None]).sum(0) / np.where(ideal > 0, ideal, 1)


def ci(x):
    means = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return f'[{np.percentile(means, 2.5):+.3f}, {np.percentile(means, 97.5):+.3f}]'


class Bench:
    def __init__(self, cat, cand, truths, queries, shipped):
        self.shipped = shipped
        self.cat, self.cand, self.truths, self.queries = cat, cand, truths, queries
        self.emb, self._counts = {}, {}

    def counts(self, cfg):
        key = (tuple(sorted(cfg['weights'].items())), cfg['cast_top'])
        if key not in self._counts:
            self._counts[key] = build_index.count_matrix(self.cat, cfg['weights'], cfg['cast_top'])
        X = self._counts[key].copy()
        if cfg['saturate'] == 'binary':
            X.data[:] = 1
        elif cfg['saturate'] == 'bm25':
            X.data = X.data / (X.data + 1.2)
        return X

    def recommender(self, cfg):
        return similar.Recommender(self.cat, self.counts(cfg), self.emb[cfg['emb_title']], cfg['emb_w'],
                                   cfg['year_w'], cfg['year_decay'], langs=self.shipped.langs, lang_w=cfg.get('lang_w', 0),
                                   topics=self.shipped.topics, topic_w=cfg.get('topic_w', 0),
                                   series=self.shipped.series, series_w=cfg.get('series_w', 0))

    def scores(self, R, q):
        """Candidate x query scores from the shipped scoring code, the query itself removed."""
        S = R.scores(self.cand[q])[self.cand]
        S[q, np.arange(len(q))] = -np.inf
        return S

    def run(self, cfg, q, truth='all'):
        return ndcg(top_k(self.scores(self.recommender(cfg), q)), self.truths[truth][:, q])

    def old_app(self, q, seed):
        """The notebook: cleaned tags -> word counts -> 15 LSA dimensions -> euclidean neighbours, movies only."""
        c = self.cat.iloc[self.cand]
        movies = self.cat[self.cat.type == 'Movie']
        tags = [f"{d} {' '.join(g)} Movie {y} {a} {co[0] if co else ''} {' '.join(n.replace(' ', '') for n in ca[:3])}"
                for d, g, y, a, co, ca in zip(movies.description, movies.genres_raw, movies.year, movies.age_rating,
                                              movies.countries, movies.cast)]
        tags = [re.sub(r'\d+', '', t.translate(str.maketrans('', '', string.punctuation)).lower()) for t in tags]
        vec = CountVectorizer(stop_words='english')
        svd = TruncatedSVD(15, random_state=seed)
        E = pd.DataFrame(svd.fit_transform(vec.fit_transform(tags)), index=movies.index).loc[c.index].to_numpy()
        S = -((E ** 2).sum(1)[:, None] - 2 * E @ E[q].T + (E[q] ** 2).sum(1)[None, :])
        S[q, np.arange(len(q))] = -np.inf
        return ndcg(top_k(S), self.truths['all'][:, q])


def trials():
    """(label, config -> changed config) pairs, in the order tried."""
    def field(**w):
        return lambda c: {**c, 'weights': {**c['weights'], **w}}

    def put(**kv):
        return lambda c: {**c, **kv}

    return [('title words in count tags', field(title=1)),
            ('embedding text without the title', put(emb_title=False)),
            ('embedding weight 0 (counts only)', put(emb_w=0.0)),
            ('embedding weight 0.2', put(emb_w=0.2)),
            ('embedding weight 0.5', put(emb_w=0.5)),
            ('director tokens', field(directors=1)),
            ('director tokens x3', field(directors=3)),
            ('director tokens x5', field(directors=5)),
            ('cast x2', field(cast=2)),
            ('cast x3', field(cast=3)),
            ('top 10 cast', put(cast_top=10)),
            ('genres x2', field(genres=2)),
            ('genres x3', field(genres=3)),
            ('drop age rating', field(age_rating=0)),
            ('drop "Movie"/"TV Show" token', field(type=0)),
            ('drop release-year token', field(year=0)),
            ('binary counts', put(saturate='binary')),
            ('BM25 saturation tf/(tf+1.2), no IDF', put(saturate='bm25')),
            ('year bonus off', put(year_w=0.0)),
            ('year bonus 0.1', put(year_w=0.1)),
            ('year bonus 0.3', put(year_w=0.3)),
            ('year bonus 0.4', put(year_w=0.4)),
            ('year decay 5', put(year_decay=5)),
            ('year decay 20', put(year_decay=20)),
            ('same language 0.05', put(lang_w=0.05)),
            ('same language 0.1', put(lang_w=0.1)),
            ('Wikipedia topic vectors 0.4', put(topic_w=0.4)),
            ('Wikipedia topic vectors 0.7', put(topic_w=0.7)),
            ('Wikipedia topic vectors 1.0', put(topic_w=1.0)),
            ('same series 0.1', put(series_w=0.1)),
            ('same series 0.2', put(series_w=0.2)),
            ('same series 0.4', put(series_w=0.4))]


def tune(bench, q):
    """One factor at a time on the tuning half; a change is kept only if its paired 95% CI is above zero."""
    cfg = dict(weights=dict(description=1, genres=1, type=1, year=1, age_rating=1, country=1, cast=1,
                            directors=0, title=0),
               cast_top=3, saturate=None, emb_title=True, emb_w=0.35, year_w=0.2, year_decay=10)
    base = bench.run(cfg, q)
    say(f'Start: emb weight 0.35, year bonus 0.2, decay 10, old tag fields -> nDCG@10 {base.mean():.3f}')
    say()
    say('| change tried (on top of everything kept above it) | nDCG@10 | paired diff, 95% CI | kept |')
    say('|---|---|---|---|')
    for label, change in trials():
        new = change(cfg)
        if new == cfg:
            continue
        score = bench.run(new, q)
        diff = score - base
        keep = np.percentile(diff[rng.integers(0, len(diff), (2000, len(diff)))].mean(1), 2.5) > 0
        say(f'| {label} | {score.mean():.3f} | {diff.mean():+.3f} {ci(diff)} | {"yes" if keep else "no"} |')
        if keep:
            cfg, base = new, score
    say()
    say(f'Chosen: {cfg}')
    return cfg


def quality_table(bench, R, halves):
    quality = similar._quality()
    if quality is None:
        say('Skipped: no ratings file.')
        return
    values = quality.reindex(R.ids[bench.cand]).fillna(quality.median()).to_numpy()
    say('| half | quality_w | nDCG@10 | minus 0, 95% CI |')
    say('|---|---|---|---|')
    for half, q in halves:
        S = bench.scores(R, q)
        pools = np.argsort(-S, axis=0, kind='stable')[:similar.POOL]
        for w in (0, 0.1, 0.2, 0.3):
            top = []
            for j, pool in enumerate(pools.T):
                score = S[pool, j]
                top.append(pool[np.argsort(-((1 - w) * score + w * values[pool] * score.max()), kind='stable')[:K]])
            x = ndcg(np.array(top).T, bench.truths['all'][:, q])
            base = x if not w else base
            say(f'| {half} | {w} | {x.mean():.3f} | {(x - base).mean():+.3f} {ci(x - base)} |')


def reranked(bench, R, S, name, d):
    """top (K, n_queries) after re-ranking each query's most similar titles the way similar() does."""
    pools = np.argsort(-S, axis=0, kind='stable')[:similar.POOL]
    return np.array([pools[R.rerank(bench.cand[pool], S[pool, j], K, d, name), j] for j, pool in enumerate(pools.T)]).T


def genre_count(bench, top):
    """Mean number of distinct genres in a top 10."""
    genres = bench.cat.genres.iloc[bench.cand].tolist()
    return np.mean([len(set().union(*(genres[t] for t in col))) for col in top.T])


def earlier_setup(bench, q):
    """The ladder measured in earlier experiments: every tag field once, no director or release-year token."""
    start = dict(weights=dict(description=1, genres=1, type=1, year=0, age_rating=1, country=1, cast=1,
                              directors=0, title=0),
                 cast_top=3, saturate=None, emb_title=True, emb_w=0.35, year_w=0.0, year_decay=10)
    gains = bench.truths['all'][:, q]
    say("The earlier experiments' setup rebuilt, held-out half (their number in brackets):")
    say()
    say('| step | nDCG@10 | 95% CI | genres in top 10 |')
    say('|---|---|---|---|')
    for label, change, d in [('word-count cosine (0.232)', dict(emb_w=0.0), 0),
                             ('+ bge-small, weight 0.35 (0.249)', {}, 0),
                             ('+ title words in counts (0.243)', dict(weights={**start['weights'], 'title': 1}), 0),
                             ('+ year bonus (0.370)', dict(year_w=0.2), 0),
                             ('+ year bonus + MMR diversity 0.1 (0.368)', dict(year_w=0.2), 0.1)]:
        R = bench.recommender({**start, **change})
        S = bench.scores(R, q)
        top = reranked(bench, R, S, 'mmr', d) if d else top_k(S)
        x = ndcg(top, gains)
        say(f'| {label} | {x.mean():.3f} | {ci(x).replace("+", "")} | {genre_count(bench, top):.2f} |')
    say()


def diversity_tables(bench, R, halves):
    """Every strategy at several levels. The default is picked on the tuning half only: most genres in the top 10
    among settings whose nDCG is within 0.005 of no diversity."""
    settings = [('mmr', 0.0)] + [(name, d) for name in STRATEGIES for d in (0.05, 0.1, 0.2)]
    sample = bench.cat.id.iloc[rng.choice(len(bench.cat), 100, replace=False)]
    ms = {}
    for name, d in settings:
        start = time.perf_counter()
        for i in sample:
            R.similar(i, diversity=d, strategy=name)
        ms[name, d] = (time.perf_counter() - start) * 1000 / len(sample)
    choice = None
    for half, q in halves:
        S = bench.scores(R, q)
        gains = bench.truths['all'][:, q]
        say(f'**{half}**')
        say()
        say('| strategy | diversity | nDCG@10 | 95% CI | minus no diversity, 95% CI | genres in top 10 | ms per call |')
        say('|---|---|---|---|---|---|---|')
        found = {}
        for name, d in settings:
            top = reranked(bench, R, S, name, d)
            x = ndcg(top, gains)
            base = x if not d else base
            kinds = genre_count(bench, top)
            found[name, d] = (kinds, (x - base).mean())
            say(f'| {name if d else "none"} | {d} | {x.mean():.3f} | {ci(x).replace("+", "")} | '
                f'{(x - base).mean():+.3f} {ci(x - base)} | {kinds:.2f} | {ms[name, d]:.0f} |')
        say()
        if choice is None:
            choice = max((key for key, (_, loss) in found.items() if loss >= -0.005), key=lambda key: found[key][0])
    say(f'Rule applied to the tuning half picks: strategy {choice[0]}, diversity {choice[1]}.')


def load_bench(ml_dir: Path):
    """(bench, the shipped recommender, share of users with a wide era span)."""
    cat = load_catalog()
    cand, truths, queries, kept = ground_truth(ml_dir, cat)
    shipped = similar.Recommender.load()
    bench = Bench(cat, cand, truths, queries, shipped)
    bench.emb[True] = np.load(ROOT / 'data' / 'index' / 'bge.npy')
    # The no-title embeddings are only needed here; the file name changes with the catalogue.
    notitle = ROOT / 'data' / 'eval_cache' / f'emb_notitle_{hashlib.md5("|".join(cat.id).encode()).hexdigest()[:8]}.npy'
    if not notitle.exists():
        notitle.parent.mkdir(parents=True, exist_ok=True)
        np.save(notitle, build_index.embed(cat, with_title=False))
    bench.emb[False] = np.load(notitle)
    return bench, shipped, kept


def intro(bench, tune_q, test_q):
    say('# Recommender evaluation')
    say()
    say(f'Movies only: {len(bench.cand)} of {(bench.cat.type == "Movie").sum()} catalogue movies found in '
        f'MovieLens 32M; ranking is among those. {len(bench.queries)} query films, {len(tune_q)} for tuning, {len(test_q)} held out. '
        'TV shows, and mixed movie/show rankings, are untested: MovieLens has no TV.')
    say()


def shipped_table(bench, shipped, q):
    say('"Shipped" is `Recommender.load()` (saved data/index files, default weights, similar.py scoring).')
    say()
    S = bench.scores(shipped, q)
    ship = ndcg(top_k(S), bench.truths['all'][:, q])
    olds = [bench.old_app(q, seed) for seed in (42, 7)]
    say('| system | nDCG@10 | 95% CI |')
    say('|---|---|---|')
    for name, x in [('old app, SVD seed 42', olds[0]), ('old app, SVD seed 7', olds[1]), ('shipped, no diversity', ship)]:
        say(f'| {name} | {x.mean():.3f} | {ci(x).replace("+", "")} |')
    say(f'| shipped minus old app (paired) | {(ship - olds[0]).mean():+.3f} | {ci(ship - olds[0])} |')
    say()


def parts_table(bench, cfg, q):
    say('Parts of the shipped setup, held-out half (each row removes or changes one thing):')
    say()
    say('| variant | nDCG@10 | minus shipped, 95% CI |')
    say('|---|---|---|')
    full = bench.run(cfg, q)
    for label, v in [('tuned config rebuilt in memory', cfg), ('no year bonus', {**cfg, 'year_w': 0}),
                     ('no topics', {**cfg, 'topic_w': 0}), ('no language bonus', {**cfg, 'lang_w': 0}),
                     ('no series link', {**cfg, 'series_w': 0}),
                     ('counts only', {**cfg, 'emb_w': 0, 'year_w': 0, 'lang_w': 0, 'topic_w': 0, 'series_w': 0}),
                     ('embeddings only', {**cfg, 'emb_w': 1, 'year_w': 0, 'lang_w': 0, 'topic_w': 0, 'series_w': 0})]:
        x = bench.run(v, q)
        say(f'| {label} | {x.mean():.3f} | {(x - full).mean():+.3f} {ci(x - full)} |')
    say()


def cohort_table(bench, cfg, halves, kept):
    say('## Is the year bonus a MovieLens cohort artefact?')
    say()
    say('Same comparison with co-likes counted only among users whose rated films span >= 20 release years '
        f'({kept:.0%} of users).')
    say()
    say('| half | ground truth | no bonus | with bonus | paired diff, 95% CI |')
    say('|---|---|---|---|---|')
    for half, q in halves:
        for truth in ('all', 'wide'):
            a, b = bench.run({**cfg, 'year_w': 0}, q, truth), bench.run(cfg, q, truth)
            say(f'| {half} | {truth} users | {a.mean():.3f} | {b.mean():.3f} | {(b - a).mean():+.3f} {ci(b - a)} |')
    say()


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--movielens', type=Path, required=True)
    bench, shipped, kept = load_bench(args.parse_args().movielens)

    perm = rng.permutation(bench.queries)
    tune_q, test_q = perm[::2], perm[1::2]
    intro(bench, tune_q, test_q)
    say('## Tuning half')
    say()
    cfg = tune(bench, tune_q)

    say()
    say('## Held-out half')
    say()
    shipped_table(bench, shipped, test_q)
    parts_table(bench, cfg, test_q)
    earlier_setup(bench, test_q)
    halves = [('tuning', tune_q), ('held-out', test_q)]
    cohort_table(bench, cfg, halves, kept)
    say('## Acclaim blend (`quality_w`, used by the app)')
    say()
    say('Needs data/ratings.parquet. Re-ranks the 50 most similar titles; acclaim partly measures popularity, '
        'which co-likes reward, so read the gain with that in mind.')
    say()
    quality_table(bench, shipped, halves)
    say()
    say('## Diversity')
    say()
    diversity_tables(bench, shipped, [('tuning half', tune_q), ('held-out half', test_q)])

    (ROOT / 'eval' / 'results_recommender.md').write_text('\n'.join(out_lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
