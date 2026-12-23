"""Content-only changes to "You may also like", judged by MovieLens co-likes (the judge only, never a feature).

Usage: python research/recommender_v2.py --movielens <ml-32m> --data <main data dir> --cache <tmp dir>
       [--wiki <wiki_pages.parquet>] <experiment>...
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval'), str(ROOT / 'scripts')]
import eval_recommender as ev  # noqa: E402
from mini_imdb.data.catalog import load_catalog, norm_title  # noqa: E402
from mini_imdb.recommend import similar  # noqa: E402

SEEDS = (0, 1, 2)
SHIPPED = dict(emb_w=0.35, year_w=0.2)
BLEND = [dict(emb_w=e, year_w=y) for e in (0.2, 0.35, 0.5) for y in (0.1, 0.2, 0.3)]
rng = np.random.default_rng(1)


def ci(x):
    means = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return f'[{np.percentile(means, 2.5):+.3f}, {np.percentile(means, 97.5):+.3f}]'


class Harness:
    def __init__(self, a):
        self.a = a
        self.cat = load_catalog()
        self.rec = similar.Recommender.load(a.data / 'index')
        a.cache.mkdir(parents=True, exist_ok=True)
        f = a.cache / 'judge.npz'
        if not f.exists():
            cand, truths, queries, _ = ev.ground_truth(a.movielens, self.cat)
            np.savez(f, cand=cand, queries=queries, cos=truths['all'], pmi=self._pmi(cand))
        z = np.load(f)
        self.cand, self.queries = z['cand'], z['queries']
        self.judges = {'cos': z['cos'][:, self.queries], 'pmi': z['pmi'][:, self.queries]}
        self.n, self.m = len(self.cand), len(self.queries)
        votes = pd.read_parquet(a.data / 'ratings.parquet').set_index('id').num_votes
        self.votes = votes.reindex(self.rec.ids[self.cand]).fillna(0).to_numpy(float)
        self.tail = self.votes < 1000
        self.genres = self.cat.genres.iloc[self.cand].tolist()
        self.q_rows = self.cand[self.queries]
        self.counts = self.cos(self.rec.counts)
        self.emb = self.cos(self.rec.emb)
        years = self.rec.years[self.cand]
        self.year = np.exp(-np.abs(years[:, None] - years[self.queries][None, :]) / 10).astype(np.float32)
        self.halves = [np.random.default_rng(s).permutation(self.m) for s in SEEDS]
        self.lines = []

    def _pmi(self, cand):
        """Popularity-corrected judge: positive PMI of two films' fan sets, >= 20 shared fans (same join as ev)."""
        ml = pd.read_csv(self.a.movielens / 'movies.csv')
        ml['year'] = ml.title.str.extract(r'\((\d{4})\)\s*$')[0]
        name = ml.title.str.replace(r'\s*\(\d{4}\)\s*$', '', regex=True).str.replace(r'\s*\(.*?\)\s*$', '', regex=True)
        ml['key'] = name.map(norm_title) + '|' + ml.year.fillna('') + '|Movie'
        ml = ml[name.map(norm_title) != ''].drop_duplicates('key')
        col = pd.Series(np.arange(len(cand)),
                        index=self.cat.key.iloc[cand].map(ml.set_index('key').movieId).astype(int).to_numpy())
        r = pd.read_csv(self.a.movielens / 'ratings.csv', usecols=['userId', 'movieId', 'rating'])
        r = r[(r.rating >= 4) & r.movieId.isin(col.index)]
        U = csr_matrix((np.ones(len(r), np.float32), (r.userId, col.loc[r.movieId])),
                       shape=(r.userId.max() + 1, len(cand)))
        co = (U.T @ U).toarray()
        likes = co.diagonal().clip(1)
        g = np.where(co >= 20, np.log(co.clip(1) * r.userId.nunique() / np.outer(likes, likes)), 0).clip(0)
        np.fill_diagonal(g, 0)
        return g.astype(np.float32)

    def cos(self, X):
        """Candidate x query cosine of a unit-row matrix aligned to the catalogue."""
        out = X[self.cand] @ X[self.q_rows].T
        return (out.toarray() if hasattr(out, 'toarray') else np.asarray(out)).astype(np.float32)

    # scoring -------------------------------------------------------------
    def shipped(self, p=SHIPPED, counts=None, emb=None):
        counts = self.counts if counts is None else counts
        emb = self.emb if emb is None else emb
        return (1 - p['emb_w']) * counts + p['emb_w'] * emb + p['year_w'] * self.year

    def measure(self, S, mask=None):
        """Per-query nDCG under both judges. `mask` restricts which films may be recommended and ideal."""
        S = S.copy()
        S[self.queries, np.arange(self.m)] = -np.inf
        if mask is not None:
            S[~mask] = -np.inf
        top = ev.top_k(S)
        gains = {k: g if mask is None else g * mask[:, None] for k, g in self.judges.items()}
        return {**{k: ev.ndcg(top, g) for k, g in gains.items()}, 'top': top}

    def beyond(self, top):
        """(share of judged films ever recommended, genres in a top 10, share of picks under 1,000 IMDb votes)."""
        kinds = np.mean([len(set().union(*(self.genres[t] for t in col))) for col in top.T])
        return len(np.unique(top)) / self.n, kinds, self.tail[top].mean()

    # experiment table ----------------------------------------------------
    def say(self, line=''):
        print(line, flush=True)
        self.lines.append(line)

    def head(self, title, note=''):
        self.say(f'## {title}')
        self.say()
        if note:
            self.say(note)
            self.say()

    def table(self, title, ideas, note=''):
        """ideas: {name: [(label, score_fn)]}, the variant picked on the tuning half of every split.
        An idea may instead be fit(tune_positions) -> (label, score_fn), fitted afresh on each tuning half."""
        self.head(title, note)
        self.say('| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | '
                 'PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |')
        self.say('|---|---|---|---|---|---|---|---|---|')
        base = self.measure(self.shipped())
        chosen = {}
        for name, variants in {'shipped': [('-', self.shipped)], **ideas}.items():
            if not callable(variants):
                found = [(label, fn, self.measure(fn())) for label, fn in variants]
            test, deltas, pmi, dpmi = [], [], [], []
            for s, perm in enumerate(self.halves):
                tune, held = perm[::2], perm[1::2]
                if callable(variants):
                    label, fn = variants(tune)
                    found = [(label, fn, self.measure(fn()))]
                label, fn, r = max(found, key=lambda v: v[2]['cos'][tune].mean())
                d = r['cos'][held] - base['cos'][held]
                test.append(r['cos'][held].mean())
                deltas.append(d.mean())
                pmi.append(r['pmi'][held].mean())
                dpmi.append((r['pmi'] - base['pmi'])[held].mean())
                if not s:
                    chosen[name] = label, fn, r
                    interval = ci(d)
            label, _, r = chosen[name]
            cover, kinds, tail = self.beyond(r['top'])
            self.say(f'| {name} | {np.mean(test):.3f} | {" ".join(f"{x:+.3f}" for x in deltas)} | {interval} | '
                     f'{np.mean(pmi):.3f}, {np.mean(dpmi):+.3f} | {cover:.1%} | {kinds:.2f} | {tail:.1%} | {label} |')
        self.say()
        self.flush()
        return chosen

    def flush(self):
        with (ROOT / 'research' / 'results_recommender_v2.md').open('a', encoding='utf-8') as f:
            f.write('\n'.join(self.lines) + '\n')
        self.lines = []

    # text ----------------------------------------------------------------
    def plots(self):
        """English Wikipedia plot per judged candidate (position in self.cand -> text)."""
        w = pd.read_parquet(self.a.wiki, columns=['id', 'lang', 'plot_text'])
        w = w[(w.lang == 'en') & (w.plot_text.str.len() > 0)].drop_duplicates('id').set_index('id').plot_text
        return {i: w[t] for i, t in enumerate(self.rec.ids[self.cand]) if t in w.index}

    def embed(self, name, texts, model='BAAI/bge-small-en-v1.5'):
        """Cosine channel with the candidates in `texts` (position -> text) re-embedded; the rest keep theirs."""
        f = self.a.cache / f'emb_{name}.npy'
        if not f.exists():
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(model, device='cpu')
            np.save(f, m.encode(list(texts.values()), batch_size=32, normalize_embeddings=True).astype(np.float32))
        E = self.rec.emb[self.cand].copy()
        E[list(texts)] = np.load(f)
        return E @ E[self.queries].T

    def text(self, pos, body):
        r = self.cand[pos]
        return f"{self.cat.title.iat[r]}. {', '.join(self.cat.genres_raw.iat[r])}. {body}"

    def description(self, pos):
        return self.cat.description.iat[self.cand[pos]]


def blend(h, fn=None, extra=(('', None),)):
    """Cross the emb_w x year_w grid with an idea's own settings: fn(param, blend) -> scores."""
    fn = fn or (lambda x, p: h.shipped(p))
    return [(f'{label} emb {p["emb_w"]} year {p["year_w"]}'.strip(), lambda x=x, p=p: fn(x, p))
            for label, x in extra for p in BLEND]


def judge(h):
    """How much of nDCG is popularity, under each judge."""
    pop = np.log1p(h.votes).astype(np.float32)
    noise = np.random.default_rng(0).random((h.n, h.m), dtype=np.float32)
    h.table('1. The judge: what popularity alone scores', {
        'random': [('-', lambda: noise)],
        'popularity only (IMDb votes; reference, not allowed as a feature)': [
            ('-', lambda: pop[:, None] + 1e-6 * noise)],
        'shipped, no year bonus': [('-', lambda: h.shipped(dict(emb_w=0.35, year_w=0)))],
        'year bonus alone': [('-', lambda: h.year + 1e-6 * noise)],
        'control: emb_w x year_w retuned': blend(h),
    }, f'{h.n} judged films, {h.m} query films. The PMI judge (positive PMI of co-likes, >= 20 shared fans) '
       'divides popularity out.')


def plot_channels(h):
    """The plot variants: embedding channels (replace shipped emb) and count channels (added to the score)."""
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    plots = h.plots()
    pos = np.array(list(plots))
    size = np.array([len(plots[i]) for i in pos])
    # Placebo: each film gets another film's plot from the same length decile.
    shuffle, g = {}, np.random.default_rng(0)
    for bucket in np.array_split(pos[np.argsort(size, kind='stable')], 20):
        order = g.permutation(bucket)
        shuffle.update({a: plots[b] for a, b in zip(order, np.roll(order, 1))})
    shuffle = {i: shuffle[i] for i in plots}
    emb = {
        'plot appended': h.embed('plot', {i: h.text(i, f'{h.description(i)} {t}') for i, t in plots.items()}),
        'shuffled plot appended (placebo)': h.embed(
            'shuffled', {i: h.text(i, f'{h.description(i)} {t}') for i, t in shuffle.items()}),
        'plot cut to description length, replacing it': h.embed(
            'cut', {i: h.text(i, t[:len(h.description(i))]) for i, t in plots.items()}),
    }
    has = np.zeros(h.n, bool)
    has[pos] = True
    count = {}
    for name, source in [('plot', plots), ('shuffled plot', shuffle)]:
        docs = [source.get(i, '') for i in range(h.n)]
        for kind, vec in [('tfidf', TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2, max_df=0.5)),
                          ('raw counts', CountVectorizer(stop_words='english'))]:
            X = vec.fit_transform(docs)
            from sklearn.preprocessing import normalize
            X = normalize(X.astype(np.float32))
            S = (X @ X[h.queries].T).toarray()
            # A pair with a missing plot gets that query's mean, so having a plot is not itself a signal.
            both = has[:, None] & has[h.queries][None, :]
            mean = np.where(both, S, 0).sum(0) / np.maximum(both.sum(0), 1)
            count[name, kind] = np.where(both, S, mean[None, :]).astype(np.float32)
    return emb, count, has


def plot(h):
    emb, count, has = plot_channels(h)
    weights = [(f'w {w}', w) for w in (0.05, 0.1, 0.2, 0.3, 0.5)]
    ideas = {f'embedding: {k}': [('-', lambda E=E: h.shipped(emb=E))] for k, E in emb.items()}
    ideas['embedding: plot appended, blend retuned'] = blend(h, lambda _, p: h.shipped(p, emb=emb['plot appended']))
    for (name, kind), C in count.items():
        ideas[f'count channel: {name} ({kind})'] = [(t, lambda C=C, w=w: h.shipped() + w * C) for t, w in weights]
    E = emb['plot appended']
    ideas['embedding plot + tfidf plot channel'] = [
        (t, lambda w=w: h.shipped(emb=E) + w * count['plot', 'tfidf']) for t, w in weights]
    chosen = h.table('2. Wikipedia plots: the missing controls', ideas,
                     f'{has.sum()} of {h.n} judged films have an English plot; films without keep the shipped vector. '
                     'The placebo gives each film another film\'s plot of about the same length.')

    keep = ['shipped', 'embedding: plot appended', 'embedding: shuffled plot appended (placebo)',
            'embedding: plot cut to description length, replacing it', 'count channel: plot (tfidf)',
            'embedding plot + tfidf plot channel']
    h.say('Only films with a plot as queries, candidates and ideal (fixed or split-0 settings, all queries):')
    h.say()
    h.say('| variant | nDCG@10 | minus shipped, 95% CI | PMI judge delta |')
    h.say('|---|---|---|---|')
    q = has[h.queries]
    base = h.measure(h.shipped(), has)
    for k in keep:
        r = h.measure(chosen[k][1](), has)
        d = (r['cos'] - base['cos'])[q]
        h.say(f'| {k} | {r["cos"][q].mean():.3f} | {d.mean():+.3f} {ci(d)} | {(r["pmi"] - base["pmi"])[q].mean():+.3f} |')
    h.say()
    by_popularity(h, {k: chosen[k][2] for k in keep}, chosen['shipped'][2])
    h.flush()


def by_popularity(h, results, base):
    """Delta against shipped by the query film's IMDb-vote tercile (judge-side split, all queries)."""
    third = pd.qcut(h.votes[h.queries], 3, labels=False)
    h.say('Gain by popularity of the query film (IMDb-vote terciles, all films ranked, all queries):')
    h.say()
    h.say('| variant | least popular third | middle | most popular | long tail: least / middle / most |')
    h.say('|---|---|---|---|---|')
    for name, r in results.items():
        d = r['cos'] - base['cos']
        cells = [f'{d[third == t].mean():+.3f} {ci(d[third == t])}' if name != 'shipped'
                 else f'{r["cos"][third == t].mean():.3f} (nDCG)' for t in range(3)]
        tails = ' / '.join(f'{h.tail[r["top"][:, third == t]].mean():.1%}' for t in range(3))
        h.say(f'| {name} | {" | ".join(cells)} | {tails} |')
    h.say()


def count_channel(h, cat, **kw):
    """Candidate x query cosine of the shipped count recipe built from a changed catalogue."""
    import build_index
    from sklearn.preprocessing import normalize
    return h.cos(normalize(build_index.count_matrix(cat, **kw)))


def cast(h):
    """Wikipedia infobox "starring" names as extra cast."""
    import build_index
    star = pd.read_parquet(h.a.data / 'starring.parquet').sort_values(['id', 'order'])
    star = star.groupby('id').name.agg(list)
    key = lambda n: build_index._names([n]).lower()

    def merged(top, only_missing=False):
        col = []
        for i, c in zip(h.cat.id, h.cat.cast):
            mine = c[:3]
            have = {key(n) for n in c}
            extra = [] if only_missing and mine else [n for n in star.get(i, [])[:top] if key(n) not in have]
            col.append(mine + extra)
        return h.cat.assign(cast=pd.Series(col, index=h.cat.index))

    ids = h.rec.ids[h.cand]
    lacking = h.cat.cast.iloc[h.cand].map(len).to_numpy() == 0
    note = (f'{np.mean([i in star.index for i in ids]):.0%} of judged films have infobox names; '
            f'{lacking.mean():.0%} have no platform cast.')
    fill = count_channel(h, merged(10, True), cast_top=None)
    ideas = {'infobox cast only where the platform has none (top 10)': [('-', lambda: h.shipped(counts=fill))]}
    ideas['infobox cast added to the count words'] = [
        (f'top {t}', lambda C=count_channel(h, merged(t), cast_top=None): h.shipped(counts=C)) for t in (3, 5, 10)]
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    channel = []
    for t in (3, 5, 10):
        X = CountVectorizer(analyzer=lambda names: [key(n) for n in names], binary=True).fit_transform(merged(t).cast)
        C = h.cos(normalize(X.astype(np.float32)))
        channel += [(f'top {t} w {w}', lambda C=C, w=w: h.shipped() + w * C) for w in (0.05, 0.1, 0.2)]
    ideas['separate cast-overlap channel'] = channel
    h.table('3. Infobox cast', ideas, note)


def field_channels(h):
    """One cosine per field, so each field has its own length normalisation; raw, TF-IDF and BM25 versions."""
    import build_index
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
    from sklearn.preprocessing import normalize
    raw, tfidf, bm25 = {}, {}, None
    for name, text in build_index.fields(h.cat).items():
        if not build_index.WEIGHTS[name]:
            continue
        X = CountVectorizer(stop_words='english').fit_transform(text).astype(np.float32)
        raw[name] = h.cos(normalize(X))
        tfidf[name] = h.cos(TfidfTransformer(sublinear_tf=True).fit_transform(X))
        if name == 'description':
            X = X.tocsr()
            n, length = X.shape[0], np.asarray(X.sum(1)).ravel()
            df = np.bincount(X.indices, minlength=X.shape[1])
            idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
            D = X.copy()
            norm = np.repeat(1.2 * (0.25 + 0.75 * length / length.mean()), np.diff(X.indptr))
            D.data = D.data * 2.2 / (D.data + norm) * idf[D.indices]
            S = (D[h.cand] @ (X[h.q_rows] > 0).astype(np.float32).T).toarray()
            # BM25 is not a cosine: scale each query's column by its own self-score.
            bm25 = (S / np.maximum(S[h.queries, np.arange(h.m)], 1e-9)).astype(np.float32)
    return raw, tfidf, bm25


def ascent(h, channels, start, tune, rounds=2):
    """Coordinate ascent on the tuning half over non-negative channel weights."""
    sub_gain = h.judges['cos'][:, tune]
    cols = {k: C[:, tune] for k, C in channels.items()}
    q = h.queries[tune]

    def value(S):
        return ev.ndcg(ev.top_k(S), sub_gain).mean()

    w = dict(start)
    S = sum(v * cols[k] for k, v in w.items())        # kept up to date: a trial costs one add, not one per channel
    S[q, np.arange(len(q))] = -np.inf
    best = value(S)
    for _ in range(rounds):
        for k in w:
            for trial in (0, w[k] * 0.6, w[k] * 1.6 or 0.05):
                new = S + (trial - w[k]) * cols[k]
                score = value(new)
                if score > best + 1e-4:
                    w[k], S, best = trial, new, score
    return w


def weighting(h):
    raw, tfidf, bm25 = field_channels(h)
    start = dict(description=0.25, genres=0.2, type=0.0, age_rating=0.1, country=0.05, cast=0.1, directors=0.1,
                 emb=0.35, year=0.2)
    ideas = {}
    for name, fields in [('per-field cosines, raw counts, tuned weights', raw),
                         ('per-field cosines, sublinear TF-IDF, tuned weights', tfidf),
                         ('same, description by BM25', {**tfidf, 'description': bm25})]:
        channels = {**fields, 'emb': h.emb, 'year': h.year}

        def fit(tune, channels=channels):
            w = ascent(h, channels, {k: start[k] for k in channels}, tune)
            return (' '.join(f'{k} {v:.2g}' for k, v in w.items() if v),
                    lambda: sum(v * channels[k] for k, v in w.items() if v))
        ideas[name] = fit
    for label, C in [('description TF-IDF added to the shipped score', tfidf['description']),
                     ('description BM25 added to the shipped score', bm25)]:
        ideas[label] = [(f'w {w}', lambda C=C, w=w: h.shipped() + w * C) for w in (0.02, 0.05, 0.1, 0.2)]
    h.table('4. Weighting: per-field normalisation, TF-IDF, BM25', ideas)


def languages(h):
    """Original language (Wikidata), else 'unknown'; industry falls back to the first production country."""
    w = pd.read_parquet(h.a.data / 'wikidata.parquet', columns=['id', 'original_language']).set_index('id')
    lang = w.original_language.map(lambda v: v[0] if v is not None and len(v) else None)
    lang = lang[~lang.index.duplicated()].reindex(h.rec.ids)
    country = h.cat.countries.map(lambda c: c[0] if c else None)
    by_country = {'India': 'Hindi', 'United States': 'English', 'United Kingdom': 'English', 'Canada': 'English',
                  'Australia': 'English', 'South Korea': 'Korean', 'Japan': 'Japanese', 'France': 'French',
                  'Spain': 'Spanish', 'Mexico': 'Spanish'}
    filled = [a if isinstance(a, str) else by_country.get(b) for a, b in zip(lang, country)]
    return lang.to_numpy(object), np.array(filled, object)


def language(h):
    lang, filled = languages(h)

    def same(v):
        a = np.where(pd.isna(v[h.cand]), None, v[h.cand])
        return ((a[:, None] == a[h.queries][None, :]) & pd.notna(a)[:, None]).astype(np.float32)

    weights = (0.02, 0.05, 0.1, 0.2)
    ideas = {name: [(f'w {w}', lambda C=C, w=w: h.shipped() + w * C) for w in weights]
             for name, C in [('same original language (Wikidata only)', same(lang)),
                             ('same language, filled from country', same(filled))]}
    chosen = h.table('5. Language match', ideas,
                     f'Original language is known for {pd.notna(lang[h.cand]).mean():.0%} of judged films, '
                     f'{pd.notna(filled[h.cand]).mean():.0%} with the country fallback.')
    group = pd.Series(filled).fillna('unknown')
    group = group.where(group.isin(['English', 'Hindi', 'Tamil', 'Telugu', 'Malayalam', 'Korean', 'Japanese',
                                    'French', 'Spanish', 'unknown']), 'other')
    movies = (h.cat.type == 'Movie').to_numpy()
    total = group[movies].value_counts()
    judged = group.iloc[h.cand].value_counts()
    q = group.iloc[h.q_rows].to_numpy()
    base = h.measure(h.shipped())
    r = chosen['same language, filled from country'][2]
    h.say('Per language (all queries; the bonus uses the split-0 weight):')
    h.say()
    h.say('| language | catalogue films | judged films | query films | shipped nDCG@10 [CI] | with bonus, delta [CI] | '
          'PMI judge, shipped |')
    h.say('|---|---|---|---|---|---|---|')
    boot = np.random.default_rng(2)
    for g in total.index:
        m = q == g
        if m.sum() > 1:
            x, d = base['cos'][m], (r['cos'] - base['cos'])[m]
            means = x[boot.integers(0, len(x), (2000, len(x)))].mean(1)
            cells = (f'{x.mean():.3f} [{np.percentile(means, 2.5):.3f}, {np.percentile(means, 97.5):.3f}] | '
                     f'{d.mean():+.3f} {ci(d)} | {base["pmi"][m].mean():.3f}')
        else:
            cells = '- | - | -'
        h.say(f'| {g} | {total[g]} | {judged.get(g, 0)} | {m.sum()} | {cells} |')
    h.say()
    h.flush()


def hubness(h):
    """CSLS (Conneau et al. 2018) and mutual proximity on the content similarity; year bonus added afterwards."""
    from scipy.stats import norm, skew
    R = h.rec
    n = len(R.ids)
    r10, mu, sd = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
    for start in range(0, n, 1000):
        rows = np.arange(start, min(start + 1000, n))
        S = R.content(rows)                                   # catalogue x chunk
        S[rows, np.arange(len(rows))] = np.nan
        mu[rows], sd[rows] = np.nanmean(S, 0), np.nanstd(S, 0)
        S[rows, np.arange(len(rows))] = -1
        r10[rows] = -np.partition(-S, 10, axis=0)[:10].mean(0)

    def adjust(content, rows, cols, how, beta):
        if how == 'csls':
            return content - beta * r10[rows][:, None]
        if how == 'mp':
            return (norm.cdf((content - mu[rows][:, None]) / sd[rows][:, None])
                    * norm.cdf((content - mu[cols][None, :]) / sd[cols][None, :])).astype(np.float32)
        return content

    content = 0.65 * h.counts + 0.35 * h.emb

    def scorer(how, beta, year_w):
        return lambda: adjust(content, h.cand, h.q_rows, how, beta) + year_w * h.year

    ideas = {'CSLS': [(f'beta {b} year {y}', scorer('csls', b, y))
                      for b in (0.1, 0.25, 0.5, 0.75) for y in (0.15, 0.2, 0.3)],
             'mutual proximity (Gaussian)': [(f'year {y}', scorer('mp', 0, y)) for y in (0.1, 0.2, 0.5, 1, 2)]}
    chosen = h.table('6. Hubness', ideas)

    # k-occurrence over what users see: every title as a query, movies and shows mixed.
    everything = np.arange(n)
    movie = (R.cat.type == 'Movie').to_numpy()
    years = R.years

    def occurrence(how, beta, year_w):
        count = np.zeros(n, int)
        for start in range(0, n, 1000):
            rows = everything[start:start + 1000]
            S = adjust(R.content(rows), everything, rows, how, beta)
            S += (year_w * movie[rows]) * np.exp(-np.abs(years[:, None] - years[rows][None, :]) / 10)
            S[rows, np.arange(len(rows))] = -np.inf
            count += np.bincount(ev.top_k(S).ravel(), minlength=n)
        return count

    def params(label):
        t = label.split()
        return dict(zip(t[::2], map(float, t[1::2])))

    c, m = params(chosen['CSLS'][0]), params(chosen['mutual proximity (Gaussian)'][0])
    h.say(f'k-occurrence over all {n} titles (times each title appears in another title\'s top 10; no variant '
          'dedupe or DPP):')
    h.say()
    h.say('| scoring | skewness | max | top 1% of titles take | never recommended |')
    h.say('|---|---|---|---|---|')
    for label, args in [('shipped', ('', 0, 0.2)), ('CSLS', ('csls', c['beta'], c['year'])),
                        ('mutual proximity', ('mp', 0, m['year']))]:
        k = occurrence(*args)
        h.say(f'| {label} | {skew(k):.2f} | {k.max()} | {np.sort(k)[::-1][:n // 100].sum() / k.sum():.1%} | '
              f'{(k == 0).mean():.1%} |')
        if label == 'shipped':
            worst = np.argsort(-k)[:8]
            hubs = '; '.join(f'{R.cat.title.iat[i]} ({R.years[i]:.0f}) x{k[i]}' for i in worst)
    h.say()
    h.say(f'Biggest hubs now: {hubs}.')
    h.say()
    h.flush()


def cast_overlap(h, lists):
    """Candidate x query cosine of binary whole-name vectors."""
    import build_index
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    X = CountVectorizer(analyzer=lambda names: [build_index._names([n]).lower() for n in names],
                        binary=True).fit_transform(lists)
    return h.cos(normalize(X.astype(np.float32)))


def controls(h):
    """Are the cast and language gains real, or "films Wikipedia/Wikidata knows are popular"?"""
    star = pd.read_parquet(h.a.data / 'starring.parquet').sort_values(['id', 'order']).groupby('id').name.agg(list)
    lang, filled = languages(h)
    weights = (0.02, 0.05, 0.1, 0.2)
    add = lambda C: [(f'w {w}', lambda w=w: h.shipped() + w * C) for w in weights]
    # Another film's starring list, among films that have one.
    owners = [i for i in h.cat.id if i in star.index]
    swapped = dict(zip(owners, star.loc[np.random.default_rng(0).permutation(owners)]))
    union = lambda names: [c[:3] + [n for n in names.get(i, [])[:10] if n not in c[:3]]
                           for i, c in zip(h.cat.id, h.cat.cast)]
    has_star = np.array([i in star.index for i in h.rec.ids[h.cand]], np.float32)[:, None]
    h.table('3b. Cast controls', {
        'cast channel, platform names only (top 3)': add(cast_overlap(h, [c[:3] for c in h.cat.cast])),
        'cast channel, platform names only (all)': add(cast_overlap(h, h.cat.cast.tolist())),
        'cast channel, platform + infobox (top 10)': add(cast_overlap(h, union(star))),
        'placebo: platform + another film\'s infobox cast': add(cast_overlap(h, union(swapped))),
        'placebo: bonus for having infobox names at all': add(has_star),
    })
    known = pd.notna(lang[h.cand]).astype(np.float32)[:, None]
    shuffled = filled.copy()
    have = np.flatnonzero(pd.notna(filled))
    shuffled[have] = filled[np.random.default_rng(0).permutation(have)]

    def same(v):
        a = np.where(pd.isna(v[h.cand]), None, v[h.cand])
        return ((a[:, None] == a[h.queries][None, :]) & pd.notna(a)[:, None]).astype(np.float32)

    h.table('5b. Language controls', {
        'same language, filled from country': add(same(filled)),
        'placebo: shuffled languages': add(same(shuffled)),
        'placebo: bonus for having a Wikidata language at all': add(known),
    })


def covered(h):
    """Removes the coverage confound: only films that have the metadata are queries, candidates and ideal."""
    lang, _ = languages(h)
    star = set(pd.read_parquet(h.a.data / 'starring.parquet').id)
    a = np.where(pd.isna(lang[h.cand]), None, lang[h.cand])
    same = ((a[:, None] == a[h.queries][None, :]) & pd.notna(a)[:, None]).astype(np.float32)
    platform = cast_overlap(h, h.cat.cast.tolist())
    h.head('3c / 5c. Inside the films that have the metadata (fixed weights, all queries)')
    h.say('| change | films ranked | queries | shipped | with change | paired diff, 95% CI | PMI judge delta |')
    h.say('|---|---|---|---|---|---|---|')
    everyone = np.ones(h.n, bool)
    for label, C, mask in [('cast channel (platform names) w 0.2', platform, everyone),
                           ('cast channel (platform names) w 0.2', platform,
                            np.array([i in star for i in h.rec.ids[h.cand]])),
                           ('same Wikidata language w 0.1', same, pd.notna(a))]:
        w = 0.2 if label.startswith('cast') else 0.1
        q = mask[h.queries]
        base, new = h.measure(h.shipped(), mask), h.measure(h.shipped() + w * C, mask)
        d = (new['cos'] - base['cos'])[q]
        h.say(f'| {label} | {mask.sum()} | {q.sum()} | {base["cos"][q].mean():.3f} | {new["cos"][q].mean():.3f} | '
              f'{d.mean():+.3f} {ci(d)} | {(new["pmi"] - base["pmi"])[q].mean():+.3f} |')
    h.say()
    h.flush()


def combo(h):
    """The pieces that held up, weights fitted together by coordinate ascent on the tuning half."""
    emb, count, has = plot_channels(h)
    raw = field_channels(h)[0]
    lang, _ = languages(h)
    a = np.where(pd.isna(lang[h.cand]), None, lang[h.cand])
    extra = {'cast': cast_overlap(h, h.cat.cast.tolist()),
             'lang': ((a[:, None] == a[h.queries][None, :]) & pd.notna(a)[:, None]).astype(np.float32),
             'plot_tfidf': count['plot', 'tfidf']}
    start = dict(counts=0.65, emb=0.35, year=0.2, cast=0.15, lang=0.08, plot_tfidf=0.1)
    base = dict(counts=h.counts, emb=h.emb, year=h.year)
    deep = dict(base, emb=emb['plot appended'])
    fields = dict({f'f_{k}': C for k, C in raw.items()}, emb=emb['plot appended'], year=h.year, **extra)
    field_start = dict(f_description=0.15, f_genres=0.07, f_type=0.0, f_age_rating=0.06, f_country=0.05,
                       f_cast=0.25, f_directors=0.1, emb=0.35, year=0.2, cast=0.0, lang=0.08, plot_tfidf=0.1)
    fitted = {}

    def fit(name, channels, first):
        def run(tune):
            w = ascent(h, channels, {k: first[k] for k in channels}, tune)
            fn = lambda: sum(v * channels[k] for k, v in w.items() if v)
            fitted.setdefault(name, fn)                       # split 0
            return ' '.join(f'{k} {v:.2g}' for k, v in w.items() if v), fn
        return run

    sets = {'A: cast channel + language': (dict(base, cast=extra['cast'], lang=extra['lang']), start),
            'B: A + plot embedding': (dict(deep, cast=extra['cast'], lang=extra['lang']), start),
            'C: B + plot TF-IDF': (dict(deep, **extra), start),
            'C without cast channel': (dict(deep, lang=extra['lang'], plot_tfidf=extra['plot_tfidf']), start),
            'C without language': (dict(deep, cast=extra['cast'], plot_tfidf=extra['plot_tfidf']), start),
            'D: C with per-field cosines instead of one count cosine': (fields, field_start)}
    h.table('7. Combinations', {n: fit(n, *v) for n, v in sets.items()})

    # As the app would show it (DPP 0.05 over the 50 best), and inside films with both plot and language.
    def dpp(S):
        S = S.copy()
        S[h.queries, np.arange(h.m)] = -np.inf
        pools = np.argsort(-S, axis=0, kind='stable')[:similar.POOL]
        return np.array([p[h.rec.rerank(h.cand[p], S[p, j], ev.K, similar.DIVERSITY)]
                         for j, p in enumerate(pools.T)]).T

    held = h.halves[0][1::2]
    mask = has & pd.notna(a)
    q = held[mask[h.queries[held]]]
    h.say('Split 0, held-out queries: with the shipped DPP re-rank, and inside films that have plot and language.')
    h.say()
    h.say('| system | DPP nDCG@10 | delta, 95% CI | genres | long tail | inside plot+language: nDCG | delta, 95% CI |')
    h.say('|---|---|---|---|---|---|---|')
    top0, in0 = dpp(h.shipped()), h.measure(h.shipped(), mask)
    x0 = ev.ndcg(top0, h.judges['cos'])
    for name, fn in [('shipped', h.shipped)] + list(fitted.items()):
        S = fn()
        top, inside = dpp(S), h.measure(S, mask)
        x = ev.ndcg(top, h.judges['cos'])
        _, kinds, tail = h.beyond(top[:, held])
        h.say(f'| {name} | {x[held].mean():.3f} | {(x - x0)[held].mean():+.3f} {ci((x - x0)[held])} | {kinds:.2f} | '
              f'{tail:.1%} | {inside["cos"][q].mean():.3f} | {(inside["cos"] - in0["cos"])[q].mean():+.3f} '
              f'{ci((inside["cos"] - in0["cos"])[q])} |')
    h.say()
    h.flush()


EXPERIMENTS = {'combo': combo, 'covered': covered, 'judge': judge, 'plot': plot, 'cast': cast, 'controls': controls, 'weighting': weighting,
               'language': language,
               'hubness': hubness}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--movielens', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--wiki', type=Path)
    p.add_argument('experiments', nargs='+', choices=list(EXPERIMENTS))
    a = p.parse_args()
    h = Harness(a)
    s = h.measure(h.shipped())['cos'][h.halves[0][1::2]].mean()
    assert abs(s - 0.389) < 0.002, f'shipped held-out nDCG@10 is {s:.3f}, eval/results_recommender.md says 0.389'
    for name in a.experiments:
        EXPERIMENTS[name](h)


if __name__ == '__main__':
    main()
