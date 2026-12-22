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
        """ideas: {name: [(label, score_fn)]}. Each idea's variant is picked on the tuning half of every split."""
        self.head(title, note)
        self.say('| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | '
                 'PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |')
        self.say('|---|---|---|---|---|---|---|---|---|')
        base = self.measure(self.shipped())
        chosen = {}
        for name, variants in {'shipped': [('-', self.shipped)], **ideas}.items():
            found = [(label, fn, self.measure(fn())) for label, fn in variants]
            test, deltas, pmi, dpmi = [], [], [], []
            for s, perm in enumerate(self.halves):
                tune, held = perm[::2], perm[1::2]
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


EXPERIMENTS = {'judge': judge, 'plot': plot}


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
