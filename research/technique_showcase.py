"""Recommendation techniques side by side on two small MovieLens sets, limited to films in our catalogue.

Task: given a user's liked films (rated 4+), rank the liked films we hid from them among every matched film.
Not the README's task (film-to-film co-likes), so the scores are not comparable. MovieLens is research-only: pass its
folder, never copy it into the repo.

    python research/technique_showcase.py --small <ml-latest-small dir> --one <ml-1m dir>
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '3')  # several jobs run at once

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mini_imdb.data.catalog import load_catalog, norm_title  # noqa: E402
from mini_imdb.recommend.diversify import diversify  # noqa: E402
from mini_imdb.recommend.similar import Recommender  # noqa: E402

K, MIN_LIKES, SEEDS = 10, 8, (0, 1, 2)
DISC = 1 / np.log2(np.arange(2, K + 2))


# data ------------------------------------------------------------------------
class Data:
    def __init__(self, name, folder):
        folder, self.name = Path(folder), name
        if name == '1m':
            dat = dict(sep='::', engine='python', encoding='latin-1')
            films = pd.read_csv(folder / 'movies.dat', names=['movieId', 'title', 'g'], **dat)
            r = pd.read_csv(folder / 'ratings.dat', names=['userId', 'movieId', 'rating', 'timestamp'], **dat)
        else:
            films, r = pd.read_csv(folder / 'movies.csv'), pd.read_csv(folder / 'ratings.csv')
        year = films.title.str.extract(r'\((\d{4})\)\s*$')[0].fillna('')
        title = films.title.str.replace(r'\s*\(\d{4}\)\s*$', '', regex=True)
        title = title.str.replace(r'\s*\(.*?\)\s*$', '', regex=True).map(norm_title)
        films['key'] = title + '|' + year + '|Movie'
        rec = Recommender.load()
        row_of = pd.Series(np.arange(len(rec.cat)), index=rec.cat.key).groupby(level=0).first()
        films['row'] = films.key.map(row_of).where(title != '')
        r['row'] = r.movieId.map(films.set_index('movieId').row)
        r = r[(r.rating >= 4) & r.row.notna()].drop_duplicates(['userId', 'row'])
        r = r[r.groupby('userId').row.transform('size') >= MIN_LIKES]
        self.rows = np.sort(films.row.dropna().unique()).astype(int)
        self.u = r.userId.astype('category').cat.codes.to_numpy()
        self.i = np.searchsorted(self.rows, r.row.to_numpy(int))
        self.t = r.timestamp.to_numpy()
        self.nu, self.ni = self.u.max() + 1, len(self.rows)
        self.titles = rec.cat.title.to_numpy()[self.rows]
        self.content = rec.scores(self.rows)[self.rows]          # shipped score: [film, liked film]
        rec.year_w = 0
        self.no_year = rec.scores(self.rows)[self.rows]
        self.emb = rec.emb[self.rows] @ rec.emb[self.rows].T
        self.vectors = rec.vectors(self.rows)
        names = sorted({g for gs in rec.cat.genres.iloc[self.rows] for g in gs})
        G = np.array([[g in gs for g in names] for gs in rec.cat.genres.iloc[self.rows]], float)
        self.genres = G / np.maximum(G.sum(1, keepdims=True), 1)
        votes = pd.read_parquet(ROOT / 'data' / 'ratings.parquet').set_index('id').num_votes
        self.votes = np.log1p(votes[~votes.index.duplicated()].reindex(rec.ids[self.rows]).fillna(0).to_numpy(float))

    def matrix(self, keep):
        X = np.zeros((self.nu, self.ni), np.float32)
        X[self.u[keep], self.i[keep]] = 1
        return X

    def split(self, order):
        """(train, validation, test) matrices; the last 20% of each user's films by `order` is the test part."""
        rank = pd.Series(order).groupby(self.u).rank(method='first').to_numpy() - 1
        n = np.bincount(self.u)[self.u]
        part = np.maximum(n // 5, 1)
        test, val = rank >= n - part, (rank < n - part) & (rank >= n - 2 * part)
        out = [self.matrix(k) for k in (~test & ~val, val, test)]
        assert max((out[a] * out[b]).max() for a, b in ((0, 1), (0, 2), (1, 2))) == 0, 'a film is in two parts'
        return out


# measures --------------------------------------------------------------------
def top_k(S, seen, k=K):
    S = np.where(seen > 0, -np.inf, S)
    top = np.argpartition(-S, k, axis=1)[:, :k]
    return np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), axis=1, kind='stable'), 1)


def ndcg(top, truth):
    """Per user; NaN when the user has nothing to find."""
    n = truth.sum(1).astype(int)
    ideal = np.r_[0, DISC.cumsum()][np.minimum(n, K)]
    return (np.take_along_axis(truth, top, 1) * DISC).sum(1) / np.where(n, ideal, np.nan)


def recall(top, truth):
    n = truth.sum(1)
    return np.take_along_axis(truth, top, 1).sum(1) / np.where(n, np.minimum(n, K), np.nan)


# techniques: f(X, d, **settings) -> user x film scores --------------------------
def knn(W, k):
    """Keep each film's k largest weights (columns are the films being scored)."""
    W = W.copy()
    np.fill_diagonal(W, 0)
    if k < len(W):
        W[W < -np.partition(-W, k, axis=0)[k]] = 0
    return W


def cosine(X, shrink=0.0):
    G, n = X.T @ X, X.sum(0)
    return G / (np.sqrt(np.outer(n, n)) + shrink + 1e-9)


def chance(X, d, seed=0):
    return np.random.default_rng(seed).random(X.shape)


def popularity(X, d):
    return np.broadcast_to(X.sum(0), X.shape)


def profile(X, d, sim):
    return X @ getattr(d, sim).T


def best_match(X, d):
    return np.stack([d.content[:, x > 0].max(1) if x.any() else np.zeros(d.ni) for x in X])


def content_knn(X, d, k):
    return X @ knn(d.content.T, k)


def item_knn(X, d, k, shrink):
    return X @ knn(cosine(X, shrink), k)


def user_knn(X, d, k):
    return knn(cosine(X.T), k).T @ X


def pure_svd(X, d, f):
    V = np.linalg.svd(X, full_matrices=False)[2][:f]
    return X @ V.T @ V


def ials_factors(X, f, alpha, reg, rounds=8):
    """Implicit ALS (Hu, Koren & Volinsky, 2008): every unseen film is a weak negative."""
    V = np.random.default_rng(0).normal(0, 0.1, (X.shape[1], f))

    def solve(R, F):
        outer = (F[:, :, None] * F[:, None, :]).reshape(len(F), -1)
        A = F.T @ F + reg * np.eye(f) + alpha * (R @ outer).reshape(-1, f, f)
        return np.linalg.solve(A, ((1 + alpha) * (R @ F))[..., None])[..., 0]

    for _ in range(rounds):
        U = solve(X, V)
        V = solve(X.T, U)
    return solve(X, V), V


def ials(X, d, f, alpha, reg):
    U, V = ials_factors(X, f, alpha, reg)
    return U @ V.T


def rp3beta(X, d, k, beta):
    """Three-step random walk user > film > user > film, popular films divided down (Paudel et al., 2017)."""
    n = X.sum(0)
    W = (X / np.maximum(n, 1)).T @ (X / np.maximum(X.sum(1, keepdims=True), 1)) / np.maximum(n, 1) ** beta
    return X @ knn(W, k)


def ease_weights(X, lam, prior=0.0):
    """EASE (Steck, 2019): ridge regression between films with a zero diagonal. `prior` is what weights shrink to."""
    P = np.linalg.inv((X.T @ X).astype(float) + lam * np.eye(X.shape[1]))
    B = P @ (X.T @ X + lam * prior)
    return B - P * (np.diag(B) / np.diag(P))


def ease(X, d, lam):
    return X @ ease_weights(X, lam)


def ease_content(X, d, lam, k, c):
    """EASE whose weights shrink to our content neighbours instead of to zero, so unrated films still get a score."""
    return X @ ease_weights(X, lam, c * knn(d.content.T, k))


def _torch(seed=0):
    import torch
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    return torch


def pairwise(X, d, layers, steps, f=64, reg=1e-4):
    """BPR matrix factorisation (layers=0) or LightGCN (layers>0), trained to rank liked above unseen films."""
    torch = _torch()
    R = torch.tensor(X)
    u, i = R.nonzero(as_tuple=True)
    A = R / (R.sum(1, keepdim=True).clamp(min=1) * R.sum(0, keepdim=True).clamp(min=1)).sqrt()
    U = torch.nn.Parameter(torch.randn(X.shape[0], f) * 0.1)
    V = torch.nn.Parameter(torch.randn(X.shape[1], f) * 0.1)
    opt = torch.optim.Adam([U, V], lr=0.02)

    def spread():
        us, vs, a, b = U, V, U, V
        for _ in range(layers):
            a, b = A @ b, A.T @ a
            us, vs = us + a, vs + b
        return us / (layers + 1), vs / (layers + 1)

    for _ in range(steps):
        a, b = spread()
        j = torch.randint(X.shape[1], (len(u),))
        ok = R[u, j] == 0
        gap = (a[u] * (b[i] - b[j])).sum(1)[ok]
        loss = torch.nn.functional.softplus(-gap).mean() + reg * (U[u] ** 2 + V[i] ** 2 + V[j] ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        a, b = spread()
        return (a @ b.T).numpy()


def mult_vae(X, d, epochs, beta, hidden=200, f=64):
    """Variational autoencoder with a multinomial loss (Liang et al., 2018)."""
    torch = _torch()
    nn, R = torch.nn, torch.tensor(X)
    enc = nn.Sequential(nn.Dropout(0.5), nn.Linear(X.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, 2 * f))
    dec = nn.Sequential(nn.Linear(f, hidden), nn.Tanh(), nn.Linear(hidden, X.shape[1]))
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=2e-3)
    norm = nn.functional.normalize
    for _ in range(epochs):
        for batch in torch.randperm(len(R)).split(200):
            x = R[batch]
            mu, logvar = enc(norm(x)).chunk(2, 1)
            z = mu + torch.randn_like(mu) * (logvar / 2).exp()
            kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1).mean()
            loss = -(torch.log_softmax(dec(z), 1) * x).sum(1).mean() + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
    enc.eval()
    with torch.no_grad():
        return dec(enc(norm(R)).chunk(2, 1)[0]).numpy()


def grid(**options):
    out = [{}]
    for name, values in options.items():
        out = [{**o, name: v} for o in out for v in values]
    return out


LAMS = (30, 100, 300, 1000)
WARM = {
    'random': ('baseline', chance, [{}]),
    'popularity': ('baseline', popularity, [{}]),
    'content, mean of liked (shipped score)': ('content', profile, grid(sim=['content'])),
    'content, no year bonus': ('content', profile, grid(sim=['no_year'])),
    'content, embeddings only': ('content', profile, grid(sim=['emb'])),
    'content, closest liked film': ('content', best_match, [{}]),
    'content, k nearest neighbours': ('content', content_knn, grid(k=[5, 10, 20, 50, 100])),
    'item-kNN': ('neighbours', item_knn, grid(k=[20, 50, 100, 300], shrink=[0, 10, 50])),
    'user-kNN': ('neighbours', user_knn, grid(k=[20, 50, 100, 200])),
    'RP3beta random walk': ('graph', rp3beta, grid(k=[20, 50, 100, 300], beta=[0, 0.3, 0.6])),
    'PureSVD': ('factors', pure_svd, grid(f=[4, 8, 16, 32, 64])),
    'implicit ALS': ('factors', ials, grid(f=[32], alpha=[2, 10], reg=[3, 10, 30])),
    'BPR': ('factors', pairwise, grid(layers=[0], steps=[50, 150], reg=[1e-3])),
    'EASE': ('linear', ease, grid(lam=LAMS)),
    'LightGCN': ('neural', pairwise, grid(layers=[2], steps=[50, 150], reg=[1e-3])),
    'Mult-VAE': ('neural', mult_vae, grid(epochs=[15, 40], beta=[0.1, 0.3])),
    'EASE shrunk to content': ('hybrid', ease_content, grid(lam=LAMS, k=[20, 100], c=[0.01, 0.03, 0.1])),
}


def zscore(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def ranks(S):
    return np.argsort(np.argsort(-S, axis=1), axis=1)


def fit(d, techniques, train, val, test):
    """{name: (family, test-time scores, settings)}: settings picked on validation, then refitted on train + validation."""
    seen, out, tuned = train + val, {}, {}
    for name, (family, f, settings) in techniques.items():
        tried = [(np.nanmean(ndcg(top_k(S, train), val)), j, S)
                 for j, S in ((j, f(train, d, **s)) for j, s in enumerate(settings))]
        score, j, S = max(tried, key=lambda x: x[:2])
        tuned[name] = score, S
        out[name] = family, f(seen, d, **settings[j]), settings[j]
    return out, tuned


def warm(d, seed):
    """Random split: every technique, plus two blends."""
    train, val, test = d.split(np.random.default_rng(seed).random(len(d.u)))
    seen = train + val
    out, tuned = fit(d, WARM, train, val, test)
    base = 'content, k nearest neighbours'
    cf = max((n for n in out if out[n][0] in ('neighbours', 'graph', 'factors', 'linear', 'neural')),
             key=lambda n: tuned[n][0])
    mix = {w: w * zscore(tuned[base][1]) + (1 - w) * zscore(tuned[cf][1]) for w in np.arange(0.1, 1, 0.1).round(1)}
    w = max(mix, key=lambda w: np.nanmean(ndcg(top_k(mix[w], train), val)))
    out['weighted blend: content + best collaborative'] = (
        'hybrid', w * zscore(out[base][1]) + (1 - w) * zscore(out[cf][1]), {'content': w, 'with': cf})
    out['rank fusion: content + item-kNN + ALS + EASE'] = (
        'hybrid', sum(1 / (60 + ranks(out[n][1])) for n in (base, 'item-kNN', 'implicit ALS', 'EASE')), {})
    tail = np.argsort(np.argsort(-seen.sum(0))) >= d.ni // 5
    rows = {}
    for name, (family, S, s) in out.items():
        top = top_k(S, seen)
        rows[name] = dict(family=family, ndcg=ndcg(top, test), recall=recall(top, test), settings=s,
                          coverage=len(np.unique(top)) / d.ni, tail=tail[top].mean())
    assert np.nanmean(rows['random']['ndcg']) < np.nanmean(rows['popularity']['ndcg']), 'popularity must beat random'
    return rows


def cold(d, seed):
    """New films: a fifth of the films lose every like, then are ranked among themselves."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(d.ni) % 5
    X = d.matrix(slice(None))

    def mapped(train, new, lam, f=16):
        """Learn film factors from likes, then predict a new film's factors from its content (kernel ridge)."""
        U, V = ials_factors(train[:, ~new], f, 10, 10)
        A = d.content[np.ix_(~new, ~new)] + lam * np.eye((~new).sum())
        S = np.zeros(train.shape)
        S[:, new] = U @ (d.content[np.ix_(new, ~new)] @ np.linalg.solve(A, V)).T
        return S

    ideas = {
        'random': (lambda t, new, **s: chance(t, d, seed), [{}]),
        'IMDb votes only': (lambda t, new: np.broadcast_to(d.votes, t.shape), [{}]),
        'content, mean of liked (shipped score)': (lambda t, new: profile(t, d, 'content'), [{}]),
        'content, k nearest neighbours': (lambda t, new, k: content_knn(t, d, k), grid(k=[20, 50, 100, 300])),
        'content + IMDb votes': (lambda t, new, w: zscore(profile(t, d, 'content')) + w * zscore(d.votes[None]),
                                 grid(w=[0.3, 1, 3])),
        'content mapped to collaborative factors': (mapped, grid(lam=[0.3, 1, 3, 10])),
        'EASE shrunk to content': (lambda t, new, **s: ease_content(t, d, **s),
                                   grid(lam=LAMS, k=[100, 300], c=[0.03, 0.1])),
    }

    def run(f, s, hidden, new):
        """hidden: films without likes; new: the part of them being ranked."""
        S = f(X * ~hidden, hidden, **s)
        return ndcg(top_k(S, np.broadcast_to(~new, X.shape)), X * new)

    rows = {}
    test, val = fold == 0, fold == 1
    for name, (f, settings) in ideas.items():
        s = max(settings, key=lambda s: np.nanmean(run(f, s, test | val, val)))  # never sees the test films' likes
        rows[name] = dict(ndcg=run(f, s, test, test), settings=s)
    return rows


def recent(d, seed):
    """Time split: does the order of a user's likes help?"""
    train, val, test = d.split(d.t + np.random.default_rng(seed).random(len(d.t)) * 0.5)
    r = pd.DataFrame({'u': d.u, 'i': d.i, 't': d.t}).sort_values(['u', 't'], kind='stable')

    def ordered(X):
        """Kept likes with their distance from the newest one (0 = newest)."""
        k = r[X[r.u, r.i] > 0]
        return k.assign(back=k.groupby('u').cumcount(ascending=False))

    def decayed(X, half):
        k, W = ordered(X), np.zeros_like(X)
        W[k.u, k.i] = 0.5 ** (k.back / half)
        return W

    def markov(X, d, k, half):
        """What people liked next after each film, started from the user's latest films."""
        o = ordered(X)
        a, b = o.i.to_numpy()[:-1], o.i.to_numpy()[1:]
        same = o.u.to_numpy()[:-1] == o.u.to_numpy()[1:]
        T = np.zeros((d.ni, d.ni), np.float32)
        np.add.at(T, (a[same], b[same]), 1)
        T = T / (T.sum(1, keepdims=True) + 5)
        return decayed(X, half) @ knn(T, k)

    halves = [0.01, 3, 10, 30]
    ideas = {
        'popularity': ('', popularity, [{}]),
        'content, k nearest neighbours': ('', content_knn, grid(k=[5, 20, 50, 100])),
        'content, recency weighted': ('', lambda X, d, k, half: decayed(X, half) @ knn(d.content.T, k),
                                      grid(k=[20, 100], half=halves)),
        'Markov chain': ('', markov, grid(k=[50, 300], half=halves)),
        'EASE': ('', ease, grid(lam=LAMS)),
        'EASE, recency weighted': ('', lambda X, d, lam, half: decayed(X, half) @ ease_weights(X, lam),
                                   grid(lam=LAMS, half=halves)),
    }
    out, _ = fit(d, ideas, train, val, test)
    return {n: dict(ndcg=ndcg(top_k(S, train + val), test), settings=s) for n, (_, S, s) in out.items()}


# re-ranking ------------------------------------------------------------------
def calibrated(rel, P, target, lam, k=K):
    """Match the list's genre mix to the user's own (Steck, 2018), greedily."""
    picked, mix = [], np.zeros(P.shape[1])
    for n in range(1, k + 1):
        q = 0.99 * (mix + P) / n + 0.01 * target
        kl = (target * np.log((target + 1e-12) / (q + 1e-12))).sum(1)
        gain = (1 - lam) * rel - lam * kl
        gain[picked] = -np.inf
        picked.append(int(gain.argmax()))
        mix += P[picked[-1]]
    return np.array(picked)


def xquad(rel, P, target, lam, k=K):
    """Cover the user's genres, each one worth less once shown (Santos et al., 2010)."""
    picked, left = [], np.ones(P.shape[1])
    for _ in range(k):
        gain = (1 - lam) * rel + lam * (P * target * left).sum(1)
        gain[picked] = -np.inf
        picked.append(int(gain.argmax()))
        left *= 1 - P[picked[-1]]
    return np.array(picked)


def rerank(d, seed, pool=50):
    """Accuracy against variety, on top of EASE shrunk to content."""
    train, val, test = d.split(np.random.default_rng(seed).random(len(d.u)))
    seen = train + val
    S = ease_content(seen, d, **fit(d, {'x': WARM['EASE shrunk to content']}, train, val, test)[0]['x'][2])
    users = np.random.default_rng(seed).permutation(d.nu)[:400]
    pools = top_k(S, seen, pool)
    ways = {('none', 0): None}
    ways |= {(n, x): (lambda r, p, t, n=n, x=x: diversify(d.vectors[p], r, K, n, x))
             for n in ('mmr', 'dpp', 'ssd') for x in (0.1, 0.3, 0.5)}
    ways |= {(n, x): (lambda r, p, t, f=f, x=x: f(r, d.genres[p], t, x))
             for n, f in (('xquad', xquad), ('calibrated', calibrated)) for x in (0.1, 0.3, 0.5)}
    rows = {}
    for way, f in ways.items():
        top, genres, miss = [], [], []
        for u in users:
            p, target = pools[u], d.genres[seen[u] > 0].mean(0)
            r = S[u, p]
            r = (r - r.min()) / (np.ptp(r) + 1e-12)
            top.append(p[:K] if f is None else p[f(r, p, target)])
            mix = d.genres[top[-1]].mean(0)
            genres.append(np.exp(-(mix[mix > 0] * np.log(mix[mix > 0])).sum()))
            q = 0.99 * mix + 0.01 * target
            miss.append((target[target > 0] * np.log(target[target > 0] / q[target > 0])).sum())
        rows[way] = dict(ndcg=ndcg(np.array(top), test[users]), genres=np.mean(genres), miss=np.mean(miss),
                         settings={}, users=users)
    return rows


PROFILES = {'Space and robots': ['Star Wars', 'Alien', 'Blade Runner', 'The Matrix', 'The Terminator', 'Interstellar',
                                 'Star Trek', 'WALL·E', 'Inception', 'Arrival'],
            'Family animation': ['Toy Story', 'Shrek', 'Finding Nemo', 'Ice Age', 'Kung Fu Panda', 'Moana',
                                 'Aladdin', 'Zootopia', 'How to Train Your Dragon'],
            'Crime': ['Pulp Fiction', 'The Godfather', 'Goodfellas', 'Fargo', 'Reservoir Dogs', 'Heat',
                      'The Departed', 'Casino', 'Scarface']}


def examples(d, seed):
    """Top 5 per technique for made-up viewers (no MovieLens user is shown), settings from the seed 0 validation split."""
    names = ['popularity', 'content, k nearest neighbours', 'item-kNN', 'implicit ALS', 'EASE', 'LightGCN',
             'EASE shrunk to content']
    chosen, _ = fit(d, {n: WARM[n] for n in names}, *d.split(np.random.default_rng(seed).random(len(d.u))))
    key = {norm_title(t): i for i, t in reversed(list(enumerate(d.titles)))}
    fans = {n: [key[norm_title(t)] for t in ts if norm_title(t) in key] for n, ts in PROFILES.items()}
    X = np.vstack([d.matrix(slice(None)), np.zeros((len(fans), d.ni), np.float32)])
    for j, liked in enumerate(fans.values()):
        X[d.nu + j, liked] = 1
    tops = {n: top_k(WARM[n][1](X, d, **chosen[n][2]), X, 5)[d.nu:] for n in names}
    return {who: ([d.titles[i] for i in liked], {n: [d.titles[i] for i in tops[n][j]] for n in names})
            for j, (who, liked) in enumerate(fans.items())}


# report ----------------------------------------------------------------------
PARTS = {'warm': warm, 'cold': cold, 'recent': recent, 'rerank': rerank, 'examples': examples}


def job(d, part, seed):
    start = time.perf_counter()
    out = PARTS[part](d, seed)
    print(f'{d.name} {part} seed {seed}: {time.perf_counter() - start:.0f} s', flush=True)
    return out


def table(runs, base, extra=()):
    """runs: one {technique: row} per seed. The interval is over users, each user's gain averaged over the seeds."""
    rng = np.random.default_rng(0)
    lines = ['| technique | ' + ' | '.join(t for t, _ in extra) + (' | ' if extra else '')
             + f'nDCG@10 | per seed | minus {base}, 95% CI | settings (seed 0) |']
    lines.append('|' + '---|' * (lines[0].count('|') - 1))
    mean = {n: [np.nanmean(r[n]['ndcg']) for r in runs] for n in runs[0]}
    for n in sorted(mean, key=lambda n: -np.mean(mean[n])):
        gap = np.array([r[n]['ndcg'] - r[base]['ndcg'] for r in runs])
        gap = np.nanmean(gap[:, ~np.isnan(gap).all(0)], axis=0)
        lo, hi = np.percentile(gap[rng.integers(0, len(gap), (1000, len(gap)))].mean(1), [2.5, 97.5])
        s = ', '.join(f'{k} {v}' for k, v in runs[0][n]['settings'].items())
        cells = [f(runs, n) for _, f in extra]
        lines.append('| ' + ' | '.join([n, *cells, f'{np.mean(mean[n]):.3f}', ' '.join(f'{m:.3f}' for m in mean[n]),
                                        f'{gap.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]', s]) + ' |')
    return lines


def average(field, form='{:.3f}'):
    return lambda runs, n: form.format(np.mean([np.nanmean(r[n][field]) for r in runs]))


def self_check():
    truth = np.zeros((2, 12))
    truth[0, [3, 5]] = 1
    top = top_k(np.arange(24.0).reshape(2, 12), np.zeros((2, 12)))
    assert top[0].tolist() == list(range(11, 1, -1))
    expected = (DISC[6] + DISC[8]) / (DISC[0] + DISC[1])     # films 5 and 3 land at places 7 and 9
    assert np.isclose(ndcg(top, truth)[0], expected) and np.isnan(ndcg(top, truth)[1])
    X = (np.random.default_rng(0).random((60, 12)) < 0.3).astype(np.float32)
    assert np.allclose(np.diag(ease_weights(X, 5.0, np.ones((12, 12)))), 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--small', required=True)
    p.add_argument('--one', required=True)
    p.add_argument('--jobs', type=int, default=6)
    a = p.parse_args()
    self_check()
    data = {'small': Data('small', a.small), '1m': Data('1m', a.one)}
    todo = [(n, part, s) for part in ('warm', 'rerank', 'recent', 'cold') for n in data for s in SEEDS]
    todo.append(('small', 'examples', 0))
    with ProcessPoolExecutor(a.jobs) as pool:
        done = {(n, part, s): pool.submit(job, data[n], part, s) for n, part, s in todo}
        done = {k: f.result() for k, f in done.items()}
    lines = ['# Recommendation techniques side by side', '', __doc__.split('\n\n')[1].replace('\n', ' '), '',
             'Settings are picked on a validation part, then the technique is refitted and scored once on the test part. '
             'Three random seeds; intervals are over users and are not corrected for the number of techniques.', '']
    for n, d in data.items():
        gaps = pd.Series(d.t).groupby(d.u).agg(lambda t: t.max() - t.min())
        lines += [f'## MovieLens {n}', '', f'{d.nu:,} users with {MIN_LIKES}+ liked catalogue films, {d.ni:,} films, '
                  f'{len(d.u):,} likes. {(gaps < 86400).mean():.0%} of users gave all of them within one day.', '',
                  '### Every technique', '']
        runs = [done[n, 'warm', s] for s in SEEDS]
        lines += table(runs, 'content, mean of liked (shipped score)',
                       [('family', lambda r, t: r[0][t]['family']), ('recall@10', average('recall')),
                        ('films ever shown', average('coverage', '{:.0%}')), ('long tail', average('tail', '{:.0%}'))])
        lines += ['', '### New films nobody has rated yet', '']
        lines += table([done[n, 'cold', s] for s in SEEDS], 'content, mean of liked (shipped score)')
        lines += ['', "### Predicting each user's latest likes (one time split; seeds only break ties)", '']
        lines += table([done[n, 'recent', s] for s in SEEDS], 'EASE')
        lines += ['', '### Re-ranking for variety (400 users per seed, top 50 pool)', '',
                  '| method | strength | nDCG@10 | effective genres | distance from the user\'s genre mix |',
                  '|---|---|---|---|---|']
        runs = [done[n, 'rerank', s] for s in SEEDS]
        lines += [f'| {w} | {x} | {average("ndcg")(runs, (w, x))} | {average("genres", "{:.2f}")(runs, (w, x))} | '
                  f'{average("miss")(runs, (w, x))} |' for w, x in runs[0]]
        lines.append('')
    lines += ['## What each technique would show', '', 'Made-up viewers, trained on MovieLens small.', '']
    for who, (liked, tops) in done['small', 'examples', 0].items():
        lines += [f'**{who}** (likes {", ".join(liked)})', '', '| technique | top 5 |', '|---|---|',
                  *(f'| {n} | {" · ".join(t)} |' for n, t in tops.items()), '']
    lines += ['Data: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. '
              'ACM TiiS 5, 4: 19. https://doi.org/10.1145/2827872']
    (ROOT / 'research' / 'results_technique_showcase.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
