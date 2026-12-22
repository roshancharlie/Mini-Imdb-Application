"""Does the film-person graph add anything to the shipped recommender (held-out nDCG@10 vs MovieLens co-likes)?
The shipped score already counts top-3 cast x2 and directors x3, so every row here is the increment on top of it.

Usage: python research/people_graph.py --movielens <ml-32m dir>   (research-only data: never commit it)
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags
from sklearn.preprocessing import normalize

from people_common import ROOT, load_catalog, titles
import build_index
from eval_recommender import ground_truth
from recommender_cross_science import Data, Table, best, cosine

args = argparse.ArgumentParser()
args.add_argument('--movielens', type=Path, required=True)
ml = args.parse_args().movielens

cat = load_catalog()
cand, truths, queries, _ = ground_truth(ml, cat)
sub = cat.iloc[cand].reset_index(drop=True)
data = Data(sub, truths['all'], queries)

# films x people over the whole catalogue (names, so it can ship without Wikidata)
people = {}
pairs = [(f, people.setdefault(n, len(people))) for f, (c, d) in enumerate(zip(cat.cast, cat.directors))
         for n in {x for x in c + d if not x.isdigit()}]
film, person = np.array(pairs).T


def incidence(person_column):
    X = csr_matrix((np.ones(len(film), np.float32), (film, person_column)), shape=(len(cat), len(people)))
    X.data[:] = 1
    return X


def features(X):
    """{name: candidates x candidates score}."""
    df = np.asarray(X.sum(0)).ravel()
    rare = diags(1 / np.log(1 + np.maximum(df, 1)))
    C = X[cand]
    out = {'shared people, Adamic-Adar discount': (C @ rare @ C.T).toarray()}
    A = (X.T @ X).tocsr()                       # person-person: films together
    A.setdiag(0)
    A.data[A.data < 2] = 0                      # "frequent" collaborator = at least two films
    A.eliminate_zeros()
    two = normalize(C @ normalize(A, norm='l1'))
    out['shares a frequent collaborator (2 hops)'] = (two @ normalize(C).T).toarray()

    # personalised PageRank on the bipartite film-person graph, seeded at each candidate
    G = bmat([[None, X], [X.T, None]], format='csr')
    P = (G @ diags(1 / np.maximum(np.asarray(G.sum(0)).ravel(), 1))).astype(np.float32)
    seeds = np.zeros((G.shape[0], len(cand)), np.float32)
    seeds[cand, np.arange(len(cand))] = 1
    for restart in (0.3, 0.6):
        parts = []
        for start in range(0, len(cand), 1000):
            s = seeds[:, start:start + 1000]
            r = s
            for _ in range(8):
                r = restart * s + (1 - restart) * (P @ r)
            parts.append(r[cand])
        out[f'personalised PageRank, restart {restart}'] = np.hstack(parts)
    for f in out.values():
        np.fill_diagonal(f, 0)
        f /= np.maximum(f.max(0), 1e-12)      # per query
    return out


X = incidence(person)
real = features(X)
shuffled = features(incidence(np.random.default_rng(0).permutation(person)))  # keeps every degree

C = cosine(build_index.count_matrix(sub))
emb = np.load(ROOT / 'data' / 'index' / 'bge.npy')[cand].astype(np.float32)
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
S = 0.65 * C + 0.35 * (emb @ emb.T) + data.year(0.2, 10)
base_top = data.top(S[:, data.test], data.test)
print(f'{len(cand)} films, {len(data.tune)} tune / {len(data.test)} held-out queries, {len(people)} people\n')
table = Table(data, base_top)
table.row('**shipped score** (no diversity re-rank)', table.base)
W = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
chosen = {}
for name in real:
    for label, F in [(name, real[name]), (f'  control: {name}, people shuffled', shuffled[name])]:
        score = lambda w, q, F=F: S[:, q] + w * F[:, q]  # noqa: E731
        w = best(data, W, score)
        table.scores(f'{label}, w', w, score)
        chosen[label] = data.acc(data.top(score(w, data.test), data.test), data.test)
    table.scores(f'{name} alone (no content), w', 1, lambda w, q, F=real[name]: F[:, q])

# which query industries gain
ind = titles().set_index('id').industry
q_ind = sub.id.map(ind).fillna('unmatched').to_numpy()[data.test]
base = table.base[0]
print('\nHeld-out nDCG@10 minus shipped score, by industry of the query film\n')
print('| industry | queries | ' + ' | '.join(real) + ' |\n|---|---|' + '---|' * len(real))
rng = np.random.default_rng(0)
for name in sorted(set(q_ind), key=lambda n: -(q_ind == n).sum()):
    m = q_ind == name
    cells = []
    for feat in real:
        diff = (chosen[feat] - base)[m]
        lo, hi = np.percentile(diff[rng.integers(0, len(diff), (2000, len(diff)))].mean(1), [2.5, 97.5])
        cells.append(f'{diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
    print(f'| {name} | {m.sum()} | ' + ' | '.join(cells) + ' |')
