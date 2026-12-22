"""Group the catalogue into niches: small sets of titles that are relevant together. Writes data/niches.parquet.

Mutual-kNN graph -> consensus of several Louvain runs -> size cap -> second pass for leftovers -> families -> names.
Needs data/index (scripts/build_index.py); uses data/wikidata.parquet for language and subjects when present.
Usage: python scripts/build_niches.py
"""
import math
import re
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import louvain_communities
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mini_imdb.data.catalog import ROOT  # noqa: E402
from mini_imdb.recommend.similar import Recommender  # noqa: E402

SPACE, KNN = 'hybrid', 20  # similarity space and k, picked on the tuning half (research/niches_eval.py)
LANG_W = 0.5              # weight of the language/country one-hot next to the unit text embedding
FLOOR_Q = 0.2             # an edge needs a cosine above this quantile of all top-k neighbour cosines
RESOLUTION = 4.0
SEEDS = 10
CONSENSUS = 0.6           # share of runs in which the two ends of an edge must land together
MAX_SIZE, MIN_SIZE = 60, 5
VOTERS, MIN_VOTES, MIN_WILSON = 10, 3, 0.4
FAMILY_NEAREST, FAMILY_LINKS, FAMILY_MAX = 3, 0.1, 200
INDUSTRY = {'Hindi': 'Bollywood', 'United Kingdom': 'British', 'India': 'Indian', 'United States': 'American',
            'Canada': 'Canadian', 'France': 'French', 'Japan': 'Japanese', 'South Korea': 'Korean',
            'Spain': 'Spanish', 'China': 'Chinese', 'Germany': 'German', 'Italy': 'Italian', 'Mexico': 'Mexican',
            'Australia': 'Australian', 'Egypt': 'Egyptian', 'Turkey': 'Turkish', 'Nigeria': 'Nigerian'}
NOT_A_GENRE = {'international', 'british', 'korean', 'spanish-language', 'independent', 'special interest'}


def mutual_knn(similarity, n, k, floor_q=FLOOR_Q, chunk=1000):
    """(neighbours (n, k), their cosines (n, k), floor, mutual edges (m, 2), edge weights).

    similarity(rows) -> (n, len(rows)). An edge survives only if each end is in the other's top k and the cosine
    is above the floor.
    """
    nb, sim = np.zeros((n, k), np.int64), np.zeros((n, k), np.float32)
    for start in range(0, n, chunk):
        rows = np.arange(start, min(start + chunk, n))
        S = np.array(similarity(rows), np.float32).T
        S[np.arange(len(rows)), rows] = -np.inf
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        val = np.take_along_axis(S, top, 1)
        order = np.argsort(-val, axis=1, kind='stable')
        nb[rows], sim[rows] = np.take_along_axis(top, order, 1), np.take_along_axis(val, order, 1)
    floor = float(np.quantile(sim, floor_q))
    weights = {(i, int(j)): float(s) for i in range(n) for j, s in zip(nb[i], sim[i]) if s >= floor}
    edges = sorted((i, j) for i, j in weights if i < j and (j, i) in weights)
    return nb, sim, floor, np.array(edges, np.int64).reshape(-1, 2), np.array([weights[e] for e in edges])


def _graph(nodes, edges, weights):
    G = nx.Graph()
    G.add_nodes_from(nodes)      # sorted input keeps Louvain deterministic for a seed
    G.add_weighted_edges_from((int(a), int(b), float(w)) for (a, b), w in zip(edges, weights))
    return G


def split(G, max_size=MAX_SIZE, resolution=RESOLUTION):
    """G's nodes in groups of at most max_size: Louvain on the subgraph, sharper each time it does not cut."""
    nodes = sorted(G)
    if len(nodes) <= max_size:
        return [nodes]
    edges = sorted(tuple(sorted(e)) for e in G.edges)
    sub = _graph(nodes, edges, [G[a][b]['weight'] for a, b in edges])
    while resolution <= 256:
        parts = louvain_communities(sub, resolution=resolution, seed=0)
        if len(parts) > 1:
            return [g for part in sorted(parts, key=min) for g in split(sub.subgraph(part), max_size, resolution)]
        resolution *= 2
    return [nodes[i:i + max_size] for i in range(0, len(nodes), max_size)]   # a clique Louvain will not cut


def consensus(n, edges, weights, seeds=SEEDS, resolution=RESOLUTION, share=CONSENSUS,
              max_size=MAX_SIZE, min_size=MIN_SIZE):
    """(labels, confidence): stable communities. -1 = no stable community of at least min_size."""
    labels, conf = np.full(n, -1), np.zeros(n)
    if not len(edges):
        return labels, conf
    G = _graph(range(n), edges, weights)
    together = np.zeros(len(edges))
    for seed in range(seeds):
        lab = np.zeros(n, np.int64)
        for c, part in enumerate(louvain_communities(G, resolution=resolution, seed=seed)):
            lab[list(part)] = c
        together += lab[edges[:, 0]] == lab[edges[:, 1]]
    together /= seeds
    stable = _graph(range(n), edges[together >= share], weights[together >= share])
    groups = [g for c in sorted(nx.connected_components(stable), key=min) if len(c) >= min_size
              for g in split(stable.subgraph(c), max_size, resolution) if len(g) >= min_size]
    for c, g in enumerate(sorted(groups, key=lambda g: (-len(g), g[0]))):
        labels[g] = c
    # confidence of a core member: mean co-assignment with its graph neighbours in the same niche
    total, count = np.zeros(n), np.zeros(n)
    same = (labels[edges[:, 0]] == labels[edges[:, 1]]) & (labels[edges[:, 0]] >= 0)
    for end in (0, 1):
        np.add.at(total, edges[same, end], together[same])
        np.add.at(count, edges[same, end], 1)
    return labels, total / np.maximum(count, 1)


def wilson_lower(successes, n, z=1.645):
    if not n:
        return 0.0
    p = successes / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def second_pass(labels, conf, nb, sim, floor, max_size=MAX_SIZE):
    """Place -1 titles by a vote of their nearest core-labelled neighbours, only with clear support."""
    labels, conf = labels.copy(), conf.copy()
    offers = []
    for i in np.flatnonzero(labels < 0):
        votes = Counter(labels[j] for j, s in zip(nb[i], sim[i]) if s >= floor and labels[j] >= 0)
        if not votes:
            continue
        niche, v = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))
        lb = wilson_lower(v, sum(votes.values()))
        if v >= MIN_VOTES and lb >= MIN_WILSON:
            offers.append((lb, int(i), int(niche)))
    size = Counter(labels[labels >= 0])
    for lb, i, niche in sorted(offers, key=lambda o: (-o[0], o[1])):
        if size[niche] < max_size:
            labels[i], conf[i], size[niche] = niche, lb, size[niche] + 1
    return labels, conf


def families(labels, emb, edges, max_size=FAMILY_MAX):
    """family_id per title: niches merged only when mutually near in embedding space AND well linked in the graph."""
    m = labels.max() + 1
    if m < 2:
        return labels.copy()
    cent = normalize(np.stack([emb[labels == c].mean(0) for c in range(m)]))
    close = cent @ cent.T
    np.fill_diagonal(close, -np.inf)
    near = [set(row) for row in np.argsort(-close, axis=1)[:, :FAMILY_NEAREST].tolist()]
    size = np.bincount(labels[labels >= 0], minlength=m)
    ends = labels[edges]
    cross = Counter(tuple(sorted(p)) for p in ends[(ends >= 0).all(1) & (ends[:, 0] != ends[:, 1])].tolist())
    root, total = list(range(m)), size.tolist()

    def find(c):
        while root[c] != c:
            c = root[c] = root[root[c]]
        return c

    for (a, b), links in sorted(cross.items(), key=lambda kv: (-kv[1] / min(size[list(kv[0])]), kv[0])):
        ra, rb = find(a), find(b)
        if (ra != rb and links / min(size[a], size[b]) >= FAMILY_LINKS and b in near[a] and a in near[b]
                and total[ra] + total[rb] <= max_size):
            root[max(ra, rb)] = min(ra, rb)
            total[min(ra, rb)] = total[ra] + total[rb]
    ids = {r: f for f, r in enumerate(sorted({find(c) for c in range(m)}))}
    return np.array([ids[find(c)] if c >= 0 else -1 for c in labels])


def regions(cat, wikidata):
    """Per title: its non-English original language, else its first country, else None (no signal)."""
    language = {} if wikidata is None else dict(zip(wikidata.id, wikidata.original_language))
    out = []
    for i, countries in zip(cat.id, cat.countries):
        known = language.get(i)
        first = known[0] if known is not None and len(known) else None
        out.append(first if first and first != 'English' else (countries[0] if countries else None))
    return out


def lang_vectors(emb, region):
    """The text embedding plus a weighted language/country one-hot, renormalised."""
    groups = {g: c for c, g in enumerate(sorted({g for g in region if g}))}
    hot = np.zeros((len(region), len(groups)), np.float32)
    for i, g in enumerate(region):
        if g:
            hot[i, groups[g]] = LANG_W
    return normalize(np.hstack([emb, hot]))


def space(R, region, kind):
    """similarity(rows) -> (all titles, rows) for one of 'bge', 'lang', 'hybrid'."""
    if kind == 'hybrid':
        return R.content
    X = lang_vectors(R.emb, region) if kind == 'lang' else R.emb
    return lambda rows: X @ X[rows].T


_WORD = re.compile(r"[a-z][a-z']{2,}")
_DULL = set(ENGLISH_STOP_WORDS) | set(
    'movie movies film films series season episode episodes show shows story stories new life lives world man men '
    'woman women young old years year day days time love family friends follow follows finds find takes make way '
    'one two three must get gets set based true documentary drama comedy special feature documentaries dramas '
    'comedies features tale journey people help goes look looks just like also'.split())


def names(cat, labels, region, wikidata, top=3, min_share=0.2):
    """One name per niche: '<industry> <main genre>: distinctive terms' (class-based TF-IDF over the members)."""
    subjects = {} if wikidata is None else dict(zip(wikidata.id, wikidata.subjects))
    docs = []
    for i, genres, text in zip(cat.id, cat.genres, cat.description):
        extra = [s.lower() for s in subjects.get(i, [])]
        docs.append({w for w in _WORD.findall(text.lower()) if w not in _DULL} | set(genres) | set(extra))
    df = Counter(t for d in docs for t in d)
    genre_names = {g for gs in cat.genres for g in gs}
    genre_lists = list(cat.genres)
    out = {}
    for c in range(labels.max() + 1):
        rows = np.flatnonzero(labels == c)
        here = Counter(t for r in rows for t in docs[r])
        need = max(3, min_share * len(rows))
        score = {t: h / len(rows) * math.log(len(docs) / df[t]) for t, h in here.items()
                 if h >= need and t not in genre_names}
        terms = sorted(score, key=lambda t: (-score[t], t))[:top]
        kinds = Counter(g for r in rows for g in genre_lists[r] if g not in NOT_A_GENRE)
        genre = min(kinds, key=lambda g: (-kinds[g], g)) if kinds else 'titles'
        known = Counter(region[r] for r in rows if region[r])
        lead = ''
        if known:
            place, hits = known.most_common(1)[0]
            if hits >= 0.6 * sum(known.values()) and sum(known.values()) >= 0.4 * len(rows):
                lead = INDUSTRY.get(place, place)
                lead = '' if lead == 'American' else lead + ' '
        out[c] = f'{lead}{genre}' + (f': {", ".join(terms)}' if terms else '')
    return out


def load_wikidata(path: Path = ROOT / 'data' / 'wikidata.parquet'):
    return pd.read_parquet(path) if path.exists() else None


def build(R, region, kind=SPACE, k=KNN):
    """(labels, family, confidence, core labels, edges) for every catalogue row."""
    nb, sim, floor, edges, weights = mutual_knn(space(R, region, kind), len(region), k)
    core, conf = consensus(len(region), edges, weights)
    # voters look further than the graph does
    if k < VOTERS:
        nb, sim = mutual_knn(space(R, region, kind), len(region), VOTERS)[:2]
    labels, conf = second_pass(core, conf, nb[:, :VOTERS], sim[:, :VOTERS], floor)
    return labels, families(labels, R.emb, edges), conf, core, edges


def main(out: Path = ROOT / 'data' / 'niches.parquet'):
    R = Recommender.load()
    wikidata = load_wikidata()
    region = regions(R.cat, wikidata)
    labels, family, conf, _, _ = build(R, region)
    title = names(R.cat, labels, region, wikidata)
    pd.DataFrame({'id': R.ids, 'niche_id': labels, 'family_id': family,
                  'niche_name': [title.get(c, '') for c in labels],
                  'confidence': np.where(labels >= 0, conf, 0).round(3)}).to_parquet(out, index=False)
    print(f'{labels.max() + 1} niches, {(labels < 0).mean():.1%} unassigned -> {out}')


if __name__ == '__main__':
    main()
