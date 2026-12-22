"""Full Wikidata filmographies (not just the streaming catalogue) for the most-seen people, then two
out-of-time tests: (1) does recent work predict the next film's industry/genre better than the whole career?
(2) does an industry+genre+era profile predict new co-stars better than "popular in your industry"?"""
from collections import Counter

import numpy as np

from people_common import industry, titles, wikidata

SAMPLE, SPLIT = 300, 2016  # shortcut: small sample to stay inside the WDQS budget; raise it for a firmer answer
films = titles()
films = films[(films.type == 'Movie') & ~films.genres.map(lambda g: 'documentary' in g)]
count = Counter(p for f in films.itertuples() for p in f.cast_ids | f.director_ids)
sample = [p for p, _ in sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))[:SAMPLE]]

types = ' '.join('wd:' + t for t in wikidata.FILM_TYPES.split())
edges = []
for s in range(0, len(sample), 100):                  # edges first, attributes later: no cross products
    people = ' '.join('wd:' + p for p in sample[s:s + 100])
    edges += wikidata.sparql(f'SELECT ?p ?i WHERE {{ VALUES ?p {{{people}}} ?i wdt:P161|wdt:P57 ?p. '
                             f'?i wdt:P31 ?t. VALUES ?t {{{types}}} }}')
work = {}
for e in edges:
    work.setdefault(e['p'], set()).add(e['i'])
items = set().union(*work.values())
info = {i: {'year': None, 'lang': set(), 'origin': set(), 'genre': set()} for i in items}
for r in wikidata.by_items(items, '?i wdt:P577 ?d.'):
    if r['d'][:4].isdigit():
        y, old = int(r['d'][:4]), info[r['i']]['year']
        info[r['i']]['year'] = min(y, old or y)
for r in wikidata.by_items(items, f'?i wdt:P364 ?l. ?l rdfs:label ?n. {wikidata.LANG}'):
    info[r['i']]['lang'].add(r['n'])
for r in wikidata.by_items(items, '?i wdt:P495 ?o.'):
    info[r['i']]['origin'].add(r['o'])
for r in wikidata.by_items(items, '?i wdt:P136 ?g.'):
    info[r['i']]['genre'].add(r['g'])
for d in info.values():
    d['ind'] = industry(d['lang'], d['origin'], [])

# How much bigger is a full filmography than what the catalogue can show?
print(f'{len(work)} people, {len(items)} films in their Wikidata filmographies; '
      f'{len(items & set(films.wikidata_id))} are in the catalogue.\n')
def main_industry(found):
    return {p: Counter(info[i]['ind'] for i in f if info[i]['ind'] != 'Unknown').most_common(1) for p, f in found.items()}


main = main_industry(work)
main = {p: m[0][0] for p, m in main.items() if m}
here = set(films.wikidata_id)
print('| main industry | people | films per person (median) | in catalogue (median) | share in catalogue |')
print('|---|---|---|---|---|')
for name, n in Counter(main.values()).most_common(10):
    ps = [p for p in main if main[p] == name]
    total, inside = [len(work[p]) for p in ps], [len(work[p] & here) for p in ps]
    print(f'| {name} | {n} | {np.median(total):.0f} | {np.median(inside):.0f} | {sum(inside) / sum(total):.0%} |')

# 1. career drift: predict each dated film from the person's earlier films
dated = {p: sorted((info[i]['year'], i) for i in f if info[i]['year']) for p, f in work.items()}
rng = np.random.default_rng(0)


def mode(history, key):
    c = Counter(v for _, i in history for v in ([info[i][key]] if key == 'ind' else info[i][key]) if v != 'Unknown')
    return max(sorted(c), key=c.get) if c else None


print('\n| predict the next film from | industry hit | genre hit |\n|---|---|---|')
hits = {}
for label, window in [('whole career so far', 0), ('last 5 films', 5), ('last film', 1)]:
    hits[label] = {}
    for key in ('ind', 'genre'):
        per_person = []
        for history in dated.values():
            got = []
            for k in range(5, len(history)):
                year = history[k][0]
                past = [h for h in history[:k] if h[0] < year]     # same-year films cannot inform each other
                truth = info[history[k][1]][key]
                truth = {truth} - {'Unknown'} if key == 'ind' else truth
                if past and truth:
                    got.append(mode(past[-window:], key) in truth)
            if got:
                per_person.append(np.mean(got))
        hits[label][key] = np.array(per_person)
    print(f'| {label} | {hits[label]["ind"].mean():.1%} | {hits[label]["genre"].mean():.1%} |')
for key, word in [('ind', 'industry'), ('genre', 'genre')]:
    diff = hits['last 5 films'][key] - hits['whole career so far'][key]
    lo, hi = np.percentile(diff[rng.integers(0, len(diff), (2000, len(diff)))].mean(1), [2.5, 97.5])
    print(f'\nLast 5 minus whole career, {word}: {diff.mean():+.1%} [{lo:+.1%}, {hi:+.1%}], {len(diff)} people.')

# 2. "actors like X": who will X newly work with from SPLIT on?
before = {p: {i for y, i in h if y < SPLIT} for p, h in dated.items()}
after = {p: {i for y, i in h if y >= SPLIT} for p, h in dated.items()}
people = sorted(p for p in work if before[p])
index = {p: n for n, p in enumerate(people)}
vocab = {}
rows, cols = [], []
for p in people:
    for i in before[p]:
        d = info[i]
        keys = [('i', d['ind']), ('d', min(y for y, j in dated[p] if j == i) // 10)] + [('g', g) for g in d['genre']]
        for k in keys:
            rows.append(index[p])
            cols.append(vocab.setdefault(k, len(vocab)))
P = np.zeros((len(people), len(vocab)), np.float32)
np.add.at(P, (rows, cols), 1)
P /= np.linalg.norm(P, axis=1, keepdims=True)

past_films = sorted(set().union(*before.values()))
column = {f: n for n, f in enumerate(past_films)}
M = np.zeros((len(people), len(past_films)), np.float32)
for p in people:
    M[index[p], [column[f] for f in before[p]]] = 1
together = (M @ M.T) > 0
new_films = {}
for p in people:
    for f in after[p]:
        new_films.setdefault(f, set()).add(index[p])
future = [set() for _ in people]
for cast in new_films.values():
    for a in cast:
        future[a] |= cast - {a}
for a in range(len(people)):
    future[a] = {b for b in future[a] if not together[a, b]}

A = together.astype(np.float32)
np.fill_diagonal(A, 0)
adamic = (A / np.log(2 + A.sum(1))) @ A
size = M.sum(1)
early = main_industry(before)                              # no post-split films
group = np.array([early[p][0][0] if early.get(p) else 'Unknown' for p in people])
same = (group[:, None] == group[None, :]).astype(np.float32)
popular = same * (1 + size)                                # most prolific people of your own industry
popular /= popular.max()
methods = {'baseline: most prolific in your industry': popular,
           'profile cosine (industry+genre+decade)': P @ P.T,
           'profile cosine within your industry, prolific tie-break': (P @ P.T) * same + 0.1 * popular,
           'friends of friends (Adamic-Adar)': adamic + 0.001 * popular}
queries = [a for a in range(len(people)) if future[a]]
print(f'\n{len(queries)} people with new co-workers from {SPLIT} on, {len(people)} candidates.\n')
print('| "people like X" method (uses only films before the split) | new co-workers in the top 10 (mean) '
      '| minus baseline [95% CI] |\n|---|---|---|')
base = None
for name, S in methods.items():
    S = S.copy()
    S[together] = -np.inf
    np.fill_diagonal(S, -np.inf)
    got = np.array([len(set(np.argsort(-S[a], kind='stable')[:10]) & future[a]) for a in queries])
    base = got if base is None else base
    diff = got - base
    lo, hi = np.percentile(diff[rng.integers(0, len(diff), (2000, len(diff)))].mean(1), [2.5, 97.5])
    print(f'| {name} | {got.mean():.2f} | {diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] |')
