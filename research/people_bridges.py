"""Who connects the industries? People with >= 2 catalogue films in each of two industries, and a
betweenness check on the film-person graph."""
import itertools
from collections import Counter

import networkx as nx

from people_common import titles, wikidata

INDUSTRIES = ['Bollywood', 'Tamil', 'Telugu', 'Malayalam', 'Kannada', 'Hollywood', 'British', 'Korean']
films = titles()
films = films[(films.type == 'Movie') & ~films.genres.map(lambda g: 'documentary' in g)]
work = {}
for f in films.itertuples():
    for p in f.cast_ids | f.director_ids:
        work.setdefault(p, Counter())[f.industry] += 1
two = {p: c for p, c in work.items() if sum(c[i] >= 2 for i in INDUSTRIES) >= 2}
pairs = Counter(pair for c in two.values()
                for pair in itertools.combinations([i for i in INDUSTRIES if c[i] >= 2], 2))

G = nx.Graph((('film', f.wikidata_id), p) for f in films.itertuples() for p in f.cast_ids | f.director_ids)
between = nx.betweenness_centrality(G, k=200, seed=0)    # sampled; exact is O(nodes * edges)
top_between = sorted(work, key=lambda p: -between.get(p, 0))[:50]
# rank bridges by their second industry: breadth, not sheer output
ranked = sorted(two, key=lambda p: (-sorted(two[p][i] for i in INDUSTRIES)[-2], p))[:25]
# some people have no English label (e.g. Nassar, Q3521977), so fall back to French or German
rows = wikidata.by_items(set(ranked) | set(top_between[:15]),
                         '?i rdfs:label ?n. BIND(lang(?n) AS ?l) FILTER(?l IN ("en","mul","fr","de"))')
rows.sort(key=lambda r: ('en', 'mul', 'fr', 'de').index(r['l']), reverse=True)
names = {r['i']: r['n'] for r in rows}

print(f'{len(films)} films, {len(work)} people; {len(two)} have >= 2 films in each of >= 2 industries.\n')
print('| industry pair | bridge people |\n|---|---|')
for (a, b), n in pairs.most_common():
    print(f'| {a} - {b} | {n} |')
print('\n| top bridges | films by industry |\n|---|---|')
for p in ranked:
    print(f'| {names.get(p, p)} | {", ".join(f"{i} {two[p][i]}" for i in INDUSTRIES if two[p][i])} |')
both = sum(p in two for p in top_between)
print(f'\nOf the 50 highest sampled-betweenness people, {both} are also 2-industry bridges by the count rule. '
      f'Top 15 by betweenness: {", ".join(names.get(p, p) for p in top_between[:15])}.')
