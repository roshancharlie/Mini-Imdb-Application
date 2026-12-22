"""How complete are Wikidata cast (P161/P725) and director (P57) statements, per film industry?
The yardstick is the catalogue's own billed cast and director names (movies only)."""
import pandas as pd

from people_common import ROOT, load_catalog, titles, wikidata
from mini_imdb.data.catalog import norm_title

films = titles()
films = films[(films.type == 'Movie') & ~films.genres.map(lambda g: 'documentary' in g)]
people = set().union(*films.cast_ids, *films.director_ids)
names = {}
for r in wikidata.by_items(people, f'?i rdfs:label|skos:altLabel ?n. {wikidata.LANG}'):
    names.setdefault(r['i'], set()).add(wikidata.match_key(r['n']))


def found(billed, ids):
    """Share of the catalogue's billed names that appear (label or alias) among the item's statements."""
    have = set().union(*(names.get(p, set()) for p in ids))
    billed = [wikidata.match_key(n) for n in billed if wikidata.match_key(n)]
    return None if not billed else sum(n in have for n in billed) / len(billed)


rows = []
for f in films.itertuples():
    rows.append({'industry': f.industry, 'loose': f.match_method == 'title+year', 'n_cast': len(f.cast_ids),
                 'unnamed': sum(p not in names for p in f.cast_ids), 'any_cast': bool(f.cast_ids), 'any_dir': bool(f.director_ids),
                 'top3': found(f.cast[:3], f.cast_ids), 'all': found(f.cast, f.cast_ids),
                 'dir': found(f.directors, f.director_ids)})
d = pd.DataFrame(rows).astype({'top3': float, 'all': float, 'dir': float})


def table(data, label):
    print(f'\n{label}\n\n| industry | films | any cast | cast per film (median) | billed top-3 found | '
          'billed cast found | director found | cast ids with no en/mul name |\n|---|---|---|---|---|---|---|---|')
    for name, g in sorted(data.groupby('industry'), key=lambda x: -len(x[1])):
        print(f'| {name} | {len(g)} | {g.any_cast.mean():.0%} | {g.n_cast.median():.0f} | {g.top3.mean():.0%} '
              f'| {g["all"].mean():.0%} | {g["dir"].mean():.0%} | {g.unnamed.sum() / max(g.n_cast.sum(), 1):.1%} |')


table(d, 'All matched films')
table(d[d.loose], 'Only films matched on title+year, no person agreeing (a pessimistic bound)')

# Match rate cannot be split by language (unmatched titles have none), so split by catalogue country.
cat = load_catalog()
cat = cat[cat.type == 'Movie']
ids = set(pd.read_parquet(ROOT / 'data' / 'wikidata.parquet').id)
print('\n| catalogue country (first) | movies | matched to Wikidata |\n|---|---|---|')
country = cat.countries.map(lambda c: c[0] if c else '(none)')
for name in ['India', 'United States', 'United Kingdom', 'South Korea', '(none)']:
    print(f'| {name} | {(country == name).sum()} | {cat.id[country == name].isin(ids).mean():.0%} |')
