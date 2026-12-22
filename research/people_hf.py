"""Does a public Hugging Face TMDB+IMDb dump fill the cast gaps Wikidata leaves? Same yardstick as
people_coverage.py (the catalogue's billed names), joined on IMDb id.

Source: datasets/HenryWaltson/TMDB-IMDB-Movies-Dataset. No licence card and it carries TMDB and IMDb fields,
so it is for local measurement only: never commit or redistribute it.
Usage: python research/people_hf.py data/hf_ext/tmdb_imdb.csv
"""
import sys

import pandas as pd

from people_common import ROOT, titles, wikidata

films = titles()
films = films[(films.type == 'Movie') & ~films.genres.map(lambda g: 'documentary' in g)]
ids = pd.read_parquet(ROOT / 'data' / 'wikidata.parquet')[['id', 'imdb_id']]
films = films.merge(ids, on='id')
dump = pd.read_csv(sys.argv[1], usecols=['tconst', 'cast', 'directors'], dtype=str)
print(f'dump: {len(dump)} rows, {dump.tconst.nunique()} IMDb ids, {dump.cast.notna().mean():.0%} with cast, '
      f'{dump.directors.notna().mean():.0%} with directors\n')
dump = dump.dropna(subset=['tconst']).drop_duplicates('tconst').set_index('tconst')


def keys(value):
    return {wikidata.match_key(n) for n in value.split(',')} - {''} if isinstance(value, str) else set()


def found(billed, have):
    billed = [wikidata.match_key(n) for n in billed if wikidata.match_key(n)]
    return None if not billed else sum(n in have for n in billed) / len(billed)


rows = []
for f in films.itertuples():
    hit = f.imdb_id in dump.index
    cast, directors = (keys(dump.at[f.imdb_id, c]) if hit else set() for c in ('cast', 'directors'))
    rows.append({'industry': f.industry, 'in_dump': hit, 'n': len(cast), 'top3': found(f.cast[:3], cast),
                 'dir': found(f.directors, directors)})
d = pd.DataFrame(rows).astype({'top3': float, 'dir': float})
print('| industry | films | in the dump | cast per film (median) | billed top-3 found | director found |'
      '\n|---|---|---|---|---|---|')
for name, g in sorted(d.groupby('industry'), key=lambda x: -len(x[1])):
    print(f'| {name} | {len(g)} | {g.in_dump.mean():.0%} | {g.n.median():.0f} | {g.top3.mean():.0%} '
          f'| {g["dir"].mean():.0%} |')
