"""Type, series and part number, and official US rating of the expanded titles, from Wikidata (CC0).

    python -m scripts.title_extras         # data/titles_expanded.parquet -> data/title_extras.parquet
"""
import re

import pandas as pd

from mini_imdb.data.catalog import ROOT
from mini_imdb.data.wikidata import by_items, sparql

# Wikidata class -> (type_id, name), most specific first: the first one a title has is used
FILM_KINDS = {'Q17517379': (4, 'animated short film'), 'Q20650540': (5, 'anime film'), 'Q29168811': (3, 'animated film'),
              'Q202866': (3, 'animated film'), 'Q24862': (2, 'short film'), 'Q93204': (6, 'documentary film'),
              'Q506240': (1, 'television film')}
SHOW_KINDS = {'Q63952888': (13, 'anime series'), 'Q117467246': (12, 'animated series'), 'Q581714': (12, 'animated series'),
              'Q1259759': (11, 'miniseries'), 'Q526877': (14, 'web series')}
BODY = '''{ ?i wdt:P31 ?v BIND("kind" AS ?k) } UNION { ?i wdt:P1657 ?v BIND("mpa" AS ?k) }
  UNION { ?i p:P179 ?s. ?s ps:P179 ?v. OPTIONAL { ?s pq:P1545 ?n } BIND("series" AS ?k) }'''
_ROMAN = {r: n for n, r in enumerate('I II III IV V VI VII VIII IX X XI XII'.split(), 1)}
_PART = re.compile(r'(?:\bPart|\bChapter|\bVol\.?|\bVolume)?\s*\b(\d{1,2}|[IVX]{2,4}|(?<=Part )[IVX])\s*(?=$|[:–(-])')


def kind(classes: set, movie: bool) -> tuple[int, str]:
    kinds, default = (FILM_KINDS, (0, 'film')) if movie else (SHOW_KINDS, (10, 'television series'))
    return next((v for q, v in kinds.items() if q in classes), default)


def part_in_title(title: str) -> int | None:
    """'Toy Story 3' -> 3, 'Rocky II' -> 2, 'Alien' -> None."""
    m = _PART.search(title)
    if not m or m.start() == 0:
        return None
    return _ROMAN.get(m[1]) or (int(m[1]) if m[1].isdigit() and int(m[1]) else None)


def pick_series(series: pd.DataFrame) -> pd.DataFrame:
    """One series per title: one that numbers it, else the smallest ('The Avengers' before the whole Marvel universe)."""
    series = series.assign(part=pd.to_numeric(series.n.where(series.n.fillna('').str.fullmatch(r'\d{1,3}'))),
                           size=series.groupby('v').i.transform('nunique'))
    series = series.assign(unnumbered=series.part.isna()).sort_values(['i', 'unnumbered', 'size', 'v'])
    return series.drop_duplicates('i').set_index('i')[['v', 'part']]


def extras(titles: pd.DataFrame, rows: pd.DataFrame, names: dict) -> pd.DataFrame:
    classes = rows[rows.k == 'kind'].groupby('i').v.agg(set)
    kinds = [kind(classes.get(q, set()), t == 'Movie') for q, t in zip(titles.wikidata_id, titles.type)]
    found = pick_series(rows[rows.k == 'series']).reindex(titles.wikidata_id)
    part = found.part.to_numpy(dtype=float)
    said = pd.Series([part_in_title(t) for t in titles.title], dtype=float).where(found.v.notna().to_numpy()).to_numpy()
    mpa = rows[rows.k == 'mpa'].drop_duplicates('i').set_index('i').v.map(names).reindex(titles.wikidata_id).to_numpy()
    return pd.DataFrame({'wikidata_id': titles.wikidata_id.to_numpy(), 'type_id': [k[0] for k in kinds],
                         'type_name': [k[1] for k in kinds], 'series_id': found.v.to_numpy(),
                         'series_name': found.v.map(names).to_numpy(),
                         'part_number': pd.array(pd.Series(part).fillna(pd.Series(said)), 'Int64'), 'mpa_rating': mpa})


def main():
    titles = pd.read_parquet(ROOT / 'data' / 'titles_expanded.parquet', columns=['wikidata_id', 'title', 'type'])
    rows = pd.DataFrame(by_items(titles.wikidata_id, BODY), columns=['i', 'k', 'v', 'n'])
    rows = rows[rows.v.str.fullmatch(r'Q\d+')]  # "unknown value" is a blank node
    ids = sorted(set(rows.v[rows.k != 'kind']))
    names = {r['i']: r['l'] for s in range(0, len(ids), 400) for r in sparql(
        'SELECT ?i ?l WHERE { VALUES ?i { %s } ?i rdfs:label ?l FILTER(lang(?l) = "en") }' % ' '.join('wd:' + q for q in ids[s:s + 400]))}
    out = extras(titles, rows, names)
    out.to_parquet(ROOT / 'data' / 'title_extras.parquet', index=False)
    rows.to_parquet(ROOT / 'data' / 'raw' / 'title_extras_rows.parquet', index=False)
    print(out.notna().sum().to_dict(), out.type_name.value_counts().to_dict(), out.mpa_rating.value_counts().to_dict())


if __name__ == '__main__':
    main()
