"""Cast from Wikipedia infoboxes as Wikidata people: data/wiki_pages.parquet (id, starring_links) -> data/starring.parquet.

The infobox `starring` links name the billed cast; Wikidata's enwiki sitelinks turn each linked article into a person
id. Only Wikidata is queried. Wikidata's own cast statements are thin for South Indian films (median 1 for Tamil);
with this source, 59% of those films gain at least one credited person (research in the fresh-angles notes).

Usage: python -m scripts.build_starring [--pages data/wiki_pages.parquet]
"""
import argparse
import re

import pandas as pd

from mini_imdb.data import wikidata
from mini_imdb.data.catalog import ROOT

OUT = ROOT / 'data' / 'starring.parquet'
MAPPING = ROOT / 'data' / 'wikidata.parquet'
BATCH = 150  # titles per query: well inside the query service's size and time limits


def _key(title: str) -> str:
    title = title.strip().replace('_', ' ')
    return title[:1].upper() + title[1:]


def people_for(titles) -> dict:
    """{article title: (person qid, name)} for linked articles that are about a human."""
    titles = sorted({_key(t) for t in titles if t and ':' not in t})
    found = {}
    for s in range(0, len(titles), BATCH):
        values = ' '.join('"%s"@en' % t.replace('\\', '\\\\').replace('"', '\\"') for t in titles[s:s + BATCH])
        rows = wikidata.sparql(
            'SELECT ?t ?i ?n WHERE { VALUES ?t { %s } ?a schema:name ?t; schema:isPartOf <https://en.wikipedia.org/>; '
            'schema:about ?i. ?i wdt:P31 wd:Q5. OPTIONAL { ?i rdfs:label ?n. %s } }' % (values, wikidata.LANG))
        for r in rows:
            name = r.get('n') or re.sub(r'\s*\([^)]*\)$', '', r['t'])  # "Vijay (actor)" -> "Vijay"
            found.setdefault(r['t'], (r['i'], name))
    return found


def build(pages: pd.DataFrame) -> pd.DataFrame:
    """One row per (title, person), in infobox order; a person linked twice keeps the first place."""
    pages = pages[pages.starring_links.map(lambda x: x is not None and len(x) > 0)]
    lookup = people_for(t for links in pages.starring_links for t in links)
    rows = []
    for i, links in zip(pages.id, pages.starring_links):
        seen = set()
        for t in links:
            hit = lookup.get(_key(t)) if t and ':' not in t else None
            if hit and hit[0] not in seen:
                seen.add(hit[0])
                rows.append({'id': i, 'qid': hit[0], 'name': hit[1], 'order': len(seen) - 1})
    return pd.DataFrame(rows, columns=['id', 'qid', 'name', 'order'])


def with_film_ids(out: pd.DataFrame) -> pd.DataFrame:
    """Adds `wikidata_id` (the film's item), which the 100k expansion joins on."""
    films = pd.read_parquet(MAPPING, columns=['id', 'wikidata_id']).drop_duplicates('id')
    return out.merge(films, on='id', how='left')[['id', 'wikidata_id', 'qid', 'name', 'order']]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pages', default=str(ROOT / 'data' / 'wiki_pages.parquet'))
    args = parser.parse_args(argv)
    pages = pd.read_parquet(args.pages, columns=['id', 'starring_links'])
    out = with_film_ids(build(pages.dropna(subset=['id'])))
    out.to_parquet(OUT, index=False)
    print(f'{out.id.nunique()} titles, {len(out)} credits, {out.qid.nunique()} people -> {OUT}')


if __name__ == '__main__':
    main()
