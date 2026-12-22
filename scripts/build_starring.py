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
WIKI = re.compile(r'[a-z]{2,3}(-[a-z]+)*')  # a Wikipedia language code; it goes into the query
BATCH = 150  # titles per query: well inside the query service's size and time limits


def _key(title: str) -> str:
    title = title.strip().replace('_', ' ')
    return title[:1].upper() + title[1:]


def people_for(titles, lang: str = 'en') -> dict:
    """{article title: (person qid, name)} for articles on lang.wikipedia.org that are about a human."""
    if not WIKI.fullmatch(lang):
        raise ValueError(f'not a Wikipedia language code: {lang!r}')
    titles = sorted({_key(t) for t in titles if t and ':' not in t})
    found = {}
    for s in range(0, len(titles), BATCH):
        values = ' '.join('"%s"@%s' % (t.replace('\\', '\\\\').replace('"', '\\"'), lang) for t in titles[s:s + BATCH])
        rows = wikidata.sparql(
            'SELECT ?t ?i ?n WHERE { VALUES ?t { %s } ?a schema:name ?t; schema:isPartOf <https://%s.wikipedia.org/>; '
            'schema:about ?i. ?i wdt:P31 wd:Q5. OPTIONAL { ?i rdfs:label ?n. %s } }' % (values, lang, wikidata.LANG))
        for r in rows:
            name = r.get('n') or re.sub(r'\s*\([^)]*\)$', '', r['t'])  # "Vijay (actor)" -> "Vijay"
            found.setdefault(r['t'], (r['i'], name))
    return found


def build(pages: pd.DataFrame) -> pd.DataFrame:
    """One row per (title, person) in infobox order, English page first, then native-language pages.

    A link is resolved on its own page's Wikipedia (column `lang`, default en): a Tamil page links Tamil articles."""
    pages = pages[pages.starring_links.map(lambda x: x is not None and len(x) > 0)]
    lang = pages['lang'] if 'lang' in pages else pd.Series('en', index=pages.index)
    pages = pages.assign(lang=lang.fillna('en'), native=lang.fillna('en') != 'en').sort_values('native', kind='stable')
    lookup = {(code, t): hit for code, g in pages.groupby('lang')
              for t, hit in people_for((t for links in g.starring_links for t in links), code).items()}
    rows, seen = [], {}
    for i, code, links in zip(pages.id, pages.lang, pages.starring_links):
        mine = seen.setdefault(i, set())  # a person linked twice, or on both pages, keeps the first place
        for t in links:
            hit = lookup.get((code, _key(t))) if t and ':' not in t else None
            if hit and hit[0] not in mine:
                mine.add(hit[0])
                rows.append({'id': i, 'qid': hit[0], 'name': hit[1], 'order': len(mine) - 1})
    return pd.DataFrame(rows, columns=['id', 'qid', 'name', 'order'])


def with_film_ids(out: pd.DataFrame) -> pd.DataFrame:
    """Adds `wikidata_id` (the film's item), which the 100k expansion joins on."""
    films = pd.read_parquet(MAPPING, columns=['id', 'wikidata_id']).drop_duplicates('id')
    return out.merge(films, on='id', how='left')[['id', 'wikidata_id', 'qid', 'name', 'order']]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pages', default=str(ROOT / 'data' / 'wiki_pages.parquet'))
    args = parser.parse_args(argv)
    pages = pd.read_parquet(args.pages)
    out = with_film_ids(build(pages.dropna(subset=['id'])))
    out.to_parquet(OUT, index=False)
    print(f'{out.id.nunique()} titles, {len(out)} credits, {out.qid.nunique()} people -> {OUT}')


if __name__ == '__main__':
    main()
