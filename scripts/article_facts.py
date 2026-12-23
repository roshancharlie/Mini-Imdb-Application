"""Facts that English Wikipedia articles state and Wikidata may lack: runtime, people, year, languages, genres, IMDb id.

    python -m scripts.article_facts        # cached articles of the expanded titles -> data/article_facts.parquet

Reads the cache of scripts/scrape_wikipedia.py. Only fills gaps later (fill_gaps); it never replaces a Wikidata value.
"""
import gzip
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import mwparserfromhell
import pandas as pd

from mini_imdb.data.catalog import ROOT
from mini_imdb.data.people import industry
from mini_imdb.data.wikipedia import clean
from scripts import scrape_wikipedia
from scripts.scrape_wikipedia import starring

FACTS = ['year', 'duration_min', 'genres', 'countries', 'languages', 'directors', 'cast', 'imdb_id']
FILM_ONLY = ['duration_min', 'genres']  # a show's infobox gives minutes per episode, and its genres often disagree
_YEAR = re.compile(r'\b(1[89]\d\d|20[0-3]\d)\b')
_IMDB = re.compile(r'\{\{\s*IMDb title\s*\|\s*(?:id\s*=\s*|1\s*=\s*)?(?:tt)?(\d{7,9})\s*[|}]', re.I)
_ALIAS = {'Bengali': 'Bangla', 'USA': 'United States', 'US': 'United States', 'U.S.': 'United States', 'UK': 'United Kingdom'}


def _parts(text: str) -> list[str]:
    text = re.sub(r'\([^)]*\)', '', text)
    return [p.strip() for p in re.split(r'\s*[;\n&]\s*|,\s+(?=[A-Z])|\s+and\s+(?=[A-Z])', text) if p.strip()]


def _people(names) -> list[str]:
    names = (re.sub(r'\s*\([^)]*\)', '', n).strip() for n in names)
    return list(dict.fromkeys(n for n in names if 2 < len(n) < 50 and not re.search(r'\d|:|\bvarious\b|\blist of\b|^see ', n, re.I)))


def _minutes(text: str) -> float | None:
    hours, minutes = re.search(r'(\d+)\s*(?:hours?|hrs?|h)\b', text), re.search(r'(\d+)\s*min', text)
    total = 60 * int(hours[1]) if hours else 0
    total += int(minutes[1]) if minutes else 0
    return float(total) if 0 < total <= 600 else None


def _genres(categories, known) -> list[str]:
    """'1990s American drama films' -> 'drama film': the longest ending that is a genre Wikidata uses."""
    found = {}
    for c in categories:
        words = re.sub(r'films$', 'film', c.strip().lower()).split()
        name = next((g for i in range(len(words) - 1) if (g := ' '.join(words[i:])) in known), None)
        if name:
            found[known[name]] = None
    return list(found)


def article_facts(wikitext: str, known: dict) -> dict:
    """known: {'genres' | 'languages' | 'countries': {lower-case label: label}}, so only existing labels are used."""
    templates = mwparserfromhell.parse(wikitext).filter_templates(recursive=False)
    box = next((t for t in templates if str(t.name).strip().lower().startswith('infobox')), None)

    def field(*names):
        texts = (clean(str(box.get(n).value)) for n in names if box is not None and box.has(n))
        return next(filter(None, texts), '')

    def labels(kind, name):
        found = (known[kind].get(_ALIAS.get(p, p).lower()) for p in _parts(field(name)))
        return list(dict.fromkeys(filter(None, found)))

    years, ids = _YEAR.findall(field('released', 'first_aired', 'release_date')), set(_IMDB.findall(wikitext))
    return {'year': min(map(int, years), default=None), 'duration_min': _minutes(field('runtime')),
            'genres': _genres(re.findall(r'\[\[\s*Category\s*:\s*([^\]|]+)', wikitext, flags=re.I), known['genres']),
            'countries': labels('countries', 'country'), 'languages': labels('languages', 'language'),
            'directors': _people(_parts(field('director', 'directors'))), 'cast': _people(starring(wikitext)[1])[:10],
            'imdb_id': f'tt{ids.pop()}' if len(ids) == 1 else None}  # several ids: a page about more than one title


def _empty(column: pd.Series) -> pd.Series:
    return column.map(lambda v: len(v) == 0 if hasattr(v, '__len__') and not isinstance(v, str) else pd.isna(v))


def fill_gaps(df: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    """Fill empty cells from `facts` (one row per wikidata_id); `filled_from_wikipedia` names the filled columns."""
    df, facts = df.copy(), facts.set_index('wikidata_id').reindex(df.wikidata_id).set_axis(df.index)
    facts.loc[facts.imdb_id.isin(df.imdb_id.dropna()) | facts.imdb_id.duplicated(keep=False), 'imdb_id'] = None
    filled = pd.Series([[] for _ in range(len(df))], index=df.index)
    for c in FACTS:
        gap = _empty(df[c]) & ~_empty(facts[c])
        if c in FILM_ONLY:
            gap &= df.type == 'Movie'
        df[c] = facts[c].where(gap, df[c]).astype(df[c].dtype)
        for i in df.index[gap]:
            filled[i].append(c)
    blank = _empty(df.industry.replace('', None))
    df.loc[blank, 'industry'] = [industry(list(a), list(b)) for a, b in zip(df.languages[blank], df.countries[blank])]
    return df.assign(filled_from_wikipedia=filled)


def _start(qid, known):
    global _QID, _KNOWN  # set once per worker: sending 138,000 titles with every file would be slow
    _QID, _KNOWN = qid, known


def _read(path) -> list[dict]:
    """Every wanted article of one cache file. A page under another title is a redirect, maybe to the director or a list."""
    return [{'wikidata_id': _QID[t], **article_facts(p['text'], _KNOWN)}
            for t, p in json.loads(gzip.decompress(path.read_bytes())).items() if p and t in _QID and p['title'] == t]


def main():
    titles = pd.read_parquet(ROOT / 'data' / 'titles_expanded.parquet')
    known = {c: {k.lower(): k for k, n in Counter(v for vs in titles[c] for v in vs).items() if n >= least}
             for c, least in (('genres', 100), ('languages', 20), ('countries', 20))}
    qid = titles.dropna(subset=['enwiki_title']).drop_duplicates('enwiki_title').set_index('enwiki_title').wikidata_id.to_dict()
    paths = sorted(scrape_wikipedia.RAW.glob('en.*.json.gz'))
    with ProcessPoolExecutor(min(12, os.cpu_count() or 1), initializer=_start, initargs=(qid, known)) as pool:
        rows = {r['wikidata_id']: r for found in pool.map(_read, paths, chunksize=8) for r in found}  # a title cached twice counts once
    pd.DataFrame(rows.values(), columns=['wikidata_id', *FACTS]).to_parquet(ROOT / 'data' / 'article_facts.parquet', index=False)
    print(f'{len(rows)} articles read')


if __name__ == '__main__':
    main()
