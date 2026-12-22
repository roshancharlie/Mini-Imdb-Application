"""One title's Wikipedia article, keyless: its URL, a free-licence image and the critics' reception as sentences.

Text is CC BY-SA 4.0: show it with a link to the article. Film posters on Wikipedia are mostly non-free, so only
free images are used and many titles have none.
"""
import re
import time
from functools import lru_cache

import pandas as pd
import requests

from mini_imdb.data.catalog import ROOT, norm_title

API = 'https://en.wikipedia.org/w/api.php'
HEADERS = {'User-Agent': 'mini-imdb/2.0 (portfolio project)'}
MAPPING = ROOT / 'data' / 'wikidata.parquet'  # id -> wikipedia_title, from `python -m mini_imdb.data.wikidata`
HEADING = re.compile(r'^(=+) (.+?) =+$')
RECEPTION = re.compile(r'(critical )?(reception|response)|critical reaction|reviews', re.I)
SCORE = re.compile(r'rotten tomatoes|metacritic|cinemascore|aggregator|approval rating', re.I)
NOT_OPINION = re.compile(r'box office|viewership|ratings|accolades|awards|home media|commercial', re.I)


def _query(**params) -> dict:
    params = {'action': 'query', 'format': 'json', 'formatversion': 2, 'redirects': 1, **params}
    for attempt in range(3):
        r = requests.get(API, params=params, headers=HEADERS, timeout=8)
        if r.status_code != 429:
            break
        time.sleep(min(float(r.headers.get('retry-after', 1) or 1), 5) * (attempt + 1))  # Wikipedia asks for a pause
    r.raise_for_status()
    return r.json().get('query', {})


@lru_cache(maxsize=1)
def _mapped() -> dict:
    try:
        return pd.read_parquet(MAPPING, columns=['id', 'wikipedia_title']).dropna().set_index('id')['wikipedia_title'].to_dict()
    except Exception:  # not built: fall back to search
        return {}


def _find(title: str, year: int, kind: str) -> str | None:
    """Top search hit with the same title; a film's opening text must name its year, a show's must say series."""
    noun = 'television series' if kind == 'TV Show' else 'film'
    pages = _query(generator='search', gsrsearch=f'{title} {year} {noun}', gsrlimit=5,
                   prop='extracts', exintro=1, explaintext=1, exlimit=5).get('pages', [])
    for p in sorted(pages, key=lambda p: p.get('index', 99)):
        lead = p.get('extract', '')
        same = norm_title(re.sub(r'\s*\([^)]*\)$', '', p['title'])) == norm_title(title)
        # a show's catalogue year is often its latest season, so only films are checked by year
        if same and (('series' in lead) if kind == 'TV Show' else (str(year) in lead)):
            return p['title']
    return None


def reception(text: str) -> list[str]:
    """Sentences under Reception / Critical response headings, minus box office, ratings and awards subsections."""
    keep, skip, body = None, None, []
    for line in text.splitlines():
        m = HEADING.match(line.strip())
        if not m:
            if keep and not skip and line.strip():
                body.append(line.strip())
            continue
        level, name = len(m.group(1)), m.group(2).strip()
        keep = None if keep and level <= keep else keep
        skip = None if skip and level <= skip else skip
        if keep is None and RECEPTION.fullmatch(name):
            keep = level
        elif keep and NOT_OPINION.search(name):
            skip = level
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"“‘\'])', ' '.join(body))
    return [s for s in sentences if len(s.split()) >= 6]


@lru_cache(maxsize=4096)
def _lookup(id: str, title: str, year: int, kind: str) -> dict:
    name = _mapped().get(id) or _find(title, year, kind)
    if not name:
        return {}
    page = _query(titles=name, prop='extracts|pageimages|info', explaintext=1, exsectionformat='wiki',
                  inprop='url', piprop='thumbnail', pithumbsize=400, pilicense='free')['pages'][0]
    if page.get('missing'):
        return {}
    sentences = reception(page.get('extract', ''))
    # aggregator lines are facts, not opinions: shown as scores, kept out of sentiment
    return {'url': page.get('fullurl'), 'image': page.get('thumbnail', {}).get('source'),
            'scores': [s for s in sentences if SCORE.search(s)], 'reception': [s for s in sentences if not SCORE.search(s)]}


def lookup(id: str, title: str, year: int, kind: str) -> dict:
    """{'url', 'image', 'scores', 'reception'} for one catalogue title; {} if no article matches or Wikipedia can't be reached.

    Only real answers are cached: a network error is retried on the next call."""
    try:
        return _lookup(id, title, int(year), kind)
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return {}
