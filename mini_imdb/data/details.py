"""Plot and short facts for one title, from open sources in order of preference.

data/wiki_pages.parquet (offline) -> English Wikipedia -> TVmaze (shows) -> original-language Wikipedia ->
Wikidata's one-line description. TVmaze comes before the original language because it is in English and, on a
99-show sample, filled 21 of 39 shows with no English plot against the original language's 4 (all 4 among the 21). Wikipedia and TVmaze text is CC BY-SA: show `sources` next to it.
"""
import html
import re
import time
from functools import lru_cache

import pandas as pd
import requests

from mini_imdb.data import wiki, wikipage
from mini_imdb.data.catalog import ROOT, load_catalog

PAGES = ROOT / 'data' / 'wiki_pages.parquet'  # from `python -m scripts.scrape_wikipedia`
MAPPING = ROOT / 'data' / 'wikidata.parquet'
TVMAZE = 'https://api.tvmaze.com/lookup/shows'
BUDGET = 20  # seconds for one call, all sources together
CC_BY_SA = 'CC BY-SA 4.0'
_ERRORS = (requests.RequestException, KeyError, ValueError)
_cache: dict[str, dict] = {}


@lru_cache(maxsize=1)
def _catalog() -> dict:
    return load_catalog().set_index('id')[['title', 'year', 'type']].to_dict('index')


@lru_cache(maxsize=1)
def _wikidata() -> dict:
    try:
        return pd.read_parquet(MAPPING).drop_duplicates('id').set_index('id').to_dict('index')
    except (OSError, KeyError):
        return {}


@lru_cache(maxsize=1)
def _offline() -> dict:
    """id -> rows, English first."""
    try:
        df = pd.read_parquet(PAGES, columns=['id', 'lang', 'title', 'url', 'plot_text'])
    except (OSError, KeyError, ValueError):
        return {}
    out = {}
    for r in df.sort_values('lang', key=lambda s: s != 'en', kind='stable').to_dict('records'):
        out.setdefault(r['id'], []).append(r)
    return out


def _value(v):
    """A plain Python value, or None for missing and empty ones."""
    if isinstance(v, str):
        return v or None
    if hasattr(v, '__len__'):
        return [str(x) for x in v] or None
    return None if pd.isna(v) else int(v)


def _facts(title: dict, data: dict) -> dict:
    facts = {'type': title.get('type'), 'year': _value(title.get('year', float('nan')))}
    for key in ('original_language', 'narrative_locations', 'subjects', 'rt_score', 'metacritic', 'awards_won',
                'award_noms'):
        facts[key] = _value(data.get(key))
    return {k: v for k, v in facts.items() if v}


def _plot(text, name: str, url: str, lang: str) -> dict | None:
    if not isinstance(text, str) or len(text.strip()) < 40:  # empty section or "to be announced"
        return None
    return {'plot_text': text.strip(), 'plot_language': lang,
            'plot_source': {'name': name, 'url': url, 'licence': CC_BY_SA}}


def _from_page(page: wiki.Page | None) -> dict | None:
    if page is None:
        return None
    return _plot(page.section(*wiki.PLOT_HEADINGS.get(page.lang, ())), f'Wikipedia ({page.lang}): {page.title}',
                 page.url, page.lang)


def _live(title: dict, data: dict, rows: list, left) -> tuple[dict | None, str | None, bool]:
    """(plot, Wikidata description, whether any source failed). left(cap) is the seconds a source may still take."""
    failed, page = False, None
    qid = _value(data.get('wikidata_id'))
    have = {r['lang'] for r in rows}  # already scraped: asking again cannot find a plot
    lang = next((wiki.LANGS[n] for n in _value(data.get('original_language')) or []
                 if wiki.LANGS.get(n, 'en') != 'en'), None)

    if 'en' not in have:
        try:
            name = _value(data.get('wikipedia_title')) or (
                title and wikipage._find(title['title'], int(title['year']), title['type']))
            if name:
                page = wiki.page(name, timeout=left(8))
                if found := _from_page(page):
                    return found, None, failed
        except _ERRORS:
            failed = True

    imdb = _value(data.get('imdb_id'))
    if title.get('type') == 'TV Show' and imdb:
        try:
            show = wiki.get_json(TVMAZE, {'imdb': imdb}, time.monotonic() + left(6), tries=2)
            text = html.unescape(re.sub(r'<[^>]+>', '', (show or {}).get('summary') or ''))
            if found := _plot(text, f"TVmaze: {(show or {}).get('name')}", (show or {}).get('url'), 'en'):
                return found, None, failed
        except requests.HTTPError as e:
            failed |= e.response is None or e.response.status_code != 404  # 404: TVmaze does not know the show
        except _ERRORS:
            failed = True

    if lang and lang not in have:
        try:
            name = page.langlinks.get(lang) if page else None
            if not name and qid:
                name = wiki.sitelinks(wiki.entities([qid], timeout=left(4), tries=2).get(qid, {})).get(lang)
            if name and (found := _from_page(wiki.page(name, lang, timeout=left(8)))):
                return found, None, failed
        except _ERRORS:
            failed = True

    description = None
    if qid:
        try:
            names = wiki.entities([qid], 'descriptions', timeout=left(4), tries=2)[qid].get('descriptions', {})
            description = (names.get('en') or names.get('mul') or {}).get('value')
        except _ERRORS:
            failed = True
    return None, description, failed


def details(title_id: str) -> dict:
    """{'plot_text', 'plot_source': {name, url, licence}, 'plot_language', 'facts', 'sources'} for one title.

    'plot_text' and its two companions are None when no source has one; {} when nothing at all is known.
    Results are cached unless a source failed."""
    if title_id in _cache:
        return _cache[title_id]
    deadline = time.monotonic() + BUDGET
    title, data = _catalog().get(title_id, {}), _wikidata().get(title_id, {})
    rows = _offline().get(title_id, [])

    found, description, failed = None, None, False
    for r in rows:
        if found := _plot(r['plot_text'], f"Wikipedia ({r['lang']}): {r['title']}", r['url'], r['lang']):
            break
    if not found and (title or data):
        found, description, failed = _live(title, data, rows, lambda cap: min(cap, deadline - time.monotonic()))

    facts = _facts(title, data) | ({'description': description} if description else {})
    if not found and not data and not description:
        return {}
    out = {'plot_text': None, 'plot_source': None, 'plot_language': None} | (found or {}) | {'facts': facts, 'sources': []}
    if found:
        source = found['plot_source']
        out['sources'].append(f"Plot: {source['name']}, {source['url']} ({source['licence']})")
    if data:
        out['sources'].append(f"Facts: Wikidata, https://www.wikidata.org/wiki/{data.get('wikidata_id')} (CC0)")
    if not failed:
        _cache[title_id] = out
    return out
