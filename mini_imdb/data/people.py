"""Actors and directors: a title's people, a name search and a person's whole filmography, keyless from Wikidata (CC0).

"Where to watch" comes from data/wikidata.parquet (`python -m mini_imdb.data.wikidata`), which maps catalogue ids
to Wikidata items.
"""
import re
import threading
import time
from collections import Counter
from concurrent.futures import Future
from functools import lru_cache

import pandas as pd
import requests

from mini_imdb.data.catalog import ROOT, load_catalog
from mini_imdb.data.wikidata import FILM_TYPES, SHOW_TYPES, SPARQL, _throttle, match_key

API = 'https://www.wikidata.org/w/api.php'
HEADERS = {'User-Agent': 'mini-imdb/2.0 (portfolio project)', 'Accept': 'application/sparql-results+json'}
MAPPING = ROOT / 'data' / 'wikidata.parquet'
STARRING = ROOT / 'data' / 'starring.parquet'
BUDGET = 16  # seconds a UI call may spend on the network, retries included
ERRORS = (OSError, ValueError, KeyError)  # requests' errors are OSErrors, a truncated body is a ValueError
LABELS = 'SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }'
QID = re.compile(r'Q\d+')
FILM_WORDS = re.compile(r'\b(actor|actress|film ?maker|(film|movie|television) director)\b', re.I)
COLUMNS = ['work_qid', 'title', 'year', 'type', 'roles', 'industry', 'language', 'country', 'catalogue_id', 'platforms']
INDIAN = {'Hindi': 'Bollywood (Hindi)', 'Tamil': 'Tamil (Kollywood)', 'Telugu': 'Telugu (Tollywood)',
          'Malayalam': 'Malayalam (Mollywood)', 'Kannada': 'Kannada (Sandalwood)', 'Marathi': 'Marathi cinema',
          'Bengali': 'Bengali cinema', 'Bangla': 'Bengali cinema', 'Punjabi': 'Punjabi cinema'}
US = {'United States', 'United States of America'}


def _within(seconds: float, call):
    """call() with a wall-clock limit: requests' own timeout restarts on every byte received."""
    future = Future()

    def run():
        try:
            future.set_result(call())
        except BaseException as e:
            future.set_exception(e)

    threading.Thread(target=run, daemon=True).start()  # a hung one is abandoned, never waited for
    return future.result(seconds)


_paused_until = [0.0]  # Retry-After holds for later calls too


def _get(url: str, params: dict, deadline: float, post: bool = False) -> dict:
    """One JSON request; a 429 or 503 is retried only while its Retry-After still fits the deadline."""
    while True:
        _throttle()
        pause = max(0.0, _paused_until[0] - time.monotonic())
        left = deadline - time.monotonic() - pause
        if left <= 0:
            raise TimeoutError('Wikidata took too long, or asked for a longer pause than a page can wait')
        time.sleep(pause)
        send = requests.post if post else requests.get
        kwargs = {'data' if post else 'params': params, 'headers': HEADERS, 'timeout': left}
        r = _within(left, lambda: send(url, **kwargs))
        if r.status_code not in (429, 503):
            r.raise_for_status()
            data = r.json()
            if 'error' in data:
                raise ValueError(data['error'])
            return data
        after = r.headers.get('Retry-After', '')
        _paused_until[0] = time.monotonic() + (int(after) if after.isdigit() else 1)


def _sparql(query: str, deadline: float) -> list[dict]:
    rows = _get(SPARQL, {'query': query}, deadline, post=True)['results']['bindings']
    return [{k: v['value'].replace('http://www.wikidata.org/entity/', '') for k, v in r.items()} for r in rows]


@lru_cache(maxsize=1)
def _catalogue() -> tuple[dict, dict]:
    """(catalogue id -> QID, QID -> (catalogue id, title, platforms of every row matched to it))."""
    m = pd.read_parquet(MAPPING, columns=['id', 'wikidata_id', 'match_method']).dropna(subset=['id', 'wikidata_id'])
    cat = load_catalog().set_index('id')
    m = m[m.id.isin(cat.index)]
    # several rows can share an item ("Home", "Home (4K UHD)"): link to the most exactly matched one
    m = m.assign(weak=m.match_method.str.startswith(('loose', 'fuzzy'))).sort_values(['weak', 'id'])
    works = {q: (g.id.iloc[0], cat.title[g.id.iloc[0]], sorted({p for i in g.id for p in cat.platforms[i]}))
             for q, g in m.groupby('wikidata_id')}
    return dict(zip(m.id, m.wikidata_id)), works


@lru_cache(maxsize=1024)
def _credit_rows(qid: str) -> list[dict]:
    return _sparql('SELECT ?p ?pLabel ?role WHERE { VALUES (?prop ?role) { (wdt:P57 "director") (wdt:P161 "actor") } '
                   f'wd:{qid} ?prop ?p. {LABELS} }}', time.monotonic() + BUDGET)


@lru_cache(maxsize=1)
def _starring() -> dict:
    """catalogue id -> [(qid, name)] in infobox order, from scripts/build_starring.py; {} until it is built."""
    try:
        s = pd.read_parquet(STARRING).sort_values(['id', 'order'])
    except ERRORS:
        return {}
    return {i: list(zip(g.qid, g.name)) for i, g in s.groupby('id')}


def credits(title_id: str) -> list[dict]:
    """[{'qid', 'name', 'role': 'director'|'actor'}]: directors, then cast, each in catalogue billing order.

    Cast is Wikidata's plus the people linked in the title's Wikipedia infobox `starring` field."""
    try:
        cat = load_catalog()
        row = cat[cat.id == title_id].iloc[0]
        qid = _catalogue()[0].get(title_id)
    except (*ERRORS, IndexError):
        return []
    try:
        rows = _credit_rows(qid) if qid else []
    except ERRORS:
        rows = []  # Wikidata unreachable: the infobox cast can still show
    starring = _starring().get(title_id, [])
    rows = [{'p': q, 'pLabel': n, 'role': 'actor'} for q, n in starring] + rows  # Wikidata's label wins
    infobox = {q: i for i, (q, _) in enumerate(starring)}
    out = []
    for role, billed in (('director', row.directors), ('actor', row.cast)):
        order = {match_key(n): i for i, n in enumerate(billed)}
        people = {r['p']: r['pLabel'] for r in rows
                  if r['role'] == role and QID.fullmatch(r['p']) and not QID.fullmatch(r['pLabel'])}
        ranked = sorted(people.items(), key=lambda p: (order.get(match_key(p[1]), len(order)),
                                                       infobox.get(p[0], len(infobox)), int(p[0][1:])))
        out += [{'qid': q, 'name': n, 'role': role} for q, n in ranked]
    return out


@lru_cache(maxsize=1024)
def _search(name: str, limit: int) -> list[tuple]:
    deadline = time.monotonic() + BUDGET
    hits = _get(API, {'action': 'wbsearchentities', 'search': name, 'language': 'en', 'uselang': 'en',
                      'type': 'item', 'format': 'json', 'limit': min(50, limit * 4)}, deadline)['search']
    if not hits:
        return []
    values = ' '.join('wd:' + h['id'] for h in hits)
    rows = _sparql(f'SELECT ?i ?job WHERE {{ VALUES ?i {{ {values} }} ?i wdt:P31 wd:Q5. '
                   'OPTIONAL { ?i wdt:P106 ?o. ?o rdfs:label ?job FILTER(lang(?job) = "en") } }', deadline)
    jobs = {}
    for r in rows:  # humans only
        jobs.setdefault(r['i'], []).append(r.get('job', ''))
    found = [(h['id'], h.get('label', ''), h.get('description', '')) for h in hits
             if h['id'] in jobs and FILM_WORDS.search(' | '.join(jobs[h['id']] + [h.get('description', '')]))]
    return found[:limit]


def search_people(name: str, limit: int = 10) -> list[dict]:
    """[{'qid', 'name', 'description'}] of humans who act or direct, best match first."""
    name = (name or '').strip()
    if not name or limit <= 0:
        return []
    try:
        return [{'qid': q, 'name': n, 'description': d} for q, n, d in _search(name, limit)]
    except ERRORS:
        return []


def industry(languages: list[str], countries: list[str]) -> str:
    """'Bollywood (Hindi)', 'Hollywood', 'British', '<Language> cinema', a country name, or '' if unknown.

    Country order never matters; between two languages of the same kind the first one wins."""
    english = any('English' in x for x in languages)
    # Indian language first, unless it looks like a foreign English film with some Hindi in it
    if not countries or 'India' in countries or not english:
        indian = [INDIAN[x] for x in languages if x in INDIAN]
        if indian:
            return indian[0]
    # Wikidata keeps no country order, so a fixed rule: any US share -> Hollywood, else UK -> British
    if english or not languages:
        if US & set(countries):
            return 'Hollywood'
        if 'United Kingdom' in countries:
            return 'British'
    other = [x for x in languages if 'English' not in x and x not in INDIAN]
    if other:
        return f'{other[0]} cinema'
    if countries:
        return sorted(countries)[0]
    return 'English cinema' if english else ''


@lru_cache(maxsize=256)
def _work_rows(qid: str) -> tuple[list[dict], list[dict]]:
    """(the person's works with roles, one row per fact about them)."""
    deadline = time.monotonic() + BUDGET
    # two queries: joined into one, the query service's plan runs past a minute
    roles = _sparql('SELECT ?w ?role WHERE { VALUES (?prop ?role) { (wdt:P57 "director") (wdt:P161 "actor") '
                    f'(wdt:P725 "actor") }} ?w ?prop wd:{qid}. }}', deadline)
    if not roles:
        return [], []
    values = ' '.join(sorted({'wd:' + r['w'] for r in roles}))
    # one row per fact (UNION), so dates x languages x countries never multiply
    facts = _sparql(f'''SELECT ?w ?wLabel ?k ?v ?vLabel WHERE {{ VALUES ?w {{ {values} }}
  {{ ?w wdt:P31 ?v BIND("type" AS ?k) }} UNION {{ ?w wdt:P577 ?v BIND("date" AS ?k) }}
  UNION {{ ?w wdt:P580 ?v BIND("start" AS ?k) }} UNION {{ ?w wdt:P364|wdt:P407 ?v BIND("language" AS ?k) }}
  UNION {{ ?w wdt:P495 ?v BIND("country" AS ?k) }}
  {LABELS} }}''', deadline)
    return roles, facts


def filmography(qid: str) -> pd.DataFrame:
    """One row per film or series the person directed or acted in, newest first, undated last. Columns: COLUMNS."""
    empty = pd.DataFrame(columns=COLUMNS).astype({'year': 'Int64'})
    if not QID.fullmatch(str(qid)):
        return empty
    try:
        roles, facts = _work_rows(qid)
    except ERRORS:
        return empty
    try:
        catalogue = _catalogue()[1]
    except ERRORS:  # mapping not built: the list is still right, only without "where to watch"
        catalogue = {}
    works = {}
    for r in facts:
        w = works.setdefault(r['w'], {k: set() for k in ('title', 'role', 'type', 'date', 'start', 'language', 'country')})
        w['title'].add(r['wLabel'])
        value = r['v'] if r['k'] in ('type', 'date', 'start') else r['vLabel']
        if r['k'] in ('language', 'country') and (QID.fullmatch(value) or value.startswith('http')):  # unlabelled or "unknown"
            continue
        w[r['k']].add('English' if r['k'] == 'language' and value.endswith(' English') else value)
    for r in roles:
        if r['w'] in works:
            works[r['w']]['role'].add(r['role'])
    films, shows = set(FILM_TYPES.split()) - {'Q24856'}, set(SHOW_TYPES.split())  # Q24856: a film series, not a film
    works = {q: w for q, w in works.items() if w['type'] & (films | shows)}
    # a multilingual film is listed under the language the person works in most
    common = Counter(x for w in works.values() for x in w['language'])
    out = []
    for q, w in works.items():
        languages = sorted(w['language'], key=lambda x: (-common[x], x))
        countries = sorted(w['country'])
        years = [int(d[:4]) for d in w['date'] if d[:4].isdigit()] or [int(d[:4]) for d in w['start'] if d[:4].isdigit()]
        cid, name, platforms = catalogue.get(q, (None, None, []))
        title = min(w['title'])
        out.append((q, name if name and QID.fullmatch(title) else title, min(years, default=None),
                    'TV Show' if w['type'] & shows else 'Movie', ', '.join(sorted(w['role'], reverse=True)),
                    industry(languages, countries), ', '.join(languages), ', '.join(countries), cid, list(platforms)))
    if not out:
        return empty
    df = pd.DataFrame(out, columns=COLUMNS).astype({'year': 'Int64', 'catalogue_id': object})
    df['catalogue_id'] = df.catalogue_id.where(df.catalogue_id.notna(), None)
    return df.sort_values(['year', 'title'], ascending=[False, True], na_position='last').reset_index(drop=True)
