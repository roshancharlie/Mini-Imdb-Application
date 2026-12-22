"""Match catalogue rows to Wikidata (CC0) and fetch enrichment.

Record linkage: block on normalised title (label or alias) and year, then confirm with director/cast overlap.
"""
import gzip
import hashlib
import json
import re
import threading
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer

from mini_imdb.data.catalog import ROOT, load_catalog, norm_title

UA = 'mini-imdb-dataset/1.0 (portfolio project; contact via GitHub)'
RAW = ROOT / 'data' / 'raw'
SPARQL = 'https://query.wikidata.org/sparql'
FILM_TYPES = 'Q11424 Q506240 Q202866 Q93204 Q24862 Q29168811 Q226730 Q17517379 Q24856 Q20650540 Q18011172'
SHOW_TYPES = 'Q5398426 Q581714 Q1259759 Q117467246 Q63952888 Q526877 Q15416'
LANG = 'FILTER(lang(?n) IN ("en", "mul"))'  # many Wikidata names now exist only as "mul"


_lock = threading.Lock()
_next = [0.0]


def _throttle():
    """At most 4 requests a second across all threads."""
    with _lock:
        time.sleep(max(0.0, _next[0] - time.monotonic()))
        _next[0] = time.monotonic() + 0.25


def fetch(url, params, folder, post=False):
    """GET/POST JSON with an on-disk cache and backoff on 429/5xx/truncated bodies."""
    key = hashlib.sha1(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
    path = RAW / folder / f'{key}.json.gz'
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    headers = {'User-Agent': UA, 'Accept': 'application/sparql-results+json' if post else 'application/json'}
    for attempt in range(6):
        wait = 2 ** attempt * 3
        _throttle()
        try:
            r = (requests.post(url, data=params, headers=headers, timeout=120) if post
                 else requests.get(url, params=params, headers=headers, timeout=60))
            if r.status_code == 200:
                data = r.json()  # a server-side timeout arrives as 200 with a stack trace appended
                if 'error' not in data:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix('.tmp')
                    tmp.write_bytes(gzip.compress(r.content))
                    tmp.replace(path)
                    return data
            elif r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
            wait = max(wait, int(r.headers.get('Retry-After') or 0))
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError,
                requests.exceptions.JSONDecodeError):
            pass
        time.sleep(wait)
    raise RuntimeError(f'gave up on {url}: {str(params)[:200]}')


def sparql(query) -> list[dict]:
    rows = fetch(SPARQL, {'query': query}, 'wikidata', post=True)['results']['bindings']
    return [{k: v['value'].replace('http://www.wikidata.org/entity/', '') for k, v in r.items()} for r in rows]


def by_items(qids, body) -> list[dict]:
    """Run `SELECT * WHERE { VALUES ?i {...} body }` over the items in batches."""
    qids = sorted(qids)
    queries = ['SELECT * WHERE { VALUES ?i {%s} %s }' % (' '.join('wd:' + q for q in qids[s:s + 200]), body)
               for s in range(0, len(qids), 200)]
    with ThreadPoolExecutor(3) as pool:
        return [row for rows in pool.map(sparql, queries) for row in rows]


def match_key(title: str) -> str:
    plain = ''.join(c for c in unicodedata.normalize('NFKD', str(title)) if not unicodedata.combining(c))
    return norm_title(plain.replace('&', ' and ').replace("'", '').replace('\u2019', ''))


def loose_keys(title: str) -> set[str]:
    """Weaker blocking keys (no bracketed text, no subtitle); only trusted when people also agree."""
    base = str(title).split('(')[0].split('[')[0]
    keys = {match_key(base), match_key(base.split(':')[0]), match_key(base.split(' - ')[0])}
    return {k for k in keys if len(k) > 3} - {match_key(title)}


def film_query(start: str, end: str) -> str:
    types = ' '.join('wd:' + t for t in FILM_TYPES.split())
    return ('SELECT ?i ?n WHERE { ?i wdt:P577 ?d. hint:Prior hint:rangeSafe true. '
            f'FILTER(?d >= "{start}T00:00:00Z"^^xsd:dateTime && ?d < "{end}T00:00:00Z"^^xsd:dateTime) '
            f'VALUES ?t {{{types}}} ?i wdt:P31 ?t. ?i rdfs:label|skos:altLabel ?n. {LANG} }}')


def film_names(years) -> dict:
    """match_key -> {(qid, year)}."""
    windows = []
    for year in sorted(years):
        months = (1, 4, 7, 10) if year >= 2017 else (1,)  # a whole recent year exceeds the 60 s query limit
        starts = [f'{year}-{m:02d}-01' for m in months] + [f'{year + 1}-01-01']
        windows += [(year, start, end) for start, end in zip(starts, starts[1:])]
    index = defaultdict(set)
    with ThreadPoolExecutor(3) as pool:
        results = pool.map(lambda w: sparql(film_query(w[1], w[2])), windows)
        for (year, start, _), rows in zip(windows, results):
            for r in rows:
                index[match_key(r['n'])].add((r['i'], year))
            print(f'films from {start}: {len(rows)} names', flush=True)
    return index


def show_names() -> dict:
    """match_key -> {(qid, None)}; series years come later because a show's catalogue year is its latest season."""
    types = ' '.join('wd:' + t for t in SHOW_TYPES.split())
    index = defaultdict(set)
    for r in sparql(f'SELECT ?i ?n WHERE {{ VALUES ?t {{{types}}} ?i wdt:P31 ?t; rdfs:label|skos:altLabel ?n. {LANG} }}'):
        index[match_key(r['n'])].add((r['i'], None))
    return index


def candidate_facts(qids) -> dict:
    facts = defaultdict(lambda: {'directors': set(), 'cast': set(), 'sitelinks': 0, 'start': None, 'label': set()})
    for r in by_items(qids, '?i wikibase:sitelinks ?sl. OPTIONAL { ?i wdt:P580|wdt:P577 ?d } '
                            f'OPTIONAL {{ ?i rdfs:label ?n. {LANG} }} '
                            'OPTIONAL { ?i schema:description ?about FILTER(lang(?about) = "en") }'):
        f = facts[r['i']]
        f['sitelinks'] = int(r['sl'])
        if 'n' in r:
            f['label'].add(match_key(r['n']))
        # "2019 film directed by X": often the only director Wikidata has for small films
        if named := re.search(r'directed by (.+)', r.get('about', '')):
            f['directors'] |= {match_key(x) for x in re.split(r', | and ', named[1])}
        if r.get('d', '')[:4].isdigit():
            y = int(r['d'][:4])
            f['start'] = y if f['start'] is None else min(y, f['start'])
    for r in by_items(qids, f'VALUES (?p ?role) {{ (wdt:P57 "directors") (wdt:P170 "directors") (wdt:P161 "cast") (wdt:P725 "cast") }} '
                            f'?i ?p ?who. ?who rdfs:label ?n. {LANG}'):
        facts[r['i']][r['role']].add(match_key(r['n']))
    return facts


def fuzzy_candidates(rows, films: dict, shows: dict, threshold=0.8) -> dict:
    """row.id -> {(qid, year)} of the closest name (character trigrams) within the year block.

    Titles must carry the same numbers, so a sequel is not its predecessor. Only trusted when people also agree.
    """
    out = {}
    for is_show, index in ((False, films), (True, shows)):
        names, items = zip(*((k, c) for k, found in index.items() if k for c in found)) if index else ((), ())
        block = [r for r in rows if (r.type == 'TV Show') == is_show]
        if not names or not block:
            continue
        vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 3))
        known = vectorizer.fit_transform(names)
        years = np.array([y or 0 for _, y in items])
        for year in {r.year for r in block}:
            near = np.arange(len(names)) if is_show else np.flatnonzero(abs(years - year) <= 1)
            queries = [r for r in block if r.year == year]
            if not len(near):
                continue
            sims = (vectorizer.transform([match_key(r.title) for r in queries]) @ known[near].T).tocsr()
            for n, r in enumerate(queries):
                line = sims[n]
                if line.nnz and line.data.max() >= threshold:
                    best = near[line.indices[line.data.argmax()]]
                    if re.findall(r'\d+', names[best]) == re.findall(r'\d+', match_key(r.title)):
                        out[r.id] = {items[best]}
    return out


def _disjoint(ours, theirs, at_least=1) -> bool:
    """Both sides name people and not even a surname is shared (spellings differ a lot between sources)."""
    def words(names):
        return {w for n in names for w in n.split() if len(w) > 2}
    return min(len(ours), len(theirs)) >= at_least and not words(ours) & words(theirs)


def score(row, qid, year, facts, loose):
    """Rank key for a candidate, or None if it must be rejected."""
    f = facts[qid]
    directors = {match_key(x) for x in row.directors} & f['directors']
    cast = {match_key(x) for x in row.cast} & f['cast']
    people = bool(directors) + min(len(cast), 3)
    if loose and not (directors or len(cast) >= 2):
        return None
    year = year or f['start']
    if not people:  # same title, different people: a different work
        if _disjoint({match_key(x) for x in row.cast}, f['cast'], at_least=3):
            return None
        # a show's "director" in Wikidata is often its creator, so only films are judged on directors
        if row.type == 'Movie' and _disjoint({match_key(x) for x in row.directors}, f['directors']):
            return None
    if row.type == 'TV Show':
        if year and year > row.year + 1:
            return None
        gap = row.year - year if year else 30
        # a long-running show can legitimately be far from its catalogue year; an unverified one should not be
        if not people and (gap > 10 or match_key(row.title) not in f['label']):
            return None
    else:
        gap = abs(row.year - year)
    return (people > 0, not loose, people, match_key(row.title) in f['label'], -gap, f['sitelinks'])


def match(cat: pd.DataFrame, films: dict, shows: dict):
    """-> DataFrame[id, wikidata_id, match_method], one row per matched catalogue id."""
    candidates = []
    for row in cat.itertuples():
        index = shows if row.type == 'TV Show' else films
        for loose, keys in ((False, {match_key(row.title)}), (True, loose_keys(row.title))):
            found = {(q, y) for k in keys if k for q, y in index.get(k, ())
                     if y is None or abs(y - row.year) <= 1}
            if found:
                candidates.append((row, loose, found))
    facts = candidate_facts({q for _, _, found in candidates for q, _ in found})
    best = {}

    def consider(row, loose, found, prefix):
        for qid, year in found:
            s = score(row, qid, year, facts, loose)
            if s is not None and (row.id not in best or s > best[row.id][0]):
                best[row.id] = (s, qid, prefix + ('title+people' if s[0] else 'title+year'), row.title)

    for row, loose, found in candidates:
        consider(row, loose, found, 'loose_' if loose else '')

    left = [row for row in cat.itertuples() if row.id not in best]
    fuzzy = fuzzy_candidates(left, films, shows)
    facts.update(candidate_facts({q for found in fuzzy.values() for q, _ in found} - set(facts)))
    for row in left:
        consider(row, True, fuzzy.get(row.id, ()), 'fuzzy_')

    # "Rogue Warfare: The Hunt" is not "Rogue Warfare": a dropped subtitle may not claim an exactly matched item.
    # A dropped "(4K UHD)" is the same work, so bracketed titles may.
    exact = {q for _, q, m, _ in best.values() if not m.startswith(('loose', 'fuzzy'))}
    rows = [(i, q, m) for i, (_, q, m, title) in best.items()
            if not (m.startswith('loose') and q in exact and not re.search(r'[(\[]', title))]
    return pd.DataFrame(rows, columns=['id', 'wikidata_id', 'match_method'])


def parse_score(value: str, scale: str):
    """'93%' for Rotten Tomatoes, '74/100' for Metacritic; other formats (e.g. RT's '8.2/10' average) are skipped."""
    head, sep, tail = value.strip().partition(scale)
    return int(head) if sep and not tail and head.isdigit() and int(head) <= 100 else None


def enrich(qids) -> pd.DataFrame:
    out = {q: {'wikidata_id': q, 'imdb_id': None, 'rt_score': None, 'metacritic': None, 'awards_won': 0,
               'award_noms': 0, 'subjects': set(), 'wikipedia_title': None, 'original_language': set(),
               'narrative_locations': set()} for q in qids}
    for r in by_items(qids, '?i wdt:P345 ?v.'):
        if r['v'].startswith('tt'):
            out[r['i']]['imdb_id'] = min(r['v'], out[r['i']]['imdb_id'] or r['v'])
    scores = defaultdict(list)
    for r in by_items(qids, 'VALUES (?by ?col) { (wd:Q105584 "rt_score") (wd:Q150248 "metacritic") } '
                            '?i p:P444 ?s. ?s ps:P444 ?v; pq:P447 ?by. OPTIONAL { ?s pq:P585 ?when }'):
        value = parse_score(r['v'], '%' if r['col'] == 'rt_score' else '/100')
        if value is not None:
            scores[r['i'], r['col']].append((r.get('when', ''), value))
    for (q, col), values in scores.items():
        out[q][col] = max(values)[1]  # latest dated score
    for prop, col in (('P166', 'awards_won'), ('P1411', 'award_noms')):
        for r in by_items(qids, f'{{ SELECT ?i (COUNT(?s) AS ?c) WHERE {{ ?i p:{prop} ?s }} GROUP BY ?i }}'):
            out[r['i']][col] = int(r['c'])
    for prop, col in (('P921', 'subjects'), ('P364', 'original_language'), ('P840', 'narrative_locations')):
        for r in by_items(qids, f'?i wdt:{prop} ?v. ?v rdfs:label ?n. {LANG}'):
            out[r['i']][col].add(r['n'])
    for r in by_items(qids, '?a schema:about ?i; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?n.'):
        out[r['i']]['wikipedia_title'] = r['n']
    df = pd.DataFrame(out.values())
    for col in ('subjects', 'original_language', 'narrative_locations'):
        df[col] = df[col].map(sorted)
    for col in ('rt_score', 'metacritic', 'awards_won', 'award_noms'):
        df[col] = df[col].astype('Int64')
    return df


def build_wikidata(out=ROOT / 'data' / 'wikidata.parquet') -> pd.DataFrame:
    cat = load_catalog()
    movie_years = cat.year[cat.type == 'Movie']
    years = {y + d for y in movie_years for d in (-1, 0, 1)}
    matches = match(cat, film_names(years), show_names())
    df = matches.merge(enrich(set(matches.wikidata_id)), on='wikidata_id', how='left')
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    rate = cat.id.isin(df.id).groupby(cat.type).mean()
    print(f'matched {len(df)}/{len(cat)}: {rate.round(3).to_dict()}')
    return df


if __name__ == '__main__':
    build_wikidata()
