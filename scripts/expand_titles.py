"""Expand the catalogue through its people: every film and series its directors and actors worked on (Wikidata, CC0).

Usage: python scripts/expand_titles.py
Needs data/wikidata.parquet; data/starring.parquet (infobox cast: wikidata_id, qid) adds seed people if present.
Writes data/titles_expanded.parquet and data/people_expanded.parquet.
Every response is cached under data/raw/wikidata/, so an interrupted run resumes.
"""
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mini_imdb.config import DATA, EXPAND_TARGET as TARGET  # noqa: E402
from mini_imdb.data import wikidata  # noqa: E402
from mini_imdb.data.catalog import load_catalog  # noqa: E402
from mini_imdb.data.wikidata import FILM_TYPES, SHOW_TYPES, sparql  # noqa: E402

try:
    from mini_imdb.data.people import industry
except ImportError:  # copy of people.py at 26e85d5 (feature/people-data), for branches without it
    INDIAN = {'Hindi': 'Bollywood (Hindi)', 'Tamil': 'Tamil (Kollywood)', 'Telugu': 'Telugu (Tollywood)',
              'Malayalam': 'Malayalam (Mollywood)', 'Kannada': 'Kannada (Sandalwood)', 'Marathi': 'Marathi cinema',
              'Bengali': 'Bengali cinema', 'Bangla': 'Bengali cinema',
              'Punjabi': 'Punjabi cinema'}
    US = {'United States', 'United States of America'}

    def industry(languages: list[str], countries: list[str]) -> str:
        english = any('English' in x for x in languages)
        if not countries or 'India' in countries or not english:
            indian = [INDIAN[x] for x in languages if x in INDIAN]
            if indian:
                return indian[0]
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

SHOWS = set(SHOW_TYPES.split())
TYPES = [t for t in FILM_TYPES.split() + SHOW_TYPES.split() if t not in ('Q24856', 'Q18011172')]  # series, unmade
QID = re.compile(r'Q\d+')
# Wikidata cast is thin for Indian cinema, South most of all (about one actor per film), so the people hop misses many
INDIAN_SWEEP = {'Hindi': 'Q1568', 'Tamil': 'Q5885', 'Telugu': 'Q8097', 'Malayalam': 'Q36236', 'Kannada': 'Q33673',
                'Marathi': 'Q1571', 'Bengali': 'Q9610', 'Punjabi': 'Q58635', 'India': 'Q668'}
WIKIS = ('en hi ta te ml kn bn mr pa gu ur or as ne ko ja zh yue fr es de it pt ru tr ar fa th id pl nl sv da no fi el '
         'he cs hu uk ro vi ms tl ca sr hr bg et lt lv sl sk is').split()
TITLE_COLUMNS = ['wikidata_id', 'title', 'original_title', 'year', 'type', 'genres', 'countries', 'languages',
                 'industry', 'directors', 'cast', 'duration_min', 'imdb_id', 'enwiki_title', 'native_wiki',
                 'in_catalogue', 'catalogue_id', 'platforms', 'source_hop']


_lock = threading.Lock()
_next = [0.0]


def _half_rate():
    """2 requests a second, not wikidata.py's 4: other scrapers share the query service."""
    with _lock:
        time.sleep(max(0.0, _next[0] - time.monotonic()))
        _next[0] = time.monotonic() + 0.5


def _values(qids) -> str:
    return ' '.join('wd:' + q for q in qids)


def works_query(people) -> str:
    return ('SELECT DISTINCT ?w WHERE { hint:Query hint:optimizer "None". '
            f'VALUES ?p {{ {_values(people)} }} ?w wdt:P57|wdt:P161 ?p. ?w wdt:P31 ?t. VALUES ?t {{ {_values(TYPES)} }} }}')


def entity_query(works) -> str:
    return (f'SELECT ?i ?p ?v WHERE {{ VALUES ?i {{ {_values(works)} }} '
            'VALUES ?p { wdt:P31 wdt:P136 wdt:P495 wdt:P364 wdt:P407 wdt:P57 wdt:P161 } ?i ?p ?v }')


def literal_query(works) -> str:
    return f'''SELECT ?i ?k ?v ?l WHERE {{ VALUES ?i {{ {_values(works)} }}
  {{ ?i rdfs:label ?v FILTER(lang(?v) IN ("en", "mul")) BIND("label" AS ?k) BIND(lang(?v) AS ?l) }}
  UNION {{ ?i wdt:P1476 ?v BIND("original" AS ?k) BIND(lang(?v) AS ?l) }}
  UNION {{ ?i wdt:P577 ?v BIND("date" AS ?k) }} UNION {{ ?i wdt:P580 ?v BIND("start" AS ?k) }}
  UNION {{ ?i wdt:P345 ?v BIND("imdb" AS ?k) }}
  UNION {{ ?i p:P2047/psn:P2047/wikibase:quantityAmount ?v BIND("seconds" AS ?k) }} }}'''


def sitelink_query(works) -> str:
    sites = ' '.join(f'<https://{w}.wikipedia.org/>' for w in WIKIS)
    return (f'SELECT ?i ?s ?v WHERE {{ VALUES ?i {{ {_values(works)} }} VALUES ?s {{ {sites} }} '
            '?a schema:about ?i; schema:isPartOf ?s; schema:name ?v }')


def name_query(qids) -> str:
    """English/multilingual label of an item, plus the Wikimedia code if it is a language."""
    return f'''SELECT ?i ?k ?v ?l WHERE {{ VALUES ?i {{ {_values(qids)} }}
  {{ ?i rdfs:label ?v FILTER(lang(?v) IN ("en", "mul")) BIND("label" AS ?k) BIND(lang(?v) AS ?l) }}
  UNION {{ ?i wdt:P424 ?v BIND("code" AS ?k) }} }}'''


def native_label_query(qids) -> str:
    return f'SELECT ?i ?v ?l WHERE {{ VALUES ?i {{ {_values(qids)} }} ?i rdfs:label ?v BIND(lang(?v) AS ?l) }}'


def sweep_query(items) -> str:
    """Works whose original language is one of the items, or whose country is it."""
    return ('SELECT DISTINCT ?w WHERE { hint:Query hint:optimizer "None". '
            f'VALUES ?x {{ {_values(items)} }} ?w wdt:P364|wdt:P495 ?x. ?w wdt:P31 ?t. VALUES ?t {{ {_values(TYPES)} }} }}')


def run(qids, query, size, what) -> list[dict]:
    """sparql() over batches of items, three at a time; a batch that keeps timing out is split in half."""
    qids = sorted(qids)  # stable batches -> cache hits on resume

    def one(chunk):
        try:
            return sparql(query(chunk))
        except RuntimeError:
            if len(chunk) == 1:
                raise
            print(f'{what}: splitting a batch of {len(chunk)}', flush=True)
            return one(chunk[:len(chunk) // 2]) + one(chunk[len(chunk) // 2:])

    chunks = [qids[s:s + size] for s in range(0, len(qids), size)]
    rows, start = [], time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for n, got in enumerate(pool.map(one, chunks), 1):
            rows += got
            if n % 25 == 0 or n in (3, len(chunks)):
                left = (time.monotonic() - start) / n * (len(chunks) - n)
                print(f'{what}: {n}/{len(chunks)} batches, {len(rows)} rows, ~{left / 60:.0f} min left', flush=True)
    return rows


def fetch_facts(works) -> dict:
    """qid -> {property or field: set of values}."""
    facts = defaultdict(lambda: defaultdict(set))
    for r in run(works, entity_query, 200, 'entities'):
        if QID.fullmatch(r['v']):  # "unknown value" comes back as a blank-node URI
            facts[r['i']][r['p'].rsplit('/', 1)[-1]].add(r['v'])
    for r in run(works, literal_query, 200, 'literals'):
        facts[r['i']][r['k']].add((r.get('l', ''), r['v']) if r['k'] in ('label', 'original') else r['v'])
    for r in run(works, sitelink_query, 200, 'sitelinks'):
        facts[r['i']]['wiki'].add((r['s'].split('//')[1].split('.')[0], r['v']))
    return facts


def people_of(facts, works) -> set[str]:
    return {p for w in works if w in facts for prop in ('P57', 'P161') for p in facts[w].get(prop, ())}


def indian_works() -> set[str]:
    return {r['w'] for r in run(INDIAN_SWEEP.values(), sweep_query, 1, 'Indian-language sweep')}


def expand(catalogue_qids, target=TARGET, checkpoint=lambda facts, hop: None, infobox=frozenset(), added=None):
    """-> (facts, {work qid: hop}). Hop 1 uses everyone in the catalogue; later hops only frequent collaborators."""
    hop = dict.fromkeys(catalogue_qids, 0)
    facts = dict(fetch_facts(catalogue_qids))
    checkpoint(facts, hop)
    seen, newest, depth = set(), set(catalogue_qids), 0
    while depth == 0 or len(hop) < target:
        depth += 1
        credits = Counter(p for w in newest if w in facts for p in people_of(facts, [w]))
        seeds = {p for p, n in credits.items() if p not in seen and (depth == 1 or n >= 3)}
        if not seeds:
            break
        seen |= seeds
        print(f'hop {depth}: {len(seeds)} people', flush=True)
        newest = {r['w'] for r in run(seeds, works_query, 100, f'hop {depth} works')} - set(hop)
        print(f'hop {depth}: {len(newest)} new works, {len(hop) + len(newest)} total', flush=True)
        hop.update(dict.fromkeys(newest, depth))
        facts.update(fetch_facts(newest))
        checkpoint(facts, hop)
        if depth == 1 and (extra := set(infobox) - seen):  # "hop 1b": people only Wikipedia lists for a catalogue film
            seen |= extra
            late = {r['w'] for r in run(extra, works_query, 100, 'hop 1b works')} - set(hop)
            print(f'hop 1b: {len(extra)} new people, {len(late)} new works, {len(hop) + len(late)} total', flush=True)
            hop.update(dict.fromkeys(late, 1))
            facts.update(fetch_facts(late))
            newest |= late
            if added is not None:
                added |= late
            checkpoint(facts, hop)
    newest = indian_works() - set(hop)
    print(f'Indian-language sweep: {len(newest)} new works, {len(hop) + len(newest)} total', flush=True)
    if newest:
        hop.update(dict.fromkeys(newest, depth + 1))
        facts.update(fetch_facts(newest))
        checkpoint(facts, hop)
    return facts, hop


def _pick(pairs, codes) -> str | None:
    """From (lang, text) pairs: the one in the first of `codes` present, else the alphabetically first language."""
    if not pairs:
        return None
    return min(pairs, key=lambda p: (codes.index(p[0]) if p[0] in codes else len(codes), p))[1]


def names_for(qids) -> tuple[dict, dict]:
    """(qid -> label, qid -> Wikimedia language code); an item without en/mul uses another language's label."""
    labels, codes = defaultdict(set), {}
    for r in run(qids, name_query, 400, 'names'):
        if r['k'] == 'code':
            codes[r['i']] = min(r['v'], codes.get(r['i'], r['v']))
        else:
            labels[r['i']].add((r['l'], r['v']))
    names = {q: _pick(v, ['en', 'mul']) for q, v in labels.items()}
    other = defaultdict(set)
    for r in run(set(qids) - set(names), native_label_query, 200, 'native names'):
        other[r['i']].add((r['l'], r['v']))
    names.update({q: _pick(v, []) for q, v in other.items()})
    return names, codes


def catalogue_map(matches: pd.DataFrame, cat: pd.DataFrame) -> dict:
    """qid -> (first catalogue id, all its platforms, catalogue type); several catalogue rows can share an item."""
    joined = matches[['id', 'wikidata_id']].merge(cat[['id', 'type', 'platforms']], on='id').sort_values('id')
    return {q: (g.id.iloc[0], sorted({p for ps in g.platforms for p in ps}), g.type.iloc[0])
            for q, g in joined.groupby('wikidata_id')}


def build_rows(facts, hop, catalogue, names, codes, native_titles, infobox=frozenset()):
    """-> (titles, people). `native_titles` covers works without an en/mul label."""
    works_of = Counter(p for w in hop for p in people_of(facts, [w]))
    people = defaultdict(lambda: {'roles': set(), 'works': 0, 'industries': set(), 'hop': 99})
    seeds = people_of(facts, [q for q, h in hop.items() if h == 0])
    rows = []
    for q in sorted(hop, key=lambda x: int(x[1:])):
        f = facts.get(q, {})

        def labelled(prop):
            return sorted({names[v] for v in f.get(prop, ()) if v in names})

        language_codes = sorted({codes[v] for prop in ('P364', 'P407') for v in f.get(prop, ()) if v in codes})
        native = [c for c in language_codes if c != 'en']
        original = _pick(f.get('original'), language_codes)
        title = _pick(f.get('label'), ['en', 'mul']) or native_titles.get(q) or original
        if not title:
            continue
        cid, platforms, catalogue_type = catalogue.get(q, (None, [], None))
        # a show often has no publication date, only a start date; a series that is also a TV film counts as a show
        kind = catalogue_type or ('TV Show' if SHOWS & f.get('P31', set()) else 'Movie')
        dates = f.get('date', set()) | (f.get('start', set()) if kind == 'TV Show' or not f.get('date') else set())
        years = [int(d[:4]) for d in dates if re.match(r'\d{4}-', d)]
        minutes = [float(s) / 60 for s in f.get('seconds', ()) if float(s) > 0]
        languages = sorted(set(labelled('P364')) | set(labelled('P407')))
        countries = labelled('P495')
        field = industry(['English' if x.endswith(' English') else x for x in languages], countries)
        wikis = dict(sorted(f.get('wiki', ())))
        credited = {role: sorted((p for p in f.get(prop, ()) if p in names), key=lambda p: (-works_of[p], int(p[1:])))
                    for prop, role in (('P57', 'director'), ('P161', 'actor'))}
        for role, ids in credited.items():
            for p in ids:
                people[p]['roles'].add(role)
        for p in {*credited['director'], *credited['actor']}:
            people[p]['works'] += 1
            people[p]['hop'] = min(people[p]['hop'], hop[q])
            people[p]['industries'] |= {field} - {''}
        rows.append({
            'wikidata_id': q, 'title': title, 'original_title': original,
            'year': min(years) if years else None, 'type': kind, 'genres': labelled('P136'),
            'countries': countries, 'languages': languages, 'industry': field,
            'directors': [names[p] for p in credited['director']], 'cast': [names[p] for p in credited['actor'][:10]],
            'duration_min': round(min(minutes), 1) if minutes else None,
            'imdb_id': min((v for v in f.get('imdb', ()) if v.startswith('tt')), default=None),
            'enwiki_title': wikis.get('en'),
            'native_wiki': next(({'lang': c, 'title': wikis[c]} for c in native if c in wikis), None),
            'in_catalogue': cid is not None, 'catalogue_id': cid, 'platforms': platforms, 'source_hop': hop[q]})
    titles = pd.DataFrame(rows, columns=TITLE_COLUMNS).astype({'year': 'Int64', 'duration_min': 'float'})
    persons = pd.DataFrame([{'qid': p, 'name': names[p], 'roles': sorted(v['roles']), 'works': v['works'],
                             'industries': sorted(v['industries']), 'source_hop': v['hop'],
                             'cast_source': ('both' if p in seeds else 'wikipedia_infobox') if p in infobox
                             else 'wikidata'} for p, v in people.items()],
                           columns=['qid', 'name', 'roles', 'works', 'industries', 'source_hop', 'cast_source'])
    return titles, persons.sort_values(['works', 'qid'], ascending=[False, True]).reset_index(drop=True)


def report(titles: pd.DataFrame, people: pd.DataFrame):
    print(f'{len(titles)} works, {len(people)} people')
    for col in ('source_hop', 'type', 'industry'):
        print(titles[col].replace('', '(unknown)').value_counts().head(30).to_string(), end='\n\n')
    print((titles.year.dropna() // 10 * 10).value_counts().sort_index().to_string(), end='\n\n')
    filled = titles.apply(lambda c: c.map(lambda v: len(v) > 0 if isinstance(v, (str, list, dict)) else pd.notna(v)))
    print((filled.mean() * 100).round(1).to_string())


def save(data: Path, facts, hop, catalogue, infobox=frozenset()):
    """Label everything and write both parquet files; called after each hop, so readers get a partial file early."""
    referenced = {v for f in facts.values() for p in ('P136', 'P495', 'P364', 'P407', 'P57', 'P161') for v in f.get(p, ())}
    names, codes = names_for(referenced)
    natives = defaultdict(set)
    for r in run([q for q in hop if not facts.get(q, {}).get('label')], native_label_query, 200, 'native titles'):
        natives[r['i']].add((r['l'], r['v']))
    native_titles = {q: _pick(v, sorted(codes[x] for x in facts[q].get('P364', ()) if x in codes))
                     for q, v in natives.items()}
    titles, people = build_rows(facts, hop, catalogue, names, codes, native_titles, infobox)
    for df, name in ((titles, 'titles_expanded'), (people, 'people_expanded')):
        tmp = data / f'{name}.tmp'
        df.to_parquet(tmp, index=False)
        tmp.replace(data / f'{name}.parquet')  # never a half-written file for a concurrent reader
    print(f'saved {len(titles)} works up to hop {max(hop.values())} '
          f'({len(hop) - len(titles)} dropped without any title)', flush=True)
    return titles, people


def main(data=DATA):
    start = time.monotonic()
    wikidata._throttle = _half_rate
    catalogue = catalogue_map(pd.read_parquet(data / 'wikidata.parquet'), load_catalog())
    saved, added, infobox = [], set(), frozenset()
    if (data / 'starring.parquet').exists():
        starring = pd.read_parquet(data / 'starring.parquet', columns=['wikidata_id', 'qid']).dropna()
        infobox = frozenset(q for q in starring.qid[starring.wikidata_id.isin(catalogue)] if QID.fullmatch(q))
    expand(set(catalogue), checkpoint=lambda facts, hop: saved.append(save(data, facts, hop, catalogue, infobox)),
           infobox=infobox, added=added)
    if infobox:
        print('hop 1b works by industry:')
        print(saved[-1][0].query('wikidata_id in @added').industry.value_counts().to_string())
    print(f'catalogue items: {len(catalogue)}')
    report(*saved[-1])
    print(f'runtime: {(time.monotonic() - start) / 60:.1f} min')


if __name__ == '__main__':
    main()
