"""Bulk-fetch Wikipedia articles into data/wiki_pages.parquet (text CC BY-SA 4.0: every row keeps url and revid).

    python -m scripts.scrape_wikipedia                                   # data/titles_expanded.parquet, else wikidata.parquet
    python -m scripts.scrape_wikipedia --input data/wikidata.parquet
    python -m scripts.scrape_wikipedia --parse-only                      # rebuild the parquet from the cache, no network

Fetches batched wikitext (50 pages a request). Responses are cached in data/raw/wikipedia/, so an interrupted run
continues where it stopped. --rpm defaults to 9: see the rate limit note in mini_imdb/data/wiki.py.
Needs the dev requirement mwparserfromhell.
"""
import argparse
import gzip
import hashlib
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor

import mwparserfromhell
import pandas as pd
import requests

from mini_imdb.data import wiki
from mini_imdb.data.catalog import ROOT
from mini_imdb.data.wikipedia import clean

DATA = ROOT / 'data'
RAW = DATA / 'raw' / 'wikipedia'
COLUMNS = ['id', 'wikidata_id', 'lang', 'title', 'url', 'revid', 'summary', 'plot_text', 'production', 'reception', 'langlinks', 'categories', 'starring_links',
           'starring_names']
PRODUCTION = ('Production', 'Development', 'Filming')
RECEPTION = ('Reception', 'Critical response', 'Critical reception', 'Response', 'Reviews')


_LISTS = {'plainlist', 'plain list', 'flatlist', 'ubl', 'ublist', 'unbulleted list', 'hlist', 'bulleted list',
          'br separated entries', 'collapsible list', 'nowrap'}
_LINK = re.compile(r'\[\[([^\[\]|]*)(?:\|([^\[\]]*))?\]\]')
_NOT_A_NAME = re.compile(r'see below|(guest|special|cameo|friendly)\b.*\bappearances?$|cameo$', re.I)


def _flatten(code) -> str:
    """Wikitext with list templates turned into one item a line and other templates dropped."""
    for t in code.filter_templates(recursive=False):
        name = str(t.name).strip().lower().replace('_', ' ')
        values = [p.value for p in t.params if not p.showkey]
        if name in _LISTS:
            out = '\n'.join(_flatten(v) for v in values)
        elif name == 'sortname' and len(values) > 1:  # renders as a link to "First Last"
            out = f'[[{str(values[0]).strip()} {str(values[1]).strip()}]]'
        elif name in ('ill', 'interlanguage link') and values:  # a person without an article in this language
            out = str(values[0])
        else:
            out = ''
        code.replace(t, out)
    return str(code)


def starring(wikitext: str) -> tuple[list[str], list[str]]:
    """(link targets, names) of the infobox `starring` field, both in billing order."""
    box = next((t for t in mwparserfromhell.parse(wikitext).filter_templates()
                if str(t.name).strip().lower().startswith('infobox')), None)
    if box is None or not box.has('starring'):
        return [], []
    value = re.sub(r'<!--.*?-->|<ref[^>]*?/>|<ref[^>]*>.*?</ref>|<small>.*?</small>', '',
                   str(box.get('starring').value), flags=re.S | re.I)
    value = re.sub(r'<br[^>]*>|•', '\n', _flatten(mwparserfromhell.parse(value)), flags=re.I)
    value = re.sub(r"<[^>]+>|'{2,}|&nbsp;", ' ', value)
    links, names = [], []
    for line in value.splitlines():
        held = []  # links are set aside so that "(actor)" in a target is not read as a remark
        line = _LINK.sub(lambda m: held.append(m) or f'\0{len(held) - 1}\0', line)
        line = re.sub(r'\([^()]*\)', ' ', line)
        for part in re.split(r'(\0\d+\0)|,(?!\s*[JS]r\b)|;|&|\band\b', line):
            part = (part or '').strip(' \t*#:-–')
            if part.startswith('\0'):
                m = held[int(part.strip('\0'))]
                target = ' '.join(m[1].split('#')[0].replace('_', ' ').split())
                shown = ' '.join(re.sub(r"'{2,}", '', m[2] or target).split())
                if target.startswith('List of '):
                    continue
                if ':' in target:
                    if re.match(r'\s*:', target) and shown != target:  # [[:hi:...|Name]]: a name, not a local link
                        names.append(shown)
                    continue
                if target:
                    links.append(target[0].upper() + target[1:])
                    names.append(shown)
            elif part[:1].isalpha() and not part[0].islower() and not _NOT_A_NAME.search(part):
                names.append(' '.join(part.split()))
    return list(dict.fromkeys(links)), list(dict.fromkeys(names))


def _text(v) -> str | None:
    return v if isinstance(v, str) and v else None


def _native_of(v) -> tuple | None:
    """(lang, title) from a tuple/list/array, a {'lang', 'title'} struct or a {lang: title} map."""
    if isinstance(v, dict):
        v = (v.get('lang'), v.get('title')) if 'title' in v else next((kv for kv in v.items() if kv[1]), None)
    if v is None or isinstance(v, (str, float)) or len(v) != 2 or not (_text(v[0]) and _text(v[1])):
        return None
    return v[0].removesuffix('wiki'), v[1]


def load_input(path) -> list[dict]:
    """[{id, en, qid, lang, native}] from wikidata.parquet or titles_expanded.parquet. native is None if not given."""
    df = pd.read_parquet(path)
    out = []
    for r in df.to_dict('records'):
        qid = _text(r.get('wikidata_id'))
        spoken = r.get('original_language')
        lang = next((wiki.LANGS[n] for n in (spoken if spoken is not None and not isinstance(spoken, (str, float)) else [])
                     if wiki.LANGS.get(n, 'en') != 'en'), None)
        native = _native_of(r.get('native_wiki'))
        out.append({'id': _text(r.get('id')) or _text(r.get('catalogue_id')) or qid, 'qid': qid, 'lang': native[0] if native else lang, 'native': native,
                    'en': _text(r.get('wikipedia_title')) or _text(r.get('enwiki_title')),
                    'has_native': 'native_wiki' in df.columns})
    return [r for r in out if r['id']]


def batches(kind: str):
    """The cached {key: value} batches, one at a time: all pages at once would not fit in memory at 100k."""
    for path in sorted(RAW.glob(f'{kind}.*.json.gz')):
        yield json.loads(gzip.decompress(path.read_bytes()))


def cached(kind: str) -> dict:
    return {k: v for batch in batches(kind) for k, v in batch.items()}


def fetch_all(kind: str, keys, get) -> None:
    """get(batch of 50) -> {key: value} for every key not yet cached; one cache file per batch."""
    done = {k for batch in batches(kind) for k in batch}
    todo = sorted(set(keys) - done)
    print(f'{kind}: {len(done)} cached, {len(todo)} to fetch', flush=True)
    start, fetched, failed = time.monotonic(), 0, 0
    for i in range(0, len(todo), 50):
        batch = todo[i:i + 50]
        try:
            got = get(batch)
        except (requests.RequestException, ValueError) as e:  # left uncached: the next run tries again
            print(f'{kind} batch {i // 50} failed: {e!r:.200}', flush=True)
            failed += 1
            if failed == 5:  # five in a row, each already retried: blocked or offline, so stop asking
                raise SystemExit('stopped after 5 failed batches in a row; run again later to resume')
            continue
        failed = 0
        path = RAW / f'{kind}.{hashlib.sha1(json.dumps(batch).encode()).hexdigest()}.json.gz'
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(gzip.compress(json.dumps({k: got.get(k) for k in batch}).encode()))
        tmp.replace(path)
        fetched += len(batch)
        if i // 50 % 10 == 0 or i + 50 >= len(todo):
            rate = fetched / max(time.monotonic() - start, 1) * 60
            print(f'{kind}: {i + len(batch)}/{len(todo)}, {rate:.0f} pages/min', flush=True)


def _wikitext(lang):
    def get(titles):
        found = wiki.pages(titles, lang, props='info|revisions', tries=6)
        return {t: p and {'title': p.title, 'url': p.url, 'revid': p.revid, 'text': p.text} for t, p in found.items()}
    return get


def _sitelinks(qids):
    return {q: wiki.sitelinks(e) for q, e in wiki.entities(qids, tries=6).items()}


def fetch(rows: list[dict]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    fetch_all('en', [r['en'] for r in rows if r['en']], _wikitext('en'))
    # with a native_wiki column the input already names the native page: skip Wikidata
    fetch_all('sitelinks', [r['qid'] for r in rows if r['qid'] and not r['has_native']], _sitelinks)
    links = cached('sitelinks')
    wanted = {}
    for r in rows:
        if native := _native(r, links):
            wanted.setdefault(native[0], []).append(native[1])
    for lang, titles in sorted(wanted.items(), key=lambda kv: -len(kv[1])):
        fetch_all(f'native-{lang}', titles, _wikitext(lang))


def _native(row: dict, links: dict) -> tuple | None:
    if row['native']:
        return row['native']
    title = (links.get(row['qid']) or {}).get(row['lang'])
    return (row['lang'], title) if title else None


def parse(job: tuple) -> dict:
    """(id, wikidata_id, lang, cached page, langlinks) -> one output row."""
    key, qid, lang, page, links = job
    wikitext = page['text']
    categories = re.findall(r'\[\[\s*Category\s*:\s*([^\]|]+)', wikitext, flags=re.I)
    # tables, and lines that are only a namespaced link (categories in any language, files)
    text = re.sub(r'\{\|.*?\n\|\}|^[ \t]*\[\[[^\]\[|]+:[^\]\[]*\]\][ \t]*$', '', wikitext, flags=re.S | re.M)
    lead, sections = wiki.split_sections(text)
    plain = lambda s: clean(s) or None if s else None
    english = lang == 'en'
    cast_links, cast_names = starring(wiki.split_sections(wikitext)[0])  # the infobox sits in the lead
    return {'id': key, 'wikidata_id': qid, 'lang': lang, 'title': page['title'], 'url': page['url'], 'revid': page['revid'],
            'summary': plain(lead), 'plot_text': plain(wiki.find_section(sections, *wiki.PLOT_HEADINGS.get(lang, ()))),
            'production': plain(wiki.find_section(sections, *PRODUCTION)) if english else None,
            'reception': plain(wiki.find_section(sections, *RECEPTION)) if english else None,
            'langlinks': json.dumps(links, ensure_ascii=False), 'categories': [c.strip() for c in categories],
            'starring_links': cast_links, 'starring_names': cast_names}


def build(rows: list[dict], out) -> pd.DataFrame:
    links = cached('sitelinks')
    wanted, seen = {}, set()  # cache kind -> page title -> the catalogue rows that want it
    for r in rows:
        if r['id'] in seen:
            continue
        seen.add(r['id'])
        native = _native(r, links)
        others = links.get(r['qid']) or ({native[0]: native[1]} if native else {})
        if r['en']:
            wanted.setdefault('en', {}).setdefault(r['en'], []).append((r['id'], r['qid'], 'en', others))
        if native:
            lang, title = native
            wanted.setdefault(f'native-{lang}', {}).setdefault(title, []).append((r['id'], r['qid'], lang, others))
    parsed = []
    with ProcessPoolExecutor() as pool:
        for kind, by_title in wanted.items():
            for batch in batches(kind):
                jobs = [(key, qid, lang, page, others) for title, page in batch.items() if page
                        for key, qid, lang, others in by_title.pop(title, ())]
                parsed += pool.map(parse, jobs, chunksize=10)
    df = pd.DataFrame(parsed, columns=COLUMNS)
    tmp = out.with_suffix('.tmp')
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    print(f'{out}: {len(df)} rows, {df.id.nunique()} of {len(seen)} titles, '
          f'{df["plot_text"].notna().sum()} rows with a plot', flush=True)
    return df


def main():
    default = next((p for p in (DATA / 'titles_expanded.parquet', DATA / 'wikidata.parquet') if p.exists()), None)
    args = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    args.add_argument('--input', default=default)
    args.add_argument('--out', default=DATA / 'wiki_pages.parquet', type=type(DATA))
    args.add_argument('--rpm', default=9.0, type=float, help='requests per minute, at most 240')
    args.add_argument('--parse-only', action='store_true')
    a = args.parse_args()
    rows = load_input(a.input)
    print(f'{a.input}: {len(rows)} titles', flush=True)
    if not a.parse_only:
        wiki.GAP = max(60 / a.rpm, 0.25)
        fetch(rows)
    build(rows, a.out)


if __name__ == '__main__':
    main()
