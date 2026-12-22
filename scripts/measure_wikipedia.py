"""Plot coverage by source and stratum, measured independently on the same stratified sample.

    python -m scripts.measure_wikipedia --sample            # write data/wiki_sample.parquet
    python -m scripts.scrape_wikipedia --input data/wiki_sample.parquet --out data/wiki_pages_sample.parquet
    python -m scripts.measure_wikipedia [--live]            # --live also times Wikipedia and searches unmatched titles
"""
import html
import re
import sys
import time

import pandas as pd
import requests

from mini_imdb.data import wiki, wikipage
from mini_imdb.data.catalog import ROOT, load_catalog
from scripts.scrape_wikipedia import load_input

SAMPLE = ROOT / 'data' / 'wiki_sample.parquet'
PAGES = ROOT / 'data' / 'wiki_pages_sample.parquet'
NATIVE = ('Hindi', 'Tamil', 'Telugu', 'Malayalam', 'Korean', 'Japanese', 'Spanish')


def sample() -> None:
    cat = load_catalog()[['id', 'title', 'year', 'type', 'countries']]
    df = cat.merge(pd.read_parquet(ROOT / 'data' / 'wikidata.parquet'), on='id', how='left')

    def stratum(r):
        if not isinstance(r.wikipedia_title, str):
            return 'unmatched'
        first = r.original_language[0] if len(r.original_language) else None
        if first in NATIVE:
            return first
        country = {'United States': 'English-US', 'United Kingdom': 'English-UK'}
        return country.get(r.countries[0]) if first == 'English' and len(r.countries) else None

    df['stratum'] = df.apply(stratum, axis=1)
    df = df.dropna(subset=['stratum'])
    parts = [g.sample(min(len(g), 20 if kind == 'Movie' else 14), random_state=0)
             for (_, kind), g in df.groupby(['stratum', 'type'])]
    pd.concat(parts).drop(columns='countries').to_parquet(SAMPLE, index=False)


def timed(fn):
    start = time.monotonic()
    try:
        value = fn()
    except requests.RequestException:
        value = None
    return value, time.monotonic() - start


def tvmaze(imdb: str) -> str:
    show = wiki.get_json('https://api.tvmaze.com/lookup/shows', {'imdb': imdb}, time.monotonic() + 15)
    return html.unescape(re.sub(r'<[^>]+>', '', (show or {}).get('summary') or ''))


def live_english(r) -> str:
    name = r.wikipedia_title if isinstance(r.wikipedia_title, str) else wikipage._find(r.title, int(r.year), r.type)
    page = wiki.page(name) if name else None
    return (page and page.section(*wiki.PLOT_HEADINGS['en'])) or ''


def main(live: bool) -> None:
    s = pd.read_parquet(SAMPLE)
    s = s.drop(columns=['title', 'year'], errors='ignore').merge(load_catalog()[['id', 'title', 'year']], on='id')
    pages = pd.read_parquet(PAGES)
    english = pages[pages.lang == 'en'].set_index('id')
    native = pages[pages.lang != 'en'].set_index('id')
    descriptions = {q: (e.get('descriptions', {}).get('en') or {}).get('value') for q, e in
                    wiki.entities([r['qid'] for r in load_input(SAMPLE) if r['qid']], 'descriptions', tries=6).items()}
    rows = []

    def add(source, r, text, seconds=None):
        text = text if isinstance(text, str) else ''
        rows.append((source, r.stratum, r.type, len(text) >= 40, len(text) or None, seconds))

    wiki.GAP = 0.5  # TVmaze allows 20 calls in 10 s
    for r in s.itertuples():
        add('1 offline enwiki plot', r, english['plot_text'].get(r.id))
        add('1b enwiki lead (not a plot)', r, english.summary.get(r.id))
        if r.stratum in NATIVE:
            add('3 native-wiki plot', r, native['plot_text'].get(r.id))
        if r.type == 'TV Show':
            text, seconds = timed(lambda: tvmaze(r.imdb_id)) if isinstance(r.imdb_id, str) else (None, None)
            add('4 TVmaze summary', r, text, seconds)
        add('5 Wikidata description (not a plot)', r, descriptions.get(r.wikidata_id))
        combined = english['plot_text'].get(r.id) or native['plot_text'].get(r.id)
        add('= any wiki plot', r, combined)
    if live:
        wiki.GAP = 0.25  # pace between titles, not inside one, so the latency is what a user would wait
        chosen = pd.concat([s[s.stratum == 'unmatched'].head(20),
                            s[s.stratum != 'unmatched'].groupby('stratum').head(2)])
        for r in chosen.itertuples():
            time.sleep(15)  # 1-3 requests a title against a limit of about 10 a minute
            add('2 live enwiki plot', r, *timed(lambda: live_english(r)))
    t = pd.DataFrame(rows, columns=['source', 'stratum', 'type', 'found', 'chars', 'seconds'])
    for by in ('stratum', 'type'):
        g = t.groupby(['source', by]).agg(n=('found', 'size'), found=('found', 'mean'), chars=('chars', 'mean'),
                                          seconds=('seconds', 'median'))
        print(g.assign(found=(g.found * 100).round()).round(2).to_string(), end='\n\n')
    g = t.groupby('source').agg(n=('found', 'size'), found=('found', 'mean'), chars=('chars', 'mean'),
                                seconds=('seconds', 'median'))
    print(g.assign(found=(g.found * 100).round()).round(2).to_string())


if __name__ == '__main__':
    sample() if '--sample' in sys.argv else main('--live' in sys.argv)
