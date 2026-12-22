"""Shared loaders for the people_*.py experiments. Wikidata responses are cached under data/raw/wikidata."""
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'research'), str(ROOT / 'scripts'), str(ROOT / 'eval')]
from mini_imdb.data import wikidata  # noqa: E402
from mini_imdb.data.catalog import load_catalog  # noqa: E402

assert Path(wikidata.__file__).is_relative_to(ROOT), 'mini_imdb must come from this checkout (cache location)'
wikidata.UA = 'mini-imdb/2.0 (portfolio project)'
_slot = wikidata._throttle


def _half_speed():
    _slot()
    wikidata._next[0] += 1.75   # 0.5 requests/s: the WDQS budget is shared with other jobs on this machine


wikidata._throttle = _half_speed

# Order matters: a South film that also lists Hindi is usually a Hindi dub, so South languages win.
INDIAN = ['Telugu', 'Tamil', 'Malayalam', 'Kannada', 'Marathi', 'Punjabi', 'Bengali', 'Hindi']
US, UK = 'Q30', 'Q145'


def industry(languages, origin, countries) -> str:
    """languages: Wikidata original_language; origin: P495 QIDs; countries: catalogue countries."""
    for lang in INDIAN:
        if lang in languages and ('English' not in languages or 'Q668' in origin or 'India' in countries):
            return {'Hindi': 'Bollywood', 'Marathi': 'Other Indian', 'Punjabi': 'Other Indian',
                    'Bengali': 'Other Indian'}.get(lang, lang)
    if 'Korean' in languages:
        return 'Korean'
    if 'English' in languages:
        us = US in origin or 'United States' in countries
        uk = UK in origin or 'United Kingdom' in countries
        if us:
            return 'Hollywood'      # US co-productions count as Hollywood
        return 'British' if uk else 'Other English'
    return 'Other language' if len(languages) else 'Unknown'


def matched() -> pd.DataFrame:
    """Catalogue rows with a Wikidata match, one per item (dubs and re-releases collapse), with original_language."""
    w = pd.read_parquet(ROOT / 'data' / 'wikidata.parquet')
    df = load_catalog().merge(w[['id', 'wikidata_id', 'match_method', 'original_language']], on='id')
    df['original_language'] = df.original_language.map(list)
    return df.drop_duplicates('wikidata_id').reset_index(drop=True)


@lru_cache(maxsize=1)
def credits() -> pd.DataFrame:
    """(item, role, who) for every matched item: role d = director, c = cast, v = voice, o = country of origin."""
    rows = wikidata.by_items(set(matched().wikidata_id),
                             'VALUES (?p ?role) { (wdt:P57 "d") (wdt:P161 "c") (wdt:P725 "v") (wdt:P495 "o") } '
                             '?i ?p ?who.')
    df = pd.DataFrame(rows).rename(columns={'i': 'item'})[['item', 'role', 'who']].drop_duplicates()
    return df[df.who.str.startswith('Q')]  # "unknown value" statements come back as genid URLs


def titles() -> pd.DataFrame:
    """matched() plus `industry`, `cast_ids`, `director_ids` (person QIDs)."""
    df, c = matched(), credits()
    by = {role: g.groupby('item').who.agg(set).to_dict() for role, g in c.groupby('role')}
    df['cast_ids'] = [by['c'].get(q, set()) | by['v'].get(q, set()) for q in df.wikidata_id]
    df['director_ids'] = [by['d'].get(q, set()) for q in df.wikidata_id]
    df['industry'] = [industry(lang, by['o'].get(q, set()), countries)
                      for lang, q, countries in zip(df.original_language, df.wikidata_id, df.countries)]
    return df


if __name__ == '__main__':
    assert industry(['Hindi', 'Tamil'], set(), []) == 'Tamil'
    assert industry(['English', 'Hindi'], {US}, []) == 'Hollywood'
    assert industry(['English'], {UK}, []) == 'British'
    assert industry([], set(), []) == 'Unknown'
    t = titles()
    print(len(t), t.industry.value_counts().to_dict())
