"""The catalogue: Netflix, Prime Video and Disney+ titles merged into one row per film or show."""
import re
import threading
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from mini_imdb.config import DATASET, SOURCES

_GENRE_FIXES = {'dramas': 'drama', 'comedies': 'comedy', 'thrillers': 'thriller', 'documentaries': 'documentary',
                'romantic': 'romance', 'horror movies': 'horror', 'action-adventure': 'action & adventure',
                'action': 'action & adventure', 'adventure': 'action & adventure',
                'children & family movies': 'family', 'sci-fi & fantasy': 'science fiction',
                'science fiction': 'science fiction', 'fantasy': 'science fiction', 'suspense': 'thriller',
                'stand-up comedy': 'comedy', 'anime features': 'anime', 'anime series': 'anime',
                'docuseries': 'documentary', 'independent movies': 'independent', 'children & family': 'family',
                "kids'": 'kids', "kids' tv": 'kids', 'kids': 'kids', 'mysteries': 'mystery', 'arts entertainment and culture': 'arts & culture',
                'faith and spirituality': 'faith & spirituality', 'music': 'music & musicals',
                'musical': 'music & musicals', 'talk show': 'talk show & variety', 'variety': 'talk show & variety',
                'talk show and variety': 'talk show & variety', 'series': ''}
_GENERIC = {'', 'shows', 'movies', 'tv'}
# Prime Video's own test uploads, left in its title list ('Gamma smoke test', 'ACT 2 - Title after removing 1C')
_TEST_TITLE = re.compile(r'\b1C\b|_test|test_|tombstonetest|^sslm|^movie10[xy]$|smoke test|qa test|curation testing|'
                         r'^projectun|validation check capi|multiple test \d|^testing title|^dmec and other$|^image test$', re.I)


def once(load):
    """lru_cache for a loader without arguments, where a second thread waits instead of loading it all again."""
    cached, lock = lru_cache(maxsize=1)(load), threading.Lock()

    def get():
        with lock:
            return cached()
    get.cache_clear = cached.cache_clear
    return get


def _fold_latin_accents(t: str) -> str:
    """'Cléry' -> 'Clery'. Only drops marks sitting on ASCII letters, so Devanagari vowel signs survive."""
    out = []
    for ch in unicodedata.normalize('NFKD', t):
        if unicodedata.combining(ch) and out and out[-1].isascii():
            continue
        out.append(ch)
    return unicodedata.normalize('NFC', ''.join(out))


def norm_title(title: str) -> str:
    """Lower-case, accent-folded, 'Matrix, The' -> 'the matrix', punctuation to spaces. Used for joins and search."""
    t = _fold_latin_accents(str(title)).lower().strip()
    m = re.match(r'^(.*), (the|a|an)$', t)
    if m:
        t = f'{m.group(2)} {m.group(1)}'
    return re.sub(r'[^0-9a-z\u0900-\u097f]+', ' ', t).strip()


def on_platforms(cat: pd.DataFrame, platforms) -> np.ndarray:
    """Which rows stream on any of these services."""
    return np.array([not set(p).isdisjoint(platforms) for p in cat.platforms], bool)


def canon_genre(genre: str) -> str:
    """Map each platform's genre names onto one vocabulary ('Dramas', 'Drama' -> 'drama')."""
    g = genre.strip().lower()
    g = re.sub(r'^(tv|international|british|spanish-language|korean) (?=\w)', lambda m: '' if m.group(1) == 'tv' else m.group(0), g)
    g = re.sub(r' (movies|tv shows|tv|series)$', '', g)
    g = g.replace(',', '')
    return _GENRE_FIXES.get(g, g)


def _split(s) -> list[str]:
    if not isinstance(s, str):
        return []
    s = s.replace('Arts, Entertainment, and Culture', 'Arts Entertainment and Culture')  # a Prime genre with commas inside
    return [x.strip() for x in s.split(',') if x.strip()]


def _slug(s: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', norm_title(s)).strip('-') or 'title'


def is_test_upload(title: str, cast: list[str]) -> bool:
    """Their cast is a bare number or 'Test Actor 1', or the title carries a test token."""
    return any(n.isdigit() or n.startswith('Test Actor') for n in cast[:1]) or bool(_TEST_TITLE.search(title))


@lru_cache(maxsize=1)
def load_catalog(dataset_dir: str | None = None) -> pd.DataFrame:
    """One row per title. `id` is stable, `key` (norm_title|year|type) is the join key; list columns hold strings.
    `duration_min` is NaN for shows, `seasons` for movies."""
    d = Path(dataset_dir) if dataset_dir else DATASET
    frames = []
    for platform, fname in SOURCES.items():
        f = pd.read_csv(d / fname)
        f['platform'] = platform
        frames.append(f)
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.dropna(subset=['title', 'release_year'])
    raw['year'] = raw['release_year'].astype(int)
    raw['key'] = raw['title'].map(norm_title) + '|' + raw['year'].astype(str) + '|' + raw['type']
    raw['description'] = raw['description'].fillna('')
    raw['_dlen'] = raw['description'].str.len()
    # keep the row with the longest description; take the union of platforms and of their age ratings
    platforms = raw.groupby('key')['platform'].agg(lambda s: sorted(set(s)))
    cat = raw.sort_values('_dlen', ascending=False).drop_duplicates('key').set_index('key')
    cat['platforms'] = platforms
    cat['age_ratings'] = raw.groupby('key')['rating'].agg(lambda s: sorted(set(s.dropna())))  # services can disagree
    cat = cat.reset_index().sort_values(['title', 'year']).reset_index(drop=True)

    dur = cat['duration'].fillna('')
    cat['duration_min'] = pd.to_numeric(dur.str.extract(r'(\d+)\s*min')[0], errors='coerce')
    cat['seasons'] = pd.to_numeric(dur.str.extract(r'(\d+)\s*Season')[0], errors='coerce')
    cat['genres_raw'] = cat['listed_in'].map(_split)
    cat['genres'] = cat['genres_raw'].map(lambda gs: sorted({canon_genre(g) for g in gs} - _GENERIC))
    cat['cast'] = cat['cast'].map(_split)
    cat['directors'] = cat['director'].map(_split)
    cat['countries'] = cat['country'].map(_split)
    cat['age_rating'] = cat['rating'].fillna('').astype(str)

    base = cat['title'].map(_slug) + '-' + cat['year'].astype(str) + cat['type'].map({'Movie': '', 'TV Show': '-tv'})
    cat['id'] = base + base.groupby(base).cumcount().map(lambda n: f'-{n + 1}' if n else '')
    # after the ids, so dropping rows changes no other title's id
    cat = cat[[not is_test_upload(t, c) for t, c in zip(cat['title'], cat['cast'])]].reset_index(drop=True)
    cols = ['id', 'title', 'year', 'type', 'genres', 'genres_raw', 'description', 'cast', 'directors', 'countries',
            'age_rating', 'age_ratings', 'duration_min', 'seasons', 'platforms', 'key']
    return cat[cols]
