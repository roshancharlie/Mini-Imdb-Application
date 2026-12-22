"""Optional posters and reviews from TMDB. Needs TMDB_API_KEY; without it, or on any failure, returns None / []."""
import os
from functools import lru_cache

import requests

from mini_imdb.data.catalog import norm_title

API = 'https://api.themoviedb.org/3'


def _get(path: str, **params) -> dict:
    r = requests.get(f'{API}/{path}', params={'api_key': os.environ['TMDB_API_KEY'], **params}, timeout=5,
                     headers={'User-Agent': 'mini-imdb/2.0 (portfolio project)'})
    r.raise_for_status()
    return r.json()


@lru_cache(maxsize=4096)  # failures raise, so they are retried next time rather than cached
def _find(title: str, year: int):
    """(kind, TMDB result) or None. Movie then TV; a show's catalogue year is often a later season's."""
    for kind, params in (('movie', {'year': year}), ('tv', {'first_air_date_year': year}), ('tv', {})):
        for hit in _get(f'search/{kind}', query=title, **params)['results']:
            if norm_title(title) in (norm_title(hit.get('title') or hit.get('name') or ''),
                                     norm_title(hit.get('original_title') or hit.get('original_name') or '')):
                return kind, hit
    return None


@lru_cache(maxsize=1024)
def _reviews(kind: str, tmdb_id: int) -> tuple:
    return tuple(x['content'] for x in _get(f'{kind}/{tmdb_id}/reviews')['results'])


# the except clauses never log: request errors carry the URL, which contains the key
def poster_url(title: str, year: int) -> str | None:
    if not os.environ.get('TMDB_API_KEY'):
        return None
    try:
        found = _find(title, int(year))
        path = found and found[1].get('poster_path')
        return f'https://image.tmdb.org/t/p/w342{path}' if path else None
    except (requests.RequestException, ValueError, KeyError):
        return None


def reviews(title: str, year: int, n: int = 5) -> list[str]:
    if not os.environ.get('TMDB_API_KEY'):
        return []
    try:
        found = _find(title, int(year))
        return list(_reviews(found[0], found[1]['id'])[:n]) if found else []
    except (requests.RequestException, ValueError, KeyError):
        return []
