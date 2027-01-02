"""Cached data loaders and the pieces several tabs share."""
from functools import lru_cache
from importlib import import_module

import gradio as gr
import pandas as pd

from mini_imdb.data.catalog import load_catalog, once


PLATFORMS = ['Netflix', 'Prime Video', 'Disney+']
TYPES = ['All', 'Movie', 'TV Show']
MISSING = '⚠️ {what} is not built yet. Run `{cmd}` (see README).'
NO_INDEX = ('⚠️ The recommender index is missing or out of date. Run `python scripts/download_describe.py` and then '
            '`python scripts/build_index.py` (see README).')
INDEX_ERRORS = (ImportError, FileNotFoundError, RuntimeError)  # Recommender.load() raises RuntimeError when out of date
# what a tab's first use would otherwise wait for
SLOW_LOADS = ('ui.common.search_index', 'ui.common.ratings', 'ui.common.starters', 'ui.common.recommender',
              'recommend.similar._load_quality', 'data.people._catalogue', 'data.people._starring', 'reviews.sentiment._model',
              'search.describe._index', 'search.describe._keywords', 'search.describe._model', 'search.describe._countries',
              'search.missing._outside')


@lru_cache(maxsize=1)
def catalog() -> pd.DataFrame:
    return load_catalog().set_index('id', drop=False)


@once
def search_index():
    from mini_imdb.search.autocomplete import TitleIndex
    return TitleIndex()


@once
def recommender():
    from mini_imdb.recommend.similar import Recommender
    return Recommender.load()


@lru_cache(maxsize=1)
def ratings() -> pd.DataFrame:
    try:
        from mini_imdb.data.ratings import load_ratings
        return load_ratings().set_index('id')
    except (ImportError, FileNotFoundError):
        return pd.DataFrame(columns=['imdb_rating', 'num_votes'])


def warm_up():
    for path in SLOW_LOADS:
        module, name = path.rsplit('.', 1)
        try:
            getattr(import_module(f'mini_imdb.{module}'), name)()
        except Exception:  # data and packages are optional; the tab that needs one reports it when used
            pass


def types_arg(t):
    return None if t == 'All' else [t]


def rating_text(i: str) -> str:
    if i in ratings().index:
        r = ratings().loc[i]
        return f"⭐ {r.imdb_rating:.1f} ({int(r.num_votes):,} votes)"
    return ''


def where_to_watch(i: str) -> str:
    return f"**{', '.join(catalog().loc[i].platforms)}** {rating_text(i)}"


@lru_cache(maxsize=None)
def starters(type_filter='All') -> list[tuple[str, str]]:
    """(label, id) of ten well-known titles, for a title box nobody has typed in yet."""
    from mini_imdb.recommend.playlist import best_watches
    rows = catalog().loc[[i for i, _, _ in best_watches([], types=types_arg(type_filter))]]
    return [(f"{r.title} ({r.year}) · {r.type} · {', '.join(r.platforms)}", r.id) for r in rows.itertuples(index=False)]


def suggest_liked(data: gr.KeyUpData):
    """suggest(), plus a title the app doesn't have when one of that name exists."""
    from mini_imdb.search import missing
    found = missing.spot(data.input_value, search_index())
    if not found or found[0] != 'missing':
        return suggest(data)
    t = missing.describe._index()[0].loc[found[1]]
    year = f' ({t.year:.0f})' if pd.notna(t.year) else ''
    hits = [(lab, i) for i, lab in search_index().suggest(data.input_value, limit=9)]
    return gr.Dropdown(choices=[(f'{t.title}{year} · {t.type} · not on the three services', t.wikidata_id), *hits])


def suggest(data: gr.KeyUpData, type_filter='All'):
    """Autocomplete: refresh the dropdown's choices on every keystroke."""
    if not (data.input_value or '').strip():
        return gr.Dropdown(choices=starters(type_filter))
    hits = search_index().suggest(data.input_value, limit=10, types=types_arg(type_filter))
    return gr.Dropdown(choices=[(lab, i) for i, lab in hits])


def card_list(rows, start=1) -> str:
    """rows: (id, score, reason). Markdown list with where-to-watch and rating."""
    if not rows:
        return '_Nothing matched these filters._'
    out = []
    for n, (i, _, reason) in enumerate(rows, start):
        r = catalog().loc[i]
        out.append(f"**{n}. {r.title}** ({r.year}) · {r.type}  \n{where_to_watch(i)}  \n"
                   f"<small>{', '.join(r.genres)} — {reason}</small>")
    return '\n\n'.join(out)
