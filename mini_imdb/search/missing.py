"""A search that finds no title: a real one outside the catalogue, or else a misspelling or a description.

Needs the describe data (scripts/download_describe.py) to know titles outside the catalogue. The replacement weights
were chosen on half of the MovieLens films the catalogue lacks, and checked on the other half against what their fans
liked.
"""
import re
import sqlite3
from bisect import bisect_left
from contextlib import closing
from difflib import get_close_matches
from functools import lru_cache

import numpy as np
import pandas as pd

from mini_imdb.config import (ALL_NAMES, FAMOUS_VOTES, FUZZY_LEN, FUZZY_TITLES, MAX_CHARS, MIN_LEN, MISSING_YEAR_W as YEAR_W,
                              TYPING_KNOWN, YEAR_DECAY, YEAR_W as LIKED_YEAR_W)
from mini_imdb.data.catalog import load_catalog, once
from mini_imdb.recommend.playlist import _PART, ADULTS, KIDS, _name, known_ratings
from mini_imdb.recommend.similar import _VARIANT, _quality
from mini_imdb.search import describe
from mini_imdb.search.autocomplete import TitleIndex, _allowed_errors, _words, fold

_FAMILY = re.compile(r"children's|\bfamily[- ](film|comedy|movie|television|series|adventure)", re.I)
_ANIMATED = re.compile(r'animat|\banime\b', re.I)
_STUDIO = re.compile(r"^(marvel studios'|marvel's|disney's|disney) ", re.I)  # Disney+ puts these before a title
_LISTED_YEAR = re.compile(r' \(\d{4}\)$')  # "Aladdin (1992)"


def _bare(title: str) -> str:
    return _STUDIO.sub('', _LISTED_YEAR.sub('', _VARIANT.sub('', title)))


def _full(title: str) -> str:
    return fold(_bare(title))[:MAX_CHARS]


def _key(title: str) -> tuple:
    """The words in any order: 'Star Wars: The Force Awakens (Episode VII)' is 'Star Wars: Episode VII ...'."""
    return tuple(sorted(_words(_bare(title))))


@once
def _ids() -> pd.Series:
    """The app's id of each describe-table title it has. The download links no Disney+ title (and misses others)
    without data/wikidata.parquet, so the rest are matched by their words, type and year."""
    titles, _ = describe._index()
    ids = titles.id.to_numpy(object).copy()  # plain lists and arrays below: pandas strings are slow one at a time
    cat = load_catalog()
    free = cat[~cat.id.isin(set(titles.id.dropna()))]
    wanted = {}
    for i, title, kind, year in zip(free.id, free.title, free.type, free.year):
        wanted.setdefault((_key(title), kind), []).append((i, year))
    out = titles[titles.id.isna() & titles.year.notna()].sort_values('known', ascending=False, kind='stable')
    columns = (out[c].tolist() for c in ('title', 'type', 'year'))
    for row, title, kind, year in zip(titles.index.get_indexer(out.index), *columns):
        found = wanted.get((_key(title), kind), [])
        for n, (i, listed) in enumerate(found):
            # a show's catalogue year is often its latest season's
            if abs(year - listed) <= 1 if kind == 'Movie' else year <= listed + 1:
                ids[row] = i
                del found[n]
                break
    return pd.Series(ids, index=titles.index)


@once
def _outside():
    """(names the app has, {name: row of its best-known outside title}, sorted names, typo index)."""
    titles, _ = describe._index()
    linked = _ids().notna()
    have = {_full(t) for t in [*load_catalog().title.tolist(), *titles.title[linked].tolist()]}
    out = titles[~linked].sort_values('known', ascending=False, kind='stable')
    exact = {}
    for row, title in zip(out.index.tolist(), out.title.tolist()):
        name = fold(title)[:MAX_CHARS]
        if name not in have:
            exact.setdefault(name, row)
    top = out.loc[list(exact.values())].sort_values('known', ascending=False, kind='stable').head(FUZZY_TITLES)
    index = TitleIndex(pd.DataFrame({'id': top.index, 'title': top.title, 'name': top.title, 'year': top.year, 'type': top.type,
                                     'platforms': [[]] * len(top)}))
    known = top.known.to_numpy(float)
    index.popularity = known / max(known.max(initial=0), 1)
    return have, exact, sorted(exact), index


@lru_cache(maxsize=1)
def _catalogue_names() -> set:
    return {_full(t) for t in load_catalog().title}


def _distances(index, q, rows):
    return index._distances(q, np.asarray(rows, int)) if len(rows) else (np.empty(0), np.empty(0))


def _near(q, text, index):
    """Row in the describe table of an outside title one typo from the whole of q, or None."""
    rows = [index.ids.index(i) for i, _ in index.suggest(text, limit=5)]
    prefix, _ = _distances(index, q, rows)
    for n, d in zip(rows, prefix):
        if d <= 1 and abs(int(index.lengths[n]) - len(q)) <= 1:
            return index.ids[n]
    return None


def _listed(row: int, rows: list) -> bool:
    """Whether one of these catalogue rows is this title under a longer name ("Tim Burton's ..."). Only for
    names of three words or more: "Rome" is not "Rome: Empire Without Limit"."""
    title, cat = describe._index()[0].loc[row], load_catalog()
    words = set(_words(title.title))
    return len(words - {'the'}) >= 3 and pd.notna(title.year) and any(
        cat.type.iat[n] == title.type and words <= set(_words(cat.title.iat[n]))
        and (abs(cat.year.iat[n] - title.year) <= 1 if title.type == 'Movie' else cat.year.iat[n] >= title.year - 1)
        for n in rows)


def elsewhere(name: str, votes=0, path=ALL_NAMES) -> tuple | None:
    """(title, year) of the most voted IMDb title with this folded name, if it has that many votes; None without the file."""
    try:
        with closing(sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)) as db:
            return db.execute('select title, year from titles where name = ? and votes >= ?', (name, votes)).fetchone()
    except sqlite3.Error:
        return None


def spot(text: str, catalogue: TitleIndex):
    """None: say nothing. ('missing', row of the describe table). ('unknown', None): no title of that name.
    ('elsewhere', (title, year)): a real one that not even the describe table has."""
    text = (text or '').strip()
    q = fold(text)[:MAX_CHARS]
    if len(q) < MIN_LEN or ' · ' in text or q in _catalogue_names():  # ' · ': a suggestion's label, not typing
        return None
    suggested = {i for i, _ in catalogue.suggest(text, limit=10)}
    rows = [n for n, i in enumerate(catalogue.ids) if i in suggested]  # under its own name and any other
    own = [n for n in rows if not catalogue.other[n]]
    prefix, substring = _distances(catalogue, q, rows)
    try:
        have, exact, names, index = _outside()
    except (ImportError, OSError):
        have, exact, names, index = set(), {}, [], None
    if q in have:
        return None
    row = exact.get(q)
    if 0 not in prefix and (famous := elsewhere(q, FAMOUS_VOTES)):
        year = None if row is None else describe._index()[0].year[row]
        if row is None or pd.isna(year) or abs(year - (famous[1] or year)) > 1:  # not the same film
            return 'elsewhere', famous
    if row is not None:
        if 0 in prefix and describe._index()[0].known[row] < TYPING_KNOWN:
            return None
        return None if _listed(row, own) else ('missing', row)
    if len(_words(text)) == 1 and q in catalogue.initials:  # "ddlj"
        return None
    if index is not None and len(q) >= FUZZY_LEN and (row := _near(q, text, index)) is not None:
        if not len(prefix) or np.minimum(prefix, substring + 0.6).min() > 1:  # the catalogue's guess must be worse
            return None if _listed(row, own) else ('missing', row)
    at = bisect_left(names, q)
    if at < len(names) and names[at].startswith(q):  # still typing an outside title
        return None
    k = _allowed_errors(len(q))
    if (prefix <= k).any() or (substring <= (k if len(q) >= 11 else 0)).any():
        return None
    typed = [w for w in _words(text) if len(w) > 2]
    for n in rows:  # the words of one title in another order, or with more typos than the distance allows
        title = _words(catalogue.names[n])
        if typed and all(get_close_matches(w, title, 1, 0.75) for w in typed):
            return None
    found = elsewhere(q)
    return ('elsewhere', found) if found else ('unknown', None)


@once
def _linked():
    """Rows of the describe table that are in the catalogue, and what ranking reads of each."""
    titles, vectors = describe._index()
    ids = _ids()
    rows = np.flatnonzero(ids.notna() & ~ids.duplicated())
    cat = load_catalog().set_index('id').loc[ids.iloc[rows]]
    v = vectors[rows]
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return cat, v, titles.year.iloc[rows], [_series(t) for t in cat.title]


def _series(title: str) -> tuple[str, str, bool]:
    """(name, name without a part number or subtitle, whether it had a part number)."""
    title = _VARIANT.sub('', title)
    return _name(title), _name(_PART.sub('', title)), bool(_PART.search(title).group(1))


def _same_series(a: tuple, b: tuple) -> bool:
    """'Toy Story 4' and 'Toy Story 3', 'Frozen II' and 'Frozen'; not two titles that only start 'Mission:'."""
    return len(a[1]) > 2 and a[1] == b[1] and any(name == a[1] or numbered for name, _, numbered in (a, b))


def scores(row: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(catalogue rows, score of each as a replacement for the describe-table title `row`, which may be shown)."""
    titles, vectors = describe._index()
    title = titles.loc[row]
    cat, v, years, _ = _linked()
    own = vectors[row] / max(np.linalg.norm(vectors[row]), 1e-9)
    story = v @ own
    story = (story - story.min()) / max(story.max() - story.min(), 1e-9)
    year = np.zeros(len(cat)) if pd.isna(title.year) else np.exp(
        -np.abs((years - title.year).to_numpy(float, na_value=np.inf)) / 10)
    quality = _quality()  # None without data/ratings.parquet
    q = 1 if quality is None else quality.reindex(cat.index).fillna(quality.median()).to_numpy()
    return cat, (story + YEAR_W * year) * q, _suitable(title, cat)


@lru_cache(maxsize=32)
def liked(wikidata_id: str) -> tuple[str, np.ndarray] | None:
    """(name, score of every catalogue row) for someone who liked a title outside the catalogue; None if unknown."""
    try:
        titles, vectors = describe._index()
    except (ImportError, OSError):
        return None
    found = np.flatnonzero((titles.wikidata_id == wikidata_id).to_numpy(bool))
    if not len(found):
        return None
    title, own = titles.iloc[found[0]], vectors[found[0]]
    linked, v, _, _ = _linked()
    story = v @ (own / max(np.linalg.norm(own), 1e-9))
    cat = load_catalog()
    # a catalogue row without a story vector counts as average
    score = pd.Series(story - story.mean(), index=linked.index).reindex(cat.id).fillna(0).to_numpy()
    if pd.notna(title.year):
        score = score + LIKED_YEAR_W * np.exp(-np.abs(cat.year.to_numpy(float) - title.year) / YEAR_DECAY)
    return title.title, score


def _suitable(title, cat) -> np.ndarray:
    """Which catalogue rows may replace `title`: family-safe ones for children's and animated titles, animated ones
    up to teenage ratings for anime, animated ones of any rating for adult animation."""
    summary = title.summary if pd.notna(title.summary) else ''
    about = f"{' '.join(title.genres)}. {summary.split('. ')[0]}".lower()
    family, animated = bool(_FAMILY.search(about)), bool(_ANIMATED.search(about))
    if not (family or animated) or 'adult animat' in about:
        return np.array([not animated or bool({'animation', 'anime'} & set(g)) for g in cat.genres])
    if 'anime' in about and not family:
        return np.array([bool({'animation', 'anime'} & set(g)) and r.isdisjoint(ADULTS)
                         for g, r in zip(cat.genres, known_ratings(cat))])
    # no rating: trust a family or kids genre, not animation alone
    return np.array([r <= KIDS and bool(({'family', 'kids', 'animation'} if r else {'family', 'kids'}) & set(g))
                     for g, r in zip(cat.genres, known_ratings(cat))])


def replacements(row: int, types=None, platforms=None, k=5) -> list[tuple[str, float, str]]:
    """Up to k (id, score, reason) from the catalogue, the same series first. types defaults to the title's own."""
    title = describe._index()[0].loc[row]
    cat, score, ok = scores(row)
    ok &= cat.type.isin(types or [title.type]).to_numpy()
    if platforms:
        ok &= cat.platforms.map(lambda p: not set(p).isdisjoint(platforms)).to_numpy(bool)
    own = _series(title.title)
    series = np.array([_same_series(own, other) for other in _linked()[3]])
    out, seen = [], {_name(title.title)}
    for i in np.lexsort((-score, ~series)):
        name = _name(_VARIANT.sub('', cat.title.iat[i]))
        if ok[i] and name not in seen:
            seen.add(name)
            out.append((cat.index[i], float(score[i]), 'same series' if series[i] else 'similar story'))
            if len(out) == k:
                break
    return out


def can_describe() -> bool:
    try:
        describe._index(), describe._keywords(), describe._model()
    except (ImportError, OSError):
        return False
    return True


def by_description(text: str, types=None, platforms=None, k=5) -> list[tuple[str, float, str]]:
    """The describe search over the catalogue only, as card_list rows."""
    cat = load_catalog().set_index('id')
    found = describe.find(text, k=200, kind=(types or [None])[0], streaming=True)
    ids = [i for i in dict.fromkeys(found.id) if not platforms or not set(cat.platforms[i]).isdisjoint(platforms)]
    return [(i, 0.0, 'matches your description') for i in ids[:k]]
