"""Search-as-you-type over catalogue titles: n-gram retrieval, then exact edit-distance verification."""
import difflib
import unicodedata
from bisect import bisect_left

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from mini_imdb.data.catalog import ROOT, load_catalog

CANDIDATES = 500
MAX_CHARS = 63  # one uint64 per title in the bit-parallel match
EDIT_WEIGHT = 4.0
POPULARITY_WEIGHT = 0.5
MIN_NGRAM_SIMILARITY = 0.35  # below this, and with too many typos, a hit is noise
SAME_NAME = 0.8  # another name this similar to the title adds nothing


def _words(text: str) -> list[str]:
    # not catalog.norm_title: that one turns accented letters into spaces ('Amélie' -> 'am lie')
    text = unicodedata.normalize('NFKD', str(text).casefold().replace('&', ' and '))
    text = ''.join(c for c in text if not unicodedata.combining(c) and c not in "'’")
    return ''.join(c if c.isalnum() else ' ' for c in text).split()


def fold(text: str) -> str:
    """Case, accents, punctuation, spacing and a leading 'the' removed: 'The Spider-Man' -> 'spiderman'."""
    words = _words(text)
    return ''.join(words[1:] if len(words) > 1 and words[0] == 'the' else words)


def _allowed_errors(length: int) -> int:
    return 0 if length < 3 else 1 if length < 6 else 2 if length < 11 else 3


def _with_other_names(cat: pd.DataFrame) -> pd.DataFrame:
    """cat, with `name` to search, plus a row for each title Wikipedia calls something else ('Money Heist')."""
    cat = cat.assign(name=cat.title)
    path = ROOT / 'data' / 'describe' / 'titles.parquet'  # optional: scripts/download_describe.py
    if not path.exists():
        return cat
    from mini_imdb.search.describe import catalogue_ids
    wiki = pd.read_parquet(path, columns=['title', 'streaming_id', 'wikidata_id'])
    wiki = wiki.assign(id=catalogue_ids(wiki), other=wiki.title).dropna(subset=['id', 'other'])
    both = cat.merge(wiki[['id', 'other']], on='id')
    new = [bool(b) and b not in a and difflib.SequenceMatcher(None, a, b).ratio() <= SAME_NAME
           for a, b in zip(map(fold, both.title), map(fold, both.other))]
    return pd.concat([cat, both[new].assign(name=both.other)[cat.columns]], ignore_index=True)


def _initials(title: str) -> set[str]:
    """Of the title and of its part before a colon, with and without a leading 'the': 'tlotrttt', 'lotr'..."""
    parts = [_words(title), _words(title.split(':')[0])]
    parts += [words[1:] for words in parts if words[:1] == ['the']]
    return {''.join(w[0] for w in words) for words in parts if len(words) >= 3}


def _rows_by_initials(titles, folded: list[str], popularity: np.ndarray) -> dict[str, list[int]]:
    """{'ddlj': rows, most popular first}, for titles of 3 or more words."""
    titles, rows = list(titles), {}
    for row in np.argsort(-popularity, kind='stable'):
        for key in _initials(titles[row]):
            rows.setdefault(key, []).append(row)
    # never one that starts a title or a word of one ('war', 'her'): that search keeps its results
    vocabulary = sorted({*folded, *(w for t in titles for w in _words(t)), '\U0010ffff'})
    return {key: r for key, r in rows.items() if not vocabulary[bisect_left(vocabulary, key)].startswith(key)}


class TitleIndex:
    def __init__(self, cat: pd.DataFrame | None = None):
        cat = load_catalog() if cat is None else cat
        titles = len(cat)
        cat = _with_other_names(cat)
        self.other = np.arange(len(cat)) >= titles
        self.ids = cat.id.tolist()
        self.types = cat.type.to_numpy()
        self.labels = [f'{t} ({y}) · {n + " · " if n != t else ""}{k} · {", ".join(p)}'
                       for t, n, y, k, p in zip(cat.title, cat['name'], cat.year, cat.type, cat.platforms)]
        folded = [fold(t)[:MAX_CHARS] for t in cat['name']]
        self.folded = np.array(folded)

        self.alphabet = {c: i for i, c in enumerate(sorted(set(''.join(folded))), 1)}
        self.codes = np.zeros((len(cat), max(map(len, folded), default=0)), np.int32)
        for row, f in enumerate(folded):
            self.codes[row, :len(f)] = [self.alphabet[c] for c in f]
        self.lengths = np.array([len(f) for f in folded])

        # two views: per word (survives word reordering) and spaceless (survives 'spiderman')
        self.by_word = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3), sublinear_tf=True)
        self.word_matrix = self.by_word.fit_transform([' '.join(_words(t)) for t in cat['name']]).tocsc()
        self.spaceless = TfidfVectorizer(analyzer='char', ngram_range=(2, 3), sublinear_tf=True)
        self.spaceless_matrix = self.spaceless.fit_transform(['^' + f for f in folded]).tocsc()

        self.popularity = np.zeros(len(cat))
        ratings = ROOT / 'data' / 'ratings.parquet'
        if ratings.exists():
            votes = pd.read_parquet(ratings).drop_duplicates('id').set_index('id').num_votes
            logs = np.log1p(votes.reindex(cat.id).fillna(0).to_numpy(float))
            self.popularity = logs / max(logs.max(), 1)

        self.initials = _rows_by_initials(cat.title[:titles], folded[:titles], self.popularity[:titles])

    def _distances(self, query: str, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Edit distance (with transpositions) of query to the best (prefix, substring) of each title.

        Myers/Hyyro bit-parallel matching, as used for DNA read alignment, run over all rows at once.
        """
        m = len(query)
        peq = np.zeros(len(self.alphabet) + 1, np.uint64)
        for i, c in enumerate(query):
            if c in self.alphabet:
                peq[self.alphabet[c]] |= np.uint64(1 << i)
        codes = self.codes[rows][:, :self.lengths[rows].max()]
        shape = (2, len(rows))  # row 0 anchored at the title start, row 1 free to start anywhere
        one, high = np.uint64(1), np.uint64(m - 1)
        anchored = np.array([[1], [0]], np.uint64)
        vp = np.full(shape, (1 << m) - 1, np.uint64)
        vn, d0, previous = np.zeros(shape, np.uint64), np.zeros(shape, np.uint64), np.zeros(len(rows), np.uint64)
        score = np.full(shape, m, np.int16)
        best = score.copy()
        for column in codes.T:
            eq = peq[column]
            swapped = ((~d0 & eq) << one) & previous
            d0 = (((eq & vp) + vp) ^ vp) | eq | vn | swapped
            hp = vn | ~(d0 | vp)
            hn = d0 & vp
            score += ((hp >> high) & one).astype(np.int16) - ((hn >> high) & one).astype(np.int16)
            hp = (hp << one) | anchored
            vp = (hn << one) | ~(d0 | hp)
            vn = hp & d0
            previous = eq
            np.minimum(best, score, out=best)
        return best[0], best[1]

    def suggest(self, query: str, limit: int = 10, types: list[str] | None = None) -> list[tuple[str, str]]:
        """Best matches as (id, label), most likely first."""
        q = fold(query or '')[:MAX_CHARS]
        if not q or not self.ids:
            return []
        by_word = (self.word_matrix @ self.by_word.transform([' '.join(_words(query))]).T).toarray().ravel()
        spaceless = (self.spaceless_matrix @ self.spaceless.transform(['^' + q]).T).toarray().ravel()
        similarity = np.maximum(by_word, spaceless)

        wanted = np.ones(len(self.ids), bool) if types is None else np.isin(self.types, list(types))
        # literal prefixes are always candidates: a 2-3 letter query has too many to leave to n-grams
        retrieval = similarity + POPULARITY_WEIGHT * self.popularity + np.char.startswith(self.folded, q)
        rows = np.flatnonzero(wanted)
        if len(rows) > CANDIDATES:
            rows = rows[np.argpartition(-retrieval[rows], CANDIDATES)[:CANDIDATES]]
        if not len(rows):
            return []

        prefix, substring = self._distances(q, rows)
        distance = np.minimum(prefix, substring + 0.6)
        close = np.minimum(prefix, substring) <= _allowed_errors(len(q))
        score = (EDIT_WEIGHT * np.where(close, 1 - distance / (len(q) + 1), 0) + by_word[rows]
                 + POPULARITY_WEIGHT * self.popularity[rows]
                 # a title's own name beats another title's other name that reads the same
                 + (self.folded[rows] == q) * np.where(self.other[rows], 0.4, 1))
        keep = close | (similarity[rows] >= MIN_NGRAM_SIMILARITY)
        rows, score = rows[keep], score[keep]
        initials = self.initials.get(q, []) if len(_words(query)) == 1 else []
        found = {}
        for i in [*(i for i in initials if wanted[i]), *rows[np.lexsort((rows, -score))]]:
            if len(found) == limit:
                break
            found.setdefault(self.ids[i], self.labels[i])  # one line per title, under its best name
        return list(found.items())
