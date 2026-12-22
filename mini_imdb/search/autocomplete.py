"""Search-as-you-type over catalogue titles: n-gram retrieval, then exact edit-distance verification."""
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from mini_imdb.data.catalog import ROOT, load_catalog

CANDIDATES = 500
MAX_CHARS = 63  # one uint64 per title in the bit-parallel match
EDIT_WEIGHT = 4.0
POPULARITY_WEIGHT = 0.5
MIN_NGRAM_SIMILARITY = 0.35  # below this, and with too many typos, a hit is noise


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


class TitleIndex:
    def __init__(self, cat: pd.DataFrame | None = None):
        cat = load_catalog() if cat is None else cat
        self.ids = cat.id.tolist()
        self.types = cat.type.to_numpy()
        self.labels = [f'{t} ({y}) · {k} · {", ".join(p)}'
                       for t, y, k, p in zip(cat.title, cat.year, cat.type, cat.platforms)]
        folded = [fold(t)[:MAX_CHARS] for t in cat.title]
        self.folded = np.array(folded)

        self.alphabet = {c: i for i, c in enumerate(sorted(set(''.join(folded))), 1)}
        self.codes = np.zeros((len(cat), max(map(len, folded), default=0)), np.int32)
        for row, f in enumerate(folded):
            self.codes[row, :len(f)] = [self.alphabet[c] for c in f]
        self.lengths = np.array([len(f) for f in folded])

        # two views: per word (survives word reordering) and spaceless (survives 'spiderman')
        self.by_word = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3), sublinear_tf=True)
        self.word_matrix = self.by_word.fit_transform([' '.join(_words(t)) for t in cat.title]).tocsc()
        self.spaceless = TfidfVectorizer(analyzer='char', ngram_range=(2, 3), sublinear_tf=True)
        self.spaceless_matrix = self.spaceless.fit_transform(['^' + f for f in folded]).tocsc()

        self.popularity = np.zeros(len(cat))
        ratings = ROOT / 'data' / 'ratings.parquet'
        if ratings.exists():
            votes = pd.read_parquet(ratings).drop_duplicates('id').set_index('id').num_votes
            logs = np.log1p(votes.reindex(cat.id).fillna(0).to_numpy(float))
            self.popularity = logs / max(logs.max(), 1)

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
                 + POPULARITY_WEIGHT * self.popularity[rows] + (self.folded[rows] == q))
        keep = close | (similarity[rows] >= MIN_NGRAM_SIMILARITY)
        rows, score = rows[keep], score[keep]
        rows = rows[np.lexsort((rows, -score))][:limit]
        return [(self.ids[i], self.labels[i]) for i in rows]
