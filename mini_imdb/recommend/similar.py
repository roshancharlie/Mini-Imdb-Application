""""You may also like": word-count and sentence-embedding similarity between catalogue rows.

Vectors come from scripts/build_index.py; the weights (config.py) from eval/eval_recommender.py.
"""
import json
import re
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, csr_matrix, load_npz
from sklearn.preprocessing import normalize

from mini_imdb.config import (ALSO_LIKED, EMB_W, INDEX, LANG_W, LIKED_W, NOT_SERIES, SERIES_W,
                              SIMILAR_DIVERSITY as DIVERSITY, SIMILAR_POOL as POOL, STRATEGY, TITLE_EXTRAS,
                              TOPIC_W, WIKIDATA, YEAR_DECAY, YEAR_W)
from mini_imdb.data.catalog import load_catalog, norm_title
from mini_imdb.recommend.diversify import diversify

NOTHING_SHARED = 'Similar story and themes'  # reason() when two titles share no name, genre or country
# first production country -> language, where Wikidata has no original language
BY_COUNTRY = {'India': 'Hindi', 'United States': 'English', 'United Kingdom': 'English', 'Canada': 'English',
              'Australia': 'English', 'South Korea': 'Korean', 'Japan': 'Japanese', 'France': 'French',
              'Spain': 'Spanish', 'Mexico': 'Spanish'}
# what tells two listings of one film apart; not "Marvel's": Marvel's Daredevil is another title than Daredevil
_VARIANT = re.compile(r"^marvel studios' |"
                      r'[\(\[][^\)\]]*(4k|uhd|tamil|telugu|hindi|malayalam|kannada|english|spanish|dub|subbed|'
                      r'subtitled|version|extended cut)[^\)\]]*[\)\]]', re.I)


class Recommender:
    def __init__(self, cat, counts: csr_matrix, emb: np.ndarray, emb_w=EMB_W, year_w=YEAR_W,
                 year_decay=YEAR_DECAY, langs=None, lang_w=LANG_W,
                 topics: np.ndarray | None = None, topic_w=TOPIC_W, series=None, series_w=SERIES_W,
                 liked: csc_matrix | None = None, liked_w=LIKED_W):
        self.cat = cat
        self.langs = np.array([None] * len(cat) if langs is None else langs, dtype=object)
        self.lang_code = pd.factorize(self.langs)[0]  # -1 = unknown; far faster to compare than the names
        self.lang_w = lang_w
        self.topics = None if topics is None else normalize(topics.astype(np.float32))  # zeros where a title has none
        self.topic_w = topic_w
        self.series = [None] * len(cat) if series is None else series
        self.series_code, self.series_w = pd.factorize(np.array(self.series, dtype=object))[0], series_w  # -1 = none
        self.liked, self.liked_w = liked, liked_w
        self.counts = normalize(counts.astype(np.float32))
        self.emb = normalize(emb.astype(np.float32))
        self.emb_w, self.year_w, self.year_decay = emb_w, year_w, year_decay
        self.years = cat.year.to_numpy(np.float32)
        self.ids = cat.id.to_numpy()
        self.row = {i: n for n, i in enumerate(self.ids)}
        # The same film is listed again as "(4K UHD)" or a dub, sometimes a year apart.
        self.names = [norm_title(_VARIANT.sub('', t)) or t for t in cat.title]

    @classmethod
    def load(cls, index_dir: str | Path = INDEX) -> 'Recommender':
        d = Path(index_dir)
        cat = load_catalog()
        if json.loads((d / 'ids.json').read_text()) != cat.id.tolist():
            raise RuntimeError('data/index is out of date: run python scripts/build_index.py')
        return cls(cat, load_npz(d / 'counts.npz'), np.load(d / 'bge.npy'), langs=original_languages(cat),
                   topics=np.load(d / 'topics.npy') if (d / 'topics.npy').exists() else None, series=series_ids(cat),
                   liked=also_liked(cat))

    def content(self, rows, cols=slice(None)) -> np.ndarray:
        """Content similarity, shape (len(cols), len(rows))."""
        counts = (self.counts[cols] @ self.counts[rows].T).toarray()
        return (1 - self.emb_w) * counts + self.emb_w * (self.emb[cols] @ self.emb[rows].T)

    def scores(self, rows) -> np.ndarray:
        """Ranking score of every catalogue row against each of `rows`, shape (n_rows, len(rows))."""
        gap = np.abs(self.years[:, None] - self.years[rows][None, :])
        # Not for shows: their catalogue year is often the latest season's, and the bonus was only tuned on films.
        bonus = self.year_w * (self.cat.type.to_numpy()[rows] == 'Movie')
        code = self.lang_code
        same = (code[:, None] == code[rows][None, :]) & (code >= 0)[:, None]
        return self.content(rows) + bonus * np.exp(-gap / self.year_decay) + self.lang_w * same \
            + self.topic_scores(rows) + self.series_w * self._same_series(rows) \
            + (0 if self.liked is None else self.liked_w * self.liked[:, rows].toarray())

    def _same_series(self, rows) -> np.ndarray:
        code = self.series_code
        return (code[:, None] == code[rows][None, :]) & (code >= 0)[:, None]

    def topic_scores(self, rows) -> np.ndarray | float:
        """Weighted topic cosine minus the query's mean, so a title without topics (0) is neither helped nor hurt.
        Uncentred, it would lift every score and drown relevance where callers multiply by acclaim."""
        if self.topics is None:
            return 0.0
        cos = self.topics @ self.topics[rows].T
        has = self.topics.any(axis=1)
        if has.any():
            cos -= cos[has].mean(axis=0)
        cos[~has] = 0
        return self.topic_w * cos

    def profile_scores(self, seed_ids) -> np.ndarray:
        """Mean score of every row against the seeds, aligned to load_catalog() rows. Seeds are not removed."""
        rows = [self.row[i] for i in seed_ids]
        return self.scores(rows).mean(axis=1) if rows else np.zeros(len(self.ids), dtype=np.float32)

    def similar(self, id, k=10, types=None, platforms=None, diversity=DIVERSITY, quality_w=0.0, strategy=STRATEGY):
        """Up to k (id, score, reason). diversity 0..1 spreads the list out, quality_w 0..1 favours acclaimed titles."""
        q = self.row[id]
        rel = self.scores([q])[:, 0]
        keep = np.ones(len(rel), dtype=bool)
        if types:
            keep &= self.cat.type.isin(types).to_numpy()
        if platforms:
            keep &= self.cat.platforms.map(lambda p: not set(p).isdisjoint(platforms)).to_numpy()
        keep[q] = False
        pool, seen = [], {self._key(q)}
        for r in np.argsort(-rel, kind='stable'):
            if keep[r] and not self._is_repeat(r, seen):
                pool.append(r)
                if len(pool) == max(POOL, k):
                    break
        pool = np.array(pool, dtype=int)
        score = rel[pool]
        quality = _quality() if quality_w and len(pool) else None
        if quality is not None:
            q01 = quality.reindex(self.ids[pool]).fillna(quality.median()).to_numpy()
            score = (1 - quality_w) * score + quality_w * q01 * score.max()
        order = self.rerank(pool, score, k, diversity, strategy)
        return [(self.ids[pool[i]], float(score[i]), self.reason(q, pool[i])) for i in order]

    def vectors(self, rows) -> np.ndarray:
        """One vector per row for telling titles apart: content() plus topics; words none of the rows use are left out."""
        counts = self.counts[rows]
        counts = counts[:, np.unique(counts.indices)].toarray()
        parts = [np.sqrt(1 - self.emb_w) * counts, np.sqrt(self.emb_w) * self.emb[rows]]
        if self.topics is not None:
            parts.append(np.sqrt(self.topic_w) * self.topics[rows])
        return np.hstack(parts)

    def rerank(self, pool, score, k, diversity, strategy=STRATEGY) -> np.ndarray:
        """Positions in `pool` to show, in order (see diversify.py)."""
        return diversify(self.vectors(pool) if diversity else pool, score, k, strategy, diversity)

    def _key(self, r):
        return self.names[r], self.cat.type.iat[r], int(self.years[r])

    def _is_repeat(self, r, seen) -> bool:
        """Same name and type within a year of one already taken; real remakes are further apart."""
        name, kind, year = self._key(r)
        repeat = any((name, kind, y) in seen for y in (year - 1, year, year + 1))
        if not repeat:
            seen.add((name, kind, year))
        return repeat

    @cached_property
    def _lists(self):
        """reason() reads these per pick; pandas builds a new Series on every cat[col] or cat.iloc."""
        return {c: self.cat[c].tolist() for c in ('directors', 'cast', 'genres', 'countries')}

    def reason(self, a: int, b: int) -> str:
        def shared(col):
            x, y = self._lists[col][a], self._lists[col][b]
            return [v for v in y if v in x and not v.isdigit()]

        parts = ['Same series'] if self.series_code[a] == self.series_code[b] >= 0 else []
        if d := shared('directors'):
            parts.append(f'Same director: {d[0]}')
        if c := shared('cast'):
            parts.append(f"Shared cast: {', '.join(c[:2])}")
        if g := shared('genres'):
            parts.append(f"both {', '.join(s.title() for s in g[:2])}")
        if (n := shared('countries')) and n[0] != 'United States':
            parts.append(f'both from {n[0]}')
        if not parts and self.liked is not None and self.liked[b, a] > 0:
            parts.append('Liked by people with similar taste')
        text = ' · '.join(parts[:3]) or NOTHING_SHARED
        return text[0].upper() + text[1:]


@lru_cache(maxsize=1)
def _load_quality():
    from mini_imdb.recommend.quality import quality_scores
    return quality_scores()


def _quality():
    """Acclaim scores belong to another module and need data/ratings.parquet; without them quality_w does nothing."""
    try:
        return _load_quality()
    except (ImportError, FileNotFoundError):
        return None


def original_languages(cat, mapping=WIKIDATA) -> list:
    """Each row's original language from Wikidata, else from its first production country, else None.
    Wikidata lists several alphabetically ('English', 'Hindi'), so there the country's own comes first."""
    try:
        w = pd.read_parquet(mapping, columns=['id', 'original_language'])
    except (OSError, ValueError):
        w = pd.DataFrame(columns=['id', 'original_language'])
    listed = w.dropna().drop_duplicates('id').set_index('id').original_language.to_dict()
    out = []
    for i, countries in zip(cat.id, cat.countries):
        found, local = listed.get(i, ()), BY_COUNTRY.get(countries[0] if len(countries) else None)
        out.append(local if local in found or not len(found) else found[0])
    return out


def also_liked(cat, path=ALSO_LIKED) -> csc_matrix | None:
    """[film, liked film] scores from scripts/also_liked.py, rows and columns as in cat; None without the file."""
    try:
        with np.load(path) as z:
            films, score = z['films'], z['score']
    except OSError:
        return None
    at = pd.Series(np.arange(len(cat)), cat.id).reindex(films)
    known = at.notna().to_numpy()
    at = at[known].to_numpy(int)
    return csc_matrix((score[np.ix_(known, known)].ravel(), (np.repeat(at, len(at)), np.tile(at, len(at)))),
                      shape=(len(cat),) * 2)


def series_ids(cat, mapping=WIKIDATA, extras=TITLE_EXTRAS) -> list:
    """Each row's Wikidata series (scripts/title_extras.py), else None; all None without the files."""
    try:
        item = pd.read_parquet(mapping, columns=['id', 'wikidata_id']).drop_duplicates('id').set_index('id').wikidata_id
        series = pd.read_parquet(extras, columns=['wikidata_id', 'series_id']).set_index('wikidata_id').series_id
    except (OSError, ValueError):
        return [None] * len(cat)
    return [s if isinstance(s, str) and s not in NOT_SERIES else None for s in cat.id.map(item).map(series)]
