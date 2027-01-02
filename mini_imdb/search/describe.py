"""Find a film from a description: BGE vectors of 200,767 titles, searched without torch, plus a keyword search.

scripts/download_describe.py fills data/describe/. A title's vector is its story, plus a little of its Wikipedia topics, minus
a little of its name, so that "underdogs" does not only find films called Underdogs. The keyword search also reads the plot
and catches the names, places and details that a vector blurs. On 3,000 platform descriptions the right title came first for
46.4% and in the first ten for 64.4%.
"""
import numpy as np
import pandas as pd

from mini_imdb.config import (ASK, COUNTRY_W, DECADE_W, DESCRIBE as FOLDER, HUB_W, KEYWORD_W, KNOWN_W, MAX_TOKENS,
                              RATINGS, WIKIDATA)
from mini_imdb.data.catalog import load_catalog, once
from mini_imdb.search import keywords

OTHER = 'Other'  # any country too rare for the menu


@once
def _model():
    import onnxruntime
    from tokenizers import Tokenizer
    for name in ('model.onnx', 'tokenizer.json'):  # both libraries raise errors of their own for a missing file
        if not (FOLDER / name).exists():
            raise FileNotFoundError(FOLDER / name)
    tokenizer = Tokenizer.from_file(str(FOLDER / 'tokenizer.json'))
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.enable_padding()
    return tokenizer, onnxruntime.InferenceSession(str(FOLDER / 'model.onnx'), providers=['CPUExecutionProvider'])


def encode(texts: list[str]) -> np.ndarray:
    """One unit vector per text, as sentence-transformers makes them."""
    tokenizer, session = _model()
    batch = tokenizer.encode_batch(texts)
    first = session.run(None, {name: np.array([getattr(b, field) for b in batch], np.int64) for name, field in (
        ('input_ids', 'ids'), ('attention_mask', 'attention_mask'), ('token_type_ids', 'type_ids'))})[0][:, 0]
    return first / np.linalg.norm(first, axis=1, keepdims=True)


@once
def _index() -> tuple[pd.DataFrame, np.ndarray]:
    titles, vectors = pd.read_parquet(FOLDER / 'titles.parquet'), np.load(FOLDER / 'vectors.npy').astype(np.float32)
    return titles.assign(id=catalogue_ids(titles)), vectors


def country_menu() -> list[str]:
    """Most common first; [] without data/describe/countries.parquet."""
    try:
        names = pd.read_parquet(FOLDER / 'countries.parquet', columns=['country']).country.unique().tolist()
    except (ImportError, OSError):
        return []
    return [n for n in names if n != OTHER]


@once
def _countries() -> dict[str, np.ndarray]:
    """{country: the titles known to be made only elsewhere}. A title without a known country is in none of them."""
    ids = _index()[0].wikidata_id
    made = pd.read_parquet(FOLDER / 'countries.parquet').merge(
        pd.DataFrame({'wikidata_id': ids.to_numpy(), 'row': np.arange(len(ids))}), on='wikidata_id')
    known = np.isin(np.arange(len(ids)), made.row)
    elsewhere = {}
    for name, rows in made.groupby('country', observed=False).row:
        elsewhere[name] = known.copy()
        elsewhere[name][rows] = False
    return elsewhere


def build_keywords(plots: pd.Series) -> None:
    """plots: the text of each Wikidata id that has one."""
    titles = pd.read_parquet(FOLDER / 'titles.parquet', columns=['wikidata_id', 'title', 'genres', 'summary'])
    keywords.build(titles.title + '. ' + titles.genres.map(' '.join) + '. ' + titles.summary.fillna('') + ' '
                   + titles.wikidata_id.map(plots).fillna(''), FOLDER / 'plot_keywords.npz')


@once
def _keywords():
    return keywords.load(FOLDER / 'plot_keywords.npz')


def build_hubs(descriptions: list[str]) -> None:
    """How well each title matches descriptions in general: the mean of its ten best matches among these."""
    asked = np.concatenate([encode([ASK + d for d in descriptions[i:i + 32]]) for i in range(0, len(descriptions), 32)])
    vectors = np.load(FOLDER / 'vectors.npy').astype(np.float32)
    parts = (asked @ vectors[i:i + 10_000].T for i in range(0, len(vectors), 10_000))  # in parts, to save memory
    np.save(FOLDER / 'hubs.npy', np.concatenate([np.sort(p, axis=0)[-10:].mean(axis=0) for p in parts]))


@once
def _hubs():
    return np.load(FOLDER / 'hubs.npy')


def catalogue_ids(titles: pd.DataFrame, wikidata=WIKIDATA, imdb=FOLDER / 'imdb.parquet',
                  ratings=RATINGS) -> pd.Series:
    """The app's id of each title that streams. data/wikidata.parquet, if built, adds the Disney+ ones the download leaves
    out, and the ratings file those that share an IMDb id ('Rogue One' is 'Rogue One: A Star Wars Story')."""
    ids = titles.streaming_id
    if wikidata.exists():
        w = pd.read_parquet(wikidata, columns=['id', 'wikidata_id']).drop_duplicates('wikidata_id').set_index('wikidata_id').id
        ids = ids.fillna(titles.wikidata_id.map(w))
    if imdb.exists() and ratings.exists():
        same = pd.read_parquet(imdb).merge(pd.read_parquet(ratings, columns=['id', 'imdb_id']), on='imdb_id')
        same = same[~same.id.isin(ids)].drop_duplicates('wikidata_id').set_index('wikidata_id').id
        ids = ids.fillna(titles.wikidata_id.map(same))
    return ids.where(ids.isin(load_catalog().id))


def find(text: str, k: int = 10, kind: str | None = None, streaming: bool = False, known: bool = True,
         decade: int | None = None, country: str | None = None) -> pd.DataFrame:
    """The k best titles for a description, with their score. kind: 'Movie' or 'TV Show'; streaming: only titles of the
    app's catalogue; known: lean a little toward well-known titles; decade: lean toward titles of that one, like 1990;
    country: lean toward titles made there, one of country_menu()."""
    titles, vectors = _index()
    if not text.strip():
        return titles.iloc[:0]
    score = vectors @ encode([ASK + text.strip()])[0] + KEYWORD_W * _keywords()(text)
    try:
        score -= HUB_W * _hubs()
    except FileNotFoundError:  # data from before this step
        pass
    if known:
        score += KNOWN_W * titles.known.to_numpy(np.float32)
    if decade:
        score[(titles.year // 10 * 10 != decade).fillna(True).to_numpy(bool)] -= DECADE_W
    if country:
        score[_countries()[country]] -= COUNTRY_W
    if kind:
        score[(titles.type != kind).to_numpy()] = -np.inf
    if streaming:
        score[titles.id.isna().to_numpy()] = -np.inf
    k = min(k, len(score))
    best = np.flatnonzero(score >= np.partition(score, -k)[-k])  # sorting only these saves 25 ms
    best = best[np.argsort(-score[best], kind='stable')][:k]
    best = best[np.isfinite(score[best])]
    return titles.iloc[best].assign(score=score[best])
