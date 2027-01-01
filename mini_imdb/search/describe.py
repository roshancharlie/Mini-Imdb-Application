"""Find a film from a description: BGE vectors of 201,750 titles, searched without torch, plus a keyword search.

scripts/download_describe.py fills data/describe/. A title's vector is its story, plus a little of its Wikipedia topics, minus
a little of its name, so that "underdogs" does not only find films called Underdogs. On 1,500 platform descriptions the
right title came first for 33.7% and in the first ten for 52.3%; the story vector alone gave 29.3% and 47.7%.
The keyword search catches names and places that a vector blurs.
"""
import numpy as np
import pandas as pd

from mini_imdb.data.catalog import ROOT, load_catalog, once
from mini_imdb.search import keywords

FOLDER = ROOT / 'data' / 'describe'
ASK = 'Represent this sentence for searching relevant passages: '  # how BGE expects a query to start
TOPIC_W, TITLE_W = 0.1, 0.2
# per tenfold longer Wikipedia article. 11 of 15 everyday descriptions of famous films then find theirs in the first ten,
# not 6, for 0.7 points on the platform descriptions; 0.06 costs 6 points and buries little-known films
KNOWN_W = 0.03
KEYWORD_W = 0.1  # chosen on 1,000 platform descriptions; on 1,000 others, first place went from 32.8% to 35.3%
DECADE_W = 0.06  # lowers other decades but keeps them, as people misremember: hiding them loses the title when the decade is wrong
UNSURE_GAP = 0.04  # 1st to 10th score; below it, 19% of platform descriptions (whole or 10 words) hit the ten, else 53%
MAX_TOKENS = 512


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


def build_keywords() -> None:
    titles = pd.read_parquet(FOLDER / 'titles.parquet', columns=['title', 'genres', 'summary'])
    keywords.build(titles.title + '. ' + titles.genres.map(' '.join) + '. ' + titles.summary.fillna(''), FOLDER / 'keywords.npz')


@once
def _keywords():
    return keywords.load(FOLDER / 'keywords.npz')


def catalogue_ids(titles: pd.DataFrame, wikidata=ROOT / 'data' / 'wikidata.parquet') -> pd.Series:
    """The app's id of each title that streams. data/wikidata.parquet, if built, adds the Disney+ ones the download leaves out."""
    ids = titles.streaming_id
    if wikidata.exists():
        w = pd.read_parquet(wikidata, columns=['id', 'wikidata_id']).drop_duplicates('wikidata_id').set_index('wikidata_id').id
        ids = ids.fillna(titles.wikidata_id.map(w))
    return ids.where(ids.isin(load_catalog().id))


def find(text: str, k: int = 10, kind: str | None = None, streaming: bool = False, known: bool = True,
         decade: int | None = None) -> pd.DataFrame:
    """The k best titles for a description, with their score. kind: 'Movie' or 'TV Show'; streaming: only titles of the
    app's catalogue; known: lean a little toward well-known titles; decade: lean toward titles of that one, like 1990."""
    titles, vectors = _index()
    if not text.strip():
        return titles.iloc[:0]
    score = vectors @ encode([ASK + text.strip()])[0] + KEYWORD_W * _keywords()(text)
    if known:
        score += KNOWN_W * titles.known.to_numpy(np.float32)
    if decade:
        score[(titles.year // 10 * 10 != decade).fillna(True).to_numpy(bool)] -= DECADE_W
    if kind:
        score[(titles.type != kind).to_numpy()] = -np.inf
    if streaming:
        score[titles.id.isna().to_numpy()] = -np.inf
    best = np.argsort(-score, kind='stable')[:k]
    best = best[np.isfinite(score[best])]
    return titles.iloc[best].assign(score=score[best])
