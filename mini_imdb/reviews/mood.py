"""How light, tense, dark and uplifting each title is (0..1): half genre, half description similarity.

    python -m mini_imdb.reviews.mood      # builds data/models/mood.parquet; torch is needed here only

Without that file the scores come from genres alone.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from mini_imdb.data.catalog import ROOT, load_catalog

PATH = ROOT / 'data' / 'models' / 'mood.parquet'
GENRES = {
    'light': {'comedy', 'kids', 'parody', 'romantic comedy', 'stand-up comedy & talk shows'},
    'tense': {'thriller', 'horror'},
    'dark': {'horror', 'crime'},
    'uplifting': {'faith & spirituality', 'sports', 'family'},
}
# On descriptions alone these beat a keyword lexicon at recovering the genres above (AUC 0.57-0.79 vs 0.49-0.66)
PROTOTYPES = {
    'light': ['A funny, light-hearted comedy full of jokes and silly mishaps.',
              'A cheerful, easygoing story that is pure fun.'],
    'tense': ['A suspenseful thriller where danger closes in and every second counts.',
              'A terrifying fight for survival against a killer.'],
    'dark': ['A grim, disturbing story of murder, violence and despair.',
             'A bleak tale of crime, abuse, death and evil.'],
    'uplifting': ['An inspiring story of hope, triumph and chasing a dream against the odds.',
                  'A heartwarming story of friendship, family and kindness.'],
}


def build():
    from sentence_transformers import SentenceTransformer
    cat = load_catalog()
    model = SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')
    desc = model.encode(cat.description.tolist(), batch_size=64, normalize_embeddings=True)
    out = pd.DataFrame({'id': cat.id})
    for mood, texts in PROTOTYPES.items():
        sims = (desc @ model.encode(texts, normalize_embeddings=True).T).max(1)
        out[mood] = pd.Series(sims).rank(pct=True).astype(np.float32)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PATH, index=False)


@lru_cache(maxsize=1)
def _similarity(path):
    return pd.read_parquet(path).set_index('id')


def mood_scores(cat: pd.DataFrame | None = None) -> pd.DataFrame:
    """Columns id, light, tense, dark, uplifting; one row per row of cat, in its order."""
    cat = load_catalog() if cat is None else cat
    genres = cat.genres.map(set)
    out = pd.DataFrame({'id': cat.id.to_numpy()})
    for mood, wanted in GENRES.items():
        out[mood] = genres.map(lambda g: float(bool(g & wanted))).to_numpy()
    if PATH.exists():
        sims = _similarity(PATH).reindex(out.id).fillna(0)
        for mood in GENRES:
            out[mood] = (out[mood] + sims[mood].to_numpy()) / 2
    return out


if __name__ == '__main__':
    build()
