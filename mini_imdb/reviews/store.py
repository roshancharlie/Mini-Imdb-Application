"""Offline reviews by IMDb id, from data/reviews.parquet (scripts/fetch_reviews.py)."""
from functools import lru_cache

import pandas as pd

from mini_imdb.data.catalog import ROOT

PATH = ROOT / 'data' / 'reviews.parquet'


@lru_cache(maxsize=1)
def _by_title(path):
    df = pd.read_parquet(path, columns=['imdb_id', 'text'])
    return df['text'], df.groupby('imdb_id').indices


def reviews_for(imdb_id: str, n: int = 20) -> list[str]:
    if not PATH.exists():
        return []
    texts, rows = _by_title(PATH)
    return texts.iloc[rows.get(imdb_id, [])[:n]].tolist()
