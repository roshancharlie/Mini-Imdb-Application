"""Keyword search (BM25): which titles use the words of a query, rare words counting most."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from mini_imdb.config import BM25_B as _B, BM25_K1 as _K1


def build(texts: pd.Series, path: Path) -> None:
    """Save every word's weight in every text; words found in only one text are left out."""
    counter = CountVectorizer(stop_words='english', min_df=2, dtype=np.float32)
    counts = counter.fit_transform(texts).tocsc()
    length = np.asarray(counts.sum(1)).ravel()
    n_texts = np.diff(counts.indptr)
    rarity = np.log(1 + (len(texts) - n_texts + 0.5) / (n_texts + 0.5))
    longer = _K1 * (1 - _B + _B * length / length.mean())
    weight = counts.data * (_K1 + 1) / (counts.data + longer[counts.indices]) * np.repeat(rarity, n_texts)
    part = path.with_name(path.name + '.part')  # an interrupted save must not look finished
    with open(part, 'wb') as f:
        np.savez_compressed(f, words=counter.get_feature_names_out().astype(str), weight=weight.astype(np.float32),
                            text=counts.indices, start=counts.indptr, n=len(texts))
    part.replace(path)


def load(path: Path):
    """A function that scores every text for a query, from 0 to 1 for the best one."""
    with np.load(path) as z:
        row = {w: i for i, w in enumerate(z['words'].tolist())}
        weights = csr_matrix((z['weight'], z['text'], z['start']), shape=(len(row), int(z['n'])))
    split = CountVectorizer(stop_words='english').build_analyzer()

    def score(query: str) -> np.ndarray:
        total = np.asarray(weights[[row[w] for w in set(split(query)) if w in row]].sum(0), np.float32).ravel()
        return total / (total.max() or 1)
    return score
