"""Niches: small groups of titles that belong together, built by scripts/build_niches.py."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from mini_imdb.data.catalog import ROOT

# Tuning-half pick. +0.002 held-out nDCG@10, but a near-identical rebuild gave +0.001 with a CI spanning 0, so the
# app does not use it (research/results_niches.md).
NICHE_BONUS = 0.02


@lru_cache(maxsize=1)
def load_niches(path: str | Path = ROOT / 'data' / 'niches.parquet') -> pd.DataFrame | None:
    """id-indexed niche_id (-1 = none), family_id, niche_name, confidence; None until the file has been built."""
    path = Path(path)
    return pd.read_parquet(path).set_index('id') if path.exists() else None


def niche_bonus(ids, rows, niches: pd.DataFrame | None = None, weight=NICHE_BONUS) -> np.ndarray:
    """Add to Recommender.scores(rows): `weight` where a title shares a query row's niche.

    ids: the catalogue ids, in row order. Zeros when the niches have not been built; -1 matches nothing.
    """
    niches = load_niches() if niches is None else niches
    if niches is None:
        return np.zeros((len(ids), len(rows)), np.float32)
    label = niches.niche_id.reindex(ids).fillna(-1).to_numpy()
    query = label[rows]
    return (weight * ((label[:, None] == query[None, :]) & (query >= 0))).astype(np.float32)
