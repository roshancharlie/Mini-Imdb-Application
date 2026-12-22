"""Niches: small groups of titles that belong together, built by scripts/build_niches.py."""
from functools import lru_cache
from pathlib import Path

import pandas as pd

from mini_imdb.data.catalog import ROOT


@lru_cache(maxsize=1)
def load_niches(path: str | Path = ROOT / 'data' / 'niches.parquet') -> pd.DataFrame | None:
    """id-indexed niche_id (-1 = none), family_id, niche_name, confidence; None until the file has been built."""
    path = Path(path)
    return pd.read_parquet(path).set_index('id') if path.exists() else None
