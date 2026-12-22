"""Build data/index/: word-count vectors, bge-small embeddings and the row ids they belong to.

Usage: python scripts/build_index.py        (torch is needed here only, never by the app)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mini_imdb.data.catalog import ROOT, load_catalog  # noqa: E402

MODEL = 'BAAI/bge-small-en-v1.5'
# Field weights chosen on the tuning half of eval/eval_recommender.py; 0 drops a field.
WEIGHTS = {'description': 1, 'genres': 1, 'type': 1, 'year': 0, 'age_rating': 1, 'country': 1, 'cast': 2,
           'directors': 3, 'title': 0}
CAST_TOP = 3
PAGES = ROOT / 'data' / 'wiki_pages.parquet'  # from the Wikipedia scraper (CC BY-SA); optional


def _names(names, top=None) -> str:
    """'Tom Hanks' -> 'tomhanks', so a shared first name is not a match. Digit-only entries are data errors."""
    return ' '.join(re.sub(r'\W+', '', n) for n in names[:top] if not n.isdigit())


def fields(cat, cast_top=CAST_TOP) -> dict[str, list[str]]:
    return {'description': cat.description.tolist(),
            'genres': [' '.join(g) for g in cat.genres_raw],
            'type': cat.type.tolist(),
            'year': cat.year.astype(str).tolist(),
            'age_rating': cat.age_rating.tolist(),
            'country': [_names(c, 1) for c in cat.countries],
            'cast': [_names(c, cast_top) for c in cat.cast],
            'directors': [_names(d) for d in cat.directors],
            'title': cat.title.tolist()}


def count_matrix(cat, weights=WEIGHTS, cast_top=CAST_TOP) -> csr_matrix:
    """rows = catalogue rows; each cell is the field-weighted number of times a word occurs."""
    text = {f: v for f, v in fields(cat, cast_top).items() if weights.get(f)}
    vec = CountVectorizer(stop_words='english').fit(t for v in text.values() for t in v)
    return sum(weights[f] * vec.transform(v) for f, v in text.items()).tocsr().astype(np.float32)


def plots(pages=PAGES) -> dict[str, str]:
    """catalogue id -> English Wikipedia plot; {} without the pages file."""
    try:
        p = pd.read_parquet(pages, columns=['id', 'lang', 'plot_text'])
    except (OSError, ValueError):
        return {}
    p = p[(p.lang == 'en') & (p.plot_text.str.len() > 0)].drop_duplicates('id')
    return dict(zip(p.id, p.plot_text))


def embed(cat, with_title=True, plot=None) -> np.ndarray:
    """The plot is appended to the description (+0.034 held-out nDCG@10, research/results_niches.md)."""
    from sentence_transformers import SentenceTransformer
    plot = plot or {}
    texts = [(f"{t}. " * with_title + f"{', '.join(g)}. {d} {plot.get(i, '')}").strip()
             for i, t, g, d in zip(cat.id, cat.title, cat.genres_raw, cat.description)]
    model = SentenceTransformer(MODEL, device='cpu')
    return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)


def main(out: Path = ROOT / 'data' / 'index'):
    cat = load_catalog()
    out.mkdir(parents=True, exist_ok=True)
    save_npz(out / 'counts.npz', count_matrix(cat))
    found = plots()
    print(f'{sum(i in found for i in cat.id)} of {len(cat)} titles have an English Wikipedia plot')
    np.save(out / 'bge.npy', embed(cat, plot=found).astype(np.float16))
    (out / 'ids.json').write_text(json.dumps(cat.id.tolist()))
    print(f'indexed {len(cat)} titles into {out}')


if __name__ == '__main__':
    main()
