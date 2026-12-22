"""Does the Wikipedia plot in the embedded text help? Needs the wiki scraper's pages file (CC BY-SA, not committed).

Titles with an English plot are re-embedded as "title. genres. description plot"; the rest keep their vector.
Usage: python research/niches_plot.py --movielens <ml-32m dir> --pages <wiki_pages.parquet>   (needs torch)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from niches_abtt import compare
from niches_eval import Eval, ndcg, top_k
import build_index


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--movielens', type=Path, required=True)
    args.add_argument('--pages', type=Path, required=True)
    opts = args.parse_args()
    pages = pd.read_parquet(opts.pages)
    pages = pages[(pages.lang == 'en') & (pages.plot_text.str.len() > 0)].drop_duplicates('id')
    plots = dict(zip(pages.id, pages.plot_text))
    ev = Eval(opts.movielens)
    cat = ev.R.cat
    rows = [i for i, t in enumerate(cat.id) if t in plots]
    model = SentenceTransformer(build_index.MODEL, device='cpu')
    texts = [f"{cat.title.iat[i]}. {', '.join(cat.genres_raw.iat[i])}. {cat.description.iat[i]} {plots[cat.id.iat[i]]}"
             for i in rows]
    X = ev.R.emb.copy()
    X[rows] = model.encode(texts, batch_size=32, normalize_embeddings=True)     # cut at the model's 512 tokens
    print(f'English plots: {len(rows)} of {len(cat)} titles, {np.isin(ev.cand, rows).mean():.0%} of the evaluated '
          f'films.\n')
    control(ev, X, np.flatnonzero(np.isin(ev.cand, rows)))
    compare(ev, [('description only (shipped)', ev.R.emb.copy()), ('description + plot', X)])


def control(ev, X, has_plot):
    """Titles with a plot are the better known ones, which co-likes reward. Ranking only among films that all
    have one removes that shortcut; the long-tail share shows whether lists drift towards popular titles."""
    data, everyone = ev.data, np.arange(len(ev.cand))
    raw = ev.R.emb
    changed = ev.S + ev.R.emb_w * (X[ev.cand] @ X[ev.cand].T - raw[ev.cand] @ raw[ev.cand].T)
    print('| films ranked | queries | description only | with plot | paired diff, 95% CI | long tail: only -> plot |'
          '\n|---|---|---|---|---|---|')
    boot = np.random.default_rng(0)
    for label, films in [('all evaluated films', everyone), ('only films with a plot', has_plot)]:
        q = np.flatnonzero(np.isin(films, data.test))              # held-out queries, as positions in `films`
        truth = data.truth[np.ix_(films, films[q])]
        scores, tail = [], []
        for S in (ev.S, changed):
            M = np.array(S[np.ix_(films, films[q])], np.float32)
            M[q, np.arange(len(q))] = -np.inf
            top = top_k(M)
            scores.append(ndcg(top, truth))
            tail.append((data.votes[films][top] < 1000).mean())
        diff = scores[1] - scores[0]
        lo, hi = np.percentile(diff[boot.integers(0, len(q), (2000, len(q)))].mean(1), [2.5, 97.5])
        print(f'| {label} ({len(films)}) | {len(q)} | {scores[0].mean():.3f} | {scores[1].mean():.3f} | '
              f'{diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {tail[0]:.1%} -> {tail[1]:.1%} |', flush=True)
    print()


if __name__ == '__main__':
    main()
