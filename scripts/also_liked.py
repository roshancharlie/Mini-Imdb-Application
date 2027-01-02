"""Build data/also_liked.npz: which catalogue films the same people like, from 11,348 chats about films.

    python scripts/also_liked.py

ReDial (Li et al., 2018; CC BY 4.0): https://huggingface.co/datasets/community-datasets/re_dial, a 7 MB download.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mini_imdb.config import ALSO_LIKED, NEXT_STEP, REDIAL, REDIAL_REVISION, SHRINK  # noqa: E402
from mini_imdb.data.catalog import load_catalog, norm_title  # noqa: E402


def likes(chats) -> pd.DataFrame:
    """(chat, film) for every film the person asking for advice said they liked. Their own answer beats the other's."""
    rows = []
    for n, (theirs, own) in enumerate(zip(chats.respondentQuestions, chats.initiatorQuestions)):
        liked = {a['movieId']: a['liked'] for a in [*theirs, *own]}
        rows += [(n, film) for film, answer in liked.items() if answer == 1]
    return pd.DataFrame(rows, columns=['chat', 'film'])


def in_catalogue(chats) -> dict[str, str]:
    """ReDial film id -> catalogue id, matched by name and year ('Inception (2010)')."""
    ids = load_catalog().drop_duplicates('key').set_index('key').id
    names = {m['movieId']: m['movieName'] for chat in chats.movieMentions for m in chat if m['movieName']}
    found = pd.Series(names).str.extract(r'^(?P<title>.*?)\s*\((?P<year>\d{4})\)\s*$').dropna()
    return (found.title.map(norm_title) + '|' + found.year + '|Movie').map(ids).dropna().to_dict()


def scores(liked, catalogue_id) -> pd.DataFrame:
    """[film, liked film], by catalogue id: how much more people who like the second like the first than they like most
    films. Counts films liked in the same chats, and films each liked along with a third one."""
    chat, (film, ids) = pd.factorize(liked.chat)[0], pd.factorize(liked.film)
    fans = np.bincount(film)
    x = csr_matrix((np.ones(len(liked)), (chat, film)))
    x = diags(1 / np.sqrt(np.maximum(np.bincount(chat) - 1, 1))) @ x  # a long list says less about each pair
    both = (x.T @ x).tocoo()
    score = both.data / (np.sqrt(fans[both.row] * fans[both.col]) + SHRINK)
    links = csr_matrix((score * (both.row != both.col), (both.row, both.col)), shape=both.shape)
    best = links.max(axis=0).toarray()
    links = links / np.median(best[best > 0])  # 1 is the closest film of a typical one
    links = links + NEXT_STEP * links @ links

    row, films = pd.factorize(pd.Series(ids).map(catalogue_id))
    at = np.flatnonzero(row >= 0)
    into = csr_matrix((np.ones(len(at)), (row[at], at)), shape=(len(films), len(ids)))  # some films have two ReDial ids
    near = (into @ links @ into.T).toarray()
    np.fill_diagonal(near, 0)
    linked = near.any(axis=1)
    films, near = films[linked], near[np.ix_(linked, linked)]
    near = np.minimum(near / np.median(near.max(axis=0)), 2)
    near -= near.mean(axis=1, keepdims=True)  # a famous film is liked along with everything
    np.fill_diagonal(near, 0)
    return pd.DataFrame(np.minimum(near / np.median(near.max(axis=0)), 2), films, films)


def main():
    from huggingface_hub import hf_hub_download
    chats = pd.concat([pd.read_parquet(hf_hub_download(
        REDIAL, f'data/{part}-00000-of-00001.parquet', repo_type='dataset', revision=REDIAL_REVISION))
        for part in ('train', 'test')], ignore_index=True)
    table = scores(likes(chats), in_catalogue(chats))
    part = ALSO_LIKED.with_suffix('.part.npz')
    np.savez_compressed(part, films=table.index.to_numpy(str), score=table.to_numpy(np.float32))
    part.replace(ALSO_LIKED)
    print(f'saved {ALSO_LIKED}: {len(table)} films with others the same people like')


if __name__ == '__main__':
    main()
