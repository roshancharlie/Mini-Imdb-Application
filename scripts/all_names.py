"""Build data/names.sqlite: the names of about 1.9 million IMDb films and shows, so that a search can tell a title the
app lacks from one that doesn't exist. IMDb data is for non-commercial use only; never commit it.

    python scripts/all_names.py        (after python scripts/download_data.py imdb and python -m mini_imdb.data.ratings)
"""
import csv
import gzip
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mini_imdb.config import ALL_NAMES, MAX_CHARS, RATINGS, RAW  # noqa: E402
from mini_imdb.data.ratings import TYPES  # noqa: E402
from mini_imdb.search.autocomplete import fold  # noqa: E402


def rows(basics, votes: dict, skip: set):
    """(name, title, year, type, votes) of each title outside skip, without episodes, games and adult titles."""
    for r in csv.DictReader(basics, delimiter='\t', quoting=csv.QUOTE_NONE):
        kind, seen = TYPES.get(r['titleType']), votes.get(r['tconst'], 0)
        known = seen or r['startYear'] != r'\N'  # neither votes nor a year: mostly abandoned projects
        if kind and known and r['isAdult'] == '0' and 'Adult' not in r['genres'] and r['tconst'] not in skip:
            year = int(r['startYear']) if r['startYear'] != r'\N' else None
            if name := fold(r['primaryTitle'])[:MAX_CHARS]:
                yield name, r['primaryTitle'], year, kind, seen


def build(path, found):
    """Of titles with the same name, the one with the most votes stays."""
    part = path.with_suffix('.part')
    part.unlink(missing_ok=True)
    with closing(sqlite3.connect(part)) as db, db:
        db.execute('pragma cache_size = -200000')  # 200 MB: names come unsorted, which crawls with the default 2 MB
        db.execute('create table titles (name text primary key, title text, year int, type text, votes int) without rowid')
        db.executemany('insert into titles values (?, ?, ?, ?, ?) on conflict (name) do update set title = excluded.title, '
                       'year = excluded.year, type = excluded.type, votes = excluded.votes '
                       'where excluded.votes > titles.votes', found)
    part.replace(path)


def main():
    votes = pd.read_csv(RAW / 'imdb' / 'title.ratings.tsv.gz', sep='\t').set_index('tconst').numVotes.to_dict()
    with gzip.open(RAW / 'imdb' / 'title.basics.tsv.gz', 'rt', encoding='utf8', newline='') as basics:
        build(ALL_NAMES, rows(basics, votes, set(pd.read_parquet(RATINGS).imdb_id)))
    print(f'saved {ALL_NAMES}')


if __name__ == '__main__':
    main()
