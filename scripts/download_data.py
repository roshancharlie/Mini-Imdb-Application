"""Download the external data sources into data/raw/<source>/ (gitignored).

IMDb's datasets (https://developer.imdb.com/non-commercial-datasets/) are licensed for personal and
non-commercial use only, and MovieLens for research: never commit or redistribute either.
"""
import argparse
import zipfile
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mini_imdb.config import RAW, USER_AGENT  # noqa: E402

HEADERS = {'User-Agent': USER_AGENT}


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f'skip {dest} (exists)')
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')  # a truncated download must not count as "exists"
    with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(part, 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    part.replace(dest)
    print(f'saved {dest}')


def imdb(_args) -> None:
    for name in ('title.basics.tsv.gz', 'title.ratings.tsv.gz'):
        fetch(f'https://datasets.imdbws.com/{name}', RAW / 'imdb' / name)


def movielens(_args) -> None:
    """MovieLens 32M (local evaluation only, never commit): extracted to data/raw/movielens/ml-32m/."""
    zip_path = RAW / 'movielens' / 'ml-32m.zip'
    fetch('https://files.grouplens.org/datasets/movielens/ml-32m.zip', zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(zip_path.parent)
    print(f'extracted to {zip_path.parent / "ml-32m"}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_subparsers(required=True)
    sources.add_parser('imdb').set_defaults(run=imdb)
    sources.add_parser('movielens').set_defaults(run=movielens)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
