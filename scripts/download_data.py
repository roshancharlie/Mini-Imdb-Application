"""Download the external data sources into data/raw/<source>/ (gitignored).

IMDb's datasets (https://developer.imdb.com/non-commercial-datasets/) are licensed for personal and
non-commercial use only: never commit them or redistribute them.
"""
import argparse
from pathlib import Path

import requests

RAW = Path(__file__).resolve().parents[1] / 'data' / 'raw'
HEADERS = {'User-Agent': 'mini-imdb/2.0 (portfolio project)'}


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_subparsers(required=True)
    sources.add_parser('imdb').set_defaults(run=imdb)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
