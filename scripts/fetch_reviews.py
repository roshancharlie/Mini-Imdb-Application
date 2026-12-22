"""Build data/reviews.parquet (imdb_id, text, gold_label, split) from Stanford's Large Movie Review Dataset.

    python -m scripts.fetch_reviews

Research-use data: downloaded to data/raw/ and never committed. Rows with split == 'test' are the sentiment
evaluation set; they may be shown in the app but must never be used for training or distillation.
"""
import re
import tarfile

import pandas as pd
import requests

from mini_imdb.data.catalog import ROOT

URL = 'https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz'
TAR = ROOT / 'data' / 'raw' / 'aclimdb' / 'aclImdb_v1.tar.gz'
OUT = ROOT / 'data' / 'reviews.parquet'


def download():
    if TAR.exists():
        return
    TAR.parent.mkdir(parents=True, exist_ok=True)
    part = TAR.with_suffix('.part')
    with requests.get(URL, stream=True, timeout=60, headers={'User-Agent': 'mini-imdb/2.0 (portfolio project)'}) as r:
        r.raise_for_status()
        with open(part, 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    part.replace(TAR)


def parse(tar_path) -> pd.DataFrame:
    """Read members in place (nothing is extracted). Review file '<n>_<stars>.txt' belongs to line n of urls_<kind>.txt."""
    urls, rows = {}, []
    with tarfile.open(tar_path, 'r:gz') as tar:
        for m in tar:
            u = re.fullmatch(r'aclImdb/(train|test)/urls_(pos|neg|unsup)\.txt', m.name)
            t = re.fullmatch(r'aclImdb/(train|test)/(pos|neg|unsup)/(\d+)_\d+\.txt', m.name)
            if u:
                lines = tar.extractfile(m).read().decode().splitlines()
                urls[u[1], u[2]] = [re.search(r'tt\d+', line)[0] for line in lines]
            elif t:
                text = tar.extractfile(m).read().decode('utf-8').replace('<br />', ' ')
                rows.append((t[1], t[2], int(t[3]), text))
    out = pd.DataFrame([(urls[s, k][n], text, {'pos': 'Positive', 'neg': 'Negative'}.get(k),
                         'unsup' if k == 'unsup' else s) for s, k, n, text in rows],
                       columns=['imdb_id', 'text', 'gold_label', 'split'])
    # shuffled once so that the first n reviews of a title are a mix of positive and negative
    return out.drop_duplicates(['imdb_id', 'text']).sample(frac=1, random_state=0).reset_index(drop=True)


def main():
    download()
    df = parse(TAR)
    df.to_parquet(OUT, index=False)
    print(f'{len(df)} reviews, {df.imdb_id.nunique()} titles -> {OUT}')
    ratings = ROOT / 'data' / 'ratings.parquet'
    if ratings.exists():
        ids = pd.read_parquet(ratings).imdb_id
        print(f'catalogue titles with >= 1 offline review: {ids.isin(set(df.imdb_id)).sum()} of {ids.notna().sum()} with an imdb_id')


if __name__ == '__main__':
    main()
