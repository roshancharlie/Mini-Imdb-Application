"""Download the app's ready-made data (about 500 MB, once): all of data/describe/ for "Describe a film", and the plots,
themes, languages, series and Wikidata ids that scripts/build_index.py and the cast lists read. Ends with also_liked.py.

    python scripts/download_describe.py

Titles and vectors come from https://huggingface.co/datasets/roshanmlds/mini-imdb-streaming-titles (CC BY-SA 4.0), the model
from https://huggingface.co/BAAI/bge-small-en-v1.5 (MIT).
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mini_imdb.config import (DESCRIBE as FOLDER, HF_DATASET as DATASET, HF_MODEL as MODEL, TITLE_EXTRAS,  # noqa: E402
                              WIKI_PAGES, WIKIDATA)
from mini_imdb.data.catalog import load_catalog  # noqa: E402
from mini_imdb.search.describe import OTHER, build_hubs, build_keywords  # noqa: E402
from scripts import also_liked  # noqa: E402

FILES = [(MODEL, 'model', 'onnx/model.onnx'), (MODEL, 'model', 'tokenizer.json'),
         (DATASET, 'dataset', 'app/vectors.npy'), (DATASET, 'dataset', 'app/titles.parquet')]
EXPANDED = f'datasets/{DATASET}/expanded.parquet'


OLD_STATES = {'Soviet Union': 'Russia', 'Russian Empire': 'Russia', 'British Raj': 'India', 'Dominion of India': 'India',
              "People's Republic of China": 'China', 'mainland China': 'China', 'Republic of China': 'China',
              'Czechoslovakia': 'Czech Republic', 'West Germany': 'Germany', 'East Germany': 'Germany',
              'Nazi Germany': 'Germany', 'Weimar Republic': 'Germany', 'German Reich': 'Germany',
              "Polish People's Republic": 'Poland', 'Kingdom of Italy': 'Italy', 'Kingdom of Egypt': 'Egypt',
              'British Hong Kong': 'Hong Kong', 'Empire of Japan': 'Japan',
              'United Kingdom of Great Britain and Ireland': 'United Kingdom'}


def country_table(expanded, menu=30) -> pd.DataFrame:
    """(wikidata_id, country) rows, the most common countries first and the rest as OTHER."""
    c = expanded[['wikidata_id', 'countries']].explode('countries').dropna().rename(columns={'countries': 'country'})
    c['country'] = c.country.replace(OLD_STATES)
    top = c.country.value_counts().index[:menu]
    c['country'] = pd.Categorical(c.country.where(c.country.isin(top), OTHER), [*top, OTHER])
    return c.drop_duplicates().sort_values('country')


def title_data(titles, vectors, expanded, unlisted) -> dict[str, pd.DataFrame]:
    """The published tables as the files that the Wikidata and Wikipedia scripts take hours to make.
    unlisted: the Wikidata id of each catalogue id the dataset leaves out (Disney+)."""
    titles = titles[titles.id.isin(load_catalog().id)]
    more = expanded.dropna(subset=['wikidata_id']).drop_duplicates('wikidata_id')
    extra = unlisted.rename_axis('id').rename('wikidata_id').reset_index().merge(more, on='wikidata_id').rename(
        columns={'enwiki_title': 'wikipedia_title', 'languages': 'original_language'}).assign(match_method='title+year')
    columns = ['id', 'wikidata_id', 'match_method', 'original_language', 'wikipedia_title']
    pages = titles[['id', 'plot_text']].fillna({'plot_text': ''}).assign(
        lang='en', starring_links=None, categories=[[] if c is None else c for c in titles.wiki_categories])
    return {'wikidata': pd.concat([titles[columns], extra[columns]]).dropna(subset=['wikidata_id']),
            'wiki_pages': pages.merge(vectors.rename(columns={'embedding': 'vector'}), on='id', how='left'),
            'title_extras': more[['wikidata_id', 'series_id']].dropna()}


def download_title_data():
    from huggingface_hub import HfFileSystem, hf_hub_download
    from mini_imdb.search.missing import _ids
    from mini_imdb.search.describe import _index
    wanted = [WIKIDATA, WIKI_PAGES, TITLE_EXTRAS, FOLDER / 'countries.parquet', FOLDER / 'imdb.parquet']
    if all(p.exists() for p in wanted):
        return
    titles = pd.read_parquet(hf_hub_download(DATASET, 'titles.parquet', repo_type='dataset'), columns=[
        'id', 'wikidata_id', 'match_method', 'original_language', 'wikipedia_title', 'plot_text', 'wiki_categories'])
    vectors = pd.read_parquet(hf_hub_download(DATASET, 'embeddings.parquet', repo_type='dataset'))
    with HfFileSystem().open(EXPANDED) as f:  # a few MB of its 177
        expanded = pd.read_parquet(f, columns=['wikidata_id', 'series_id', 'enwiki_title', 'languages', 'countries',
                                              'imdb_id'])
    known = pd.Series(_index()[0].wikidata_id.to_numpy(), index=_ids().to_numpy())
    unlisted = known[known.index.notna() & ~known.index.isin(titles.id)].dropna()
    tables = title_data(titles, vectors, expanded, unlisted[~unlisted.index.duplicated()])
    imdb_ids = expanded[['wikidata_id', 'imdb_id']].dropna().drop_duplicates()
    for target, table in zip(wanted, [*tables.values(), country_table(expanded), imdb_ids]):
        if not target.exists():  # never replace what the longer scripts collected
            part = target.with_suffix('.part')
            table.to_parquet(part, index=False)
            part.replace(target)
            print(f'saved {target}')


def main():
    from huggingface_hub import HfFileSystem, hf_hub_download
    FOLDER.mkdir(parents=True, exist_ok=True)
    for repo, kind, name in FILES:
        target = FOLDER / Path(name).name
        part = target.with_name(target.name + '.part')  # an interrupted copy must not look finished
        shutil.copyfile(hf_hub_download(repo, name, repo_type=kind), part)
        part.replace(target)
        print(f'saved {target}')
    with HfFileSystem().open(EXPANDED) as f:  # 109 MB of its 177
        plots = pd.read_parquet(f, columns=['wikidata_id', 'plot_text'])
    build_keywords(plots.drop_duplicates('wikidata_id').set_index('wikidata_id').plot_text)
    print(f"saved {FOLDER / 'plot_keywords.npz'}")
    build_hubs(load_catalog().description.sample(1000, random_state=0).tolist())
    print(f"saved {FOLDER / 'hubs.npy'}")
    download_title_data()
    also_liked.main()


if __name__ == '__main__':
    main()
