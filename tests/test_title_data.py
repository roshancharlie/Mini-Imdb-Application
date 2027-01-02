"""The published tables, turned into the files the recommender and the cast lists read."""
import numpy as np
import pandas as pd

from mini_imdb.data.catalog import load_catalog
from mini_imdb.recommend.similar import original_languages, series_ids
from scripts import build_index
from scripts.download_describe import title_data

CAT = load_catalog().head(3)


def test_title_data_reaches_every_reader(tmp_path):
    a, b, c = CAT.id
    titles = pd.DataFrame({'id': [a, b, 'gone'], 'wikidata_id': ['Q1', None, 'Q9'], 'match_method': ['exact', None, 'exact'],
                           'original_language': [['Hindi'], None, None], 'wikipedia_title': ['A', None, None],
                           'plot_text': ['A story.', None, 'x'], 'wiki_categories': [['Films about time travel'], None, None]})
    vectors = pd.DataFrame({'id': [a, b], 'embedding': [np.ones(384, np.float32), np.zeros(384, np.float32)]})
    expanded = pd.DataFrame({'wikidata_id': ['Q1', 'Q3', None], 'series_id': ['Q7', 'Q7', 'Q8'],
                             'enwiki_title': ['A', 'C', None], 'languages': [['Hindi'], ['French'], None]})
    paths = {}
    for name, table in title_data(titles, vectors, expanded, pd.Series({c: 'Q3'})).items():
        table.to_parquet(paths.setdefault(name, tmp_path / f'{name}.parquet'))

    assert original_languages(CAT, paths['wikidata'])[::2] == ['Hindi', 'French']
    assert series_ids(CAT, paths['wikidata'], paths['title_extras']) == ['Q7', None, 'Q7']
    assert build_index.plots(paths['wiki_pages']) == {a: 'A story.'}
    assert build_index.topic_texts(CAT, paths['wiki_pages']) == ['Films about time travel', '', '']
    assert set(build_index.ready_vectors(paths['wiki_pages'])) == {a, b}


def test_a_scraped_pages_file_has_no_ready_vectors(tmp_path):
    pd.DataFrame({'id': ['a'], 'plot_text': ['x']}).to_parquet(tmp_path / 'p.parquet')
    assert build_index.ready_vectors(tmp_path / 'p.parquet') == build_index.ready_vectors(tmp_path / 'none') == {}
