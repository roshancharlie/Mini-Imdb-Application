import numpy as np
import pandas as pd
import pytest

from mini_imdb.search import describe, keywords
from mini_imdb.ui import describe as tab
from mini_imdb.ui.common import catalog
from scripts.download_describe import country_table


@pytest.fixture
def small(monkeypatch):
    titles = pd.DataFrame({'title': ['Robo', 'Goal', 'Robo Show'], 'year': pd.array([2001, None, 2005], 'Int64'), 'type': ['Movie', 'Movie', 'TV Show'],
                           'genres': [['drama film'], ['sports film'], []], 'summary': ['A robot.', None, 'Robots.'],
                           'wikipedia_url': ['https://en.wikipedia.org/wiki/Robo', None, 'u'], 'id': [None, catalog().index[0], None], 'known': [0, 0, 5]})
    monkeypatch.setattr(describe, '_index', lambda: (titles, np.array([[1, 0], [0, 1], [.9, 0]], np.float32)))
    monkeypatch.setattr(describe, 'encode', lambda texts: np.array([[1, .1]], np.float32))
    monkeypatch.setattr(describe, '_keywords', lambda: lambda text: np.array([0, 0, 0], np.float32))
    monkeypatch.setattr(describe, '_hubs', lambda: 0)


def test_find_ranks_and_filters(small):
    assert describe.find('a robot', known=False).title.tolist() == ['Robo', 'Robo Show', 'Goal']
    assert describe.find('a robot').title.tolist() == ['Robo Show', 'Robo', 'Goal']  # the well-known one, when close
    assert describe.find('a robot', kind='TV Show').title.tolist() == ['Robo Show']
    assert describe.find('a robot', streaming=True).title.tolist() == ['Goal']
    assert describe.find('  ').empty


def test_a_title_that_matches_everything_is_turned_down(small, monkeypatch, tmp_path):
    np.save(tmp_path / 'vectors.npy', np.array([[.9, .9], [1, 0], [0, 1]], np.float32))  # the first is close to both
    monkeypatch.setattr(describe, 'FOLDER', tmp_path)
    monkeypatch.setattr(describe, 'encode', lambda texts: np.eye(2, dtype=np.float32))
    describe.build_hubs(['a', 'b'])
    hubs = np.load(tmp_path / 'hubs.npy')
    assert np.allclose(hubs, [.9, .5, .5])
    monkeypatch.setattr(describe, 'encode', lambda texts: np.array([[1, .1]], np.float32))
    monkeypatch.setattr(describe, '_hubs', lambda: hubs)
    assert describe.find('a robot', known=False).title.tolist() == ['Robo Show', 'Robo', 'Goal']


def test_a_decade_leans_but_never_hides(small, monkeypatch):
    monkeypatch.setattr(describe, 'DECADE_W', 0.2)  # the vectors are 0.1 apart
    assert describe.find('a robot', known=False, decade=2000).title.tolist() == ['Robo', 'Robo Show', 'Goal']  # Goal has no year
    titles, vectors = describe._index()
    monkeypatch.setattr(describe, '_index', lambda: (titles.assign(year=pd.array([1999, None, 2005], 'Int64')), vectors))
    assert describe.find('a robot', known=False, decade=2000).title.tolist() == ['Robo Show', 'Robo', 'Goal']
    assert '**1. Robo Show**' in tab.describe_md('a robot', 'All', False, False, '2000s')
    assert '**1. Robo**' in tab.describe_md('a robot', 'All', False, False, 'Any')


def test_a_shared_imdb_id_links_a_title_listed_under_another_name(tmp_path):
    a, b = describe.load_catalog().id[:2]
    paths = [tmp_path / f'{n}.parquet' for n in ('wikidata', 'imdb', 'ratings')]
    pd.DataFrame({'wikidata_id': ['Q1', 'Q2', 'Q3'], 'imdb_id': ['tt1', 'tt2', 'tt3']}).to_parquet(paths[1])
    pd.DataFrame({'id': [a, b], 'imdb_id': ['tt1', 'tt2']}).to_parquet(paths[2])
    titles = pd.DataFrame({'wikidata_id': ['Q1', 'Q2', 'Q3', 'Q4'], 'streaming_id': [None, None, None, b]})
    ids = describe.catalogue_ids(titles, *paths)
    assert ids.tolist()[::3] == [a, b] and ids[1:3].isna().all()  # Q2's listing already belongs to Q4


def test_a_country_leans_but_never_hides(small, monkeypatch, tmp_path):
    titles, vectors = describe._index()
    monkeypatch.setattr(describe, '_index', lambda: (titles.assign(wikidata_id=['Q1', 'Q2', 'Q3']), vectors))
    monkeypatch.setattr(describe, 'FOLDER', tmp_path)
    assert describe.country_menu() == []
    made = pd.DataFrame({'wikidata_id': ['Q1', 'Q9', 'Q9', 'Q8'], 'countries': [['West Germany'], ['India', 'Peru'], ['India'], ['India']]})
    country_table(made, menu=2).to_parquet(tmp_path / 'countries.parquet')
    assert describe.country_menu() == ['India', 'Germany']  # Peru is too rare
    monkeypatch.setattr(describe, 'COUNTRY_W', 0.2)  # the vectors are 0.1 apart
    describe._countries.cache_clear()
    for country, first in (('India', 'Robo Show'), ('Germany', 'Robo')):  # nobody knows where Robo Show was made
        assert describe.find('a robot', known=False, country=country).title.tolist()[0] == first
    assert '**1. Robo Show**' in tab.describe_md('a robot', 'All', False, False, country='India')
    describe._countries.cache_clear()


def test_keywords_lift_the_title_that_uses_the_word(small, monkeypatch, tmp_path):
    keywords.build(pd.Series(['a robot in Galway', 'a robot and a robot', 'a robot visits Galway and the long road home', 'the road']), tmp_path / 'k.npz')
    score = keywords.load(tmp_path / 'k.npz')
    first, robot_only, longer, neither = score('the robot of GALWAY')
    assert first == 1 and first > longer > robot_only > neither == 0  # the rare word counts most, a short text more than a long one
    assert not score('the of unheardof').any()
    monkeypatch.setattr(describe, '_keywords', lambda: lambda text: np.array([0, 0, 1], np.float32))
    monkeypatch.setattr(describe, 'KEYWORD_W', 0.2)  # the vectors are 0.1 apart
    assert describe.find('a robot', known=False).title.tolist() == ['Robo Show', 'Robo', 'Goal']  # Robo is first without it


def test_keywords_read_the_plot(monkeypatch, tmp_path):
    monkeypatch.setattr(describe, 'FOLDER', tmp_path)
    pd.DataFrame({'wikidata_id': ['Q1', 'Q2', 'Q3'], 'title': ['Robo', 'Goal', 'Home'], 'genres': [['drama'], [], ['drama']],
                  'summary': ['A robot.', None, None]}).to_parquet(tmp_path / 'titles.parquet')
    describe.build_keywords(pd.Series({'Q2': 'A goalkeeper moves to Galway.', 'Q3': 'A goalkeeper retires.', 'Q9': 'Galway'}))
    score = keywords.load(tmp_path / 'plot_keywords.npz')('the goalkeeper')
    assert score[0] == 0 and score[1:].all()  # found by words that only the plot has


def test_tab_text(small, monkeypatch):
    md = tab.describe_md('a robot', 'All', False)
    assert '**2. Robo** (2001)' in md and '[Wikipedia](https://en.wikipedia.org/wiki/Robo)' in md
    assert '**3. Goal** · Movie' in md and 'sports film' in md  # no year and no summary
    assert '**3. ' not in tab.describe_md('a robot', 'All', False, k=2)
    describe._index()[0].loc[0, 'summary'] = 'A robot.\n\nIt cooks.'
    assert 'A robot. It cooks.' in tab.describe_md('a robot', 'All', False)  # a blank line would split the card
    assert tab.describe_md('', 'All', False).startswith('_Describe')

    def missing():
        raise FileNotFoundError
    monkeypatch.setattr(describe, '_index', missing)
    assert 'scripts/download_describe.py' in tab.describe_md('a robot', 'All', False)


def test_hint_only_when_nothing_stands_out(small, monkeypatch):
    titles = describe._index()[0].iloc[[0] * 10]
    vectors = np.tile(np.array([1, 0], np.float32), (10, 1))
    monkeypatch.setattr(describe, '_index', lambda: (titles, vectors))
    monkeypatch.setattr(describe, '_keywords', lambda: lambda text: 0)
    md = tab.describe_md('a robot', 'All', False)
    assert md.startswith('_Several titles could fit') and 'Released around' in md and '**10. Robo**' in md
    assert 'Released around' not in tab.describe_md('a robot', 'All', False, decade='2000s')
    vectors[1:] = 0  # one clear winner
    assert tab.describe_md('a robot', 'All', False).startswith('**1.')


def test_catalogue_ids(tmp_path):
    a, b = catalog().index[:2]
    titles = pd.DataFrame({'wikidata_id': ['Q1', 'Q2', 'Q3', 'Q4'], 'streaming_id': [a, None, None, 'gone']})
    pd.DataFrame({'id': [b], 'wikidata_id': ['Q2']}).to_parquet(tmp_path / 'w.parquet')
    assert describe.catalogue_ids(titles, tmp_path / 'w.parquet').fillna('').tolist() == [a, b, '', '']
    assert describe.catalogue_ids(titles, tmp_path / 'none.parquet').fillna('').tolist() == [a, '', '', '']


def test_a_cut_off_download_shows_the_command(small, monkeypatch, tmp_path):
    monkeypatch.undo()
    pd.DataFrame({'title': ['A'], 'type': ['Movie'], 'streaming_id': [None], 'wikidata_id': ['Q1'], 'known': [0.0]}).to_parquet(tmp_path / 'titles.parquet')
    np.save(tmp_path / 'vectors.npy', np.ones((1, 384), np.float16))
    monkeypatch.setattr(describe, 'FOLDER', tmp_path)
    describe._index.cache_clear()
    describe._model.cache_clear()
    assert 'scripts/download_describe.py' in tab.describe_md('a robot', 'All', False)
    describe._index.cache_clear()


@pytest.mark.skipif(not (describe.FOLDER / 'titles.parquet').exists(), reason='run python scripts/download_describe.py')
def test_real_search():
    assert 'Ratatouille' in describe.find('a rat who can cook helps a kitchen boy in Paris').title.tolist()
