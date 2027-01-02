import time

import numpy as np
import pandas as pd
import pytest

from mini_imdb.data.catalog import load_catalog
from mini_imdb.search import autocomplete
from mini_imdb.search.autocomplete import TitleIndex


@pytest.fixture(scope='module')
def index():
    return TitleIndex()


def titles(index, query, **kw):
    cat = load_catalog().set_index('id')
    return [cat.title[i] for i, _ in index.suggest(query, **kw)]


def test_exact_title_ranks_first(index):
    assert titles(index, 'Inception')[0] == 'Inception'
    assert index.suggest('Inception')[0][1].startswith('Inception (2010) · Movie · ')


@pytest.mark.parametrize('query, expected', [
    ('incpetion', 'Inception'),
    ('the irishmen', 'The Irishman'),
    ('pirates carribean black perl', 'Pirates of the Caribbean: The Curse of the Black Pearl'),
    ('social netwrok', 'The Social Network'),
    ('network social', 'The Social Network'),
    ('queens gambit', "The Queen's Gambit"),
    ('blackpanther', 'Black Panther'),
    ('walle', 'WALL-E'),
    ('pokemon journeys', 'Pokémon Journeys: The Series'),
])
def test_noisy_query_in_top_5(index, query, expected):
    assert expected in titles(index, query)[:5]


@pytest.mark.parametrize('query', ['stranger thi', 'strangre thi', 'strangert'])
def test_prefix(index, query):
    assert 'Stranger Things' in titles(index, query)[:5]


def test_types_and_limit(index):
    cat = load_catalog().set_index('id')
    found = index.suggest('love', limit=3, types=['TV Show'])
    assert len(found) == 3 and all(cat.type[i] == 'TV Show' for i, _ in found)
    assert index.suggest('love', types=[]) == []


@pytest.mark.parametrize('query', ['', '   ', '!!!', None, 'qqzzxxjjvv'])
def test_nothing_to_suggest(index, query):
    assert index.suggest(query) == []


def test_latency(index):
    queries = ['s', 'st', 'the', 'dark kn', 'intersteller', 'shawshank redemtion', 'x' * 200] * 5
    ms = []
    for q in queries:
        start = time.perf_counter()
        index.suggest(q)
        ms.append((time.perf_counter() - start) * 1000)
    assert np.percentile(ms, 95) < 50


def test_votes_break_ties(tmp_path, monkeypatch):
    cat = load_catalog()
    same = cat[cat.title == 'Loving'].sort_values('year')
    assert len(same) >= 2
    (tmp_path / 'data').mkdir()
    pd.DataFrame({'id': same.id, 'num_votes': range(1, 10 ** 6, 10 ** 6 // len(same))[:len(same)]}).to_parquet(
        tmp_path / 'data' / 'ratings.parquet')
    monkeypatch.setattr(autocomplete, 'ROOT', tmp_path)
    assert TitleIndex().suggest('loving')[0][0] == same.id.iloc[-1]


def test_first_letters_lean_on_votes(tmp_path, monkeypatch):
    cat = load_catalog()
    wanted = cat.id[cat.title == 'Inception'].iloc[0]
    (tmp_path / 'data').mkdir()
    pd.DataFrame({'id': cat.id, 'num_votes': np.where(cat.id == wanted, 10 ** 6, 10)}).to_parquet(
        tmp_path / 'data' / 'ratings.parquet')
    monkeypatch.setattr(autocomplete, 'ROOT', tmp_path)
    assert TitleIndex().suggest('i')[0][0] == wanted


def test_other_names(tmp_path, monkeypatch):
    cat = load_catalog()
    show = cat[cat.title == 'La casa de papel'].iloc[0]
    (tmp_path / 'data' / 'describe').mkdir(parents=True)
    pd.DataFrame({'title': ['Money Heist'], 'streaming_id': [show.id], 'wikidata_id': ['Q1']}).to_parquet(
        tmp_path / 'data' / 'describe' / 'titles.parquet')
    monkeypatch.setattr(autocomplete, 'ROOT', tmp_path)
    index = TitleIndex()
    for query in ('money heist', 'mony heist', 'money hei'):
        found_id, label = index.suggest(query)[0]
        assert found_id == show.id and label.startswith(f'La casa de papel ({show.year}) · Money Heist · TV Show')
    found = [i for i, _ in index.suggest('la casa de papel', limit=5)]
    assert found[0] == show.id and len(set(found)) == len(found) <= 5


def test_no_other_names_without_the_download(tmp_path, monkeypatch):
    monkeypatch.setattr(autocomplete, 'ROOT', tmp_path)
    index = TitleIndex()
    assert not index.other.any() and len(index.ids) == len(load_catalog())


@pytest.mark.parametrize('query, expected', [
    ('himym', 'How I Met Your Mother'),
    ('ZNMD', 'Zindagi Na Milegi Dobara'),
    ('ddlj', 'Dilwale Dulhania Le Jayenge'),
])
def test_initials(index, query, expected):
    assert titles(index, query)[0] == expected


def test_initials_skip_the_and_the_subtitle(index):
    assert titles(index, 'tlotr')[0].startswith('The Lord of the Rings')
    assert any(t.startswith('The Lord of the Rings') for t in titles(index, 'lotr')[:3])


def test_initials_leave_words_alone(index):
    assert not {'war', 'her', 'the', 'red'} & index.initials.keys()
    assert 'How I Met Your Mother' not in titles(index, 'himym', types=['Movie'])
