"""The reviews columns, the filmography view and the tabs' handlers, with reviews, the model and data replaced."""
import sys
import types

import pandas as pd
import pytest

pytest.importorskip('gradio')
import app  # noqa: E402
import mini_imdb.data  # noqa: E402
from mini_imdb.reviews import sentiment  # noqa: E402
from mini_imdb.ui import reviews  # noqa: E402


@pytest.mark.parametrize('revs, first', [([], 'No reviews found'), (['A great film.'], 'sentiment model')])
def test_critics_scores_show_without_a_verdict(monkeypatch, revs, first):
    def no_model(*a, **kw):
        raise FileNotFoundError

    monkeypatch.setattr(reviews, 'title_reviews', lambda i: (revs, "**Critics' scores**"))
    monkeypatch.setattr(sentiment, 'split_reviews', no_model)
    left = reviews.review_columns('x')[0]
    assert first in left and left.endswith("**Critics' scores**")


def test_critics_scores_name_their_source(monkeypatch):
    page = {'scores': ['90% on Rotten Tomatoes'], 'url': 'https://en.wikipedia.org/wiki/X'}
    monkeypatch.setattr(reviews, 'wiki', lambda i: page)
    revs, note = reviews.title_reviews(app.catalog().index[0])
    assert revs == [] and '90% on Rotten Tomatoes' in note and page['url'] in note


def test_offline_is_not_reported_as_no_reviews(monkeypatch):
    monkeypatch.setattr(reviews, 'wiki', lambda i: {'offline': True})
    left, _ = reviews.review_columns(app.catalog().index[0])
    assert "can't be reached" in left and 'No reviews found' not in left


def films():
    return pd.DataFrame({
        'work_qid': ['Q1', 'Q2', 'Q3'], 'title': ['New', 'Show', 'Old'],
        'year': pd.array([2024, None, 1989], dtype='Int64'), 'type': ['Movie', 'TV Show', 'Movie'],
        'roles': ['director, actor', 'actor', 'actor'], 'industry': ['Bollywood (Hindi)', None, 'Bollywood (Hindi)'],
        'language': ['Hindi'] * 3, 'country': ['India'] * 3, 'catalogue_id': ['x', None, None],
        'platforms': [['Netflix', 'Prime Video'], [], []]})


@pytest.fixture
def people(monkeypatch):
    """A stand-in for mini_imdb.data.people, whether or not the real module exists."""
    fake = types.SimpleNamespace(
        credits=lambda i: [{'qid': 'Q7', 'name': 'Ann', 'role': 'director'},
                           {'qid': 'Q8', 'name': 'Bob', 'role': 'actor'},
                           {'qid': 'Q7', 'name': 'Ann', 'role': 'actor'}],
        search_people=lambda name, limit=10: [{'qid': 'Q7', 'name': 'Ann', 'description': 'director'},
                                              {'qid': 'Q9', 'name': 'Anna', 'description': ''}],
        filmography=lambda qid: films())
    monkeypatch.setitem(sys.modules, 'mini_imdb.data.people', fake)
    monkeypatch.setattr(mini_imdb.data, 'people', fake, raising=False)
    return fake


def test_credits_dropdown(people, tmp_path):
    assert app.credits_choices('t').choices == [('Ann · director, actor', 'Q7'), ('Bob · actor', 'Q8')]
    assert app.credits_choices(None).choices == []
    people.credits = lambda i: []
    people.MAPPING = tmp_path / 'wikidata.parquet'
    assert 'not built yet' in app.credits_choices('t').info
    people.MAPPING.touch()
    assert 'No cast or crew' in app.credits_choices('t').info


def test_filmography_summary_and_table(people):
    summary, table = app.film_view(films(), 'Ann')
    assert summary == '**Ann**: 3 films and series, 1989–2024 · Bollywood (Hindi) 2 · Other 1'
    assert list(table.columns) == app.FILM_COLUMNS
    assert list(table['Year']) == ['2024', '—', '1989']
    assert list(table['Where to watch']) == ['Netflix, Prime Video', '—', '—']


@pytest.mark.parametrize('filters, titles', [
    ({'industries': ['Other']}, ['Show']),
    ({'type_filter': 'Movie'}, ['New', 'Old']),
    ({'role': 'director'}, ['New']),
    ({'role': 'actor'}, ['New', 'Show', 'Old']),
    ({'streamable': True}, ['New']),
    ({'type_filter': 'TV Show', 'streamable': True}, []),
])
def test_filmography_filters(filters, titles):
    summary, table = app.film_view(films(), 'Ann', **filters)
    assert list(table['Title']) == titles
    assert ('Nothing matched' in summary) == (not titles)


def test_filmography_empty_states(people, monkeypatch):
    def message(qid):
        return app.load_films(qid, 'All', 'All', False)[3]

    assert message(None) == app.PICK_PERSON
    people.filmography = lambda qid: pd.DataFrame()
    assert 'No filmography found on Wikidata' in message('Q7')
    monkeypatch.setitem(sys.modules, 'mini_imdb.data.people', None)
    monkeypatch.delattr(mini_imdb.data, 'people', raising=False)
    assert message('Q7') == app.NO_PEOPLE
    assert app.credits_choices('t').info == app.NO_PEOPLE


def test_people_search_choices(people):
    def search(text):
        return app.suggest_people(types.SimpleNamespace(input_value=text))

    assert search('an').choices == [('Ann — director', 'Q7'), ('Anna', 'Q9')]
    assert app.PEOPLE_NAMES['Q9'] == 'Anna'
    people.search_people = lambda name, limit=10: pytest.fail('one letter is too short to search')
    search(' a ')


def test_unknown_industry_is_other():
    assert app.film_view(films().assign(industry=''), 'Ann')[0].endswith('Other 3')


def test_recommendation_pages(monkeypatch):
    from mini_imdb.ui import search
    ids = list(app.catalog().index[:40])
    calls = []

    class Fake:
        def similar(self, i, k, **kw):
            calls.append(k)
            order = ids[1:k + 1] if k == search.PAGE else ids[2:k + 2]  # the longer list ranks differently
            return [(x, 1.0, 'why') for x in order]

    search._ranking.cache_clear()
    monkeypatch.setattr(search, 'recommender', lambda: Fake())
    first, page, label = search.recs_page(ids[0], 0.05, 'All', [], 1)
    assert (page, label) == (1, 'Page 1 of 4') and first.startswith(f'**1. {app.catalog().loc[ids[1]].title}**')
    shown = []
    for n in range(1, 5):
        md = search.recs_page(ids[0], 0.05, 'All', [], n)[0]
        shown += [line for line in md.split('\n\n')]
    assert len(shown) == 39 and len(set(shown)) == 39  # 10 + 29 new, nothing repeated across pages
    assert search.recs_page(ids[0], 0.05, 'All', [], 9)[1:] == (4, 'Page 4 of 4')  # Next past the end stays put
    assert search.recs_page(ids[0], 0.05, 'All', [], 0)[1] == 1
    assert calls == [10, 100]  # ranked once, then pages come from the cache


@pytest.mark.parametrize('error', [RuntimeError('out of date'), FileNotFoundError()])
def test_missing_or_old_index_shows_the_command(monkeypatch, error):
    from mini_imdb.recommend.similar import Recommender
    from mini_imdb.ui import common, lists, search

    def load(*a):
        raise error

    monkeypatch.setattr(Recommender, 'load', load)
    common.recommender.cache_clear()
    search._ranking.cache_clear()
    i = app.catalog().index[0]
    assert search.recs_page(i, 0.05, 'All', [])[0] == common.NO_INDEX
    assert lists.best_watches_md([], [], False, 'All', [], None, False, i)[0] == common.NO_INDEX
    only_friend = (None, None, None, i)
    assert lists.best_watches_md([], [], False, 'All', [], None, False, *only_friend)[0] == common.NO_INDEX
    assert lists.playlist_md(5, 'any', [], None, False, i) == common.NO_INDEX


def test_nothing_picked_or_typed_still_shows_titles(monkeypatch):
    from mini_imdb.recommend import playlist
    from mini_imdb.ui import common, lists

    i, j = app.catalog().index[:2]
    monkeypatch.setattr(playlist, 'best_watches', lambda *a, **kw: [(i, 1.0, 'well known and highly rated')])
    monkeypatch.setattr(lists, 'recommender', lambda: None)
    monkeypatch.setattr('mini_imdb.recommend.similar._quality', lambda: 'built')
    md, liked_box, seen_box = lists.best_watches_md([], [], False, 'All', [], '', False)
    assert md.startswith('_Well-known') and app.catalog().title[i] in md and liked_box.visible and seen_box.visible
    assert not lists.best_watches_md([], [], False, 'All', [], '', False, j)[0].startswith('_Well-known')
    common.starters.cache_clear()
    for typed in ('', '  ', None):
        assert [v for _, v in common.suggest(types.SimpleNamespace(input_value=typed)).choices] == [i]
    common.starters.cache_clear()


def test_each_title_picker_fills_its_own_three_boxes():
    fills = [f for f in app.demo.fns.values() if f.name == 'starter_boxes']
    assert [len(f.outputs) for f in fills] == [3, 3, 3]  # yours, a friend's, the playlist's


def test_lists_say_when_ratings_are_missing(monkeypatch):
    from mini_imdb.ui import lists

    monkeypatch.setattr('mini_imdb.recommend.similar._quality', lambda: None)
    assert lists.NO_RATINGS in lists.ratings_note() and 'Hidden gems' in lists.ratings_note(hidden=True)


def test_ticked_titles_come_back_from_the_browser(monkeypatch):
    from mini_imdb.recommend import playlist
    from mini_imdb.ui import lists

    got = []
    monkeypatch.setattr(playlist, 'best_watches', lambda seeds, seen_ids, **kw: got.append((seeds, seen_ids)) or [])
    monkeypatch.setattr(lists, 'recommender', lambda: None)
    i, j, k = app.catalog().index[:3]
    for stored in (None, 'x', 5, {i: 1}, [1, None, ['x'], {}, 'nope']):
        _, *boxes = lists.best_watches_md(stored, stored, False, 'All', [], None, False, i)
        assert got.pop() == ([i], []) and all(box.choices == [] and not box.visible for box in boxes)
    _, liked, seen = lists.best_watches_md([j, 'nope', j], [k, i], False, 'All', [], None, False, i)
    assert got == [([i, k], [j])]  # a liked title counts as a pick, once
    assert liked.value == [k, i] and seen.value == [j] and [v for _, v in seen.choices] == [j] and seen.visible


def test_the_age_limit_and_english_only_reach_both_lists(monkeypatch):
    from mini_imdb.recommend import playlist
    from mini_imdb.ui import lists

    got = []
    for name in ('best_watches', 'weekend_playlist'):
        monkeypatch.setattr(playlist, name, lambda *a, age, english, **kw: got.append((age, english)) or [])
    monkeypatch.setattr(lists, 'recommender', lambda: None)
    i = app.catalog().index[0]
    lists.best_watches_md([], [], False, 'All', [], 'kids', True, i)
    lists.playlist_md(5, 'any', [], 'kids', True, i)
    assert got == [('kids', True)] * 2


def test_lists_share_one_loaded_recommender(monkeypatch):
    from mini_imdb.recommend import playlist
    from mini_imdb.recommend.similar import Recommender
    from mini_imdb.ui import common, lists

    loads, used = [], []
    monkeypatch.setattr(Recommender, 'load', lambda *a: loads.append(1) or 'rec')
    for name in ('best_watches', 'weekend_playlist'):
        monkeypatch.setattr(playlist, name, lambda *a, rec=None, **kw: used.append(rec) or [])
    common.recommender.cache_clear()
    i = app.catalog().index[0]
    lists.best_watches_md([], [], False, 'All', [], None, False, i)
    lists.playlist_md(5, 'any', [], None, False, i)
    common.recommender.cache_clear()
    assert used == ['rec', 'rec'] and loads == [1]


def test_one_failed_load_does_not_stop_the_warm_up(monkeypatch, capsys):
    from mini_imdb.ui import common
    loaded = []

    def missing():
        raise FileNotFoundError('no data')

    monkeypatch.setattr(common, 'SLOW_LOADS', ('ui.common.gone', 'no_such.module', 'ui.common.ratings'))
    monkeypatch.setattr(common, 'gone', missing, raising=False)
    monkeypatch.setattr(common, 'ratings', lambda: loaded.append(True))
    common.warm_up()
    assert loaded == [True] and capsys.readouterr() == ('', '')
