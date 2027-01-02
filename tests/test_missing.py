import types

import numpy as np
import pandas as pd
import pytest

from mini_imdb.data.catalog import load_catalog
from mini_imdb.recommend import similar
from mini_imdb.search import describe, missing
from mini_imdb.search.autocomplete import TitleIndex
from mini_imdb.ui import search as tab

CAT = load_catalog().set_index('id', drop=False)


def pick(where):
    return CAT[where & ~CAT.title.str.contains(r'[\d(:]')].id.iloc[0]


KIDS = pick((CAT.type == 'Movie') & (CAT.age_rating == 'PG') & CAT.genres.map(lambda g: 'animation' in g))
ADULT = pick((CAT.type == 'Movie') & (CAT.age_rating == 'R') & (CAT.title.str.split().str.len() > 3)
             & CAT.platforms.map(lambda p: p == ['Netflix']))
SHOW = pick(CAT.type == 'TV Show')


@pytest.fixture
def data(monkeypatch):
    """Three missing titles, then three of the catalogue; the adult film's story is the closest to every one."""
    linked = [KIDS, ADULT, SHOW]
    titles = pd.DataFrame({
        'title': ['Zorvath Rising', 'Quillon the Puppet', 'Vexmoor 4', *CAT.title[linked]],
        'year': pd.array([2012, 2001, 2005, *CAT.year[linked]], 'Int64'),
        'type': ['Movie', 'Movie', 'Movie', 'Movie', 'Movie', 'TV Show'],
        'genres': [['action film'], ["children's film"], ['drama film'], [], [], []],
        'summary': [None] * 6, 'known': [2.0, 2.0, 0.2, 1, 1, 1],
        'wikidata_id': ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6'], 'id': [None, None, None, *linked]})
    vectors = np.array([[1, 0], [1, 0], [1, 0], [.5, .5], [1, 0], [.9, .1]], np.float32)
    monkeypatch.setattr(describe, '_index', lambda: (titles, vectors))
    monkeypatch.setattr(describe, '_keywords', lambda: lambda text: np.zeros(6, np.float32))
    monkeypatch.setattr(describe, '_hubs', lambda: 0)
    monkeypatch.setattr(describe, '_model', lambda: None)
    monkeypatch.setattr(describe, 'encode', lambda texts: np.array([[1, 0]], np.float32))
    monkeypatch.setattr(missing, '_quality', lambda: None)
    clear()
    yield titles
    clear()


def clear():
    for load in (missing._ids, missing._outside, missing._linked, missing.liked):
        load.cache_clear()


def spot(text):
    return missing.spot(text, tab.search_index())


def test_a_real_title_outside_the_catalogue_gets_replacements(data):
    assert spot('Zorvath Rising') == ('missing', 0) == spot('zorvath risnig')
    md, button, typed = tab.missing_notice('zorvath rising')
    assert md.startswith("**Zorvath Rising (2012) isn't in this app's lists.**") and CAT.title[ADULT] in md
    assert CAT.title[SHOW] not in md  # same type
    assert not button.visible and typed == 'zorvath rising'


def test_a_title_outside_the_catalogue_can_be_a_pick(data, monkeypatch):
    from mini_imdb.recommend import playlist
    from mini_imdb.ui.common import suggest_liked
    typed = types.SimpleNamespace(input_value='zorvath rising')
    assert suggest_liked(typed).choices[0] == ('Zorvath Rising (2012) · Movie · not on the three services', 'Q1')
    monkeypatch.setattr(playlist, '_popularity', lambda cat, votes=None: np.zeros(len(cat)))
    rec = types.SimpleNamespace(rerank=lambda rows, scores, k, diversity: range(len(rows)))
    quality = pd.Series(1.0, CAT.id)
    best = playlist.best_watches(['Q1', 'no such id'], types=['Movie'], rec=rec, quality=quality)
    assert best[0][0] == ADULT and best[0][2] == 'close to Zorvath Rising'


def test_a_name_only_imdb_knows_is_not_called_unknown(data, monkeypatch, tmp_path):
    from scripts.all_names import build, rows
    columns = 'tconst titleType primaryTitle isAdult startYear genres'.split()
    table = [['tt1', 'movie', 'Blorptown', '0', '1999', 'Drama'], ['tt2', 'short', 'Blorptown', '0', r'\N', 'Comedy'],
             ['tt3', 'movie', 'Grownup Blorp', '1', '2001', 'Adult'], ['tt4', 'tvEpisode', 'Blorp Pilot', '0', '2001', r'\N'],
             ['tt5', 'movie', 'Blorp Listed', '0', '2001', 'Drama'], ['tt6', 'movie', 'Blorp Plan', '0', r'\N', 'Drama']]
    found = list(rows(['\t'.join(r) for r in [columns, *table]], {'tt1': 10, 'tt2': 50}, {'tt5'}))
    assert [r[1:] for r in found] == [('Blorptown', 1999, 'Movie', 10), ('Blorptown', None, 'Movie', 50)]
    build(tmp_path / 'names.sqlite', found)
    monkeypatch.setattr(missing.elsewhere, '__defaults__', (0, tmp_path / 'names.sqlite'))
    assert spot('blorptown') == ('elsewhere', ('Blorptown', None))
    assert tab.missing_notice('blorptown')[0] == "**Blorptown isn't in this app's lists.**"
    assert missing.elsewhere('blorptown', path=tmp_path / 'none.sqlite') is None


def test_a_famous_title_is_named_before_its_little_known_namesake(data, monkeypatch):
    found = {}
    monkeypatch.setattr(missing, 'elsewhere', lambda name, votes=0: found.get(name))
    found['zorvathrising'] = ('Zorvath Rising', 1988)
    assert spot('zorvath rising') == ('elsewhere', ('Zorvath Rising', 1988))
    found['zorvathrising'] = ('Zorvath Rising', 2013)  # the same film, a year apart
    assert spot('zorvath rising') == ('missing', 0)


def test_the_type_and_platform_filters_apply_to_replacements(data):
    assert [r[0] for r in missing.replacements(0, ['TV Show'])] == [SHOW]
    assert [r[0] for r in missing.replacements(0, platforms=['Netflix'])][0] == ADULT
    other = next(p for p in ['Disney+', 'Prime Video'] if p not in CAT.platforms[ADULT])
    assert ADULT not in [r[0] for r in missing.replacements(0, platforms=[other])]


def test_a_childrens_title_never_gets_adult_replacements(data):
    assert [r[0] for r in missing.replacements(1)] == [KIDS]
    assert missing.replacements(0)[0][0] == ADULT


def test_the_same_series_comes_first(data):
    assert missing.replacements(2)[0][2] == 'similar story'

    def same(a, b):
        return missing._same_series(missing._series(a), missing._series(b))
    assert same('Toy Story 4', 'Toy Story 3') and same('Frozen II', 'Frozen')
    assert not same('Mission: Impossible', 'Mission: Joy') and not same('Heat', 'Heart')
    data.loc[2, 'title'] = f'{CAT.title[KIDS]} 4'
    assert missing.replacements(2)[0][::2] == (KIDS, 'same series')


@pytest.mark.parametrize('text', ['sad korean love story', 'qwxzjk', 'Blorptastic Returns'])
def test_anything_else_offers_the_description_search(data, text):
    assert spot(text) == ('unknown', None)
    md, button, typed = tab.missing_notice(text)
    assert f'No title called "{text}" was found' in md and button.visible and typed == text
    found = tab.described_notice(typed, 'Movie', ['Netflix'])
    assert CAT.title[ADULT] in found and CAT.title[SHOW] not in found


@pytest.mark.parametrize('text', ['', 'xq', 'Zorv', 'Zorvath Ris', f'{CAT.title[ADULT]} (2000) · Movie · Netflix'])
def test_no_notice_while_typing_or_on_a_picked_label(data, text):
    assert spot(text) is None


@pytest.mark.parametrize('text', ['Inception', 'incpetion', 'the irishmen', 'stranger thi', 'network social',
                                  'pirates carribean black perl', 'queens gambit', 'walle'])
def test_a_catalogue_title_is_never_reported_missing(data, text):
    assert spot(text) is None


def test_a_title_found_by_another_name_or_initials_is_not_missing(data, monkeypatch):
    cat = pd.DataFrame({'id': ['a', 'b'], 'title': ['La casa de papel', 'Dilwale Dulhania Le Jayenge'], 'year': [2017, 1995],
                        'type': ['TV Show', 'Movie'], 'platforms': [['Netflix'], ['Prime Video']]})
    both = pd.concat([cat.assign(name=cat.title), cat[:1].assign(name='Money Heist')], ignore_index=True)
    index = TitleIndex(both)
    index.other[2] = True
    monkeypatch.setattr(missing, 'load_catalog', lambda: cat)
    for text in ('money hei', 'mony heist', 'heist money', 'ddlj'):
        assert missing.spot(text, index) is None, text
    assert missing.spot('qwxzjk', index) == ('unknown', None)


def test_a_title_the_download_did_not_link_is_still_the_apps(data):
    data.loc[3, 'id'] = None
    assert missing._ids()[3] == KIDS and KIDS in [r[0] for r in missing.replacements(1)]
    assert spot(CAT.title[KIDS]) is None


def test_a_title_listed_under_a_longer_name_is_not_missing(data):
    rows = [tab.search_index().ids.index(ADULT)]
    data.loc[0, ['title', 'year']] = [CAT.title[ADULT].rsplit(' ', 1)[0], CAT.year[ADULT]]  # a word short of the app's
    assert missing._listed(0, rows)
    data.loc[0, 'year'] = CAT.year[ADULT] - 20
    assert not missing._listed(0, rows)


def test_without_describe_data_only_the_message(monkeypatch):
    def gone():
        raise FileNotFoundError
    monkeypatch.setattr(describe, '_index', gone)
    clear()
    md, button, _ = tab.missing_notice('qwxzjkvv')
    assert md == '**No title called "qwxzjkvv" was found.** Check the spelling.' and not button.visible
    assert tab.missing_notice('Inception')[0] == ''


def test_a_download_without_the_model_has_no_button(data, monkeypatch):
    def gone():
        raise FileNotFoundError
    monkeypatch.setattr(describe, '_model', gone)
    assert not tab.missing_notice('qwxzjkvv')[1].visible


def test_works_without_ratings(data, monkeypatch):
    def gone():
        raise FileNotFoundError
    monkeypatch.setattr(missing, '_quality', similar._quality)
    monkeypatch.setattr(similar, '_load_quality', gone)
    assert missing.replacements(0)[0][0] == ADULT


def test_clearing_and_typed_markdown(data):
    assert tab.notice_typed(types.SimpleNamespace(input_value=''))[::2] == ('', '')
    assert tab.clear_notice()[::2] == ('', '') and not tab.clear_notice()[1].visible
    assert r'\*\*bold' in tab.missing_notice('**bold nonsense**')[0]
