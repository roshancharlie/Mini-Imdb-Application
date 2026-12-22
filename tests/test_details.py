"""Fallback order, attribution and caching of details(); every source is replaced."""
import pytest
import requests

from mini_imdb.data import details as d
from mini_imdb.data import wiki, wikipage

PLOT = 'A retired officer hires two small-time thieves to capture a bandit chief.'
SHOW = {'title': 'T', 'year': 2000, 'type': 'TV Show'}
DATA = {'wikidata_id': 'Q1', 'wikipedia_title': 'T', 'original_language': ['Hindi'], 'imdb_id': 'tt1', 'rt_score': 90}


def page(lang='en', plot=True, **langlinks):
    heading = 'Plot' if lang == 'en' else 'कहानी'
    return wiki.Page('T', lang, f'https://{lang}.wikipedia.org/wiki/T', 1, f'== {heading if plot else "Cast"} ==\n{PLOT}',
                     langlinks)


@pytest.fixture
def world(monkeypatch):
    """Sources that record their use; a test overrides what each returns."""
    calls, answers = [], {'en': None, 'hi': None, 'tvmaze': None}

    def reply(name):
        calls.append(name)
        if isinstance(answers.get(name), Exception):
            raise answers[name]
        return answers.get(name)

    monkeypatch.setattr(d, '_cache', {})
    monkeypatch.setattr(d, '_catalog', lambda: {'t': SHOW})
    monkeypatch.setattr(d, '_wikidata', lambda: {'t': DATA})
    monkeypatch.setattr(d, '_offline', lambda: {})
    monkeypatch.setattr(wikipage, '_find', lambda *a: None)
    monkeypatch.setattr(wiki, 'page', lambda title, lang='en', timeout=0: reply(lang))
    monkeypatch.setattr(wiki, 'get_json', lambda *a, **k: reply('tvmaze'))
    monkeypatch.setattr(wiki, 'entities', lambda qids, props='sitelinks', **k: (
        calls.append(props), {'Q1': {'sitelinks': {'hiwiki': {'title': 'टी'}},
                                     'descriptions': {'en': {'value': '2000 television series'}}}})[1])
    return calls, answers, monkeypatch


def test_offline_first(world):
    calls, _, monkeypatch = world
    monkeypatch.setattr(d, '_offline', lambda: {'t': [{'id': 't', 'lang': 'en', 'title': 'T', 'url': 'u', 'plot_text': PLOT}]})
    got = d.details('t')
    assert got['plot_text'] == PLOT and calls == []
    assert got['plot_source'] == {'name': 'Wikipedia (en): T', 'url': 'u', 'licence': 'CC BY-SA 4.0'}
    assert got['sources'][0] == 'Plot: Wikipedia (en): T, u (CC BY-SA 4.0)' and 'CC0' in got['sources'][1]
    assert got['facts']['rt_score'] == 90 and got['facts']['original_language'] == ['Hindi']


def test_english_then_tvmaze_then_native_then_wikidata(world):
    calls, answers, _ = world
    answers['en'] = page()
    assert d.details('t')['plot_language'] == 'en' and calls == ['en']

    d._cache.clear(), calls.clear()
    answers['en'], answers['hi'] = page(plot=False, hi='टी'), page('hi')
    answers['tvmaze'] = {'name': 'T', 'url': 'https://www.tvmaze.com/shows/1', 'summary': f'<p><b>T</b> &amp; {PLOT}</p>'}
    got = d.details('t')
    assert got['plot_text'] == f'T & {PLOT}' and got['plot_source']['licence'] == 'CC BY-SA 4.0'
    assert 'tvmaze.com' in got['sources'][0] and calls == ['en', 'tvmaze']

    d._cache.clear(), calls.clear()
    answers['tvmaze'] = None
    assert d.details('t')['plot_language'] == 'hi' and calls == ['en', 'tvmaze', 'hi']

    d._cache.clear(), calls.clear()
    answers['hi'] = None
    got = d.details('t')
    assert got['plot_text'] is None and got['facts']['description'] == '2000 television series'
    assert calls == ['en', 'tvmaze', 'hi', 'descriptions']
    assert got['sources'] == ['Facts: Wikidata, https://www.wikidata.org/wiki/Q1 (CC0)']


def test_failures_are_not_cached(world):
    calls, answers, _ = world
    answers['en'] = requests.ConnectionError('down')
    answers['hi'] = None
    assert d.details('t')['plot_text'] is None
    answers['en'] = page()
    assert d.details('t')['plot_text'] == PLOT
    calls.clear()
    assert d.details('t')['plot_text'] == PLOT and calls == []


def test_unknown_title_is_empty(world):
    assert d.details('nope') == {} and world[0] == []
