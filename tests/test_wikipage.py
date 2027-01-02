"""No network: Wikipedia's API is replaced."""
import pytest
import requests

from mini_imdb.data import wikipage

ARTICLE = """Heat is a 1995 American crime film.

== Plot ==
A crew of thieves plans one more score before getting out of the business.

== Reception ==

=== Box office ===
The film grossed $187 million worldwide against a budget of $60 million at release.

=== Critical response ===
On Rotten Tomatoes, the film holds an approval rating of 84% based on 157 reviews. Critics praised the acting and the shootout scene. Too short.

== Accolades ==
The film was nominated for several awards in the following year.
"""


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    wikipage._lookup.cache_clear()
    monkeypatch.setattr(wikipage, '_mapped', lambda: {})
    yield
    wikipage._lookup.cache_clear()


def test_reception_keeps_critics_only():
    assert wikipage.reception(ARTICLE) == [
        'On Rotten Tomatoes, the film holds an approval rating of 84% based on 157 reviews.',
        'Critics praised the acting and the shootout scene.']


def fake_api(pages_by_query):
    def query(**params):
        if params.get('generator') == 'search':
            return {'pages': pages_by_query[params['gsrsearch']]}
        return {'pages': [{'title': params['titles'], 'fullurl': 'https://en.wikipedia.org/wiki/X',
                           'extract': ARTICLE}]}
    return query


def test_lookup_matches_title_and_year(monkeypatch):
    monkeypatch.setattr(wikipage, '_query', fake_api({'Heat 1995 film': [
        {'index': 1, 'title': 'Heat 2', 'extract': 'Heat 2 is a 2022 novel.'},
        {'index': 2, 'title': 'Heat (1995 film)', 'extract': 'Heat is a 1995 American crime film.'}]}))
    got = wikipage.lookup('heat-1995', 'Heat', 1995, 'Movie')
    assert got['url'] == 'https://en.wikipedia.org/wiki/X' and got['image'] is None
    assert got['scores'] == ['On Rotten Tomatoes, the film holds an approval rating of 84% based on 157 reviews.']
    assert got['reception'] == ['Critics praised the acting and the shootout scene.']


def test_lookup_rejects_wrong_year(monkeypatch):
    monkeypatch.setattr(wikipage, '_query', fake_api({'Heat 1995 film': [
        {'index': 1, 'title': 'Heat (1986 film)', 'extract': 'Heat is a 1986 film.'}]}))
    assert wikipage.lookup('heat-1995', 'Heat', 1995, 'Movie') == {}


def test_network_errors_are_not_cached(monkeypatch):
    def down(**_):
        raise requests.ConnectionError('offline')
    monkeypatch.setattr(wikipage, '_query', down)
    assert wikipage.lookup('heat-1995', 'Heat', 1995, 'Movie') == {'offline': True}
    monkeypatch.setattr(wikipage, '_query', fake_api({'Heat 1995 film': [
        {'index': 1, 'title': 'Heat (1995 film)', 'extract': 'Heat is a 1995 film.'}]}))
    assert wikipage.lookup('heat-1995', 'Heat', 1995, 'Movie')['url']
