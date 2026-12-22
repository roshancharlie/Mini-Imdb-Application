"""No network: Wikidata's API and query service are replaced."""
import threading
import time

import pandas as pd
import pytest
import requests

from mini_imdb.data import people

CATALOGUE = pd.DataFrame([
    {'id': 'heat-1995', 'title': 'Heat', 'platforms': ['Netflix'], 'directors': ['Michael Mann'],
     'cast': ['Al Pacino', 'Robert De Niro']},
    {'id': 'heat-4k-1995', 'title': 'Heat (4K UHD)', 'platforms': ['Prime Video'], 'directors': [], 'cast': []}])


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    caches = (people._catalogue, people._credit_rows, people._search, people._work_rows)
    for cache in caches:
        cache.cache_clear()
    pd.DataFrame({'id': ['heat-4k-1995', 'heat-1995'], 'wikidata_id': ['Q42', 'Q42'],
                  'match_method': ['loose_title+people', 'title+people']}).to_parquet(tmp_path / 'w.parquet')
    monkeypatch.setattr(people, 'MAPPING', tmp_path / 'w.parquet')
    monkeypatch.setattr(people, 'load_catalog', lambda: CATALOGUE)
    monkeypatch.setattr(people, '_throttle', lambda: None)
    monkeypatch.setattr(people.time, 'sleep', lambda s: None)
    monkeypatch.setattr(people, '_paused_until', [0.0])
    yield
    for cache in caches:
        cache.cache_clear()


class Reply:
    def __init__(self, data, status=200, headers=None):
        self.data, self.status_code, self.headers = data, status, headers or {}

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(self.status_code)


def bindings(rows):
    entity = 'http://www.wikidata.org/entity/'
    return Reply({'results': {'bindings': [
        {k: {'value': entity + v if k in ('w', 'p', 'i') else v} for k, v in r.items()} for r in rows]}})


def serve(monkeypatch, post, get=None):
    monkeypatch.setattr(requests, 'post', lambda *a, **k: post)
    monkeypatch.setattr(requests, 'get', lambda *a, **k: get)


def down(*a, **k):
    raise requests.ConnectionError('offline')


@pytest.mark.parametrize('languages, countries, label', [
    (['Hindi'], ['India'], 'Bollywood (Hindi)'),
    (['Tamil'], [], 'Tamil (Kollywood)'),
    (['Telugu'], ['India'], 'Telugu (Tollywood)'),
    (['Malayalam'], ['India'], 'Malayalam (Mollywood)'),
    (['Kannada'], ['India'], 'Kannada (Sandalwood)'),
    (['Bengali'], ['India'], 'Bengali cinema'),
    (['Bangla'], ['India'], 'Bengali cinema'),
    (['English', 'Hindi'], ['India'], 'Bollywood (Hindi)'),
    (['English', 'Hindi'], ['United Kingdom'], 'British'),
    (['English'], ['United States'], 'Hollywood'),
    (['English'], ['United Kingdom'], 'British'),
    (['English'], ['United Kingdom', 'United States'], 'Hollywood'),
    (['English'], ['United States', 'United Kingdom'], 'Hollywood'),
    (['English'], ['France', 'United Kingdom'], 'British'),
    (['Korean'], ['South Korea'], 'Korean cinema'),
    (['English'], ['Australia'], 'Australia'),
    ([], ['Japan'], 'Japan'),
    ([], [], ''),
])
def test_industry(languages, countries, label):
    assert people.industry(languages, countries) == label


def test_filmography_aggregates_rows_and_links_the_catalogue(monkeypatch):
    def fact(w, label, role, k, value):
        return {'w': w, 'wLabel': label, 'role': role, 'k': k, 'v': value, 'vLabel': value}
    serve(monkeypatch, bindings([
        fact('Q42', 'Q42', 'actor', 'type', 'Q11424'), fact('Q42', 'Q42', 'director', 'type', 'Q11424'),
        fact('Q42', 'Q42', 'actor', 'date', '1996-02-01T00:00:00Z'), fact('Q42', 'Q42', 'actor', 'date', '1995-12-15T00:00:00Z'),
        fact('Q42', 'Q42', 'director', 'date', '1995-12-15T00:00:00Z'), fact('Q42', 'Q42', 'actor', 'language', 'American English'),
        fact('Q42', 'Q42', 'actor', 'country', 'United States'), fact('Q42', 'Q42', 'director', 'country', 'United States'),
        fact('Q7', 'A Show', 'actor', 'type', 'Q5398426'), fact('Q7', 'A Show', 'actor', 'start', '2001-01-01T00:00:00Z'),
        fact('Q8', 'Undated', 'actor', 'type', 'Q11424'), fact('Q8', 'Undated', 'actor', 'date', 'http://blank/node'),
        fact('Q8', 'Undated', 'actor', 'language', 'http://www.wikidata.org/.well-known/genid/1'),
        fact('Q9', 'A film series', 'actor', 'type', 'Q24856')]))
    df = people.filmography('Q1')
    assert list(df.columns) == people.COLUMNS and str(df.year.dtype) == 'Int64'
    assert df.work_qid.tolist() == ['Q7', 'Q42', 'Q8'] and pd.isna(df.year[2])
    heat = df.iloc[1]
    assert (heat.title, heat.year, heat.type, heat.roles) == ('Heat', 1995, 'Movie', 'director, actor')
    assert (heat.language, heat.country, heat.industry) == ('English', 'United States', 'Hollywood')
    assert df.language[2] == '' and df.industry[2] == ''
    assert heat.catalogue_id == 'heat-1995' and heat.platforms == ['Netflix', 'Prime Video']
    assert df.type[0] == 'TV Show' and df.catalogue_id[0] is None and df.platforms[0] == []
    heat.platforms.append('x')  # a caller's edit must not leak into the next call
    assert people.filmography('Q1').platforms[1] == ['Netflix', 'Prime Video']


def test_credits_follow_billing_order(monkeypatch):
    def person(qid, name, role):
        return {'p': qid, 'pLabel': name, 'role': role}
    serve(monkeypatch, bindings([
        person('Q5', 'Val Kilmer', 'actor'), person('Q3', 'Robert De Niro', 'actor'), person('Q2', 'Al Pacino', 'actor'),
        person('Q9', 'Q9', 'actor'), person('Q1', 'Michael Mann', 'director'), person('Q2', 'Al Pacino', 'actor')]))
    assert [(c['name'], c['role']) for c in people.credits('heat-1995')] == [
        ('Michael Mann', 'director'), ('Al Pacino', 'actor'), ('Robert De Niro', 'actor'), ('Val Kilmer', 'actor')]
    assert people.credits('not-in-the-mapping') == []


def test_search_keeps_film_people_in_api_order(monkeypatch):
    hits = [{'id': f'Q{i}', 'label': f'n{i}', 'description': d} for i, d in
            enumerate(['Indian actor', 'managing director', 'a song', 'British person'], 1)]
    serve(monkeypatch, bindings([{'i': 'Q1'}, {'i': 'Q2', 'job': 'banker'}, {'i': 'Q4', 'job': 'film director'}]),
          Reply({'search': hits}))
    assert people.search_people('n') == [{'qid': 'Q1', 'name': 'n1', 'description': 'Indian actor'},
                                         {'qid': 'Q4', 'name': 'n4', 'description': 'British person'}]


def test_failures_are_empty_and_not_cached(monkeypatch):
    monkeypatch.setattr(requests, 'post', down)
    monkeypatch.setattr(requests, 'get', down)
    assert people.credits('heat-1995') == [] and people.search_people('pacino') == []
    empty = people.filmography('Q2')
    assert empty.empty and list(empty.columns) == people.COLUMNS
    serve(monkeypatch, bindings([{'p': 'Q2', 'pLabel': 'Al Pacino', 'role': 'actor', 'i': 'Q2', 'job': 'actor',
                                  'w': 'Q42', 'wLabel': 'Heat', 'k': 'type', 'v': 'Q11424', 'vLabel': 'film'}]),
          Reply({'search': [{'id': 'Q2', 'label': 'Al Pacino'}]}))
    assert people.credits('heat-1995') and people.search_people('pacino') and len(people.filmography('Q2')) == 1


def test_a_long_retry_after_gives_up(monkeypatch):
    serve(monkeypatch, Reply({}, 429, {'Retry-After': '120'}))
    assert people.filmography('Q2').empty


def test_bad_qid_is_never_queried(monkeypatch):
    monkeypatch.setattr(requests, 'post', lambda *a, **k: pytest.fail('queried'))
    assert people.filmography('Q1 } DROP').empty


def test_a_slow_response_hits_the_deadline_and_is_not_cached(monkeypatch):
    release = threading.Event()  # not time.sleep, which the fixture replaces
    monkeypatch.setattr(people, 'BUDGET', 0.3)
    monkeypatch.setattr(requests, 'post', lambda *a, **k: release.wait(5))
    started = time.monotonic()
    assert people.filmography('Q2').empty
    assert time.monotonic() - started < 3
    release.set()
    monkeypatch.setattr(people, 'BUDGET', 16)
    serve(monkeypatch, bindings([{'w': 'Q42', 'wLabel': 'Heat', 'role': 'actor', 'k': 'type', 'v': 'Q11424', 'vLabel': 'film'}]))
    assert len(people.filmography('Q2')) == 1
