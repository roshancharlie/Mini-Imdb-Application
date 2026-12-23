
import numpy as np
import pandas as pd
import pytest

from mini_imdb.data import wikidata
from mini_imdb.data.catalog import ROOT, load_catalog


def test_parse_score():
    assert wikidata.parse_score('93%', '%') == 93
    assert wikidata.parse_score('74/100', '/100') == 74
    assert wikidata.parse_score('8.2/10', '%') is None
    assert wikidata.parse_score('8.2/10', '/100') is None


def test_matching_uses_people_to_reject_and_pick(monkeypatch):
    cat = pd.DataFrame([{'id': 'x', 'title': 'Twins & Co', 'year': 2000, 'type': 'Movie',
                         'directors': ['Ann Lee'], 'cast': ['Bo Ray']}])
    facts = {q: {'directors': {d}, 'cast': {c}, 'sitelinks': n, 'start': 2000, 'label': {'twins and co'}}
             for q, d, c, n in [('Q1', 'someone else', 'nobody', 90), ('Q2', 'ann lee', 'bo ray', 1)]}
    monkeypatch.setattr(wikidata, 'candidate_facts', lambda qids: facts)
    films = {'twins and co': {('Q1', 2000), ('Q2', 2001)}}
    assert wikidata.match(cat, films, {}).wikidata_id.tolist() == ['Q2']
    assert wikidata.match(cat, {'twins and co': {('Q1', 2000)}}, {}).empty


def test_parse_article():
    pytest.importorskip('mwparserfromhell')
    from mini_imdb.data.wikipedia import parse_article
    text = ('{{Infobox film\n| budget = {{US$|5 million}}<ref>x</ref>\n| country = {{ubl|India|France}}\n}}\n'
            "'''X''' is a [[film]].\n== Premise ==\nA [[hero|man]] runs.\n== Reception ==\n=== Critical response ===\n"
            'Liked.\n[[Category:2000 films]]')
    a = parse_article(text)
    assert a['summary'] == 'X is a film.'
    assert a['plot_text'] == 'A man runs.'
    assert a['reception'].count('Liked.') == 1
    assert (a['budget_text'], a['infobox_country']) == ('US$5 million', 'India; France')
    assert a['wiki_categories'] == ['2000 films']


def test_conflicting_people_reject_a_same_title_match(monkeypatch):
    cat = pd.DataFrame([{'id': 'show', 'title': 'Snow Queen', 'year': 2005, 'type': 'TV Show', 'directors': [],
                         'cast': ['Pax Baldwin', 'Sydney White', 'Juliet Stevenson']},
                        {'id': 'film', 'title': 'Homeland', 'year': 2019, 'type': 'Movie',
                         'directors': ['Anindya Chatterjee'], 'cast': []}])
    facts = {'Q1': {'directors': set(), 'cast': {'hyun bin', 'sung yu ri', 'im joo eun'}, 'sitelinks': 1,
                    'start': 2006, 'label': {'snow queen'}},
             'Q2': {'directors': {'sarik andreasyan'}, 'cast': set(), 'sitelinks': 1, 'start': 2020,
                    'label': {'homeland'}}}
    monkeypatch.setattr(wikidata, 'candidate_facts', lambda qids: {q: facts[q] for q in qids})
    assert wikidata.match(cat, {'homeland': {('Q2', 2020)}}, {'snow queen': {('Q1', None)}}).empty


def test_fuzzy_needs_the_same_numbers_and_people(monkeypatch):
    cat = pd.DataFrame([{'id': 'x', 'title': 'The Plagues of Breslau', 'year': 2018, 'type': 'Movie',
                         'directors': ['Pat Vega'], 'cast': []}])
    fact = {'directors': {'pat vega'}, 'cast': set(), 'sitelinks': 1, 'start': 2018, 'label': set()}
    monkeypatch.setattr(wikidata, 'candidate_facts', lambda qids: {q: fact for q in qids})
    assert wikidata.match(cat, {'plague of breslau': {('Q1', 2018)}}, {}).match_method.tolist() == ['fuzzy_title+people']
    assert wikidata.match(cat, {'plagues of breslau 2': {('Q1', 2018)}}, {}).empty


@pytest.mark.skipif(not (ROOT / 'data' / 'wikidata.parquet').exists(), reason='run python -m mini_imdb.data.wikidata')
def test_wikidata_ids_are_current():
    ids = pd.read_parquet(ROOT / 'data' / 'wikidata.parquet').id
    assert ids.is_unique and ids.isin(load_catalog().id).all()
