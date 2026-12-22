"""No network: the query service is replaced."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import expand_titles as ex  # noqa: E402


def facts(**kw):
    return {k: set(v) for k, v in kw.items()}


def test_hops_keep_the_lowest_and_stop_at_target(monkeypatch):
    credits = {'Q1': ['Q100'], 'Q2': ['Q100'], 'Q3': ['Q100']}
    asked = []

    def fake_run(people, query, size, what):
        asked.append(set(people))
        return [{'w': 'Q1'}, {'w': 'Q2'}]  # Q1 is already in the catalogue

    monkeypatch.setattr(ex, 'run', fake_run)
    monkeypatch.setattr(ex, 'indian_works', set)
    monkeypatch.setattr(ex, 'fetch_facts', lambda works: {w: facts(P161=credits.get(w, [])) for w in works})
    _, hop = ex.expand({'Q1'}, target=2)
    assert hop == {'Q1': 0, 'Q2': 1}
    assert asked == [{'Q100'}]
    # below target: nobody new with three credits, so it ends rather than loops
    _, hop = ex.expand({'Q1'}, target=50)
    assert hop == {'Q1': 0, 'Q2': 1}


def test_indian_sweep_is_a_later_hop(monkeypatch):
    monkeypatch.setattr(ex, 'run', lambda *a: [])
    monkeypatch.setattr(ex, 'indian_works', lambda: {'Q1', 'Q9'})
    monkeypatch.setattr(ex, 'fetch_facts', lambda works: {w: facts() for w in works})
    assert ex.expand({'Q1'}, target=1)[1] == {'Q1': 0, 'Q9': 2}


def test_infobox_people_are_hop_1b(monkeypatch):
    monkeypatch.setattr(ex, 'run', lambda people, *a: [{'w': 'Q7'}] if 'Q200' in people else [{'w': 'Q2'}])
    monkeypatch.setattr(ex, 'indian_works', set)
    monkeypatch.setattr(ex, 'fetch_facts', lambda works: {w: facts(P161=['Q100']) for w in works})
    added = set()
    _, hop = ex.expand({'Q1'}, target=1, infobox={'Q100', 'Q200'}, added=added)
    assert hop == {'Q1': 0, 'Q2': 1, 'Q7': 1} and added == {'Q7'}
    _, people = ex.build_rows({'Q1': facts(label=[('en', 'A')], P161=['Q100', 'Q101'])}, {'Q1': 0}, {},
                              {'Q100': 'x', 'Q101': 'y'}, {}, {}, infobox={'Q100'})
    assert dict(zip(people.qid, people.cast_source)) == {'Q100': 'both', 'Q101': 'wikidata'}


def test_run_splits_a_batch_that_times_out(monkeypatch):
    def fake_sparql(query):
        if len(query) > 1:
            raise RuntimeError('gave up')
        return [{'i': query[0]}]

    monkeypatch.setattr(ex, 'sparql', fake_sparql)
    assert [r['i'] for r in ex.run(['Q3', 'Q1', 'Q2'], list, 3, 'x')] == ['Q1', 'Q2', 'Q3']


def test_fetch_facts_drops_unknown_values(monkeypatch):
    rows = {ex.entity_query: [{'i': 'Q1', 'p': 'http://www.wikidata.org/prop/direct/P161', 'v': v}
                              for v in ('Q5', 'Q5', 'http://www.wikidata.org/.well-known/genid/abc')],
            ex.literal_query: [{'i': 'Q1', 'k': 'label', 'v': 'Heat', 'l': 'en'}],
            ex.sitelink_query: [{'i': 'Q1', 's': 'https://hi.wikipedia.org/', 'v': 'x'}]}
    monkeypatch.setattr(ex, 'run', lambda q, query, size, what: rows[query])
    got = ex.fetch_facts({'Q1'})['Q1']
    assert got['P161'] == {'Q5'} and got['label'] == {('en', 'Heat')} and got['wiki'] == {('hi', 'x')}


def test_catalogue_join_is_one_row_per_item():
    matches = pd.DataFrame({'id': ['b', 'a'], 'wikidata_id': ['Q1', 'Q1']})
    cat = pd.DataFrame({'id': ['a', 'b'], 'type': ['Movie', 'Movie'], 'platforms': [['Netflix'], ['Prime Video']]})
    assert ex.catalogue_map(matches, cat) == {'Q1': ('a', ['Netflix', 'Prime Video'], 'Movie')}


def test_build_rows():
    names = {'Q10': 'Hindi', 'Q11': 'India', 'Q20': 'Director', **{f'Q{n}': f'Actor {n}' for n in range(30, 42)}}
    all_facts = {
        'Q1': facts(label=[('mul', 'Mul'), ('en', 'Sholay')], original=[('en', 'Sholay'), ('hi', 'शोले')],
                    date=['1976-01-01T00:00:00Z', '1975-08-15T00:00:00Z'], P364=['Q10'], P495=['Q11'],
                    P57=['Q20'], P161=[f'Q{n}' for n in range(30, 42)], seconds=['12240'],
                    imdb=['nm1', 'tt0073707'], wiki=[('en', 'Sholay'), ('hi', 'शोले')]),
        'Q2': facts(P31=['Q5398426', 'Q506240'], start=['2001-01-01T00:00:00Z'], P161=['Q41']),
        'Q3': facts(),
    }
    titles, people = ex.build_rows(all_facts, {'Q1': 0, 'Q2': 1, 'Q3': 1}, {'Q1': ('sholay-1975', ['Netflix'], 'Movie')},
                                   names, {'Q10': 'hi'}, {'Q2': 'Native name'})
    assert list(titles.columns) == ex.TITLE_COLUMNS and list(titles.wikidata_id) == ['Q1', 'Q2']  # Q3 has no title
    a, b = titles.iloc[0], titles.iloc[1]
    assert (a.title, a.original_title, a.year, a.type, a.industry) == ('Sholay', 'शोले', 1975, 'Movie', 'Bollywood (Hindi)')
    assert (a.duration_min, a.imdb_id, a.enwiki_title, a.native_wiki) == (204, 'tt0073707', 'Sholay', {'lang': 'hi', 'title': 'शोले'})
    assert len(a.cast) == 10 and a.cast[0] == 'Actor 41' and a.directors == ['Director']  # most prolific first
    assert a.in_catalogue and a.platforms == ['Netflix'] and not b.in_catalogue
    assert (b.title, b.year, b.type, b.source_hop, b.native_wiki) == ('Native name', 2001, 'TV Show', 1, None)
    top = people.iloc[0]
    assert (top.qid, top.works, top.roles, top.industries) == ('Q41', 2, ['actor'], ['Bollywood (Hindi)'])
    assert len(people) == 13  # the full cast, not the ten shown


def test_industry():
    assert ex.industry(['English'], ['United States of America', 'United Kingdom']) == 'Hollywood'
    assert ex.industry(['English'], ['United Kingdom']) == 'British'
    assert ex.industry(['Tamil'], ['India']) == 'Tamil (Kollywood)'
    assert ex.industry(['Korean'], ['South Korea']) == 'Korean cinema'
