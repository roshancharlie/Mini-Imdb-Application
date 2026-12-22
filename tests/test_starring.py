"""Infobox cast -> Wikidata people, with the query service replaced."""
import pandas as pd
import pytest

from scripts import build_starring


def test_links_become_people_in_infobox_order(monkeypatch):
    seen = []

    def sparql(query):
        seen.append(query)
        return [{'t': 'Vijay (actor)', 'i': 'Q7', 'n': None},  # no en/mul label: the title minus "(actor)"
                {'t': 'Samantha Ruth Prabhu', 'i': 'Q3', 'n': 'Samantha Ruth Prabhu'}]  # 'Chennai' is no human

    monkeypatch.setattr(build_starring.wikidata, 'sparql', sparql)
    pages = pd.DataFrame({'id': ['theri-2016', 'empty-2020'],
                          'starring_links': [['vijay_(actor)', 'Samantha Ruth Prabhu', 'Chennai', 'File:x.jpg',
                                              'Vijay (actor)'], []]})
    out = build_starring.build(pages)
    assert out.to_dict('records') == [{'id': 'theri-2016', 'qid': 'Q7', 'name': 'Vijay', 'order': 0},
                                      {'id': 'theri-2016', 'qid': 'Q3', 'name': 'Samantha Ruth Prabhu', 'order': 1}]
    assert len(seen) == 1 and 'File:' not in seen[0] and '"Vijay (actor)"@en' in seen[0]


def test_people_credits_add_the_infobox_cast(monkeypatch, tmp_path):
    from mini_imdb.data import people
    cat = pd.DataFrame([{'id': 'theri-2016', 'title': 'Theri', 'platforms': ['Prime Video'],
                         'directors': ['Atlee'], 'cast': ['Vijay', 'Samantha Ruth Prabhu', 'Amy Jackson']}])
    pd.DataFrame({'id': ['theri-2016'], 'wikidata_id': ['Q1'], 'match_method': ['title+people']}).to_parquet(
        tmp_path / 'w.parquet')
    pd.DataFrame({'id': ['theri-2016'] * 3, 'wikidata_id': ['Q1'] * 3, 'qid': ['Q9', 'Q3', 'Q7'],
                  'name': ['Amy Jackson', 'Samantha', 'Vijay'], 'order': [0, 1, 2]}).to_parquet(tmp_path / 's.parquet')
    for name, value in (('MAPPING', tmp_path / 'w.parquet'), ('STARRING', tmp_path / 's.parquet'),
                        ('load_catalog', lambda: cat)):
        monkeypatch.setattr(people, name, value)
    for cache in (people._catalogue, people._credit_rows, people._starring):
        cache.cache_clear()
    # Wikidata knows only the director and Samantha (under her full name)
    monkeypatch.setattr(people, '_credit_rows', lambda q: [
        {'p': 'Q2', 'pLabel': 'Atlee', 'role': 'director'},
        {'p': 'Q3', 'pLabel': 'Samantha Ruth Prabhu', 'role': 'actor'}])
    got = [(c['name'], c['role']) for c in people.credits('theri-2016')]
    assert got == [('Atlee', 'director'), ('Vijay', 'actor'), ('Samantha Ruth Prabhu', 'actor'), ('Amy Jackson', 'actor')]

    def down(q):
        raise OSError('offline')
    monkeypatch.setattr(people, '_credit_rows', down)
    assert [c['name'] for c in people.credits('theri-2016')] == ['Vijay', 'Amy Jackson', 'Samantha']  # 'Samantha' is not a billed name, so after them
    people._starring.cache_clear()


def test_native_pages_resolve_on_their_own_wikipedia_after_english(monkeypatch):
    asked, real = [], build_starring.people_for

    def people_for(titles, lang='en'):
        titles = list(titles)
        asked.append((lang, titles))
        return {'en': {'Vijay (actor)': ('Q7', 'Vijay')},
                'ta': {'விஜய்': ('Q7', 'Vijay'), 'சமந்தா': ('Q3', 'Samantha')}}[lang]

    monkeypatch.setattr(build_starring, 'people_for', people_for)
    pages = pd.DataFrame({'id': ['theri-2016', 'theri-2016'], 'lang': ['ta', 'en'],
                          'starring_links': [['விஜய்', 'சமந்தா'], ['Vijay (actor)']]})
    out = build_starring.build(pages)
    assert out[['qid', 'order']].values.tolist() == [['Q7', 0], ['Q3', 1]]  # English first, Vijay not twice
    assert sorted(lang for lang, _ in asked) == ['en', 'ta']
    with pytest.raises(ValueError):
        real(['x'], 'en.example.org/ x')  # the code goes into the query, so only real language codes pass
