"""The bulk scraper's input forms, resume and wikitext parsing; no network."""
import pytest

pytest.importorskip('mwparserfromhell')  # dev requirement

from scripts import scrape_wikipedia as s  # noqa: E402


@pytest.mark.parametrize('value', [('hi', 'शोले'), {'lang': 'hi', 'title': 'शोले'}, {'hi': 'शोले', 'ta': None}])
def test_native_wiki_forms(value):
    assert s._native_of(value) == ('hi', 'शोले')


def test_native_wiki_absent():
    assert s._native_of(None) is None and s._native_of({'lang': None, 'title': None}) is None


def test_cache_resumes(monkeypatch, tmp_path):
    monkeypatch.setattr(s, 'RAW', tmp_path)
    asked = []
    get = lambda batch: asked.extend(batch) or {k: {'n': k} for k in batch if k != 'gone'}
    s.fetch_all('en', ['a', 'gone'], get)
    assert s.fetch_all('en', ['a', 'b', 'gone'], get) == {'a': {'n': 'a'}, 'gone': None, 'b': {'n': 'b'}}
    assert asked == ['a', 'gone', 'b']


def test_parse_wikitext():
    page = {'title': 'T', 'url': 'u', 'revid': 1, 'text': "{{Infobox film|name=T}}\n'''T''' is a [[film]].\n"
            '== Plot ==\nA man <ref>x</ref>returns home.\n{| class="wikitable"\n|cell\n|}\n[[Category:2000 films]]\n'}
    row = s.parse(('t-2000', 'Q1', 'en', page, {'hi': 'टी'}))
    assert (row['summary'], row['plot_text'], row['categories']) == ('T is a film.', 'A man returns home.', ['2000 films'])
    assert row['revid'] == 1 and row['url'] == 'u' and 'टी' in row['langlinks'] and row['reception'] is None
    assert row['wikidata_id'] == 'Q1' and row['starring_links'] == [] and row['starring_names'] == []


@pytest.mark.parametrize('field', [
    '{{Plainlist|\n* [[vijay_(actor)|Vijay]]<ref>x</ref>\n* Plain Person (cameo)\n* [[Trisha Krishnan]]\n}}',
    '{{ubl|[[vijay_(actor)|Vijay]]|Plain Person|[[Trisha Krishnan]]}}',
    "[[vijay_(actor)|Vijay]]<br />Plain Person<br>[[Trisha Krishnan]] <small>(special)</small>"])
def test_starring(field):
    links, names = s.starring('{{Short description|x}}\n{{Infobox film\n| name = T\n| starring = ' + field + '\n}}')
    assert links == ['Vijay (actor)', 'Trisha Krishnan']
    assert names == ['Vijay', 'Plain Person', 'Trisha Krishnan']


def test_starring_skips_files_and_other_fields():
    assert s.starring('{{Infobox film|starring=[[File:a.jpg]]\n{{ill|Ravi|ta}}, [[A B]] and C D}}') == (
        ['A B'], ['Ravi', 'A B', 'C D'])
    assert s.starring('{{Infobox film|director=[[A B]]}}') == ([], [])
    assert s.starring('{{Infobox television|starring=[[List of X cast members|See list]]}}') == ([], [])
