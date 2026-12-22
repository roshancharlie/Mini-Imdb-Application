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
    s.fetch_all('en', ['a', 'b', 'gone'], get)
    assert s.cached('en') == {'a': {'n': 'a'}, 'gone': None, 'b': {'n': 'b'}}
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


def test_stops_when_every_batch_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(s, 'RAW', tmp_path)
    asked = []

    def down(batch):
        asked.append(batch)
        raise s.requests.ConnectionError('blocked')
    with pytest.raises(SystemExit):
        s.fetch_all('en', [str(i) for i in range(1000)], down)
    assert len(asked) == 5


def test_build_and_expanded_ids(monkeypatch, tmp_path):
    monkeypatch.setattr(s, 'RAW', tmp_path)
    s.pd.DataFrame({'wikidata_id': ['Q1', 'Q2'], 'catalogue_id': ['t-2000', None], 'enwiki_title': ['T', 'U'],
                    'native_wiki': [{'lang': 'hi', 'title': 'टी'}, None]}).to_parquet(tmp_path / 'in.parquet')
    rows = s.load_input(tmp_path / 'in.parquet')
    assert [r['id'] for r in rows] == ['t-2000', 'Q2']
    page = lambda batch: {t: {'title': t, 'url': 'u', 'revid': 1, 'text': 'x'} for t in batch}
    s.fetch_all('en', ['T'], page)  # U is not cached yet
    s.fetch_all('native-hi', ['टी'], page)
    df = s.build(rows, tmp_path / 'out.parquet')
    assert sorted(zip(df.id, df.lang)) == [('t-2000', 'en'), ('t-2000', 'hi')]
