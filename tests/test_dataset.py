
import numpy as np
import pandas as pd
import pytest

from mini_imdb.data import wikidata
from mini_imdb.data.catalog import ROOT, load_catalog

HF = ROOT / 'data' / 'hf'
built = pytest.mark.skipif(not (HF / 'titles.parquet').exists(), reason='run scripts/build_hf_dataset.py')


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


def test_disney_rows_are_left_out():
    pytest.importorskip('mwparserfromhell')  # the build script imports the article parser
    from scripts.build_hf_dataset import open_rows
    cat = pd.DataFrame({'platforms': [['Netflix'], ['Disney+'], ['Disney+', 'Netflix']]})
    assert open_rows(cat).platforms.tolist() == [['Netflix']]


def test_expanded_rows_link_only_public_titles_and_drop_porn():
    pytest.importorskip('mwparserfromhell')
    from scripts.build_hf_dataset import EXPANDED_COLUMNS, expanded_rows
    raw = pd.DataFrame({'wikidata_id': ['Q1', 'Q2', 'Q3', 'Q4'], 'title': list('ABCD'), 'original_title': None, 'year': 2000,
                        'type': 'Movie', 'genres': [['drama film'], ['gay pornographic film'], ['poverty porn'], []],
                        'countries': [[]] * 4, 'languages': [[]] * 4, 'industry': ['Hollywood', '', '', ''],
                        'directors': [[]] * 4, 'cast': [[]] * 4, 'duration_min': 90.0, 'imdb_id': None, 'enwiki_title': ['A', None, 'C', None],
                        'native_wiki': [None, None, {'lang': 'fr', 'title': 'C (film)'}, None],
                        'catalogue_id': ['a', None, 'disney-c', None], 'platforms': [['Netflix'], [], ['Disney+'], []]})
    pages = pd.DataFrame({'wikidata_id': ['Q1', 'Q1', 'Q3'], 'lang': ['fr', 'en', 'en'], 'title': ['A', 'A', 'Its director'],
                          'summary': ['De A.', 'About A.', 'A biography.'],
                          'plot_text': None, 'url': 'https://en.wikipedia.org/wiki/A', 'revid': '7'})
    facts = pd.DataFrame({'wikidata_id': ['Q4'], 'year': [1990], 'duration_min': [80.0], 'genres': [['drama film']], 'countries': [[]],
                          'languages': [[]], 'directors': [['Ann Roy']], 'cast': [[]], 'imdb_id': [None]})
    got = expanded_rows(raw, pd.DataFrame({'id': ['a', 'x'], 'wikidata_id': ['Q1', None]}), pages, facts,
                        pd.DataFrame({'wikidata_id': ['Q1'], 'type_id': [2], 'type_name': ['short film'], 'series_id': ['Q9'],
                                      'series_name': ['S'], 'part_number': [1], 'mpa_rating': [None]}),
                        pd.DataFrame({'wikidata_id': ['Q4'], 'maturity': ['teen'], 'maturity_source': ['predicted'],
                                      'maturity_confidence': [0.6]}))
    assert got.type_name[0] == 'short film' and got.maturity[2] == 'teen'
    assert got.title_id.tolist() == [0, 1, 2]
    assert got.filled_from_wikipedia.tolist() == [[], [], ['genres', 'directors']]  # year and runtime were known
    assert got.summary[0] == 'About A.' and got.summary[1:].isna().all()  # C redirects to its director
    assert got.wikipedia_revid[0] == 7
    assert got.wikidata_id.tolist() == ['Q1', 'Q3', 'Q4']
    assert got.streaming_id.isna().tolist() == [False, True, True]  # the Disney+ link is not published
    assert got.native_wiki_title[1] == 'C (film)' and pd.isna(got.industry[1])
    assert list(got) == ', '.join(EXPANDED_COLUMNS).split(', ')


def test_push_script_import_has_no_side_effects(monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, 'HfApi', lambda *a, **k: pytest.fail('import touched the Hub'))
    import scripts.push_hf_dataset  # noqa: F401


def test_push_fills_in_the_repo_id_in_one_commit(monkeypatch, tmp_path):
    import huggingface_hub
    from scripts import push_hf_dataset as push
    for name in push.FILES:
        (tmp_path / name).write_text('load_dataset("<repo-id>")', encoding='utf-8')
    commits = []

    class Hub:
        def create_repo(self, *a, **k): pass
        def create_commit(self, **k): commits.append(k)

    monkeypatch.setattr(push, 'FOLDER', tmp_path)
    monkeypatch.setattr(huggingface_hub, 'HfApi', Hub)
    push.main(['--repo-id', 'me/films'])
    files = {op.path_in_repo: op.path_or_fileobj for op in commits[0]['operations']}
    assert len(commits) == 1 and list(files) == push.FILES
    assert files['README.md'] == b'load_dataset("me/films")'


@built
def test_schema_and_ids():
    df = pd.read_parquet(HF / 'titles.parquet')
    need = {'id', 'title', 'year', 'type', 'genres', 'description', 'platforms', 'decade', 'is_international',
            'wikidata_id', 'imdb_id', 'rt_score', 'metacritic', 'awards_won', 'award_noms', 'subjects',
            'wikipedia_title', 'wikipedia_url', 'wikipedia_revid', 'summary', 'plot_text', 'reception', 'production',
            'budget_text', 'box_office_text', 'wiki_categories'}
    assert need <= set(df.columns)
    assert not {'imdb_rating', 'num_votes'} & set(df.columns)
    assert df.id.is_unique and df.id.isin(load_catalog().id).all()
    assert not df.platforms.map(lambda p: 'Disney+' in p).any()
    has_text = df.summary.notna() | df.plot_text.notna()
    assert df.loc[has_text, ['wikipedia_url', 'wikipedia_revid']].notna().all().all()


@built
def test_vectors():
    v = pd.read_parquet(HF / 'embeddings.parquet')
    assert v.id.tolist() == pd.read_parquet(HF / 'titles.parquet').id.tolist()
    m = np.stack(v.embedding)
    assert m.shape[1] == 384
    np.testing.assert_allclose(np.linalg.norm(m, axis=1), 1, atol=1e-3)


@built
def test_card_lists_sources_and_licences():
    card = (HF / 'README.md').read_text(encoding='utf-8')
    for text in ['netflix-shows', 'amazon-prime-movies-and-tv-shows', 'disney-movies-and-tv-shows', 'Original Authors',
                 'CC0', 'Wikidata', 'Wikipedia', 'CC BY-SA 4.0', 'license: cc-by-sa-4.0', 'bge-small-en-v1.5', 'MIT',
                 'IMDb', 'MovieLens']:
        assert text in card, text


@pytest.mark.skipif(not (ROOT / 'data' / 'wikidata.parquet').exists(), reason='run python -m mini_imdb.data.wikidata')
def test_wikidata_ids_are_current():
    ids = pd.read_parquet(ROOT / 'data' / 'wikidata.parquet').id
    assert ids.is_unique and ids.isin(load_catalog().id).all()
