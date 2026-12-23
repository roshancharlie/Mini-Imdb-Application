import pandas as pd
import pytest

pytest.importorskip('mwparserfromhell')
from scripts.article_facts import article_facts, fill_gaps  # noqa: E402

KNOWN = {'genres': {'drama film': 'drama film', 'romantic drama film': 'romantic drama film'},
         'languages': {'bangla': 'Bangla', 'english': 'English'}, 'countries': {'united states': 'United States'}}
ARTICLE = '''{{Infobox film
| director = [[Ann Roy]]<br />Bo Li (co-director)
| starring = {{Plainlist|
* [[Cy Dee]]
* Ed Fox
}}
| runtime = 1 hour 45 minutes
| released = {{Film date|1999|5|1}}
| country = USA
| language = Silent; Bengali
}}
'A' is a film. {{IMDb title|0123456}}
[[Category:1990s American romantic drama films]] [[Category:Films set in Paris]]'''


def test_facts_from_an_article():
    assert article_facts(ARTICLE, KNOWN) == {
        'year': 1999, 'duration_min': 105.0, 'genres': ['romantic drama film'], 'countries': ['United States'],
        'languages': ['Bangla'], 'directors': ['Ann Roy', 'Bo Li'], 'cast': ['Cy Dee', 'Ed Fox'], 'imdb_id': 'tt0123456'}
    assert not any(article_facts('No infobox here.', KNOWN).values())


def test_only_gaps_are_filled_and_named():
    df = pd.DataFrame({'wikidata_id': ['Q1', 'Q2', 'Q3'], 'type': ['Movie', 'TV Show', 'Movie'], 'genres': [[], [], []],
                       'year': pd.array([2001, None, None], 'Int64'), 'duration_min': [None, None, 90.0], 'countries': [[], [], []],
                       'languages': [['English'], [], []], 'directors': [['X'], [], []], 'cast': [[], [], []],
                       'imdb_id': [None, None, 'tt0123456'], 'industry': [None, None, 'Hollywood']})
    got = fill_gaps(df, pd.DataFrame([{'wikidata_id': q, **article_facts(ARTICLE, KNOWN)} for q in ('Q1', 'Q2')]))
    assert got.year.tolist()[:2] == [2001, 1999] and got.directors[0] == ['X']  # Wikidata wins
    assert got.filled_from_wikipedia[0] == ['duration_min', 'genres', 'countries', 'cast']
    assert pd.isna(got.duration_min[1]) and got.genres[1] == []  # not for shows
    assert got.imdb_id.isna().tolist() == [True, True, False]  # an id another title already has is not reused
    assert got.industry[0] == 'Hollywood' and got.filled_from_wikipedia[2] == []
