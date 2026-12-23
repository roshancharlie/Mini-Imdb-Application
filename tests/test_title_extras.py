import pandas as pd
import pytest

from scripts.title_extras import extras, part_in_title


@pytest.mark.parametrize('title, part', [('Toy Story 3', 3), ('Rocky II', 2), ('Kill Bill: Vol. 2', 2), ('The Godfather Part II', 2),
                                         ('Alien', None), ('2012', None), ('Malcolm X', None), ('Avengers: Age of Ultron', None)])
def test_part_in_title(title, part):
    assert part_in_title(title) == part


def test_extras_pick_the_specific_kind_and_the_numbered_or_smaller_series():
    titles = pd.DataFrame({'wikidata_id': ['Q1', 'Q2', 'Q3', 'Q4'], 'title': ['Avengers', 'Thor', 'Rocky II', 'Apollo 13'],
                           'type': ['Movie', 'Movie', 'Movie', 'TV Show']})
    rows = pd.DataFrame([('Q1', 'kind', 'Q11424', None), ('Q1', 'kind', 'Q24862', None), ('Q4', 'kind', 'Q1259759', None),
                         ('Q1', 'series', 'QMarvel', None), ('Q1', 'series', 'QAvengers', None), ('Q2', 'series', 'QMarvel', None),
                         ('Q3', 'series', 'QRocky', None), ('Q3', 'mpa', 'QPG', None)], columns=['i', 'k', 'v', 'n'])
    got = extras(titles, rows, {'QAvengers': 'The Avengers', 'QPG': 'PG'})
    assert got.type_name.tolist() == ['short film', 'film', 'film', 'miniseries'] and got.type_id.tolist() == [2, 0, 0, 11]
    assert got.series_name[0] == 'The Avengers' and got.series_id[1] == 'QMarvel'
    assert got.part_number[2] == 2 and pd.isna(got.part_number[3])  # not in a series: 13 is just its name
    assert got.mpa_rating[2] == 'PG'
