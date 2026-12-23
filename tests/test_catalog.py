from mini_imdb.data.catalog import canon_genre, load_catalog, norm_title


def test_norm_title():
    assert norm_title('Matrix, The') == 'the matrix'
    assert norm_title('Spider-Man: No Way Home') == 'spider man no way home'
    assert norm_title('Agathe Cléry') == 'agathe clery'
    assert norm_title('7 años') == '7 anos'
    assert norm_title('शोले') == 'शोले'  # Devanagari vowel signs are kept


def test_canon_genre_merges_platform_vocabularies():
    assert canon_genre('Dramas') == canon_genre('Drama') == 'drama'
    assert canon_genre('Comedies') == 'comedy'


def test_catalog_is_one_row_per_title_with_unique_ids():
    cat = load_catalog()
    assert cat['id'].is_unique and cat['key'].is_unique
    assert set(cat['type']) == {'Movie', 'TV Show'}
    movies = cat[cat['type'] == 'Movie']
    assert movies['duration_min'].notna().mean() > 0.95
    assert cat['platforms'].map(len).max() >= 2  # some titles are on more than one service


def test_platform_test_uploads_are_dropped_but_real_titles_stay():
    titles = set(load_catalog().title)
    assert {'Johnny Test', 'The Alpha Test', 'Test', 'Attitude Test', 'Elfen Lied'} <= titles
    assert not {'ACT 2 - Series 10', 'Gamma smoke test', 'Movie10x', 'Asin_tombstone_test_target', 'Clip: 1'} & titles
