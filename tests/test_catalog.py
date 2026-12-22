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
