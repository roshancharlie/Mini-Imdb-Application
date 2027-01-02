import pandas as pd
import pytest

from mini_imdb.data.catalog import load_catalog
from mini_imdb.data.ratings import match
from mini_imdb.recommend import quality


def test_weighted_rating_by_hand():
    # 100 votes at 9.0, prior 6.0 worth 300 votes: (900 + 1800) / 400
    assert quality.weighted_rating(9.0, 100, 6.0, 300) == pytest.approx(6.75)


@pytest.fixture
def rated(monkeypatch):
    """Synthetic ratings for every other catalogue title, plus one perfect score from 5 voters."""
    cat = load_catalog()
    half = cat.iloc[::2]
    r = pd.DataFrame({'id': half.id, 'imdb_id': 'tt' + half.id, 'imdb_rating': [4 + i % 50 / 10 for i in range(len(half))],
                      'num_votes': [200 + i * 37 % 90_000 for i in range(len(half))]})
    fluke = r.id.iloc[0]
    r.loc[r.id == fluke, ['imdb_rating', 'num_votes']] = [10.0, 5]
    monkeypatch.setattr(quality, 'load_ratings', lambda: r)
    return cat, r, fluke


def test_quality_scores(rated):
    cat, r, fluke = rated
    s = quality.quality_scores()
    assert list(s.index) == list(cat.id) and s.between(0, 1).all()
    unmatched = s[~s.index.isin(r.id)]
    assert unmatched.groupby(cat.set_index('id').type[unmatched.index]).nunique().eq(1).all()  # one prior per type
    assert unmatched.between(0.2, 0.8).all()
    sub = cat.iloc[100:200]
    pd.testing.assert_series_equal(quality.quality_scores(sub), s.loc[list(sub.id)])
    assert s[fluke] < 0.95


def test_acclaimed_filters(rated):
    cat, r, fluke = rated
    top = quality.acclaimed(k=50)
    assert len(top) == 50 and list(top.columns) == quality.COLUMNS and fluke not in set(top.id)
    assert top.score.is_monotonic_decreasing and set(top.id) <= set(r.id)
    info = cat.set_index('id')
    out = quality.acclaimed(type='Movie', genre='Dramas', decade=2010, country='India', platform='Netflix')
    rows = info.loc[out.id]
    assert len(out) and (rows.type == 'Movie').all() and rows.year.between(2010, 2019).all()
    assert all('drama' in g for g in rows.genres) and all('India' in c for c in rows.countries)
    assert all('Netflix' in p for p in rows.platforms)
    assert quality.acclaimed(type='Movie', genre='no such genre').empty
    gems = quality.acclaimed(k=50, hidden_gems=True)
    assert len(gems) and (gems.num_votes >= quality.GEM_MIN_VOTES).all()
    assert gems.num_votes.median() < r.num_votes.quantile(0.75)


def test_match():
    def title(tconst, kind, name, start, votes, end='\\N', runtime='100'):
        return {'tconst': tconst, 'titleType': kind, 'primaryTitle': name, 'originalTitle': name, 'startYear': start,
                'endYear': end, 'runtimeMinutes': runtime, 'averageRating': 7.0, 'numVotes': votes}

    imdb = pd.DataFrame([
        title('exact', 'movie', 'Heat', '1995', 10), title('near', 'movie', 'Heat', '1996', 999),
        title('cjk', 'movie', '千と千尋', '2001', 999),
        title('old', 'tvSeries', 'Friends', '1994', 999, end='2004'), title('new', 'tvSeries', 'Friends', '2002', 5),
        title('short', 'short', 'Gag', '2000', 50, runtime='8'),
        title('nolength', 'short', 'Deep', '2017', 50, runtime='\\N'), title('seven', 'tvSeries', '7', '2002', 10),
    ])
    cat = pd.DataFrame({'id': ['heat', 'cjk', 'friends', 'gag', 'uhd', 'deep', 'seven'],
                        'title': ['Heat', '万引き', 'Friends', 'Gag', 'Heat (4K UHD)', 'Deep', '7 (Seven)'],
                        'year': [1995, 2001, 2003, 2000, 1995, 2017, 2019],
                        'type': ['Movie', 'Movie', 'TV Show', 'Movie', 'Movie', 'Movie', 'TV Show'],
                        'duration_min': [100, 100, None, 76, 100, 89, None],
                        'seasons': [None, None, 10, None, None, None, 1]})
    got = match(cat, imdb).set_index('id').imdb_id.to_dict()
    assert got == {'heat': 'exact', 'friends': 'old', 'uhd': 'exact'}
