import json
import time

import numpy as np
import pandas as pd
import pytest

from mini_imdb.config import INDEX
from mini_imdb.data.catalog import load_catalog
from mini_imdb.recommend.diversify import STRATEGIES, diversify


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_diversify_contract(strategy):
    rng = np.random.default_rng(0)
    emb, scores = rng.random((30, 8)), rng.random(30)
    assert list(diversify(emb, scores, 10, strategy, 0)) == list(np.argsort(-scores)[:10])
    for level in (0.1, 0.5, 1.0):
        picked = diversify(emb, scores, 10, strategy, level)
        assert len(picked) == len(set(picked)) == 10
    assert len(diversify(emb, scores, 99, strategy, 0.5)) == 30
    assert len(diversify(emb[:0], scores[:0], 5, strategy, 0.5)) == 0
    # identical items make the similarity matrix rank 1
    assert len(set(diversify(np.ones((6, 3)), scores[:6], 6, strategy, 0.3))) == 6


@pytest.mark.parametrize('strategy', STRATEGIES)
def test_diversify_skips_a_near_copy(strategy):
    emb = np.array([[1, 0], [1, 0.01], [0, 1]])
    assert 2 in diversify(emb, [0.9, 0.89, 0.8], 2, strategy, 0.8)


@pytest.fixture(scope='module')
def rec():
    if not (INDEX / 'ids.json').exists():
        pytest.skip('no data/index: run python scripts/build_index.py')
    from mini_imdb.recommend.similar import Recommender
    return Recommender.load()


@pytest.fixture(scope='module')
def seed():
    cat = load_catalog()
    return cat.id[(cat.title == 'Inception') | (cat.title == 'The Matrix')].iloc[0] if \
        cat.title.isin(['Inception', 'The Matrix']).any() else cat.id.iloc[0]


def test_similar(rec, seed):
    got = rec.similar(seed, k=10)
    ids = [i for i, _, _ in got]
    assert len(ids) == len(set(ids)) == 10 and seed not in ids
    assert all(reason for _, _, reason in got)
    assert [s for _, s, _ in rec.similar(seed, diversity=0)] == sorted((s for _, s, _ in rec.similar(seed, diversity=0)),
                                                                       reverse=True)


@pytest.mark.parametrize('kwargs', [dict(types=['TV Show']), dict(platforms=['Disney+']),
                                    dict(types=['Movie'], platforms=['Netflix'], quality_w=0.3, diversity=0.3)])
def test_filters_still_return_k(rec, seed, kwargs):
    cat = load_catalog().set_index('id')
    got = rec.similar(seed, k=10, **kwargs)
    assert len(got) == 10
    for i, _, _ in got:
        assert cat.type[i] in kwargs.get('types', ['Movie', 'TV Show'])
        assert not set(cat.platforms[i]).isdisjoint(kwargs.get('platforms', cat.platforms[i]))


def test_reason_without_shared_people(rec):
    cat = rec.cat
    bare = cat.id[(cat.cast.str.len() == 0) & (cat.directors.str.len() == 0) & (cat.countries.str.len() == 0)].iloc[0]
    assert all(reason for _, _, reason in rec.similar(bare))


def test_scores_of_several_titles_equal_one_at_a_time(rec, seed):
    rows = [rec.row[seed], 1]
    together = rec.scores(rows)
    assert together.shape == (len(load_catalog()), 2) and np.isfinite(together).all()
    assert np.allclose(together, np.hstack([rec.scores([r]) for r in rows]), atol=1e-5)


def test_fast(rec, seed):
    rec.similar(seed, quality_w=0.3)    # first call reads the ratings file
    for strategy in STRATEGIES:
        start = time.perf_counter()
        rec.similar(seed, platforms=['Netflix'], quality_w=0.3, strategy=strategy)
        assert time.perf_counter() - start < 0.2


def test_load_refuses_stale_index(tmp_path):
    from mini_imdb.recommend.similar import Recommender
    (tmp_path / 'ids.json').write_text(json.dumps(load_catalog().id.tolist()[::-1]))
    with pytest.raises(RuntimeError, match='out of date'):
        Recommender.load(tmp_path)


def test_index_ids_match_catalogue():
    path = INDEX / 'ids.json'
    if not path.exists():
        pytest.skip('no data/index: run python scripts/build_index.py')
    assert json.loads(path.read_text()) == list(load_catalog().id)


def test_plots_are_english_only_and_optional(tmp_path):
    from scripts import build_index
    pd.DataFrame({'id': ['a', 'a', 'b', 'c'], 'lang': ['en', 'en', 'ta', 'en'],
                  'plot_text': ['First plot.', 'Duplicate.', 'Tamil plot.', '']}).to_parquet(tmp_path / 'p.parquet')
    assert build_index.plots(tmp_path / 'p.parquet') == {'a': 'First plot.'}
    assert build_index.plots(tmp_path / 'missing.parquet') == {}


def test_same_language_bonus_and_country_fallback(tmp_path):
    from scipy.sparse import csr_matrix
    from mini_imdb.recommend.similar import Recommender, original_languages
    cat = pd.DataFrame({'id': ['a', 'b', 'c', 'd'], 'title': list('ABCD'), 'year': [2000] * 4, 'type': ['Movie'] * 4,
                        'countries': [['India'], ['India'], ['United States'], []]})
    pd.DataFrame({'id': ['a', 'c'], 'original_language': [['Tamil'], []]}).to_parquet(tmp_path / 'w.parquet')
    langs = original_languages(cat, tmp_path / 'w.parquet')
    assert langs == ['Tamil', 'Hindi', 'English', None]  # Wikidata first, then the country, else unknown
    pd.DataFrame({'id': ['a', 'c'], 'original_language': [['English', 'Hindi'], ['French', 'German']]}).to_parquet(
        tmp_path / 'w.parquet')
    # of several, the country's own language, else the first
    assert original_languages(cat, tmp_path / 'w.parquet') == ['Hindi', 'Hindi', 'French', None]
    R = Recommender(cat, csr_matrix(np.ones((4, 1))), np.ones((4, 2)), year_w=0, langs=['Hindi', 'Hindi', None, None],
                    lang_w=0.1)
    assert R.scores([0])[:, 0].round(3).tolist() == [1.1, 1.1, 1.0, 1.0]  # unknown never matches unknown


def test_topics_reward_overlap_and_missing_ones_are_neutral(tmp_path):
    from scipy.sparse import csr_matrix
    from mini_imdb.recommend.similar import Recommender
    from scripts import build_index
    cat = pd.DataFrame({'id': list('abcd'), 'title': list('ABCD'), 'year': [2000] * 4, 'type': ['Movie'] * 4})
    time_travel, sea = 'Films about time travel', 'Films set at sea'
    pd.DataFrame({'id': ['a', 'b', 'c'], 'lang': ['en'] * 3, 'categories': [
        [time_travel, '2010 films'], [time_travel, 'Films that won an Academy Award'], [sea, sea]]}
    ).to_parquet(tmp_path / 'p.parquet')
    assert build_index.topics([time_travel, '2010 films', 'Hindi-language films']) == [time_travel]
    assert build_index.topic_texts(cat, tmp_path / 'p.parquet') == [time_travel, time_travel, f'{sea}. {sea}', '']
    assert build_index.topic_texts(cat, tmp_path / 'missing.parquet') == [''] * 4
    assert not build_index.embed_topics(['', '']).any()  # no topics: no model needed
    X = np.array([[1, 0], [1, 0], [0, 1], [0, 0]], np.float32)
    R = Recommender(cat, csr_matrix(np.ones((4, 1))), np.ones((4, 2)), year_w=0, topics=X, topic_w=0.3)
    a, d = R.scores([0, 3]).T
    assert a.round(3).tolist() == [1.1, 1.1, 0.8, 1.0]  # around the mean of the known ones; d has no topics: 0
    assert d.round(3).tolist() == [1.0] * 4
    V = R.vectors([0, 1, 2])  # same words and embeddings: only the topics tell c apart
    assert np.allclose(V[0], V[1]) and not np.allclose(V[0], V[2])


def test_films_the_same_people_like(tmp_path):
    from scipy.sparse import csr_matrix
    from mini_imdb.recommend.similar import NOTHING_SHARED, Recommender, also_liked
    cat = pd.DataFrame({'id': list('abcd'), 'title': list('ABCD'), 'year': [2000] * 4, 'type': ['Movie'] * 4,
                        **{c: [[]] * 4 for c in ('genres', 'countries', 'cast', 'directors')}})
    np.savez(tmp_path / 'liked.npz', films=['a', 'b', 'c', 'gone'],
             score=np.array([[0, 1, .5, 1], [1, 0, -.5, 1], [.5, -.3, 0, 1], [1] * 4]))
    liked = also_liked(cat, tmp_path / 'liked.npz')
    R = Recommender(cat, csr_matrix(np.ones((4, 1))), np.ones((4, 2)), year_w=0, liked=liked)
    for_b = R.scores([1])[:, 0]
    assert for_b[0] > for_b[3] > for_b[2]  # A yes, D not in the chats, C less than people like C anyway
    assert R.reason(1, 0) == 'Liked by people with similar taste' and R.reason(1, 2) == R.reason(1, 3) == NOTHING_SHARED
    assert also_liked(cat, tmp_path / 'none.npz') is None


def test_same_series_is_rewarded_and_named(tmp_path):
    from scipy.sparse import csr_matrix
    from mini_imdb.recommend.similar import Recommender, series_ids
    cat = pd.DataFrame({'id': ['a', 'b', 'c'], 'title': list('ABC'), 'year': [2000] * 3, 'type': ['Movie'] * 3,
                        **{c: [[], [], []] for c in ('directors', 'cast', 'genres', 'countries')}})
    pd.DataFrame({'id': ['a', 'b', 'c'], 'wikidata_id': ['Q1', 'Q2', 'Q3']}).to_parquet(tmp_path / 'w.parquet')
    # the last is a critics' list, not a series
    pd.DataFrame({'wikidata_id': ['Q1', 'Q2', 'Q3'], 'series_id': ['Q9', 'Q9', 'Q26705935']}).to_parquet(tmp_path / 'x.parquet')
    series = series_ids(cat, tmp_path / 'w.parquet', tmp_path / 'x.parquet')
    assert series == ['Q9', 'Q9', None] and series_ids(cat, tmp_path / 'none.parquet') == [None] * 3
    R = Recommender(cat, csr_matrix(np.ones((3, 1))), np.ones((3, 2)), year_w=0, series=series, series_w=0.2)
    assert R.scores([0, 2]).round(3).T.tolist() == [[1.2, 1.2, 1.0], [1.0, 1.0, 1.0]]  # no series matches nothing
    assert R.reason(0, 1).startswith('Same series') and 'series' not in R.reason(0, 2)
