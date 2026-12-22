import io
import tarfile

import numpy as np
import pytest
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from mini_imdb.data import tmdb
from mini_imdb.data.catalog import load_catalog
from mini_imdb.reviews import sentiment, store
from mini_imdb.reviews.mood import mood_scores
from scripts import fetch_reviews

model = pytest.mark.skipif(not sentiment.MODEL.exists(), reason='run python -m scripts.train_sentiment')


@model
def test_negation_and_praise():
    assert [label for label, _ in sentiment.predict(['This movie was not good at all.', 'An absolute masterpiece.'])] \
        == ['Negative', 'Positive']
    assert sentiment.predict([]) == []
    assert sentiment.predict([''])[0][1] <= 1


@model
def test_numpy_matches_sklearn():
    z = np.load(sentiment.MODEL)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, vocabulary=z['terms'].tolist())
    vec.idf_ = z['idf'].astype(np.float64)
    clf = LogisticRegression()
    clf.classes_, clf.coef_, clf.intercept_ = np.array([0, 1]), z['coef'][None, :], np.atleast_1d(z['intercept'])
    texts = load_catalog().description.iloc[::97].head(200).tolist()
    ours = [p if label == 'Positive' else 1 - p for label, p in sentiment.predict(texts)]
    np.testing.assert_allclose(ours, clf.predict_proba(vec.transform(texts))[:, 1], rtol=1e-5)


@model
def test_aspects():
    found = sentiment.aspects('The acting was wooden but the music was lovely')
    assert set(found) == {'acting', 'music'}
    assert found['acting'][0] == 'Negative' and found['music'][0] == 'Positive'


@model
def test_split_reviews():
    reviews = ['A wonderful, moving film with superb performances.', 'Brilliant. I loved every minute of it.',
               'Great!', 'Terrible, boring and a complete waste of time.', 'The worst script I have ever seen.']
    positive, negative = sentiment.split_reviews(reviews + reviews, n=2)
    assert len(positive) == 2 and len(negative) == 2
    for side, label in ((positive, 'Positive'), (negative, 'Negative')):
        assert all(sentiment.predict([r['text']])[0][0] == label and set(r) == {'text', 'prob', 'aspects'} for r in side)
    assert 'Great!' not in [r['text'] for r in positive]  # one-liners rank last
    for side in (positive, negative):
        scores = [r['prob'] * min(1, len(r['text'].split()) / 60) for r in side]
        assert scores == sorted(scores, reverse=True)
    assert sentiment.split_reviews([]) == ([], [])


def test_reviews_for_missing_file(monkeypatch, tmp_path):
    monkeypatch.setattr(store, 'PATH', tmp_path / 'none.parquet')
    assert store.reviews_for('tt0000001') == []


def test_parse_and_reviews_for(monkeypatch, tmp_path):
    files = {'aclImdb/train/urls_pos.txt': 'http://www.imdb.com/title/tt0000001/usercomments\n',
             'aclImdb/test/urls_neg.txt': 'http://www.imdb.com/title/tt0000002/usercomments\n',
             'aclImdb/train/pos/0_9.txt': 'Lovely.<br />Truly.', 'aclImdb/test/neg/0_2.txt': 'Dull.'}
    with tarfile.open(tmp_path / 'a.tar.gz', 'w:gz') as tar:
        for name, text in files.items():  # urls files first, as in the real archive
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            tar.addfile(info, io.BytesIO(text.encode()))
    df = fetch_reviews.parse(tmp_path / 'a.tar.gz').set_index('imdb_id')
    assert df.loc['tt0000001'].tolist() == ['Lovely. Truly.', 'Positive', 'train']
    assert df.loc['tt0000002'].tolist() == ['Dull.', 'Negative', 'test']
    df.reset_index().to_parquet(tmp_path / 'r.parquet')
    monkeypatch.setattr(store, 'PATH', tmp_path / 'r.parquet')
    assert store.reviews_for('tt0000002') == ['Dull.']
    assert store.reviews_for('tt9999999') == []


def test_tmdb_without_key(monkeypatch):
    monkeypatch.delenv('TMDB_API_KEY', raising=False)
    monkeypatch.setattr(requests, 'get', lambda *a, **k: pytest.fail('no request without a key'))
    assert tmdb.poster_url('Heat', 1995) is None
    assert tmdb.reviews('Heat', 1995) == []


def test_tmdb_mocked(monkeypatch):
    class Response:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def get(url, params, **kwargs):
        if url.endswith('/search/movie'):
            return Response({'results': [{'id': 949, 'title': 'Heat', 'poster_path': '/h.jpg'}]})
        return Response({'results': [{'content': 'one'}, {'content': 'two'}]})

    monkeypatch.setenv('TMDB_API_KEY', 'test-key')
    monkeypatch.setattr(requests, 'get', get)
    tmdb._find.cache_clear()
    tmdb._reviews.cache_clear()
    assert tmdb.poster_url('Heat', 1995) == 'https://image.tmdb.org/t/p/w342/h.jpg'
    assert tmdb.reviews('Heat', 1995, n=1) == ['one']

    def timeout(*args, **kwargs):
        raise requests.Timeout

    monkeypatch.setattr(requests, 'get', timeout)
    assert tmdb.poster_url('Ronin', 1998) is None
    assert tmdb.reviews('Ronin', 1998) == []
    tmdb._find.cache_clear()
    tmdb._reviews.cache_clear()


def test_mood_scores():
    cat = load_catalog().iloc[::-1]
    moods = mood_scores(cat)
    assert list(moods.columns) == ['id', 'light', 'tense', 'dark', 'uplifting']
    assert moods.id.tolist() == cat.id.tolist()
    values = moods.iloc[:, 1:]
    assert values.min().min() >= 0 and values.max().max() <= 1
