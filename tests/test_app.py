"""The Review analyzer's three paths, with reviews and the model replaced."""
import pytest

pytest.importorskip('gradio')
import app  # noqa: E402
from mini_imdb.reviews import sentiment  # noqa: E402


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(sentiment, 'predict', lambda texts: [('Positive', .9) if 'great' in t else ('Negative', .8)
                                                             for t in texts])
    monkeypatch.setattr(sentiment, 'aspects', lambda text: {})


def test_picked_title_uses_its_reviews(fake_model, monkeypatch):
    some_id = app.catalog().index[0]
    monkeypatch.setattr(app, 'title_reviews', lambda i: (['A great film.', 'A dull one.'], '**Critics\' scores**'))
    out = app.analyze_reviews('', some_id)
    assert out.startswith(f"## {app.catalog().loc[some_id].title}") and "Critics' scores" in out
    assert '1/2 positive' in out


def test_pasted_text_wins_over_the_title(fake_model, monkeypatch):
    monkeypatch.setattr(app, 'title_reviews', lambda i: pytest.fail('title reviews not needed'))
    assert '1/1 positive' in app.analyze_reviews('Truly great.', app.catalog().index[0])


def test_title_without_reviews(fake_model, monkeypatch):
    monkeypatch.setattr(app, 'title_reviews', lambda i: ([], ''))
    assert 'No reviews found' in app.analyze_reviews('', app.catalog().index[0])
    assert 'Pick a movie or series' in app.analyze_reviews('', None)
