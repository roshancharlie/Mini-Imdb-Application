"""No network: the provider call is replaced."""
import sys

import pytest

import requests

from mini_imdb.data import translate


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(translate, 'CACHE', tmp_path / 'translations.parquet')


@pytest.fixture
def calls(monkeypatch):
    made = []
    monkeypatch.setattr(translate, '_translate', lambda text, src: made.append(text) or f'EN {text}')
    return made


@pytest.mark.parametrize('text,lang', [
    ('Hola, ¿cómo estás?', 'es'), ('Dos hermanos descubren y liberan a las criaturas.', 'es'),
    ('Bu film bir ailenin hikayesini anlatıyor ve çok güzel.', 'tr'),
    ('Este filme conta a história de um homem que não desiste.', 'pt'),
    ("C'est un film sur une famille qui vit à Paris.", 'fr'),
    ('दिल चाहता है', 'hi'), ('마녀사냥', 'ko'), ('A plain English sentence about a film.', 'en'),
    ('The fiancé of Sofía Niño de Rivera visits the café.', 'en'),
    ('Guillermo del Toro and Alfonso Cuarón discuss director Fernando Frías de la Parra and his film.', 'en'),
    ('Evil Eye', 'en'), ('1984', 'und')])
def test_detect_lang(text, lang):
    assert translate.detect_lang(text) == lang


def test_english_is_returned_unchanged_and_not_sent(calls):
    assert translate.to_english(['Evil Eye', '']) == ['Evil Eye', '']
    assert calls == []


def test_second_call_is_served_from_cache(calls):
    assert translate.to_english(['마녀사냥', '마녀사냥']) == ['EN 마녀사냥'] * 2
    assert translate.to_english(['마녀사냥']) == ['EN 마녀사냥']
    assert calls == ['마녀사냥']


@pytest.mark.parametrize('error', [translate.QuotaExceeded('MYMEMORY WARNING'), requests.ConnectionError()])
def test_quota_or_network_error_stops_and_is_not_cached(monkeypatch, error):
    made = []

    def fail(text, src):
        made.append(text)
        raise error

    monkeypatch.setattr(translate, '_translate', fail)
    assert translate.to_english(['uno', 'dos'], ['es', 'es']) == ['uno', 'dos']
    assert made == ['uno'] and translate.load_cache().empty


def test_provider_error_returns_original_and_continues(monkeypatch):
    def fail(text, src):
        if text == 'uno':
            raise ValueError('bad reply')
        return 'two'

    monkeypatch.setattr(translate, '_translate', fail)
    assert translate.to_english(['uno', 'dos'], ['es', 'es']) == ['uno', 'two']


def test_missing_package_returns_original(monkeypatch):
    monkeypatch.setitem(sys.modules, 'translate', None)  # makes the import fail
    assert translate.to_english(['uno'], ['es']) == ['uno']


def test_warning_text_is_never_a_translation(monkeypatch):
    package = pytest.importorskip('translate')
    monkeypatch.setattr(package.Translator, 'translate', lambda self, text: 'MYMEMORY WARNING: quota used up')
    assert translate.to_english(['uno'], ['es']) == ['uno']
    assert translate.load_cache().empty


def test_accented_text_under_the_byte_limit_is_one_request(monkeypatch):
    package = pytest.importorskip('translate')
    sent = []
    monkeypatch.setattr(package.Translator, 'translate', lambda self, text: sent.append(text) or 'ok')
    text = 'canción ' * 40
    translate.to_english([text], ['es'])
    assert sent == [text]


def test_provider_error_with_odd_json_attribute_never_raises(tmp_path, monkeypatch):
    from mini_imdb.data import translate as tr

    class Odd(Exception):
        json = 'not a dict'  # some provider errors carry a non-dict body

    def boom(text, src):
        raise Odd('server said no')
    monkeypatch.setattr(tr, 'CACHE', tmp_path / 'translations.parquet')
    monkeypatch.setattr(tr, '_translate', boom)
    assert tr.to_english(['Hola, ¿cómo estás?'], ['es']) == ['Hola, ¿cómo estás?']


def test_langdetect_names_the_language_of_sentences_only():
    assert translate.detect_lang('¡Ay, mi madre!') == 'es'  # short: the clues (langdetect says so)
    assert translate.detect_lang('Un uomo torna nel suo paese e scopre che la famiglia del fratello è sparita.') == 'it'
    assert translate.detect_lang('15 Minute Ocean Meditation') == 'en'  # langdetect alone: not English
