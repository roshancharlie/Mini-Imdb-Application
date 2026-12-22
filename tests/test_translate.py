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


@pytest.mark.parametrize('text,lang', [('Hola, ¿cómo estás?', 'es'), ('दिल चाहता है', 'hi'), ('마녀사냥', 'ko'),
                                       ('A plain English sentence about a film.', 'en'), ('Evil Eye', 'en'),
                                       ('1984', 'und')])
def test_detect_lang(text, lang):
    if lang == 'es':
        pytest.importorskip('langdetect')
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


def test_missing_package_returns_original(monkeypatch):
    monkeypatch.setitem(sys.modules, 'translate', None)  # makes the import fail
    assert translate.to_english(['uno'], ['es']) == ['uno']


def test_warning_text_is_never_a_translation(monkeypatch):
    package = pytest.importorskip('translate')
    monkeypatch.setattr(package.Translator, 'translate', lambda self, text: 'MYMEMORY WARNING: quota used up')
    assert translate.to_english(['uno'], ['es']) == ['uno']
    assert translate.load_cache().empty
