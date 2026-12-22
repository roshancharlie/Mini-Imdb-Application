"""fastText's lid.176 run in NumPy. The real-model checks need data/models/lid.176.bin (python -m mini_imdb.data.langid)."""
import pytest

from mini_imdb.data import langid


def test_ngrams_count_utf8_characters_and_skip_bare_brackets():
    grams = set(langid._ngrams('<çok>'.encode(), 2, 3))
    assert '<ç'.encode() in grams and 'çok'.encode() in grams and b'k>' in grams
    assert all(len(g.decode()) in (2, 3) for g in grams)  # never half a character


def test_hash_reads_bytes_as_signed_like_fasttext():
    assert langid._hash(b'a') == ((2166136261 ^ 97) * 16777619) & 0xFFFFFFFF
    assert langid._hash(b'\xc3') == ((2166136261 ^ 0xFFFFFFC3) * 16777619) & 0xFFFFFFFF


def test_no_model_file_means_no_answer(monkeypatch, tmp_path):
    langid._model.cache_clear()
    monkeypatch.setattr(langid, 'MODEL', tmp_path / 'missing.bin')
    assert langid.lang('Bugün hava çok güzel') is None
    langid._model.cache_clear()


@pytest.mark.skipif(not langid.MODEL.exists(), reason='lid.176.bin not downloaded')
@pytest.mark.parametrize('text, code', [('Bugün hava çok güzel', 'tr'), ('Hola, ¿cómo estás?', 'es'),
                                        ('दिल चाहता है', 'hi'), ('A plain English sentence about a film.', 'en')])
def test_real_model(text, code):
    found, p = langid.lang(text)
    assert found == code and 0 < p <= 1
