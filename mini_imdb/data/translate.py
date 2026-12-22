"""Non-English text to English with the `translate` package (MyMemory, anonymous), cached on disk.
fastText's language model, run by mini_imdb.data.langid, names the language.

MyMemory is a third-party web service: whatever is passed to to_english() leaves the machine.
Anonymous limits: 5,000 characters a day, 500 bytes a request.
"""
import functools
import hashlib
import html
import os
import re
import textwrap
import unicodedata

import pandas as pd

from mini_imdb.data import langid
from mini_imdb.data.catalog import ROOT

CACHE = ROOT / 'data' / 'translations.parquet'
COLUMNS = ['hash', 'src_lang', 'source', 'english', 'provider']
SCRIPTS = {'DEVANAGARI': 'hi', 'HANGUL': 'ko', 'HIRAGANA': 'ja', 'KATAKANA': 'ja', 'CJK': 'zh', 'ARABIC': 'ar',
           'TAMIL': 'ta', 'TELUGU': 'te', 'KANNADA': 'kn', 'MALAYALAM': 'ml', 'BENGALI': 'bn', 'GUJARATI': 'gu',
           'GURMUKHI': 'pa', 'THAI': 'th', 'CYRILLIC': 'ru', 'GREEK': 'el', 'HEBREW': 'he'}
# common words per language, minus those that are also English ('son', 'die', 'her', 'do')
STOPWORDS = {lang: set(words.split()) for lang, words in {
    'es': 'el la los las un una y de del que en por para con su sus es al más pero este esta como cómo estás hola',
    'pt': 'os um uma e de da dos das que em por para com seu sua não é mais como ao você está isso muito',
    'fr': 'le la les un une et de des du au aux est dans pour sur avec sa ses qui que pas je vous nous très',
    'tr': 'bir ve bu için ile çok ama gibi olan daha sonra',
    'it': 'il lo gli un una e che di per con non sono della nel',
    'de': 'der das und ist ein eine nicht mit auf für dem zu'}.items()}
ENGLISH = set('the a an and of to in is are his her their with for on as when from this that he she they it you'.split())
MARKS = {'es': '¿¡ñ', 'tr': 'ğışİ', 'pt': 'ãõ', 'fr': 'êèœ', 'de': 'ß'}


def detect_lang(text: str) -> str:
    """ISO 639-1 code; 'und' for text without letters.

    The clues below decide whether text is foreign; fastText's lid.176 (mini_imdb.data.langid) names the language
    when it is fairly sure, and marks long text foreign only when it is very sure. Alone, fastText called 2,406
    catalogue titles foreign (vs 87): short titles get low confidence ('Evil Eye': es, 0.28).
    Without the model file, the clues alone decide."""
    guess = _clues(text)
    found = langid.lang(text) if guess != 'und' else None
    if found is None:
        return guess
    code, p = found
    if guess != 'en':
        return code if p >= 0.5 else guess
    sentence = len(re.findall(r'[^\W\d_]+', str(text))) >= 10
    return code if sentence and p >= 0.9 else 'en'


def _clues(text: str) -> str:
    """ISO 639-1 code; 'und' for text without letters. Reliable on non-Latin scripts and sentences.

    Latin-script text is foreign only with two or more clues that outnumber its English words,
    so most short titles come out as 'en'.
    """
    text = str(text)
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 'und'
    scripts = [SCRIPTS[s] for s in (unicodedata.name(c, '?').split()[0] for c in letters) if s in SCRIPTS]
    if len(scripts) >= 0.3 * len(letters):
        return 'ja' if 'ja' in scripts else max(set(scripts), key=scripts.count)
    words = re.findall(r'[^\W\d_]+', unicodedata.normalize('NFC', text))
    # accented letters in capitalised words are usually names ('Niño'), so only lower-case words count
    plain = ''.join(w for w in words if w[0].islower()) + ''.join(c for c in text if c in '¿¡')
    lower = [w.lower() for w in words]
    scores = {lang: sum(w in stop for w in lower) + 2 * any(c in plain for c in MARKS.get(lang, ''))
              for lang, stop in STOPWORDS.items()}
    best = max(scores, key=scores.get)
    enough = scores[best] >= max(2, 0.2 * len(words))  # a long English sentence may name 'Guillermo del Toro' and more
    return best if enough and scores[best] > sum(w in ENGLISH for w in lower) else 'en'


class QuotaExceeded(Exception):
    pass


def _translate(text: str, src: str) -> str:
    """One request chain to MyMemory. The package is imported here so the app runs without it."""
    from translate import Translator
    translator = Translator(to_lang='en', from_lang=src)
    provider = translator.provider
    # the package defaults to plain HTTP, a fake browser User-Agent and no timeout; no email is ever set
    provider.base_url = 'https://api.mymemory.translated.net/get'
    provider.headers = {}  # requests' generic User-Agent
    provider.session = _session()
    # split only past the 500-byte limit: a mid-sentence cut garbles the translation
    width = 500 // max(len(c.encode()) for c in text)
    chunks = [text] if len(text.encode()) <= 500 else textwrap.wrap(text, width)
    parts = [translator.translate(p) for p in chunks]
    if any(p.startswith('MYMEMORY WARNING') for p in parts):
        raise QuotaExceeded(parts[0])
    return html.unescape(' '.join(p.strip() for p in parts)).strip()


def _session():
    import requests
    session = requests.Session()
    session.get = functools.partial(session.get, timeout=15)
    return session


def load_cache() -> pd.DataFrame:
    try:
        return pd.read_parquet(CACHE)
    except Exception:  # missing or unreadable: behave as empty
        return pd.DataFrame(columns=COLUMNS)


def _save(rows: list[tuple]):
    if not rows:
        return
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_suffix('.tmp')
    pd.concat([load_cache(), pd.DataFrame(rows, columns=COLUMNS)]).drop_duplicates(['hash', 'src_lang']).to_parquet(
        tmp, index=False)
    os.replace(tmp, CACHE)


def to_english(texts: list[str], src_langs: list[str] | None = None) -> list[str]:
    """English for each text, or the original where it is already English or cannot be translated.

    Only successful translations are cached. A quota or network error stops further requests in this call.
    """
    import requests
    src_langs = src_langs or [detect_lang(t) for t in texts]
    cache = load_cache()
    known = {(h, s): e for h, s, e in zip(cache['hash'], cache.src_lang, cache.english)}
    out, new, online = [], [], True
    try:
        for text, src in zip(texts, src_langs):
            english = text
            if src not in ('en', 'und') and str(text).strip():
                key = hashlib.sha1(text.encode()).hexdigest(), src
                if key in known:
                    english = known[key]
                elif online:
                    try:
                        result = _translate(text, src)
                        if result:
                            english = known[key] = result
                            new.append((*key, text, result, 'mymemory'))
                    except (QuotaExceeded, requests.RequestException, ImportError) as error:
                        online = False
                        print(f'translation stopped: {str(error)[:200]}')
                    except Exception as error:  # the package raises its own errors, with MyMemory's status
                        body = getattr(error, 'json', None)
                        status = body.get('responseStatus') if isinstance(body, dict) else None
                        online = str(status) != '429' and 'MYMEMORY WARNING' not in str(error)
                        print(f'not translated ({status}): {str(error)[:200]}')
                    if len(new) >= 20:
                        _save(new)
                        new = []
            out.append(english)
    finally:
        _save(new)
    return out
