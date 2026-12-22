"""Non-English text to English with the `translate` package (MyMemory, anonymous), cached on disk.

MyMemory is a third-party web service: whatever is passed to to_english() leaves the machine.
Anonymous limits: 5,000 characters a day, 500 bytes a request.
"""
import functools
import hashlib
import html
import os
import textwrap
import unicodedata

import pandas as pd

from mini_imdb.data.catalog import ROOT

CACHE = ROOT / 'data' / 'translations.parquet'
COLUMNS = ['hash', 'src_lang', 'source', 'english', 'model']
SCRIPTS = {'DEVANAGARI': 'hi', 'HANGUL': 'ko', 'HIRAGANA': 'ja', 'KATAKANA': 'ja', 'CJK': 'zh', 'ARABIC': 'ar',
           'TAMIL': 'ta', 'TELUGU': 'te', 'KANNADA': 'kn', 'MALAYALAM': 'ml', 'BENGALI': 'bn', 'GUJARATI': 'gu',
           'GURMUKHI': 'pa', 'THAI': 'th', 'CYRILLIC': 'ru', 'GREEK': 'el', 'HEBREW': 'he'}


def detect_lang(text: str) -> str:
    """ISO 639-1 code; 'und' for text without letters. Reliable on non-Latin scripts and sentences.

    Short Latin-script text (most titles) is a guess, so anything not clearly foreign is called 'en'.
    """
    letters = [c for c in str(text) if c.isalpha()]
    if not letters:
        return 'und'
    scripts = [SCRIPTS[s] for s in (unicodedata.name(c, '?').split()[0] for c in letters) if s in SCRIPTS]
    if len(scripts) >= 0.3 * len(letters):
        return 'ja' if 'ja' in scripts else max(set(scripts), key=scripts.count)
    # on 2-3 ASCII words langdetect calls 'Evil Eye' or 'Paradise Park' foreign, so those stay English
    if len(str(text).split()) < 5 and all(c.isascii() for c in letters):
        return 'en'
    try:
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0
        best = detect_langs(str(text))[0]
    except Exception:  # not installed, or no usable features
        return 'en'
    return best.lang.split('-')[0] if best.prob >= 0.9 else 'en'


class QuotaExceeded(Exception):
    pass


def _translate(text: str, src: str) -> str:
    """One request chain to MyMemory. The package is imported here so the app runs without it."""
    from translate import Translator
    translator = Translator(to_lang='en', from_lang=src)
    provider = translator.provider
    # the package defaults to plain HTTP, a fake browser User-Agent and no timeout
    provider.base_url = 'https://api.mymemory.translated.net/get'
    provider.headers = {'User-Agent': 'mini-imdb/1.0'}
    provider.session = _session()
    width = 500 // max(len(c.encode()) for c in text)
    parts = [translator.translate(p) for p in textwrap.wrap(text, width)]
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
                        status = getattr(error, 'json', {}).get('responseStatus')
                        online = str(status) != '429' and 'MYMEMORY WARNING' not in str(error)
                        print(f'not translated ({status}): {str(error)[:200]}')
                    if len(new) >= 20:
                        _save(new)
                        new = []
            out.append(english)
    finally:
        _save(new)
    return out
