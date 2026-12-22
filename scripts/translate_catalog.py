"""Translate the catalogue's non-English titles and descriptions; write data/catalog_en.parquet.

    python -m scripts.translate_catalog [--dry-run]

Safe to re-run: translations are cached, so each day's MyMemory quota goes to what is still missing.
"""
import argparse
import collections
import csv
import re

import pandas as pd

from mini_imdb.data import translate
from mini_imdb.data.catalog import ROOT, load_catalog, norm_title

OUT = ROOT / 'data' / 'catalog_en.parquet'
LATIN = {'es', 'fr', 'de', 'pt', 'it', 'tr', 'id', 'pl', 'nl', 'sv', 'da', 'no'}  # other guesses on titles are noise


def _words(text: str) -> list[str]:
    return re.findall(r'[^\W\d_]+', text)


def unseen_share(title: str, vocab: collections.Counter) -> float:
    """Share of a title's words that English descriptions never use in lower case."""
    words = _words(title)
    return sum(vocab[w.lower()] < 2 for w in words) / len(words) if words else 0.0


def imdb_foreign(cat: pd.DataFrame) -> set[str]:
    """Ids whose title is IMDb's original title and IMDb also lists a different (usually English) one."""
    basics, ratings = ROOT / 'data' / 'raw' / 'imdb' / 'title.basics.tsv.gz', ROOT / 'data' / 'ratings.parquet'
    if not (basics.exists() and ratings.exists()):
        return set()
    names = pd.read_csv(basics, sep='\t', usecols=['tconst', 'primaryTitle', 'originalTitle'],
                        quoting=csv.QUOTE_NONE, dtype=str)
    m = cat[['id', 'title']].merge(pd.read_parquet(ratings)[['id', 'imdb_id']]).merge(
        names, left_on='imdb_id', right_on='tconst')
    original = m.originalTitle.fillna('').map(norm_title)
    hit = (m.title.map(norm_title) == original) & (original != m.primaryTitle.fillna('').map(norm_title))
    return set(m.id[hit])


def title_sources(cat: pd.DataFrame) -> list[str]:
    """Source language per title; 'en' means leave it alone."""
    vocab = collections.Counter(w for d in cat.description for w in _words(d) if w.islower())
    foreign = imdb_foreign(cat)
    out = []
    for i, title in zip(cat.id, cat.title):
        lang = translate.detect_lang(title)
        if lang in translate.SCRIPTS.values() and not all(c.isascii() or 'À' <= c <= 'ɏ' for c in title):
            out.append(lang)
        elif lang in LATIN and unseen_share(title, vocab) >= 0.5:
            out.append(lang)
        elif i in foreign and unseen_share(title, vocab) >= 0.5:
            out.append('autodetect')
        else:
            out.append('en')
    return out


def main(dry_run: bool = False):
    cat = load_catalog()
    titles = title_sources(cat)
    descriptions = [translate.detect_lang(d) for d in cat.description]
    votes = pd.Series(0, index=cat.id)
    ratings = ROOT / 'data' / 'ratings.parquet'
    if ratings.exists():
        votes = pd.read_parquet(ratings).drop_duplicates('id').set_index('id').num_votes.reindex(cat.id).fillna(0)

    out = pd.DataFrame({'id': cat.id, 'title_en': cat.title, 'description_en': cat.description,
                        'lang_title': titles, 'lang_description': descriptions})
    for field, lang_col, en_col in (('title', 'lang_title', 'title_en'),
                                    ('description', 'lang_description', 'description_en')):
        todo = [i for i, lang in enumerate(out[lang_col]) if lang not in ('en', 'und')]
        # non-Latin scripts first (unreadable and unsearchable as they are), then the most-voted titles
        todo.sort(key=lambda i: (out[lang_col][i] not in translate.SCRIPTS.values(), -votes.iloc[i]))
        texts, langs = [cat[field][i] for i in todo], [out[lang_col][i] for i in todo]
        print(f'{field}: {len(todo)} non-English, {sum(map(len, texts))} characters, '
              f'{dict(collections.Counter(langs).most_common())}')
        if dry_run:
            print('  ' + ' | '.join(texts[:80]))
            continue
        out.loc[todo, en_col] = translate.to_english(texts, langs)
        cache = translate.load_cache()
        cached = set(zip(cache.source, cache.src_lang))
        left = [(t, lang) for t, lang in zip(texts, langs) if (t, lang) not in cached]
        print(f'  translated {len(todo) - len(left)}, left {len(left)} ({sum(len(t) for t, _ in left)} characters); '
              f'by language: {dict(collections.Counter(lang for t, lang in zip(texts, langs) if (t, lang) in cached))}')
    if not dry_run:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        out.replace({'lang_title': {'autodetect': 'und'}}).to_parquet(OUT, index=False)
        print(f'wrote {OUT} ({len(out)} rows)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='list what would be sent, send nothing')
    main(parser.parse_args().dry_run)
