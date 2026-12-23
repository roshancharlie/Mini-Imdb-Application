"""Build data/hf/: titles.parquet, embeddings.parquet, expanded.parquet and the dataset card. Does not upload anything.

Usage: python scripts/build_hf_dataset.py
Run `python -m mini_imdb.data.wikidata` and `python scripts/expand_titles.py` first (they write data/wikidata.parquet and
data/titles_expanded.parquet), then `python -m scripts.scrape_wikipedia --out data/wiki_pages_expanded.parquet` and
`python -m scripts.article_facts`, `python -m scripts.title_extras` and `python -m scripts.title_maturity`, and, for mood columns,
`python -m mini_imdb.reviews.mood`. Titles listed on Disney+ are left out: that file has no open licence.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mini_imdb.data.catalog import ROOT, load_catalog  # noqa: E402
from mini_imdb.data.wikipedia import INFOBOX, SECTIONS, wikipedia_articles  # noqa: E402
from mini_imdb.reviews import mood  # noqa: E402
from scripts.article_facts import fill_gaps  # noqa: E402
from scripts.title_extras import FILM_KINDS, SHOW_KINDS  # noqa: E402

CARD = Path(__file__).with_name('hf_card.md')
LISTS = ['subjects', 'original_language', 'narrative_locations', 'wiki_categories']
WIKI_COLUMNS = ['summary', *SECTIONS, *INFOBOX, 'wiki_categories', 'wikipedia_url', 'wikipedia_revid']

COLUMNS = {
    'id': 'stable row id (title-year slug), shared by both configs',
    'title, year, type': 'from the catalogue; `type` is Movie or TV Show; a show\'s `year` is usually its latest season',
    'genres, genres_raw': 'canonical genre labels (classification) and the platforms\' own labels',
    'description, cast, directors, countries, age_rating, duration_min, seasons': 'platform catalogue metadata',
    'platforms': 'Netflix / Prime Video listings in the source snapshot (not current availability)',
    'decade, is_international': 'derived: year bucket; true when production countries are known and exclude the US',
    'light, tense, dark, uplifting': 'derived mood scores, 0-1 (only if the mood model was available at build time)',
    'wikidata_id, imdb_id, match_method': 'Wikidata item, its IMDb title id (P345, a join key), how the row was matched',
    'rt_score, metacritic': 'Rotten Tomatoes % and Metacritic /100 as recorded in Wikidata (P444); sparse, may be dated',
    'awards_won, award_noms': 'number of P166 / P1411 statements in Wikidata (incomplete, not an official tally)',
    'subjects, original_language, narrative_locations': 'Wikidata P921, P364, P840 labels',
    'wikipedia_title, wikipedia_url, wikipedia_revid': 'the source article and revision (per-row attribution)',
    'summary, plot_text, reception, production, release_text, accolades': 'article lead and sections, as plain text',
    'infobox_*, budget_text, box_office_text': 'infobox values as written (free text, mixed currencies)',
    'wiki_categories': 'categories written in the article (template-added ones are absent)',
}

EXPANDED_COLUMNS = {
    'title_id': 'row number, 0 to n-1, in Wikidata id order; it can change in a new version, `wikidata_id` does not',
    'wikidata_id': 'Wikidata item, unique per row',
    'streaming_id': 'the `id` of the same title in config `titles`, if it is there',
    'title, original_title': 'English label (else another language\'s) and original title (P1476)',
    'year': 'earliest publication date (P577), or start date for shows; may be in the future for announced works',
    'type': 'Movie or TV Show',
    'type_id, type_name': 'finer kind from Wikidata P31: ' + ', '.join(f'{n} {name}' for n, name in sorted(
        {(0, 'film'), (10, 'television series'), *FILM_KINDS.values(), *SHOW_KINDS.values()})),
    'series_id, series_name': 'Wikidata series the title is part of (P179); known for a minority of titles',
    'part_number': 'place in that series: the number Wikidata gives (P1545), else the one in the title ("Rocky II")',
    'maturity': 'family, teen or adult; empty where nothing is known and the prediction is unsure',
    'maturity_source': '"platform rating", "US rating" (Wikidata P1657), "genre" (erotic films) or "predicted" from text, genres and countries',
    'maturity_confidence': 'for predictions only: the model\'s own probability, at least 0.6',
    'genres, countries, languages': 'Wikidata P136, P495, P364 + P407 labels',
    'industry': 'derived from languages and countries, e.g. Hollywood, Bollywood (Hindi), Tamil (Kollywood)',
    'directors, cast': 'Wikidata P57 and P161; at most 10 cast names, those with the most works in this table first',
    'duration_min': 'running time (P2047) in minutes, the shortest if several',
    'imdb_id': 'IMDb title id (P345), a join key',
    'enwiki_title, native_wiki_lang, native_wiki_title': 'article titles on English Wikipedia and, for other languages, its own',
    'summary, plot_text': 'English Wikipedia article lead and plot section, as plain text (CC BY-SA 4.0)',
    'wikipedia_url, wikipedia_revid': 'the source article and revision of that text (per-row attribution)',
    'filled_from_wikipedia': 'columns whose value was missing in Wikidata and was read from the article instead',
}
_PORN = re.compile(r'(?<!poverty )porn|sex tape|hentai|tentacle erotica', re.I)


def open_rows(cat: pd.DataFrame) -> pd.DataFrame:
    """Drop every title listed on Disney+, not only Disney-only ones: a merged row may carry that file's text."""
    return cat[cat.platforms.map(lambda p: 'Disney+' not in p)].reset_index(drop=True)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df['decade'] = df.year // 10 * 10
    df['is_international'] = pd.array([('United States' not in c) if len(c) else None for c in df.countries], 'boolean')
    return df


def expanded_rows(raw: pd.DataFrame, titles: pd.DataFrame, pages: pd.DataFrame, facts: pd.DataFrame,
                  extras: pd.DataFrame, maturity: pd.DataFrame) -> pd.DataFrame:
    """Works by the catalogue's people, with Wikidata facts and English Wikipedia text: nothing here says what a
    platform lists, except the link to `titles`. Pornographic films are left out: they name real people."""
    df = raw[~raw.genres.map(lambda g: any(_PORN.search(x) for x in g))].reset_index(drop=True)
    public = titles.dropna(subset=['wikidata_id']).drop_duplicates('wikidata_id').set_index('wikidata_id').id
    df['title_id'] = range(len(df))
    df['streaming_id'] = df.wikidata_id.map(public)
    df = fill_gaps(df, facts)
    df['industry'] = df.industry.replace('', None)
    for part in ('lang', 'title'):
        df[f'native_wiki_{part}'] = df.native_wiki.map(lambda v, part=part: v[part] if isinstance(v, dict) else None)
    # a redirect can lead to the director or a list of shows: keep only the article Wikidata links to
    linked = pages.title == pages.wikidata_id.map(raw.set_index('wikidata_id').enwiki_title)
    pages = pages[(pages.lang == 'en') & linked].drop_duplicates('wikidata_id').rename(columns={'url': 'wikipedia_url', 'revid': 'wikipedia_revid'})
    df = df.merge(pages[['wikidata_id', 'summary', 'plot_text', 'wikipedia_url', 'wikipedia_revid']], 'left', 'wikidata_id')
    df['wikipedia_revid'] = pd.to_numeric(df.wikipedia_revid).astype('Int64')
    df = df.merge(extras, 'left', 'wikidata_id').merge(maturity, 'left', 'wikidata_id')
    return df[[c for names in EXPANDED_COLUMNS for c in names.split(', ')]]


def build_card(df: pd.DataFrame, mood: bool, expanded: pd.DataFrame) -> str:
    def filled(column, df=df):
        return df[column].map(lambda v: len(v) > 0 if isinstance(v, (list, np.ndarray)) else pd.notna(v))

    cover = ''.join(
        f'| {c} | {filled(c)[df.type == "Movie"].mean():.0%} | {filled(c)[df.type == "TV Show"].mean():.0%} |\n'
        for c in ['wikidata_id', 'imdb_id', 'rt_score', 'metacritic', 'subjects', 'wikipedia_title', 'summary',
                  *[s for s in SECTIONS], *INFOBOX, 'wiki_categories'] if c in df)
    columns = ''.join(f'| `{k}` | {v} |\n' for k, v in COLUMNS.items())
    more = ''.join(f'| `{k}` | {v} |\n' for k, v in EXPANDED_COLUMNS.items())
    more_cover = ', '.join(f'{c} {filled(c, expanded).mean():.0%}' for c in (
        'year', 'genres', 'countries', 'languages', 'directors', 'cast', 'duration_min', 'imdb_id', 'enwiki_title',
        'summary', 'plot_text', 'series_id', 'part_number', 'maturity'))
    mood_note = ('Mood scores come from `mini_imdb.reviews.mood.mood_scores()` of the project.' if mood
                 else 'Mood scores were not available for this build, so those columns are absent.')
    return CARD.read_text(encoding='utf-8').format(
        total=len(df), movies=(df.type == 'Movie').sum(), shows=(df.type == 'TV Show').sum(),
        columns=columns, mood_note=mood_note, cover=cover, more=more, more_cover=more_cover, more_total=len(expanded),
        more_movies=(expanded.type == 'Movie').sum(), more_shows=(expanded.type == 'TV Show').sum(),
        linked=expanded.streaming_id.notna().sum(),
        filled=(expanded.filled_from_wikipedia.map(len) > 0).sum())


def embeddings(cat: pd.DataFrame) -> np.ndarray:
    """Reuse the recommender's index when it covers these rows, else compute the same vectors."""
    index = ROOT / 'data' / 'index'
    if (index / 'bge.npy').exists() and (index / 'ids.json').exists():
        rows = {i: n for n, i in enumerate(json.loads((index / 'ids.json').read_text()))}
        if cat.id.isin(rows).all():
            vectors = np.load(index / 'bge.npy')[cat.id.map(rows)].astype(np.float32)
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    from scripts.build_index import embed, plots
    return embed(cat, plot=plots()).astype(np.float32)


def main(out: Path = ROOT / 'data' / 'hf'):
    cat = open_rows(load_catalog())
    wikidata = pd.read_parquet(ROOT / 'data' / 'wikidata.parquet')
    df = cat.drop(columns='key').merge(wikidata, on='id', how='left')

    articles = wikipedia_articles(df.wikipedia_title.dropna())
    rows = [articles.get(t, {}) for t in df.wikipedia_title]
    for column in WIKI_COLUMNS:
        df[column] = pd.Series([r.get(column) for r in rows], index=df.index, dtype=object)
    df['wikipedia_revid'] = df.wikipedia_revid.astype('Int64')
    for column in LISTS:
        df[column] = df[column].map(lambda v: list(v) if isinstance(v, (list, np.ndarray)) else [])
    df = add_derived(df)

    # without its model file mood_scores() silently falls back to genre flags, which is not worth publishing
    if has_mood := mood.PATH.exists():
        df = df.merge(mood.mood_scores(load_catalog()), on='id', how='left')
    else:
        print('mood scores unavailable: columns left out')

    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / 'titles.parquet', index=False)
    pd.DataFrame({'id': df.id, 'embedding': list(embeddings(cat))}).to_parquet(out / 'embeddings.parquet', index=False)
    more = expanded_rows(pd.read_parquet(ROOT / 'data' / 'titles_expanded.parquet'), df,
                         pd.read_parquet(ROOT / 'data' / 'wiki_pages_expanded.parquet'),
                         pd.read_parquet(ROOT / 'data' / 'article_facts.parquet'),
                         pd.read_parquet(ROOT / 'data' / 'title_extras.parquet'),
                         pd.read_parquet(ROOT / 'data' / 'title_maturity.parquet'))
    more.to_parquet(out / 'expanded.parquet', index=False)
    (out / 'README.md').write_text(build_card(df, has_mood, more), encoding='utf-8')
    print(f'wrote {len(df)} rows to {out} (mood={has_mood})')


if __name__ == '__main__':
    main()
