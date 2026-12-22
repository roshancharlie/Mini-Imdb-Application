"""Build data/hf/: titles.parquet, embeddings.parquet and the dataset card. Does not upload anything.

Usage: python scripts/build_hf_dataset.py
Run `python -m mini_imdb.data.wikidata` first (it writes data/wikidata.parquet) and, for mood columns,
`python -m mini_imdb.reviews.mood`. Titles listed on Disney+ are left out: that file has no open licence.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mini_imdb.data.catalog import ROOT, load_catalog  # noqa: E402
from mini_imdb.data.wikipedia import INFOBOX, SECTIONS, wikipedia_articles  # noqa: E402
from mini_imdb.reviews import mood  # noqa: E402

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


def open_rows(cat: pd.DataFrame) -> pd.DataFrame:
    """Drop every title listed on Disney+, not only Disney-only ones: a merged row may carry that file's text."""
    return cat[cat.platforms.map(lambda p: 'Disney+' not in p)].reset_index(drop=True)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df['decade'] = df.year // 10 * 10
    df['is_international'] = pd.array([('United States' not in c) if len(c) else None for c in df.countries], 'boolean')
    return df


def build_card(df: pd.DataFrame, mood: bool) -> str:
    def filled(column):
        return df[column].map(lambda v: len(v) > 0 if isinstance(v, list) else pd.notna(v))

    cover = ''.join(
        f'| {c} | {filled(c)[df.type == "Movie"].mean():.0%} | {filled(c)[df.type == "TV Show"].mean():.0%} |\n'
        for c in ['wikidata_id', 'imdb_id', 'rt_score', 'metacritic', 'subjects', 'wikipedia_title', 'summary',
                  *[s for s in SECTIONS], *INFOBOX, 'wiki_categories'] if c in df)
    columns = ''.join(f'| `{k}` | {v} |\n' for k, v in COLUMNS.items())
    mood_note = ('Mood scores come from `mini_imdb.reviews.mood.mood_scores()` of the project.' if mood
                 else 'Mood scores were not available for this build, so those columns are absent.')
    return f'''---
license: cc-by-sa-4.0
language:
- en
pretty_name: Mini IMDb - streaming movies and TV shows with Wikidata, Wikipedia and vectors
tags:
- movies
- tv-shows
- recommendation
- wikidata
- wikipedia
size_categories:
- 10K<n<100K
configs:
- config_name: titles
  default: true
  data_files: titles.parquet
- config_name: embeddings
  data_files: embeddings.parquet
---

# Mini IMDb: streaming movies and TV shows

{len(df):,} titles ({(df.type == 'Movie').sum():,} movies, {(df.type == 'TV Show').sum():,} TV shows) listed on
Netflix or Prime Video, enriched from Wikidata and Wikipedia, with text embeddings.
Not affiliated with or endorsed by IMDb, the streaming platforms or the Wikimedia Foundation.

```python
from datasets import load_dataset
titles = load_dataset("<repo-id>", "titles")["train"]
vectors = load_dataset("<repo-id>", "embeddings")["train"]  # same ids, same order
```

## Sources and licences

| Source | Used for | Licence |
|---|---|---|
| Kaggle [Netflix Movies and TV Shows](https://www.kaggle.com/datasets/shivamb/netflix-shows) by Shivam Bansal | catalogue | CC0: Public Domain (as declared by the uploader) |
| Kaggle [Amazon Prime Movies and TV Shows](https://www.kaggle.com/datasets/shivamb/amazon-prime-movies-and-tv-shows) by Shivam Bansal | catalogue | CC0: Public Domain (as declared by the uploader) |
| [Wikidata](https://www.wikidata.org) | ids, scores, awards, subjects | CC0 1.0 |
| [English Wikipedia](https://en.wikipedia.org) | `summary`, `plot_text`, `reception`, `production`, `release_text`, `accolades`, infobox fields, `wiki_categories` | CC BY-SA 4.0 |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | embeddings | MIT (model) |

Kaggle licences were read from each dataset's Kaggle metadata.

**Left out:** every title listed in
[Disney+ Movies and TV Shows](https://www.kaggle.com/datasets/shivamb/disney-movies-and-tv-shows) (same author),
including titles also on Netflix or Prime Video. Kaggle gives its licence as "Data files (c) Original Authors",
which is not an open licence.

## Attribution and share-alike

Text from Wikipedia is (c) Wikipedia contributors, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each row that has it carries the article title,
`wikipedia_url` and `wikipedia_revid`; the article history lists the authors. The text was changed: wiki markup,
references, tables, images and most templates were removed. Redistributions and adaptations must attribute and use
CC BY-SA 4.0 or a compatible licence. The compiled dataset is offered under CC BY-SA 4.0 to the extent the
sources allow; this does not relicense the platforms' synopses (`description`), whose copyright may remain with
their owners whatever the uploader declared.

## Not included: IMDb and MovieLens data

No IMDb ratings, vote counts or other IMDb dataset content, and nothing from MovieLens: their terms do not allow
redistribution. Nothing was scraped from IMDb. `imdb_id` comes from Wikidata (CC0), so you can join IMDb's
[non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/) yourself under IMDb's terms.

## Columns (config `titles`)

| Column | Meaning |
|---|---|
{columns}
Config `embeddings`: `id`, `embedding` (384 float32, unit length, so a dot product is cosine similarity).

## How the data was made

- Vectors: `BAAI/bge-small-en-v1.5` over "title. genres. description". Wikipedia text is **not** embedded.
- Classifications: canonical genres (platform labels mapped onto one vocabulary), decade, is_international. {mood_note}
- Matching: normalised title or alias, blocked on publication year (+-1), confirmed or rejected by director/cast
  overlap; `match_method` says which rows had that confirmation (`*title+people`) and which did not (`title+year`).
  `loose_*` rows matched without the subtitle or bracketed text, `fuzzy_*` rows on a near-identical spelling;
  both always have the people confirmation.

## Coverage (share of rows with a value)

| Column | Movies | TV shows |
|---|---|---|
{cover}
## Known limitations

- Automatic matching has errors, mostly among rows marked `title+year` and TV shows.
- A static snapshot; catalogue files end in 2021 and scores, awards and articles change.
- English-language sources: coverage is weaker for regional and non-English titles.
- Infobox money and date fields are free text. Wikipedia tables (many accolade lists, box-office tables) are dropped.
- Descriptions and article text contain spoilers (`plot_text`) and reflect their authors' biases.
'''


def embeddings(cat: pd.DataFrame) -> np.ndarray:
    """Reuse the recommender's index when it covers these rows, else compute the same vectors."""
    index = ROOT / 'data' / 'index'
    if (index / 'bge.npy').exists() and (index / 'ids.json').exists():
        rows = {i: n for n, i in enumerate(json.loads((index / 'ids.json').read_text()))}
        if cat.id.isin(rows).all():
            vectors = np.load(index / 'bge.npy')[cat.id.map(rows)].astype(np.float32)
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    from scripts.build_index import embed
    return embed(cat).astype(np.float32)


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
    (out / 'README.md').write_text(build_card(df, has_mood), encoding='utf-8')
    print(f'wrote {len(df)} rows to {out} (mood={has_mood})')


if __name__ == '__main__':
    main()
