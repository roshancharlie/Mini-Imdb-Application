---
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
- 100K<n<1M
configs:
- config_name: titles
  default: true
  data_files: titles.parquet
- config_name: embeddings
  data_files: embeddings.parquet
- config_name: expanded
  data_files: expanded.parquet
---

# Mini IMDb: streaming movies and TV shows

{total:,} titles ({movies:,} movies, {shows:,} TV shows) listed on
Netflix or Prime Video, enriched from Wikidata and Wikipedia, with text embeddings.
A larger table, `expanded`, lists {more_total:,} films and shows by the same directors and actors, with Wikidata
facts and, where English Wikipedia has an article, its lead and plot.
Not affiliated with or endorsed by IMDb, the streaming platforms or the Wikimedia Foundation.

```python
from datasets import load_dataset
titles = load_dataset("<repo-id>", "titles")["train"]
vectors = load_dataset("<repo-id>", "embeddings")["train"]  # same ids, same order
more = load_dataset("<repo-id>", "expanded")["train"]  # facts and Wikipedia text, no vectors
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

## Columns (config `expanded`)

{more_total:,} rows ({more_movies:,} movies, {more_shows:,} TV shows); {linked:,} are also in `titles`. `summary` and
`plot_text` are Wikipedia text (CC BY-SA 4.0); everything else is Wikidata statements, labels and article titles (CC0) or
derived from them, except the values named in `filled_from_wikipedia` ({filled:,} rows): Wikidata had none, so they were
read from the article's infobox, categories or IMDb link. Wikidata values were never replaced.

| Column | Meaning |
|---|---|
{more}
Share of rows with a value: {more_cover}.

Predicted maturity is a rough guide, not an official rating and not a child-safety filter. On films outside its training
list, checked against their US rating, it was right about 78% of the time.

How it was collected: every film and series that credits a director or cast member of a catalogue title, then works by
frequent collaborators, then Indian works by language and country. It is a sample shaped by the catalogue, not a full list
of films. Not deduplicated beyond the Wikidata item; a few running times are whole-series totals. Films Wikidata labels as
pornographic are left out.

## How the data was made

- Vectors: `BAAI/bge-small-en-v1.5` over "title. genres. description plot_text" (cut at 512 tokens), so rows with a
  Wikipedia plot embed CC BY-SA text.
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
