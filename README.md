<div align="center">

# 🎬 Mini IMDb

**Find what to watch next across Netflix, Prime Video and Disney+.**<br>
Typo-proof search, recommendations that say why, and what reviewers say, for 19,622 movies and shows.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Built with Gradio](https://img.shields.io/badge/built%20with-Gradio-F97316)](https://gradio.app)
[![Dataset on Hugging Face](https://img.shields.io/badge/dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/roshanmlds/mini-imdb-streaming-titles)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

[Quick start](#-quick-start) · [Features](#-features) · [How it works](#-how-it-works) · [Results](#-results) · [Dataset](#-open-dataset) · [Data and licences](#-data-and-licences)

<img src="docs/demo.gif" alt="Typing 'incpetion' finds Inception, then shows its details and ten similar titles with reasons" width="100%">

</div>

## 👋 Why Mini IMDb?

- **Better matches, measured.** Recommendations agree with real viewers' tastes almost 3 times as well as the first version of this app (nDCG@10 0.496 against 0.171, on held-out films).
- **It says why.** Every pick comes with a reason: same director, shared cast, genres or country.
- **Typos are fine.** "incpetion" finds *Inception*. A full title with a typo in it comes first 97% of the time.
- **No API key, no GPU to run it.** Models are small files on your disk; a list of recommendations takes 30–60 ms.
- **Checked, not guessed.** Every part of the recommender was tested on films kept aside, and most gains against a placebo too.

## 🚀 Quick start

```bash
git clone https://github.com/roshancharlie/Mini-Imdb-Application.git
cd Mini-Imdb-Application
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt # the app, and the tools that build its data

python scripts/download_describe.py                     # titles, plots, themes, series, likes, vectors, model (about 500 MB)
python scripts/build_index.py                           # the recommender's index
python app.py                                           # http://127.0.0.1:7860
```

Every tab opens without its data and shows the command that builds it. The rest is optional (without ratings, Best watches and Weekend playlist rank by similarity alone and say so):

<details>
<summary>👉 <b>Add ratings, reviews and moods</b></summary>

All of it goes into `data/`, which is gitignored.

```bash
python scripts/download_data.py imdb                    # IMDb ratings files
python -m mini_imdb.data.ratings                        # match them to the catalogue
python scripts/all_names.py                             # optional: names of 1.9 million titles, for searches
python -m scripts.fetch_reviews                         # offline reviews (Stanford IMDb set)
python -m scripts.train_sentiment                       # sentiment model (GPU optional)
python -m mini_imdb.reviews.mood                        # moods from descriptions (without it, from genres)
```

`download_describe.py` brings ready-made copies of the next data. To collect it fresh instead, delete `data/wikidata.parquet`, `data/wiki_pages.parquet` and `data/title_extras.parquet`, then:

```bash
python -m mini_imdb.data.wikidata                       # original languages, ids and awards
python scripts/expand_titles.py && python -m scripts.title_extras  # hours: which titles share a series
python -m scripts.scrape_wikipedia --input data/wikidata.parquet  # hours: Wikipedia plots and topics
python -m scripts.build_starring                        # more cast, from the scraped Wikipedia pages
python scripts/build_index.py                           # again, to use them
```

The recommender scores below were measured with freshly collected data.

</details>

<details>
<summary>👉 <b>Translation and tests</b></summary>

```bash
python -m mini_imdb.data.langid                         # fastText language model (126 MB), used by translation
python -m scripts.translate_catalog                     # English titles (MyMemory, 5,000 free characters/day)
pytest -q
```

</details>

<details>
<summary>👉 <b>Use the recommender from Python</b></summary>

```python
from mini_imdb.recommend.similar import Recommender

rec = Recommender.load()
for title_id, score, reason in rec.similar('inception-2010', k=5):
    print(title_id, '-', reason)
```

</details>

## ✨ Features

| Tab | What it does |
|---|---|
| **Search** | Ten well-known titles to start from, then typo-tolerant autocomplete ("incpetion" finds *Inception*) that also knows initials ("himym") and, after the Describe a film download, other names ("money heist" finds *La casa de papel*), title details, where to watch, IMDb rating, and **You may also like**: 10 similar titles, each with a reason (shared director, cast or genres) and a variety slider. **What reviewers say** shows the strongest positive and critical reviews side by side: critics' lines from the title's Wikipedia article and IMDb user reviews from an offline set. Critics' scores quoted on Wikipedia are shown apart, as facts rather than opinions. **Cast and crew filmography** lists everything a director or actor of the title has made (from Wikidata). A title the app lacks (needs the download above) gets similar ones it has; other text that matches nothing can be searched as a description. |
| **Describe a film** | Type what it's about ("a rat who can cook helps a kitchen boy in Paris") and get matching titles from 200,767 films and shows, streaming or not. Say roughly when it came out, or where it was made, to narrow it down. When nothing stands out, a line above the results suggests what to add, and a button shows ten more. |
| **People** | Search any actor or director and see their films and series across industries (Bollywood, South Indian, Hollywood, British and more), with filters for industry, type, role and what you can stream. |
| **Critically acclaimed** | Top titles by IMDb weighted rating, ranked within movies or shows, with filters for genre, decade and platform, plus a **hidden gems** mode (great but little-known). |
| **Best watches for you** | Opens with ten well-known, highly rated titles. Pick 1–3 titles you liked, streaming or not, and get 10 picks matched to them, with a hint of quality. Each pick names the liked title it is closest to and, where there is one, what they share (director, cast, genres). Filter by type, by the services you have, or by hidden gems. For a movie night, add a friend's titles: both people count equally. For a family night, set an age limit (Teens or Kids, here and in Weekend playlist). It goes by the strictest age rating any service gives and leaves unrated titles out; Kids also leaves out horror and thrillers. It does not promise that a title suits children. **English only** (also in both) goes by the original language and leaves out titles where it is unknown. **Tick a pick you liked** and the list follows at once, also on your next visit. Tick a pick you have already seen and the next best takes its place; your browser remembers it, and unticking brings it back. |
| **Weekend playlist** | Say how many hours you have and, if you like, pick films you liked. The app fills the time with films ordered opener → main → closer, with a spread of genres and an optional mood. |

The app needs no API key: critics' reviews and images come from Wikipedia.

<div align="center"><img src="docs/best-watches.png" alt="Best watches for you: ten picks for someone who liked Dangal" width="80%"></div>

## 🧠 How it works

1. **Compare.** The title you pick is compared with every other one on its words (genres, cast, directors, story), its story meaning (BGE vectors of the description and plot), its topics (BGE vectors of Wikipedia categories), its year and its language, plus which films the same people said they like.
2. **Blend in acclaim.** Among the 50 closest, well-rated titles move up a little.
3. **Add variety.** A last re-rank avoids ten near-copies.
4. **Explain.** Each of the 10 picks gets a reason.

<details>
<summary>👉 <b>Every part in detail</b></summary>

- **Settings** (`mini_imdb/config.py`): every file path, web address, model name, limit and ranking weight in one place.
- **Catalogue** (`mini_imdb/data/catalog.py`): the three platform files merged into one row per title, year and type, with canonical genres and accent-safe title matching.
- **Recommender** (`mini_imdb/recommend/similar.py`): cosine similarity over word counts (description, genres, top-3 cast ×2, directors ×3, country, age rating), blended with `bge-small-en-v1.5` sentence embeddings (title, genres, description, Wikipedia plot) at weight 0.5. It adds the similarity of `bge-small` vectors of each title's Wikipedia topic categories ("Films about time travel", weight 0.7), a release-year bonus `0.2·exp(−|Δyear|/10)`, 0.05 for the same original language, 0.2 for the same Wikidata series, and a light diversity re-rank (DPP, 0.05). Weights were chosen on tuning halves of the films and checked on the held-out halves. Films that people with similar taste like move up by at most 0.28 (`scripts/also_liked.py`, from 11,348 chats about films), minus how much each film is liked along with everything, so that it isn't just fame. This covers 1,078 mostly well-known films; other picks rank as before. Five lists that Wikidata files as series (a critics' best of the century, all Disney, Pixar, Sony and DreamWorks films) don't count: leaving them out raised Best watches from 0.268 to 0.272 nDCG@10 with three picks for 1,393 MovieLens viewers.
- **Describe a film** (`mini_imdb/search/describe.py`): the sentence becomes a `bge-small` vector (ONNX, no torch) and is compared with one vector per title: its story, plus 0.1 of its Wikipedia topics, minus 0.2 of its name, so that "underdogs" doesn't only find films called *Underdogs*. A keyword search (BM25, `mini_imdb/search/keywords.py`) over names, genres, summaries and plots adds up to 0.2, which catches names, places and details. A small, optional nudge favours titles with long Wikipedia articles, and a chosen decade or country lowers the others a little (0.06 and 0.1) without hiding them. Titles that match almost any description are turned down a little.
- **Diversity** (`mini_imdb/recommend/diversify.py`): MMR, MSD, DPP, SSD and set-cover re-rankers, written from scratch. Best watches uses DPP at 0.1: with two or more liked titles it gave more varied lists and slightly better accuracy (+0.006 to +0.010 nDCG@10 on held-out viewers of two MovieLens samples).
- **Acclaim** (`mini_imdb/recommend/quality.py`): IMDb weighted rating `v/(v+m)·R + m/(v+m)·C`, as a percentile within movies or within shows, since shows rate about a point higher.
- **Autocomplete** (`mini_imdb/search/autocomplete.py`): TF-IDF character n-grams pick 500 candidates, then an edit-distance re-rank orders them.
- **Names the app lacks** (`scripts/all_names.py`, optional): the names of 1.9 million IMDb films and shows on disk, so that a search says a title isn't in the lists instead of calling it unknown.
- **Liked titles that aren't streaming** (`liked()` in `mini_imdb/search/missing.py`): compared with the catalogue by their Describe a film vector and year, which needs that download. When nothing else is picked, well-known titles get a push too.
- **Playlist** (`mini_imdb/recommend/playlist.py`): beam search over films that fit the time budget, with a penalty for repeated genres. Films of one series play in order of release.
- **Sentiment** (`mini_imdb/reviews/sentiment.py`): TF-IDF (1–2-grams) and logistic regression stored as a 1 MB numpy file. It predicts in under 1 ms with no torch at runtime. `scripts/train_sentiment.py` trains it on IMDb and SST-2 labels plus soft labels from two transformer teachers (RoBERTa-IMDb for whole reviews, DistilBERT-SST-2 for sentences).
- **Reviews** (`mini_imdb/data/wikipage.py`, `mini_imdb/reviews/store.py`): for a picked title, the app fetches its Wikipedia article with no key, keeps the sentences under Reception or Critical response (skipping box office and awards), and separates aggregator scores from opinions. It also adds IMDb user reviews from the Stanford set, which covers 845 catalogue titles.
- **Translation** (`mini_imdb/data/translate.py`): non-English titles and descriptions are translated to English with [MyMemory](https://mymemory.translated.net) through the `translate` package, and cached on disk. Rules decide what is foreign; fastText's `lid.176` model, run in NumPy by `mini_imdb/data/langid.py` with no fastText install, names the language.
- **Open dataset**: catalogue plus Wikidata (CC0) and Wikipedia (CC BY-SA) fields and embeddings, published as [roshanmlds/mini-imdb-streaming-titles](https://huggingface.co/datasets/roshanmlds/mini-imdb-streaming-titles) (18,172 streaming titles, plus an `expanded` table of 201,750 films and shows by the same people; CC BY-SA 4.0, no IMDb ratings and no Disney+ list data).

</details>

## 📊 Results

### Recommender

Ground truth comes from MovieLens 32M users who rated both films 4 or higher (cosine over the two sets of fans, with at least 5 shared fans). The recommender never sees this data. Scores are nDCG@10 on 879 held-out films.

| System | nDCG@10 | 95% CI |
|---|---|---|
| Old app (Count → LSA-15 → KNN) | 0.171 | [0.161, 0.182] |
| Word-count cosine | 0.225 | [0.214, 0.238] |
| + bge-small embeddings | 0.243 | [0.231, 0.256] |
| + year bonus | 0.357 | [0.342, 0.372] |
| + tuned field weights | 0.389 | [0.375, 0.404] |
| + same original language, +0.1 | 0.407 | +0.018 [+0.014, +0.021] over 0.389 |
| + English Wikipedia plot in the embedding text | 0.429 | [0.415, 0.443]; +0.022 [+0.018, +0.027] over 0.407 |
| + Wikipedia topic vectors, weights re-tuned | 0.484 | [0.469, 0.498] |
| + same series, such as Avengers 1 and 2 | 0.491 | [0.477, 0.505]; the series link adds +0.012 over three splits |
| **Shipped** (+ films the same people said they like, from ReDial) | **0.496** | [0.482, 0.511] |

TV shows aren't evaluated, because MovieLens has none, and part of the year bonus may reflect viewers' own era.

<details>
<summary>👉 <b>Caveats and placebo checks</b></summary>

much of the gain comes from the year bonus (−0.111 without it). Part of that may be MovieLens users liking films from their own era rather than real similarity. A check limited to users who rated films spanning 20+ release years still found +0.111, but it keeps 90% of users, so it's weak evidence. TV shows aren't evaluated, because MovieLens has none. The topic gain survives a placebo with another film's topics of the same count (+0.004 against +0.045), and holds for little-known films. With topics in place the language bonus adds almost nothing (+0.001). It uses Wikidata's original language, else the first production country (66% of titles); placebos (shuffled languages, a bonus for merely having one) gain +0.006 at most. The plot gain survives a placebo (another film's plot of the same length: +0.002); it also halves the share of picks with under 1,000 IMDb votes (10.6% to 5.5%), and the placebo does the same, so that comes from mixing films with and without a plot.

</details>

<details>
<summary>👉 <b>Sentiment model</b>: 89.4% on full reviews, 84.8% on single sentences, 1 MB, 0.23 ms</summary>

Accuracy on the full IMDb test set (25,000 long reviews) and SST-2 validation (872 short sentences):

| Model | IMDb reviews | SST-2 sentences | Speed |
|---|---|---|---|
| Old app (VADER after stop-word removal, which deletes "not") | 0.68–0.70* | — | — |
| TF-IDF + LR on IMDb labels only | 0.904 | 0.776 | — |
| **Shipped: + SST-2 labels + distilled teachers (1 MB)** | **0.894** | **0.848** | 0.23 ms per review |
| Teacher: RoBERTa-IMDb | 0.944 | 0.877 | GPU |
| Teacher: DistilBERT-SST-2 | 0.890 | 0.911 | GPU |

*on 2 × 1,000 test reviews. The shipped model was chosen on held-out training data with long and short text weighted equally, since the app analyses whole reviews and single critic sentences. It gives up about 1 point on long reviews for 7 points on sentences. Distillation adds about 3 points on sentences over the same setup without teachers, and nothing on long reviews.

</details>

<details>
<summary>👉 <b>Search, acclaim and data matching</b></summary>

- **Autocomplete:** with 900 queries of each kind made from real titles, the right title comes first for 97% of full titles with a typo, 95% typed without spaces and 83% typed in reverse word order, but only 55% of half-typed titles with a typo and 49% of titles cut after 3 to 8 letters, where many titles still fit. Over all seven kinds it is first for 83% and in the first five for 92%, against 47% and 51% for prefix matching on an earlier draw of such queries. p95 latency is 6 ms. Other names come from Wikipedia (262 titles; 50 checked all pointed to the right title, one name was wrong): typed with a typo, 97% reach the first five, against 29% without them. Initials work for titles of three or more words, with or without a leading "The" and a subtitle, unless some title or word starts with those letters. For the first three letters the votes count more: a film that a MovieLens viewer liked is then in the ten 10.9 points more often after one to four letters, in both viewer sets. Little-known titles need a few more letters.
- **Nothing picked yet:** the opening list orders titles by quality times popularity. Over the whole catalogue it scored 0.166 nDCG@10 for 383 MovieLens viewers and 0.112 for 6,966 others, against 0.107 and 0.078 for quality alone; the gain stays when famous films count less. 70% and 65% of them had liked at least one of the ten (43% and 32% for quality alone). Without ratings the order is by Wikipedia article length, which is clearly weaker.
- **A liked film that isn't streaming:** beside one or two streaming picks it raised Best watches' nDCG@10 from 0.194 to 0.232 and from 0.254 to 0.279 for 2,000 MovieLens viewers, and alone from 0.142 (the opening list) to 0.204. The gain stays when famous films count less.
- **Ticking what you liked:** replayed with 1,393 MovieLens viewers, the next ten scored 0.183 nDCG@10 instead of 0.128, and the ten after that 0.153 instead of 0.117 (report half). A "not for me" button added nothing.
- **Films liked by people with similar taste:** for 1,000 MovieLens viewers set aside for this, Best watches' nDCG@10 rose from 0.186 to 0.195 with one pick (+0.009, 95% interval 0.004 to 0.015) and from 0.247 to 0.262 with three (+0.014, 0.009 to 0.020). When famous films count less, the change is unclear (+0.003 and −0.001). It is about taste: with another viewer's picks the gain is gone. Not used: Wikipedia page clicks, which didn't help.
- **Describe a film:** with a platform's one-line description as the query, the right title comes first among 200,767 for 46.4% and in the first ten for 64.4% (3,000 descriptions kept apart while tuning). Before the keyword search read the plots it was 32.0% and 48.6%. With the names taken out, the first ten went from 26.4% to 43.2%; titles without any summary lost a little. Keyword search itself was worth 2.5 and 5 points on 1,000 descriptions, before the plots. Also before them, picking the right country took the first ten from 54.5% to 59.7% on 1,000 descriptions, and to 58.5% with one pick in five wrong; a wrong pick alone costs 4.8 points. Real posts by people trying to remember a film are much harder: the first ten held the film for 24% of 244 long ones, and for 13% before the plots. Vague everyday descriptions do worse, as they fit many films. Turning down titles that match almost any description took first place from 37.5% to 38.0% on 2,000 further descriptions, and from 14.8% to 15.2% with the names taken out.
- **Acclaim:** the weighted rating ties the raw IMDb rating at matching MovieLens preferences (Spearman 0.927 vs 0.929). It stays to stop flukes like 9.8 from 10 votes.
- **IMDb join:** 76.7% of movies and 75.3% of shows matched. Against MovieLens' own IMDb links, 99.05% agree.

</details>

## 🤗 Open dataset

[**roshanmlds/mini-imdb-streaming-titles**](https://huggingface.co/datasets/roshanmlds/mini-imdb-streaming-titles) (CC BY-SA 4.0):

| Table | Rows | What is in it |
|---|---|---|
| `titles` | 18,172 | streaming titles with Wikidata facts and Wikipedia text |
| `embeddings` | 18,172 | a BGE vector for each of them |
| `expanded` | 201,750 | films and shows by the same people: facts, 136,397 descriptions, 100,504 plots, series and part number, maturity |

```python
from datasets import load_dataset
titles = load_dataset("roshanmlds/mini-imdb-streaming-titles", "titles")["train"]
```

## 🗂️ Project layout

```
app.py                  Gradio app
mini_imdb/data/         catalogue, IMDb ratings, Wikidata, Wikipedia, translation
mini_imdb/recommend/    similar titles, diversity re-rankers, playlist, acclaim
mini_imdb/reviews/      sentiment, mood, review store
mini_imdb/search/       autocomplete, description and keyword search
scripts/                download, index, train, translate
tests/                  pytest suite
dataset/                Netflix, Prime Video and Disney+ title lists
```

## 📜 Data and licences

Code is under the [Apache License 2.0](LICENSE). Data keeps its own licence:

| Source | Used for | Licence and terms |
|---|---|---|
| Netflix / Prime Video / Disney+ title lists (Kaggle, in `dataset/`) | catalogue | per each dataset's Kaggle page. Disney+ rows are left out of the public dataset build |
| [IMDb non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/) | ratings, votes | personal and non-commercial use only. Downloaded, never committed |
| [MovieLens 32M](https://grouplens.org/datasets/movielens/) | evaluation only | research use. Downloaded, never committed |
| [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) | sentiment training and offline reviews | research use. Downloaded, never committed |
| [Wikidata](https://www.wikidata.org) / [Wikipedia](https://www.wikipedia.org) | dataset fields; critics' reception and images in the app (linked to the article) | CC0 / CC BY-SA 4.0; only free-licence images are shown |
| [ReDial](https://redialdata.github.io/website/) (Li et al., 2018) | which films the same people like | CC BY 4.0. Downloaded, never committed |
| [MyMemory](https://mymemory.translated.net) | translations | free anonymous tier |
| [fastText lid.176](https://fasttext.cc/docs/en/language-identification.html) | language of a text | CC BY-SA 3.0. Downloaded, never committed |

The app does not scrape IMDb.
