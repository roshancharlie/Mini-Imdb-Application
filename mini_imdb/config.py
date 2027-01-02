"""Every setting in one place: folders and files, web addresses, model names, limits and ranking weights.

Word lists, patterns and on-screen texts stay beside the code that uses them.
"""
from pathlib import Path

# ---- files ----
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'dataset'
SOURCES = {'Netflix': 'netflix_titles.csv', 'Prime Video': 'amazon_prime_titles.csv', 'Disney+': 'disney_plus_titles.csv'}

DATA = ROOT / 'data'
RAW = DATA / 'raw'
RATINGS = DATA / 'ratings.parquet'
WIKIDATA = DATA / 'wikidata.parquet'  # catalogue id -> Wikidata item, from `python -m mini_imdb.data.wikidata`
WIKI_PAGES = DATA / 'wiki_pages.parquet'  # from download_describe.py or the Wikipedia scraper (CC BY-SA); optional
TITLE_EXTRAS = DATA / 'title_extras.parquet'
ALSO_LIKED = DATA / 'also_liked.npz'  # from scripts/also_liked.py; optional
ALL_NAMES = DATA / 'names.sqlite'  # from scripts/all_names.py; optional
TITLES_EXPANDED = DATA / 'titles_expanded.parquet'
STARRING = DATA / 'starring.parquet'
REVIEWS = DATA / 'reviews.parquet'
TRANSLATIONS = DATA / 'translations.parquet'
CATALOG_EN = DATA / 'catalog_en.parquet'
INDEX = DATA / 'index'
DESCRIBE = DATA / 'describe'

MODELS = DATA / 'models'
LANGUAGE_MODEL = MODELS / 'lid.176.bin'
SENTIMENT_MODEL = MODELS / 'sentiment.npz'
MOOD_SCORES = MODELS / 'mood.parquet'

# ---- web services ----
# Wikimedia's User-Agent policy asks for contact details; adding them raises the rate limit
USER_AGENT = 'mini-imdb/2.0 (portfolio project)'
DATASET_USER_AGENT = 'mini-imdb-dataset/1.0 (portfolio project; contact via GitHub)'
WIKIPEDIA_API = 'https://en.wikipedia.org/w/api.php'
WIKIDATA_API = 'https://www.wikidata.org/w/api.php'
SPARQL = 'https://query.wikidata.org/sparql'
TVMAZE = 'https://api.tvmaze.com/lookup/shows'
MYMEMORY = 'https://api.mymemory.translated.net/get'
LANGUAGE_MODEL_URL = 'https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin'
REVIEWS_URL = 'https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz'

REQUEST_GAP = 0.25  # seconds between requests to one host; requests are serial, never parallel
DETAILS_BUDGET = 20  # seconds for one call, all sources together
PEOPLE_BUDGET = 16  # seconds a UI call may spend on the network, retries included

# ---- published data and models on Hugging Face ----
HF_DATASET, HF_MODEL = 'roshanmlds/mini-imdb-streaming-titles', 'BAAI/bge-small-en-v1.5'
REDIAL, REDIAL_REVISION = 'community-datasets/re_dial', 'eb588549012bdebd7283d5cb0ca86057f62d6832'
MAX_TOKENS = 512
ASK = 'Represent this sentence for searching relevant passages: '  # how BGE expects a query to start

# ---- "You may also like" (weights from eval/eval_recommender.py) ----
EMB_W = 0.5       # share of the embedding cosine; the rest is the word-count cosine
YEAR_W = 0.2      # bonus of YEAR_W * exp(-|year gap| / YEAR_DECAY)
YEAR_DECAY = 10.0
SIMILAR_POOL = 50  # candidates that diversity and quality re-rank
STRATEGY = 'dpp'  # how diversity re-ranks them; this and SIMILAR_DIVERSITY were picked by the eval's tuning half
SIMILAR_DIVERSITY = 0.05
LANG_W = 0.05     # same original language
TOPIC_W = 0.7     # Wikipedia topics: +0.045 held-out nDCG@10 over 3 splits, placebo +0.004 (results_collected_data.md)
SERIES_W = 0.2    # same Wikidata series (Avengers 1 and 2): +0.012 held-out nDCG@10 over 3 splits
# Wikidata files these lists as series too: a critics' best of the century, then films by Disney, Pixar, Sony and DreamWorks
NOT_SERIES = {'Q26705935', 'Q56070713', 'Q2732470', 'Q65071834', 'Q26196748'}
LIKED_W = 0.14    # films the same people like (README, Results)
PAGE, PAGES = 10, 10  # the tab shows up to 100 titles, 10 per page

# field weights of the word counts, chosen on the tuning half of eval/eval_recommender.py; 0 drops a field
FIELD_WEIGHTS = {'description': 1, 'genres': 1, 'type': 1, 'year': 0, 'age_rating': 1, 'country': 1, 'cast': 2,
                 'directors': 3, 'title': 0}
CAST_TOP = 3

# building ALSO_LIKED
SHRINK = 10      # a pair liked together once or twice counts little
NEXT_STEP = 0.5  # A and C, each liked with B, count this much of a direct link

# ---- best watches and weekend playlist ----
MIN_FILM, MAX_FILM = 60, 240  # shorts and marathon cuts make a poor film night
PLAYLIST_POOL, BEAM, REPEAT_PENALTY = 60, 200, 0.3
FITS_BOTH = 0.75  # movie night: name both people's titles only if the weaker match is this close to the stronger
# best watches: more varied and a little more accurate for two or more seeds, level for one (README)
PLAYLIST_DIVERSITY = 0.1
GEM_QUANTILE, GEM_MIN_VOTES = 0.75, 1000

# ---- title search ----
CANDIDATES = 500
MAX_CHARS = 63  # one uint64 per title in the bit-parallel match
EDIT_WEIGHT = 4.0
POPULARITY_WEIGHT = 0.5  # from the 4th letter on; the first three say little, so the votes say more
MIN_NGRAM_SIMILARITY = 0.35  # below this, and with too many typos, a hit is noise
SAME_NAME = 0.8  # another name this similar to the title adds nothing

# ---- "isn't in this app's lists" ----
MIN_LEN = 4  # letters typed before anything is said
FUZZY_LEN = 6  # from this length a title with one typo still counts
TYPING_KNOWN = 1.5  # while the text still starts a catalogue title, only a well-known outside title is worth saying
FAMOUS_VOTES = 10_000  # an IMDb title with this many votes is named before a little-known namesake
FUZZY_TITLES = 20_000  # the best-known outside titles, searched with typos; the rest only by exact name
MISSING_YEAR_W = 0.15  # closeness in year added to story similarity; shared genres added nothing on top

# ---- "Describe a film" ----
DESCRIBE_TOPIC_W, TITLE_W = 0.1, 0.2  # already in the published vectors; changing them needs new vectors
# per tenfold longer Wikipedia article. 11 of 15 everyday descriptions of famous films then find theirs in the first ten,
# not 6, for 0.7 points on the platform descriptions; 0.06 costs 6 points and buries little-known films
KNOWN_W = 0.03
# names, genres, summary and plot; on 3,000 platform descriptions the first ten held the title for 64.4%, not 48.6% as
# without the plots, and with the names taken out for 43.2%, not 26.4%
KEYWORD_W = 0.2
# takes from titles that match almost any description; on 2,000 new descriptions first place went from 37.5% to 38.0%,
# and without the names in them from 14.8% to 15.2%
HUB_W = 0.5
# lowers other decades but keeps them, as people misremember: hiding them loses the title when the decade is wrong
DECADE_W = 0.06
COUNTRY_W = 0.1  # like DECADE_W; with one pick in five wrong, a little better than 0.06
UNSURE_GAP = 0.06  # 1st to 10th score; below it, 22% of platform descriptions (whole or 10 words) hit the ten, else 66%
BM25_K1, BM25_B = 1.2, 0.75  # the usual settings

# ---- collecting data and training (scripts/) ----
STARRING_BATCH = 150  # titles per query: well inside the query service's size and time limits
EXPAND_TARGET = 100_000
TEACHER_CACHE = RAW / 'teacher'
# name: (model, tokenizer, minutes of labelling at most)
TEACHERS = {'reviews': ('aychang/roberta-base-imdb', 'FacebookAI/roberta-base', 28),
            'sentences': ('distilbert/distilbert-base-uncased-finetuned-sst-2-english',) * 2 + (14,)}
TEACHER_CHUNK = {'reviews': 512, 'sentences': 4096}
TEACHER_SENTENCES = 120_000
