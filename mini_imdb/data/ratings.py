"""Match the catalogue to IMDb's ratings. Build with `python -m mini_imdb.data.ratings` after
`python scripts/download_data.py imdb`. IMDb data is for non-commercial use only; never commit it.
"""
import csv
import re

import pandas as pd

from mini_imdb import config
from mini_imdb.config import RATINGS as OUT
from mini_imdb.data.catalog import load_catalog, norm_title

RAW = config.RAW / 'imdb'
TYPES = {'movie': 'Movie', 'tvMovie': 'Movie', 'video': 'Movie', 'tvSeries': 'TV Show', 'tvMiniSeries': 'TV Show',
         # stand-up specials and Disney+ shorts are "movies" in the catalogue; only used when nothing above matches
         'tvSpecial': 'Movie', 'short': 'Movie', 'tvShort': 'Movie'}
LAST_RESORT = {'tvSpecial', 'short', 'tvShort'}
COLUMNS = ['id', 'imdb_id', 'imdb_rating', 'num_votes']


def title_key(title: str) -> str:
    """norm_title with '&' = 'and'."""
    return norm_title(str(title).replace('&', ' and '))


def bare_title(title: str) -> str:
    """Drop what platforms bolt on: a trailing "(4K UHD)" / "(Tamil)" and a studio prefix."""
    t = re.sub(r'\s*[(\[][^()\[\]]*[)\]]\s*$', '', title)
    return re.sub(r"^(Marvel Studios'?|Marvel's|Disney's|Disney\+|Pixar's) ", '', t)


def match(cat: pd.DataFrame, imdb: pd.DataFrame) -> pd.DataFrame:
    """cat: load_catalog() rows. imdb: one row per rated IMDb title (basics columns + averageRating, numVotes).
    Returns COLUMNS + tier ('exact' | 'near' | 'run' | 'last' | 'bare') for the matched catalogue rows.
    """
    imdb = imdb.assign(type=imdb['titleType'].map(TYPES), last=imdb['titleType'].isin(LAST_RESORT),
                       start=pd.to_numeric(imdb['startYear'], errors='coerce'),
                       end=pd.to_numeric(imdb['endYear'], errors='coerce'),
                       runtime=pd.to_numeric(imdb['runtimeMinutes'], errors='coerce'))
    names = pd.concat([imdb.assign(k=imdb['primaryTitle'].map(title_key)),
                       imdb.assign(k=imdb['originalTitle'].map(title_key))]).drop_duplicates(['tconst', 'k'])
    left = cat[['id', 'year', 'type', 'duration_min', 'seasons']].assign(k=cat['title'].map(title_key), bare=False)
    stripped = left.assign(k=cat['title'].map(bare_title).map(title_key), bare=True)
    left = pd.concat([left, stripped[stripped['k'] != left['k']]])
    m = left[left['k'] != ''].merge(names[names['k'] != ''], on=['k', 'type'])  # non-Latin titles normalise to ''

    gap = (m['start'] - m['year']).abs()
    show = m['type'] == 'TV Show'
    # a show's catalogue year is its latest season, so any year within the run counts
    running = show & (m['start'] <= m['year']) & (m['year'] <= m['end'].fillna(9999))
    # runtime tells apart same-named films; 25% / 20 min allows for cuts and rounding
    off = (m['duration_min'] - m['runtime']).abs()
    wrong_length = off > (0.25 * m['runtime']).clip(lower=20)
    tier = pd.Series(None, index=m.index, dtype=object)
    tier[running] = 'run'
    tier[(gap <= 1) & ~wrong_length] = 'near'
    tier[gap == 0] = 'exact'
    # for a multi-season show the premiere year is normally *before* the catalogue year
    tier[show & (m['seasons'] > 1) & running] = 'run'
    tier[m['last'] & tier.notna()] = 'last'
    # half or double the length is another work even with the same name and year
    unchecked = m['duration_min'].notna() & m['runtime'].isna()  # a short of unknown length is no stand-in for a film
    tier[(m['last'] & (wrong_length | unchecked)) | (m['duration_min'] > 2 * m['runtime']) | (2 * m['duration_min'] < m['runtime'])] = None

    tier[m['bare'] & (tier == 'run')] = None  # a cut-down title plus only "was on air then" is too weak
    rank = tier.map({'exact': 0, 'near': 1, 'run': 2, 'last': 3})
    # so for those, running that year is as good as it gets: votes then pick 'Friends' 1994 over a 2002 namesake
    rank[(tier == 'run') & (m['seasons'] > 1)] = 0
    rank[(tier == 'exact') & wrong_length] = 1.5  # a right-length film a year off beats it
    rank += 4 * m['bare']  # the full title wins
    m = m.assign(tier=tier.mask(m['bare'] & tier.notna(), 'bare'), rank=rank, wrong=wrong_length, loose=off > 10)
    m = m.dropna(subset=['tier']).sort_values(['rank', 'wrong', 'loose', 'numVotes', 'tconst'],
                                              ascending=[True, True, True, False, True])
    m = m.drop_duplicates('id').sort_values('id')
    m = m.rename(columns={'tconst': 'imdb_id', 'averageRating': 'imdb_rating', 'numVotes': 'num_votes'})
    return m[COLUMNS + ['tier']].reset_index(drop=True)


def read_imdb(titles: set[str]) -> pd.DataFrame:
    """Rated IMDb titles whose primary or original title is in `titles` (title_key form)."""
    opts = dict(sep='\t', quoting=csv.QUOTE_NONE, keep_default_na=False)  # titles contain stray quotes and "None"
    ratings = pd.read_csv(RAW / 'title.ratings.tsv.gz', **opts)
    rated = set(ratings['tconst'])
    keep = []
    for chunk in pd.read_csv(RAW / 'title.basics.tsv.gz', dtype=str, chunksize=500_000, **opts):
        chunk = chunk[chunk['titleType'].isin(TYPES) & chunk['tconst'].isin(rated)]
        hit = chunk['primaryTitle'].map(title_key).isin(titles) | chunk['originalTitle'].map(title_key).isin(titles)
        keep.append(chunk[hit])
    return pd.concat(keep).merge(ratings, on='tconst')


def build_ratings() -> pd.DataFrame:
    cat = load_catalog()
    titles = set(cat['title'].map(title_key)) | set(cat['title'].map(bare_title).map(title_key))
    found = match(cat, read_imdb(titles - {''}))
    OUT.parent.mkdir(exist_ok=True)
    found[COLUMNS].to_parquet(OUT, index=False)
    return found


def load_ratings() -> pd.DataFrame:
    return pd.read_parquet(OUT)


if __name__ == '__main__':
    cat = load_catalog()
    found = build_ratings().merge(cat[['id', 'type']], on='id')
    for kind, n in cat['type'].value_counts().items():
        hit = found[found['type'] == kind]
        print(f'{kind}: {len(hit)}/{n} = {len(hit) / n:.1%} matched; by tier {hit.tier.value_counts().to_dict()}')
    print(f'wrote {OUT}')
