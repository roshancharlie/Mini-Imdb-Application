"""How acclaimed is a title: IMDb's weighted rating, ranked against titles of the same type.

WR = v/(v+m)*R + m/(v+m)*C, with m the median vote count of the matched catalogue and C the mean rating of the type.
On 2,561 MovieLens 32M films (>= 50 ratings) WR ties the raw rating (Spearman 0.927 vs 0.929, bootstrap CI of the
difference spans 0). WR is here to remove flukes (9.8 from 10 votes) that such films cannot test. m per type or genre
did no better; a large m (>= 3000) was worse.
Hidden gems are capped per genre: a single global cap gave as-good films but about 3x as many documentaries.
A title with no IMDb match counts as v = 0, so WR = C, placed at C's percentile within its type.
"""
import pandas as pd

from mini_imdb.data.catalog import canon_genre, load_catalog
from mini_imdb.data.ratings import load_ratings

GEM_QUANTILE, GEM_MIN_VOTES = 0.75, 1000
COLUMNS = ['id', 'title', 'year', 'imdb_rating', 'num_votes', 'score', 'platforms']


def weighted_rating(rating, votes, prior_mean, m):
    return (votes * rating + m * prior_mean) / (votes + m)


def _rated() -> tuple[pd.DataFrame, pd.Series]:
    """(matched catalogue rows with `score`, each type's score for an unmatched title).

    `score` is WR's percentile within Movies or TV Shows.

    Within type because IMDb rates shows about a point higher than films, so raw WR fills a mixed list with shows.
    """
    d = load_catalog().merge(load_ratings(), on='id')
    once = d.drop_duplicates('imdb_id')  # "(4K UHD)" and dubbed listings share one IMDb entry
    mean = once.groupby('type')['imdb_rating'].mean()
    d['wr'] = weighted_rating(d['imdb_rating'], d['num_votes'], d['type'].map(mean), once['num_votes'].median())
    d['score'] = d.groupby('type')['wr'].rank(pct=True)
    unmatched = (d['wr'] < d['type'].map(mean)).groupby(d['type']).mean()
    return d, unmatched


def quality_scores(cat: pd.DataFrame | None = None) -> pd.Series:
    """0..1 per id of `cat` (default: the whole catalogue). A title's score does not depend on which subset is asked."""
    cat = load_catalog() if cat is None else cat
    d, unmatched = _rated()
    scores = d.set_index('id')['score'].reindex(pd.Index(cat['id'], name='id'))
    return scores.fillna(pd.Series(cat['type'].map(unmatched).to_numpy(), index=scores.index)).rename('quality')


def acclaimed(k: int = 20, type: str | None = None, genre: str | None = None, decade: int | None = None,
              country: str | None = None, platform: str | None = None, hidden_gems: bool = False) -> pd.DataFrame:
    """The k most acclaimed rated titles, best first. decade is its first year (1990).

    hidden_gems: at least GEM_MIN_VOTES votes, but fewer than the 75th percentile of the title's genres.
    """
    d, _ = _rated()
    keep = pd.Series(True, index=d.index)
    if hidden_gems:
        cap = d.explode('genres').groupby('genres')['num_votes'].quantile(GEM_QUANTILE)
        own_cap = d['genres'].map(lambda gs: cap[gs].mean() if gs else 0)
        keep &= (d['num_votes'] >= GEM_MIN_VOTES) & (d['num_votes'] < own_cap)
    if type:
        keep &= d['type'] == type
    if genre:
        keep &= d['genres'].map(lambda gs: canon_genre(genre) in gs)
    if decade:
        keep &= d['year'].between(decade, decade + 9)
    if country:
        keep &= d['countries'].map(lambda cs: country in cs)
    if platform:
        keep &= d['platforms'].map(lambda ps: platform in ps)
    top = d[keep].assign(length=d['title'].str.len()).sort_values(['score', 'num_votes', 'length'],
                                                                  ascending=[False, False, True])
    return top.drop_duplicates('imdb_id').head(k)[COLUMNS].reset_index(drop=True)
