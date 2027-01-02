"""'Best watches for you' and 'Next weekend playlist'.

A score is similarity to the seed titles times quality. The playlist is a knapsack over minutes (beam search)
that maximises score x minutes, discounting films whose genres repeat, then orders the night as an arc.
"""
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from mini_imdb.config import (BEAM as _BEAM, DESCRIBE, FITS_BOTH as _FITS_BOTH, MAX_FILM as _MAX_FILM,
                              MIN_FILM as _MIN_FILM, PLAYLIST_DIVERSITY as _DIVERSITY, PLAYLIST_POOL as _POOL, RATINGS,
                              REPEAT_PENALTY as _REPEAT_PENALTY)
from mini_imdb.data.catalog import load_catalog, norm_title, on_platforms
from mini_imdb.recommend.similar import NOTHING_SHARED, _VARIANT, _quality, original_languages

_NOT_GENRES = {'international', 'independent', 'special interest', 'british', 'spanish-language', 'korean',
               'arthouse', 'classic', 'cult', 'classic & cult'}  # say where or what kind, not what the film is about
_PART = re.compile(r'(\s+(part\s+|chapter\s+|vol(ume)?\.?\s+)?(\d{1,2}|[ivx]{1,4}))?'
                   r'(\s*:.*|\s+[-–]\s.*)?\s*$', re.I)  # " 4: The Finale"
# Age limits by the catalogue's rating, mapped by hand. Anything not listed here (blank, NR, UR, '74 min') is unknown,
# and a limit leaves it out. 7+ is kids, as Prime Video's "Older Kids" level; PG and TV-PG as kids is a judgement call.
KIDS = {'ALL', 'ALL_AGES', 'G', 'TV-Y', 'TV-Y7', 'TV-Y7-FV', 'TV-G', '7+', 'PG', 'TV-PG'}
ADULTS = {'16', '16+', 'AGES_16_', '18+', 'AGES_18_', 'R', 'TV-MA', 'NC-17'}
_AGE_LIMITS = {'kids': KIDS, 'teens': KIDS | {'13+', 'PG-13', 'TV-14'}}
_SCARY = {'horror', 'thriller'}  # not for kids unless tagged 'kids' too: old horror such as Blacula is rated PG


@lru_cache(maxsize=None)  # about half of a list's time without it
def _name(title):
    """One name for a film and its "(4K UHD)" or dubbed listings."""
    return norm_title(_VARIANT.sub('', title)) or title


def _base_name(title):
    """_name() without a part number or subtitle."""
    return _name(_PART.sub('', _VARIANT.sub('', title)))


def _popularity(cat, votes=None):
    """0..1 per row by vote count; a title without a count is treated as popular. None without data/ratings.parquet."""
    if votes is None and not RATINGS.exists():
        return None
    rank = _vote_ranks() if votes is None else votes.rank(pct=True)
    return rank.reindex(cat.id).fillna(1).to_numpy()


@lru_cache(maxsize=1)
def _vote_ranks():
    return pd.read_parquet(RATINGS).set_index('id').num_votes.rank(pct=True)


def _fame(cat):
    """0..1 per row by the length of its Wikipedia article, for installs without ratings; all equal without that data."""
    from mini_imdb.search.describe import catalogue_ids
    try:
        titles = pd.read_parquet(DESCRIBE / 'titles.parquet', columns=['wikidata_id', 'streaming_id', 'known'])
    except OSError:
        return np.ones(len(cat))
    known = titles.assign(id=catalogue_ids(titles)).dropna(subset=['id']).drop_duplicates('id').set_index('id').known
    return known.rank(pct=True).reindex(cat.id).fillna(0).to_numpy()


def _scores(cat, seed_ids, rec, quality, friend_ids=()):
    """(score, quality) per catalogue row, reason(row) and the recommender.
    Without known seeds the score is quality times popularity, which beat quality alone for MovieLens viewers (README).
    Seeds outside the catalogue (Wikidata ids) say less, so when there are no others popularity still counts.
    A friend counts as much as the first person, however many titles each picked."""
    if quality is None:
        quality = _quality()
    # None: no data/ratings.parquet, so similarity alone ranks; 1 passes any min_quality
    q = np.ones(len(cat)) if quality is None else quality.reindex(cat.id).fillna(0).to_numpy(float)
    title = dict(zip(cat.id.tolist(), cat.title.tolist()))  # tolist: seven times faster
    from mini_imdb.search.missing import liked  # here, as it imports this module
    outside = {s: found for s in {*seed_ids, *friend_ids} if s not in title and (found := liked(s))}
    title |= {s: name for s, (name, _) in outside.items()}
    people = [[s for s in dict.fromkeys(ids) if s in title] for ids in (seed_ids, friend_ids)]
    people = [seeds for seeds in people if seeds]
    popularity = 0
    if all(s in outside for seeds in people for s in seeds):
        popularity = _popularity(cat)
        if popularity is None:
            popularity = _fame(cat)
    if not people:
        return q * popularity, q, lambda i: 'well known' + ('' if quality is None else ' and highly rated'), rec
    if rec is None:
        from mini_imdb.recommend.similar import Recommender
        rec = Recommender.load()
    inside = [s for s in dict.fromkeys(sum(people, [])) if s not in outside]
    found = {s: score for s, (_, score) in outside.items()}
    if inside:  # all at once: thirteen titles take 44 ms, one by one 230
        found |= zip(inside, rec.scores([rec.row[s] for s in inside]).T)
    per_seed = [np.array([found[s] for s in seeds]) for seeds in people]
    rels = [np.clip(np.nan_to_num(scores.mean(axis=0)), 0, None) for scores in per_seed]
    rels = [r / (r.max() or 1) for r in rels]
    rel = np.mean(rels, axis=0)

    def reason(i):
        best = max(r[i] for r in rels)
        closest = [seeds[scores[:, i].argmax()] for seeds, scores, r in zip(people, per_seed, rels)
                   if r[i] >= _FITS_BOTH * best]
        named = {title[s]: NOTHING_SHARED if s in outside else rec.reason(rec.row[s], i) for s in closest}
        text = f"close to {' and '.join(named)}"
        shared = {n: why[0].lower() + why[1:] for n, why in named.items() if why != NOTHING_SHARED}
        if len(named) == 1:
            return text + ''.join(f' ({why})' for why in shared.values())
        # after both names, each detail says whose it is, or it would read as true of both
        return text + ''.join(f'; with {n}: {why}' for n, why in shared.items())

    return (rel + popularity) * q, q, reason, rec


def _listings(cat, names, rows):
    """Every listing of the marked rows: same name and type within a year, so not a remake or a namesake show."""
    def keys(at):
        return zip(names.iloc[at], cat.type.iloc[at], cat.year.iloc[at])
    marked = np.flatnonzero(rows)
    found = {(n, t, y + d) for n, t, y in keys(marked) for d in (-1, 0, 1)}
    out = names.isin(set(names.iloc[marked])).to_numpy(copy=True)
    out[out] = [key in found for key in keys(np.flatnonzero(out))]
    return out


def known_ratings(cat):
    """Each row's age ratings from every service, without the ones that say nothing (NR, '74 min')."""
    known = _AGE_LIMITS['teens'] | ADULTS
    return [known.intersection(r) for r in cat.age_ratings]


def _allowed(cat, seed_ids, types, platforms, seen_ids=(), age='', langs=None):
    """langs: each row's original language, when only English titles are wanted."""
    ok = np.ones(len(cat), bool)
    if langs is not None:
        ok &= np.array([(lang or '').endswith('English') for lang in langs])  # also 'American English'
    if types:
        ok &= cat.type.isin(types).to_numpy()
    if platforms:
        ok &= on_platforms(cat, platforms)
    names = cat.title.map(_name)
    ok &= ~names.isin(set(names[cat.id.isin(seed_ids)])).to_numpy()
    if seen_ids:  # a seen film takes its other listings with it
        ok &= ~_listings(cat, names, cat.id.isin(seen_ids))
    if age:
        # the strictest rating counts, from any service or other listing of the film
        ratings = known_ratings(cat)
        ok &= np.array([bool(r) for r in ratings]) & ~_listings(cat, names, [not r <= _AGE_LIMITS[age] for r in ratings])
    if age == 'kids':
        ok &= cat.genres.map(lambda g: 'kids' in g or _SCARY.isdisjoint(g)).to_numpy(bool)
    return ok


def _langs(cat, rec):
    return original_languages(cat) if rec is None else rec.langs  # reading them again takes 0.1 s


def _top(cat, score, ok, k):
    """Row numbers of the k best allowed rows, one per title."""
    out, seen = [], set()
    for i in np.argsort(-score, kind='stable'):
        if len(out) >= k or score[i] <= 0:
            break
        name = _name(cat.title.iat[i])
        if ok[i] and name not in seen:
            out.append(int(i))
            seen.add(name)
    return out


def best_watches(seed_ids, k=10, hidden_gems=False, types=None, platforms=None, rec=None, quality=None,
                 votes=None, friend_ids=(), seen_ids=(), age='', english=False) -> list[tuple[str, float, str]]:
    """Up to k (id, score, reason), best first but spread out.
    Without any seeds, well-known and highly rated titles.
    hidden_gems discounts high vote counts (default: data/ratings.parquet) and does nothing without them.
    friend_ids: a second person's titles, for a movie night.
    seen_ids: never picked, and unlike the seeds they do not affect scores or reasons.
    age: '', 'teens' or 'kids'; only titles rated for that age, and for kids no horror or thrillers.
    english: only titles known to be made in English."""
    cat = load_catalog()
    score, _, reason, rec = _scores(cat, seed_ids, rec, quality, friend_ids)
    if hidden_gems and (popularity := _popularity(cat, votes)) is not None:
        score = score * (1 - 0.8 * popularity)
    ok = _allowed(cat, [*seed_ids, *friend_ids], types, platforms, seen_ids, age, _langs(cat, rec) if english else None)
    rows = _top(cat, score, ok, max(_POOL, k))
    if rec is not None and rows:
        rows = [rows[n] for n in rec.rerank(rows, score[rows], k, _DIVERSITY)]
    return [(cat.id.iat[i], float(score[i]), reason(i)) for i in rows[:k]]


def _pick(pool, score, minutes, genres, budget):
    """Beam-search knapsack over pool (best first); returns the chosen rows."""
    states = [(0.0, 0, ())]  # value, minutes used, rows
    for i in pool:
        grown = []
        for value, used, rows in states:
            if used + minutes[i] > budget:
                continue
            repeat = max((len(genres[i] & genres[j]) / max(1, len(genres[i] | genres[j])) for j in rows), default=0)
            gain = score[i] * (1 - _REPEAT_PENALTY * repeat) * minutes[i]
            grown.append((value + gain, used + minutes[i], rows + (i,)))
        states = sorted(states + grown, key=lambda s: -s[0])[:_BEAM]
    varied = (r for _, _, r in states if len(r) < 3 or len(set().union(*(genres[i] for i in r))) > 1)
    return list(next(varied, states[0][2]))


def _arc(rows, score, light, uplift):
    """Order the night: light opener, strongest film in the middle, lighter or uplifting closer."""
    if len(rows) < 2:
        return [(i, 'main') for i in rows]
    main = max(rows, key=lambda i: score[i])
    rest = [i for i in rows if i != main]
    closer = max(rest, key=lambda i: light[i] + uplift[i]) if len(rest) > 1 else None
    before = sorted((i for i in rest if i != closer), key=lambda i: -light[i])
    order = [(before[0], 'opener')] + [(i, 'build-up') for i in before[1:]] + [(main, 'main')]
    return order + ([(closer, 'closer')] if closer is not None else [])


def _series_in_order(plan, cat, series):
    """Films of one series swap places so that the earlier comes first (same year: by title). Without a known series,
    the title decides (Ip Man 2, Ip Man 3); grouping two unrelated films that way only puts them by year."""
    rows = [i for i, _ in plan]
    keys = [series[i] or _base_name(cat.title.iat[i]) for i in rows]
    for key in set(keys):
        at = [n for n, k in enumerate(keys) if k == key]
        for n, i in zip(at, sorted((rows[n] for n in at), key=lambda i: (cat.year.iat[i], cat.title.iat[i]))):
            rows[n] = i
    return [(i, slot) for i, (_, slot) in zip(rows, plan)]


def weekend_playlist(seed_ids, hours=6.0, platforms=None, mood=None, min_quality=0.5, rec=None, quality=None,
                     moods=None, age='', english=False) -> list[dict]:
    """Films within `hours`, in viewing order, or []. mood: None, 'light', 'tense', 'dark' or 'uplifting'.
    age and english: as in best_watches.
    Movies only: shows have a season count, not a runtime, so they cannot be budgeted."""
    if mood not in (None, 'light', 'tense', 'dark', 'uplifting'):
        raise ValueError(f'unknown mood: {mood!r}')
    cat = load_catalog()
    score, q, reason, rec = _scores(cat, seed_ids, rec, quality)
    if moods is None:
        from mini_imdb.reviews.mood import mood_scores
        moods = mood_scores(cat)
    moods = moods.set_index('id').reindex(cat.id).fillna(0)
    fit = score if mood is None else score * (0.2 + 0.8 * moods[mood].to_numpy())

    budget = int(hours * 60)
    minutes = cat.duration_min.fillna(0).to_numpy().round().astype(int)
    ok = _allowed(cat, seed_ids, ['Movie'], platforms, age=age, langs=_langs(cat, rec) if english else None) & (q >= min_quality)
    ok &= (minutes >= _MIN_FILM) & (minutes <= min(_MAX_FILM, budget))
    pool = _top(cat, fit, ok, _POOL)
    if not pool:
        return []
    genres = {i: set(cat.genres.iat[i]) - _NOT_GENRES for i in pool}
    rows = _pick(pool, fit, minutes, genres, budget)

    out = []
    night = _arc(rows, fit, moods.light.to_numpy(), moods.uplifting.to_numpy())
    for i, slot in _series_in_order(night, cat, rec.series if rec else [None] * len(cat)):
        why = [reason(i), ', '.join(sorted(genres[i])), f'{mood} mood' if mood else '']
        out.append({'id': cat.id.iat[i], 'title': cat.title.iat[i], 'minutes': int(minutes[i]), 'slot': slot,
                    'why': '; '.join(w for w in why if w)})
    return out
