"""'Best watches for you' and 'Next weekend playlist'.

A score is similarity to the seed titles times quality. The playlist is a knapsack over minutes (beam search)
that maximises score x minutes, discounting films whose genres repeat, then orders the night as an arc.
"""
import re

import numpy as np
import pandas as pd

from mini_imdb.data.catalog import ROOT, load_catalog, norm_title
from mini_imdb.recommend.similar import _VARIANT

_NOT_GENRES = {'international', 'independent', 'special interest', 'british', 'spanish-language', 'korean',
               'arthouse', 'classic', 'cult', 'classic & cult'}  # say where or what kind, not what the film is about
_PART = re.compile(r'(\s+(part\s+|chapter\s+|vol(ume)?\.?\s+)?(\d{1,2}|[ivx]{1,4}))?'
                   r'(\s*:.*|\s+[-–]\s.*)?\s*$', re.I)  # " 4: The Finale"
_MIN_FILM, _MAX_FILM = 60, 240  # shorts and marathon cuts make a poor film night
_POOL, _BEAM, _REPEAT_PENALTY = 60, 200, 0.3
_FITS_BOTH = 0.75  # movie night: name both people's titles only if the weaker match is this close to the stronger
_DIVERSITY = 0.1  # best watches: more varied and a little more accurate for two or more seeds, level for one (README)


def _name(title):
    """One name for a film and its "(4K UHD)" or dubbed listings."""
    return norm_title(_VARIANT.sub('', title)) or title


def _scores(cat, seed_ids, rec, quality, friend_ids=()):
    """(score, quality) per catalogue row, reason(row) and the recommender (None without known seeds: quality alone).
    A friend counts as much as the first person, however many titles each picked."""
    if quality is None:
        from mini_imdb.recommend.quality import quality_scores
        quality = quality_scores(cat)
    q = quality.reindex(cat.id).fillna(0).to_numpy(float)
    title = dict(zip(cat.id, cat.title))
    people = [[s for s in dict.fromkeys(ids) if s in title] for ids in (seed_ids, friend_ids)]
    people = [seeds for seeds in people if seeds]
    if not people:
        return q, q, lambda i: 'highly rated pick', None
    if rec is None:
        from mini_imdb.recommend.similar import Recommender
        rec = Recommender.load()
    rels = [np.clip(np.nan_to_num(rec.profile_scores(seeds)), 0, None) for seeds in people]
    rels = [r / (r.max() or 1) for r in rels]
    rel = np.mean(rels, axis=0)
    per_seed = [np.array([rec.profile_scores([s]) for s in seeds]) for seeds in people]

    def reason(i):
        best = max(r[i] for r in rels)
        closest = [title[seeds[scores[:, i].argmax()]] for seeds, scores, r in zip(people, per_seed, rels)
                   if r[i] >= _FITS_BOTH * best]
        return f"close to {' and '.join(dict.fromkeys(closest))}"

    return rel * q, q, reason, rec


def _allowed(cat, seed_ids, types, platforms, seen_ids=()):
    ok = np.ones(len(cat), bool)
    if types:
        ok &= cat.type.isin(types).to_numpy()
    if platforms:
        ok &= cat.platforms.map(lambda p: not set(p).isdisjoint(platforms)).to_numpy(bool)
    names = cat.title.map(_name)
    ok &= ~names.isin(set(names[cat.id.isin(seed_ids)])).to_numpy()
    if seen_ids:
        # a seen film takes its other listings with it, but not a remake or a show that only shares the name
        seen = cat.id.isin(seen_ids)
        gone = {(n, t, y + d) for n, t, y in zip(names[seen], cat.type[seen], cat.year[seen]) for d in (-1, 0, 1)}
        ok &= np.array([key not in gone for key in zip(names, cat.type, cat.year)])
    return ok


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
                 votes=None, friend_ids=(), seen_ids=()) -> list[tuple[str, float, str]]:
    """Up to k (id, score, reason), best first but spread out.
    hidden_gems discounts high vote counts (default: data/ratings.parquet); a title without a count is treated as popular, and without a ratings file the flag does nothing.
    friend_ids: a second person's titles, for a movie night.
    seen_ids: never picked, and unlike the seeds they do not affect scores or reasons."""
    cat = load_catalog()
    score, _, reason, rec = _scores(cat, seed_ids, rec, quality, friend_ids)
    if hidden_gems:
        path = ROOT / 'data' / 'ratings.parquet'
        if votes is None and path.exists():
            votes = pd.read_parquet(path).set_index('id').num_votes
        if votes is not None:
            popularity = votes.rank(pct=True).reindex(cat.id).fillna(1).to_numpy()
            score = score * (1 - 0.8 * popularity)
    rows = _top(cat, score, _allowed(cat, [*seed_ids, *friend_ids], types, platforms, seen_ids), max(_POOL, k))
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
    keys = [series[i] or _name(_PART.sub('', _VARIANT.sub('', cat.title.iat[i]))) for i in rows]
    for key in set(keys):
        at = [n for n, k in enumerate(keys) if k == key]
        for n, i in zip(at, sorted((rows[n] for n in at), key=lambda i: (cat.year.iat[i], cat.title.iat[i]))):
            rows[n] = i
    return [(i, slot) for i, (_, slot) in zip(rows, plan)]


def weekend_playlist(seed_ids, hours=6.0, platforms=None, mood=None, min_quality=0.5, rec=None, quality=None,
                     moods=None) -> list[dict]:
    """Films within `hours`, in viewing order, or []. mood: None, 'light', 'tense', 'dark' or 'uplifting'.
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
    ok = _allowed(cat, seed_ids, ['Movie'], platforms) & (q >= min_quality)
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
