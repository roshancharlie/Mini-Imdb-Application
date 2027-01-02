import numpy as np
import pandas as pd
import pytest

from mini_imdb.data.catalog import load_catalog
from mini_imdb.recommend import playlist
from mini_imdb.recommend.diversify import diversify

GENRES = ['drama', 'drama', 'drama', 'drama', 'comedy', 'thriller', 'romance', 'horror']
N = 40
CAT = pd.DataFrame({
    'id': [f't{i}' for i in range(N)],
    'title': [f'Title {i}' for i in range(N)],
    'year': 2000,
    'type': ['TV Show' if i % 10 == 9 else 'Movie' for i in range(N)],
    'genres': [[GENRES[i % 8]] for i in range(N)],
    'duration_min': [np.nan if i % 10 == 9 else 80 + (i * 13) % 70 for i in range(N)],
    'platforms': [['Netflix'] if i % 2 else ['Disney+'] for i in range(N)],
})
QUALITY = pd.Series(np.linspace(0.2, 0.95, N), index=CAT.id)
MOODS = pd.DataFrame({'id': CAT.id, **{m: np.random.default_rng(n).random(N)
                                       for n, m in enumerate(['light', 'tense', 'dark', 'uplifting'])}})
SEEDS = ['t36', 't38']


class Rec:
    series = [None] * N
    row = {i: n for n, i in enumerate(CAT.id)}

    def reason(self, a, b):
        return 'Similar story and themes'

    def profile_scores(self, seed_ids):
        rows = [int(s[1:]) for s in seed_ids]
        return np.array([max(1 / (1 + abs(i - r) / 10) for r in rows) for i in range(N)])

    def rerank(self, pool, score, k, diversity):
        genre = np.array([[g in gs for g in set(GENRES)] for gs in CAT.genres], float)
        return diversify(genre[pool], score, k, 'dpp', diversity)


@pytest.fixture(autouse=True)
def small_catalog(monkeypatch):
    monkeypatch.setattr(playlist, 'load_catalog', lambda: CAT)


def plan(**kw):
    return playlist.weekend_playlist(SEEDS, rec=Rec(), quality=QUALITY, moods=MOODS, **kw)


def best(**kw):
    return playlist.best_watches(SEEDS, rec=Rec(), quality=QUALITY, **kw)


@pytest.mark.parametrize('hours', [1.5, 3, 6, 10])
def test_playlist_rules(hours):
    out = plan(hours=hours)
    ids = [d['id'] for d in out]
    rows = CAT.set_index('id').loc[ids]
    assert out and sum(d['minutes'] for d in out) <= hours * 60
    assert len(ids) == len(set(ids)) and not set(ids) & set(SEEDS)
    assert (rows.type == 'Movie').all() and (QUALITY[ids] >= 0.5).all()
    if len(out) >= 3:
        assert len({g for gs in rows.genres for g in gs}) >= 2
        assert [d['slot'] for d in out][0] == 'opener' and out[-2]['slot'] == 'main' and out[-1]['slot'] == 'closer'
    assert out == plan(hours=hours)


def test_playlist_fills_the_budget_and_honours_filters():
    assert sum(d['minutes'] for d in plan()) >= 0.95 * 360
    assert all(int(d['id'][1:]) % 2 for d in plan(platforms=['Netflix']))
    assert plan(mood='dark') != plan(mood='light')
    assert plan(hours=0.5) == [] and plan(min_quality=1.0) == []
    with pytest.raises(ValueError):
        plan(mood='sleepy')


def test_playlist_keeps_a_series_in_order(monkeypatch):
    def night(cat):
        monkeypatch.setattr(playlist, 'load_catalog', lambda: cat)
        return [(d['id'], d['slot']) for d in plan(hours=10)]

    unrelated = CAT.assign(title=[f'{i} Title' for i in range(N)])
    ids, slots = zip(*night(unrelated))
    newest_first = CAT.id.map({i: 2020 - n for n, i in enumerate(ids)}).fillna(2000)
    assert night(unrelated.assign(year=newest_first)) == list(zip(ids, slots))  # no series: the night stays as it was
    assert night(CAT.assign(year=newest_first)) == list(zip(ids[::-1], slots))  # 'Title 3', 'Title 12': one series
    monkeypatch.setattr(Rec, 'series', ['Q1' if i in (ids[0], ids[-1]) else None for i in CAT.id])
    swapped = (ids[-1], *ids[1:-1], ids[0])
    assert night(unrelated.assign(year=newest_first)) == list(zip(swapped, slots))  # known series: only its films move


def test_same_year_parts_play_by_title():
    cat = pd.DataFrame({'title': ['Saga Part 2', 'Other', 'Saga Part 1'], 'year': [2003, 2001, 2003]})
    night = [(0, 'opener'), (1, 'main'), (2, 'closer')]
    assert playlist._series_in_order(night, cat, [None] * 3) == [(2, 'opener'), (1, 'main'), (0, 'closer')]


@pytest.mark.parametrize('title, name', [
    ('Ip Man 4: The Finale', 'ip man'), ('Rocky IV', 'rocky'), ('Ip Man 2 (4K UHD)', 'ip man'),
    ("Marvel Studios' Black Panther", 'black panther'), ("Marvel's Daredevil", 'marvel s daredevil'),
    ('The Godfather Part II', 'the godfather'), ('Vivo', 'vivo'), ('1917', '1917')])
def test_series_name_from_a_title(title, name):
    assert playlist._name(playlist._PART.sub('', playlist._VARIANT.sub('', title))) == name


def test_best_watches():
    out = best(k=5)
    assert len(out) == 5 and not {i for i, _, _ in out} & set(SEEDS)
    assert out[0][1] == max(s for _, s, _ in out)
    assert all(r in ('close to Title 36', 'close to Title 38') for *_, r in out)
    assert all(int(i[1:]) % 10 == 9 for i, _, _ in best(types=['TV Show']))
    assert all(int(i[1:]) % 2 == 0 for i, _, _ in best(platforms=['Disney+']))
    assert best(platforms=['Prime Video']) == []
    assert playlist.best_watches([], quality=QUALITY, k=1)[0][0] == 't39'


def test_without_picks_the_well_known_come_first(monkeypatch):
    votes = pd.Series(np.arange(N, 0, -1), index=CAT.id)  # the best rated are the least known
    general = playlist._popularity(CAT, votes)
    monkeypatch.setattr(playlist, '_popularity', lambda cat, votes=None: general)
    out = playlist.best_watches([], rec=Rec(), quality=QUALITY)
    best_id = CAT.id[int(np.argmax(QUALITY.to_numpy() * general))]
    assert len(out) == 10 and out[0][0] == best_id not in ('t0', 't39')
    assert {why for *_, why in out} == {'well known and highly rated'}
    assert playlist.weekend_playlist([], rec=Rec(), quality=QUALITY, moods=MOODS)


def test_seen_titles_are_replaced_and_change_nothing_else(monkeypatch):
    monkeypatch.setattr(playlist, '_POOL', 12)  # smaller than the catalogue, so replacements must come from beyond it
    before = {i: (s, why) for i, s, why in best()}
    seen = list(before)[:3]
    after = {i: (s, why) for i, s, why in best(seen_ids=seen)}
    assert len(after) == 10 and not set(after) & set(seen)
    assert all(after[i] == before[i] for i in set(after) & set(before))
    assert best(seen_ids=[]) == best()


def test_seen_hides_other_listings_but_not_a_remake():
    cat = pd.DataFrame({'id': list('abcd'), 'title': ['Up', 'Up (4K UHD)', 'Up', 'Up'],
                        'year': [2009, 2010, 2021, 2009], 'type': ['Movie', 'Movie', 'Movie', 'TV Show'],
                        'platforms': [['Netflix']] * 4})
    assert playlist._allowed(cat, [], None, None, ['a']).tolist() == [False, False, True, True]


def test_best_watches_spreads_genres(monkeypatch):
    def genres():
        return CAT.set_index('id').genres[[i for i, _, _ in best(k=5)]].str[0].nunique()

    spread = genres()
    monkeypatch.setattr(playlist, '_DIVERSITY', 0)
    assert spread > genres()


def test_movie_night_counts_both_people_equally():
    yours = ['t0', 't1', 't2']
    flat = pd.Series(1.0, index=CAT.id)

    class MeanRec(Rec):  # averages the seeds, as the real one does, so pooling everyone's picks would fail here
        def profile_scores(self, seed_ids):
            return np.mean([super(MeanRec, self).profile_scores([s]) for s in seed_ids], axis=0)

    def night(a, b):
        return playlist.best_watches(a, k=N, rec=MeanRec(), quality=flat, friend_ids=b)

    out = night(yours, ['t30'])
    scores = {i: s for i, s, _ in out}
    assert not set(scores) & {*yours, 't30'}
    assert scores['t3'] == pytest.approx(scores['t29'], rel=0.05)  # next to your three picks, next to their one
    why = {i: r for i, _, r in out}
    assert (why['t3'], why['t29'], why['t16']) == ('close to Title 2', 'close to Title 30', 'close to Title 2 and Title 30')
    assert night(yours, []) == night([], yours) == night(yours, yours) != out


def test_works_without_ratings(monkeypatch, tmp_path):
    from mini_imdb.data import ratings
    from mini_imdb.recommend import similar

    monkeypatch.setattr(ratings, 'OUT', tmp_path / 'none.parquet')
    similar._load_quality.cache_clear()
    assert len(playlist.best_watches(SEEDS, rec=Rec())) == 10
    assert playlist.weekend_playlist(SEEDS, rec=Rec(), moods=MOODS, min_quality=1.0)
    monkeypatch.setattr(playlist, '_popularity', lambda cat, votes=None: None)
    monkeypatch.setattr(playlist, '_fame', lambda cat: np.arange(N) / N)
    assert playlist.best_watches([])[0][::2] == ('t39', 'well known')


def test_reason_says_what_each_named_title_shares(monkeypatch):
    monkeypatch.setattr(Rec, 'reason', lambda self, a, b: f'Same director: D{a} · both Drama' if a != 30 else
                        'Similar story and themes')

    def why(seeds, friend=()):
        out = playlist.best_watches(seeds, k=N, rec=Rec(), quality=pd.Series(1.0, index=CAT.id), friend_ids=friend)
        return {i: r for i, _, r in out}

    assert why(['t36'])['t1'] == 'close to Title 36 (same director: D36 · both Drama)'
    both = why(['t10'], ['t30'])
    assert both['t20'] == 'close to Title 10 and Title 30; with Title 10: same director: D10 · both Drama'


def test_age_limit(monkeypatch):
    ratings = ['R', '13+', 'TV-PG', 'NR']
    cat = CAT.assign(age_rating=[ratings[i % 4] for i in range(N)], age_ratings=[[ratings[i % 4]] for i in range(N)])
    monkeypatch.setattr(playlist, 'load_catalog', lambda: cat)

    def rated(out):
        return {cat.age_rating[int(i[1:])] for i in out}

    assert rated(i for i, _, _ in best(age='kids')) == {'TV-PG'} and len(best(age='kids')) == 9  # all but the seed
    assert rated(i for i, _, _ in best(age='teens')) == {'TV-PG', '13+'}
    assert rated(d['id'] for d in plan(age='kids')) == {'TV-PG'} and plan(age='kids')
    assert best(age='') == best() and plan(age='') == plan()


def test_english_only(monkeypatch):
    langs = [['English', 'Hindi', None, 'American English'][i % 4] for i in range(N)]
    monkeypatch.setattr(playlist, 'original_languages', lambda cat: langs)
    assert {langs[int(i[1:])] for i, _, _ in best(english=True)} == {'English', 'American English'}
    assert {langs[int(d['id'][1:])] for d in plan(english=True)} <= {'English', 'American English'} and plan(english=True)


def test_age_limit_rules_out_every_listing_of_an_adult_film():
    cat = pd.DataFrame({'id': list('abc'), 'title': ['Up', 'Up (4K UHD)', 'Up'], 'year': [2009, 2010, 2021],
                        'type': 'Movie', 'age_ratings': [['R'], ['ALL'], ['G']], 'genres': [[]] * 3})
    assert playlist._allowed(cat, [], None, None, age='kids').tolist() == [False, False, True]


def test_the_strictest_service_decides_the_age_limit():
    cat = pd.DataFrame({'id': list('abc'), 'title': ['Stree', 'Heidi', 'Unrated'], 'year': 2018, 'type': 'Movie',
                        'age_ratings': [['13+', 'TV-MA'], ['ALL', 'NR'], ['NR']], 'genres': [[]] * 3})
    assert playlist._allowed(cat, [], None, None, age='teens').tolist() == [False, True, False]
    real = load_catalog().set_index('title')
    assert real.age_ratings['Stree'] == ['13+', 'TV-MA']


def test_kids_limit_leaves_out_horror_unless_made_for_kids():
    cat = pd.DataFrame({'id': list('abc'), 'title': ['Blacula', 'Goosebumps', 'Heidi'], 'year': 1972, 'type': 'Movie',
                        'age_ratings': [['PG']] * 3, 'genres': [['horror'], ['kids', 'thriller'], ['family']]})
    assert playlist._allowed(cat, [], None, None, age='kids').tolist() == [False, True, True]
    assert playlist._allowed(cat, [], None, None, age='teens').all()


def test_hidden_gems_prefers_fewer_votes():
    votes = pd.Series(1000, index=CAT.id)
    votes['t34'] = 1
    assert best(k=1, hidden_gems=True, votes=votes)[0][0] == 't34' != best(k=1)[0][0]
