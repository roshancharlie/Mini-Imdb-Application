"""Which of the collected Wikidata / Wikipedia fields help "You may also like"? Judged by MovieLens co-likes.

Every field gets its own similarity channel on top of a re-tuned version of the shipped score. A pair where either
title lacks the field gets that query's mean, so having data is not itself a reward. Settings are picked on one half
of the query films and reported on the other, for three random splits.

Usage: python research/collected_data.py --movielens data/raw/movielens/ml-32m [fields|combine|topics|bge|check]
"""
import argparse
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval'), str(ROOT / 'scripts'), str(ROOT / 'research')]
import eval_recommender as ev  # noqa: E402
from recommender_v2 import Harness, cast_overlap, ci  # noqa: E402

DATA = ROOT / 'data'
WEIGHTS = (0.05, 0.1, 0.2, 0.3, 0.5)
# Year, language, country, format, company and award categories repeat other signals or only mark famous films.
NOT_TOPIC = re.compile(r'\d{4}|language|award|winner|nominee|original (film|program)|(pictures|studios|entertainment) films'
                       r'|films (directed|produced|scored|shot|with screenplays)|television (films|shows|series|dramas)$', re.I)

# Sentences about money, prizes and reviews say how famous a film is, not what it is like.
FAME = re.compile(r'gross|box office|budget|million|award|nominat|oscar|acclaim|critic|review|prais|success|receiv|accolade'
                  r'|best film|greatest|rotten tomatoes|metacritic|national film registry', re.I)
TUNED = dict(emb=0.5, year=0.15, decay=10, lang=0.05)     # section 1's pick; section 3 starts from it


def without_fame(text):
    return ' '.join(s for s in re.split(r'(?<=[.!?])\s+', text) if not FAME.search(s))


def topics(categories):
    return [c for c in categories if not NOT_TOPIC.search(c)]


def sources(cat):
    """{field: catalogue id -> text or list of labels}."""
    w = pd.read_parquet(DATA / 'wikidata.parquet').drop_duplicates('id').set_index('id')
    p = pd.read_parquet(DATA / 'wiki_pages.parquet', columns=['id', 'lang', 'plot_text', 'summary', 'categories'])
    p = p[p.lang == 'en'].drop_duplicates('id').set_index('id')
    t = pd.read_parquet(DATA / 'hf' / 'titles.parquet').set_index('id')     # has no Disney+ titles

    def names(*columns):
        text = t[list(columns)].fillna('').agg(', '.join, axis=1)
        return text.map(lambda s: [n.strip().lower() for n in re.split(r'[,\n;]|\band\b', s) if n.strip()])

    return {'plot words': p.plot_text, 'summary words': p.summary,
            'topic categories': p.categories.map(topics), 'all categories': p.categories.map(list),
            'Wikidata subjects': w.subjects.map(list), 'Wikidata story locations': w.narrative_locations.map(list),
            'composer and cinematographer': names('infobox_music', 'infobox_cinematography'),
            'studio': names('infobox_studio')}


def matrix(cat, source):
    """(unit TF-IDF rows aligned to the catalogue, which rows have the field)."""
    values = [source.get(i) for i in cat.id]
    has = np.array([v is not None and v is not np.nan and len(v) > 0 for v in values])
    if isinstance(next(v for v, ok in zip(values, has) if ok), str):
        vec, blank = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2, max_df=0.5, dtype=np.float32), ''
    else:
        vec, blank = TfidfVectorizer(analyzer=list, min_df=2, dtype=np.float32), []
    X = vec.fit_transform([v if ok else blank for v, ok in zip(values, has)]).tocsr()
    return X, np.diff(X.indptr) > 0


def channel(h, X, has):
    """Candidate x query cosine; a pair with a side missing gets the query's mean over the known pairs."""
    S = h.cos(X)
    both = has[h.cand][:, None] & has[h.q_rows][None, :]
    return np.where(both, S, np.where(both, S, 0).sum(0) / np.maximum(both.sum(0), 1)).astype(np.float32)


def shuffled(X, has):
    """Placebo: every title that has the field gets another title's."""
    rows = np.arange(X.shape[0])
    own = np.flatnonzero(has)
    rows[own] = np.random.default_rng(0).permutation(own)
    return X[rows]


def base_score(h, p):
    year = h.year if p['decay'] == 10 else h.year20
    return (1 - p['emb']) * h.counts + p['emb'] * h.emb + p['year'] * year + p['lang'] * h.lang


def measure(h, S):
    """(nDCG, popularity-corrected nDCG) per query film and the share of its picks under 1,000 IMDb votes."""
    S[h.queries, np.arange(h.m)] = -np.inf
    top = ev.top_k(S)
    return np.array([ev.ndcg(top, h.judges['cos']), ev.ndcg(top, h.judges['pmi']), h.tail[top].mean(0)])


def grid(**options):
    return [dict(zip(options, values)) for values in itertools.product(*options.values())]


class Report:
    def __init__(self, h, base):
        self.h, self.base, self.lines = h, base, []

    def say(self, line=''):
        print(line, flush=True)
        self.lines.append(line)

    def head(self):
        self.say('| score | nDCG@10 held out | gain per split | 95% CI, split 0 | popularity-corrected gain | '
                 'little-known picks | picked (split 0) |')
        self.say('|---|---|---|---|---|---|---|')

    def row(self, name, settings, runs):
        """runs: one measure() per setting. self.base: one measure() per split. Returns the pick of each split."""
        picks, now, gains, pmi, tail = [], [], [], [], []
        for s, perm in enumerate(self.h.halves):
            tune, held = perm[::2], perm[1::2]
            best = max(range(len(runs)), key=lambda i: runs[i][0][tune].mean())
            picks.append(best)
            d = (runs[best] - self.base[s])[:, held]
            now.append(runs[best][0][held].mean())
            gains.append(d[0].mean())
            pmi.append(d[1].mean())
            tail.append(runs[best][2][held].mean())
            if not s:
                interval = ci(d[0])
        label = ' '.join(f'{k} {v}' for k, v in settings[picks[0]].items())
        self.say(f'| {name} | {np.mean(now):.3f} | {" ".join(f"{g:+.3f}" for g in gains)} | {interval} | '
                 f'{np.mean(pmi):+.3f} | {np.mean(tail):.1%} | {label} |')
        return picks


def combine(h, out):
    """Is the article intro's gain real, and does anything add to it?"""
    src = sources(h.cat)
    src['summary words'] = src['summary words'].dropna()
    made = {k: matrix(h.cat, v) for k, v in {
        'intro': src['summary words'], 'intro, no fame sentences': src['summary words'].map(without_fame),
        'first intro paragraph': src['summary words'].str.split('\n').str[0],
        'topics': src['topic categories'], 'plot': src['plot words']}.items()}
    C = {k: channel(h, *v) for k, v in made.items()}
    clean = C['intro, no fame sentences']
    out.base = [measure(h, base_score(h, TUNED))] * 3
    workers = Parallel(n_jobs=6, prefer='threads')
    out.say('\n## 3. The article intro, checked and combined\n')
    out.say('Against the re-tuned score. "No fame sentences" drops every sentence about money, awards or reviews.\n')
    out.head()

    def table_row(name, extra, trials):
        runs = workers(delayed(lambda p: measure(h, base_score(h, {**TUNED, **p}) + sum(p[k] * X for k, X in extra.items())))(p)
                       for p in trials)
        out.row(name, trials, runs)

    single = grid(emb=(0.5, 0.65), year=(0.15, 0.2), w=(0.3, 0.5, 0.7, 1.0, 1.4))
    for name in ('intro', 'intro, no fame sentences', 'first intro paragraph'):
        table_row(name, {'w': C[name]}, single)
    pairs = grid(emb=(0.5, 0.65), year=(0.2,), w=(0.5, 0.7, 1.0), w2=(0.1, 0.2, 0.3))
    table_row('intro without fame + topics', {'w': clean, 'w2': C['topics']}, pairs)
    table_row('intro without fame + plot words', {'w': clean, 'w2': C['plot']}, pairs)

    has = made['intro, no fame sentences'][1]
    mask, q = has[h.cand], has[h.q_rows]
    old, new = (h.measure(S, mask)['cos'][q] for S in (base_score(h, TUNED), base_score(h, {**TUNED, 'year': 0.2}) + 0.7 * clean))
    out.say(f'\nOnly films that have an intro ({mask.sum()} ranked, {q.sum()} queries; fixed weight 0.7): '
            f'{old.mean():.3f} -> {new.mean():.3f}, {(new - old).mean():+.3f} {ci(new - old)}.')
    third = pd.qcut(h.votes[h.queries], 3, labels=False)
    gain = (measure(h, base_score(h, {**TUNED, 'year': 0.2}) + 0.7 * clean) - out.base[0])[0]
    out.say('Gain by fame of the query film (IMDb-vote thirds): ' + ', '.join(
        f'{n} {gain[third == t].mean():+.3f}' for t, n in enumerate(('least', 'middle', 'most'))) + '.')
    with (ROOT / 'research' / 'results_collected_data.md').open('a', encoding='utf-8') as f:
        f.write('\n'.join(out.lines) + '\n')


def strict_topics(h, out):
    """Topic categories without the remaining fame and format markers, on all films and on those that have them."""
    from scripts.build_index import topics as strict
    raw = pd.read_parquet(DATA / 'wiki_pages.parquet', columns=['id', 'lang', 'categories'])
    raw = raw[raw.lang == 'en'].drop_duplicates('id').set_index('id').categories
    built = {'topics as in section 2': matrix(h.cat, raw.map(topics)), 'strict topics': matrix(h.cat, raw.map(strict))}
    built['placebo: strict topics'] = shuffled(*built['strict topics']), built['strict topics'][1]
    out.base = [measure(h, base_score(h, TUNED))] * 3
    workers = Parallel(n_jobs=6, prefer='threads')
    out.say('\n## 4. Topic categories, checked\n')
    out.say('"Strict" also drops registry, studio, 3D/IMAX and housekeeping categories (`topics` in scripts/build_index.py).\n')
    out.head()
    trials = grid(emb=(0.35, 0.5, 0.65), year=(0.15, 0.2, 0.3), w=(0.1, 0.2, 0.3, 0.4, 0.6))
    third = pd.qcut(h.votes[h.queries], 3, labels=False)
    notes = []
    for name, (X, has) in built.items():
        C = channel(h, X, has)
        runs = workers(delayed(lambda p: measure(h, base_score(h, {**TUNED, **p}) + p['w'] * C))(p) for p in trials)
        pick = trials[out.row(name, trials, runs)[0]]
        mask, q = has[h.cand], has[h.q_rows]
        new = base_score(h, {**TUNED, **pick}) + pick['w'] * C
        d = (h.measure(new, mask)['cos'] - h.measure(base_score(h, TUNED), mask)['cos'])[q]
        gain = (measure(h, new) - out.base[0])[0]
        notes.append(f'- {name}: only films that have it ({mask.sum()} ranked, {q.sum()} queries) {d.mean():+.3f} {ci(d)}; '
                     'by fame of the query film, least / middle / most: '
                     + ' / '.join(f'{gain[third == t].mean():+.3f}' for t in range(3)))
    out.say('\nWith the split-0 weights, all queries:\n')
    for n in notes:
        out.say(n)
    with (ROOT / 'research' / 'results_collected_data.md').open('a', encoding='utf-8') as f:
        f.write('\n'.join(out.lines) + '\n')


def bge(h, out):
    """The shipped sentence model over the new text, as its own channel, against and beside plain word matching."""
    from scripts import build_index
    src = sources(h.cat)
    raw = pd.read_parquet(DATA / 'wiki_pages.parquet', columns=['id', 'lang', 'categories'])
    raw = raw[raw.lang == 'en'].drop_duplicates('id').set_index('id').categories
    texts = {'topics': raw.map(lambda c: '. '.join(build_index.topics(c))),
             'intro without fame': src['summary words'].dropna().map(without_fame)}
    C = {'topic words': channel(h, *matrix(h.cat, raw.map(build_index.topics)))}
    ids = h.rec.ids[h.cand]
    for name, text in texts.items():
        found = {i: text[i] for i in ids if text.get(i)}
        f = DATA / 'eval_cache' / f'bge_{name.replace(" ", "_")}.npy'
        if not f.exists():
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(build_index.MODEL, device='cpu')
            np.save(f, model.encode(list(found.values()), batch_size=64, normalize_embeddings=True))
        X, has = np.zeros((len(h.cat), 384), np.float32), np.zeros(len(h.cat), bool)
        rows = [h.rec.row[i] for i in found]
        X[rows], has[rows] = np.load(f), True
        C[f'BGE {name}'] = channel(h, X, has)
    out.base = [measure(h, base_score(h, TUNED))] * 3
    workers = Parallel(n_jobs=6, prefer='threads')
    out.say('\n## 5. BGE vectors of the new text\n')
    out.head()

    def table_row(name, extra, trials):
        runs = workers(delayed(lambda p: measure(h, base_score(h, {**TUNED, **p}) + sum(p[k] * X for k, X in extra.items())))(p)
                       for p in trials)
        out.row(name, trials, runs)

    table_row('topic words (section 4)', {'w': C['topic words']}, grid(emb=(0.5, 0.65), year=(0.15, 0.2), w=(0.1, 0.2, 0.3, 0.4)))
    for name in list(C)[1:]:
        table_row(name, {'w': C[name]}, grid(emb=(0.35, 0.5, 0.65), year=(0.15, 0.2), w=(0.1, 0.2, 0.4, 0.7, 1.0)))
        table_row(f'topic words + {name}', {'w': C['topic words'], 'w2': C[name]},
                  grid(emb=(0.35, 0.5, 0.65), year=(0.15, 0.2), w=(0.1, 0.2, 0.3), w2=(0.1, 0.2, 0.4)))
    with (ROOT / 'research' / 'results_collected_data.md').open('a', encoding='utf-8') as f:
        f.write('\n'.join(out.lines) + '\n')


def check(h, out):
    """BGE topics: is it the content of the topics, or how many a film has (famous films have more)?"""
    from scripts import build_index
    raw = pd.read_parquet(DATA / 'wiki_pages.parquet', columns=['id', 'lang', 'categories'])
    raw = raw[raw.lang == 'en'].drop_duplicates('id').set_index('id').categories.map(build_index.topics)
    own = np.array([h.rec.row[i] for i in h.rec.ids[h.cand] if len(raw.get(i, []))])
    size = np.array([len(raw[i]) for i in h.rec.ids[own]])
    X, has = np.zeros((len(h.cat), 384), np.float32), np.zeros(len(h.cat), bool)
    X[own], has[own] = np.load(DATA / 'eval_cache' / 'bge_topics.npy'), True
    fake, g = X.copy(), np.random.default_rng(0)
    for bucket in np.array_split(own[np.argsort(size, kind='stable')], 40):
        fake[bucket] = X[g.permutation(bucket)]
    out.base = [measure(h, base_score(h, TUNED))] * 3
    workers = Parallel(n_jobs=6, prefer='threads')
    out.say('\n## 6. BGE topics, checked\n')
    out.say('The placebo gives each film the topics of another film with about as many topics.\n')
    out.head()
    trials = grid(emb=(0.35, 0.5, 0.65), year=(0.15, 0.2, 0.3), w=(0.2, 0.4, 0.7, 1.0))
    third = pd.qcut(h.votes[h.queries], 3, labels=False)
    mask, q, notes = has[h.cand], has[h.q_rows], []
    for name, V in {'BGE topics': X, 'placebo: same number of topics': fake}.items():
        C = channel(h, V, has)
        runs = workers(delayed(lambda p: measure(h, base_score(h, {**TUNED, **p}) + p['w'] * C))(p) for p in trials)
        out.row(name, trials, runs)
        new = base_score(h, {**TUNED, 'year': 0.2}) + 0.7 * C
        d = (h.measure(new, mask)['cos'] - h.measure(base_score(h, TUNED), mask)['cos'])[q]
        gain = (measure(h, new) - out.base[0])[0]
        notes.append(f'- {name}: only films that have topics {d.mean():+.3f} {ci(d)}; by fame of the query film, least / '
                     'middle / most: ' + ' / '.join(f'{gain[third == t].mean():+.3f}' for t in range(3)))
    out.say('\nWith weight 0.7, all queries:\n')
    for n in notes:
        out.say(n)
    with (ROOT / 'research' / 'results_collected_data.md').open('a', encoding='utf-8') as f:
        f.write('\n'.join(out.lines) + '\n')


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--movielens', type=Path, required=True)
    a.add_argument('part', nargs='?', choices=('fields', 'combine', 'topics', 'bge', 'check'), default='fields')
    a = a.parse_args()
    a.data, a.cache = DATA, DATA / 'eval_cache'
    h = Harness(a)
    h.year20 = h.year ** 0.5                                   # exp(-gap / 20)
    lang = h.rec.langs
    h.lang = ((lang[h.cand][:, None] == lang[h.q_rows][None, :]) & pd.notna(lang[h.cand])[:, None]).astype(np.float32)
    if a.part == 'combine':
        return combine(h, Report(h, None))
    if a.part == 'topics':
        return strict_topics(h, Report(h, None))
    if a.part == 'check':
        return check(h, Report(h, None))
    if a.part == 'bge':
        return bge(h, Report(h, None))
    workers = Parallel(n_jobs=6, prefer='threads')             # numpy lets go of the GIL; threads share the matrices

    shipped = dict(emb=0.35, year=0.2, decay=10, lang=0.1)
    ship_run = measure(h, base_score(h, shipped))
    out = Report(h, [ship_run] * 3)
    out.say('# Which collected fields help the recommender?\n')
    out.say(f'Script: `research/collected_data.py`. {h.n} judged films, {h.m} query films, films only. Gains are paired, '
            'on held-out query films, before the variety and acclaim re-ranks.\n')
    out.say('## 1. Re-tuning the weights already in use\n')
    out.head()
    out.row('shipped', [shipped], [ship_run])
    settings = grid(emb=(0.35, 0.5, 0.65, 0.8), year=(0.1, 0.15, 0.2, 0.3), decay=(10, 20), lang=(0.05, 0.1, 0.15))
    runs = workers(delayed(lambda p: measure(h, base_score(h, p)))(p) for p in settings)
    picks = out.row('re-tuned', settings, runs)
    out.say(f'\nPicked per split: {"; ".join(str(settings[i]) for i in picks)}\n')

    out.base = [runs[i] for i in picks]
    tuned = settings[picks[0]]
    out.say('## 2. One new field at a time, against the re-tuned score\n')
    out.say(f'The embedding and year weights are re-picked with the field, so it cannot win by covering a stale weight. '
            f'Decay {tuned["decay"]} and language {tuned["lang"]} stay fixed. "Placebo" gives each title another title\'s field.\n')
    channels, share = {}, {}
    for name, source in sources(h.cat).items():
        X, has = matrix(h.cat, source)
        share[name] = has[h.cand].mean()
        channels[name] = channel(h, X, has)
        if name in ('plot words', 'summary words', 'topic categories', 'all categories'):
            channels[f'placebo: {name}'] = channel(h, shuffled(X, has), has)
    channels['whole-name cast overlap'] = cast_overlap(h, h.cat.cast.tolist())
    out.head()
    trials = [{**tuned, **p} for p in grid(emb=(0.35, 0.5, 0.65), year=(0.15, 0.2, 0.3), w=WEIGHTS)]
    for name, C in channels.items():
        runs = workers(delayed(lambda p: measure(h, base_score(h, p) + p['w'] * C))(p) for p in trials)
        out.row(name, [{k: p[k] for k in ('emb', 'year', 'w')} for p in trials], runs)
    out.say('\nShare of judged films with the field: ' + ', '.join(f'{k} {v:.0%}' for k, v in share.items()) + '.')
    (ROOT / 'research' / 'results_collected_data.md').write_text('\n'.join(out.lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
