"""Do niches help "You may also like"? Picks a build and settings on the tuning half, reports the held-out half.

Harness: eval/eval_recommender.py ground truth, research/recommender_cross_science.py split and bootstrap.
Usage: python research/niches_eval.py --movielens <ml-32m dir>   (prints markdown; MovieLens is never committed)
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'eval'), str(ROOT / 'research')]
import build_niches as bn  # noqa: E402
from eval_recommender import K, ground_truth, ndcg, top_k  # noqa: E402
from mini_imdb.data.catalog import load_catalog  # noqa: E402
from mini_imdb.recommend.similar import DIVERSITY, POOL, STRATEGY, Recommender  # noqa: E402
from recommender_cross_science import Data  # noqa: E402

BONUS = [0.01, 0.02, 0.05, 0.1, 0.2]
BUILDS = [(kind, k) for kind in ('bge', 'lang', 'hybrid') for k in (10, 20)]


def cap(order, labels, n, k=K):
    """First k of `order` with at most n per niche; -1 is never capped. Skipped items come back if k is short."""
    taken, out, spare = Counter(), [], []
    for r in order:
        c = labels[r]
        if c >= 0 and taken[c] >= n:
            spare.append(r)
            continue
        taken[c] += 1
        out.append(r)
        if len(out) == k:
            break
    return (out + spare)[:k]


def explore(order, labels, query_niche, k=K):
    """Keep the first k-1; the last slot goes to the best later item from a niche not yet shown."""
    head = list(order[:k - 1])
    seen = {labels[r] for r in head} | {query_niche, -1}
    pick = next((r for r in order[k - 1:] if labels[r] not in seen), order[k - 1])
    return head + [pick]


class Eval:
    def __init__(self, ml_dir):
        self.cat = load_catalog()
        self.cand, truths, queries, _ = ground_truth(ml_dir, self.cat)
        self.sub = self.cat.iloc[self.cand].reset_index(drop=True)
        self.data = Data(self.sub, truths['all'], queries)
        self.R = Recommender.load()
        self.S = np.hstack([self.R.scores(self.cand[s:s + 500])[self.cand].astype(np.float32)   # chunked: memory
                            for s in range(0, len(self.cand), 500)])          # candidates x candidates
        np.fill_diagonal(self.S, -np.inf)
        self.genres = list(self.sub.genres)

    def orders(self, q, bonus=0.0, labels=None, diversity=DIVERSITY, strategy=STRATEGY, depth=K):
        """Per query: the `depth` titles the app would show first (all POOL most relevant ones with diversity 0)."""
        S = self.S[:, q]
        if bonus:
            S = S + bonus * ((labels[:, None] == labels[q][None, :]) & (labels[q] >= 0))
        pools = np.argsort(-S, axis=0, kind='stable')[:POOL]
        if not diversity:
            return list(pools.T)
        return [p[self.R.rerank(self.cand[p], S[p, j], depth, diversity, strategy)] for j, p in enumerate(pools.T)]

    def top(self, orders):
        return np.array([o[:K] for o in orders]).T

    def measures(self, top, q):
        """Per query: nDCG@10, distinct genres in the top 10, long-tail share."""
        kinds = [len(set().union(*(self.genres[t] for t in col))) for col in top.T]
        return np.stack([ndcg(top, self.data.truth[:, q]), kinds, (self.data.votes[top] < 1000).mean(0)])

    def row(self, label, top, base, changed=None):
        m = self.measures(top, self.data.test)
        cells = []
        for i, fmt in enumerate(('{:.3f}', '{:.2f}', '{:.1%}')):
            lo, hi = self.data.ci(m[i] - base[i])
            sign = fmt.replace(':', ':+')
            cells.append(f'{fmt.format(m[i].mean())} | {sign.format((m[i] - base[i]).mean())} '
                         f'[{sign.format(lo)}, {sign.format(hi)}]')
        print(f'| {label} | ' + ' | '.join(cells) + f' | {"" if changed is None else f"{changed:.0%}"} |', flush=True)


def header():
    print('| method | nDCG@10 | diff, 95% CI | genres in top 10 | diff | long tail | diff | lists changed |\n'
          '|---|---|---|---|---|---|---|---|')


def bcubed(labels, truth, beta):
    """(precision, recall, F_beta, AMI) over titles that have both a niche and a weak label."""
    pairs = [(c, t) for c, t in zip(labels, truth) if c >= 0 and t is not None]
    both, clusters, classes = Counter(pairs), Counter(c for c, _ in pairs), Counter(t for _, t in pairs)
    p = sum(n * n / clusters[c] for (c, _), n in both.items()) / len(pairs)
    r = sum(n * n / classes[t] for (_, t), n in both.items()) / len(pairs)
    f = (1 + beta ** 2) * p * r / (beta ** 2 * p + r)
    return p, r, f, adjusted_mutual_info_score([t for _, t in pairs], [c for c, _ in pairs])


def one_label(lists, pick):
    """One label per title: its most common (pick=-1) or rarest (pick=1) entry over the catalogue."""
    df = Counter(x for xs in lists for x in set(xs))
    return [min(xs, key=lambda x: (pick * df[x], x)) if len(xs) else None for xs in lists]


def diagnostics(ev, labels, family, wikidata):
    subjects = dict(zip(wikidata.id, wikidata.subjects))
    truths = {'Wikidata subjects (most common per title)': one_label([list(subjects.get(i, [])) for i in ev.cat.id], -1),
              'catalogue genres (rarest per title)': one_label(list(ev.cat.genres), 1)}
    print('\n## Diagnostics against weak labels (all titles, -1 left out)\n')
    print('| labels | level | titles | B3 precision | B3 recall | F | AMI |\n|---|---|---|---|---|---|---|')
    rng = np.random.default_rng(0)
    for name, truth in truths.items():
        for level, lab, beta in [('niche (F0.5)', labels, 0.5), ('family (F2)', family, 2),
                                 ('niche, shuffled (F0.5)', labels.copy(), 0.5)]:
            if 'shuffled' in level:
                lab[lab >= 0] = rng.permutation(lab[lab >= 0])
            p, r, f, ami = bcubed(lab, truth, beta)
            n = sum(c >= 0 and t is not None for c, t in zip(lab, truth))
            print(f'| {name} | {level} | {n} | {p:.3f} | {r:.3f} | {f:.3f} | {ami:.3f} |')


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--movielens', type=Path, required=True)
    ev = Eval(args.parse_args().movielens)
    data, tune, test = ev.data, ev.data.tune, ev.data.test
    wikidata = bn.load_wikidata()
    region = bn.regions(ev.R.cat, wikidata)

    def acc(top, q):
        return ndcg(top, data.truth[:, q]).mean()

    raw = ev.top(ev.orders(test, diversity=0))
    app = ev.top(ev.orders(test))
    raw_base, app_base = ev.measures(raw, test), ev.measures(app, test)
    tune_base = acc(ev.top(ev.orders(tune)), tune)
    print(f'{len(ev.cand)} films, {len(tune)} tuning and {len(test)} held-out queries. Baselines on the held-out '
          f'half: no diversity {raw_base[0].mean():.3f}, as the app ships it (DPP {DIVERSITY}) {app_base[0].mean():.3f}.')

    print('\n## Build choice (tuning half, app pipeline + same-niche bonus)\n')
    print(f'Baseline without niches: {tune_base:.4f}.\n')
    print('| space | k | niches | unassigned | best bonus | nDCG@10 | minus baseline |\n|---|---|---|---|---|---|---|')
    found = []
    for kind, k in BUILDS:
        labels, family = bn.build(ev.R, region, kind, k)[:2]
        lab = labels[ev.cand]
        score, b = max((acc(ev.top(ev.orders(tune, b, lab)), tune), b) for b in BONUS)
        print(f'| {kind} | {k} | {labels.max() + 1} | {(labels < 0).mean():.1%} | {b} | {score:.4f} '
              f'| {score - tune_base:+.4f} |', flush=True)
        found.append((score, kind, k, b, labels, family))
    _, kind, k, b, labels, family = max(found, key=lambda f: f[0])
    lab, fam = labels[ev.cand], family[ev.cand]
    print(f'\nChosen: space={kind}, k={k}.')

    print('\n## (a) same-niche signal, held-out half\n')
    header()
    ev.row('no diversity (reference)', raw, raw_base)
    ev.row(f'no diversity + niche bonus {b}', ev.top(ev.orders(test, b, lab, 0)), raw_base)
    ev.row('app baseline (DPP)', app, app_base)
    for label, groups in [('niche', lab), ('family', fam)]:
        best = max(BONUS, key=lambda x: acc(ev.top(ev.orders(tune, x, groups)), tune))
        top = ev.top(ev.orders(test, best, groups))
        ev.row(f'DPP + {label} bonus {best}', top, app_base, (top != app).any(0).mean())

    orders = ev.orders(test, depth=POOL)
    q_niche = lab[test]
    print('\n## (b) at most N per niche in the top 10, against the app baseline\n')
    header()
    for n in (1, 2, 3, 5):
        top = np.array([cap(o, lab, n) for o in orders]).T
        ev.row(f'DPP + cap {n}', top, app_base, (top != app).any(0).mean())
    for strategy, d in [('dpp', 0.1), ('dpp', 0.2), ('msd', 0.05)]:
        top = ev.top(ev.orders(test, diversity=d, strategy=strategy))
        ev.row(f'control: {strategy} {d}, no niches', top, app_base, (top != app).any(0).mean())

    print('\n## (c) explore slot (slot 10), against the app baseline\n')
    header()
    top = np.array([explore(o, lab, c) for o, c in zip(orders, q_niche)]).T
    ev.row('best title from a niche not shown', top, app_base, (top != app).any(0).mean())
    new_genre = []
    for o in orders:
        seen = set().union(*(ev.genres[r] for r in o[:K - 1]))
        new_genre.append(list(o[:K - 1]) + [next((r for r in o[K - 1:] if set(ev.genres[r]) - seen), o[K - 1])])
    top = np.array(new_genre).T
    ev.row('control: best title adding a genre', top, app_base, (top != app).any(0).mean())
    rng = np.random.default_rng(0)
    top = np.array([list(o[:K - 1]) + [rng.choice(o[K - 1:])] for o in orders]).T
    ev.row('control: random title from the rest of the pool', top, app_base, (top != app).any(0).mean())

    sample = ev.cat.id.iloc[rng.choice(len(ev.cat), 1000, replace=False)]
    row = ev.R.row
    lists = [[labels[row[i]] for i, _, _ in ev.R.similar(t)] for t in sample]
    print('\n## How often a cap would bind in the app (1,000 random titles, shows included)\n')
    print('| N | lists with more than N from one niche |\n|---|---|')
    for n in (1, 2, 3, 5):
        share = np.mean([max(Counter(c for c in x if c >= 0).values(), default=0) > n for x in lists])
        print(f'| {n} | {share:.0%} |')

    size = np.bincount(labels[labels >= 0])
    print(f'\n## Chosen build\n\n{len(size)} niches in {family.max() + 1} families; unassigned {(labels < 0).mean():.1%} '
          f'(movies {(labels[ev.cat.type == "Movie"] < 0).mean():.1%}, '
          f'shows {(labels[ev.cat.type == "TV Show"] < 0).mean():.1%}). Sizes: min {size.min()}, median '
          f'{int(np.median(size))}, 90th percentile {int(np.percentile(size, 90))}, max {size.max()}.')
    print('\n| size | niches |\n|---|---|')
    for lo, hi in [(5, 9), (10, 19), (20, 39), (40, 60)]:
        print(f'| {lo}-{hi} | {((size >= lo) & (size <= hi)).sum()} |')
    diagnostics(ev, labels, family, wikidata)


if __name__ == '__main__':
    main()
