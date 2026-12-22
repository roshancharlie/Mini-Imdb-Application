# Cross-science ideas for the playlist, search and "less like this"

Run from the repo root, with `data/index`, `data/ratings.parquet` and `data/models/mood.parquet` built.
Machine: owner's Windows PC, 24 logical CPUs, shared with other jobs, so latencies are noisy.

    python -m research.playlist_research
    python -m research.search_sw
    python -m research.dislike_research path/to/ml-32m

## Playlist (6 h, 200 seed sets x 2 seeds, mean of both seeds)

**Reconstruction.** The earlier benchmark script was never committed; this one is
`research/playlist_research.py`. Seed sets: uniform random draws of 3 rated movies, 200 for each of seeds 0 and 1.
Budget 6 h. Budget use = total minutes / budget. Quality-minutes = sum(quality x minutes) / budget, quality from
`quality_scores()`. Genres = distinct genres (without `playlist._NOT_GENRES`). The baseline is the current beam
search rerun here; do not compare with the earlier figures (.853/.861 quality-minutes, 3.8/3.7 genres).
A sweep of seed-set size (1, 2, 3, 5) with uniform and sqrt(votes) draws did not reproduce them either: beam
quality-minutes .95-.97 and genres 4.7-5.4 (with sum(score x minutes) / budget instead: .36-.71).

The objective is the one inside `playlist._pick` (score x minutes, 0.3 repeat-genre penalty, 3+ films need 2+ genres).
"Optimal" means optimal for that objective within the 60-film pool `_pick` is given.

| method | % of optimal | runs below optimal (of 400) | budget use | quality-min / budget | genres (Hill 0) | Hill 1 | Hill 2 | ms p50 / p95 / max |
|---|---|---|---|---|---|---|---|---|
| greedy | 87.7 | 393 | 92.1% | .898 | 3.19 | 2.86 | 2.64 | 0 / 0 / 2 |
| knapsack (no penalty) | 93.8 | 369 | 99.7% | .970 | 3.50 | 3.06 | 2.77 | 2.5 / 12 / 16 |
| beam (current) | 99.05 | 187 | 99.4% | .968 | 4.71 | 4.35 | 4.06 | 3.1 / 15 / 22 |
| genetic | 99.25 | 224 | 99.6% | .969 | 4.98 | 4.65 | 4.37 | 185 / 893 / 1042 |
| simulated annealing | 99.85 | 75 | 99.6% | .970 | 4.89 | 4.56 | 4.28 | 176 / 875 / 976 |
| exact branch and bound | 100 | 0 | 99.6% | .971 | 4.91 | 4.58 | 4.31 | 15 / 130 / 614 |

Timings are from a loaded machine; a quieter run on sqrt(votes) seed sets gave p50 / p95 / max of
2.0 / 3.5 / 4.5 ms (beam) and 6.5 / 25 / 69 ms (exact).

### Cheaper alternative: a wider beam (same 400 problems)

| `_BEAM` | % of optimal | runs below optimal | ms p50 / p95 / max |
|---|---|---|---|
| 200 (current) | 99.06 | 187 | 14 / 28 / 41 |
| 500 | 99.45 | 127 | 35 / 63 / 79 |
| 1000 | 99.60 | 90 | 69 / 104 / 131 |
| 2000 | 99.76 | 58 | 139 / 209 / 266 |

A wider beam closes only part of the gap and costs more than the exact solver does at the median.

- Hill numbers (each film's minutes split across its genres) do not change the picture: exact, annealing and
  genetic are close (within 0.1 genre), then beam, knapsack, greedy: the same ranking at orders 0, 1 and 2.
- The exact solver gets slower with the budget. 10 seed sets each: (sqrt(votes) seed sets) about 1 ms at 3 h,
  max 64 ms at 9 h, max 669 ms at 12 h (the app slider's top). The worst case is exponential.

### Pacing ("reaction kinetics"), the 391 of 400 beam playlists with 3+ films (about 3 films each)

Intensity = (tense + dark + 1 - light) / 3, min-max scaled inside each playlist. Target: 0 at the start,
1 at 70% of the night, 0.3 at the end. Error = RMSE (lower is better). Both were fixed before the run.

| order | seed 0 | seed 1 |
|---|---|---|
| current rule (`_arc`) | .538 | .524 |
| average of all orders (random) | .460 | .461 |
| best order for the target | .256 | .257 |

The best order wins by construction. The finding is only that `_arc` does not follow this curve (it was not
designed to: it puts the best-scoring film in the middle). **Whether users prefer either order is untestable here.**

## Search: Smith-Waterman re-ranker (`eval_search.py` queries, 2100 per seed)

Keyboard substitution matrix; shortlist, filters and bonuses unchanged. Weights tuned on query seeds 2, 3
(100 per kind): gap 2, neighbour -0.5, other mismatch -1, match 2, scale 3, transposition cost 1.5.

| method | seed | hit@1 | hit@5 | MRR@10 | p95 ms (two runs) |
|---|---|---|---|---|---|
| edit distance (current) | 0 | .830 | .923 | .870 | 6.0 / 6.4 |
| Smith-Waterman | 0 | .836 | .930 | .876 | 15.9 / 16.6 |
| SW + transpositions | 0 | .837 | .935 | .879 | 19.5 / 19.7 |
| edit distance (current) | 1 | .823 | .917 | .863 | 6.1 / 6.1 |
| Smith-Waterman | 1 | .822 | .921 | .865 | 16.6 / 16.4 |
| SW + transpositions | 1 | .830 | .926 | .871 | 30.8 / 45.6 |

SW + transpositions **fails** the < 20 ms limit on seed 1 (30.8 and 45.6 ms). Plain SW passes at about 16 ms, but
its gain is negligible. The baseline here (.830/.823 hit@1, .923/.917 hit@5) is slightly above the .81-.82 and
.90-.91 quoted earlier.

Gains are under 0.01 MRR, come mostly from no_space and word_order, and cost 3x or more in latency.
The eval's keyboard typos use a neighbour map like the substitution matrix, so part of any gain is circular.

## "Less like this": negative selection (MovieLens 32M)

6428 of 14781 catalogue films joined by title and year; 122034 eligible users; 10000 test users per seed
(2000 others to pick lambda / threshold). Similarity: TF-IDF over description and genres. Per user: one liked
seed, one disliked film; NDCG@10 finds the other liked films; AUC ranks held-out liked above held-out disliked.
Differences are against ignoring the dislike, with 95% bootstrap intervals.

| method | seed | NDCG@10 | AUC | d NDCG | d AUC |
|---|---|---|---|---|---|
| ignore the dislike | 0 | .0250 | .537 | | |
| subtract 0.1 x dislike | 0 | .0247 | .550 | -.0002 [-.0004, -.0001] | +.0129 [+.0102, +.0157] |
| cut if dislike sim > 0.1 | 0 | .0247 | .544 | -.0002 [-.0004, -.0000] | +.0068 [+.0051, +.0085] |
| control: subtract a random film | 0 | .0251 | .537 | +.0002 [+.0000, +.0003] | +.0001 [-.0022, +.0024] |
| ignore the dislike | 1 | .0239 | .539 | | |
| subtract 0.1 x dislike | 1 | .0237 | .550 | -.0002 [-.0003, -.0000] | +.0118 [+.0092, +.0148] |
| cut if dislike sim > 0.3 | 1 | .0239 | .540 | +.0000 [+.0000, +.0000] | +.0015 [+.0011, +.0020] |
| control: subtract a random film | 1 | .0240 | .538 | +.0001 [-.0000, +.0003] | -.0004 [-.0028, +.0018] |

The dislike carries a small real signal (AUC up, random control flat). There is **no top-10 benefit**: the NDCG
changes are the same size as the random control's, i.e. noise level.
Lambda 0.1 was the smallest value offered.

## Idea 7 (operations research)

Exact branch and bound, in the playlist table. Penalties only grow as films are added, so a fractional
knapsack over the currently penalised scores is a valid upper bound. Checked against brute force.

## Recommendation

- **Playlist:** replacing beam with the exact solver is the only change worth considering: optimal (within the
  pool) instead of 99.05% on average, where beam misses in 47% of runs. The gain is small and the cost is latency
  (p95 25-130 ms at 6 h depending on load, max 614 ms) with an exponential worst case. It should get a time cap
  and the beam's answer as fallback. A wider beam, the genetic algorithm and annealing are not worth it.
- **Search:** keep the current edit distance.
- **Less like this:** nothing to replace (the app has no dislike input). If one is added, a small subtraction
  is defensible for pushing down similar dislikes, not for better top picks.
- **Pacing:** keep `_arc`; there is no user evidence either way.

## Tested / Untested

Tested: genetic algorithm, simulated annealing, exact solver, Hill numbers 0-2, arc-fit error, Smith-Waterman
with and without transpositions, subtract and threshold forms of negative selection with a random control.

Untested: user preference of any kind; starting the exact solver from the beam's answer and capping its time; playlist solvers at
budgets other than 6 h (only exact-solver timing), with mood or platform filters; GA/annealing tuning (one setting
each, one random run per seed set); lambda below 0.1; embedding similarity for dislikes; real user search queries.
