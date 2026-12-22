# Cross-science ideas for the playlist, search and "less like this"

Run from the repo root, with `data/index`, `data/ratings.parquet` and `data/models/mood.parquet` built.
Machine: owner's Windows PC, 24 logical CPUs, shared with other jobs, so latencies are noisy.

    python -m research.playlist_research
    python -m research.search_sw
    python -m research.dislike_research path/to/ml-32m

## Playlist (6 h, 200 seed sets x 2 seeds, mean of both seeds)

The earlier benchmark script is not in git, so this is a reconstruction (3 seed films drawn by sqrt(votes)).
It does **not** reproduce the earlier numbers for the current beam search: budget use 99.2% (earlier 98.3/98.4),
quality-minutes .964 per budget or .973 per minute (.853/.861), genres 5.1 (3.8/3.7). The ordering against
greedy and knapsack agrees, but compare only within this table.

The objective is the one inside `playlist._pick` (score x minutes, 0.3 repeat-genre penalty, 3+ films need 2+ genres).

| method | % of optimal | runs below optimal (of 400) | budget use | quality-min / budget | genres (Hill 0) | Hill 1 | Hill 2 | ms p50 / p95 / max |
|---|---|---|---|---|---|---|---|---|
| greedy | 89.6 | 391 | 92.5% | .899 | 3.72 | 3.33 | 3.06 | 0 / 0 / 0 |
| knapsack (no penalty) | 94.6 | 355 | 99.6% | .967 | 3.92 | 3.47 | 3.17 | 1.7 / 2.8 / 4.5 |
| beam (current) | 99.35 | 161 | 99.2% | .964 | 5.10 | 4.68 | 4.33 | 2.0 / 3.5 / 4.5 |
| genetic | 99.45 | 188 | 99.4% | .966 | 5.22 | 4.81 | 4.48 | 152 / 202 / 238 |
| simulated annealing | 99.9 | 50 | 99.4% | .967 | 5.22 | 4.82 | 4.49 | 141 / 185 / 246 |
| exact branch and bound | 100 | 0 | 99.4% | .968 | 5.22 | 4.82 | 4.50 | 6.5 / 25 / 69 |

- Hill numbers (each film's minutes split across its genres) do not change the picture: exact, annealing and
  genetic tie (their order flips between seeds), then beam, knapsack, greedy at every order.
- The exact solver gets slower with the budget. 10 seed sets each: about 1 ms at 3 h, max 64 ms at 9 h,
  max 669 ms at 12 h (the app slider's top). The worst case is exponential.

### Pacing ("reaction kinetics"), beam playlists with 3+ films (about 3 films each)

Intensity = (tense + dark + 1 - light) / 3, min-max scaled inside each playlist. Target: 0 at the start,
1 at 70% of the night, 0.3 at the end. Error = RMSE (lower is better). Both were fixed before the run.

| order | seed 0 | seed 1 |
|---|---|---|
| current rule (`_arc`) | .525 | .519 |
| average of all orders (random) | .461 | .456 |
| best order for the target | .263 | .244 |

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

The dislike carries a small real signal (AUC up, random control flat) but does not improve the top 10.
Lambda 0.1 was the smallest value offered.

## Idea 7 (operations research)

Exact branch and bound, in the playlist table. Penalties only grow as films are added, so a fractional
knapsack over the currently penalised scores is a valid upper bound. Checked against brute force.

## Recommendation

- **Playlist:** replacing beam with the exact solver is the only change worth considering: optimal instead of
  99.35% on average (beam misses it in 40% of runs), for a few ms at 6 h. The gain is small. If adopted, start it
  from the beam's answer and cap its time, because of long budgets. Do not use the genetic algorithm or annealing.
- **Search:** keep the current edit distance.
- **Less like this:** nothing to replace (the app has no dislike input). If one is added, a small subtraction
  is defensible for pushing down similar dislikes, not for better top picks.
- **Pacing:** keep `_arc`; there is no user evidence either way.

## Tested / Untested

Tested: genetic algorithm, simulated annealing, exact solver, Hill numbers 0-2, arc-fit error, Smith-Waterman
with and without transpositions, subtract and threshold forms of negative selection with a random control.

Untested: user preference of any kind; reproduction of the original playlist benchmark; playlist solvers at
budgets other than 6 h (only exact-solver timing), with mood or platform filters; GA/annealing tuning (one setting
each, one random run per seed set); lambda below 0.1; embedding similarity for dislikes; real user search queries.
