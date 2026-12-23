# Recommender evaluation

Movies only: 6431 of 14748 catalogue movies found in MovieLens 32M; ranking is among those. 1758 query films, 879 for tuning, 879 held out. TV shows, and mixed movie/show rankings, are untested: MovieLens has no TV.

## Tuning half

Start: emb weight 0.35, year bonus 0.2, decay 10, old tag fields -> nDCG@10 0.383

| change tried (on top of everything kept above it) | nDCG@10 | paired diff, 95% CI | kept |
|---|---|---|---|
| title words in count tags | 0.384 | +0.001 [-0.003, +0.005] | no |
| embedding text without the title | 0.342 | -0.041 [-0.046, -0.036] | no |
| embedding weight 0 (counts only) | 0.329 | -0.054 [-0.059, -0.049] | no |
| embedding weight 0.2 | 0.362 | -0.021 [-0.024, -0.018] | no |
| embedding weight 0.5 | 0.395 | +0.012 [+0.009, +0.015] | yes |
| director tokens | 0.398 | +0.003 [+0.001, +0.005] | yes |
| director tokens x3 | 0.404 | +0.006 [+0.000, +0.011] | yes |
| director tokens x5 | 0.385 | -0.019 [-0.023, -0.014] | no |
| cast x2 | 0.416 | +0.013 [+0.009, +0.016] | yes |
| cast x3 | 0.419 | +0.002 [-0.001, +0.006] | no |
| top 10 cast | 0.403 | -0.013 [-0.017, -0.009] | no |
| genres x2 | 0.415 | -0.001 [-0.007, +0.005] | no |
| genres x3 | 0.399 | -0.018 [-0.026, -0.010] | no |
| drop age rating | 0.406 | -0.011 [-0.013, -0.008] | no |
| drop "Movie"/"TV Show" token | 0.417 | +0.001 [-0.000, +0.002] | no |
| drop release-year token | 0.429 | +0.013 [+0.010, +0.016] | yes |
| binary counts | 0.416 | -0.013 [-0.020, -0.007] | no |
| BM25 saturation tf/(tf+1.2), no IDF | 0.426 | -0.003 [-0.008, +0.002] | no |
| year bonus off | 0.333 | -0.096 [-0.106, -0.087] | no |
| year bonus 0.1 | 0.430 | +0.000 [-0.004, +0.005] | no |
| year bonus 0.3 | 0.412 | -0.017 [-0.021, -0.014] | no |
| year bonus 0.4 | 0.393 | -0.036 [-0.041, -0.031] | no |
| year decay 5 | 0.402 | -0.027 [-0.031, -0.023] | no |
| year decay 20 | 0.433 | +0.004 [+0.000, +0.008] | yes |
| same language 0.05 | 0.439 | +0.006 [+0.004, +0.008] | yes |
| same language 0.1 | 0.438 | -0.001 [-0.002, +0.000] | no |
| Wikipedia topic vectors 0.4 | 0.481 | +0.042 [+0.036, +0.048] | yes |
| Wikipedia topic vectors 0.7 | 0.477 | -0.004 [-0.008, -0.000] | no |
| Wikipedia topic vectors 1.0 | 0.465 | -0.016 [-0.022, -0.011] | no |

Chosen: {'weights': {'description': 1, 'genres': 1, 'type': 1, 'year': 0, 'age_rating': 1, 'country': 1, 'cast': 2, 'directors': 3, 'title': 0}, 'cast_top': 3, 'saturate': None, 'emb_title': True, 'emb_w': 0.5, 'year_w': 0.2, 'year_decay': 20, 'lang_w': 0.05, 'topic_w': 0.4}

## Held-out half

"Shipped" is `Recommender.load()` (saved data/index files, default weights, similar.py scoring).

| system | nDCG@10 | 95% CI |
|---|---|---|
| old app, SVD seed 42 | 0.170 | [0.160, 0.180] |
| old app, SVD seed 7 | 0.172 | [0.163, 0.182] |
| shipped, no diversity | 0.484 | [0.469, 0.498] |
| shipped minus old app (paired) | +0.313 | [+0.300, +0.327] |

Parts of the shipped setup, held-out half (each row removes or changes one thing):

| variant | nDCG@10 | minus shipped, 95% CI |
|---|---|---|
| tuned config rebuilt in memory | 0.479 | +0.000 [+0.000, +0.000] |
| no year bonus | 0.368 | -0.111 [-0.119, -0.102] |
| no topics | 0.438 | -0.041 [-0.047, -0.034] |
| no language bonus | 0.478 | -0.001 [-0.002, +0.001] |
| counts only | 0.288 | -0.191 [-0.201, -0.181] |
| embeddings only | 0.227 | -0.252 [-0.264, -0.241] |

The earlier experiments' setup rebuilt, held-out half (their number in brackets):

| step | nDCG@10 | 95% CI | genres in top 10 |
|---|---|---|---|
| word-count cosine (0.232) | 0.225 | [0.213, 0.237] | 6.33 |
| + bge-small, weight 0.35 (0.249) | 0.276 | [0.263, 0.289] | 6.00 |
| + title words in counts (0.243) | 0.270 | [0.257, 0.285] | 6.31 |
| + year bonus (0.370) | 0.389 | [0.375, 0.403] | 6.81 |
| + year bonus + MMR diversity 0.1 (0.368) | 0.387 | [0.373, 0.402] | 7.08 |

## Is the year bonus a MovieLens cohort artefact?

Same comparison with co-likes counted only among users whose rated films span >= 20 release years (90% of users).

| half | ground truth | no bonus | with bonus | paired diff, 95% CI |
|---|---|---|---|---|
| tuning | all users | 0.372 | 0.481 | +0.110 [+0.102, +0.117] |
| tuning | wide users | 0.374 | 0.483 | +0.109 [+0.101, +0.117] |
| held-out | all users | 0.368 | 0.479 | +0.111 [+0.103, +0.119] |
| held-out | wide users | 0.370 | 0.481 | +0.111 [+0.103, +0.119] |

## Acclaim blend (`quality_w`, used by the app)

Needs data/ratings.parquet. Re-ranks the 50 most similar titles; acclaim partly measures popularity, which co-likes reward, so read the gain with that in mind.

| half | quality_w | nDCG@10 | minus 0, 95% CI |
|---|---|---|---|
| tuning | 0 | 0.488 | +0.000 [+0.000, +0.000] |
| tuning | 0.1 | 0.560 | +0.072 [+0.065, +0.078] |
| tuning | 0.2 | 0.580 | +0.092 [+0.083, +0.101] |
| tuning | 0.3 | 0.582 | +0.094 [+0.082, +0.106] |
| held-out | 0 | 0.484 | +0.000 [+0.000, +0.000] |
| held-out | 0.1 | 0.553 | +0.070 [+0.063, +0.076] |
| held-out | 0.2 | 0.568 | +0.085 [+0.075, +0.094] |
| held-out | 0.3 | 0.572 | +0.089 [+0.077, +0.101] |

## Diversity

**tuning half**

| strategy | diversity | nDCG@10 | 95% CI | minus no diversity, 95% CI | genres in top 10 | ms per call |
|---|---|---|---|---|---|---|
| none | 0.0 | 0.488 | [0.473, 0.502] | +0.000 [+0.000, +0.000] | 6.54 | 16 |
| mmr | 0.05 | 0.486 | [0.472, 0.500] | -0.002 [-0.003, -0.000] | 6.61 | 19 |
| mmr | 0.1 | 0.485 | [0.472, 0.499] | -0.003 [-0.005, -0.001] | 6.71 | 20 |
| mmr | 0.2 | 0.481 | [0.468, 0.495] | -0.007 [-0.009, -0.004] | 6.90 | 17 |
| msd | 0.05 | 0.481 | [0.466, 0.495] | -0.007 [-0.009, -0.004] | 7.01 | 17 |
| msd | 0.1 | 0.466 | [0.453, 0.479] | -0.022 [-0.025, -0.018] | 7.49 | 17 |
| msd | 0.2 | 0.436 | [0.423, 0.449] | -0.051 [-0.057, -0.046] | 8.11 | 17 |
| dpp | 0.05 | 0.484 | [0.471, 0.499] | -0.003 [-0.005, -0.002] | 6.73 | 17 |
| dpp | 0.1 | 0.481 | [0.467, 0.495] | -0.007 [-0.009, -0.004] | 6.95 | 17 |
| dpp | 0.2 | 0.464 | [0.450, 0.479] | -0.023 [-0.027, -0.019] | 7.44 | 17 |
| ssd | 0.05 | 0.487 | [0.472, 0.501] | -0.001 [-0.002, -0.000] | 6.60 | 19 |
| ssd | 0.1 | 0.486 | [0.472, 0.499] | -0.002 [-0.004, -0.001] | 6.66 | 19 |
| ssd | 0.2 | 0.482 | [0.469, 0.496] | -0.005 [-0.007, -0.003] | 6.85 | 19 |
| cover | 0.05 | 0.488 | [0.473, 0.502] | +0.001 [+0.000, +0.001] | 6.53 | 25 |
| cover | 0.1 | 0.488 | [0.474, 0.502] | +0.001 [-0.000, +0.001] | 6.53 | 25 |
| cover | 0.2 | 0.489 | [0.475, 0.503] | +0.001 [-0.000, +0.002] | 6.51 | 24 |

**held-out half**

| strategy | diversity | nDCG@10 | 95% CI | minus no diversity, 95% CI | genres in top 10 | ms per call |
|---|---|---|---|---|---|---|
| none | 0.0 | 0.484 | [0.470, 0.497] | +0.000 [+0.000, +0.000] | 6.57 | 16 |
| mmr | 0.05 | 0.482 | [0.468, 0.495] | -0.001 [-0.003, -0.000] | 6.63 | 19 |
| mmr | 0.1 | 0.480 | [0.467, 0.494] | -0.003 [-0.005, -0.002] | 6.71 | 20 |
| mmr | 0.2 | 0.476 | [0.462, 0.490] | -0.007 [-0.009, -0.005] | 6.86 | 17 |
| msd | 0.05 | 0.477 | [0.462, 0.490] | -0.007 [-0.009, -0.004] | 7.01 | 17 |
| msd | 0.1 | 0.462 | [0.449, 0.476] | -0.021 [-0.025, -0.018] | 7.47 | 17 |
| msd | 0.2 | 0.432 | [0.418, 0.444] | -0.052 [-0.057, -0.047] | 8.15 | 17 |
| dpp | 0.05 | 0.480 | [0.467, 0.494] | -0.003 [-0.005, -0.002] | 6.73 | 17 |
| dpp | 0.1 | 0.476 | [0.462, 0.489] | -0.008 [-0.010, -0.005] | 6.92 | 17 |
| dpp | 0.2 | 0.461 | [0.447, 0.474] | -0.023 [-0.027, -0.019] | 7.44 | 17 |
| ssd | 0.05 | 0.482 | [0.467, 0.496] | -0.002 [-0.003, -0.001] | 6.62 | 19 |
| ssd | 0.1 | 0.481 | [0.466, 0.495] | -0.003 [-0.004, -0.001] | 6.69 | 19 |
| ssd | 0.2 | 0.478 | [0.463, 0.491] | -0.006 [-0.008, -0.004] | 6.87 | 19 |
| cover | 0.05 | 0.483 | [0.469, 0.497] | -0.000 [-0.001, +0.000] | 6.57 | 25 |
| cover | 0.1 | 0.483 | [0.469, 0.497] | -0.000 [-0.001, +0.000] | 6.56 | 25 |
| cover | 0.2 | 0.483 | [0.470, 0.498] | -0.001 [-0.002, +0.000] | 6.54 | 24 |

Rule applied to the tuning half picks: strategy dpp, diversity 0.05.
