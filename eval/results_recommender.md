# Recommender evaluation

Movies only: 6431 of 14781 catalogue movies found in MovieLens 32M; ranking is among those. 1758 query films, 879 for tuning, 879 held out. TV shows, and mixed movie/show rankings, are untested: MovieLens has no TV.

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

Chosen: {'weights': {'description': 1, 'genres': 1, 'type': 1, 'year': 0, 'age_rating': 1, 'country': 1, 'cast': 2, 'directors': 3, 'title': 0}, 'cast_top': 3, 'saturate': None, 'emb_title': True, 'emb_w': 0.5, 'year_w': 0.2, 'year_decay': 20}

## Held-out half

"Shipped" is `Recommender.load()` (saved data/index files, default weights, similar.py scoring).

| system | nDCG@10 | 95% CI |
|---|---|---|
| old app, SVD seed 42 | 0.171 | [0.161, 0.182] |
| old app, SVD seed 7 | 0.171 | [0.161, 0.180] |
| shipped, no diversity | 0.429 | [0.415, 0.443] |
| shipped minus old app (paired) | +0.257 | [+0.245, +0.271] |

Parts of the shipped setup, held-out half (each row removes or changes one thing):

| variant | nDCG@10 | minus shipped, 95% CI |
|---|---|---|
| tuned config rebuilt in memory | 0.435 | +0.000 [+0.000, +0.000] |
| no year bonus | 0.333 | -0.103 [-0.111, -0.094] |
| counts only | 0.288 | -0.148 [-0.158, -0.138] |
| embeddings only | 0.227 | -0.208 [-0.220, -0.197] |

The earlier experiments' setup rebuilt, held-out half (their number in brackets):

| step | nDCG@10 | 95% CI | genres in top 10 |
|---|---|---|---|
| word-count cosine (0.232) | 0.225 | [0.214, 0.238] | 6.33 |
| + bge-small, weight 0.35 (0.249) | 0.276 | [0.263, 0.288] | 6.00 |
| + title words in counts (0.243) | 0.270 | [0.257, 0.283] | 6.31 |
| + year bonus (0.370) | 0.389 | [0.374, 0.403] | 6.81 |
| + year bonus + MMR diversity 0.1 (0.368) | 0.387 | [0.373, 0.401] | 7.08 |

## Is the year bonus a MovieLens cohort artefact?

Same comparison with co-likes counted only among users whose rated films span >= 20 release years (90% of users).

| half | ground truth | no bonus | with bonus | paired diff, 95% CI |
|---|---|---|---|---|
| tuning | all users | 0.333 | 0.433 | +0.100 [+0.091, +0.109] |
| tuning | wide users | 0.335 | 0.435 | +0.100 [+0.091, +0.109] |
| held-out | all users | 0.333 | 0.435 | +0.103 [+0.094, +0.111] |
| held-out | wide users | 0.335 | 0.437 | +0.102 [+0.094, +0.111] |

## Acclaim blend (`quality_w`, used by the app)

Needs data/ratings.parquet. Re-ranks the 50 most similar titles; acclaim partly measures popularity, which co-likes reward, so read the gain with that in mind.

| half | quality_w | nDCG@10 | minus 0, 95% CI |
|---|---|---|---|
| tuning | 0 | 0.436 | +0.000 [+0.000, +0.000] |
| tuning | 0.1 | 0.508 | +0.072 [+0.066, +0.079] |
| tuning | 0.2 | 0.529 | +0.094 [+0.084, +0.103] |
| tuning | 0.3 | 0.530 | +0.095 [+0.083, +0.106] |
| held-out | 0 | 0.429 | +0.000 [+0.000, +0.000] |
| held-out | 0.1 | 0.500 | +0.071 [+0.065, +0.078] |
| held-out | 0.2 | 0.518 | +0.089 [+0.080, +0.098] |
| held-out | 0.3 | 0.521 | +0.092 [+0.080, +0.103] |

## Diversity

**tuning half**

| strategy | diversity | nDCG@10 | 95% CI | minus no diversity, 95% CI | genres in top 10 | ms per call |
|---|---|---|---|---|---|---|
| none | 0.0 | 0.436 | [0.422, 0.449] | +0.000 [+0.000, +0.000] | 7.28 | 116 |
| mmr | 0.05 | 0.433 | [0.419, 0.446] | -0.003 [-0.004, -0.001] | 7.42 | 125 |
| mmr | 0.1 | 0.429 | [0.415, 0.442] | -0.007 [-0.009, -0.005] | 7.56 | 125 |
| mmr | 0.2 | 0.419 | [0.407, 0.432] | -0.016 [-0.020, -0.013] | 7.84 | 125 |
| msd | 0.05 | 0.419 | [0.405, 0.433] | -0.017 [-0.020, -0.014] | 8.00 | 125 |
| msd | 0.1 | 0.396 | [0.383, 0.409] | -0.039 [-0.044, -0.035] | 8.53 | 126 |
| msd | 0.2 | 0.364 | [0.351, 0.376] | -0.072 [-0.078, -0.067] | 9.07 | 124 |
| dpp | 0.05 | 0.432 | [0.419, 0.446] | -0.003 [-0.005, -0.002] | 7.46 | 125 |
| dpp | 0.1 | 0.427 | [0.413, 0.440] | -0.009 [-0.011, -0.007] | 7.65 | 122 |
| dpp | 0.2 | 0.412 | [0.400, 0.426] | -0.024 [-0.027, -0.020] | 8.09 | 119 |
| ssd | 0.05 | 0.434 | [0.419, 0.448] | -0.002 [-0.003, -0.001] | 7.36 | 129 |
| ssd | 0.1 | 0.433 | [0.419, 0.447] | -0.003 [-0.004, -0.001] | 7.46 | 130 |
| ssd | 0.2 | 0.427 | [0.413, 0.440] | -0.009 [-0.011, -0.007] | 7.65 | 131 |
| cover | 0.05 | 0.436 | [0.423, 0.450] | +0.000 [-0.000, +0.001] | 7.28 | 119 |
| cover | 0.1 | 0.436 | [0.423, 0.450] | +0.001 [-0.000, +0.002] | 7.27 | 119 |
| cover | 0.2 | 0.436 | [0.422, 0.450] | +0.000 [-0.001, +0.002] | 7.27 | 121 |

**held-out half**

| strategy | diversity | nDCG@10 | 95% CI | minus no diversity, 95% CI | genres in top 10 | ms per call |
|---|---|---|---|---|---|---|
| none | 0.0 | 0.429 | [0.415, 0.442] | +0.000 [+0.000, +0.000] | 7.32 | 116 |
| mmr | 0.05 | 0.428 | [0.414, 0.441] | -0.001 [-0.003, +0.000] | 7.46 | 125 |
| mmr | 0.1 | 0.424 | [0.411, 0.438] | -0.005 [-0.007, -0.003] | 7.59 | 125 |
| mmr | 0.2 | 0.415 | [0.401, 0.428] | -0.014 [-0.017, -0.011] | 7.87 | 125 |
| msd | 0.05 | 0.414 | [0.402, 0.427] | -0.015 [-0.018, -0.012] | 8.00 | 125 |
| msd | 0.1 | 0.392 | [0.380, 0.405] | -0.037 [-0.041, -0.033] | 8.52 | 126 |
| msd | 0.2 | 0.360 | [0.348, 0.372] | -0.069 [-0.075, -0.064] | 9.06 | 124 |
| dpp | 0.05 | 0.426 | [0.413, 0.439] | -0.003 [-0.004, -0.001] | 7.49 | 125 |
| dpp | 0.1 | 0.423 | [0.409, 0.435] | -0.006 [-0.009, -0.004] | 7.70 | 122 |
| dpp | 0.2 | 0.407 | [0.394, 0.421] | -0.022 [-0.025, -0.018] | 8.12 | 119 |
| ssd | 0.05 | 0.428 | [0.414, 0.442] | -0.001 [-0.002, -0.000] | 7.41 | 129 |
| ssd | 0.1 | 0.427 | [0.415, 0.441] | -0.002 [-0.003, -0.000] | 7.48 | 130 |
| ssd | 0.2 | 0.423 | [0.409, 0.437] | -0.006 [-0.008, -0.004] | 7.69 | 131 |
| cover | 0.05 | 0.429 | [0.415, 0.443] | +0.000 [-0.000, +0.001] | 7.33 | 119 |
| cover | 0.1 | 0.430 | [0.416, 0.444] | +0.001 [-0.000, +0.002] | 7.31 | 119 |
| cover | 0.2 | 0.430 | [0.416, 0.444] | +0.001 [-0.001, +0.002] | 7.27 | 121 |

Rule applied to the tuning half picks: strategy dpp, diversity 0.05.
