# Recommender evaluation

Movies only: 6431 of 14781 catalogue movies found in MovieLens 32M; ranking is among those. 1758 query films, 879 for tuning, 879 held out. TV shows, and mixed movie/show rankings, are untested: MovieLens has no TV.

## Tuning half

Start: emb weight 0.35, year bonus 0.2, decay 10, old tag fields -> nDCG@10 0.351

| change tried (on top of everything kept above it) | nDCG@10 | paired diff, 95% CI | kept |
|---|---|---|---|
| title words in count tags | 0.350 | -0.001 [-0.005, +0.003] | no |
| embedding text without the title | 0.342 | -0.009 [-0.012, -0.005] | no |
| embedding weight 0 (counts only) | 0.329 | -0.021 [-0.026, -0.016] | no |
| embedding weight 0.2 | 0.344 | -0.007 [-0.010, -0.004] | no |
| embedding weight 0.5 | 0.349 | -0.001 [-0.004, +0.002] | no |
| director tokens | 0.356 | +0.005 [+0.003, +0.008] | yes |
| director tokens x3 | 0.365 | +0.009 [+0.004, +0.015] | yes |
| director tokens x5 | 0.341 | -0.024 [-0.029, -0.020] | no |
| cast x2 | 0.377 | +0.012 [+0.008, +0.016] | yes |
| cast x3 | 0.381 | +0.003 [-0.001, +0.008] | no |
| top 10 cast | 0.358 | -0.020 [-0.024, -0.016] | no |
| genres x2 | 0.367 | -0.010 [-0.016, -0.004] | no |
| genres x3 | 0.351 | -0.027 [-0.035, -0.018] | no |
| drop age rating | 0.360 | -0.017 [-0.020, -0.014] | no |
| drop "Movie"/"TV Show" token | 0.378 | +0.000 [-0.001, +0.002] | no |
| drop release-year token | 0.388 | +0.011 [+0.008, +0.014] | yes |
| binary counts | 0.368 | -0.020 [-0.027, -0.013] | no |
| BM25 saturation tf/(tf+1.2), no IDF | 0.380 | -0.008 [-0.014, -0.002] | no |
| year bonus off | 0.298 | -0.090 [-0.099, -0.081] | no |
| year bonus 0.1 | 0.381 | -0.007 [-0.012, -0.003] | no |
| year bonus 0.3 | 0.377 | -0.011 [-0.015, -0.008] | no |
| year bonus 0.4 | 0.361 | -0.027 [-0.033, -0.022] | no |
| year decay 5 | 0.369 | -0.019 [-0.023, -0.015] | no |
| year decay 20 | 0.387 | -0.001 [-0.005, +0.003] | no |

Chosen: {'weights': {'description': 1, 'genres': 1, 'type': 1, 'year': 0, 'age_rating': 1, 'country': 1, 'cast': 2, 'directors': 3, 'title': 0}, 'cast_top': 3, 'saturate': None, 'emb_title': True, 'emb_w': 0.35, 'year_w': 0.2, 'year_decay': 10}

## Held-out half

"Shipped" is `Recommender.load()` (saved data/index files, default weights, similar.py scoring).

| system | nDCG@10 | 95% CI |
|---|---|---|
| old app, SVD seed 42 | 0.171 | [0.161, 0.182] |
| old app, SVD seed 7 | 0.171 | [0.161, 0.180] |
| shipped, no diversity | 0.389 | [0.375, 0.404] |
| shipped minus old app (paired) | +0.218 | [+0.205, +0.232] |

Parts of the shipped setup, held-out half (each row removes or changes one thing):

| variant | nDCG@10 | minus shipped, 95% CI |
|---|---|---|
| tuned config rebuilt in memory | 0.389 | +0.000 [+0.000, +0.000] |
| no year bonus | 0.299 | -0.091 [-0.100, -0.082] |
| counts only | 0.288 | -0.102 [-0.112, -0.092] |
| embeddings only | 0.175 | -0.215 [-0.227, -0.202] |

The earlier experiments' setup rebuilt, held-out half (their number in brackets):

| step | nDCG@10 | 95% CI | genres in top 10 |
|---|---|---|---|
| word-count cosine (0.232) | 0.225 | [0.214, 0.238] | 6.33 |
| + bge-small, weight 0.35 (0.249) | 0.243 | [0.231, 0.256] | 6.14 |
| + title words in counts (0.243) | 0.236 | [0.224, 0.250] | 6.46 |
| + year bonus (0.370) | 0.357 | [0.342, 0.372] | 6.78 |
| + year bonus + MMR diversity 0.1 (0.368) | 0.356 | [0.341, 0.370] | 7.04 |

## Is the year bonus a MovieLens cohort artefact?

Same comparison with co-likes counted only among users whose rated films span >= 20 release years (90% of users).

| half | ground truth | no bonus | with bonus | paired diff, 95% CI |
|---|---|---|---|---|
| tuning | all users | 0.298 | 0.388 | +0.090 [+0.080, +0.099] |
| tuning | wide users | 0.300 | 0.389 | +0.090 [+0.080, +0.098] |
| held-out | all users | 0.299 | 0.389 | +0.091 [+0.082, +0.101] |
| held-out | wide users | 0.300 | 0.391 | +0.090 [+0.081, +0.099] |

## Acclaim blend (`quality_w`, used by the app)

Needs data/ratings.parquet. Re-ranks the 50 most similar titles; acclaim partly measures popularity, which co-likes reward, so read the gain with that in mind.

| half | quality_w | nDCG@10 | minus 0, 95% CI |
|---|---|---|---|
| tuning | 0 | 0.388 | +0.000 [+0.000, +0.000] |
| tuning | 0.1 | 0.451 | +0.063 [+0.057, +0.069] |
| tuning | 0.2 | 0.476 | +0.087 [+0.079, +0.096] |
| tuning | 0.3 | 0.481 | +0.092 [+0.082, +0.103] |
| held-out | 0 | 0.389 | +0.000 [+0.000, +0.000] |
| held-out | 0.1 | 0.452 | +0.062 [+0.057, +0.068] |
| held-out | 0.2 | 0.472 | +0.083 [+0.075, +0.091] |
| held-out | 0.3 | 0.477 | +0.088 [+0.077, +0.098] |

## Diversity

**tuning half**

| strategy | diversity | nDCG@10 | 95% CI | minus no diversity, 95% CI | genres in top 10 | ms per call |
|---|---|---|---|---|---|---|
| none | 0.0 | 0.388 | [0.374, 0.402] | +0.000 [+0.000, +0.000] | 7.27 | 11 |
| mmr | 0.05 | 0.385 | [0.371, 0.399] | -0.003 [-0.005, -0.002] | 7.41 | 12 |
| mmr | 0.1 | 0.383 | [0.368, 0.397] | -0.006 [-0.008, -0.004] | 7.58 | 11 |
| mmr | 0.2 | 0.373 | [0.360, 0.388] | -0.015 [-0.018, -0.012] | 7.92 | 11 |
| msd | 0.05 | 0.375 | [0.360, 0.389] | -0.013 [-0.016, -0.010] | 8.09 | 11 |
| msd | 0.1 | 0.358 | [0.344, 0.371] | -0.030 [-0.035, -0.026] | 8.73 | 11 |
| msd | 0.2 | 0.330 | [0.318, 0.343] | -0.058 [-0.064, -0.052] | 9.32 | 11 |
| dpp | 0.05 | 0.385 | [0.370, 0.399] | -0.003 [-0.005, -0.002] | 7.45 | 11 |
| dpp | 0.1 | 0.381 | [0.368, 0.395] | -0.007 [-0.009, -0.005] | 7.70 | 11 |
| dpp | 0.2 | 0.371 | [0.359, 0.385] | -0.017 [-0.020, -0.013] | 8.18 | 11 |
| ssd | 0.05 | 0.387 | [0.372, 0.401] | -0.001 [-0.002, -0.000] | 7.36 | 12 |
| ssd | 0.1 | 0.385 | [0.371, 0.399] | -0.003 [-0.005, -0.002] | 7.45 | 12 |
| ssd | 0.2 | 0.381 | [0.367, 0.396] | -0.007 [-0.009, -0.005] | 7.69 | 12 |
| cover | 0.05 | 0.389 | [0.375, 0.404] | +0.001 [+0.000, +0.001] | 7.25 | 11 |
| cover | 0.1 | 0.388 | [0.373, 0.403] | +0.000 [-0.001, +0.001] | 7.25 | 11 |
| cover | 0.2 | 0.387 | [0.372, 0.402] | -0.001 [-0.002, +0.001] | 7.23 | 11 |

**held-out half**

| strategy | diversity | nDCG@10 | 95% CI | minus no diversity, 95% CI | genres in top 10 | ms per call |
|---|---|---|---|---|---|---|
| none | 0.0 | 0.389 | [0.375, 0.404] | +0.000 [+0.000, +0.000] | 7.37 | 11 |
| mmr | 0.05 | 0.387 | [0.373, 0.402] | -0.002 [-0.004, -0.001] | 7.47 | 12 |
| mmr | 0.1 | 0.384 | [0.370, 0.398] | -0.006 [-0.008, -0.004] | 7.62 | 11 |
| mmr | 0.2 | 0.375 | [0.361, 0.389] | -0.014 [-0.017, -0.011] | 7.99 | 11 |
| msd | 0.05 | 0.376 | [0.363, 0.389] | -0.013 [-0.016, -0.010] | 8.07 | 11 |
| msd | 0.1 | 0.359 | [0.346, 0.373] | -0.031 [-0.035, -0.026] | 8.73 | 11 |
| msd | 0.2 | 0.330 | [0.318, 0.342] | -0.060 [-0.066, -0.054] | 9.29 | 11 |
| dpp | 0.05 | 0.387 | [0.372, 0.401] | -0.003 [-0.004, -0.001] | 7.52 | 11 |
| dpp | 0.1 | 0.382 | [0.368, 0.396] | -0.007 [-0.010, -0.005] | 7.73 | 11 |
| dpp | 0.2 | 0.373 | [0.359, 0.386] | -0.017 [-0.020, -0.013] | 8.16 | 11 |
| ssd | 0.05 | 0.388 | [0.373, 0.403] | -0.001 [-0.002, -0.000] | 7.42 | 12 |
| ssd | 0.1 | 0.387 | [0.373, 0.401] | -0.003 [-0.004, -0.001] | 7.51 | 12 |
| ssd | 0.2 | 0.382 | [0.369, 0.397] | -0.007 [-0.009, -0.005] | 7.73 | 12 |
| cover | 0.05 | 0.389 | [0.374, 0.404] | -0.000 [-0.001, +0.000] | 7.36 | 11 |
| cover | 0.1 | 0.389 | [0.374, 0.404] | -0.000 [-0.001, +0.000] | 7.35 | 11 |
| cover | 0.2 | 0.389 | [0.375, 0.403] | -0.001 [-0.002, +0.001] | 7.32 | 11 |

Rule applied to the tuning half picks: strategy dpp, diversity 0.05.
