# Recommendation techniques side by side

Task: given a user's liked films (rated 4+), rank the liked films we hid from them among every matched film. Not the README's task (film-to-film co-likes), so the scores are not comparable. MovieLens is research-only: pass its folder, never copy it into the repo.

Settings are picked on a validation part, then the technique is refitted and scored once on the test part. Three random seeds; intervals are over users and are not corrected for the number of techniques.

## MovieLens small

383 users with 8+ liked catalogue films, 1,560 films, 11,487 likes. 49% of users gave all of them within one day.

### Every technique

| technique | family | recall@10 | films ever shown | long tail | nDCG@10 | per seed | minus content, mean of liked (shipped score), 95% CI | settings (seed 0) |
|---|---|---|---|---|---|---|---|---|
| EASE shrunk to content | hybrid | 0.352 | 15% | 1% | 0.296 | 0.286 0.296 0.307 | +0.223 [+0.202, +0.242] | lam 300, k 20, c 0.03 |
| weighted blend: content + best collaborative | hybrid | 0.351 | 15% | 1% | 0.288 | 0.273 0.287 0.305 | +0.215 [+0.195, +0.234] | content 0.3, with RP3beta random walk |
| rank fusion: content + item-kNN + ALS + EASE | hybrid | 0.346 | 14% | 0% | 0.287 | 0.278 0.288 0.297 | +0.214 [+0.196, +0.230] |  |
| EASE | linear | 0.342 | 11% | 0% | 0.287 | 0.280 0.290 0.290 | +0.213 [+0.191, +0.232] | lam 100 |
| implicit ALS | factors | 0.344 | 13% | 0% | 0.285 | 0.280 0.282 0.293 | +0.211 [+0.190, +0.232] | f 32, alpha 10, reg 30 |
| RP3beta random walk | graph | 0.328 | 8% | 0% | 0.266 | 0.268 0.261 0.268 | +0.192 [+0.170, +0.213] | k 300, beta 0 |
| LightGCN | neural | 0.329 | 17% | 2% | 0.263 | 0.264 0.260 0.265 | +0.189 [+0.169, +0.209] | layers 2, steps 150, reg 0.001 |
| user-kNN | neighbours | 0.315 | 6% | 0% | 0.259 | 0.241 0.260 0.275 | +0.185 [+0.163, +0.206] | k 50 |
| PureSVD | factors | 0.306 | 8% | 0% | 0.257 | 0.251 0.261 0.259 | +0.183 [+0.163, +0.203] | f 8 |
| item-kNN | neighbours | 0.306 | 8% | 0% | 0.256 | 0.250 0.253 0.264 | +0.182 [+0.162, +0.203] | k 300, shrink 10 |
| BPR | factors | 0.259 | 21% | 2% | 0.207 | 0.197 0.208 0.216 | +0.133 [+0.115, +0.154] | layers 0, steps 150, reg 0.001 |
| Mult-VAE | neural | 0.235 | 5% | 0% | 0.202 | 0.192 0.198 0.216 | +0.128 [+0.108, +0.149] | epochs 40, beta 0.1 |
| popularity | baseline | 0.210 | 2% | 0% | 0.174 | 0.159 0.172 0.192 | +0.100 [+0.082, +0.121] |  |
| content, closest liked film | content | 0.119 | 28% | 44% | 0.104 | 0.094 0.105 0.112 | +0.030 [+0.017, +0.043] |  |
| content, k nearest neighbours | content | 0.118 | 47% | 50% | 0.097 | 0.091 0.089 0.111 | +0.023 [+0.012, +0.034] | k 5 |
| content, mean of liked (shipped score) | content | 0.096 | 27% | 61% | 0.074 | 0.063 0.074 0.084 | +0.000 [+0.000, +0.000] | sim content |
| content, no year bonus | content | 0.073 | 23% | 61% | 0.059 | 0.054 0.060 0.064 | -0.014 [-0.023, -0.007] | sim no_year |
| content, embeddings only | content | 0.016 | 17% | 78% | 0.011 | 0.008 0.013 0.010 | -0.063 [-0.073, -0.054] | sim emb |
| random | baseline | 0.008 | 92% | 81% | 0.006 | 0.004 0.006 0.007 | -0.068 [-0.078, -0.058] |  |

### New films nobody has rated yet

| technique | nDCG@10 | per seed | minus content, mean of liked (shipped score), 95% CI | settings (seed 0) |
|---|---|---|---|---|
| content + IMDb votes | 0.403 | 0.467 0.352 0.391 | +0.224 [+0.205, +0.244] | w 3 |
| IMDb votes only | 0.338 | 0.431 0.333 0.251 | +0.157 [+0.130, +0.187] |  |
| content mapped to collaborative factors | 0.324 | 0.380 0.315 0.276 | +0.141 [+0.124, +0.158] | lam 1 |
| content, k nearest neighbours | 0.225 | 0.209 0.207 0.259 | +0.045 [+0.032, +0.058] | k 50 |
| EASE shrunk to content | 0.186 | 0.176 0.184 0.198 | +0.004 [-0.010, +0.018] | lam 1000, k 100, c 0.03 |
| content, mean of liked (shipped score) | 0.178 | 0.194 0.130 0.211 | +0.000 [+0.000, +0.000] |  |
| random | 0.028 | 0.031 0.027 0.025 | -0.153 [-0.169, -0.137] |  |

### Predicting each user's latest likes (one time split; seeds only break ties)

| technique | nDCG@10 | per seed | minus EASE, 95% CI | settings (seed 0) |
|---|---|---|---|---|
| EASE, recency weighted | 0.137 | 0.136 0.136 0.139 | +0.005 [-0.004, +0.014] | lam 100, half 10 |
| EASE | 0.132 | 0.130 0.132 0.134 | +0.000 [+0.000, +0.000] | lam 100 |
| Markov chain | 0.123 | 0.123 0.122 0.124 | -0.009 [-0.025, +0.008] | k 300, half 10 |
| popularity | 0.078 | 0.078 0.078 0.078 | -0.054 [-0.070, -0.039] |  |
| content, k nearest neighbours | 0.058 | 0.059 0.058 0.059 | -0.074 [-0.092, -0.054] | k 5 |
| content, recency weighted | 0.054 | 0.059 0.044 0.059 | -0.078 [-0.099, -0.056] | k 20, half 3 |

### Re-ranking for variety (400 users per seed, top 50 pool)

| method | strength | nDCG@10 | effective genres | distance from the user's genre mix |
|---|---|---|---|---|
| none | 0 | 0.296 | 6.99 | 0.832 |
| mmr | 0.1 | 0.296 | 7.02 | 0.824 |
| mmr | 0.3 | 0.296 | 7.14 | 0.803 |
| mmr | 0.5 | 0.294 | 7.25 | 0.783 |
| dpp | 0.1 | 0.296 | 7.04 | 0.820 |
| dpp | 0.3 | 0.297 | 7.18 | 0.798 |
| dpp | 0.5 | 0.296 | 7.31 | 0.778 |
| ssd | 0.1 | 0.296 | 7.01 | 0.827 |
| ssd | 0.3 | 0.296 | 7.07 | 0.815 |
| ssd | 0.5 | 0.297 | 7.18 | 0.799 |
| xquad | 0.1 | 0.297 | 7.01 | 0.819 |
| xquad | 0.3 | 0.297 | 7.07 | 0.788 |
| xquad | 0.5 | 0.297 | 7.16 | 0.740 |
| calibrated | 0.1 | 0.299 | 7.12 | 0.758 |
| calibrated | 0.3 | 0.290 | 7.40 | 0.625 |
| calibrated | 0.5 | 0.271 | 7.59 | 0.498 |

## MovieLens 1m

3,991 users with 8+ liked catalogue films, 481 films, 108,074 likes. 57% of users gave all of them within one day.

### Every technique

| technique | family | recall@10 | films ever shown | long tail | nDCG@10 | per seed | minus content, mean of liked (shipped score), 95% CI | settings (seed 0) |
|---|---|---|---|---|---|---|---|---|
| EASE shrunk to content | hybrid | 0.408 | 47% | 7% | 0.340 | 0.340 0.339 0.341 | +0.250 [+0.245, +0.256] | lam 300, k 20, c 0.03 |
| EASE | linear | 0.403 | 43% | 6% | 0.338 | 0.339 0.336 0.338 | +0.248 [+0.241, +0.254] | lam 300 |
| weighted blend: content + best collaborative | hybrid | 0.398 | 56% | 12% | 0.332 | 0.340 0.329 0.328 | +0.242 [+0.237, +0.248] | content 0.1, with EASE |
| LightGCN | neural | 0.391 | 61% | 12% | 0.328 | 0.325 0.330 0.327 | +0.238 [+0.232, +0.243] | layers 2, steps 150, reg 0.001 |
| Mult-VAE | neural | 0.385 | 59% | 8% | 0.322 | 0.321 0.327 0.319 | +0.232 [+0.226, +0.238] | epochs 40, beta 0.3 |
| RP3beta random walk | graph | 0.384 | 69% | 6% | 0.319 | 0.321 0.321 0.316 | +0.229 [+0.223, +0.235] | k 300, beta 0.6 |
| implicit ALS | factors | 0.380 | 39% | 9% | 0.308 | 0.311 0.309 0.305 | +0.218 [+0.212, +0.224] | f 32, alpha 2, reg 30 |
| user-kNN | neighbours | 0.366 | 31% | 2% | 0.305 | 0.304 0.309 0.304 | +0.215 [+0.209, +0.222] | k 200 |
| rank fusion: content + item-kNN + ALS + EASE | hybrid | 0.384 | 49% | 11% | 0.305 | 0.305 0.303 0.306 | +0.215 [+0.209, +0.220] |  |
| item-kNN | neighbours | 0.359 | 47% | 4% | 0.302 | 0.304 0.301 0.301 | +0.212 [+0.206, +0.218] | k 100, shrink 10 |
| PureSVD | factors | 0.318 | 21% | 2% | 0.269 | 0.269 0.272 0.265 | +0.179 [+0.172, +0.185] | f 4 |
| BPR | factors | 0.308 | 77% | 21% | 0.247 | 0.250 0.250 0.242 | +0.157 [+0.152, +0.163] | layers 0, steps 150, reg 0.001 |
| popularity | baseline | 0.244 | 10% | 0% | 0.203 | 0.205 0.201 0.202 | +0.113 [+0.107, +0.119] |  |
| content, closest liked film | content | 0.122 | 70% | 64% | 0.105 | 0.104 0.103 0.108 | +0.015 [+0.012, +0.019] |  |
| content, k nearest neighbours | content | 0.127 | 97% | 67% | 0.101 | 0.104 0.102 0.096 | +0.011 [+0.007, +0.014] | k 5 |
| content, no year bonus | content | 0.114 | 61% | 69% | 0.093 | 0.094 0.092 0.093 | +0.003 [+0.000, +0.005] | sim no_year |
| content, mean of liked (shipped score) | content | 0.111 | 72% | 71% | 0.090 | 0.089 0.090 0.090 | +0.000 [+0.000, +0.000] | sim content |
| content, embeddings only | content | 0.053 | 56% | 90% | 0.038 | 0.038 0.039 0.035 | -0.052 [-0.057, -0.048] | sim emb |
| random | baseline | 0.024 | 100% | 83% | 0.017 | 0.017 0.018 0.017 | -0.073 [-0.076, -0.069] |  |

### New films nobody has rated yet

| technique | nDCG@10 | per seed | minus content, mean of liked (shipped score), 95% CI | settings (seed 0) |
|---|---|---|---|---|
| content + IMDb votes | 0.440 | 0.387 0.446 0.486 | +0.231 [+0.224, +0.237] | w 3 |
| content mapped to collaborative factors | 0.393 | 0.373 0.413 0.392 | +0.183 [+0.178, +0.189] | lam 1 |
| IMDb votes only | 0.377 | 0.316 0.361 0.454 | +0.168 [+0.159, +0.176] |  |
| content, k nearest neighbours | 0.300 | 0.274 0.312 0.315 | +0.091 [+0.087, +0.096] | k 50 |
| EASE shrunk to content | 0.210 | 0.201 0.218 0.212 | +0.002 [-0.004, +0.007] | lam 1000, k 100, c 0.03 |
| content, mean of liked (shipped score) | 0.208 | 0.241 0.255 0.128 | +0.000 [+0.000, +0.000] |  |
| random | 0.089 | 0.087 0.092 0.089 | -0.119 [-0.124, -0.114] |  |

### Predicting each user's latest likes (one time split; seeds only break ties)

| technique | nDCG@10 | per seed | minus EASE, 95% CI | settings (seed 0) |
|---|---|---|---|---|
| EASE, recency weighted | 0.196 | 0.197 0.196 0.196 | +0.037 [+0.031, +0.042] | lam 300, half 3 |
| Markov chain | 0.190 | 0.191 0.190 0.190 | +0.031 [+0.025, +0.036] | k 300, half 3 |
| EASE | 0.160 | 0.161 0.159 0.160 | +0.000 [+0.000, +0.000] | lam 1000 |
| popularity | 0.116 | 0.116 0.116 0.116 | -0.044 [-0.049, -0.038] |  |
| content, recency weighted | 0.077 | 0.077 0.076 0.076 | -0.083 [-0.090, -0.075] | k 100, half 3 |
| content, k nearest neighbours | 0.066 | 0.066 0.066 0.066 | -0.094 [-0.101, -0.087] | k 5 |

### Re-ranking for variety (400 users per seed, top 50 pool)

| method | strength | nDCG@10 | effective genres | distance from the user's genre mix |
|---|---|---|---|---|
| none | 0 | 0.328 | 7.09 | 0.747 |
| mmr | 0.1 | 0.326 | 7.11 | 0.746 |
| mmr | 0.3 | 0.326 | 7.15 | 0.738 |
| mmr | 0.5 | 0.324 | 7.23 | 0.728 |
| dpp | 0.1 | 0.327 | 7.12 | 0.746 |
| dpp | 0.3 | 0.326 | 7.18 | 0.736 |
| dpp | 0.5 | 0.325 | 7.29 | 0.721 |
| ssd | 0.1 | 0.327 | 7.10 | 0.746 |
| ssd | 0.3 | 0.327 | 7.14 | 0.743 |
| ssd | 0.5 | 0.326 | 7.18 | 0.735 |
| xquad | 0.1 | 0.327 | 7.11 | 0.738 |
| xquad | 0.3 | 0.327 | 7.14 | 0.717 |
| xquad | 0.5 | 0.327 | 7.20 | 0.685 |
| calibrated | 0.1 | 0.328 | 7.17 | 0.698 |
| calibrated | 0.3 | 0.315 | 7.38 | 0.588 |
| calibrated | 0.5 | 0.291 | 7.55 | 0.472 |

## What each technique would show

Made-up viewers, trained on MovieLens small.

**Space and robots** (likes The Matrix, Star Trek, WALL-E, Inception)

| technique | top 5 |
|---|---|
| popularity | Pulp Fiction · Schindler's List · American Beauty · The Lord of the Rings: The Return of the King · Toy Story |
| content, k nearest neighbours | The Matrix Reloaded · The Matrix Revolutions · Finding Nemo · Jupiter Ascending · Finding Dory |
| item-kNN | The Lord of the Rings: The Return of the King · The Lord of the Rings: The Two Towers · Inglourious Basterds · The Departed · Up |
| implicit ALS | The Lord of the Rings: The Return of the King · The Lord of the Rings: The Two Towers · Up · Inglourious Basterds · Shutter Island |
| EASE | Up · The Lord of the Rings: The Return of the King · Inglourious Basterds · Pulp Fiction · District 9 |
| LightGCN | The Lord of the Rings: The Return of the King · Inglourious Basterds · Pulp Fiction · The Lord of the Rings: The Two Towers · Django Unchained |
| EASE shrunk to content | The Lord of the Rings: The Return of the King · Up · Pulp Fiction · Inglourious Basterds · The Lord of the Rings: The Two Towers |

**Family animation** (likes Toy Story, Finding Nemo, Kung Fu Panda, Moana, Zootopia)

| technique | top 5 |
|---|---|
| popularity | Pulp Fiction · The Matrix · Schindler's List · American Beauty · The Lord of the Rings: The Return of the King |
| content, k nearest neighbours | Finding Dory · Ice Age: The Great Egg-Scapade · Piper · Toy Story 2 · Kung Fu Panda 2 |
| item-kNN | Monsters, Inc. · The Incredibles · Pirates of the Caribbean: The Curse of the Black Pearl · WALL-E · The Matrix |
| implicit ALS | The Incredibles · Monsters, Inc. · Up · WALL-E · Ratatouille |
| EASE | Monsters, Inc. · Pirates of the Caribbean: The Curse of the Black Pearl · The Incredibles · Inside Out · Big Hero 6 |
| LightGCN | Up · WALL-E · The Matrix · Inception · The Lord of the Rings: The Return of the King |
| EASE shrunk to content | Monsters, Inc. · The Incredibles · Pirates of the Caribbean: The Curse of the Black Pearl · Toy Story 2 · WALL-E |

**Crime** (likes Pulp Fiction, GoodFellas, The Departed)

| technique | top 5 |
|---|---|
| popularity | The Matrix · Schindler's List · American Beauty · The Lord of the Rings: The Return of the King · Toy Story |
| content, k nearest neighbours | Gangs of New York · Paris Is Burning · Shutter Island · Raging Bull · Jackie Brown |
| item-kNN | American History X · The Matrix · American Beauty · Kill Bill: Vol. 1 · Schindler's List |
| implicit ALS | American Beauty · American History X · Schindler's List · The Matrix · Inception |
| EASE | American History X · American Beauty · The Matrix · Schindler's List · Inception |
| LightGCN | The Matrix · American History X · Inception · American Beauty · The Lord of the Rings: The Return of the King |
| EASE shrunk to content | American History X · Schindler's List · The Matrix · American Beauty · Inception |

Data: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4: 19. https://doi.org/10.1145/2827872
