# Niches

A niche is a small content-only group of titles that are relevant together. Built by `scripts/build_niches.py`
into `data/niches.parquet` (gitignored: rebuild or copy it; `load_niches()` returns None without it).

## Method

1. Similarity between titles: the shipped hybrid (word counts 0.65, bge-small 0.35), picked on the tuning half.
2. Mutual 20-nearest-neighbour graph; an edge also needs a cosine above the 20th percentile of all top-k cosines.
3. 10 Louvain runs (resolution 4); edges whose ends share a community in at least 6 runs are kept; connected
   components are the niches, split on their subgraph above 60 titles; groups under 5 get `niche_id = -1`.
4. Second pass: an unassigned title joins a niche if at least 3 of its 10 nearest neighbours vote for it with a
   Wilson lower bound (z = 1.645) of 0.4 or more among the labelled ones, and the niche has room.
5. `family_id`: niches merged only if each is among the other's 3 nearest (bge centroid) and they are linked in
   the graph; a family holds at most 200 titles.
6. Names: industry or language (at least 60% of known values), main genre, top class-based TF-IDF terms.

## Recommendation effect

`research/niches_eval.py`. Ground truth is MovieLens 32M co-likes; build and settings are picked on the tuning
half of the query films, numbers are the held-out half, CIs are paired bootstrap. Movies only: TV is untested.

6431 films, 879 tuning and 879 held-out queries. Baselines on the held-out half: no diversity 0.389, as the app ships it (DPP 0.05) 0.387.

### Build choice (tuning half, app pipeline + same-niche bonus)

Baseline without niches: 0.3849.

| space | k | niches | unassigned | best bonus | nDCG@10 | minus baseline |
|---|---|---|---|---|---|---|
| bge | 10 | 1493 | 26.7% | 0.02 | 0.3857 | +0.0008 |
| bge | 20 | 1631 | 15.4% | 0.02 | 0.3864 | +0.0014 |
| lang | 10 | 1447 | 24.4% | 0.05 | 0.3863 | +0.0014 |
| lang | 20 | 1555 | 20.1% | 0.05 | 0.3866 | +0.0017 |
| hybrid | 10 | 997 | 35.7% | 0.02 | 0.3870 | +0.0020 |
| hybrid | 20 | 1464 | 25.8% | 0.02 | 0.3875 | +0.0025 |

Chosen: space=hybrid, k=20.

### (a) same-niche signal, held-out half

| method | nDCG@10 | diff, 95% CI | genres in top 10 | diff | long tail | diff | lists changed |
|---|---|---|---|---|---|---|---|
| no diversity (reference) | 0.389 | +0.000 [+0.000, +0.000] | 7.37 | +0.00 [+0.00, +0.00] | 10.6% | +0.0% [+0.0%, +0.0%] |  |
| no diversity + niche bonus 0.02 | 0.391 | +0.002 [+0.000, +0.004] | 7.36 | -0.01 [-0.04, +0.02] | 10.5% | -0.1% [-0.3%, +0.0%] |  |
| app baseline (DPP) | 0.387 | +0.000 [+0.000, +0.000] | 7.52 | +0.00 [+0.00, +0.00] | 10.7% | +0.0% [+0.0%, +0.0%] |  |
| DPP + niche bonus 0.02 | 0.389 | +0.002 [+0.001, +0.004] | 7.50 | -0.02 [-0.05, +0.01] | 10.6% | -0.1% [-0.2%, +0.1%] | 52% |
| DPP + family bonus 0.02 | 0.390 | +0.003 [+0.001, +0.005] | 7.50 | -0.02 [-0.05, +0.01] | 10.6% | -0.1% [-0.2%, +0.1%] | 54% |

### (b) at most N per niche in the top 10, against the app baseline

| method | nDCG@10 | diff, 95% CI | genres in top 10 | diff | long tail | diff | lists changed |
|---|---|---|---|---|---|---|---|
| DPP + cap 1 | 0.360 | -0.027 [-0.032, -0.022] | 7.72 | +0.20 [+0.14, +0.26] | 11.8% | +1.1% [+0.8%, +1.5%] | 59% |
| DPP + cap 2 | 0.375 | -0.011 [-0.014, -0.008] | 7.59 | +0.07 [+0.04, +0.11] | 11.2% | +0.5% [+0.3%, +0.7%] | 26% |
| DPP + cap 3 | 0.382 | -0.004 [-0.006, -0.003] | 7.54 | +0.03 [-0.00, +0.05] | 10.9% | +0.2% [+0.1%, +0.4%] | 14% |
| DPP + cap 5 | 0.386 | -0.001 [-0.001, -0.000] | 7.53 | +0.01 [-0.01, +0.03] | 10.7% | +0.1% [-0.0%, +0.2%] | 4% |
| control: dpp 0.1, no niches | 0.382 | -0.004 [-0.006, -0.003] | 7.73 | +0.21 [+0.16, +0.26] | 10.8% | +0.1% [-0.2%, +0.4%] | 94% |
| control: dpp 0.2, no niches | 0.373 | -0.014 [-0.017, -0.011] | 8.16 | +0.64 [+0.57, +0.72] | 11.1% | +0.4% [+0.0%, +0.9%] | 100% |
| control: msd 0.05, no niches | 0.376 | -0.010 [-0.013, -0.008] | 8.07 | +0.55 [+0.48, +0.63] | 11.0% | +0.3% [-0.1%, +0.7%] | 100% |

### (c) explore slot (slot 10), against the app baseline

| method | nDCG@10 | diff, 95% CI | genres in top 10 | diff | long tail | diff | lists changed |
|---|---|---|---|---|---|---|---|
| best title from a niche not shown | 0.386 | -0.001 [-0.002, +0.000] | 7.56 | +0.04 [+0.01, +0.07] | 10.6% | -0.0% [-0.2%, +0.1%] | 29% |
| control: best title adding a genre | 0.383 | -0.003 [-0.005, -0.002] | 8.29 | +0.77 [+0.73, +0.81] | 10.7% | +0.0% [-0.2%, +0.2%] | 68% |
| control: random title from the rest of the pool | 0.382 | -0.004 [-0.006, -0.003] | 7.61 | +0.09 [+0.04, +0.14] | 10.9% | +0.2% [-0.1%, +0.5%] | 97% |

### How often a cap would bind in the app (1,000 random titles, shows included)

| N | lists with more than N from one niche |
|---|---|
| 1 | 67% |
| 2 | 34% |
| 3 | 21% |
| 5 | 9% |

### Chosen build

1464 niches in 1187 families; unassigned 25.8% (movies 21.3%, shows 39.6%). Sizes: min 5, median 8, 90th percentile 15, max 60.

| size | niches |
|---|---|
| 5-9 | 964 |
| 10-19 | 417 |
| 20-39 | 51 |
| 40-60 | 32 |

### Diagnostics against weak labels (all titles, -1 left out)

| labels | level | titles | B3 precision | B3 recall | F | AMI |
|---|---|---|---|---|---|---|
| Wikidata subjects (most common per title) | niche (F0.5) | 1498 | 0.511 | 0.468 | 0.502 | 0.113 |
| Wikidata subjects (most common per title) | family (F2) | 1498 | 0.449 | 0.472 | 0.467 | 0.119 |
| Wikidata subjects (most common per title) | niche, shuffled (F0.5) | 1498 | 0.589 | 0.438 | 0.551 | 0.002 |
| catalogue genres (rarest per title) | niche (F0.5) | 14460 | 0.526 | 0.028 | 0.115 | 0.298 |
| catalogue genres (rarest per title) | family (F2) | 14460 | 0.497 | 0.042 | 0.051 | 0.322 |
| catalogue genres (rarest per title) | niche, shuffled (F0.5) | 14460 | 0.142 | 0.005 | 0.022 | -0.001 |

The subjects B-cubed numbers mean little: only 1,498 niched titles have a subject, so most niches hold one labelled
title and even shuffled labels score high. Read AMI there (0.113 against 0.002 shuffled). Genres are part of the
similarity, so the genre rows are partly circular. Wikidata here has no franchise column, and F for the family
level is recall-weighted and low against a label as broad as genre.

## Verdicts

| use | verdict | why |
|---|---|---|
| (a) same-niche signal | do not ship yet: hook kept (`niche_bonus`), not wired into the app | +0.002 [+0.001, +0.004] over the app baseline, genres and long tail unchanged, but a near-identical rebuild gave +0.001 [-0.002, +0.004] with a different tuned bonus (see the stability warning below). |
| (b) cap per niche | do not ship | every N lowers nDCG. Cap 3 costs 0.004 for +0.03 genres; DPP 0.1 costs the same for +0.21 genres. |
| (c) niche explore slot | do not ship | +0.04 genres for -0.001 (CI includes 0). A plain "add a new genre" slot gets +0.77 genres for -0.003. |

## Example niches

| niche_id | size | name | 5 members |
|---|---|---|---|
| 32 | 37 | Bollywood family: bheem, save | Antariksha Ke Rakhwale (2018); Bal Ganesh (2019); Bheemayan (2018); Chhota Bheem (2021); Chhota Bheem & Ganesh (2009) |
| 161 | 14 | Bollywood romance: khan, saif, ali | Ae Dil Hai Mushkil (2016); All The Men In My Life (2021); Bachna Ae Haseeno (2008); Dilwale Dulhania Le Jayenge (1995); Fanaa (2006) |
| 114 | 16 | Bollywood drama: kapoor, bachchan, amitabh | 102 Not Out (2018); Agneepath (1990); Anaganaga Oka Nenu (2021); Bunty Aur Babli (2005); Chandni (1989) |
| 60 | 24 | Tamil action & adventure: tries, big, officer | 2.0 (Telugu) (2018); Action (2019); Batla House (2019); Dheena (2001); Kaala (Malayalam) (2018) |
| 63 | 23 | British comedy: monty, python, troupe | Absolutely Anything (2017); Beavis and Butt-head Do America (1996); Eric ldle's What About Dick? (2012); Monty Python Best Bits (mostly) (2014); Monty Python Conquers America (2008) |
| 64 | 23 | British crime: london, detectives, secrets | Broadchurch (2017); Collateral (2018); Criminal: France (2019); Criminal: Germany (2019); Criminal: Spain (2019) |
| 259 | 12 | British action & adventure: heist, criminal, prison | American Heist (2014); Cool Money (2005); I'd Give My Life (1936); London Heist (2017); Rise of the Footsoldier: The Heist (2020) |
| 141 | 15 | British documentary: nature, creatures, capture | Africa (2013); Blue Planet II (2017); Frozen Planet (2011); Life Story (2014); Life in Color with David Attenborough (2021) |
| 7 | 56 | British documentary: royal | A Century of the Queen Mother: 100 Years in 100 minutes (2000); A Woman Named Jackie (1991); Amelia: A Tale of Two Sisters (2017); Being the Queen (2020); Burton and Taylor (2013) |
| 181 | 14 | British crime: crimes, convicted, murder | Click for Murder (2017); Encounters with Evil (2016); Harold Shipman - Driven to Kill (2014); I AM A KILLER (2020); I AM A KILLER: RELEASED (2020) |
| 41 | 33 | western: gene, autry, tries | Apache Country (1952); Barbed Wire (1952); Beyond The Purple Hills (1950); Cow Town (1950); Gene Autry And The Mounties (1951) |
| 126 | 16 | Japanese science fiction: gamera, monster, gyaos | BLACKFOX: Age of the Ninja (2019); Gamera 2: Attack of the Legion (1996); Gamera 3: Revenge of Iris (1993); Gamera the Brave (2006); Gamera vs. Barugon (1966) |
| 20 | 44 | Korean romance | 12 Years Promise (2014); 28 Moons (2016); A Korean Odyssey (2017); Beating Again (2015); Because This Is My First Life (2017) |
| 2 | 59 | kids: pinkfong, shark, baby | Baby Shark & More Kids Songs (Little Treehouse) (2019); Baby Shark Brooklyn (2021); Baby Shark and Many More Nursery Rhymes - Little Baby Bum (2019); Baby Shark's Day at School (2021); Bubble Guppies (2015) |
| 21 | 46 | fitness: workout, schedule, weekly | 15-Minute Arms & Core 8.0 Workout (with weights) (2019); 15-Minute Balance & Burn 5.0 Workout (2017); 15-Minute Balance & Burn 9.0 Workout (with weights) (2020); 15-Minute Cardio Burn 5.0 Workout (2017); 15-Minute Cardio Burst 4.0 Workout (2017) |

Spot check: the themed niches (Chhota Bheem, Monty Python, Gene Autry, Gamera, nature documentaries, British true
crime, stand-up, fitness) hold together. Weak spots: several 40-60 title niches named only "drama" or "action &
adventure" are loose; cast and director words can group by people rather than theme; the Prime Video data has
placeholder rows ("ACT 2 - TITLE 6") that form niches of their own; some names are off (industry comes from the
first known language or country). The six builds differ by under 0.002 on the tuning half, so the choice of
`hybrid` over `lang` is close to noise.

## Zero-mean and All-but-the-Top

Mu & Viswanath, "All-but-the-Top: Simple and Effective Postprocessing for Word Representations", ICLR 2018
(arXiv 1702.01417). Own implementation: `research/niches_abtt.py`.

Length of the mean of the unit embeddings: 0.701

| embedding | tune nDCG@10 | held-out nDCG@10 | minus raw, 95% CI | embedding + year only, held-out | minus raw, 95% CI |
|---|---|---|---|---|---|
| raw (shipped) | 0.3882 | 0.389 | +0.0000 [+0.0000, +0.0000] | 0.277 | +0.0000 [+0.0000, +0.0000] |
| zero-mean only | 0.3867 | 0.390 | +0.0006 [-0.0038, +0.0050] | 0.276 | -0.0013 [-0.0066, +0.0036] |
| zero-mean, remove 1 PC | 0.3845 | 0.387 | -0.0029 [-0.0073, +0.0015] | 0.267 | -0.0102 [-0.0159, -0.0050] |
| zero-mean, remove 2 PC | 0.3783 | 0.381 | -0.0080 [-0.0126, -0.0033] | 0.255 | -0.0219 [-0.0280, -0.0162] |
| zero-mean, remove 3 PC | 0.3736 | 0.378 | -0.0114 [-0.0161, -0.0069] | 0.250 | -0.0267 [-0.0333, -0.0208] |
| zero-mean, remove 5 PC | 0.3675 | 0.373 | -0.0162 [-0.0210, -0.0114] | 0.240 | -0.0367 [-0.0435, -0.0304] |

| niches built from | niches | unassigned | median size | at 60 | subjects B3 P / R / F0.5 | AMI | genres B3 P / R / F0.5 | AMI | best bonus (tune) | with that bonus, held-out nDCG@10 minus app baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| raw (shipped) | 1498 | 24.9% | 8 | 4 | 0.503 / 0.468 / 0.495 | 0.107 | 0.525 / 0.027 / 0.113 | 0.296 | 0.05 | +0.0011 [-0.0021, +0.0043] |
| zero-mean only | 1501 | 17.8% | 9 | 0 | 0.513 / 0.480 / 0.506 | 0.128 | 0.530 / 0.025 / 0.106 | 0.308 | 0.05 | +0.0018 [-0.0013, +0.0049] |
| zero-mean, remove 1 PC | 1519 | 17.2% | 9 | 2 | 0.523 / 0.483 / 0.515 | 0.142 | 0.521 / 0.024 / 0.101 | 0.304 | 0.05 | +0.0012 [-0.0019, +0.0043] |
| zero-mean, remove 2 PC | 1529 | 17.2% | 9 | 1 | 0.518 / 0.473 / 0.509 | 0.121 | 0.507 / 0.025 / 0.103 | 0.294 | 0.05 | +0.0029 [+0.0001, +0.0059] |
| zero-mean, remove 3 PC | 1511 | 18.3% | 8 | 2 | 0.518 / 0.488 / 0.511 | 0.118 | 0.504 / 0.026 / 0.108 | 0.293 | 0.05 | +0.0034 [+0.0005, +0.0064] |
| zero-mean, remove 5 PC | 1521 | 17.8% | 9 | 0 | 0.517 / 0.479 / 0.509 | 0.132 | 0.494 / 0.025 / 0.104 | 0.286 | 0.02 | +0.0026 [+0.0009, +0.0042] |

- Recommendations: mean-centring alone changes nothing (+0.0006, CI spans 0); every removed component lowers
  held-out nDCG@10. The tuning half also prefers the raw embeddings. So no `data/index/abtt.npz` is saved.
- Niches: centring alone cuts the unassigned share from 24.9% to 17.8% and raises subject AMI from 0.107 to 0.128
  (one build each, no interval). Removing components adds little beyond that. The nDCG effect of its niche bonus
  is not distinguishable from 0, so the shipped build stays on raw embeddings. Worth revisiting if coverage matters.
- Stability warning: the "raw" row rebuilds the shipped niches from the same vectors re-normalised in memory. It
  gives 1498 niches (not 1464) and a same-niche bonus of +0.0011 [-0.0021, +0.0043] (not +0.002). Niche membership
  moves with float noise; that row also tuned to a larger bonus (0.05, not 0.02), so its smaller gain and wider
  interval reflect both. The gain in (a) is at the edge of what this data can show. Do not pick D from the
  last column: that would be selecting on the held-out half.

## Spherical k-means as the alternative

`research/niches_kmeans.py`: scikit-learn `MiniBatchKMeans` on unit vectors, and a small version of the E-means
updates (EMA centroids on a cosine-annealed step, dead centroids revived by splitting the busiest) from Bessa et
al., arXiv 2611.09501 (own code; faiss not installed). Vectors: text embedding plus language/country one-hot.
k = titles / 40.

| method | fit s (20k) | clusters | unassigned | median / max size | subjects B3 P / R / F0.5 | AMI | genres F0.5 | best bonus (tune) | tune nDCG@10 | held-out nDCG@10 | minus app baseline, 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| graph + consensus (shipped build) | 78 | 1464 | 25.8% | 8 / 60 | 0.511 / 0.468 / 0.502 | 0.113 | 0.115 | 0.02 | 0.3875 | 0.389 | +0.0024 [+0.0007, +0.0041] |
| MiniBatchKMeans, k=491, seed 0 | 3 | 491 | 0.0% | 30 / 171 | 0.211 / 0.474 / 0.237 | 0.119 | 0.147 | 0.02 | 0.3882 | 0.392 | +0.0058 [+0.0034, +0.0083] |
| MiniBatchKMeans, k=491, seed 1 | 2 | 491 | 0.0% | 28 / 177 | 0.195 / 0.480 / 0.222 | 0.126 | 0.151 | 0.02 | 0.3879 | 0.389 | +0.0029 [+0.0007, +0.0052] |
| MiniBatchKMeans, k=491, seed 2 | 4 | 491 | 0.0% | 30 / 181 | 0.204 / 0.473 / 0.230 | 0.114 | 0.147 | 0.02 | 0.3868 | 0.391 | +0.0042 [+0.0019, +0.0067] |
| EMA + revival, k=491, seed 0 | 23 | 491 | 0.0% | 21 / 151 | 0.180 / 0.481 / 0.206 | 0.123 | 0.167 | 0.02 | 0.3886 | 0.390 | +0.0037 [+0.0012, +0.0061] |
| EMA + revival, k=491, seed 1 | 24 | 491 | 0.0% | 25 / 144 | 0.184 / 0.480 / 0.210 | 0.131 | 0.167 | 0.02 | 0.3892 | 0.392 | +0.0053 [+0.0026, +0.0079] |
| EMA + revival, k=491, seed 2 | 29 | 491 | 0.0% | 19 / 166 | 0.182 / 0.486 / 0.208 | 0.139 | 0.170 | 0.02 | 0.3878 | 0.391 | +0.0046 [+0.0020, +0.0071] |

### Fit time at 100,000

- MiniBatchKMeans, k=2500: 45 s (measured)
- EMA + revival, k=2500: 71 s (measured)
- graph + consensus: kNN 19 s of 78 s at 19,679; projected to 100,000: 486 s kNN (quadratic) plus at least 303 s for Louvain, split and second pass = about 13 min

- As a ranking signal k-means groups scored at least as high as the graph niches: +0.003 to +0.006 over three seeds
  (both variants) against +0.002. There is no paired interval between the two, and the closest seed (+0.0029) is
  about equal. On the tuning half, which should choose, the best is EMA seed 1 (0.3892); every k-means run but one
  (seed 2, 0.3868) is above the graph's 0.3875.
- On the chance-adjusted and genre measures k-means is level or better: subject AMI 0.114-0.139 against 0.113,
  genre F0.5 0.147-0.170 against 0.115. (Its low subject B-cubed precision says little, as noted above.)
- It does not replace `niches.parquet` as built: every title is forced into a group (no -1) and groups reach
  144-181 titles, over the 60 cap. Size-capped k-means with an "unassigned" cutoff is untested and is the obvious
  next candidate, for the (a) signal too and especially at 100k.
- Scale: k-means fits 100k in about a minute. The exact-kNN graph is roughly 6-13 minutes (two runs on a noisy
  machine: one timed 2,000 query rows against 100k, one scaled the 20k kNN time quadratically). Timings use
  jittered copies of the 20k vectors and exclude embedding the new titles.

## Wikipedia plot in the embedded text

`research/niches_plot.py`, with English plots from the wiki scraper's snapshot of 2026-12-22 (CC BY-SA, not
committed; coverage was still growing). Titles with a plot are embedded as "title. genres. description plot",
cut at bge-small's 512 tokens.

English plots: 8933 of 19679 titles, 73% of the evaluated films.

| films ranked | queries | description only | with plot | paired diff, 95% CI | long tail: only -> plot |
|---|---|---|---|---|---|
| all evaluated films (6431) | 879 | 0.389 | 0.424 | +0.0341 [+0.0293, +0.0388] | 10.6% -> 5.5% |
| only films with a plot (4700) | 847 | 0.406 | 0.430 | +0.0242 [+0.0195, +0.0290] | 6.2% -> 3.8% |

| embedding | tune nDCG@10 | held-out nDCG@10 | minus raw, 95% CI | embedding + year only, held-out | minus raw, 95% CI |
|---|---|---|---|---|---|
| description only (shipped) | 0.3882 | 0.389 | +0.0000 [+0.0000, +0.0000] | 0.277 | +0.0000 [+0.0000, +0.0000] |
| description + plot | 0.4277 | 0.424 | +0.0341 [+0.0294, +0.0391] | 0.343 | +0.0663 [+0.0570, +0.0748] |

| niches built from | niches | unassigned | median size | at 60 | subjects B3 P / R / F0.5 | AMI | genres B3 P / R / F0.5 | AMI | best bonus (tune) | with that bonus, held-out nDCG@10 minus app baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| description only (shipped) | 1498 | 24.9% | 8 | 4 | 0.503 / 0.468 / 0.495 | 0.107 | 0.525 / 0.027 / 0.113 | 0.296 | 0.05 | +0.0011 [-0.0021, +0.0043] |
| description + plot | 1458 | 26.8% | 8 | 5 | 0.487 / 0.469 / 0.483 | 0.118 | 0.520 / 0.026 / 0.107 | 0.293 | 0.05 | +0.0052 [+0.0019, +0.0086] |

- **This is the largest gain found here, and it is a recommender change rather than a niche one:** +0.034 held-out
  nDCG@10 on the shipped blend, with the tuning half agreeing (0.388 to 0.428).
- Part of it is a popularity shortcut: titles with a plot are better known. Ranking only among films that all have
  one, the gain is still +0.024, and the long-tail share of the lists still falls.
- Not yet checked: a shuffled-plot control, plot length, TV shows, other embedding weights, and whether plot and
  popularity still overlap inside the restricted set. Verify independently before changing `data/index`.
- With plot vectors the niches look about the same on weak labels; their same-niche bonus is +0.005.

## Tested

- Graph niches on bge, bge + language/country, and the shipped hybrid, k = 10 and 20.
- Same-niche and same-family bonus, caps of 1, 2, 3 and 5, an explore slot, each with non-niche controls.
- Mean-centring and All-but-the-Top (D = 1, 2, 3, 5); MiniBatchKMeans and EMA k-means (3 seeds); plots.

## Not tested

- TV shows and mixed lists (MovieLens has only films).
- Stability of the graph niches across Louvain seed sets and data changes (known to move, not measured).
- People-overlap edges in the graph (research-people reports +0.007 as a ranking signal, not as niches).
- k-means seeding the graph, size-capped k-means, other sizes of k, thresholds, resolution or consensus share.
- The 100k catalogue itself: timings are projections, and the exact kNN may need batching tuned for memory there.
- The name quality beyond a spot check.
