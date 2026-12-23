# Recommender v2: content-only changes, judged by MovieLens co-likes

Script: `research/recommender_v2.py`. Settings are picked on a tuning half of the query films and reported on the other half, for three random splits (split 0 is the one in `eval/results_recommender.md`). The PMI judge is a popularity-corrected second opinion; "coverage" is the share of judged films that appear in at least one of the query films' top 10s; "long tail" is the share of picks with under 1,000 IMDb votes. Films only, no DPP unless stated.

## 1. The judge: what popularity alone scores

6431 judged films, 1758 query films. The PMI judge (positive PMI of co-likes, >= 20 shared fans) divides popularity out.

| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |
|---|---|---|---|---|---|---|---|---|
| shipped | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | - |
| random | 0.035 | -0.354 -0.353 -0.353 | [-0.368, -0.340] | 0.039, -0.310 | 93.9% | 10.82 | 22.4% | - |
| popularity only (IMDb votes; reference, not allowed as a feature) | 0.318 | -0.077 -0.067 -0.066 | [-0.096, -0.058] | 0.161, -0.188 | 0.2% | 6.00 | 0.0% | - |
| shipped, no year bonus | 0.299 | -0.091 -0.090 -0.087 | [-0.100, -0.082] | 0.269, -0.080 | 67.3% | 6.86 | 11.3% | - |
| year bonus alone | 0.113 | -0.276 -0.273 -0.276 | [-0.290, -0.262] | 0.124, -0.225 | 80.7% | 10.54 | 18.7% | - |
| control: emb_w x year_w retuned | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | emb 0.35 year 0.2 |

## 3. Infobox cast

72% of judged films have infobox names; 6% have no platform cast.

| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |
|---|---|---|---|---|---|---|---|---|
| shipped | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | - |
| infobox cast only where the platform has none (top 10) | 0.389 | +0.000 +0.000 +0.001 | [-0.000, +0.001] | 0.350, +0.001 | 66.5% | 7.31 | 10.5% | - |
| infobox cast added to the count words | 0.389 | +0.001 +0.001 +0.000 | [-0.001, +0.002] | 0.351, +0.002 | 66.5% | 7.31 | 10.5% | top 3 |
| separate cast-overlap channel | 0.396 | +0.009 +0.007 +0.006 | [+0.006, +0.012] | 0.354, +0.005 | 66.5% | 7.44 | 10.0% | top 10 w 0.1 |

## 5. Language match

Original language is known for 82% of judged films, 90% with the country fallback.

| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |
|---|---|---|---|---|---|---|---|---|
| shipped | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | - |
| same original language (Wikidata only) | 0.410 | +0.022 +0.021 +0.023 | [+0.018, +0.026] | 0.369, +0.019 | 59.7% | 7.32 | 7.0% | w 0.1 |
| same language, filled from country | 0.406 | +0.017 +0.017 +0.019 | [+0.014, +0.021] | 0.364, +0.015 | 62.0% | 7.30 | 8.5% | w 0.1 |

Per language (all queries; the bonus uses the split-0 weight):

| language | catalogue films | judged films | query films | shipped nDCG@10 [CI] | with bonus, delta [CI] | PMI judge, shipped |
|---|---|---|---|---|---|---|
| English | 6717 | 4508 | 1647 | 0.398 [0.387, 0.408] | +0.019 [+0.017, +0.021] | 0.359 |
| unknown | 4917 | 631 | 6 | 0.246 [0.108, 0.402] | +0.000 [+0.000, +0.000] | 0.161 |
| other | 1033 | 421 | 51 | 0.312 [0.243, 0.383] | -0.021 [-0.040, -0.002] | 0.254 |
| Hindi | 934 | 411 | 19 | 0.225 [0.170, 0.278] | +0.028 [+0.005, +0.052] | 0.061 |
| Tamil | 328 | 72 | 0 | - | - | - |
| Spanish | 314 | 144 | 9 | 0.218 [0.122, 0.321] | -0.064 [-0.119, +0.001] | 0.179 |
| French | 174 | 94 | 10 | 0.108 [0.047, 0.182] | -0.004 [-0.102, +0.092] | 0.054 |
| Japanese | 132 | 75 | 10 | 0.339 [0.215, 0.469] | +0.086 [+0.013, +0.170] | 0.156 |
| Telugu | 112 | 21 | 0 | - | - | - |
| Korean | 60 | 37 | 6 | 0.106 [0.025, 0.198] | +0.149 [+0.046, +0.300] | 0.000 |
| Malayalam | 60 | 17 | 0 | - | - | - |

## 3b. Cast controls

| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |
|---|---|---|---|---|---|---|---|---|
| shipped | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | - |
| cast channel, platform names only (top 3) | 0.395 | +0.008 +0.007 +0.006 | [+0.005, +0.012] | 0.354, +0.005 | 66.5% | 7.46 | 9.9% | w 0.1 |
| cast channel, platform names only (all) | 0.398 | +0.010 +0.010 +0.009 | [+0.007, +0.014] | 0.356, +0.007 | 66.2% | 7.41 | 10.0% | w 0.2 |
| cast channel, platform + infobox (top 10) | 0.399 | +0.012 +0.010 +0.010 | [+0.008, +0.016] | 0.356, +0.007 | 66.6% | 7.49 | 9.7% | w 0.2 |
| placebo: platform + another film's infobox cast | 0.394 | +0.006 +0.005 +0.005 | [+0.003, +0.010] | 0.353, +0.003 | 66.7% | 7.46 | 10.1% | w 0.2 |
| placebo: bonus for having infobox names at all | 0.397 | +0.012 +0.007 +0.008 | [+0.009, +0.014] | 0.358, +0.009 | 60.0% | 7.35 | 6.9% | w 0.05 |

## 5b. Language controls

| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |
|---|---|---|---|---|---|---|---|---|
| shipped | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | - |
| same language, filled from country | 0.406 | +0.017 +0.017 +0.019 | [+0.014, +0.021] | 0.364, +0.015 | 62.0% | 7.30 | 8.5% | w 0.1 |
| placebo: shuffled languages | 0.384 | -0.002 -0.005 -0.004 | [-0.005, +0.001] | 0.346, -0.003 | 65.1% | 7.35 | 10.1% | w 0.02 |
| placebo: bonus for having a Wikidata language at all | 0.395 | +0.008 +0.006 +0.006 | [+0.007, +0.010] | 0.356, +0.006 | 62.3% | 7.32 | 8.0% | w 0.05 |

## 3c / 5c. Inside the films that have the metadata (fixed weights, all queries)

| change | films ranked | queries | shipped | with change | paired diff, 95% CI | PMI judge delta |
|---|---|---|---|---|---|---|
| cast channel (platform names) w 0.2 | 6431 | 1758 | 0.389 | 0.400 | +0.011 [+0.009, +0.013] | +0.008 |
| cast channel (platform names) w 0.2 | 4640 | 1648 | 0.407 | 0.417 | +0.010 [+0.007, +0.012] | +0.006 |
| same Wikidata language w 0.1 | 5251 | 1733 | 0.397 | 0.412 | +0.015 [+0.013, +0.017] | +0.014 |


> "Shipped" here is the index before plots and the language bonus (`--data` must hold that older index). Section 4 appears twice: a first run and its rerun.

## 4. Weighting: per-field normalisation, TF-IDF, BM25

| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |
|---|---|---|---|---|---|---|---|---|
| shipped | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | - |
| per-field cosines, raw counts, tuned weights | 0.412 | +0.023 +0.024 +0.025 | [+0.017, +0.030] | 0.372, +0.022 | 65.6% | 6.27 | 9.3% | description 0.15 genres 0.072 age_rating 0.06 country 0.05 cast 0.26 directors 0.096 emb 0.35 year 0.2 |
| per-field cosines, sublinear TF-IDF, tuned weights | 0.411 | +0.023 +0.020 +0.025 | [+0.017, +0.029] | 0.369, +0.020 | 65.8% | 6.11 | 9.2% | description 0.14 genres 0.072 age_rating 0.06 country 0.05 cast 0.26 directors 0.16 emb 0.35 year 0.2 |
| same, description by BM25 | 0.411 | +0.023 +0.022 +0.024 | [+0.017, +0.029] | 0.371, +0.021 | 65.8% | 6.06 | 9.4% | genres 0.072 age_rating 0.06 country 0.05 cast 0.26 directors 0.16 emb 0.56 year 0.2 |
| description TF-IDF added to the shipped score | 0.387 | -0.001 -0.001 -0.001 | [-0.002, -0.000] | 0.348, -0.001 | 66.6% | 7.34 | 10.6% | w 0.02 |
| description BM25 added to the shipped score | 0.387 | -0.001 -0.001 -0.002 | [-0.002, -0.000] | 0.348, -0.001 | 66.8% | 7.34 | 10.6% | w 0.02 |

## 2. Wikipedia plots: the missing controls

4700 of 6431 judged films have an English plot; films without keep the shipped vector. The placebo gives each film another film's plot of about the same length.

| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |
|---|---|---|---|---|---|---|---|---|
| shipped | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | - |
| embedding: plot appended | 0.423 | +0.034 +0.036 +0.036 | [+0.029, +0.039] | 0.381, +0.032 | 59.1% | 7.29 | 5.5% | - |
| embedding: shuffled plot appended (placebo) | 0.392 | +0.002 +0.003 +0.007 | [-0.004, +0.008] | 0.360, +0.010 | 58.0% | 7.85 | 5.4% | - |
| embedding: plot cut to description length, replacing it | 0.388 | -0.000 -0.000 -0.000 | [-0.005, +0.005] | 0.351, +0.001 | 66.3% | 7.45 | 10.3% | - |
| embedding: plot appended, blend retuned | 0.429 | +0.042 +0.039 +0.041 | [+0.037, +0.049] | 0.382, +0.033 | 57.1% | 6.82 | 4.5% | emb 0.5 year 0.1 |
| count channel: plot (tfidf) | 0.408 | +0.020 +0.019 +0.019 | [+0.017, +0.023] | 0.366, +0.016 | 65.3% | 7.23 | 8.5% | w 0.5 |
| count channel: plot (raw counts) | 0.392 | +0.003 +0.004 +0.003 | [+0.001, +0.004] | 0.351, +0.002 | 66.2% | 7.29 | 10.2% | w 0.1 |
| count channel: shuffled plot (tfidf) | 0.393 | +0.005 +0.005 +0.005 | [+0.002, +0.007] | 0.354, +0.005 | 65.5% | 7.43 | 9.3% | w 0.5 |
| count channel: shuffled plot (raw counts) | 0.387 | -0.001 -0.000 -0.001 | [-0.002, +0.000] | 0.349, -0.000 | 66.4% | 7.34 | 10.4% | w 0.1 |
| embedding plot + tfidf plot channel | 0.432 | +0.045 +0.042 +0.044 | [+0.039, +0.051] | 0.387, +0.038 | 58.3% | 7.18 | 4.8% | w 0.5 |

Only films with a plot as queries, candidates and ideal (fixed or split-0 settings, all queries):

| variant | nDCG@10 | minus shipped, 95% CI | PMI judge delta |
|---|---|---|---|
| shipped | 0.406 | +0.000 [+0.000, +0.000] | +0.000 |
| embedding: plot appended | 0.432 | +0.026 [+0.023, +0.030] | +0.023 |
| embedding: shuffled plot appended (placebo) | 0.398 | -0.008 [-0.012, -0.004] | -0.000 |
| embedding: plot cut to description length, replacing it | 0.405 | -0.001 [-0.004, +0.003] | +0.002 |
| count channel: plot (tfidf) | 0.423 | +0.017 [+0.015, +0.020] | +0.014 |
| embedding plot + tfidf plot channel | 0.441 | +0.035 [+0.031, +0.039] | +0.030 |

Gain by popularity of the query film (IMDb-vote terciles, all films ranked, all queries):

| variant | least popular third | middle | most popular | long tail: least / middle / most |
|---|---|---|---|---|
| shipped | 0.321 (nDCG) | 0.368 (nDCG) | 0.477 (nDCG) | 15.9% / 9.7% / 6.1% |
| embedding: plot appended | +0.033 [+0.026, +0.039] | +0.047 [+0.041, +0.053] | +0.031 [+0.025, +0.036] | 10.0% / 4.2% / 2.2% |
| embedding: shuffled plot appended (placebo) | +0.004 [-0.004, +0.011] | +0.006 [-0.002, +0.013] | +0.003 [-0.003, +0.009] | 9.9% / 4.1% / 2.3% |
| embedding: plot cut to description length, replacing it | -0.007 [-0.013, -0.001] | +0.003 [-0.004, +0.009] | -0.001 [-0.007, +0.005] | 15.7% / 9.2% / 5.9% |
| count channel: plot (tfidf) | +0.022 [+0.017, +0.027] | +0.022 [+0.017, +0.026] | +0.018 [+0.014, +0.022] | 13.4% / 7.4% / 4.5% |
| embedding plot + tfidf plot channel | +0.043 [+0.036, +0.051] | +0.059 [+0.052, +0.066] | +0.037 [+0.031, +0.044] | 9.1% / 3.4% / 1.9% |

## 4. Weighting: per-field normalisation, TF-IDF, BM25

| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |
|---|---|---|---|---|---|---|---|---|
| shipped | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | - |
| per-field cosines, raw counts, tuned weights | 0.412 | +0.024 +0.024 +0.024 | [+0.017, +0.030] | 0.372, +0.022 | 65.0% | 6.38 | 8.8% | description 0.15 genres 0.072 age_rating 0.1 country 0.05 cast 0.26 directors 0.16 emb 0.35 year 0.2 |
| per-field cosines, sublinear TF-IDF, tuned weights | 0.411 | +0.023 +0.021 +0.025 | [+0.017, +0.029] | 0.370, +0.020 | 65.6% | 6.08 | 9.1% | description 0.09 genres 0.072 age_rating 0.06 country 0.05 cast 0.26 directors 0.16 emb 0.35 year 0.2 |
| same, description by BM25 | 0.411 | +0.023 +0.022 +0.024 | [+0.017, +0.029] | 0.371, +0.021 | 65.8% | 6.06 | 9.4% | genres 0.072 age_rating 0.06 country 0.05 cast 0.26 directors 0.16 emb 0.56 year 0.2 |
| description TF-IDF added to the shipped score | 0.387 | -0.001 -0.001 -0.001 | [-0.002, -0.000] | 0.348, -0.001 | 66.6% | 7.34 | 10.6% | w 0.02 |
| description BM25 added to the shipped score | 0.387 | -0.001 -0.001 -0.002 | [-0.002, -0.000] | 0.348, -0.001 | 66.8% | 7.34 | 10.6% | w 0.02 |

## 6. Hubness

| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |
|---|---|---|---|---|---|---|---|---|
| shipped | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | - |
| CSLS | 0.389 | +0.000 +0.002 +0.000 | [-0.002, +0.003] | 0.350, +0.001 | 67.5% | 7.09 | 10.3% | beta 0.1 year 0.15 |
| mutual proximity (Gaussian) | 0.341 | -0.050 -0.045 -0.046 | [-0.060, -0.040] | 0.328, -0.021 | 70.6% | 6.97 | 10.6% | year 0.1 |

k-occurrence over all 19679 titles (times each title appears in another title's top 10; no variant dedupe or DPP):

| scoring | skewness | max | top 1% of titles take | never recommended |
|---|---|---|---|---|
| shipped | 39.77 | 2153 | 17.7% | 6.2% |
| CSLS | 24.01 | 977 | 10.9% | 3.5% |
| mutual proximity | 1.52 | 79 | 3.8% | 1.3% |

Biggest hubs now: Act 2 - Series 1 (2021) x2153; Act 2 - Series 3 (2021) x1924; ACT 2 - Series 8 (2021) x1862; Clip: ACT 2 - Series 5 (2021) x1790; ACT 2 - Series 7 (2021) x1759; Act 5 - Series 2 (2021) x1650; ACT 2 - Series 9 (2021) x1517; ACT 2 - Series 10 (2021) x1490.

## 7. Combinations

| idea | nDCG@10 test (mean of 3 splits) | delta vs shipped per split | 95% CI, split 0 | PMI judge: nDCG, delta | coverage | genres | long tail | picked (split 0) |
|---|---|---|---|---|---|---|---|---|
| shipped | 0.388 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | 0.349, +0.000 | 66.5% | 7.32 | 10.6% | - |
| A: cast channel + language | 0.418 | +0.030 +0.029 +0.030 | [+0.025, +0.035] | 0.374, +0.025 | 59.9% | 7.45 | 6.7% | counts 0.65 emb 0.35 year 0.2 cast 0.24 lang 0.08 |
| B: A + plot embedding | 0.442 | +0.052 +0.054 +0.055 | [+0.045, +0.059] | 0.395, +0.045 | 53.5% | 6.97 | 3.6% | counts 0.65 emb 0.9 year 0.2 cast 0.15 lang 0.08 |
| C: B + plot TF-IDF | 0.447 | +0.060 +0.056 +0.061 | [+0.054, +0.067] | 0.398, +0.049 | 54.4% | 7.15 | 3.8% | counts 0.65 emb 0.56 year 0.2 cast 0.15 lang 0.08 plot_tfidf 0.26 |
| C without cast channel | 0.443 | +0.055 +0.055 +0.056 | [+0.050, +0.062] | 0.397, +0.047 | 54.6% | 7.06 | 3.9% | counts 0.65 emb 0.56 year 0.2 lang 0.048 plot_tfidf 0.26 |
| C without language | 0.439 | +0.053 +0.049 +0.051 | [+0.047, +0.060] | 0.392, +0.043 | 57.8% | 7.13 | 4.6% | counts 0.65 emb 0.56 year 0.2 cast 0.15 plot_tfidf 0.26 |
| D: C with per-field cosines instead of one count cosine | 0.451 | +0.061 +0.063 +0.065 | [+0.053, +0.068] | 0.402, +0.053 | 54.7% | 6.38 | 4.0% | f_description 0.15 f_genres 0.07 f_age_rating 0.058 f_country 0.03 f_cast 0.25 f_directors 0.1 emb 0.56 year 0.2 cast 0.08 lang 0.08 plot_tfidf 0.26 |

Split 0, held-out queries: with the shipped DPP re-rank, and inside films that have plot and language.

| system | DPP nDCG@10 | delta, 95% CI | genres | long tail | inside plot+language: nDCG | delta, 95% CI |
|---|---|---|---|---|---|---|
| shipped | 0.387 | +0.000 [+0.000, +0.000] | 7.52 | 10.7% | 0.408 | +0.000 [+0.000, +0.000] |
| A: cast channel + language | 0.416 | +0.030 [+0.025, +0.034] | 7.61 | 6.8% | 0.429 | +0.021 [+0.016, +0.025] |
| B: A + plot embedding | 0.440 | +0.053 [+0.046, +0.060] | 7.15 | 3.8% | 0.446 | +0.038 [+0.031, +0.045] |
| C: B + plot TF-IDF | 0.447 | +0.060 [+0.054, +0.067] | 7.33 | 3.9% | 0.454 | +0.046 [+0.040, +0.053] |
| C without cast channel | 0.442 | +0.056 [+0.049, +0.062] | 7.24 | 4.0% | 0.451 | +0.043 [+0.037, +0.049] |
| C without language | 0.440 | +0.054 [+0.048, +0.059] | 7.32 | 4.6% | 0.450 | +0.042 [+0.036, +0.048] |
| D: C with per-field cosines instead of one count cosine | 0.447 | +0.061 [+0.053, +0.069] | 6.52 | 4.2% | 0.454 | +0.046 [+0.038, +0.054] |

