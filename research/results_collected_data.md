# Which collected fields help the recommender?

Script: `research/collected_data.py`. 6431 judged films, 1758 query films, films only. Gains are paired, on held-out query films, before the variety and acclaim re-ranks.

## 1. Re-tuning the weights already in use

| score | nDCG@10 held out | gain per split | 95% CI, split 0 | popularity-corrected gain | little-known picks | picked (split 0) |
|---|---|---|---|---|---|---|
| shipped | 0.431 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | +0.000 | 5.0% | emb 0.35 year 0.2 decay 10 lang 0.1 |
| re-tuned | 0.437 | +0.008 +0.004 +0.006 | [+0.005, +0.012] | +0.004 | 4.3% | emb 0.5 year 0.15 decay 10 lang 0.05 |

Picked per split: {'emb': 0.5, 'year': 0.15, 'decay': 10, 'lang': 0.05}; {'emb': 0.5, 'year': 0.2, 'decay': 20, 'lang': 0.05}; {'emb': 0.5, 'year': 0.15, 'decay': 10, 'lang': 0.05}

## 2. One new field at a time, against the re-tuned score

The embedding and year weights are re-picked with the field, so it cannot win by covering a stale weight. Decay 10 and language 0.05 stay fixed. "Placebo" gives each title another title's field.

| score | nDCG@10 held out | gain per split | 95% CI, split 0 | popularity-corrected gain | little-known picks | picked (split 0) |
|---|---|---|---|---|---|---|
| plot words | 0.440 | +0.005 +0.002 +0.003 | [+0.002, +0.008] | +0.002 | 4.0% | emb 0.5 year 0.15 w 0.3 |
| placebo: plot words | 0.438 | +0.000 +0.002 +0.000 | [-0.001, +0.001] | +0.001 | 4.3% | emb 0.5 year 0.15 w 0.05 |
| summary words | 0.483 | +0.046 +0.044 +0.047 | [+0.040, +0.053] | +0.032 | 3.8% | emb 0.65 year 0.15 w 0.5 |
| placebo: summary words | 0.437 | +0.000 +0.001 -0.000 | [-0.001, +0.002] | +0.000 | 4.4% | emb 0.5 year 0.15 w 0.1 |
| topic categories | 0.466 | +0.029 +0.026 +0.033 | [+0.023, +0.035] | +0.020 | 4.4% | emb 0.5 year 0.15 w 0.2 |
| placebo: topic categories | 0.437 | -0.001 +0.000 -0.000 | [-0.002, +0.000] | +0.000 | 4.3% | emb 0.5 year 0.15 w 0.05 |
| all categories | 0.454 | +0.015 +0.015 +0.019 | [+0.010, +0.021] | +0.011 | 4.6% | emb 0.5 year 0.15 w 0.2 |
| placebo: all categories | 0.437 | -0.000 +0.001 -0.000 | [-0.001, +0.000] | +0.001 | 4.3% | emb 0.5 year 0.15 w 0.05 |
| Wikidata subjects | 0.439 | +0.001 +0.002 +0.002 | [-0.001, +0.003] | +0.002 | 4.3% | emb 0.5 year 0.15 w 0.05 |
| Wikidata story locations | 0.431 | -0.006 -0.005 -0.006 | [-0.009, -0.002] | -0.004 | 4.2% | emb 0.5 year 0.15 w 0.05 |
| composer and cinematographer | 0.440 | +0.002 +0.003 +0.002 | [+0.000, +0.004] | +0.003 | 4.2% | emb 0.5 year 0.15 w 0.05 |
| studio | 0.442 | +0.005 +0.006 +0.004 | [+0.003, +0.007] | +0.004 | 4.2% | emb 0.5 year 0.15 w 0.05 |
| whole-name cast overlap | 0.441 | +0.005 +0.003 +0.004 | [+0.003, +0.007] | +0.003 | 4.3% | emb 0.5 year 0.15 w 0.1 |

Share of judged films with the field: plot words 73%, summary words 80%, topic categories 79%, all categories 80%, Wikidata subjects 14%, Wikidata story locations 38%, composer and cinematographer 55%, studio 46%.

## 3. The article intro, checked and combined

Against the re-tuned score. "No fame sentences" drops every sentence about money, awards or reviews.

| score | nDCG@10 held out | gain per split | 95% CI, split 0 | popularity-corrected gain | little-known picks | picked (split 0) |
|---|---|---|---|---|---|---|
| intro | 0.486 | +0.049 +0.046 +0.051 | [+0.040, +0.057] | +0.033 | 3.9% | emb 0.65 year 0.2 w 1.0 |
| intro, no fame sentences | 0.449 | +0.012 +0.012 +0.011 | [+0.006, +0.018] | +0.007 | 4.3% | emb 0.5 year 0.2 w 0.5 |
| first intro paragraph | 0.446 | +0.010 +0.007 +0.008 | [+0.006, +0.014] | +0.004 | 4.4% | emb 0.5 year 0.15 w 0.3 |
| intro without fame + topics | 0.473 | +0.036 +0.031 +0.039 | [+0.028, +0.044] | +0.023 | 4.5% | emb 0.5 year 0.2 w 0.5 w2 0.3 |
| intro without fame + plot words | 0.451 | +0.015 +0.012 +0.014 | [+0.010, +0.021] | +0.009 | 4.1% | emb 0.5 year 0.2 w 0.5 w2 0.2 |

Only films that have an intro (5138 ranked, 1735 queries; fixed weight 0.7): 0.440 -> 0.448, +0.008 [+0.003, +0.012].
Gain by fame of the query film (IMDb-vote thirds): least +0.004, middle +0.001, most +0.020.

## 4. Topic categories, checked

"Strict" also drops registry, studio, 3D/IMAX and housekeeping categories (`topics` in scripts/build_index.py).

| score | nDCG@10 held out | gain per split | 95% CI, split 0 | popularity-corrected gain | little-known picks | picked (split 0) |
|---|---|---|---|---|---|---|
| topics as in section 2 | 0.466 | +0.029 +0.025 +0.033 | [+0.023, +0.035] | +0.019 | 4.4% | emb 0.5 year 0.15 w 0.2 |
| strict topics | 0.461 | +0.023 +0.021 +0.028 | [+0.017, +0.028] | +0.015 | 4.5% | emb 0.5 year 0.2 w 0.2 |
| placebo: strict topics | 0.435 | -0.003 -0.003 -0.002 | [-0.005, -0.001] | -0.002 | 4.5% | emb 0.5 year 0.15 w 0.1 |

With the split-0 weights, all queries:

- topics as in section 2: only films that have it (5086 ranked, 1735 queries) +0.030 [+0.025, +0.034]; by fame of the query film, least / middle / most: +0.021 / +0.030 / +0.038
- strict topics: only films that have it (5057 ranked, 1734 queries) +0.025 [+0.021, +0.029]; by fame of the query film, least / middle / most: +0.018 / +0.025 / +0.033
- placebo: strict topics: only films that have it (5057 ranked, 1734 queries) -0.003 [-0.004, -0.001]; by fame of the query film, least / middle / most: -0.003 / -0.003 / -0.002

## 5. BGE vectors of the new text

| score | nDCG@10 held out | gain per split | 95% CI, split 0 | popularity-corrected gain | little-known picks | picked (split 0) |
|---|---|---|---|---|---|---|
| topic words (section 4) | 0.461 | +0.023 +0.021 +0.028 | [+0.017, +0.028] | +0.015 | 4.5% | emb 0.5 year 0.2 w 0.2 |
| BGE topics | 0.482 | +0.046 +0.041 +0.047 | [+0.038, +0.054] | +0.036 | 4.2% | emb 0.5 year 0.2 w 0.7 |
| topic words + BGE topics | 0.484 | +0.047 +0.043 +0.051 | [+0.041, +0.054] | +0.035 | 4.3% | emb 0.5 year 0.2 w 0.1 w2 0.4 |
| BGE intro without fame | 0.474 | +0.038 +0.034 +0.036 | [+0.032, +0.044] | +0.027 | 3.5% | emb 0.35 year 0.2 w 0.7 |
| topic words + BGE intro without fame | 0.484 | +0.045 +0.043 +0.051 | [+0.039, +0.052] | +0.033 | 3.9% | emb 0.5 year 0.2 w 0.2 w2 0.4 |

## 6. BGE topics, checked

The placebo gives each film the topics of another film with about as many topics.

| score | nDCG@10 held out | gain per split | 95% CI, split 0 | popularity-corrected gain | little-known picks | picked (split 0) |
|---|---|---|---|---|---|---|
| BGE topics | 0.482 | +0.046 +0.041 +0.047 | [+0.038, +0.054] | +0.036 | 4.2% | emb 0.5 year 0.2 w 0.7 |
| placebo: same number of topics | 0.442 | +0.004 +0.003 +0.006 | [+0.001, +0.008] | +0.003 | 3.9% | emb 0.5 year 0.15 w 0.2 |

With weight 0.7, all queries:

- BGE topics: only films that have topics +0.047 [+0.041, +0.052]; by fame of the query film, least / middle / most: +0.036 / +0.055 / +0.049
- placebo: same number of topics: only films that have topics -0.067 [-0.073, -0.061]; by fame of the query film, least / middle / most: -0.062 / -0.072 / -0.057
