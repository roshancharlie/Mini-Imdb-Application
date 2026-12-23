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


> PARTIAL (saved on low battery): plot controls (section 2), weighting (section 4) may be incomplete or missing; hubness (6), the combination and the written conclusions are not done. Coordinator context: the plot gain itself is in research/results_niches.md on feature/niches. Resume: bash <cache>/run.sh plot  and  bash <cache>/run.sh weighting hubness (cache: /c/Users/Rosha/AppData/Local/Temp/claude/s/145682944625/scratchpad/recv2; embeddings already saved there are reused).

