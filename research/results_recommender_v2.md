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

