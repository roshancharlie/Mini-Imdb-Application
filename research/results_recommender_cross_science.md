# Recommender ideas borrowed from other sciences

Script: `research/recommender_cross_science.py`. Ground truth is MovieLens 32M co-likes; settings are picked on one
half of the query films and every number below is from the other half (bootstrap 95% CIs, paired differences).
"Effective genres" is exp(Shannon entropy) of the genre labels in the top 10. "Long-tail share" is the share of the
top 10 with fewer than 1,000 IMDb votes (films with no IMDb match count as 0 votes).

The baseline as briefed (description, genres, "Movie", cast, country) scores 0.335, not the earlier 0.370. Adding age
rating and director names reproduces counts 0.233 (earlier 0.232) and hybrid 0.248 (0.249); with the year bonus it
is 0.363 (0.370, inside its interval). That version is the baseline here. It was found by trying field
variants until counts and hybrid matched; the brief does not list those two fields, so the original recipe should be
confirmed. The old app's 0.182 was not rerun.

6431 matched films, 1758 queries (879 tune, 879 held out); 202 films without IMDb votes.

## Reproducing the earlier numbers (held-out half)

| text | counts only | hybrid 0.65/0.35 | hybrid + year bonus |
|---|---|---|---|
| as briefed | 0.195 | 0.218 | 0.335 |
| plus age rating and directors (baseline) | 0.233 | 0.248 | 0.363 |

## Against the agreed baseline

| method (settings from the tuning half) | held-out nDCG@10 [95% CI] | minus baseline [95% CI] | effective genres | long-tail share |
|---|---|---|---|---|
| **baseline** (exp. year bonus 0.2, decay 10) | 0.363 [0.349, 0.378] | +0.000 [+0.000, +0.000] | 4.94 | 10.5% |
| control: cosine hybrid retuned (emb share, year w, decay): (0.35, 0.3, 20) | 0.364 [0.349, 0.378] | +0.000 [-0.002, +0.003] | 4.87 | 10.5% |
| 1 exponential year bonus (w, scale): (0.3, 20) | 0.364 [0.349, 0.378] | +0.000 [-0.002, +0.003] | 4.87 | 10.5% |
| 1 Gaussian year bonus (w, scale): (0.15, 7) | 0.361 [0.346, 0.375] | -0.003 [-0.006, +0.001] | 4.80 | 10.4% |
| 1 Lorentzian year bonus (w, scale): (0.2, 7) | 0.362 [0.347, 0.376] | -0.002 [-0.005, +0.001] | 4.85 | 10.5% |
| 1 power law 1/(1+x) year bonus (w, scale): (0.25, 15) | 0.362 [0.347, 0.377] | -0.001 [-0.004, +0.001] | 4.82 | 10.3% |
| 2 Tanimoto instead of count cosine (emb, w, decay): (0.2, 0.2, 20) | 0.369 [0.355, 0.383] | +0.006 [+0.002, +0.010] | 4.73 | 10.3% |
| 3 diffusion, most accurate (k, lambda, steps, alpha): (30, 0, 1, 0.1) | 0.372 [0.357, 0.387] | +0.008 [+0.005, +0.012] | 4.38 | 10.1% |
| 3 frontier, +0.25 genres, diffusion: not reached | | | | |
| 3 frontier, +0.25 genres, MMR/DPP/MSD re-rank: ('dpp', 0.1) | 0.360 [0.346, 0.374] | -0.003 [-0.006, -0.001] | 5.25 | 11.1% |
| 3 frontier, +0.5 genres, diffusion: not reached | | | | |
| 3 frontier, +0.5 genres, MMR/DPP/MSD re-rank: ('msd', 0.05) | 0.354 [0.340, 0.368] | -0.010 [-0.013, -0.006] | 5.63 | 11.5% |
| 3 frontier, +1.0 genres, diffusion: not reached | | | | |
| 3 frontier, +1.0 genres, MMR/DPP/MSD re-rank: ('msd', 0.1) | 0.336 [0.323, 0.350] | -0.027 [-0.032, -0.022] | 6.26 | 12.5% |
| 4 gravity, fixed a: 0.02 | 0.381 [0.367, 0.396] | +0.018 [+0.016, +0.020] | 4.96 | 8.2% |
| 4 gravity, fixed a: 0.05 | 0.409 [0.395, 0.423] | +0.045 [+0.042, +0.049] | 4.95 | 5.7% |
| 4 gravity, fixed a: 0.1 | 0.448 [0.434, 0.462] | +0.084 [+0.080, +0.089] | 5.00 | 3.3% |
| 4 gravity, tuned a: 0.4 | 0.550 [0.539, 0.562] | +0.187 [+0.176, +0.198] | 5.72 | 0.1% |
| 4 control: popularity only (no content) | 0.312 [0.300, 0.325] | -0.051 [-0.071, -0.032] | 5.31 | 0.0% |
| 5 sibling bonus (number of clades, bonus): (800, 0.05) | 0.366 [0.351, 0.380] | +0.002 [-0.002, +0.007] | 4.53 | 10.4% |
| 6 surprise me, T = 0.25 x score spread, top-50 pool, 5 seeds | 0.360 [0.346, 0.374] | -0.003 [-0.005, -0.002] | 5.00 | 10.5% |
| 6 surprise me, T = 0.5 x score spread, top-50 pool, 5 seeds | 0.349 [0.335, 0.362] | -0.014 [-0.017, -0.012] | 5.13 | 10.7% |
| 6 surprise me, T = 1.0 x score spread, top-50 pool, 5 seeds | 0.319 [0.307, 0.331] | -0.045 [-0.049, -0.040] | 5.34 | 11.0% |
| 7 surprisal (IDF) weighted counts (emb, w, decay): (0.2, 0.25, 20) | 0.334 [0.320, 0.347] | -0.029 [-0.037, -0.021] | 6.17 | 11.9% |

## Same ideas on the shipped config (cast x2, directors x3, age rating, no year token)

| method (settings from the tuning half) | held-out nDCG@10 [95% CI] | minus baseline [95% CI] | effective genres | long-tail share |
|---|---|---|---|---|
| **baseline** (exp. year bonus 0.2, decay 10) | 0.390 [0.375, 0.404] | +0.000 [+0.000, +0.000] | 5.46 | 10.5% |
| control: cosine hybrid retuned (emb share, year w, decay): (0.35, 0.15, 10) | 0.388 [0.374, 0.403] | -0.001 [-0.004, +0.002] | 5.36 | 10.1% |
| 1 exponential year bonus (w, scale): (0.4, 30) | 0.390 [0.376, 0.405] | +0.001 [-0.001, +0.003] | 5.36 | 10.4% |
| 1 Gaussian year bonus (w, scale): (0.15, 7) | 0.393 [0.379, 0.407] | +0.003 [-0.000, +0.007] | 5.26 | 10.8% |
| 1 Lorentzian year bonus (w, scale): (0.15, 7) | 0.391 [0.377, 0.405] | +0.001 [-0.002, +0.005] | 5.25 | 10.7% |
| 1 power law 1/(1+x) year bonus (w, scale): (0.3, 20) | 0.389 [0.375, 0.403] | -0.001 [-0.003, +0.002] | 5.37 | 10.2% |
| 2 Tanimoto instead of count cosine (emb, w, decay): (0.2, 0.25, 20) | 0.367 [0.353, 0.382] | -0.022 [-0.030, -0.015] | 4.94 | 10.2% |
| 3 diffusion, most accurate (k, lambda, steps, alpha): (30, 0, 1, 0.1) | 0.398 [0.383, 0.413] | +0.009 [+0.005, +0.012] | 4.85 | 10.5% |
| 3 frontier, +0.25 genres, diffusion: not reached | | | | |
| 3 frontier, +0.25 genres, MMR/DPP/MSD re-rank: ('dpp', 0.1) | 0.382 [0.368, 0.396] | -0.007 [-0.009, -0.005] | 5.74 | 10.7% |
| 3 frontier, +0.5 genres, diffusion: not reached | | | | |
| 3 frontier, +0.5 genres, MMR/DPP/MSD re-rank: ('msd', 0.05) | 0.376 [0.363, 0.390] | -0.013 [-0.016, -0.010] | 6.06 | 10.9% |
| 3 frontier, +1.0 genres, diffusion: not reached | | | | |
| 3 frontier, +1.0 genres, MMR/DPP/MSD re-rank: ('dpp', 0.3) | 0.355 [0.342, 0.368] | -0.035 [-0.039, -0.030] | 6.52 | 11.7% |
| 4 gravity, fixed a: 0.02 | 0.410 [0.396, 0.424] | +0.021 [+0.019, +0.022] | 5.44 | 7.9% |
| 4 gravity, fixed a: 0.05 | 0.439 [0.425, 0.452] | +0.049 [+0.046, +0.053] | 5.46 | 5.0% |
| 4 gravity, fixed a: 0.1 | 0.477 [0.465, 0.490] | +0.088 [+0.083, +0.093] | 5.53 | 2.7% |
| 4 gravity, tuned a: 0.4 | 0.561 [0.549, 0.573] | +0.171 [+0.161, +0.182] | 6.34 | 0.1% |
| 4 control: popularity only (no content) | 0.312 [0.300, 0.325] | -0.077 [-0.096, -0.059] | 5.31 | 0.0% |
| 5 sibling bonus (number of clades, bonus): (800, 0.02) | 0.393 [0.379, 0.407] | +0.003 [+0.001, +0.006] | 5.36 | 10.2% |
| 6 surprise me, T = 0.25 x score spread, top-50 pool, 5 seeds | 0.384 [0.370, 0.398] | -0.006 [-0.008, -0.004] | 5.53 | 10.6% |
| 6 surprise me, T = 0.5 x score spread, top-50 pool, 5 seeds | 0.370 [0.357, 0.383] | -0.020 [-0.022, -0.017] | 5.68 | 10.7% |
| 6 surprise me, T = 1.0 x score spread, top-50 pool, 5 seeds | 0.337 [0.326, 0.349] | -0.052 [-0.057, -0.048] | 5.90 | 11.1% |
| 7 surprisal (IDF) weighted counts (emb, w, decay): (0.35, 0.25, 20) | 0.354 [0.341, 0.367] | -0.036 [-0.042, -0.029] | 6.19 | 10.7% |

## Reading

- Year-bonus shape (physics): no shape beats the exponential.
- Tanimoto (chemistry): +0.006 on the baseline, -0.022 on the shipped config; binary word sets throw away its field
  weights.
- Diffusion (physics): small accuracy gain (+0.008, +0.009) but fewer genres. No setting reached even +0.25 genres,
  so it did not improve within-list genre diversity on this content-only item graph. Zhou et al. also look at
  differences between users' lists and novelty, not measured here. The best k (30) is the edge of the grid. DPP/MMR
  buys genre diversity.
- Gravity (popularity mass): by far the largest nDCG gain (tuned a = 0.4; larger a, up to 2.0 in a side check, is
  worse on the tuning half; the script's grid was widened to 1.2 after the run that made these
  tables, and the pick stayed 0.4), but long-tail share falls from 10.5% to 0.1%. Co-likes reward popular films (they have
  more fans and pass the 5-shared-fans cutoff more often; popularity alone, with no content, scores 0.312 against
  0.248 for the content hybrid without the year bonus), so much of this is likely the metric, not better "similar
  films". Genre diversity does not suffer.
- Clade sibling bonus (phylogenetics): +0.003 at most; not worth a tree.
- Boltzmann "surprise me": a worse way to add genres than the DPP/MMR re-rank, but unlike it gives a different list
  on each click. T = 0.25 to 0.5 costs 0.003 to 0.020 nDCG; T = 1.0 costs about 0.05.
- IDF surprisal (information theory): clearly less accurate, though more genres.

## Tested / untested

Tested: all seven ideas, on the baseline and on the shipped config.

Untested: TV shows and mixed lists (MovieLens has none); combinations (for example diffusion then DPP, or a small
popularity term with diversity); real user judgement; whether surprise mode feels good or how much its list changes between clicks; latency in the app; diffusion
on a graph that includes shows. About 20 non-baseline rows per table and no multiple-testing correction, so treat gains
near 0.003 as noise. One tuning/held-out split.

## Recommendation

Add nothing to the app's default ranking. Diffusion's +0.009 costs 0.6 effective genres and a stored graph. A small
popularity term (a = 0.02 to 0.05: +0.02 to +0.05) is defensible only as a visible "prefer well-known films" control,
and may overlap the existing `quality_w`; do not ship the tuned a = 0.4. For more genre
variety raise DPP strength; if the app wants a "surprise me" button, sample at T = 0.25 to 0.5.
