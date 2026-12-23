# Chained similarity (from chemistry)

Script: `research/chained_similarity.py`. 1758 query films, films only, before the variety and acclaim re-ranks. "w" is the weight of the chained score added to the shipped one.

| score | nDCG@10 held out | gain per split | 95% CI, split 0 | popularity-corrected gain | little-known picks | picked (split 0) |
|---|---|---|---|---|---|---|
| shipped | 0.482 | +0.000 +0.000 +0.000 | [+0.000, +0.000] | +0.000 | 4.2% |  |
| one step: mean of the k nearest (turbo) | 0.483 | +0.000 +0.001 +0.002 | [-0.001, +0.002] | +0.002 | 4.0% | k 20 w 0.1 |
| one step: best of the k nearest | 0.482 | +0.000 -0.001 +0.001 | [-0.002, +0.002] | +0.001 | 4.0% | k 3 w 0.1 |
| placebo: another film's nearest | 0.483 | +0.001 +0.001 +0.001 | [-0.001, +0.003] | +0.002 | 3.9% | k 20 w 0.1 |
| placebo: films ranked 41st and on | 0.483 | +0.001 +0.001 +0.001 | [-0.001, +0.002] | +0.002 | 3.9% | k 20 w 0.1 |
| many steps: walk on the neighbour graph | 0.483 | +0.000 +0.001 +0.003 | [-0.003, +0.003] | +0.002 | 4.1% | k 30 steps 2 restart 0.2 w 0.1 |

Turbo at {'k': 20, 'w': 0.1}, all queries:

- gain by fame of the query film, least / middle / most: +0.001 / +0.002 / +0.000
- with the app's acclaim blend, held-out half: 0.568 -> 0.573, +0.005 [+0.003, +0.007]
- most lists one film is in: 109 -> 129; films ever shown: 2312 -> 2206

Conclusion: not used. Chaining ties with its placebos (another film's neighbours, films ranked 41st and on). The +0.005 with the acclaim blend was not placebo-checked, and it comes with fewer films shown and a bigger top hub.

Source: Gardiner et al. 2009, Turbo similarity searching, https://eprints.whiterose.ac.uk/id/eprint/76260/
