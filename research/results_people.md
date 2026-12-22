# Cast and director experiments

Scripts: `research/people_*.py`. MovieLens 32M is research-only and was used locally; only aggregates appear here.

## Collaboration graph (`people_graph.py`)

6431 films, 879 tune / 879 held-out queries, 71529 people

| method (settings from the tuning half) | held-out nDCG@10 [95% CI] | minus baseline [95% CI] | effective genres | long-tail share |
|---|---|---|---|---|
| **shipped score** (no diversity re-rank) | 0.389 [0.375, 0.404] | +0.000 [+0.000, +0.000] | 5.46 | 10.6% |
| shared people, Adamic-Adar discount, w: 0.05 | 0.395 [0.381, 0.408] | +0.005 [+0.002, +0.008] | 5.56 | 9.8% |
|   control: shared people, Adamic-Adar discount, people shuffled, w: 0 | 0.389 [0.375, 0.404] | +0.000 [+0.000, +0.000] | 5.46 | 10.6% |
| shared people, Adamic-Adar discount alone (no content), w: 1 | 0.237 [0.225, 0.249] | -0.152 [-0.165, -0.140] | 7.19 | 12.3% |
| shares a frequent collaborator (2 hops), w: 0.05 | 0.396 [0.382, 0.410] | +0.007 [+0.004, +0.009] | 5.48 | 10.0% |
|   control: shares a frequent collaborator (2 hops), people shuffled, w: 0 | 0.389 [0.375, 0.404] | +0.000 [+0.000, +0.000] | 5.46 | 10.6% |
| shares a frequent collaborator (2 hops) alone (no content), w: 1 | 0.185 [0.174, 0.197] | -0.204 [-0.218, -0.191] | 7.05 | 16.5% |
| personalised PageRank, restart 0.3, w: 0.05 | 0.393 [0.379, 0.407] | +0.004 [+0.001, +0.006] | 5.52 | 10.0% |
|   control: personalised PageRank, restart 0.3, people shuffled, w: 0 | 0.389 [0.375, 0.404] | +0.000 [+0.000, +0.000] | 5.46 | 10.6% |
| personalised PageRank, restart 0.3 alone (no content), w: 1 | 0.225 [0.213, 0.237] | -0.165 [-0.178, -0.152] | 7.21 | 9.2% |
| personalised PageRank, restart 0.6, w: 0.05 | 0.393 [0.379, 0.407] | +0.003 [+0.001, +0.006] | 5.51 | 10.0% |
|   control: personalised PageRank, restart 0.6, people shuffled, w: 0 | 0.389 [0.375, 0.404] | +0.000 [+0.000, +0.000] | 5.46 | 10.6% |
| personalised PageRank, restart 0.6 alone (no content), w: 1 | 0.230 [0.218, 0.242] | -0.160 [-0.173, -0.147] | 7.16 | 8.9% |

Held-out nDCG@10 minus shipped score, by industry of the query film

| industry | queries | shared people, Adamic-Adar discount | shares a frequent collaborator (2 hops) | personalised PageRank, restart 0.3 | personalised PageRank, restart 0.6 |
|---|---|---|---|---|---|
| Hollywood | 772 | +0.003 [+0.000, +0.006] | +0.006 [+0.003, +0.008] | +0.002 [-0.001, +0.005] | +0.002 [-0.001, +0.005] |
| Other language | 29 | +0.015 [+0.001, +0.036] | +0.013 [-0.005, +0.039] | +0.016 [+0.003, +0.037] | +0.016 [+0.002, +0.037] |
| British | 27 | +0.033 [+0.007, +0.060] | +0.016 [+0.002, +0.031] | +0.021 [-0.000, +0.042] | +0.020 [+0.000, +0.041] |
| Other English | 18 | -0.002 [-0.014, +0.011] | +0.002 [-0.004, +0.010] | -0.003 [-0.013, +0.007] | -0.002 [-0.013, +0.008] |
| Bollywood | 13 | +0.024 [-0.003, +0.050] | +0.017 [-0.005, +0.041] | +0.012 [-0.007, +0.032] | +0.011 [-0.011, +0.033] |
| unmatched | 12 | +0.030 [+0.005, +0.071] | +0.022 [+0.000, +0.050] | +0.027 [+0.003, +0.067] | +0.027 [+0.003, +0.067] |
| Unknown | 5 | -0.000 [-0.023, +0.021] | -0.001 [-0.026, +0.023] | -0.005 [-0.025, +0.011] | -0.005 [-0.025, +0.012] |
| Korean | 3 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.041 [+0.000, +0.124] | +0.025 [+0.000, +0.076] |

Reading: each graph feature adds +0.003 to +0.007 on top of a score that already counts top-3 cast and directors. The degree-preserving shuffle gets weight 0, so the gain comes from who worked with whom. Without content features the graph is much worse than the shipped score. Industry rows have few queries (Bollywood 13, Korean 3): do not read them as per-industry evidence.
