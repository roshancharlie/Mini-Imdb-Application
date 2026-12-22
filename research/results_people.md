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

## Cross-industry co-likes (`people_colikes.py`)

Control: a film of B's industry, within 5 years, within 1.5x as many fans, sharing as many genres with A as B does, with nobody in common with A.

198126 users, 1729 films with >= 50 fans and a known industry

| pairs (A -> B share a person) | pairs | people | P(like B given like A): shared vs control | lift ratio (geometric) | 95% CI | pairs beating control |
|---|---|---|---|---|---|---|
| same industry (reference) | 7760 | 2309 | 8.4% vs 7.1% | 1.19x | [1.17, 1.21] | 65% |
| cross industry, all | 3352 | 548 | 6.1% vs 4.9% | 1.23x | [1.18, 1.28] | 64% |
| cross industry, shared person is the director of both | 57 | 21 | 10.2% vs 5.6% | 1.56x | [1.12, 2.13] | 72% |
| British -> Hollywood | 1230 | 323 | 7.7% vs 6.4% | 1.18x | [1.13, 1.24] | 64% |
| Hollywood -> British | 712 | 226 | 2.1% vs 1.7% | 1.14x | [1.03, 1.25] | 59% |
| Hollywood -> Other language | 236 | 83 | 5.0% vs 3.7% | 1.60x | [1.34, 1.93] | 67% |
| Other language -> Hollywood | 383 | 113 | 8.7% vs 7.1% | 1.22x | [1.12, 1.33] | 66% |
| Hollywood -> Other English | 199 | 60 | 1.7% vs 1.0% | 1.26x | [1.08, 1.48] | 66% |
| Other English -> Hollywood | 262 | 81 | 9.3% vs 8.1% | 1.15x | [1.05, 1.25] | 62% |
| Hollywood -> Korean | 63 | 18 | 5.8% vs 3.3% | 1.90x | [1.14, 3.01] | 65% |
| Korean -> Hollywood | 187 | 45 | 7.6% vs 6.1% | 1.17x | [1.06, 1.28] | 64% |
| Other language -> Other English | 11 | 9 | underpowered | | | |
| Other English -> Other language | 8 | 7 | underpowered | | | |
| Hollywood -> Bollywood | 11 | 5 | underpowered | | | |
| Bollywood -> Hollywood | 16 | 8 | underpowered | | | |

Reading: a film from another industry that shares a person is liked 1.23x as often as its matched control (a small absolute step, 4.9% to 6.1%). This is an association, not the effect of showing it to someone. MovieLens has too few Indian-film fans to test Bollywood or South bridges.
