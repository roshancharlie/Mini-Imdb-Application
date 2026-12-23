# Diversity: fresh angles

Script: `research/diversity_angles.py`. 1758 query films, films only, acclaim blend 0.2. Intro similarity: lower is more varied; no method sees the intros.

## Most variety for at most 0.005 nDCG

| method | strength per split | nDCG@10 | minus none | intro similarity, minus none (per split) | 95% CI, split 0 | genres |
|---|---|---|---|---|---|---|
| none | - | 0.572 | +0.000 | +0.0000 +0.0000 +0.0000 | - | 7.13 |
| as shipped (0.05) | - | 0.571 | -0.002 | -0.0022 -0.0024 -0.0025 | - | 7.30 |
| random swaps (baseline) | 0.02 0.02 0.02 | 0.572 | +0.000 | +0.0000 +0.0000 +0.0000 | [+0.0000, +0.0000] | 7.13 |
| shipped: DPP, words + story vectors | 0.05 0.1 0.1 | 0.568 | -0.004 | -0.0022 -0.0040 -0.0044 | [-0.0027, -0.0017] | 7.39 |
| DPP, + topic vectors | 0.05 0.05 0.05 | 0.571 | -0.001 | -0.0029 -0.0029 -0.0031 | [-0.0034, -0.0024] | 7.36 |
| DPP, + centred topic vectors | 0.05 0.05 0.05 | 0.571 | -0.001 | -0.0031 -0.0030 -0.0034 | [-0.0036, -0.0025] | 7.41 |
| MMR, + centred topic vectors | 0.1 0.1 0.1 | 0.569 | -0.003 | -0.0037 -0.0034 -0.0040 | [-0.0043, -0.0031] | 7.48 |
| MSD, + centred topic vectors | 0.02 0.02 0.02 | 0.569 | -0.003 | -0.0042 -0.0038 -0.0047 | [-0.0048, -0.0037] | 7.52 |
| MMR, genres only | 0.02 0.02 0.02 | 0.570 | -0.003 | -0.0014 -0.0012 -0.0015 | [-0.0019, -0.0009] | 7.67 |
| cover the query's genres (intent) | 0.1 0.1 0.1 | 0.572 | -0.001 | -0.0003 -0.0002 -0.0004 | [-0.0006, -0.0000] | 7.13 |

## Every strength, all query films

| method | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|
| random swaps (baseline) | +0.000 / +0.0000 | +0.000 / +0.0000 | -0.032 / -0.0032 | -0.063 / -0.0067 | -0.099 / -0.0087 | -0.132 / -0.0113 | -0.160 / -0.0140 |
| shipped: DPP, words + story vectors | -0.001 / -0.0010 | -0.002 / -0.0023 | -0.005 / -0.0041 | -0.016 / -0.0080 | -0.032 / -0.0120 | -0.052 / -0.0157 | -0.076 / -0.0192 |
| DPP, + topic vectors | -0.000 / -0.0013 | -0.002 / -0.0029 | -0.005 / -0.0053 | -0.019 / -0.0105 | -0.039 / -0.0152 | -0.064 / -0.0193 | -0.091 / -0.0231 |
| DPP, + centred topic vectors | -0.000 / -0.0014 | -0.002 / -0.0031 | -0.006 / -0.0058 | -0.022 / -0.0109 | -0.043 / -0.0151 | -0.066 / -0.0186 | -0.089 / -0.0219 |
| MMR, + centred topic vectors | -0.000 / -0.0008 | -0.001 / -0.0019 | -0.003 / -0.0036 | -0.013 / -0.0072 | -0.031 / -0.0107 | -0.055 / -0.0142 | -0.078 / -0.0175 |
| MSD, + centred topic vectors | -0.003 / -0.0041 | -0.012 / -0.0093 | -0.031 / -0.0147 | -0.068 / -0.0216 | -0.102 / -0.0259 | -0.132 / -0.0289 | -0.155 / -0.0312 |
| MMR, genres only | -0.003 / -0.0014 | -0.012 / -0.0037 | -0.031 / -0.0066 | -0.069 / -0.0116 | -0.095 / -0.0148 | -0.114 / -0.0174 | -0.129 / -0.0189 |
| cover the query's genres (intent) | +0.001 / -0.0000 | +0.000 / -0.0002 | -0.001 / -0.0003 | -0.007 / -0.0007 | -0.013 / -0.0008 | -0.017 / -0.0009 | -0.021 / -0.0009 |

Cells: change in nDCG@10 / change in intro similarity, against no re-ranking (0.574, 0.6360).

Conclusion: judging "alike" with the topic vectors too gives more variety for the same nDCG loss at every strength, but at the default 0.05 the difference is tiny (intro similarity 0.636 to 0.633). It matters only when the variety slider is turned up. Covering the query's genres adds almost no variety; genres alone cost too much relevance.

Sources: Jesse, Bauer and Jannach 2022, https://web-ainf.aau.at/pub/jannach/files/Journal_UMUAI_2022_Diversity.pdf (list similarity tracks perceived diversity, item order does not); Wang et al., Diversifying by intent, https://arxiv.org/html/2405.12327v3
