# Cast and director experiments

Scripts: `research/people_*.py` (run from the repo root with `data/` present). MovieLens 32M is research-only and was used locally; only aggregates appear here.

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
| same industry (reference) | 7760 | 2310 | 8.4% vs 7.1% | 1.19x | [1.17, 1.21] | 65% |
| cross industry, all | 3352 | 551 | 6.1% vs 4.9% | 1.23x | [1.18, 1.28] | 64% |
| cross industry, shared person is the director of both | 70 | 27 | 12.2% vs 6.3% | 1.89x | [1.36, 2.73] | 77% |
| cross industry, exactly one person shared | 3205 | 539 | 5.9% vs 4.9% | 1.20x | [1.15, 1.25] | 63% |
| cross industry, named industries only | 2221 | 373 | 5.8% vs 4.8% | 1.18x | [1.12, 1.25] | 62% |
| named industries only, exactly one person shared | 2117 | 365 | 5.7% vs 4.7% | 1.17x | [1.11, 1.23] | 62% |
| British -> Hollywood | 1230 | 325 | 7.7% vs 6.4% | 1.18x | [1.13, 1.24] | 64% |
| Hollywood -> British | 712 | 227 | 2.1% vs 1.7% | 1.14x | [1.04, 1.24] | 59% |
| Hollywood -> Other language | 236 | 83 | 5.0% vs 3.7% | 1.60x | [1.34, 1.95] | 67% |
| Other language -> Hollywood | 383 | 114 | 8.7% vs 7.1% | 1.22x | [1.12, 1.34] | 66% |
| Hollywood -> Other English | 199 | 60 | 1.7% vs 1.0% | 1.26x | [1.09, 1.49] | 66% |
| Other English -> Hollywood | 262 | 80 | 9.3% vs 8.1% | 1.15x | [1.05, 1.25] | 62% |
| Hollywood -> Korean | 63 | 19 | 5.8% vs 3.3% | 1.90x | [1.13, 3.03] | 65% |
| Korean -> Hollywood | 187 | 45 | 7.6% vs 6.1% | 1.17x | [1.05, 1.28] | 64% |
| Other language -> Other English | 11 | 9 | underpowered | | | |
| Other English -> Other language | 8 | 7 | underpowered | | | |
| Hollywood -> Bollywood | 11 | 5 | underpowered | | | |
| Bollywood -> Hollywood | 16 | 8 | underpowered | | | |

Reading: between named industries, a film that shares a person is liked 1.18x [1.12, 1.25] as often as its matched control, 1.17x when exactly one person is shared (so it is not only sequels and franchises). The all-pairs 1.23x includes catch-all "Other" groups where a control can be in another language. The absolute step is about one point. This is an association, not the effect of showing the film to someone. The pairs that were large enough are Hollywood, British, Korean and the "Other" groups; MovieLens cannot test Bollywood or South Indian bridges.

## Wikidata cast and director coverage (`people_coverage.py`)

Movies, documentaries excluded. Yardstick: the catalogue's billed names, matched on Wikidata label or alias (spelling differences and people without an en/mul name count as misses; the last column shows the latter is about 1% at most). Industry comes from Wikidata original language and origin, so the rows are "given matched"; "Unknown" has no language statement. The first table is the optimistic view (films matched with people agreeing are selected for having cast data), the second a pessimistic bound.

All matched films

| industry | films | any cast | cast per film (median) | billed top-3 found | billed cast found | director found | cast ids with no en/mul name |
|---|---|---|---|---|---|---|---|
| Hollywood | 4283 | 87% | 9 | 77% | 68% | 93% | 0.0% |
| Other language | 1240 | 81% | 5 | 58% | 47% | 86% | 0.1% |
| Bollywood | 725 | 88% | 4 | 69% | 45% | 86% | 0.0% |
| Unknown | 555 | 33% | 0 | 20% | 15% | 70% | 0.1% |
| Other English | 493 | 76% | 4 | 56% | 46% | 89% | 0.1% |
| British | 319 | 83% | 6 | 70% | 63% | 92% | 0.0% |
| Tamil | 307 | 81% | 1 | 40% | 31% | 71% | 1.1% |
| Other Indian | 129 | 82% | 2 | 47% | 31% | 70% | 0.0% |
| Telugu | 103 | 59% | 1 | 39% | 36% | 55% | 1.3% |
| Korean | 65 | 86% | 4 | 50% | 41% | 55% | 0.0% |
| Malayalam | 53 | 91% | 9 | 67% | 57% | 60% | 0.2% |
| Kannada | 20 | 45% | 0 | 17% | 13% | 51% | 0.0% |

Only films matched on title+year, no person agreeing (a pessimistic bound)

| industry | films | any cast | cast per film (median) | billed top-3 found | billed cast found | director found | cast ids with no en/mul name |
|---|---|---|---|---|---|---|---|
| Unknown | 104 | 2% | 0 | 0% | 0% | 15% | 0.0% |
| Hollywood | 103 | 18% | 0 | 1% | 0% | 21% | 0.0% |
| Other language | 60 | 28% | 0 | 4% | 3% | 16% | 0.0% |
| Telugu | 32 | 3% | 0 | 0% | 0% | 0% | 0.0% |
| Other English | 26 | 8% | 0 | 1% | 1% | 22% | 0.0% |
| Tamil | 26 | 38% | 0 | 4% | 2% | 12% | 0.0% |
| Bollywood | 22 | 18% | 0 | 2% | 1% | 5% | 0.0% |
| Korean | 19 | 58% | 1 | 4% | 2% | 11% | 0.0% |
| British | 10 | 0% | 0 | 0% | 0% | 0% | 0.0% |
| Other Indian | 10 | 20% | 0 | 0% | 0% | 11% | 0.0% |
| Malayalam | 5 | 20% | 0 | 0% | 0% | 20% | 0.0% |
| Kannada | 4 | 0% | 0 | 0% | 0% | 0% | 0.0% |

| catalogue country (first) | movies | matched to Wikidata |
|---|---|---|
| India | 1122 | 84% |
| United States | 3354 | 84% |
| United Kingdom | 445 | 78% |
| South Korea | 46 | 89% |
| (none) | 7757 | 45% |

Reading: Tamil, Telugu and Kannada films have far thinner Wikidata cast than Hollywood (Tamil: median 1 cast statement, 40% of billed top-3; Hollywood 9 and 77%). Malayalam is close to Hollywood on cast (median 9, 67%, only 53 films). A Wikidata-only filmography will silently miss films.

## Cross-industry bridges (`people_bridges.py`)

Descriptive counts over catalogue movies, documentaries excluded, cast and directors by Wikidata person id.

8292 films, 36419 people; 260 have >= 2 films in each of >= 2 industries.

| industry pair | bridge people |
|---|---|
| Hollywood - British | 219 |
| Tamil - Telugu | 11 |
| Bollywood - Tamil | 10 |
| Bollywood - Telugu | 9 |
| Hollywood - Korean | 4 |
| Bollywood - Hollywood | 3 |
| Tamil - Malayalam | 3 |
| Bollywood - British | 2 |
| Tamil - Kannada | 1 |
| Bollywood - Malayalam | 1 |
| British - Korean | 1 |

| top bridges | films by industry |
|---|---|
| Nassar | Tamil 10, Telugu 7 |
| Michael Caine | Hollywood 8, British 6 |
| Prakash Raj | Bollywood 4, Tamil 6, Telugu 8, Kannada 1 |
| Colin Firth | Hollywood 7, British 6 |
| Christopher Lee | Hollywood 13, British 6 |
| John Hurt | Hollywood 10, British 6, Korean 1 |
| William Hope | Hollywood 5, British 6 |
| Tom Wilkinson | Hollywood 6, British 5 |
| Timothy Spall | Hollywood 5, British 6 |
| Richard E. Grant | Hollywood 7, British 5 |
| Anupam Kher | Bollywood 36, Hollywood 5 |
| R. Madhavan | Bollywood 6, Tamil 5, Telugu 1 |
| Prabhu Deva | Bollywood 4, Tamil 4 |
| Pip Torrens | Hollywood 7, British 4 |
| Ewan McGregor | Hollywood 16, British 4 |
| Emma Thompson | Hollywood 9, British 4 |
| Jim Broadbent | Hollywood 13, British 4 |
| Michael Gambon | Hollywood 10, British 4 |
| Bill Nighy | Hollywood 7, British 4 |
| Robert Carlyle | Hollywood 5, British 4 |
| Kristin Scott Thomas | Hollywood 4, British 4 |
| Stellan Skarsgård | Hollywood 11, British 4 |
| Sam Neill | Hollywood 7, British 4 |
| Emily Watson | Hollywood 6, British 4 |
| John Cleese | Hollywood 14, British 4, Korean 1 |

Of the 50 highest sampled-betweenness people, 8 are also 2-industry bridges by the count rule. Top 15 by betweenness: Anupam Kher, Ben Kingsley, Shabana Azmi, Priyanka Chopra, Ben Foster, Om Puri, James Cosmo, Amitabh Bachchan, Christopher Lee, Samuel L. Jackson, Alfred Molina, Helen Mirren, Frank Welker, Christine Hakim, Alan Tudyk.

Reading: apart from Hollywood - British, the catalogue has only a few dozen true bridges. The names are real people with real cross-industry careers. Sampled betweenness picks a partly different set (it favours very prolific people inside one industry), so use the count rule, which is simpler to explain. Some people have no English Wikidata label, which a name query restricted to en/mul silently drops.

## Careers and "people like X" (`people_careers.py`)

Full Wikidata filmographies of the 300 people with the most catalogue films, so this describes prolific, mostly Hollywood people. Each prediction uses earlier years only.

300 people, 14078 films in their Wikidata filmographies; 2383 are in the catalogue.

| main industry | people | films per person (median) | in catalogue (median) | share in catalogue |
|---|---|---|---|---|
| Hollywood | 254 | 64 | 14 | 21% |
| Bollywood | 37 | 69 | 19 | 24% |
| British | 3 | 80 | 15 | 13% |
| Other language | 2 | 93 | 14 | 15% |
| Other English | 2 | 33 | 16 | 47% |
| Telugu | 1 | 226 | 19 | 8% |
| Tamil | 1 | 199 | 18 | 9% |

| predict the next film from | industry hit | genre hit |
|---|---|---|
| whole career so far | 89.5% | 47.3% |
| last 5 films | 89.6% | 42.4% |
| last film | 83.1% | 26.5% |

Last 5 minus whole career, industry: +0.1% [-0.3%, +0.6%], 296 people.

Last 5 minus whole career, genre: -4.9% [-5.7%, -4.1%], 296 people.

237 people with new co-workers from 2016 on, 300 candidates.

| "people like X" method (uses only films before the split) | new co-workers in the top 10 (mean) | minus baseline [95% CI] |
|---|---|---|
| baseline: most prolific in your industry | 0.24 | +0.00 [+0.00, +0.00] |
| profile cosine (industry+genre+decade) | 0.57 | +0.32 [+0.23, +0.43] |
| profile cosine within your industry, prolific tie-break | 0.57 | +0.33 [+0.24, +0.43] |
| friends of friends (Adamic-Adar) | 0.62 | +0.38 [+0.29, +0.49] |

Reading:
- The catalogue holds about a fifth of a typical person's Wikidata filmography (median 64 films for Hollywood, 14 in the catalogue). "All their movies" needs a live Wikidata query, not the catalogue.
- A last-5-films window did not beat the whole career at predicting the next film: equal on industry, worse on genre (ties in the short windows are broken by id order, which hurts them).
- "People like X": friends of friends and the genre-era profile both find more future co-workers than "most prolific in your industry", but it is under 1 in 10, and co-working is only a proxy for likeness.

## A Hugging Face dump as a second source (`people_hf.py`)

`HenryWaltson/TMDB-IMDB-Movies-Dataset` has `tconst`, `cast` and `directors`. It has no licence card and mixes TMDB and IMDb fields, so it was downloaded to `data/` for measurement only and must not be committed or republished. Same yardstick as the coverage table (first table, all matched films).

dump: 207228 rows, 206904 IMDb ids, 91% with cast, 99% with directors

| industry | films | in the dump | cast per film (median) | billed top-3 found | director found |
|---|---|---|---|---|---|
| Hollywood | 4283 | 97% | 10 | 91% | 93% |
| Other language | 1240 | 96% | 10 | 78% | 85% |
| Bollywood | 725 | 93% | 10 | 81% | 87% |
| Unknown | 555 | 88% | 9 | 73% | 78% |
| Other English | 493 | 87% | 10 | 76% | 80% |
| British | 319 | 96% | 10 | 89% | 94% |
| Tamil | 307 | 71% | 9 | 52% | 58% |
| Other Indian | 129 | 57% | 2 | 44% | 52% |
| Telugu | 103 | 69% | 10 | 52% | 50% |
| Korean | 65 | 92% | 10 | 50% | 45% |
| Malayalam | 53 | 87% | 10 | 70% | 73% |
| Kannada | 20 | 80% | 5 | 53% | 64% |

Reading: the dump is much fuller on cast than Wikidata: billed top-3 found rises from 77% to 91% for Hollywood, 69% to 81% for Bollywood, 40% to 52% for Tamil and 39% to 52% for Telugu, with about 10 names per film against 1. It is no better on directors, and it misses about 30% of Tamil and Telugu films altogether. The median of 10 suggests the cast list is capped. The union of the two sources was not measured. Shipping it needs a licence answer first.


## Tested

| idea | check | verdict |
|---|---|---|
| Collaboration graph features (shared people, shared frequent collaborator, personalised PageRank) | held-out nDCG@10, degree-preserving shuffle control | small real gain, +0.003 to +0.007 on 0.389 |
| Graph alone instead of content | same | much worse (0.19 to 0.24) |
| "Explore another industry" through a shared person | MovieLens lift against matched controls | 1.18x between named industries; association only; Indian bridges untested |
| Wikidata cast is complete enough for filmographies | against catalogue billed cast | no for Tamil, Telugu and Kannada films |
| A public Hugging Face dump fills the cast gaps | billed cast found, joined on IMDb id | much better on cast (Tamil top-3 40% to 52%), not on directors; licence unclear |
| Industry bridges exist | counts and sampled betweenness | yes; outside Hollywood-British only a few dozen |
| Recent career predicts the next film better than the whole career | out-of-time prediction | no: equal on industry, -4.9 points on genre |
| "People like X" by profile or friends of friends | new co-workers after 2016 | beats the popularity baseline (0.62 and 0.57 vs 0.24 of 10); weak in absolute terms |

## Untested (with the check that would test it)

| idea | check |
|---|---|
| "Explore another industry" rail changes what users watch | click or save rate in the app, rail on vs off |
| Bollywood and South bridges are liked together | the same matched-control lift on a rating set with many Indian-film users |
| Industries as habitats, people as migrating species | share of each decade's cast new to an industry, using full filmographies of a random (not most-seen) sample, after correcting for Wikidata coverage by decade |
| Director "genome" (genre and era vector) as a similar-directors list | the same out-of-time co-work test, directors only, with a larger sample |
| Writer and composer edges (P58, P86) | add to the graph and rerun `people_graph.py` with the shuffle control; composers may matter most for Indian films |
| Graph feature after the diversity re-ranker, and on TV shows | rerun on `Recommender.similar` top 10; shows have no MovieLens ground truth |

## Recommendation

1. **Filmography pages: union Wikidata with the catalogue's own cast and director names**, and label them "films we know of", not "all films". Wikidata alone misses most billed Tamil, Telugu and Kannada cast.
2. **An "Also from another industry" rail** ("Anupam Kher also in ..."), explained by the shared person, directors first. Cheap and readable. The evidence (1.18x co-like lift, 1.89x [1.36, 2.73] for a shared director, 27 people) covers Hollywood, British and Korean films only: bridges to and from Indian industries, including the Anupam Kher example, are untested.

Optional: add the frequent-collaborator term (weight 0.05) to the recommender. The gain is real (+0.007, against +0.005 for plain shared people; the difference between the two was not tested) but under 0.01 and needs a person-person matrix at load time, so it is not first in line.
