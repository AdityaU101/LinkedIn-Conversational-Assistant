# Rater agreement on the top-20 jobs (Phase 10)

80 items = 4 public Kaggle resumes x top 20 cascade jobs. Raters: rater_A, rater_B (independent, blind); judges: gpt-5-mini, gpt-oss-120b. Quadratic-weighted kappa with 95% cluster-bootstrap CI over resumes (4 clusters: coarse). System tiers: {'Hard': 45, 'Medium': 25, 'Easy': 10} (7 with undefined coverage).

## fit

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.94 [0.861, 0.988] (Cohen 0.916, raw 0.95, n=80) |
| gpt-5-mini-rater_A | 0.70 [0.603, 0.748] (Cohen 0.59, raw 0.762, n=80) |
| gpt-5-mini-rater_B | 0.71 [0.6, 0.764] (Cohen 0.592, raw 0.762, n=80) |
| gpt-oss-120b-rater_A | 0.55 [0.389, 0.638] (Cohen 0.342, raw 0.588, n=80) |
| gpt-oss-120b-rater_B | 0.52 [0.356, 0.625] (Cohen 0.301, raw 0.562, n=80) |
| judge-judge | 0.63 [0.534, 0.671] (Cohen 0.454, raw 0.688, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.239 [-0.306, -0.188] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.409 [-0.488, -0.358] -> **does not match / inconclusive** (margin -0.1)

## tier

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.89 [0.865, 0.921] (Cohen 0.821, raw 0.887, n=80) |
| gpt-5-mini-rater_A | 0.63 [0.449, 0.733] (Cohen 0.478, raw 0.7, n=80) |
| gpt-5-mini-rater_B | 0.59 [0.472, 0.684] (Cohen 0.401, raw 0.637, n=80) |
| gpt-oss-120b-rater_A | 0.44 [0.282, 0.502] (Cohen 0.284, raw 0.575, n=80) |
| gpt-oss-120b-rater_B | 0.51 [0.37, 0.581] (Cohen 0.371, raw 0.613, n=80) |
| judge-judge | 0.64 [0.546, 0.68] (Cohen 0.494, raw 0.725, n=80) |
| system-rater_A | 0.24 [0.068, 0.403] (Cohen 0.049, raw 0.35, n=80) |
| system-rater_B | 0.27 [0.094, 0.45] (Cohen 0.053, raw 0.362, n=80) |
| system-gpt-5-mini | 0.11 [-0.138, 0.31] (Cohen -0.018, raw 0.3, n=80) |
| system-gpt-oss-120b | 0.18 [-0.073, 0.44] (Cohen 0.066, raw 0.4, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.276 [-0.408, -0.175] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.415 [-0.539, -0.354] -> **does not match / inconclusive** (margin -0.1)

## quality

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.85 [0.786, 0.907] (Cohen 0.695, raw 0.8, n=80) |
| gpt-5-mini-rater_A | 0.35 [0.205, 0.532] (Cohen 0.173, raw 0.388, n=80) |
| gpt-5-mini-rater_B | 0.28 [0.144, 0.397] (Cohen 0.087, raw 0.325, n=80) |
| gpt-oss-120b-rater_A | 0.18 [0.139, 0.203] (Cohen 0.026, raw 0.25, n=80) |
| gpt-oss-120b-rater_B | 0.19 [0.139, 0.226] (Cohen 0.019, raw 0.225, n=80) |
| judge-judge | 0.37 [0.261, 0.514] (Cohen 0.235, raw 0.438, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.531 [-0.713, -0.32] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.662 [-0.717, -0.592] -> **does not match / inconclusive** (margin -0.1)

## Quality per system tier

| Tier | n | mean rater fit [CI] | both raters fit >= 1 | explanation quality | mean rank |
|---|---|---|---|---|---|
| Easy | 10 | 1.8 [1.5, 2.0] | 1.0 | 2.9 | 11.6 |
| Medium | 25 | 1.36 [1.1, 1.62] | 0.84 | 2.84 | 10.4 |
| Hard | 45 | 1.133 [0.944, 1.322] | 0.844 | 2.556 | 10.311 |

Spearman(tier, mean rater fit) = -0.313 (p = 0.005, n = 80).

## Sensitivity: items with defined coverage

- tier system-rater_A: 0.26 [0.122, 0.399] (Cohen 0.051, raw 0.329, n=73)
- tier system-rater_B: 0.28 [0.121, 0.442] (Cohen 0.063, raw 0.356, n=73)
- tier system-gpt-5-mini: 0.10 [-0.187, 0.31] (Cohen 0.007, raw 0.288, n=73)
- tier system-gpt-oss-120b: 0.17 [-0.088, 0.448] (Cohen 0.092, raw 0.397, n=73)

## Explanation quality: current explainer vs. earlier versions (D46-D49, post-hoc)

| Rated by, compared with | n | earlier | current | items better / worse | Wilcoxon p |
|---|---|---|---|---|---|
| raters vs before fixes | 80 | 1.85 | 2.688 | 51 / 5 | 0.0 |
| gpt-5-mini vs before fixes | 80 | 2.5 | 3.413 | 49 / 10 | 0.0 |
| gpt-oss-120b vs before fixes | 80 | 2.788 | 3.663 | 48 / 15 | 0.0 |
| raters vs after fix 1 (D46) | 80 | 2.144 | 2.688 | 40 / 7 | 0.0 |
| gpt-5-mini vs after fix 1 (D46) | 80 | 3.025 | 3.413 | 40 / 22 | 0.014 |
| gpt-oss-120b vs after fix 1 (D46) | 80 | 3.013 | 3.663 | 46 / 18 | 0.0 |
| raters vs after fix 2 (D47) | 80 | 2.619 | 2.688 | 26 / 28 | 0.699 |
| gpt-5-mini vs after fix 2 (D47) | 80 | 3.438 | 3.413 | 25 / 29 | 0.901 |
| gpt-oss-120b vs after fix 2 (D47) | 80 | 3.05 | 3.663 | 42 / 19 | 0.001 |
| raters vs after fix 3 (D48) | 80 | 2.688 | 2.688 | 24 / 22 | 0.96 |
| gpt-5-mini vs after fix 3 (D48) | 80 | 3.237 | 3.413 | 31 / 23 | 0.241 |
| gpt-oss-120b vs after fix 3 (D48) | 80 | 3.413 | 3.663 | 33 / 23 | 0.074 |

## Why explanation quality is low

129 of 160 ratings gave quality <= 3. Share of those reasons that mention each problem (keyword coding of the raters' free text; one reason can mention several):

- false gap: says the CV lacks a skill it lists: 26%
- experience years overstated / misattributed: 30%
- wrong or invented skill (normalization error): 0%
- misses a real gap or strength: 45%
- confusing citations / vague: 6%

Root cause of the false gaps (before the fix): the explainer's gap facts come from the graph, where a required skill with no HAS_SKILL edge from the CV counts as missing. LLM extraction of the CV misses skills (one designer CV has 19 graph skills, including 'golf' and 'skiing', but not Photoshop or Microsoft Office, which its text lists), so the gap is false; the critic checks sentences against the facts, not the CV, so it passes. Faithful to the graph is not the same as true to the CV.

Round 1 of the ratings was invalidated (CV/posting text truncated for the raters; D45).

Tiers are a provisional corpus proxy (resume endorsement thresholds), not learning difficulty. Raters are rater_A and rater_B (D42).
