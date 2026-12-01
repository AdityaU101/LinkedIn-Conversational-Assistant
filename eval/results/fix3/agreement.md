# Rater agreement on the top-20 jobs (Phase 10)

80 items = 4 public Kaggle resumes x top 20 cascade jobs. Raters: rater_A, rater_B (independent, blind); judges: gpt-5-mini, gpt-oss-120b. Quadratic-weighted kappa with 95% cluster-bootstrap CI over resumes (4 clusters: coarse). System tiers: {'Hard': 45, 'Medium': 25, 'Easy': 10} (7 with undefined coverage).

## fit

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.85 [0.784, 0.89] (Cohen 0.787, raw 0.875, n=80) |
| gpt-5-mini-rater_A | 0.61 [0.37, 0.705] (Cohen 0.463, raw 0.688, n=80) |
| gpt-5-mini-rater_B | 0.61 [0.319, 0.732] (Cohen 0.461, raw 0.688, n=80) |
| gpt-oss-120b-rater_A | 0.53 [0.339, 0.663] (Cohen 0.235, raw 0.512, n=80) |
| gpt-oss-120b-rater_B | 0.48 [0.312, 0.57] (Cohen 0.218, raw 0.5, n=80) |
| judge-judge | 0.60 [0.362, 0.692] (Cohen 0.422, raw 0.675, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.244 [-0.419, -0.171] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.347 [-0.497, -0.261] -> **does not match / inconclusive** (margin -0.1)

## tier

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.93 [0.906, 0.94] (Cohen 0.88, raw 0.925, n=80) |
| gpt-5-mini-rater_A | 0.64 [0.358, 0.762] (Cohen 0.507, raw 0.713, n=80) |
| gpt-5-mini-rater_B | 0.60 [0.349, 0.715] (Cohen 0.452, raw 0.688, n=80) |
| gpt-oss-120b-rater_A | 0.52 [0.387, 0.602] (Cohen 0.315, raw 0.575, n=80) |
| gpt-oss-120b-rater_B | 0.50 [0.377, 0.571] (Cohen 0.297, raw 0.575, n=80) |
| judge-judge | 0.53 [0.247, 0.677] (Cohen 0.365, raw 0.675, n=80) |
| system-rater_A | 0.27 [0.128, 0.377] (Cohen 0.105, raw 0.375, n=80) |
| system-rater_B | 0.21 [0.037, 0.348] (Cohen 0.056, raw 0.35, n=80) |
| system-gpt-5-mini | 0.21 [-0.002, 0.41] (Cohen 0.053, raw 0.35, n=80) |
| system-gpt-oss-120b | 0.13 [-0.03, 0.284] (Cohen 0.125, raw 0.45, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.304 [-0.568, -0.182] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.416 [-0.558, -0.326] -> **does not match / inconclusive** (margin -0.1)

## quality

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.87 [0.781, 0.921] (Cohen 0.76, raw 0.85, n=80) |
| gpt-5-mini-rater_A | 0.48 [0.297, 0.596] (Cohen 0.33, raw 0.525, n=80) |
| gpt-5-mini-rater_B | 0.40 [0.273, 0.495] (Cohen 0.302, raw 0.512, n=80) |
| gpt-oss-120b-rater_A | 0.28 [0.054, 0.453] (Cohen 0.137, raw 0.362, n=80) |
| gpt-oss-120b-rater_B | 0.23 [-0.026, 0.448] (Cohen 0.086, raw 0.325, n=80) |
| judge-judge | 0.43 [0.218, 0.593] (Cohen 0.228, raw 0.412, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.427 [-0.496, -0.344] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.612 [-0.77, -0.471] -> **does not match / inconclusive** (margin -0.1)

## Quality per system tier

| Tier | n | mean rater fit [CI] | both raters fit >= 1 | explanation quality | mean rank |
|---|---|---|---|---|---|
| Easy | 10 | 1.8 [1.5, 2.0] | 1.0 | 2.95 | 11.6 |
| Medium | 25 | 1.38 [1.16, 1.58] | 0.92 | 2.6 | 10.4 |
| Hard | 45 | 1.167 [0.978, 1.356] | 0.844 | 2.678 | 10.311 |

Spearman(tier, mean rater fit) = -0.301 (p = 0.007, n = 80).

## Sensitivity: items with defined coverage

- tier system-rater_A: 0.28 [0.161, 0.367] (Cohen 0.115, raw 0.37, n=73)
- tier system-rater_B: 0.23 [0.065, 0.34] (Cohen 0.073, raw 0.342, n=73)
- tier system-gpt-5-mini: 0.21 [-0.013, 0.41] (Cohen 0.056, raw 0.315, n=73)
- tier system-gpt-oss-120b: 0.14 [-0.024, 0.268] (Cohen 0.118, raw 0.425, n=73)

## Explanation quality: current explainer vs. earlier versions (D46-D48, post-hoc)

| Rated by, compared with | n | earlier | current | items better / worse | Wilcoxon p |
|---|---|---|---|---|---|
| raters vs before fixes | 80 | 1.85 | 2.688 | 54 / 6 | 0.0 |
| gpt-5-mini vs before fixes | 80 | 2.5 | 3.237 | 47 / 10 | 0.0 |
| gpt-oss-120b vs before fixes | 80 | 2.788 | 3.413 | 40 / 15 | 0.0 |
| raters vs after fix 1 (D46) | 80 | 2.144 | 2.688 | 44 / 9 | 0.0 |
| gpt-5-mini vs after fix 1 (D46) | 80 | 3.025 | 3.237 | 32 / 21 | 0.175 |
| gpt-oss-120b vs after fix 1 (D46) | 80 | 3.013 | 3.413 | 36 / 24 | 0.015 |
| raters vs after fix 2 (D47) | 80 | 2.619 | 2.688 | 26 / 24 | 0.531 |
| gpt-5-mini vs after fix 2 (D47) | 80 | 3.438 | 3.237 | 22 / 34 | 0.301 |
| gpt-oss-120b vs after fix 2 (D47) | 80 | 3.05 | 3.413 | 35 / 23 | 0.036 |

## Why explanation quality is low

133 of 160 ratings gave quality <= 3. Share of those reasons that mention each problem (keyword coding of the raters' free text; one reason can mention several):

- false gap: says the CV lacks a skill it lists: 23%
- experience years overstated / misattributed: 24%
- wrong or invented skill (normalization error): 7%
- misses a real gap or strength: 56%
- confusing citations / vague: 8%

Root cause of the false gaps (before the fix): the explainer's gap facts come from the graph, where a required skill with no HAS_SKILL edge from the CV counts as missing. LLM extraction of the CV misses skills (one designer CV has 19 graph skills, including 'golf' and 'skiing', but not Photoshop or Microsoft Office, which its text lists), so the gap is false; the critic checks sentences against the facts, not the CV, so it passes. Faithful to the graph is not the same as true to the CV.

Round 1 of the ratings was invalidated (CV/posting text truncated for the raters; D45).

Tiers are a provisional corpus proxy (resume endorsement thresholds), not learning difficulty. Raters are rater_A and rater_B (D42).
