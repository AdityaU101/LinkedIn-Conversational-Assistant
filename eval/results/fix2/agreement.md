# Rater agreement on the top-20 jobs (Phase 10)

80 items = 4 public Kaggle resumes x top 20 cascade jobs. Raters: rater_A, rater_B (independent, blind); judges: gpt-5-mini, gpt-oss-120b. Quadratic-weighted kappa with 95% cluster-bootstrap CI over resumes (4 clusters: coarse). System tiers: {'Hard': 45, 'Medium': 25, 'Easy': 10} (7 with undefined coverage).

## fit

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.93 [0.817, 0.988] (Cohen 0.894, raw 0.938, n=80) |
| gpt-5-mini-rater_A | 0.66 [0.385, 0.8] (Cohen 0.521, raw 0.713, n=80) |
| gpt-5-mini-rater_B | 0.68 [0.473, 0.797] (Cohen 0.545, raw 0.725, n=80) |
| gpt-oss-120b-rater_A | 0.57 [0.38, 0.711] (Cohen 0.304, raw 0.55, n=80) |
| gpt-oss-120b-rater_B | 0.57 [0.38, 0.719] (Cohen 0.29, raw 0.537, n=80) |
| judge-judge | 0.63 [0.335, 0.76] (Cohen 0.453, raw 0.688, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.261 [-0.422, -0.187] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.362 [-0.473, -0.265] -> **does not match / inconclusive** (margin -0.1)

## tier

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.87 [0.782, 0.925] (Cohen 0.771, raw 0.85, n=80) |
| gpt-5-mini-rater_A | 0.65 [0.479, 0.765] (Cohen 0.467, raw 0.65, n=80) |
| gpt-5-mini-rater_B | 0.66 [0.465, 0.766] (Cohen 0.498, raw 0.7, n=80) |
| gpt-oss-120b-rater_A | 0.48 [0.326, 0.59] (Cohen 0.234, raw 0.487, n=80) |
| gpt-oss-120b-rater_B | 0.49 [0.38, 0.546] (Cohen 0.288, raw 0.562, n=80) |
| judge-judge | 0.52 [0.323, 0.619] (Cohen 0.34, raw 0.65, n=80) |
| system-rater_A | 0.35 [0.242, 0.455] (Cohen 0.136, raw 0.4, n=80) |
| system-rater_B | 0.20 [0.056, 0.303] (Cohen 0.016, raw 0.312, n=80) |
| system-gpt-5-mini | 0.23 [0.107, 0.358] (Cohen 0.084, raw 0.375, n=80) |
| system-gpt-oss-120b | 0.18 [0.0, 0.29] (Cohen 0.164, raw 0.463, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.218 [-0.304, -0.156] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.381 [-0.489, -0.305] -> **does not match / inconclusive** (margin -0.1)

## quality

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.86 [0.78, 0.911] (Cohen 0.719, raw 0.812, n=80) |
| gpt-5-mini-rater_A | 0.03 [-0.07, 0.251] (Cohen 0.161, raw 0.388, n=80) |
| gpt-5-mini-rater_B | 0.01 [-0.067, 0.223] (Cohen 0.161, raw 0.375, n=80) |
| gpt-oss-120b-rater_A | 0.34 [0.116, 0.569] (Cohen 0.108, raw 0.35, n=80) |
| gpt-oss-120b-rater_B | 0.31 [0.054, 0.519] (Cohen 0.078, raw 0.325, n=80) |
| judge-judge | 0.20 [0.064, 0.383] (Cohen 0.166, raw 0.35, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.841 [-0.955, -0.607] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.532 [-0.706, -0.367] -> **does not match / inconclusive** (margin -0.1)

## Quality per system tier

| Tier | n | mean rater fit [CI] | both raters fit >= 1 | explanation quality | mean rank |
|---|---|---|---|---|---|
| Easy | 10 | 1.95 [1.85, 2.0] | 1.0 | 2.4 | 11.6 |
| Medium | 25 | 1.4 [1.14, 1.62] | 0.92 | 2.76 | 10.4 |
| Hard | 45 | 1.2 [1.0, 1.4] | 0.844 | 2.589 | 10.311 |

Spearman(tier, mean rater fit) = -0.333 (p = 0.003, n = 80).

## Sensitivity: items with defined coverage

- tier system-rater_A: 0.36 [0.265, 0.453] (Cohen 0.132, raw 0.397, n=73)
- tier system-rater_B: 0.20 [0.061, 0.292] (Cohen 0.019, raw 0.301, n=73)
- tier system-gpt-5-mini: 0.24 [0.116, 0.349] (Cohen 0.079, raw 0.342, n=73)
- tier system-gpt-oss-120b: 0.17 [0.029, 0.255] (Cohen 0.173, raw 0.452, n=73)

## Explanation quality: current explainer vs. earlier versions (D46-D47, post-hoc)

| Rated by, compared with | n | earlier | current | items better / worse | Wilcoxon p |
|---|---|---|---|---|---|
| raters vs before fixes | 80 | 1.85 | 2.619 | 50 / 8 | 0.0 |
| gpt-5-mini vs before fixes | 80 | 2.5 | 3.438 | 53 / 11 | 0.0 |
| gpt-oss-120b vs before fixes | 80 | 2.788 | 3.05 | 34 / 19 | 0.055 |
| raters vs after fix 1 (D46) | 80 | 2.144 | 2.619 | 40 / 12 | 0.0 |
| gpt-5-mini vs after fix 1 (D46) | 80 | 3.025 | 3.438 | 37 / 19 | 0.01 |
| gpt-oss-120b vs after fix 1 (D46) | 80 | 3.013 | 3.05 | 25 / 24 | 0.714 |

## Why explanation quality is low

135 of 160 ratings gave quality <= 3. Share of those reasons that mention each problem (keyword coding of the raters' free text; one reason can mention several):

- false gap: says the CV lacks a skill it lists: 22%
- experience years overstated / misattributed: 16%
- wrong or invented skill (normalization error): 4%
- misses a real gap or strength: 58%
- confusing citations / vague: 3%

Root cause of the false gaps (before the fix): the explainer's gap facts come from the graph, where a required skill with no HAS_SKILL edge from the CV counts as missing. LLM extraction of the CV misses skills (one designer CV has 19 graph skills, including 'golf' and 'skiing', but not Photoshop or Microsoft Office, which its text lists), so the gap is false; the critic checks sentences against the facts, not the CV, so it passes. Faithful to the graph is not the same as true to the CV.

Round 1 of the ratings was invalidated (CV/posting text truncated for the raters; D45).

Tiers are a provisional corpus proxy (resume endorsement thresholds), not learning difficulty. Raters are rater_A and rater_B (D42).
