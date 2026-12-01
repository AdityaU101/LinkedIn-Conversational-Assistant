# Rater agreement on the top-20 jobs (Phase 10)

80 items = 4 public Kaggle resumes x top 20 cascade jobs. Raters: rater_A, rater_B (independent, blind); judges: gpt-5-mini, gpt-oss-120b. Quadratic-weighted kappa with 95% cluster-bootstrap CI over resumes (4 clusters: coarse). System tiers: {'Hard': 45, 'Medium': 25, 'Easy': 10} (7 with undefined coverage).

## fit

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.84 [0.755, 0.875] (Cohen 0.767, raw 0.863, n=80) |
| gpt-5-mini-rater_A | 0.73 [0.6, 0.783] (Cohen 0.615, raw 0.775, n=80) |
| gpt-5-mini-rater_B | 0.73 [0.695, 0.788] (Cohen 0.627, raw 0.787, n=80) |
| gpt-oss-120b-rater_A | 0.51 [0.357, 0.63] (Cohen 0.254, raw 0.525, n=80) |
| gpt-oss-120b-rater_B | 0.48 [0.314, 0.624] (Cohen 0.28, raw 0.55, n=80) |
| judge-judge | 0.58 [0.497, 0.622] (Cohen 0.353, raw 0.613, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.111 [-0.135, -0.062] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.347 [-0.481, -0.228] -> **does not match / inconclusive** (margin -0.1)

## tier

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.88 [0.855, 0.906] (Cohen 0.814, raw 0.887, n=80) |
| gpt-5-mini-rater_A | 0.61 [0.481, 0.71] (Cohen 0.453, raw 0.688, n=80) |
| gpt-5-mini-rater_B | 0.53 [0.418, 0.601] (Cohen 0.402, raw 0.662, n=80) |
| gpt-oss-120b-rater_A | 0.47 [0.39, 0.556] (Cohen 0.328, raw 0.6, n=80) |
| gpt-oss-120b-rater_B | 0.40 [0.343, 0.462] (Cohen 0.222, raw 0.537, n=80) |
| judge-judge | 0.65 [0.562, 0.733] (Cohen 0.513, raw 0.738, n=80) |
| system-rater_A | 0.18 [0.055, 0.277] (Cohen -0.006, raw 0.312, n=80) |
| system-rater_B | 0.20 [0.029, 0.33] (Cohen 0.025, raw 0.325, n=80) |
| system-gpt-5-mini | 0.10 [-0.057, 0.208] (Cohen -0.058, raw 0.275, n=80) |
| system-gpt-oss-120b | 0.20 [-0.041, 0.357] (Cohen 0.041, raw 0.4, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.308 [-0.396, -0.251] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.441 [-0.527, -0.349] -> **does not match / inconclusive** (margin -0.1)

## quality

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.80 [0.703, 0.853] (Cohen 0.634, raw 0.762, n=80) |
| gpt-5-mini-rater_A | 0.39 [0.232, 0.533] (Cohen 0.255, raw 0.45, n=80) |
| gpt-5-mini-rater_B | 0.34 [0.191, 0.529] (Cohen 0.313, raw 0.487, n=80) |
| gpt-oss-120b-rater_A | 0.27 [0.231, 0.295] (Cohen 0.074, raw 0.3, n=80) |
| gpt-oss-120b-rater_B | 0.19 [0.114, 0.262] (Cohen 0.074, raw 0.287, n=80) |
| judge-judge | 0.40 [0.286, 0.48] (Cohen 0.191, raw 0.45, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.439 [-0.625, -0.306] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.569 [-0.632, -0.506] -> **does not match / inconclusive** (margin -0.1)

## Quality per system tier

| Tier | n | mean rater fit [CI] | both raters fit >= 1 | explanation quality | mean rank |
|---|---|---|---|---|---|
| Easy | 10 | 1.6 [1.35, 1.8] | 1.0 | 2.85 | 11.6 |
| Medium | 25 | 1.42 [1.18, 1.64] | 0.92 | 2.9 | 10.4 |
| Hard | 45 | 1.133 [0.944, 1.322] | 0.8 | 2.678 | 10.311 |

Spearman(tier, mean rater fit) = -0.279 (p = 0.012, n = 80).

## Sensitivity: items with defined coverage

- tier system-rater_A: 0.18 [0.082, 0.266] (Cohen -0.016, raw 0.288, n=73)
- tier system-rater_B: 0.22 [0.057, 0.32] (Cohen 0.046, raw 0.315, n=73)
- tier system-gpt-5-mini: 0.09 [-0.099, 0.217] (Cohen -0.034, raw 0.26, n=73)
- tier system-gpt-oss-120b: 0.19 [-0.03, 0.371] (Cohen 0.065, raw 0.397, n=73)

## Explanation quality: current explainer vs. earlier versions (D46-D50, post-hoc)

| Rated by, compared with | n | earlier | current | items better / worse | Wilcoxon p |
|---|---|---|---|---|---|
| raters vs before fixes | 80 | 1.85 | 2.769 | 58 / 4 | 0.0 |
| gpt-5-mini vs before fixes | 80 | 2.5 | 3.462 | 51 / 10 | 0.0 |
| gpt-oss-120b vs before fixes | 80 | 2.788 | 3.65 | 48 / 9 | 0.0 |
| raters vs after fix 1 (D46) | 80 | 2.144 | 2.769 | 46 / 5 | 0.0 |
| gpt-5-mini vs after fix 1 (D46) | 80 | 3.025 | 3.462 | 43 / 17 | 0.006 |
| gpt-oss-120b vs after fix 1 (D46) | 80 | 3.013 | 3.65 | 42 / 16 | 0.0 |
| raters vs after fix 2 (D47) | 80 | 2.619 | 2.769 | 31 / 29 | 0.226 |
| gpt-5-mini vs after fix 2 (D47) | 80 | 3.438 | 3.462 | 26 / 26 | 0.814 |
| gpt-oss-120b vs after fix 2 (D47) | 80 | 3.05 | 3.65 | 38 / 15 | 0.0 |
| raters vs after fix 3 (D48) | 80 | 2.688 | 2.769 | 29 / 23 | 0.213 |
| gpt-5-mini vs after fix 3 (D48) | 80 | 3.237 | 3.462 | 36 / 23 | 0.134 |
| gpt-oss-120b vs after fix 3 (D48) | 80 | 3.413 | 3.65 | 34 / 22 | 0.074 |
| raters vs after fix 4 (D49) | 80 | 2.688 | 2.769 | 19 / 18 | 0.195 |
| gpt-5-mini vs after fix 4 (D49) | 80 | 3.413 | 3.462 | 17 / 13 | 0.475 |
| gpt-oss-120b vs after fix 4 (D49) | 80 | 3.663 | 3.65 | 11 / 14 | 0.978 |

## Why explanation quality is low

130 of 160 ratings gave quality <= 3. Share of those reasons that mention each problem (keyword coding of the raters' free text; one reason can mention several):

- false gap: says the CV lacks a skill it lists: 21%
- experience years overstated / misattributed: 28%
- wrong or invented skill (normalization error): 0%
- misses a real gap or strength: 42%
- confusing citations / vague: 5%

Root cause of the false gaps (before the fix): the explainer's gap facts come from the graph, where a required skill with no HAS_SKILL edge from the CV counts as missing. LLM extraction of the CV misses skills (one designer CV has 19 graph skills, including 'golf' and 'skiing', but not Photoshop or Microsoft Office, which its text lists), so the gap is false; the critic checks sentences against the facts, not the CV, so it passes. Faithful to the graph is not the same as true to the CV.

Round 1 of the ratings was invalidated (CV/posting text truncated for the raters; D45).

Tiers are a provisional corpus proxy (resume endorsement thresholds), not learning difficulty. Raters are rater_A and rater_B (D42).
