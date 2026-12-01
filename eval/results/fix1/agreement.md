# Rater agreement on the top-20 jobs (Phase 10)

80 items = 4 public Kaggle resumes x top 20 cascade jobs. Raters: rater_A, rater_B (independent, blind); judges: gpt-5-mini, gpt-oss-120b. Quadratic-weighted kappa with 95% cluster-bootstrap CI over resumes (4 clusters: coarse). System tiers: {'Hard': 45, 'Medium': 25, 'Easy': 10} (7 with undefined coverage).

## fit

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.82 [0.57, 0.916] (Cohen 0.727, raw 0.838, n=80) |
| gpt-5-mini-rater_A | 0.59 [0.453, 0.68] (Cohen 0.402, raw 0.637, n=80) |
| gpt-5-mini-rater_B | 0.65 [0.56, 0.715] (Cohen 0.496, raw 0.7, n=80) |
| gpt-oss-120b-rater_A | 0.49 [0.279, 0.657] (Cohen 0.263, raw 0.512, n=80) |
| gpt-oss-120b-rater_B | 0.61 [0.508, 0.706] (Cohen 0.37, raw 0.6, n=80) |
| judge-judge | 0.59 [0.371, 0.741] (Cohen 0.434, raw 0.662, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.198 [-0.286, -0.023] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.27 [-0.397, -0.132] -> **does not match / inconclusive** (margin -0.1)

## tier

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.83 [0.682, 0.901] (Cohen 0.722, raw 0.825, n=80) |
| gpt-5-mini-rater_A | 0.55 [0.397, 0.639] (Cohen 0.371, raw 0.613, n=80) |
| gpt-5-mini-rater_B | 0.61 [0.495, 0.679] (Cohen 0.414, raw 0.65, n=80) |
| gpt-oss-120b-rater_A | 0.55 [0.421, 0.665] (Cohen 0.363, raw 0.6, n=80) |
| gpt-oss-120b-rater_B | 0.66 [0.501, 0.779] (Cohen 0.482, raw 0.688, n=80) |
| judge-judge | 0.61 [0.39, 0.787] (Cohen 0.44, raw 0.688, n=80) |
| system-rater_A | 0.28 [0.167, 0.371] (Cohen 0.076, raw 0.35, n=80) |
| system-rater_B | 0.23 [0.126, 0.308] (Cohen 0.009, raw 0.312, n=80) |
| system-gpt-5-mini | 0.13 [-0.011, 0.278] (Cohen -0.002, raw 0.312, n=80) |
| system-gpt-oss-120b | 0.21 [0.127, 0.275] (Cohen 0.07, raw 0.4, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.252 [-0.298, -0.21] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.223 [-0.375, -0.069] -> **does not match / inconclusive** (margin -0.1)

## quality

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.86 [0.738, 0.957] (Cohen 0.772, raw 0.887, n=80) |
| gpt-5-mini-rater_A | 0.01 [-0.121, 0.195] (Cohen 0.017, raw 0.325, n=80) |
| gpt-5-mini-rater_B | 0.03 [-0.121, 0.185] (Cohen 0.022, raw 0.325, n=80) |
| gpt-oss-120b-rater_A | 0.18 [0.054, 0.318] (Cohen 0.12, raw 0.4, n=80) |
| gpt-oss-120b-rater_B | 0.20 [0.064, 0.313] (Cohen 0.132, raw 0.4, n=80) |
| judge-judge | 0.17 [0.021, 0.333] (Cohen 0.217, raw 0.425, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.843 [-1.01, -0.63] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.675 [-0.905, -0.514] -> **does not match / inconclusive** (margin -0.1)

## Quality per system tier

| Tier | n | mean rater fit [CI] | both raters fit >= 1 | explanation quality | mean rank |
|---|---|---|---|---|---|
| Easy | 10 | 1.8 [1.65, 1.95] | 1.0 | 2.35 | 11.6 |
| Medium | 25 | 1.48 [1.24, 1.7] | 0.92 | 2.26 | 10.4 |
| Hard | 45 | 1.167 [0.978, 1.356] | 0.822 | 2.033 | 10.311 |

Spearman(tier, mean rater fit) = -0.358 (p = 0.001, n = 80).

## Sensitivity: items with defined coverage

- tier system-rater_A: 0.28 [0.155, 0.377] (Cohen 0.08, raw 0.342, n=73)
- tier system-rater_B: 0.23 [0.124, 0.303] (Cohen 0.015, raw 0.301, n=73)
- tier system-gpt-5-mini: 0.14 [0.01, 0.281] (Cohen 0.025, raw 0.301, n=73)
- tier system-gpt-oss-120b: 0.22 [0.107, 0.296] (Cohen 0.099, raw 0.397, n=73)

## Explanation quality before vs. after the explainer fix (D46, post-hoc)

| Rated by | n | before | after | items better / worse | Wilcoxon p |
|---|---|---|---|---|---|
| raters | 80 | 1.85 | 2.144 | 30 / 8 | 0.001 |
| gpt-5-mini | 80 | 2.5 | 3.025 | 40 / 14 | 0.001 |
| gpt-oss-120b | 80 | 2.788 | 3.013 | 31 / 20 | 0.122 |

## Why explanation quality is low

154 of 160 ratings gave quality <= 3. Share of those reasons that mention each problem (keyword coding of the raters' free text; one reason can mention several):

- false gap: says the CV lacks a skill it lists: 51%
- experience years overstated / misattributed: 21%
- wrong or invented skill (normalization error): 4%
- misses a real gap or strength: 44%
- confusing citations / vague: 7%

Root cause of the false gaps (before the fix): the explainer's gap facts come from the graph, where a required skill with no HAS_SKILL edge from the CV counts as missing. LLM extraction of the CV misses skills (one designer CV has 19 graph skills, including 'golf' and 'skiing', but not Photoshop or Microsoft Office, which its text lists), so the gap is false; the critic checks sentences against the facts, not the CV, so it passes. Faithful to the graph is not the same as true to the CV.

Round 1 of the ratings was invalidated (CV/posting text truncated for the raters; D45).

Tiers are a provisional corpus proxy (resume endorsement thresholds), not learning difficulty. Raters are rater_A and rater_B (D42).
