# Rater agreement on the top-20 jobs (Phase 10)

80 items = 4 public Kaggle resumes x top 20 cascade jobs. Raters: rater_A, rater_B (independent, blind); judges: gpt-5-mini, gpt-oss-120b. Quadratic-weighted kappa with 95% cluster-bootstrap CI over resumes (4 clusters: coarse). System tiers: {'Hard': 45, 'Medium': 25, 'Easy': 10} (7 with undefined coverage).

## fit

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.89 [0.662, 1.0] (Cohen 0.832, raw 0.9, n=80) |
| gpt-5-mini-rater_A | 0.66 [0.366, 0.824] (Cohen 0.515, raw 0.7, n=80) |
| gpt-5-mini-rater_B | 0.70 [0.408, 0.824] (Cohen 0.577, raw 0.75, n=80) |
| gpt-oss-120b-rater_A | 0.50 [0.322, 0.638] (Cohen 0.264, raw 0.5, n=80) |
| gpt-oss-120b-rater_B | 0.51 [0.298, 0.644] (Cohen 0.316, raw 0.55, n=80) |
| judge-judge | 0.63 [0.529, 0.7] (Cohen 0.445, raw 0.662, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.212 [-0.29, -0.158] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.388 [-0.479, -0.305] -> **does not match / inconclusive** (margin -0.1)

## tier

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.78 [0.641, 0.843] (Cohen 0.659, raw 0.787, n=80) |
| gpt-5-mini-rater_A | 0.59 [0.359, 0.773] (Cohen 0.423, raw 0.65, n=80) |
| gpt-5-mini-rater_B | 0.56 [0.287, 0.718] (Cohen 0.394, raw 0.662, n=80) |
| gpt-oss-120b-rater_A | 0.49 [0.422, 0.551] (Cohen 0.325, raw 0.562, n=80) |
| gpt-oss-120b-rater_B | 0.45 [0.216, 0.622] (Cohen 0.314, raw 0.575, n=80) |
| judge-judge | 0.64 [0.446, 0.741] (Cohen 0.506, raw 0.725, n=80) |
| system-rater_A | 0.28 [0.118, 0.418] (Cohen 0.076, raw 0.35, n=80) |
| system-rater_B | 0.30 [0.114, 0.432] (Cohen 0.068, raw 0.35, n=80) |
| system-gpt-5-mini | 0.11 [-0.074, 0.253] (Cohen 0.082, raw 0.388, n=80) |
| system-gpt-oss-120b | 0.13 [-0.018, 0.197] (Cohen 0.046, raw 0.4, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.203 [-0.41, -0.073] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.31 [-0.431, -0.231] -> **does not match / inconclusive** (margin -0.1)

## quality

| Pair | weighted kappa [95% CI] |
|---|---|
| rater_A-rater_B | 0.85 [0.787, 0.897] (Cohen 0.802, raw 0.9, n=80) |
| gpt-5-mini-rater_A | 0.19 [0.125, 0.296] (Cohen 0.136, raw 0.5, n=80) |
| gpt-5-mini-rater_B | 0.21 [0.128, 0.303] (Cohen 0.126, raw 0.487, n=80) |
| gpt-oss-120b-rater_A | 0.16 [0.121, 0.215] (Cohen -0.037, raw 0.338, n=80) |
| gpt-oss-120b-rater_B | 0.20 [0.165, 0.256] (Cohen -0.044, raw 0.325, n=80) |
| judge-judge | 0.24 [-0.046, 0.537] (Cohen 0.203, raw 0.5, n=80) |

- **gpt-5-mini vs. inter-rater:** delta = -0.647 [-0.752, -0.496] -> **does not match / inconclusive** (margin -0.1)
- **gpt-oss-120b vs. inter-rater:** delta = -0.664 [-0.691, -0.63] -> **does not match / inconclusive** (margin -0.1)

## Quality per system tier

| Tier | n | mean rater fit [CI] | both raters fit >= 1 | explanation quality | mean rank |
|---|---|---|---|---|---|
| Easy | 10 | 1.9 [1.75, 2.0] | 1.0 | 1.7 | 11.6 |
| Medium | 25 | 1.44 [1.16, 1.68] | 0.88 | 1.9 | 10.4 |
| Hard | 45 | 1.2 [1.011, 1.389] | 0.867 | 1.856 | 10.311 |

Spearman(tier, mean rater fit) = -0.359 (p = 0.001, n = 80).

## Sensitivity: items with defined coverage

- tier system-rater_A: 0.28 [0.139, 0.416] (Cohen 0.08, raw 0.342, n=73)
- tier system-rater_B: 0.30 [0.138, 0.438] (Cohen 0.084, raw 0.342, n=73)
- tier system-gpt-5-mini: 0.12 [-0.048, 0.24] (Cohen 0.064, raw 0.342, n=73)
- tier system-gpt-oss-120b: 0.13 [-0.049, 0.204] (Cohen 0.039, raw 0.384, n=73)

## Why explanation quality is low

160 of 160 ratings gave quality <= 3. Share of those reasons that mention each problem (keyword coding of the raters' free text; one reason can mention several):

- false gap: says the CV lacks a skill it lists: 66%
- experience years overstated / misattributed: 31%
- wrong or invented skill (normalization error): 10%
- misses a real gap or strength: 33%
- confusing citations / vague: 7%

Root cause of the false gaps: the explainer's gap facts come from the graph, where a required skill with no HAS_SKILL edge from the CV counts as missing. LLM extraction of the CV misses skills (one designer CV has 19 graph skills, including 'golf' and 'skiing', but not Photoshop or Microsoft Office, which its text lists), so the gap is false; the critic checks sentences against the facts, not the CV, so it passes. Faithful to the graph is not the same as true to the CV.

Round 1 of the ratings was invalidated (CV/posting text truncated for the raters; D45).

Tiers are a provisional corpus proxy (resume endorsement thresholds), not learning difficulty. Raters are rater_A and rater_B (D42).
