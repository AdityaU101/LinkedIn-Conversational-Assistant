# Statistical Analysis Plan (pre-registered, frozen 2026-10-28)

Written before any results, in response to the proposal feedback: *"consider adding details on which statistical significance tests will be used to compare the performance of the open weight models against the proprietary baseline."* Changing anything here after results exist requires a logged decision. Settings are mirrored in `config.yaml` → `stats`.

## Protocol
- **Significance level:** α = 0.05, two-sided. Every result reports a **95% CI and an effect size**, not just a p-value.
- **Paired design:** all models run on the same frozen test items (`eval/frozen/test_sets.json`). The unit of analysis is the item: document (150), CV profile (40), or explanation (60).
- **Multiple comparisons:** Holm–Bonferroni within each family. Family A is open models × task vs. the proprietary baseline (RQ1). Family B is the R4 ablations.
- **LLM non-determinism:** temperature 0 and 3 runs per model. Report mean ± SD across runs, and test on the per-item mean.
- **Non-inferiority (RQ1, RQ2):** margins are δ = 3 F1 points (extraction) and δ = 0.02 nDCG@10 (ranking). A model is *non-inferior* if the lower bound of the 95% paired-bootstrap CI of (open − proprietary) is above −δ. A non-significant difference is never reported as equivalence.
- **Resampling:** 10,000 bootstrap resamples and 10,000 permutations, with seed 573.

## Tests by comparison

| Comparison | Metric / unit | Test | CI & effect size |
|---|---|---|---|
| Each open model vs. proprietary (extraction) | Micro-F1 per doc | Paired bootstrap + approximate randomization | 95% CI of ΔF1; non-inferiority δ = 3 |
| Entity-level errors, open vs. proprietary | Correct/incorrect per gold entity | McNemar (exact if < 25 discordant) | Discordant-pair odds ratio |
| LLM vs. CRF (target +10 F1) | F1 per doc | Paired bootstrap | Target met only if the CI lower bound is ≥ +10 |
| LoRA vs. zero-shot teacher | F1 per doc | Paired bootstrap, non-inferiority δ = 3 | 95% CI of ΔF1 |
| Ontology vs. free-form SPO | Duplicate-node rate; nDCG@10 per profile | Two-proportion z-test + bootstrap; Wilcoxon signed-rank | CI of Δ; rank-biserial r |
| Cascade vs. BM25 (target +15%); ablations; open vs. proprietary | nDCG@10, MRR, P@5 per profile | Paired randomization test (`ranx`), paired t-test as a check | 95% bootstrap CI; Cohen's d_z |
| Explanation faithfulness, open vs. proprietary | Faithful yes/no per explanation | McNemar; Wilson CI vs. ≥ 0.95 | Wilson 95% CI |
| Latency | Seconds per call (paired per doc) | Wilcoxon signed-rank; bootstrap CI for p50/p95 | Hodges–Lehmann shift |
| Cost | $/1K docs | From router logs; bootstrap CI over docs | Ratio vs. proprietary |
| User study A/B (within-subject) | 1–5 Likert per user | Wilcoxon signed-rank; one-sample Wilcoxon vs. 4.0 | Rank-biserial r; bootstrap CI of mean |
| Annotation agreement | Doubly-labeled items | Cohen's κ (solo fallback: intra-annotator κ on a 30-doc re-label) | κ with 95% CI |
| Dedupe precision (target ≥ 0.95) | 200 hand-checked pairs | Wilson CI | Wilson 95% CI |

## Power
With 40 paired profiles, a paired test at α = 0.05 has about 80% power to detect an effect of d_z ≈ 0.45. Smaller differences are reported as "not detected" with their CI, and only the non-inferiority result can support an equivalence claim.

## Phase 10 addendum: skill tiers and rater agreement (pre-registered 2026-11-29, before any rating; D41–D43)
Post-submission work. Fixed before any item was rated. The code that applies each rule is named in brackets.

**Skill tiers** [`graph/skill_stats.py`]
- Vocabulary: a fixed pilot list of 110 O\*NET tools, matched as exact text spans. Cohort: Kaggle resumes from the train split that mention at least one vocabulary skill. Job demand comes from the working-set train postings and is reported separately.
- Model: a regularized joint Rasch fit (λ = 0.1). Uncertainty comes from 200 bootstrap refits over duplicate clusters (seed 573), and failed refits are logged and excluded.
- A skill is **placed** if it has at least 20 mentions, at least 20 non-mentions, and a bootstrap SE(b) of 0.5 or less. Placed skills are split into **lower / middle / higher** tiers at the tertiles of b. All other skills are unplaced. These tiers are a "provisional corpus proxy", not learning difficulty.
- Reported next to the tiers: the Spearman correlation between b and rarity (the prevalence baseline).

**System Easy/Medium/Hard** [`ranking/difficulty.py`]
- Requirements: the vocabulary tools found in the posting text, plus any of the posting's extracted graph requirement skills that are canonical O\*NET tools (`onet:tool:*`). Free-text skills and generic O\*NET skills are excluded. *Revision (2026-11-29, after a dry run that looked at system outputs only and before any rating):* the first version also counted free-text skills such as "teamwork". Exact-id matching then failed on almost all of them, so 63 of 80 items came out Hard.
- Coverage = Σ w·(explicit match) / Σ w, with w = 2 for Required and 1 for Preferred.
- **Hard** if coverage < 0.40, or if a Required gap is a higher-tier or rare skill (a rare skill is a vocabulary tool with fewer than 20 resume mentions).
- **Easy** if coverage ≥ 0.75 and the pair is not Hard.
- **Medium** otherwise, which includes pairs with undefined coverage (no skill requirements found). Those pairs are flagged and also analysed separately.

**Items** [`eval/agreement.py --make`]
- Resumes: from `profiles_public.txt` (public Kaggle test resumes), keep those that mention at least 3 vocabulary skills. Draw 4 with `numpy.random.default_rng(573)`, at most one per category.
- Jobs: each resume's top 20 from the live cascade (`ranking.live.rank`, k = 20, rerank = 40). That gives 80 items.
- Explanations: written by the LLM explainer on Voyager `gpt-oss-120b`, with the critic on the same model. Public data only.

**Ratings** (one sheet, the same rubric for every rater; `RUBRIC` in `eval/agreement.py`)
- Criteria:
  * fit: 0 = not a fit, 1 = partial, 2 = strong.
  * tier: E/M/H, how far the CV is from the job's stated requirements.
  * explanation quality: 1–5, understandable and supported by the CV and job text.
- Raters: `rater_A` and `rater_B` rate independently. Each is blind to the other and to the system tier and judge outputs.
- Judges: `gpt-5-mini` (Azure) and `gpt-oss-120b` (Voyager) each rate once, on the same items and rubric. The system contributes its tier only.

**Analysis** [`eval/agreement.py --score`]
- Per criterion and per rater pair: Cohen's κ (unweighted) and quadratic-weighted κ (primary, because the scales are ordinal).
- 95% CIs: the primary CIs come from a cluster bootstrap over the 4 resumes (B = 2000), which is coarse with only 4 clusters. A secondary CI comes from an item-level bootstrap.
- **Judge vs. inter-rater:** Δ = mean(κ(J, A), κ(J, B)) − κ(A, B), using quadratic-weighted κ, with a paired cluster-bootstrap 95% CI.
  * "Matches" if the CI lower bound is > −0.10 (δ = 0.10).
  * "Exceeds" if the lower bound is > 0.
  * Otherwise "does not match / inconclusive".
  * Fit is the primary criterion. Tier and quality are secondary.
- **System tier vs. each rater:** weighted κ, with the same CIs.
- **Quality per system tier:**
  * mean rater fit (A and B averaged), with a bootstrap CI;
  * precision = share of items both raters rate fit ≥ 1;
  * mean explanation quality;
  * Spearman correlation between the tier order (Easy < Medium < Hard) and mean rater fit, where a negative value is expected.
- **Sensitivity check:** the same analysis restricted to items with defined coverage.
- **Round 1 invalidated (2026-11-29):** in the first rating packets, each CV and posting sat on one long line. The raters' file viewer truncated those lines at 2,000 characters, so 3 of 4 CVs and 30 of 80 postings were cut short for rater_A and rater_B (the judges received the full text). The packets were re-written with wrapped lines, and the content was checked to be identical. All 80 items were re-rated by new blind raters, who had to confirm they had seen the CV's last words. Each rater now also gives a short reason when explanation quality is 3 or lower; this is diagnostic only and does not enter the analysis. The round-1 files are kept in `data/processed/annotation/agreement/round1_truncated/` and are not analysed. The rubric, items, tests and margin are unchanged.
