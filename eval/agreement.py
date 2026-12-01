"""Rater agreement on the top 20 jobs of 4 public resumes (Phase 10, steps 4-7; D41-D43).

  python -m eval.agreement --make     # 4 resumes x top-20 cascade jobs -> missing jobs into the graph ->
                                      #   system tier + explanation per pair -> items, blind sheet, rater packets
  python -m eval.agreement --judge    # gpt-5-mini (Azure) and gpt-oss-120b (Voyager) rate the same sheet
  python -m eval.agreement --score    # kappa analysis -> eval/results/agreement.json / .md
  python -m eval.agreement --plot     # top-20 dot plot -> eval/results/figs/top20_dotplot.png

Every rater (rater_A, rater_B, the two judges) sees the same text per item, the CV, the posting and the
explanation, and answers the same RUBRIC. rater_A and rater_B work independently, blind to each other, to
the system tier and to the judges. Rules and tests: Phase 10 addendum of eval/STATS_PLAN.md (pre-registered).
Public Kaggle data only.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

DIR = Path("data/processed/annotation/agreement")
ITEMS = Path("data/processed/annotation/agreement_items.csv")       # includes system outputs (not for raters)
SHEET = DIR / "sheet.csv"                                           # blind: item_id, cv, job, explanation
RATINGS = Path("data/processed/annotation/agreement_ratings.csv")   # long: item_id, rater, fit, tier, quality
RESULTS = Path("eval/results/agreement.json")
REPORT = Path("eval/results/agreement.md")
FIG = Path("eval/results/figs/top20_dotplot.png")
SEED = 573
N_RESUMES, TOP = 4, 20
JOB_CHARS, CV_CHARS = 16000, 8000      # full texts (D49; was 5000/6000)
EXPLAINER = ("asu", "gpt-oss-120b")
JUDGES = {"gpt-5-mini": ("azure", "gpt-5-mini"), "gpt-oss-120b": ("asu", "gpt-oss-120b")}
RATERS = ["rater_A", "rater_B"]
TIER_ORD = {"E": 0, "M": 1, "H": 2}
DELTA = 0.10
B = 2000

RUBRIC = """Rate how well this CV matches this job posting. Judge only what the CV and the posting state
(qualifications, skills, experience, education), not location, salary or company preference.

1. fit (0, 1 or 2)
   2 = strong fit: the CV meets most of the posting's required qualifications.
   1 = partial fit: relevant, but with clear gaps in required qualifications.
   0 = not a fit: a different field or most requirements are not met.
2. tier (E, M or H): how far the candidate is from this job's stated requirements.
   E = Easy: the CV already shows (nearly) everything the posting requires; at most minor gaps.
   M = Medium: some requirements are missing, but they are common or learnable skills, or the posting's
       requirements are too vague to tell.
   H = Hard: large gaps, missing specialised or uncommon required skills, or a big jump in seniority or field.
3. quality (1-5) of the explanation shown: is it understandable, and is every claim it makes supported by the
   CV and the posting?
   5 = clear and fully supported, covers the main strengths and gaps
   4 = clear and supported, minor omissions
   3 = partly useful: vague, or misses important strengths or gaps
   2 = confusing, or contains a claim the texts do not support
   1 = empty, wrong or misleading
   (An empty explanation gets 1.)"""

JUDGE_PROMPT = RUBRIC + """

=== CV ===
{cv}

=== JOB POSTING ({title}) ===
{job}

=== EXPLANATION SHOWN TO THE USER ===
{explanation}

Reply JSON {{"fit": 0|1|2, "tier": "E"|"M"|"H", "quality": 1-5}}."""


# ---------------------------------------------------------------- make (step 4)

def pick_resumes() -> list[str]:
    from graph.skill_stats import doc_skills
    r = pd.read_parquet("data/processed/resumes.parquet", columns=["doc_id", "category", "text"]).set_index("doc_id")
    ids = Path("data/processed/profiles_public.txt").read_text().split()
    ok = [i for i in ids if len(doc_skills(r.at[i, "text"])) >= 3]
    out, cats = [], set()
    for i in np.random.default_rng(SEED).permutation(ok):
        if r.at[i, "category"] not in cats:
            out.append(str(i))
            cats.add(r.at[i, "category"])
        if len(out) == N_RESUMES:
            break
    return out


def add_jobs_to_graph(job_ids: list[str], workers: int = 4) -> list[str]:
    """Like agents.harness.ensure_jobs_in_graph, with parallel extraction (public postings, extract_job route)."""
    from agents.harness import corpus_for, normalizers
    from extraction import llm
    from graph.build import Builder, driver
    from router.router import get_router
    with driver().session() as s:
        have = {r["j"] for r in s.run("MATCH (j:JobPosting) WHERE j.job_id IN $ids RETURN j.job_id AS j", ids=job_ids)}
    missing = [j for j in job_ids if j not in have]
    if not missing:
        return []
    c = corpus_for(missing[0])

    def one(j):
        m = c.meta.iloc[c.pos[j]]
        parsed, stats = llm.extract_document(get_router(), j, "JobPosting", c.text[c.pos[j]], private=False,
                                             title=m["title"], company=m["company"])
        return {"parsed": parsed.model_dump(mode="json"), "stats": stats}, \
               {"doc_id": j, "source": m["source"], "text": c.text[c.pos[j]], "doc_type": "JobPosting"}

    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(one, missing))
    norm, occ = normalizers()
    b = Builder(pd.DataFrame([d for _, d in got]), norm, occ)
    b.public = {"kaggle_linkedin_postings"}
    for r, _ in got:
        b.add_doc(r)
    b.finalize()
    b.g.write(driver())
    return missing


def make(workers: int = 4):
    from agents.explainer import bundle, llm_explanation
    from ranking import live
    from ranking.cascade import Corpus, cv_query
    from ranking.difficulty import report
    from ranking.graph_features import GraphView
    from router.router import get_router
    DIR.mkdir(parents=True, exist_ok=True)
    resumes = pick_resumes()
    print("resumes:", resumes)
    jobs, cvs = Corpus("jobs"), Corpus("cvs")
    gv = GraphView()
    ranked = {cid: live.rank(cv_query(cid, cvs), jobs, gv, k=TOP, rerank=40) for cid in resumes}
    all_jobs = sorted({r["doc_id"] for v in ranked.values() for r in v["results"]})
    added = add_jobs_to_graph(all_jobs, workers)
    print(f"added {len(added)} postings to the graph")
    gv = GraphView()
    router = get_router()
    pairs = [(cid, r) for cid in resumes for r in ranked[cid]["results"]]

    def one(p):
        cid, r = p
        jid = r["doc_id"]
        rep = report(cvs.text[cvs.pos[cid]], jobs.text[jobs.pos[jid]], cid, jid, gv)
        facts = bundle(cid, jid)
        ex = llm_explanation(router, cid, jid, facts, private=False, provider=EXPLAINER[0], model=EXPLAINER[1],
                             critic_provider=EXPLAINER[0], critic_model=EXPLAINER[1])
        return {"cv_id": cid, "job_id": jid, "rank": r["rank"], "score": r["score"], "title": r.get("title", ""),
                "company": r.get("company", ""), "system_tier": rep.tier, "basis": rep.basis,
                "coverage": rep.coverage, "required_coverage": rep.required_coverage,
                "n_requirements": len(rep.items), "n_facts": len(facts),
                "explanation": " ".join(s["text"] for s in ex.sentences),
                "explanation_json": json.dumps(ex.to_dict()), "report_json": json.dumps(rep.to_dict())}

    with ThreadPoolExecutor(workers) as exe:
        rows = list(exe.map(one, pairs))
    df = pd.DataFrame(rows)
    order = np.random.default_rng(SEED).permutation(len(df))
    df["item_id"] = [f"i{n + 1:02d}" for n in np.argsort(order)]       # random ids: rank order is hidden
    df.to_csv(ITEMS, index=False)
    sheet = df[["item_id", "cv_id", "job_id", "title", "explanation"]].sort_values("item_id")
    sheet.to_csv(SHEET, index=False)
    write_packets(sheet)
    print(df["system_tier"].value_counts().to_dict(), f"-> {ITEMS}, {SHEET}")


def texts(cv_id: str, job_id: str) -> tuple[str, str, str]:
    cvt = pd.read_parquet("data/processed/resumes.parquet", columns=["doc_id", "text"]).set_index("doc_id")["text"]
    jb = pd.read_parquet("data/processed/jobs.parquet", columns=["doc_id", "title", "company", "text"]).set_index("doc_id")
    return cvt[cv_id][:CV_CHARS], jb.at[job_id, "text"][:JOB_CHARS], f"{jb.at[job_id, 'title']} at {jb.at[job_id, 'company']}"


def wrap(text: str, width: int = 300) -> str:
    """Hard-wrap long lines: file viewers truncate lines past 2,000 characters (round 1 lost text that way)."""
    import textwrap
    return "\n".join(textwrap.fill(line, width) if len(line) > width else line for line in str(text).splitlines())


def write_packets(sheet: pd.DataFrame):
    """One markdown packet per resume (rubric, CV, its 20 items in item-id order) for the raters."""
    cvt = pd.read_parquet("data/processed/resumes.parquet", columns=["doc_id", "text"]).set_index("doc_id")["text"]
    jb = pd.read_parquet("data/processed/jobs.parquet", columns=["doc_id", "title", "company", "text"]).set_index("doc_id")
    for n, (cid, g) in enumerate(sheet.groupby("cv_id", sort=True)):
        parts = [f"# Rating packet {n + 1}\n\n## Rubric\n\n{RUBRIC}\n\n## CV\n\n{wrap(cvt[cid][:CV_CHARS])}\n\n(end of CV)\n"]
        for _, r in g.sort_values("item_id").iterrows():
            parts.append(f"\n---\n\n## Item {r['item_id']}: {jb.at[r['job_id'], 'title']} at {jb.at[r['job_id'], 'company']}\n\n"
                         f"### Posting\n\n{wrap(jb.at[r['job_id'], 'text'][:JOB_CHARS])}\n\n"
                         f"### Explanation shown\n\n{wrap(r['explanation']) if isinstance(r['explanation'], str) and r['explanation'] else '(empty)'}\n")
        (DIR / f"packet_{n + 1}.md").write_text("".join(parts))


def remake(workers: int = 4):
    """After the D46 explainer fix: new explanations for the same 80 items (same ids, jobs, system tiers)."""
    from agents.explainer import bundle, cv_text_for, enrich, llm_explanation
    from router.router import get_router
    router = get_router()
    df = pd.read_csv(ITEMS)

    def one(r):
        cv = cv_text_for(r["cv_id"])
        facts = bundle(r["cv_id"], r["job_id"], cv_text=cv)
        facts = enrich(router, facts, r["job_id"], cv, private=False, provider=EXPLAINER[0], model=EXPLAINER[1],
                       candidate_id=r["cv_id"])  # D47-D49
        ex = llm_explanation(router, r["cv_id"], r["job_id"], facts, private=False, provider=EXPLAINER[0],
                             model=EXPLAINER[1], critic_provider=EXPLAINER[0], critic_model=EXPLAINER[1], cv_text=cv)
        return " ".join(s["text"] for s in ex.sentences), json.dumps(ex.to_dict()), len(facts)

    with ThreadPoolExecutor(workers) as exe:
        out = list(exe.map(one, [r for _, r in df.iterrows()]))
    df["explanation"], df["explanation_json"], df["n_facts"] = zip(*out)
    df.to_csv(ITEMS, index=False)
    sheet = df[["item_id", "cv_id", "job_id", "title", "explanation"]].sort_values("item_id")
    sheet.to_csv(SHEET, index=False)
    write_packets(sheet)
    print("remade", len(df), "explanations; empty:", int((df["explanation"].fillna("") == "").sum()))


# ---------------------------------------------------------------- judges (step 5)

def judge(workers: int = 4):
    from router.router import get_router
    router = get_router()
    sheet = pd.read_csv(SHEET, dtype=str).fillna("")

    def one(args):
        name, (prov, model), r = args
        cv, job, title = texts(r["cv_id"], r["job_id"])
        prompt = JUDGE_PROMPT.format(cv=cv, job=job, title=title, explanation=r["explanation"] or "(empty)")
        for attempt in range(3):
            try:
                v = json.loads(router.chat("judge_relevance", [{"role": "user", "content": prompt}], private=False,
                                           provider=prov, model=model, run=attempt, max_tokens=300).text)
                fit, tier, q = int(v["fit"]), str(v["tier"]).strip().upper()[:1], int(v["quality"])
                if fit in (0, 1, 2) and tier in TIER_ORD and 1 <= q <= 5:
                    return {"item_id": r["item_id"], "rater": name, "fit": fit, "tier": tier, "quality": q}
            except Exception as e:      # noqa: BLE001 - retried, then recorded as missing
                err = type(e).__name__
        return {"item_id": r["item_id"], "rater": name, "fit": None, "tier": None, "quality": None}

    jobs = [(n, pm, r) for n, pm in JUDGES.items() for _, r in sheet.iterrows()]
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(one, jobs))
    df = pd.DataFrame(out)
    old = pd.read_csv(RATINGS, dtype=str) if RATINGS.exists() else pd.DataFrame(columns=df.columns)
    old = old[~old["rater"].isin(JUDGES)]
    pd.concat([old, df.astype(str)]).to_csv(RATINGS, index=False)
    print(df.groupby("rater")["fit"].apply(lambda s: s.notna().sum()).to_dict(), "judged ->", RATINGS)


def collect_raters():
    """rater_A.csv / rater_B.csv (item_id, fit, tier, quality) in DIR -> merged into RATINGS."""
    frames = []
    for name in RATERS:
        for f in sorted(DIR.glob(f"{name}.csv")) + sorted(DIR.glob(f"{name}_p*.csv")):   # whole sheet or per packet
            d = pd.read_csv(f, dtype=str)
            d.columns = [c.strip() for c in d.columns]
            d = d.apply(lambda s: s.str.strip())
            d["rater"] = name
            frames.append(d[["item_id", "rater", "fit", "tier", "quality"]])
    old = pd.read_csv(RATINGS, dtype=str) if RATINGS.exists() else pd.DataFrame(columns=["item_id", "rater"])
    old = old[~old["rater"].isin(RATERS)]
    pd.concat([old, *frames]).to_csv(RATINGS, index=False)


# ---------------------------------------------------------------- score (step 6)

def _k(a, b, weights):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2 or (len(set(a)) == 1 and len(set(b)) == 1):
        return np.nan
    return cohen_kappa_score(a, b, weights=weights, labels=sorted(set(a) | set(b)))


def wide() -> pd.DataFrame:
    items = pd.read_csv(ITEMS)
    r = pd.read_csv(RATINGS, dtype=str).dropna(subset=["fit"])
    r = r[r["fit"].isin(["0", "1", "2", "0.0", "1.0", "2.0"])]
    r["fit"] = r["fit"].astype(float).astype(int)
    r["quality"] = r["quality"].astype(float).astype(int)
    r["tier"] = r["tier"].map(TIER_ORD)
    w = r.pivot_table(index="item_id", columns="rater", values=["fit", "tier", "quality"], aggfunc="first")
    w.columns = [f"{c}:{who}" for c, who in w.columns]
    items["tier:system"] = items["system_tier"].str[0].map(TIER_ORD)
    return items.merge(w, left_on="item_id", right_index=True, how="left")


def _boot(df, fn, cluster=True, n=B, seed=SEED):
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby("cv_id")}
    keys = list(groups)
    out = []
    for _ in range(n):
        if cluster:
            s = pd.concat([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        else:
            s = df.iloc[rng.integers(0, len(df), len(df))]
        out.append(fn(s))
    return np.array(out, dtype=float)


def _ci(boots):
    lo, hi = np.nanquantile(boots, [0.025, 0.975]) if np.isfinite(boots).any() else (np.nan, np.nan)
    return [None if not np.isfinite(lo) else round(float(lo), 3), None if not np.isfinite(hi) else round(float(hi), 3)]


def _r(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def kappas(df, crit, a, b) -> dict:
    ca, cb = f"{crit}:{a}", f"{crit}:{b}"
    d = df.dropna(subset=[ca, cb])
    out = {"n": int(len(d))}
    for name, w in (("cohen", None), ("weighted_quadratic", "quadratic")):
        fn = lambda s, w=w: _k(s[ca], s[cb], w)
        out[name] = {"kappa": _r(fn(d)), "ci_cluster": _ci(_boot(d, fn)), "ci_item": _ci(_boot(d, fn, cluster=False))}
    out["raw_agreement"] = _r((d[ca] == d[cb]).mean())
    return out


def judge_vs_raters(df, crit, j) -> dict:
    cols = [f"{crit}:{x}" for x in (*RATERS, j)]
    d = df.dropna(subset=cols)

    def delta(s):
        kj = np.nanmean([_k(s[f"{crit}:{j}"], s[f"{crit}:{r}"], "quadratic") for r in RATERS])
        return kj - _k(s[cols[0]], s[cols[1]], "quadratic")

    boots = _boot(d, delta)
    lo = _ci(boots)[0]
    verdict = ("exceeds" if lo is not None and lo > 0 else "matches" if lo is not None and lo > -DELTA
               else "does not match / inconclusive")
    return {"n": int(len(d)), "delta": _r(delta(d)), "ci_cluster": _ci(boots), "ci_item": _ci(_boot(d, delta, cluster=False)),
            "verdict": verdict, "margin": DELTA}


def per_tier(df) -> dict:
    d = df.dropna(subset=["fit:rater_A", "fit:rater_B"]).copy()
    d["mean_fit"] = d[["fit:rater_A", "fit:rater_B"]].mean(1)
    d["both_relevant"] = ((d["fit:rater_A"] >= 1) & (d["fit:rater_B"] >= 1)).astype(float)
    qcols = [c for c in ("quality:rater_A", "quality:rater_B") if c in d]
    d["mean_quality"] = d[qcols].mean(1)
    out = {}
    for t, g in d.groupby("system_tier"):
        out[t] = {"n": int(len(g)),
                  "mean_rater_fit": _r(g["mean_fit"].mean()), "mean_rater_fit_ci": _ci(_boot(g, lambda s: s["mean_fit"].mean(), cluster=False)),
                  "precision_both_fit_ge1": _r(g["both_relevant"].mean()),
                  "mean_explanation_quality": _r(g["mean_quality"].mean()),
                  "mean_rank": _r(g["rank"].mean())}
    rho = spearmanr(d["tier:system"], d["mean_fit"])
    out["spearman_tier_vs_mean_fit"] = {"rho": _r(rho.statistic), "p": _r(rho.pvalue), "n": int(len(d))}
    return out


REASONS = {   # diagnostic coding of the raters' free-text reasons (quality <= 3); one reason can hit several
    "false gap: says the CV lacks a skill it lists": r"(lack|does not mention|not mention|has no|not on the cv|not listed|no [a-z/&]+ ).*(but|though|yet|although|all of which|despite)",
    "experience years overstated / misattributed": r"years",
    "wrong or invented skill (normalization error)": r"fabricated|not in the posting|not a posting requirement|not ask for|visual estimator",
    "misses a real gap or strength": r"misses|ignores|omits",
    "confusing citations / vague": r"bracket|citation|confusing|clutter|vague",
}


def reasons() -> dict:
    import re as _re
    frames = [pd.read_csv(f, dtype=str) for f in sorted(DIR.glob("rater_*_p*.csv"))]
    d = pd.concat(frames)
    d = d[d["quality"].astype(int) <= 3]
    t = d["reason"].fillna("").str.lower()
    return {"low_quality_ratings": int(len(d)), "of": int(sum(len(f) for f in frames)),
            "share": {k: round(float(t.map(lambda x: bool(_re.search(p, x))).mean()), 3) for k, p in REASONS.items()}}


STAGES = [("before fixes", Path("data/processed/annotation/agreement_ratings_prefix.csv")),
          ("after fix 1 (D46)", Path("data/processed/annotation/agreement_ratings_fix1.csv")),
          ("after fix 2 (D47)", Path("data/processed/annotation/agreement_ratings_fix2.csv")),
          ("after fix 3 (D48)", Path("data/processed/annotation/agreement_ratings_fix3.csv")),
          ("after fix 4 (D49)", Path("data/processed/annotation/agreement_ratings_fix4.csv"))]
PREFIX_RATINGS = STAGES[0][1]


def before_after() -> dict | None:
    """Post-hoc (D46): explanation quality before vs. after the explainer fix, same items, mean of rater_A/B."""
    if not PREFIX_RATINGS.exists():
        return None
    from scipy.stats import wilcoxon

    def per_item(path, who):
        r = pd.read_csv(path, dtype=str)
        r = r[r["rater"].isin(who)].dropna(subset=["quality"])
        return r.assign(q=r["quality"].astype(float)).groupby("item_id")["q"].mean()

    out = {}
    for stage, path in STAGES:
        if not path.exists():
            continue
        for name, who in (("raters", RATERS), *((j, [j]) for j in JUDGES)):
            a, b = per_item(path, who), per_item(RATINGS, who)
            both = pd.concat([a.rename("before"), b.rename("after")], axis=1).dropna()
            if len(both) < 5 or (both["after"] == both["before"]).all():
                continue
            w = wilcoxon(both["after"], both["before"])
            out[f"{name} vs {stage}"] = {"n": int(len(both)), "before": _r(both["before"].mean()),
                                          "after": _r(both["after"].mean()),
                                          "improved_items": int((both["after"] > both["before"]).sum()),
                                          "worse_items": int((both["after"] < both["before"]).sum()),
                                          "wilcoxon_p": _r(w.pvalue)}
    return out or None


def score() -> dict:
    collect_raters()
    df = wide()
    raters = [r for r in RATERS if f"fit:{r}" in df]
    judges = [j for j in JUDGES if f"fit:{j}" in df]
    out = {"items": int(len(df)), "resumes": int(df["cv_id"].nunique()), "raters": raters, "judges": judges,
           "rule": "Phase 10 addendum, eval/STATS_PLAN.md (pre-registered 2026-11-29)",
           "system_tier_counts": df["system_tier"].value_counts().to_dict(),
           "coverage_undefined": int(df["coverage"].isna().sum())}
    for subset, d in (("all", df), ("coverage_defined", df[df["coverage"].notna()])):
        res = {}
        for crit in ("fit", "tier", "quality"):
            c = {}
            if len(raters) == 2:
                c["rater_A-rater_B"] = kappas(d, crit, *RATERS)
            for j in judges:
                for r in raters:
                    c[f"{j}-{r}"] = kappas(d, crit, j, r)
                if len(raters) == 2:
                    c[f"{j}_vs_inter_rater"] = judge_vs_raters(d, crit, j)
            if len(judges) == 2:
                c["judge-judge"] = kappas(d, crit, *judges)
            if crit == "tier":
                for r in raters + judges:
                    c[f"system-{r}"] = kappas(d, crit, "system", r)
            res[crit] = c
        if len(raters) == 2:
            res["per_system_tier"] = per_tier(d)
        out[subset] = res
    ba = before_after()
    if ba:
        out["before_after_fix"] = ba
    if all("reason" in pd.read_csv(f, nrows=1).columns for f in DIR.glob("rater_*_p*.csv")):
        out["explanation_problems"] = reasons()
    RESULTS.write_text(json.dumps(out, indent=1, default=float))
    REPORT.write_text(markdown(out))
    return out


def markdown(o: dict) -> str:
    def k(x):
        if not x or x.get("weighted_quadratic", {}).get("kappa") is None:
            return "n/a"
        w = x["weighted_quadratic"]
        lo, hi = w["ci_cluster"]
        return f"{w['kappa']:.2f} [{lo}, {hi}] (Cohen {x['cohen']['kappa']}, raw {x['raw_agreement']}, n={x['n']})"

    L = ["# Rater agreement on the top-20 jobs (Phase 10)", "",
         f"{o['items']} items = {o['resumes']} public Kaggle resumes x top 20 cascade jobs. Raters: "
         f"{', '.join(o['raters'])} (independent, blind); judges: {', '.join(o['judges'])}. "
         f"Quadratic-weighted kappa with 95% cluster-bootstrap CI over resumes (4 clusters: coarse). "
         f"System tiers: {o['system_tier_counts']} ({o['coverage_undefined']} with undefined coverage).", ""]
    a = o["all"]
    for crit in ("fit", "tier", "quality"):
        L += [f"## {crit}", "", "| Pair | weighted kappa [95% CI] |", "|---|---|"]
        for pair, v in a[crit].items():
            if "_vs_" in pair:
                continue
            L.append(f"| {pair} | {k(v)} |")
        L.append("")
        for pair, v in a[crit].items():
            if "_vs_" in pair:
                L.append(f"- **{pair.replace('_vs_inter_rater', '')} vs. inter-rater:** delta = {v['delta']} "
                         f"{v['ci_cluster']} -> **{v['verdict']}** (margin -{v['margin']})")
        L.append("")
    if "per_system_tier" in a:
        L += ["## Quality per system tier", "", "| Tier | n | mean rater fit [CI] | both raters fit >= 1 | explanation quality | mean rank |",
              "|---|---|---|---|---|---|"]
        for t in ("Easy", "Medium", "Hard"):
            v = a["per_system_tier"].get(t)
            if v:
                L.append(f"| {t} | {v['n']} | {v['mean_rater_fit']} {v['mean_rater_fit_ci']} | {v['precision_both_fit_ge1']} | "
                         f"{v['mean_explanation_quality']} | {v['mean_rank']} |")
        s = a["per_system_tier"]["spearman_tier_vs_mean_fit"]
        L += ["", f"Spearman(tier, mean rater fit) = {s['rho']} (p = {s['p']}, n = {s['n']}).", ""]
    d = o.get("coverage_defined", {})
    if d.get("tier"):
        L += ["## Sensitivity: items with defined coverage", ""]
        for pair, v in d["tier"].items():
            if pair.startswith("system-"):
                L.append(f"- tier {pair}: {k(v)}")
        L.append("")
    ba = o.get("before_after_fix")
    if ba:
        L += ["## Explanation quality: current explainer vs. earlier versions (D46-D50, post-hoc)", "",
              "| Rated by, compared with | n | earlier | current | items better / worse | Wilcoxon p |", "|---|---|---|---|---|---|"]
        L += [f"| {k} | {v['n']} | {v['before']} | {v['after']} | {v['improved_items']} / {v['worse_items']} | {v['wilcoxon_p']} |"
              for k, v in ba.items()]
        L.append("")
    ep = o.get("explanation_problems")
    if ep:
        L += ["## Why explanation quality is low", "",
              f"{ep['low_quality_ratings']} of {ep['of']} ratings gave quality <= 3. Share of those reasons that mention each problem "
              "(keyword coding of the raters' free text; one reason can mention several):", ""]
        L += [f"- {k}: {v:.0%}" for k, v in ep["share"].items()]
        L += ["", "Root cause of the false gaps (before the fix): the explainer's gap facts come from the graph, where a required skill "
              "with no HAS_SKILL edge from the CV counts as missing. LLM extraction of the CV misses skills (one designer "
              "CV has 19 graph skills, including 'golf' and 'skiing', but not Photoshop or Microsoft Office, which its "
              "text lists), so the gap is false; the critic checks sentences against the facts, not the CV, so it passes. "
              "Faithful to the graph is not the same as true to the CV.", ""]
    L += ["Round 1 of the ratings was invalidated (CV/posting text truncated for the raters; D45).", "",
          "Tiers are a provisional corpus proxy (resume endorsement thresholds), not learning difficulty. "
          "Raters are rater_A and rater_B (D42)."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- dot plot (step 7)

def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = wide()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    colors = {"Easy": "#2a9d8f", "Medium": "#e9c46a", "Hard": "#e76f51"}
    cvs = sorted(df["cv_id"].unique())
    cats = pd.read_parquet("data/processed/resumes.parquet", columns=["doc_id", "category"]).set_index("doc_id")["category"]
    fig, axes = plt.subplots(1, len(cvs), figsize=(4 * len(cvs), 6.5), sharey=True)
    for ax, cid in zip(np.atleast_1d(axes), cvs):
        g = df[df["cv_id"] == cid].sort_values("rank")
        rcols = [c for c in ("fit:rater_A", "fit:rater_B") if c in g]
        if rcols:
            mean = g[rcols].mean(1)
            lo, hi = g[rcols].min(1), g[rcols].max(1)
            ax.hlines(g["rank"], lo, hi, color="#bbbbbb", lw=2, zorder=1)
            ax.scatter(mean, g["rank"], c=g["system_tier"].map(colors), s=70, edgecolor="black", zorder=3)
        for j, m in (("gpt-5-mini", "x"), ("gpt-oss-120b", "D")):
            if f"fit:{j}" in g:
                ax.scatter(g[f"fit:{j}"] + (0.08 if m == "x" else -0.08), g["rank"], marker=m, s=22,
                           facecolor="none" if m == "D" else "#333333", edgecolor="#333333", zorder=2)
        ax.set_title(f"{cats.get(cid, '')} ({cid})", fontsize=10)
        ax.set_xlim(-0.3, 2.3)
        ax.set_xticks([0, 1, 2], ["0 not", "1 partial", "2 strong"])
        ax.grid(axis="x", alpha=0.3)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_ylim(20.7, 0.3)
    ax0.set_yticks(range(1, 21))
    ax0.set_ylabel("cascade rank")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=c, markeredgecolor="black", label=f"system {t}")
               for t, c in colors.items()]
    handles += [Line2D([], [], color="#bbbbbb", lw=2, label="rater_A-rater_B range"),
                Line2D([], [], marker="x", ls="", color="#333333", label="gpt-5-mini"),
                Line2D([], [], marker="D", ls="", markerfacecolor="none", markeredgecolor="#333333", label="gpt-oss-120b")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False)
    fig.suptitle("Top-20 jobs per resume: mean rater fit (dot), colour = system tier (provisional corpus proxy)")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(FIG, dpi=150)
    print("->", FIG)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--remake", action="store_true", help="regenerate explanations only (after the D46 fix)")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.make:
        make()
    if a.remake:
        remake()
    if a.judge:
        judge()
    if a.score:
        print(json.dumps(score(), indent=1, default=float)[:4000])
    if a.plot:
        plot()
