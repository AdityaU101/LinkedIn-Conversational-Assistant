"""Skill x document matrices and Rasch endorsement tiers (Phase 10, steps 1-2; D41, D43).

Follows the JobAgent student guide (`Skills_Partial_Orders_GNN_Student_Guide_9837.pdf`, sections 02-03, code A).

  python -m graph.skill_stats            # matrices -> Rasch fit + 200 group-bootstrap refits -> tiers
                                         #   -> eval/results/skill_tiers.json

* Vocabulary: a fixed pilot vocabulary of ~110 O*NET 31.0 tools (`VOCAB`), matched as exact text spans with
  word boundaries. The CRF skill ids are too sparse and noisy for this (median 1 per Kaggle resume, with false
  hits such as "analyze" or "reduce"), and ambiguous words ("word", "access", "outlook") only count next to
  another office tool. Every match keeps its span, so coverage can quote the source text.
* Data: **train split only, public sources only.** Resumes = the Kaggle resume dataset (the private
  `resume_corpus` is never used); jobs = the 20K working-set postings. A zero means "not mentioned in the
  parsed document", not "lacks the skill".
* Rasch: guide code A (regularized joint fit, lambda 0.1) on resume mentions, one cohort (all Kaggle train
  resumes with >= 1 vocabulary skill; per-category cohorts are too small, ~80 docs). Uncertainty: 200 refits on
  bootstrap samples of duplicate clusters (`cluster_id`). Compared with the prevalence order (Spearman).
* Tiers (fixed in the Phase 10 addendum of eval/STATS_PLAN.md before any rating): a skill is *placed* if it has >= 20 mentions
  and >= 20 non-mentions in the cohort and its bootstrap SE(b) <= 0.5 logits; placed skills are split into
  lower / middle / higher endorsement tiers at the tertiles of b. Everything else is *unplaced*. Labels are a
  "provisional corpus proxy" (how selectively resumes mention a skill), not learning difficulty.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr

OUT = Path("eval/results/skill_tiers.json")
CACHE = Path(".cache/skill_stats")
SEED = 573
B_BOOT = 200
MIN_MENTIONS = 20          # and >= 20 non-mentions (guide section 02 / gate "support")
MAX_SE = 0.5               # bootstrap SE(b) for a skill to be placed
OFFICE = r"(?:excel|powerpoint|outlook|access|word|ms office|microsoft office|publisher)"

# (taxonomy_id, label, pattern[, near]): `near` must also match within 60 characters of the hit.
VOCAB: list[tuple] = [
    ("onet:tool:microsoft-excel", "Microsoft Excel", r"\b(?:ms |microsoft )?excel\b(?!\s+(?:in|at|as|with|under|on)\b)"),
    ("onet:tool:microsoft-word", "Microsoft Word", r"\b(?:ms |microsoft )word\b"),
    ("onet:tool:microsoft-word", "Microsoft Word", r"\bword\b", OFFICE),
    ("onet:tool:microsoft-powerpoint", "Microsoft PowerPoint", r"\b(?:ms |microsoft )?power\s?point\b"),
    ("onet:tool:microsoft-outlook", "Microsoft Outlook", r"\b(?:ms |microsoft )outlook\b"),
    ("onet:tool:microsoft-outlook", "Microsoft Outlook", r"\boutlook\b", OFFICE),
    ("onet:tool:microsoft-office-software", "Microsoft Office", r"\b(?:ms|microsoft) office\b|\boffice 365\b|\bmicrosoft 365\b"),
    ("onet:tool:microsoft-access", "Microsoft Access", r"\b(?:ms |microsoft )access\b"),
    ("onet:tool:microsoft-access", "Microsoft Access", r"\baccess\b(?=\s*(?:,|/|&|and)\s*(?:ms |microsoft )?(?:excel|word|powerpoint|outlook))"),
    ("onet:tool:microsoft-visio", "Microsoft Visio", r"\bvisio\b"),
    ("onet:tool:microsoft-project", "Microsoft Project", r"\b(?:ms|microsoft) project\b"),
    ("onet:tool:microsoft-sharepoint", "Microsoft SharePoint", r"\bshare\s?point\b"),
    ("onet:tool:microsoft-teams", "Microsoft Teams", r"\b(?:ms|microsoft) teams\b"),
    ("onet:tool:microsoft-dynamics", "Microsoft Dynamics", r"\b(?:microsoft |ms )?dynamics (?:365|gp|ax|nav|crm)\b|\bmicrosoft dynamics\b"),
    ("onet:tool:microsoft-power-bi", "Microsoft Power BI", r"\bpower\s?bi\b"),
    ("onet:tool:microsoft-visual-basic", "Microsoft Visual Basic", r"\bvisual basic\b|\bvba\b|\bvb\.net\b"),
    ("onet:tool:microsoft-asp-net", "Microsoft ASP.NET", r"\basp\.net\b"),
    ("onet:tool:microsoft-windows-server", "Microsoft Windows Server", r"\bwindows server\b"),
    ("onet:tool:microsoft-active-directory", "Microsoft Active Directory", r"\bactive directory\b"),
    ("onet:tool:microsoft-azure-software", "Microsoft Azure", r"\bazure\b"),
    ("onet:tool:intuit-quickbooks", "Intuit QuickBooks", r"\bquick\s?books\b"),
    ("onet:tool:sap-software", "SAP", r"\bsap\b(?! crystal)"),
    ("onet:tool:sap-crystal-reports", "SAP Crystal Reports", r"\bcrystal reports?\b"),
    ("onet:tool:oracle-peoplesoft", "Oracle PeopleSoft", r"\bpeople\s?soft\b"),
    ("onet:tool:oracle-hyperion", "Oracle Hyperion", r"\bhyperion\b"),
    ("onet:tool:oracle-database", "Oracle Database", r"\boracle (?:database|db|\d+[gic]?|sql|pl/sql)\b|\bpl/sql\b"),
    ("onet:tool:oracle-taleo", "Oracle Taleo", r"\btaleo\b"),
    ("onet:tool:oracle-java", "Java", r"\bjava\b(?!\s*script)"),
    ("onet:tool:netsuite-erp", "NetSuite", r"\bnetsuite\b"),
    ("onet:tool:salesforce-software", "Salesforce", r"\bsalesforce\b"),
    ("onet:tool:hubspot-software", "HubSpot", r"\bhubspot\b"),
    ("onet:tool:workday-software", "Workday", r"\bworkday\b(?! (?:schedule|shift))"),
    ("onet:tool:adp-workforce-now", "ADP", r"\badp\b"),
    ("onet:tool:kronos-workforce-timekeeper", "Kronos", r"\bkronos\b"),
    ("onet:tool:servicenow", "ServiceNow", r"\bservice\s?now\b"),
    ("onet:tool:atlassian-jira", "Atlassian JIRA", r"\bjira\b"),
    ("onet:tool:tableau", "Tableau", r"\btableau\b"),
    ("onet:tool:ibm-cognos", "IBM Cognos", r"\bcognos\b"),
    ("onet:tool:ibm-spss-statistics", "IBM SPSS", r"\bspss\b"),
    ("onet:tool:sas", "SAS", r"\bsas\b"),
    ("onet:tool:minitab", "Minitab", r"\bminitab\b"),
    ("onet:tool:the-mathworks-matlab", "MATLAB", r"\bmatlab\b"),
    ("onet:tool:structured-query-language-sql", "SQL", r"\bsql\b(?! server)"),
    ("onet:tool:microsoft-sql-server", "Microsoft SQL Server", r"\b(?:ms\s?|microsoft )?sql server\b|\bmssql\b"),
    ("onet:tool:mysql", "MySQL", r"\bmysql\b"),
    ("onet:tool:postgresql", "PostgreSQL", r"\bpostgre(?:s|sql)\b"),
    ("onet:tool:mongodb", "MongoDB", r"\bmongo\s?db\b"),
    ("onet:tool:nosql", "NoSQL", r"\bnosql\b"),
    ("onet:tool:snowflake", "Snowflake", r"\bsnowflake\b"),
    ("onet:tool:apache-spark", "Apache Spark", r"\b(?:apache |py)?spark\b"),
    ("onet:tool:apache-hadoop", "Apache Hadoop", r"\bhadoop\b"),
    ("onet:tool:python", "Python", r"\bpython\b"),
    ("onet:tool:javascript", "JavaScript", r"\bjava\s?script\b"),
    ("onet:tool:typescript", "TypeScript", r"\btypescript\b"),
    ("free:c++", "C++", r"(?<![\w+])c\+\+(?![\w+])"),
    ("onet:tool:microsoft-visual-c-net", "C#", r"(?<![\w#])c#(?![\w#])"),
    ("onet:tool:hypertext-markup-language-html", "HTML", r"\bhtml5?\b"),
    ("onet:tool:cascading-style-sheets-css", "CSS", r"\bcss3?\b"),
    ("onet:tool:php", "PHP", r"\bphp\b"),
    ("onet:tool:react", "React", r"\breact(?:\.?js)?\b(?=[\s,/;)]|$)(?! to\b)"),
    ("onet:tool:google-angular", "Angular", r"\bangular(?:\.?js)?\b"),
    ("onet:tool:node-js", "Node.js", r"\bnode\.?js\b"),
    ("onet:tool:amazon-web-services-aws-software", "Amazon Web Services", r"\baws\b|\bamazon web services\b"),
    ("onet:tool:google-cloud-software", "Google Cloud", r"\bgoogle cloud\b|\bgcp\b"),
    ("onet:tool:docker", "Docker", r"\bdocker\b"),
    ("onet:tool:kubernetes", "Kubernetes", r"\bkubernetes\b|\bk8s\b"),
    ("onet:tool:ibm-terraform", "Terraform", r"\bterraform\b"),
    ("onet:tool:jenkins-ci", "Jenkins", r"\bjenkins\b"),
    ("onet:tool:git", "Git", r"\bgit\b(?!hub|lab)"),
    ("onet:tool:github", "GitHub", r"\bgithub\b"),
    ("onet:tool:linux", "Linux", r"\blinux\b"),
    ("onet:tool:unix", "UNIX", r"\bunix\b"),
    ("onet:tool:vmware", "VMware", r"\bvmware\b"),
    ("onet:tool:tensorflow", "TensorFlow", r"\btensorflow\b"),
    ("onet:tool:pytorch", "PyTorch", r"\bpytorch\b"),
    ("onet:tool:scikit-learn", "scikit-learn", r"\bscikit-learn\b|\bsklearn\b"),
    ("onet:tool:pandas", "pandas", r"\bpandas\b"),
    ("onet:tool:autodesk-autocad", "AutoCAD", r"\bauto\s?cad\b"),
    ("onet:tool:autodesk-revit", "Revit", r"\brevit\b"),
    ("onet:tool:dassault-systemes-solidworks", "SolidWorks", r"\bsolid\s?works\b"),
    ("onet:tool:trimble-sketchup-pro", "SketchUp", r"\bsketch\s?up\b"),
    ("onet:tool:adobe-photoshop", "Adobe Photoshop", r"\bphotoshop\b"),
    ("onet:tool:adobe-illustrator", "Adobe Illustrator", r"\billustrator\b(?=.{0,40}(?:adobe|photoshop|indesign))|\badobe illustrator\b"),
    ("onet:tool:adobe-indesign", "Adobe InDesign", r"\bin\s?design\b(?=.{0,40}(?:adobe|photoshop|illustrator))|\badobe indesign\b|\bindesign\b"),
    ("onet:tool:adobe-premiere-pro", "Adobe Premiere", r"\bpremiere(?: pro)?\b(?=.{0,40}(?:adobe|after effects|final cut|photoshop))|\badobe premiere\b"),
    ("onet:tool:adobe-after-effects", "Adobe After Effects", r"\bafter effects\b"),
    ("onet:tool:adobe-dreamweaver", "Adobe Dreamweaver", r"\bdreamweaver\b"),
    ("onet:tool:adobe-acrobat", "Adobe Acrobat", r"\bacrobat\b"),
    ("onet:tool:adobe-creative-cloud-software", "Adobe Creative Suite", r"\badobe creative (?:suite|cloud)\b|\badobe cs\d?\b"),
    ("onet:tool:apple-final-cut-pro", "Final Cut Pro", r"\bfinal cut\b"),
    ("onet:tool:figma", "Figma", r"\bfigma\b"),
    ("onet:tool:wordpress", "WordPress", r"\bword\s?press\b"),
    ("onet:tool:google-analytics", "Google Analytics", r"\bgoogle analytics\b"),
    ("onet:tool:google-ads", "Google Ads", r"\bgoogle ad\s?words\b|\bgoogle ads\b"),
    ("onet:tool:google-docs", "Google Docs", r"\bgoogle docs\b"),
    ("onet:tool:google-sheets", "Google Sheets", r"\bgoogle sheets\b"),
    ("onet:tool:mailchimp", "MailChimp", r"\bmail\s?chimp\b"),
    ("onet:tool:hootsuite", "Hootsuite", r"\bhootsuite\b"),
    ("onet:tool:constant-contact", "Constant Contact", r"\bconstant contact\b"),
    ("onet:tool:zoom", "Zoom", r"\bzoom\b(?=.{0,40}(?:teams|webex|skype|slack|meet))"),
    ("onet:tool:slack", "Slack", r"\bslack\b(?=.{0,40}(?:teams|zoom|jira|confluence|asana))"),
    ("onet:tool:cisco-webex", "Cisco Webex", r"\bwebex\b"),
    ("onet:tool:skype", "Skype", r"\bskype\b"),
    ("onet:tool:ibm-lotus-notes", "Lotus Notes", r"\blotus notes\b"),
    ("onet:tool:epic-systems", "Epic Systems", r"\bepic (?:systems|emr|ehr|hyperspace|software)\b|\bepiccare\b"),
    ("onet:tool:cerner-millennium", "Cerner", r"\bcerner\b"),
    ("onet:tool:meditech-software", "MEDITECH", r"\bmeditech\b"),
    ("onet:tool:eclinicalworks-ehr-software", "eClinicalWorks", r"\beclinicalworks\b"),
    ("onet:tool:ups-worldship", "UPS WorldShip", r"\bworldship\b"),
    ("onet:tool:hospitality-control-solutions-aloha-point-of-sale", "Aloha POS", r"\baloha (?:pos|point of sale)\b"),
    ("onet:tool:amadeus-crs", "Amadeus", r"\bamadeus\b"),
    ("onet:tool:sabre-travel-agent-software", "Sabre", r"\bsabre\b"),
    ("onet:tool:bloomberg-professional", "Bloomberg Terminal", r"\bbloomberg (?:terminal|professional)\b"),
]
PREFERRED = re.compile(r"\b(?:prefer(?:red|ably)?|nice to have|a plus|is a plus|bonus|desired|desirable|familiarity)\b",
                       re.IGNORECASE)
SENT = re.compile(r"[^.!?\n•;]*")


@lru_cache(maxsize=1)
def _compiled():
    return [(tid, label, re.compile(p, re.IGNORECASE), re.compile(near[0], re.IGNORECASE) if near else None)
            for tid, label, p, *near in VOCAB]


def skill_ids() -> list[str]:
    return sorted({v[0] for v in VOCAB})


def labels() -> dict[str, str]:
    out = {}
    for tid, label, *_ in VOCAB:
        out.setdefault(tid, label)
    return out


@dataclass
class Mention:
    skill_id: str
    label: str
    start: int
    end: int
    surface: str
    sentence: str
    importance: str = "Required"      # job side: Preferred if the sentence says so


def sentence_at(text: str, start: int, end: int) -> tuple[str, int, int]:
    a = max(text.rfind(c, 0, start) for c in ".!?\n•;") + 1
    ends = [i for i in (text.find(c, end) for c in ".!?\n•;") if i >= 0]
    b = min(ends) if ends else len(text)
    return text[a:b].strip(), a, b


def find(text: str) -> list[Mention]:
    """Every vocabulary mention, longest match first, no overlapping spans."""
    text = text or ""
    hits, taken = [], []
    for tid, label, pat, near in _compiled():
        for m in pat.finditer(text):
            s, e = m.span()
            if near is not None and not near.search(text[max(0, s - 60): e + 60].replace(m.group(), " ", 1)):
                continue
            if any(s < te and ts < e for ts, te in taken):
                continue
            sent, _, _ = sentence_at(text, s, e)
            hits.append(Mention(tid, label, s, e, text[s:e], sent[:300],
                                "Preferred" if PREFERRED.search(sent) else "Required"))
            taken.append((s, e))
    return sorted(hits, key=lambda h: h.start)


def doc_skills(text: str) -> set[str]:
    return {m.skill_id for m in find(text)}


def requirements(text: str) -> dict[str, dict]:
    """Job side: skill_id -> {importance (Required wins over Preferred), quote, span}."""
    out: dict[str, dict] = {}
    for m in find(text):
        cur = out.get(m.skill_id)
        if cur is None or (cur["importance"] == "Preferred" and m.importance == "Required"):
            out[m.skill_id] = {"label": m.label, "importance": m.importance, "quote": m.sentence,
                               "span": [m.start, m.end]}
    return out


# ---------------------------------------------------------------- matrices (step 1)

def corpora() -> tuple[pd.DataFrame, pd.DataFrame]:
    r = pd.read_parquet("data/processed/resumes.parquet", columns=["doc_id", "source", "category", "text",
                                                                    "cluster_id", "split"])
    r = r[(r["source"] == "kaggle_resume_dataset")].reset_index(drop=True)
    j = pd.read_parquet("data/processed/jobs.parquet", columns=["doc_id", "title", "text", "cluster_id", "split",
                                                                 "in_working_set"])
    j = j[j["in_working_set"]].drop(columns="in_working_set").reset_index(drop=True)
    fam = pd.read_parquet(".cache/index/jobs/meta.parquet", columns=["doc_id", "family"]).set_index("doc_id")["family"]
    j["family"] = j["doc_id"].map(fam)
    return r, j


def matrices(refresh: bool = False) -> dict:
    """Binary matrices with the same skill columns: resumes (Kaggle, all splits) and jobs (working set, all
    splits). Estimation code selects split == train; other splits are only used for scoring pairs."""
    path = CACHE / "matrices.npz"
    cols = skill_ids()
    if path.exists() and not refresh:
        z = np.load(path, allow_pickle=True)
        if list(z["cols"]) == cols:
            return {k: z[k] for k in z.files}
    r, j = corpora()
    pos = {c: n for n, c in enumerate(cols)}

    def mat(texts):
        X = np.zeros((len(texts), len(cols)), dtype=np.uint8)
        for n, t in enumerate(texts):
            for s in doc_skills(t):
                X[n, pos[s]] = 1
        return X

    out = {"cols": np.array(cols), "XR": mat(r["text"]), "r_ids": r["doc_id"].to_numpy(),
           "r_split": r["split"].to_numpy(), "r_group": r["cluster_id"].astype(str).to_numpy(),
           "r_cat": r["category"].to_numpy(),
           "XJ": mat(j["text"]), "j_ids": j["doc_id"].to_numpy(), "j_split": j["split"].to_numpy(),
           "j_group": j["cluster_id"].astype(str).to_numpy(), "j_fam": j["family"].fillna("Other").to_numpy()}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def train_cohort(m: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rasch cohort: Kaggle train resumes with >= 1 vocabulary skill (rows) and their duplicate groups."""
    keep = (m["r_split"] == "train") & (m["XR"].sum(1) >= 1)
    return m["XR"][keep].astype(float), m["r_group"][keep]


# ---------------------------------------------------------------- Rasch (step 2), guide code A

def fit_rasch(X, lam: float = 0.1, w=None):
    """Regularized joint Rasch fit; `w` = optional row weights (bootstrap multiplicities). Returns centered
    (theta, b)."""
    X = np.asarray(X, dtype=float)
    assert np.isin(X, [0, 1]).all()
    n, s = X.shape
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)

    def objective(v):
        theta, b = v[:n], v[n:]
        z = theta[:, None] - b[None, :]
        err = (expit(z) - X) * w[:, None]
        loss = (w[:, None] * (np.logaddexp(0, z) - X * z)).sum()
        loss += lam * (theta @ theta + b @ b)
        grad = np.r_[err.sum(1) + 2 * lam * theta, -err.sum(0) + 2 * lam * b]
        return loss, grad

    fit = minimize(objective, np.zeros(n + s), jac=True, method="L-BFGS-B", options={"maxiter": 5000})
    if not fit.success:
        raise RuntimeError(fit.message)
    theta, b = fit.x[:n], fit.x[n:]
    shift = b.mean()
    return theta - shift, b - shift


def group_bootstrap(X, groups, B: int = B_BOOT, seed: int = SEED, lam: float = 0.1):
    """Resample duplicate groups with replacement; refit the same columns. Returns ([B', S] b vectors, failures)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    boots, failed = [], 0
    for _ in range(B):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = counts[inv].astype(float)
        keep = w > 0
        try:
            _, b = fit_rasch(X[keep], lam, w[keep])
        except RuntimeError:
            failed += 1          # predefined rule: failed fits are logged and excluded
            continue
        boots.append(b)
    return np.array(boots), failed


def tiers(b: np.ndarray, se: np.ndarray, eligible: np.ndarray) -> list[str]:
    placed = eligible & (se <= MAX_SE)
    if placed.sum() < 3:
        return ["unplaced"] * len(b)
    lo, hi = np.quantile(b[placed], [1 / 3, 2 / 3])
    return ["unplaced" if not p else ("lower" if x <= lo else "middle" if x <= hi else "higher")
            for x, p in zip(b, placed)]


def run(B: int = B_BOOT) -> dict:
    m = matrices()
    cols = list(m["cols"])
    lab = labels()
    X, groups = train_cohort(m)
    n_m = X.sum(0)
    eligible = (n_m >= MIN_MENTIONS) & ((len(X) - n_m) >= MIN_MENTIONS)
    Xe = X[:, eligible]
    theta, b_e = fit_rasch(Xe)
    boot_e, failed = group_bootstrap(Xe, groups, B)
    b = np.full(len(cols), np.nan)
    b[eligible] = b_e
    se = np.full(len(cols), np.inf)
    se[eligible] = boot_e.std(0, ddof=1)
    lo = np.full(len(cols), np.nan)
    hi = np.full(len(cols), np.nan)
    lo[eligible], hi[eligible] = np.quantile(boot_e, 0.05, 0), np.quantile(boot_e, 0.95, 0)
    tier = tiers(np.nan_to_num(b), se, eligible)
    prev = n_m / len(X)
    rho = spearmanr(b_e, -prev[eligible]).statistic      # rarer -> higher b, so compare with -prevalence
    # job demand (separate feature, not a second definition of difficulty)
    jt = m["j_split"] == "train"
    XJ = m["XJ"][jt]
    demand = XJ.mean(0)
    fam = pd.Series(m["j_fam"][jt])
    top_fams = fam.value_counts().index[:12]
    demand_by_fam = {f: {cols[k]: round(float(v), 4) for k, v in enumerate(XJ[(fam == f).to_numpy()].mean(0)) if v > 0}
                     for f in top_fams}
    skills = []
    for k, c in enumerate(cols):
        skills.append({"skill_id": c, "label": lab[c], "resume_mentions": int(n_m[k]),
                       "resume_prevalence": round(float(prev[k]), 4),
                       "job_mentions": int(XJ[:, k].sum()), "job_demand": round(float(demand[k]), 4),
                       "eligible": bool(eligible[k]),
                       "b": None if not eligible[k] else round(float(b[k]), 3),
                       "se": None if not eligible[k] else round(float(se[k]), 3),
                       "b_90ci": None if not eligible[k] else [round(float(lo[k]), 3), round(float(hi[k]), 3)],
                       "tier": tier[k]})
    placed_b = np.array([s["b"] for s in skills if s["tier"] != "unplaced"])
    out = {
        "label": "provisional corpus proxy: lower/middle/higher endorsement threshold (how selectively Kaggle "
                 "resumes mention a skill), not learning difficulty",
        "cohort": {"population": "Kaggle resume dataset, train split, resumes with >= 1 vocabulary skill",
                   "resumes": int(len(X)), "groups": int(len(np.unique(groups))),
                   "kaggle_train_resumes_total": int((m["r_split"] == "train").sum()),
                   "vocabulary": len(cols), "eligible": int(eligible.sum()),
                   "placed": int(sum(s["tier"] != "unplaced" for s in skills))},
        "rules": {"min_mentions": MIN_MENTIONS, "min_nonmentions": MIN_MENTIONS, "max_se": MAX_SE,
                  "tiers": "tertiles of b among placed skills", "lambda": 0.1, "bootstrap": B,
                  "bootstrap_failed": failed, "bootstrap_unit": "duplicate cluster (cluster_id)", "seed": SEED},
        "tier_cutoffs_b": [round(float(x), 3) for x in np.quantile(placed_b, [1 / 3, 2 / 3])] if len(placed_b) >= 3 else None,
        "spearman_b_vs_rarity": round(float(rho), 4),
        "theta_summary": {"mean": round(float(theta.mean()), 3), "sd": round(float(theta.std()), 3)},
        "jobs": {"population": "working-set postings, train split", "postings": int(jt.sum()),
                 "with_any_vocab_skill": int((XJ.sum(1) > 0).sum())},
        "demand_by_family": demand_by_fam,
        "skills": sorted(skills, key=lambda s: (s["b"] is None, s["b"] if s["b"] is not None else 0)),
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / "rasch.npz", cols=np.array(cols)[eligible], b=b_e, boot=boot_e)
    OUT.write_text(json.dumps(out, indent=1))
    return out


@lru_cache(maxsize=1)
def tier_table() -> dict[str, dict]:
    """skill_id -> {label, tier, b, se, job_demand} from eval/results/skill_tiers.json."""
    return {s["skill_id"]: s for s in json.loads(OUT.read_text())["skills"]}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="rebuild the matrices")
    ap.add_argument("--boot", type=int, default=B_BOOT)
    a = ap.parse_args()
    if a.refresh:
        matrices(refresh=True)
    res = run(a.boot)
    print(json.dumps({k: v for k, v in res.items() if k not in ("skills", "demand_by_family")}, indent=1))
    for s in res["skills"]:
        if s["eligible"]:
            print(f"{s['tier']:9s} b={s['b']:+.2f} se={s['se']:.2f} n={s['resume_mentions']:4d} "
                  f"demand={s['job_demand']:.3f}  {s['label']}")
