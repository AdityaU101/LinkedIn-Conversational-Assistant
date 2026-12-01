"""Pilot (D51): text-first vs. graph-first explanations on one CV's 20 study items, rated blind side by side.

  python -m eval.pilot_textfirst --make     # pick the CV (seed 573), write text-first explanations, blind packet
  python -m eval.pilot_textfirst --score    # paired comparison from rater files -> eval/results/pilot_textfirst.json

Graph-first = the current explainer output for the item (agreement_items.csv). Text-first = the writer sees the CV
text, the posting text and the graph facts; every sentence must carry at least one exact quote from the CV or the
posting (checked against the text) and the CV-aware critic must accept it. This is an experiment: text-first
sentences cite text quotes, not graph edges, so they do not meet the project's "every sentence cites a graph edge"
rule (see D51). Public Kaggle data only.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from agents.explainer import (Fact, _norm_ws, _numbered, bundle, critic, cv_text_for, enrich, job_text_for,
                              template_explanation)
from eval.agreement import ITEMS, RUBRIC, wrap

DIR = Path("data/processed/annotation/pilot_textfirst")
OUT = Path("eval/results/pilot_textfirst.json")
SEED = 573
WRITER = ("asu", "gpt-oss-120b")

PROMPT = """Explain to a job seeker how well their CV matches this job posting. You have the full CV, the full
posting, and checked facts from a knowledge graph. Write in this structure, one idea per sentence, at most 5 sentences:
1-2 sentences on the most important strengths for THIS job, 1-2 sentences on the most important gaps, and 1 sentence
with one concrete next step. Rules:
- Every sentence must include at least one short exact quote (3-20 words) copied from the CV or from the posting
  that supports it, listed in "cv_quotes" / "posting_quotes".
- Say the CV lacks something only if you searched the whole CV and it is not there in any wording.
- A requirement written as "A or B" is met by either.
- Do not treat conditions of employment or post-hire steps as gaps.
- Years: only state years in a field if the CV's dates for roles in that field support them; otherwise do not
  give a number.
- The graph facts are checked; do not contradict them.
Graph facts:
{facts}

=== CV ===
{cv}

=== POSTING ({title}) ===
{job}

Reply JSON {{"sentences": [{{"text": "...", "cv_quotes": ["..."], "posting_quotes": ["..."]}}]}}."""


def text_first(router, cid, jid, title, facts, cv, job, rounds: int = 2):
    cvn, jn = _norm_ws(cv), _norm_ws(job)
    feedback, keep, rejected = "", [], []
    for rnd in range(rounds):
        try:
            reply = router.chat("explain", [{"role": "user", "content": PROMPT.format(
                facts=_numbered(facts) or "(none)", cv=cv[:8000], title=title, job=job[:12000]) + feedback}],
                private=False, provider=WRITER[0], model=WRITER[1], run=rnd, max_tokens=1200)
            draft = json.loads(reply.text).get("sentences", [])
        except Exception:
            draft = []
        sents, bad = [], []
        for s in draft if isinstance(draft, list) else []:
            if not isinstance(s, dict) or not s.get("text"):
                continue
            ok = [q for q in s.get("cv_quotes", []) if len(str(q)) >= 3 and _norm_ws(q) in cvn] + \
                 [q for q in s.get("posting_quotes", []) if len(str(q)) >= 3 and _norm_ws(q) in jn]
            if not ok:
                bad.append({"text": s["text"], "reason": "no quote that occurs in the CV or posting"})
                continue
            sents.append({"text": s["text"], "fact_idx": [0], "quotes": ok,
                          "cites": [], "bad_ids": []})
        # CV-aware critic, with the quotes as the "facts" a sentence must be supported by
        if sents:
            verdicts = []
            for s in sents:
                pf = Fact("quote", "Quoted text: " + " | ".join(f'"{q}"' for q in s["quotes"]), [])
                verdicts.append(critic(router, [dict(s, fact_idx=[0])], [pf], private=False, provider=WRITER[0],
                                       model=WRITER[1], cv_text=cv)[0])
            keep = [s for s, v in zip(sents, verdicts) if v["verdict"] == "supported"]
            bad += [{"text": s["text"], "reason": v["reason"]} for s, v in zip(sents, verdicts)
                    if v["verdict"] != "supported"]
        rejected += bad
        if not bad and keep:
            break
        feedback = "\nYour previous draft had problems; rewrite without them:\n" + \
                   "\n".join(f'- "{b["text"]}" ({b["reason"]})' for b in bad)
    if not keep:
        return " ".join(s["text"] for s in template_explanation(cid, jid, facts).sentences), True, rejected
    return " ".join(s["text"] for s in keep), False, rejected


def make():
    from router.router import get_router
    router = get_router()
    items = pd.read_csv(ITEMS)
    cvs = sorted(items["cv_id"].unique())
    cid = cvs[int(np.random.default_rng(SEED).integers(0, len(cvs)))]
    sub = items[items["cv_id"] == cid].sort_values("item_id").reset_index(drop=True)
    cv = cv_text_for(cid)
    print("pilot CV:", cid, len(sub), "items")

    def one(r):
        facts = enrich(router, bundle(cid, r["job_id"], cv_text=cv), r["job_id"], cv, private=False,
                       provider=WRITER[0], model=WRITER[1], candidate_id=cid)
        text, fb, rej = text_first(router, cid, r["job_id"], r["title"], facts, cv, job_text_for(r["job_id"]))
        return text, fb, len(rej)

    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(one, [r for _, r in sub.iterrows()]))
    sub["text_first"] = [o[0] for o in out]
    sub["text_first_fallback"] = [o[1] for o in out]
    sub["graph_first"] = sub["explanation"].fillna("")
    rng = np.random.default_rng(SEED + 1)
    sub["x_is"] = ["text_first" if rng.random() < 0.5 else "graph_first" for _ in range(len(sub))]
    DIR.mkdir(parents=True, exist_ok=True)
    sub[["item_id", "cv_id", "job_id", "title", "graph_first", "text_first", "text_first_fallback", "x_is"]] \
        .to_csv(DIR / "key.csv", index=False)                    # unblinding key: not for raters
    jb = pd.read_parquet("data/processed/jobs.parquet", columns=["doc_id", "title", "company"]).set_index("doc_id")
    rub = RUBRIC.split("3. quality")[1]
    parts = [f"# Pilot packet\n\nFor each item, two explanations (X and Y) of the same CV-job match are shown. Rate the "
             f"quality of EACH explanation separately on this scale:\n\n3. quality{rub}\n\n## CV\n\n{wrap(cv[:8000])}\n\n(end of CV)\n"]
    for _, r in sub.iterrows():
        x, y = (r["text_first"], r["graph_first"]) if r["x_is"] == "text_first" else (r["graph_first"], r["text_first"])
        parts.append(f"\n---\n\n## Item {r['item_id']}: {jb.at[r['job_id'], 'title']} at {jb.at[r['job_id'], 'company']}\n\n"
                     f"### Posting\n\n{wrap(job_text_for(r['job_id'])[:16000])}\n\n"
                     f"### Explanation X\n\n{wrap(x) or '(empty)'}\n\n### Explanation Y\n\n{wrap(y) or '(empty)'}\n")
    (DIR / "packet.md").write_text("".join(parts))
    print("fallbacks:", int(sub["text_first_fallback"].sum()), "->", DIR / "packet.md")


def score() -> dict:
    from scipy.stats import wilcoxon
    key = pd.read_csv(DIR / "key.csv").set_index("item_id")
    rows = []
    for f in sorted(DIR.glob("rater_*.csv")):
        d = pd.read_csv(f, dtype=str)
        for _, r in d.iterrows():
            k = key.loc[r["item_id"]]
            tf, gf = ((r["quality_x"], r["quality_y"]) if k["x_is"] == "text_first" else (r["quality_y"], r["quality_x"]))
            rows.append({"rater": f.stem, "item_id": r["item_id"], "text_first": int(tf), "graph_first": int(gf)})
    df = pd.DataFrame(rows)
    per = df.groupby("item_id")[["text_first", "graph_first"]].mean()
    w = wilcoxon(per["text_first"], per["graph_first"]) if (per["text_first"] != per["graph_first"]).any() else None
    out = {"cv": key["cv_id"].iloc[0], "items": int(len(per)), "raters": sorted(df["rater"].unique().tolist()),
           "mean_text_first": round(float(per["text_first"].mean()), 3),
           "mean_graph_first": round(float(per["graph_first"].mean()), 3),
           "diff": round(float((per["text_first"] - per["graph_first"]).mean()), 3),
           "text_first_better": int((per["text_first"] > per["graph_first"]).sum()),
           "graph_first_better": int((per["text_first"] < per["graph_first"]).sum()),
           "wilcoxon_p": None if w is None else round(float(w.pvalue), 4),
           "share_rated_4plus": {m: round(float((df[m] >= 4).mean()), 3) for m in ("text_first", "graph_first")},
           "text_first_fallbacks": int(key["text_first_fallback"].sum())}
    OUT.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.make:
        make()
    if a.score:
        print(json.dumps(score(), indent=1))
