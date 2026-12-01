"""Re-map role and posting occupations with context (D50).

  python -m graph.remap_occupations --cvs cvk_1 cvk_2 --jobs-from data/processed/annotation/agreement_items.csv
  python -m graph.remap_occupations --all      # every CV and posting in the graph (D50)
  python -m graph.remap_occupations --dry-run ...

For each CV role (Experience) and posting, `OccupationMapper` picks the O*NET occupation from title + the role's own
text (the CV text following the role's header, or the posting text). Only AS_ROLE / FOR_ROLE edges change; the new
edge keeps the old edge's evidence (the title span), so the evidence audit still holds. A posting with no FOR_ROLE yet
gets one only if its title occurs in the posting text (that span becomes the evidence). Hosted models are used only
for public sources (D2); private text goes to the local route.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from agents.explainer import _norm_ws, cv_text_for, job_text_for
from eval.extraction_eval import find_span
from graph.build import driver, h
from graph.normalize import OccupationMapper
from router.router import get_router

LOG = Path("eval/results/occupation_remap.json")


def role_context(cv_text: str, header: str, n: int = 900) -> str:
    low = _norm_ws(cv_text)
    i = low.find(_norm_ws(header)) if header else -1
    if i < 0:
        return ""
    start = len(" ".join(cv_text.split())[:i])     # position in whitespace-normalized text
    flat = " ".join(cv_text.split())
    return flat[start + len(header): start + len(header) + n]


def title_span(text: str, title: str):
    """The posting title, or its main part (before " - ", "(", "/", "|" or ","), found in the posting text."""
    import re
    variants = [title] + [p.strip() for p in re.split(r"\s[-–|]\s|\(|/|,", title) if len(p.strip()) >= 6]
    for v in variants:
        span = find_span(text, v)
        if span:
            return span
        m = re.search(re.escape(v), text, re.IGNORECASE)
        if m:
            return m.span()
    return None


def run(cv_ids, job_ids, provider=None, model=None, dry=False, workers: int = 4) -> dict:
    from concurrent.futures import ThreadPoolExecutor
    router = get_router()
    public = set(router.cfg["public_sources"])
    src = pd.read_parquet("data/processed/resumes.parquet", columns=["doc_id", "source"]).set_index("doc_id")["source"]
    m = OccupationMapper(router)
    changes = {"roles": [], "jobs": []}
    drv = driver()
    with drv.session() as s:
        roles = []
        for c in cv_ids:
            csrc = src.get(c) or (s.run("MATCH (x:Candidate {candidate_id: $c}) RETURN x.source", c=c).single() or [None])[0]
            private = csrc not in public
            text = (cv_text_for(c) or "") if not private or c in src.index else ""
            for r in s.run("""MATCH (:Candidate {candidate_id: $c})-[hh:HELD]->(x:Experience)
                              OPTIONAL MATCH (x)-[a:AS_ROLE]->(o:Occupation)
                              OPTIONAL MATCH (ev:Evidence) WHERE ev.evidence_id IN hh.evidence_ids
                              RETURN x.exp_id AS x, x.title AS title, o.onet_soc_code AS old, o.title AS old_title,
                                     a.evidence_ids AS a_ev, a.extractor AS extractor, hh.evidence_ids AS h_ev,
                                     collect(ev.text)[0] AS header""", c=c).data():
                roles.append((c, private, text, r))
        jobs = []
        for j in job_ids:
            r = s.run("""MATCH (jp:JobPosting {job_id: $j}) OPTIONAL MATCH (jp)-[f:FOR_ROLE]->(o:Occupation)
                         RETURN jp.title AS title, jp.source AS source, o.onet_soc_code AS old, o.title AS old_title,
                                f.evidence_ids AS ev, f.extractor AS extractor""", j=j).single()
            if r and r["title"]:
                jobs.append((j, r))

    def map_role(t):
        c, private, text, r = t
        kw = {} if private else {"provider": provider, "model": model}   # private text: local route only (D2)
        ctx = role_context(text, r["header"] or r["title"]) if text else ""
        return m.map(r["title"], ctx, kind="CV role", private=private, **kw)

    def map_job(t):
        j, r = t
        private = r["source"] not in public
        kw = {} if private else {"provider": provider, "model": model}
        return m.map(r["title"], (job_text_for(j) or "")[:1500], kind="job posting", private=private, **kw)

    with ThreadPoolExecutor(workers) as ex:
        role_maps = list(ex.map(map_role, roles))
        job_maps = list(ex.map(map_job, jobs))
    with drv.session() as s:
        for (c, private, text, r), (soc, title, how) in zip(roles, role_maps):
            changes["roles"].append({"cv": c, "role": r["title"], "old": r["old_title"], "new": title, "how": how})
            if dry or soc == r["old"]:
                continue
            s.run("MATCH (x:Experience {exp_id: $x})-[a:AS_ROLE]->() DELETE a", x=r["x"])
            if soc:
                ev = r["a_ev"] or r["h_ev"] or []
                s.run("""MERGE (o:Occupation {onet_soc_code: $soc}) ON CREATE SET o.title = $t
                         WITH o MATCH (x:Experience {exp_id: $x})
                         MERGE (x)-[a:AS_ROLE {edge_id: $eid}]->(o)
                         SET a.source = 'Extracted', a.evidence_ids = $ev, a.extractor = $ex, a.mapped_by = $how""",
                      soc=soc, t=title, x=r["x"], eid=h("AS_ROLE", r["x"], soc), ev=ev,
                      ex=r["extractor"] or "occupation-mapper", how=f"D50:{how}")
        for (j, r), (soc, title, how) in zip(jobs, job_maps):
            changes["jobs"].append({"job": j, "title": r["title"], "old": r["old_title"], "new": title, "how": how})
            if dry or soc == r["old"]:
                continue
            text = job_text_for(j) or ""
            ev = r["ev"]
            if not ev:                                          # new link: needs the title span as evidence
                span = title_span(text, r["title"])
                if not span:
                    changes["jobs"][-1]["skipped"] = "title not in posting text (no evidence span)"
                    continue
                eid = h(j, span[0], span[1], "occupation-mapper")
                s.run("""MERGE (e:Evidence {evidence_id: $eid}) SET e.doc_id = $j, e.doc_type = 'JobPosting',
                         e.char_start = $a, e.char_end = $b, e.text = $t, e.extractor = 'occupation-mapper',
                         e.extractor_version = 'D50', e.confidence = 1.0""",
                      eid=eid, j=j, a=span[0], b=span[1], t=text[span[0]:span[1]])
                ev = [eid]
            s.run("MATCH (:JobPosting {job_id: $j})-[f:FOR_ROLE]->() DELETE f", j=j)
            if soc:
                s.run("""MERGE (o:Occupation {onet_soc_code: $soc}) ON CREATE SET o.title = $t
                         WITH o MATCH (jp:JobPosting {job_id: $j})
                         MERGE (jp)-[f:FOR_ROLE {edge_id: $eid}]->(o)
                         SET f.source = 'Extracted', f.evidence_ids = $ev, f.extractor = $ex, f.mapped_by = $how""",
                      soc=soc, t=title, j=j, eid=h("FOR_ROLE", j, soc), ev=ev, ex=r["extractor"] or "occupation-mapper",
                      how=f"D50:{how}")
    changes["summary"] = {k: {"total": len(v), "changed": sum(x["old"] != x["new"] for x in v)}
                          for k, v in changes.items() if isinstance(v, list)}
    if not dry:
        LOG.write_text(json.dumps(changes, indent=1))
    return changes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cvs", nargs="*", default=[])
    ap.add_argument("--jobs-from", default="")
    ap.add_argument("--provider", default="asu")
    ap.add_argument("--model", default="gpt-oss-120b")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all", action="store_true", help="every Candidate and JobPosting in the graph")
    a = ap.parse_args()
    items = pd.read_csv(a.jobs_from) if a.jobs_from else None
    cvs = a.cvs or (sorted(items["cv_id"].unique()) if items is not None else [])
    jobs = sorted(items["job_id"].unique()) if items is not None else []
    if a.all:
        with driver().session() as s:
            cvs = s.run("MATCH (c:Candidate) RETURN c.candidate_id AS c ORDER BY c").value()
            jobs = s.run("MATCH (j:JobPosting) RETURN j.job_id AS j ORDER BY j").value()
        LOG = Path("eval/results/occupation_remap_all.json")
        globals()["LOG"] = LOG
    out = run(cvs, jobs, a.provider, a.model, a.dry_run)
    for r in out["roles"]:
        print(f"role  {r['role'][:40]:40s} {str(r['old'])[:38]:38s} -> {r['new']} ({r['how']})")
    print(json.dumps(out["summary"]))
    for r in out["jobs"]:
        if r["old"] != r["new"]:
            print(f"job   {r['title'][:40]:40s} {str(r['old'])[:38]:38s} -> {r['new']} ({r['how']}) {r.get('skipped', '')}")
