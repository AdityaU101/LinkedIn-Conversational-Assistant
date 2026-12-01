"""System Easy / Medium / Hard per (CV, job) and the guide's coverage report (Phase 10, steps 3 and 8; D43).

Guide section 11: score explicit requirement coverage and show related-skill potential separately.

* Requirements = the job's vocabulary tools found in its text (`graph.skill_stats.requirements`: Required, or
  Preferred when the sentence says so) plus, if the job is in the graph, its extracted Requirement->Skill
  targets that are canonical O*NET tools (`onet:tool:*`). Free-text and generic O*NET skills ("teamwork",
  "Writing") are left out: they cannot be matched reliably by id. CV skills = vocabulary tools in the CV text,
  the CV's graph skills, and any requirement tool whose O*NET name appears in the CV text. A skill not found in
  the CV is "not documented", never "lacks".
* Coverage = sum(w * explicit match) / sum(w), w = 2 Required / 1 Preferred; undefined with no requirements.
* Related = a missing skill with a RELATED_TO neighbour in the CV, or a vocabulary tool of the same O*NET
  category. Shown as a suggestion only; it never adds to coverage.
* Tier of a skill: its Rasch endorsement tier (eval/results/skill_tiers.json); vocabulary tools with < 20
  resume mentions count as "rare"; everything else is "unplaced".

System tier (rules fixed in the Phase 10 addendum of eval/STATS_PLAN.md before any rating; "provisional corpus proxy"):
  Hard   coverage < 0.40, or a Required gap is a higher-tier or rare skill
  Easy   coverage >= 0.75 and not Hard
  Medium otherwise, and when coverage is undefined (no skill requirements found; flagged `basis`)
"""

import re
from dataclasses import asdict, dataclass, field

from graph.normalize import taxonomy
from graph.skill_stats import MIN_MENTIONS, find, requirements, tier_table

W = {"Required": 2, "Preferred": 1}
EASY, HARD = 0.75, 0.40


@dataclass
class Item:
    skill_id: str
    label: str
    importance: str
    tier: str                      # lower | middle | higher | rare | unplaced
    status: str                    # met | related | missing
    job_quote: str = ""
    cv_quote: str = ""
    related_via: str = ""
    source: str = "text"           # text (vocabulary match) | graph (extracted requirement)


@dataclass
class Report:
    coverage: float | None
    required_coverage: float | None
    preferred_coverage: float | None
    tier: str                      # Easy | Medium | Hard
    basis: str
    items: list[Item] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def skill_tier(sid: str) -> str:
    t = tier_table().get(sid)
    if t is None:
        return "unplaced"
    if t["tier"] != "unplaced":
        return t["tier"]
    return "rare" if t["resume_mentions"] < MIN_MENTIONS else "unplaced"


def _names(ids) -> dict[str, str]:
    tax = taxonomy().set_index("taxonomy_id")["canonical_name"]
    tt = tier_table()
    return {i: (tt[i]["label"] if i in tt else tax.get(i, i.split(":", 1)[-1])) for i in ids}


def _category(sid: str) -> str | None:
    tax = taxonomy().set_index("taxonomy_id")
    return tax.at[sid, "category"] if sid in tax.index else None


def report(cv_text: str, job_text: str, cv_id: str | None = None, job_id: str | None = None, graph=None) -> Report:
    reqs = {k: dict(v, source="text") for k, v in requirements(job_text).items()}
    cv_hits = {}
    for m in find(cv_text):
        cv_hits.setdefault(m.skill_id, m.sentence)
    have = set(cv_hits)
    if graph is not None and job_id in getattr(graph, "job_ids", set()):
        for imp in ("Required", "Preferred"):
            for sid in graph.job_req[job_id][imp]:
                if not sid.startswith("onet:tool:"):
                    continue
                cur = reqs.get(sid)
                if cur is None:
                    reqs[sid] = {"importance": imp, "quote": "", "source": "graph"}
                elif cur["importance"] == "Preferred" and imp == "Required":
                    cur["importance"] = "Required"
    if graph is not None and cv_id in getattr(graph, "cand_ids", set()):
        have |= graph.cand_skills.get(cv_id, set())
    names = _names(set(reqs) | have)
    low = (cv_text or "").lower()
    for sid in reqs:
        if sid not in have and sid.startswith("onet:tool:"):
            nm = names[sid].lower()
            short = re.sub(r"\s+software$", "", nm)
            if len(short) >= 4 and re.search(r"\b" + re.escape(short) + r"\b", low):
                have.add(sid)
                cv_hits.setdefault(sid, f"(name found in CV: {short})")
    cats = {s: _category(s) for s in have}
    items = []
    for sid, r in reqs.items():
        status, via = ("met", "") if sid in have else ("missing", "")
        if status == "missing":
            if graph is not None and sid in getattr(graph, "related", {}):
                nb = [n for n in graph.related.neighbors(sid) if n in have]
                if nb:
                    status, via = "related", f"RELATED_TO {names.get(nb[0], nb[0])}"
            c = _category(sid)
            if status == "missing" and c:
                same = [s for s in have if cats.get(s) == c and s in tier_table()]
                if same:
                    status, via = "related", f"same O*NET category ({c}): {names[same[0]]}"
        items.append(Item(sid, names.get(sid, sid), r["importance"], skill_tier(sid), status, r.get("quote", ""),
                          cv_hits.get(sid, ""), via, r["source"]))

    def cov(sel):
        w = sum(W[i.importance] for i in sel)
        return None if w == 0 else sum(W[i.importance] for i in sel if i.status == "met") / w

    total = cov(items)
    req_cov = cov([i for i in items if i.importance == "Required"])
    pref_cov = cov([i for i in items if i.importance == "Preferred"])
    hard_gaps = [i.label for i in items if i.importance == "Required" and i.status != "met"
                 and i.tier in ("higher", "rare")]
    if total is None:
        tier, basis = "Medium", "no skill requirements found (coverage undefined)"
    elif total < HARD or hard_gaps:
        tier = "Hard"
        basis = f"coverage {total:.0%}" + (f"; required higher-tier/rare gaps: {', '.join(hard_gaps)}" if hard_gaps else "")
    elif total >= EASY:
        tier, basis = "Easy", f"coverage {total:.0%}, no higher-tier required gap"
    else:
        tier, basis = "Medium", f"coverage {total:.0%}"
    order = {"met": 0, "related": 1, "missing": 2}
    items.sort(key=lambda i: (order[i.status], i.importance != "Required", i.label))
    return Report(total, req_cov, pref_cov, tier, basis, items)
