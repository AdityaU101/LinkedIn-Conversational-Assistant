"""Grounded match explanations (R6 / RQ4): evidence bundle -> explainer -> critic.

1. `bundle()` collects, with Cypher, only facts the graph can cite: requirements the candidate meets
   (with the CV evidence quote), unmet required skills, RELATED_TO bridges to unmet skills,
   experience vs. required years, and occupation matches. Every fact carries the edge_ids behind it.
2. `template_explanation()` is the classical baseline: fixed sentences straight from the bundle.
3. `llm_explanation()` asks the explain route to write sentences ONLY from the bundle, each citing edge ids.
4. `critic()` rejects any sentence with no citation, an edge id outside the bundle, or (LLM check,
   route critic) a claim its cited facts don't support. Rejected sentences trigger one regeneration;
   whatever still fails is dropped, so the user only ever sees cited, verified sentences.
"""

import json
import re
from dataclasses import asdict, dataclass, field

from graph.build import driver



@dataclass
class Fact:
    kind: str                      # met | gap | bridge | experience | occupation
    text: str
    edge_ids: list[str]


@dataclass
class Explanation:
    candidate_id: str
    job_id: str
    method: str
    sentences: list[dict] = field(default_factory=list)   # {"text", "cites": [...], "verdict": "supported"|...}
    rejected: list[dict] = field(default_factory=list)
    rounds: int = 0

    def to_dict(self):
        return asdict(self)


POST_HIRE = re.compile(r"within \d+[- ]?(month|year|day)|of hire|upon (entry|hire)|after hire|annually thereafter|"
                       r"must (obtain|complete|submit)|\bonly\)|\bif (a|an|you|applicable)\b|for [a-z ]+ unit only",
                       re.IGNORECASE)              # post-hire or conditional requirements: a CV cannot show them (D49)
_CV_TEXT: dict = {}


def cv_text_for(candidate_id: str) -> str | None:
    """CV text for corpus CVs (uploads pass their text to bundle() directly)."""
    if not _CV_TEXT:
        import pandas as pd
        _CV_TEXT.update(pd.read_parquet("data/processed/resumes.parquet", columns=["doc_id", "text"])
                        .set_index("doc_id")["text"].to_dict())
    return _CV_TEXT.get(candidate_id)


_JOB_TEXT: dict = {}


def job_text_for(job_id: str) -> str | None:
    """Posting text: Kaggle postings from jobs.parquet; live Adzuna postings from their (already loaded) corpus.
    Avoids importing the harness, which loads LightGBM and can crash a fresh process on macOS (OpenMP)."""
    if job_id.startswith("adz_"):
        try:
            from ranking import live_jobs
            c = live_jobs.corpus()
            return c.text[c.pos[job_id]]
        except Exception:
            return None
    if not _JOB_TEXT:
        import pandas as pd
        _JOB_TEXT.update(pd.read_parquet("data/processed/jobs.parquet", columns=["doc_id", "text"])
                         .set_index("doc_id")["text"].to_dict())
    return _JOB_TEXT.get(job_id)


def _name_variants(*names) -> set[str]:
    out = set()
    for n in names:
        n = re.sub(r"\s*\([^)]*\)", "", str(n or "")).strip().lower()
        if not n:
            continue
        out.add(n)
        out.add(re.sub(r"\s+software$", "", n))
        for v in ("microsoft ", "adobe ", "autodesk ", "oracle ", "ibm ", "intuit "):
            if n.startswith(v):
                out.add(n[len(v):])
    return {v for v in out if len(v) >= 3}


def text_mention(cv_text: str | None, sid: str, *names) -> str | None:
    """A CV-text snippet showing the skill, or None. Graph extraction misses skills, so a missing HAS_SKILL edge
    alone is not evidence of a gap (D46): check the vocabulary matcher and the skill's names in the CV text."""
    if not cv_text:
        return None
    from graph.skill_stats import find
    for m in find(cv_text):
        if m.skill_id == sid:
            return m.sentence[:200]
    low = cv_text.lower()
    snip = lambda a, b: cv_text[max(0, a - 60):b + 60].replace("\n", " ").strip()
    variants = _name_variants(*names)
    for v in sorted(variants, key=len, reverse=True):
        hit = re.search(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])", low)
        if hit:
            return snip(hit.start(), hit.end())
    if variants & OFFICE_APPS:                       # "MS Office" on a CV covers Word / Excel / Outlook / PowerPoint
        hit = re.search(r"\b(?:ms|microsoft) office\b|\boffice 365\b|\bmicrosoft 365\b", low)
        if hit:
            return snip(hit.start(), hit.end())
    for v in variants:                               # all content-word stems within one 100-character window
        stems = [w[:max(4, len(w) - 3)] if len(w) > 5 else w for w in re.findall(r"[a-z0-9+#&]+", v)
                 if len(w) >= 3 and w not in STOP_WORDS]
        if not stems or (len(stems) == 1 and len(stems[0]) < 4):
            continue
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(stems[0]), low):
            win = low[max(0, m.start() - 100): m.end() + 100]
            if all(re.search(r"(?<![a-z0-9])" + re.escape(st), win) for st in stems[1:]):
                return snip(m.start(), m.end())
    return None


OFFICE_APPS = {"word", "excel", "outlook", "powerpoint", "microsoft word", "microsoft excel", "microsoft outlook",
               "microsoft powerpoint", "ms word", "ms excel"}
STOP_WORDS = {"skills", "skill", "ability", "knowledge", "strong", "basic", "proficiency", "proficient", "experience",
              "work", "the", "and", "with", "for", "software", "excellent", "good", "using", "working"}


def field_years(session, candidate_id: str, job_id: str):
    """Years in CV roles whose O*NET occupation equals the job's, or shares its broad group (first 6 characters,
    e.g. 13-102x). Returns (years, role titles, occupation title, edge ids) or None if the job has no occupation."""
    jo = session.run("MATCH (:JobPosting {job_id: $j})-[f:FOR_ROLE]->(o:Occupation) "
                     "RETURN o.onet_soc_code AS soc, o.title AS title, f.edge_id AS e LIMIT 1", j=job_id).single()
    if not jo:
        return None
    rows = session.run("""
        MATCH (:Candidate {candidate_id: $c})-[h:HELD]->(x:Experience)-[a:AS_ROLE]->(o:Occupation)
        RETURN x.title AS title, x.duration_years AS y, o.onet_soc_code AS soc, h.edge_id AS e1, a.edge_id AS e2""",
                       c=candidate_id).data()
    hit = [r for r in rows if r["soc"] and r["soc"][:6] == jo["soc"][:6]]
    yrs = sum(r["y"] or 0 for r in hit)
    return yrs, [r["title"] for r in hit], jo["title"], [jo["e"], *[e for r in hit for e in (r["e1"], r["e2"])]]


def bundle(candidate_id: str, job_id: str, drv=None, max_facts: int = 25, cv_text: str | None = None) -> list[Fact]:
    drv = drv or driver()
    facts: list[Fact] = []
    cv_text = cv_text if cv_text is not None else cv_text_for(candidate_id)
    in_text: set[str] = set()
    with drv.session() as s:
        met = s.run("""
            MATCH (j:JobPosting {job_id: $j})-[hr:HAS_REQUIREMENT]->(q:Requirement)-[t:TARGETS]->(k:Skill)
                  <-[hs:HAS_SKILL]-(c:Candidate {candidate_id: $c})
            MATCH (ev:Evidence) WHERE ev.evidence_id IN hs.evidence_ids
            RETURN q.text AS req, q.importance AS imp, k.canonical_name AS skill, hr.edge_id AS e1, t.edge_id AS e2,
                   hs.edge_id AS e3, collect(ev.text)[0] AS quote ORDER BY imp DESC LIMIT $n""",
                    j=job_id, c=candidate_id, n=max_facts).data()
        by_skill = {}
        for r in met:                              # one fact per skill: its most specific requirement
            cur = by_skill.get(r["skill"])
            if cur is None or (r["imp"], len(r["req"])) > (cur["imp"], len(cur["req"])):
                by_skill[r["skill"]] = r
        for r in by_skill.values():
            facts.append(Fact("met", f"The posting's {r['imp'].lower()} requirement \"{r['req']}\" asks for "
                                     f"{r['skill']}; the CV states \"{r['quote']}\".", [r["e1"], r["e2"], r["e3"]]))
        gaps = s.run("""
            MATCH (j:JobPosting {job_id: $j})-[hr:HAS_REQUIREMENT]->(q:Requirement {importance: 'Required'})
                  -[t:TARGETS]->(k:Skill)
            WHERE NOT EXISTS { MATCH (:Candidate {candidate_id: $c})-[:HAS_SKILL]->(k) }
            RETURN q.text AS req, k.canonical_name AS skill, k.skill_id AS sid, t.surface AS surface,
                   hr.edge_id AS e1, t.edge_id AS e2
            LIMIT $n""", j=job_id, c=candidate_id, n=max_facts).data()
        gaps = list({r["sid"]: r for r in gaps}.values())
        for r in gaps:
            if POST_HIRE.search(r["req"] or ""):
                continue
            name = r["surface"] or r["skill"]          # the posting's own words, not a possibly wrong O*NET match
            quote = text_mention(cv_text, r["sid"], r["skill"], r["surface"])
            if quote:                                  # not extracted, but the CV text shows it: a strength, not a gap
                in_text.add(r["sid"])
                facts.append(Fact("met", f"The posting's required requirement \"{r['req']}\" asks for {name}; "
                                         f"the CV states \"{quote}\".", [r["e1"], r["e2"]]))
            else:
                facts.append(Fact("gap", f"The required \"{r['req']}\" asks for {name}, which the CV does not mention.",
                                  [r["e1"], r["e2"]]))
        bridges = s.run("""
            MATCH (j:JobPosting {job_id: $j})-[:HAS_REQUIREMENT]->(:Requirement {importance: 'Required'})
                  -[t:TARGETS]->(k:Skill)-[rel:RELATED_TO]-(k2:Skill)<-[hs:HAS_SKILL]-(c:Candidate {candidate_id: $c})
            WHERE NOT EXISTS { MATCH (c)-[:HAS_SKILL]->(k) }
            RETURN k.canonical_name AS missing, k.skill_id AS sid, k2.canonical_name AS have, t.edge_id AS e1,
                   rel.edge_id AS e2, hs.edge_id AS e3, rel.source AS src LIMIT $n""", j=job_id, c=candidate_id, n=max_facts).data()
        for r in bridges:
            if r["sid"] in in_text:
                continue
            facts.append(Fact("bridge", f"{r['missing']} (required, missing) is related to {r['have']}, which the "
                                        f"candidate has ({r['src']} link).", [r["e1"], r["e2"], r["e3"]]))
        exp = s.run("""
            MATCH (j:JobPosting {job_id: $j})-[hr:HAS_REQUIREMENT]->(q:Requirement) WHERE q.min_years IS NOT NULL
            WITH q, hr ORDER BY q.min_years DESC LIMIT 1
            MATCH (c:Candidate {candidate_id: $c})
            OPTIONAL MATCH (c)-[h:HELD]->(x:Experience)
            RETURN q.text AS req, q.min_years AS need, hr.edge_id AS e1, c.total_years_experience AS total,
                   sum(x.duration_years) AS summed, collect(h.edge_id) AS held""", j=job_id, c=candidate_id).single()
        if exp:
            have = exp["total"] if exp["total"] is not None else exp["summed"]
            field = field_years(s, candidate_id, job_id)
            if field is not None:              # D49: years in roles mapped to the job's O*NET occupation (or its group)
                yrs, roles, occ, cites = field
                verdict = "meets" if yrs >= exp["need"] else "falls short of"
                what = (f"roles mapped to the job's O*NET occupation or a closely related one ({occ}): "
                        f"{', '.join(roles[:3])}" if roles else f"no role mapped to the job's O*NET occupation ({occ})")
                facts.append(Fact("experience", f"The posting requires {exp['need']:g}+ years (\"{exp['req']}\"); the CV "
                                                f"shows about {yrs:.1f} years in {what}, which {verdict} it"
                                                + (f" (about {have:.1f} years in total across all roles)." if have else "."),
                                  [exp["e1"], *cites[:5]]))
            elif have:
                verdict = "meets" if have >= exp["need"] else "falls short of"
                facts.append(Fact("experience", f"The posting requires {exp['need']:g}+ years (\"{exp['req']}\"); the CV's "
                                                f"listed roles add up to about {have:.1f} years in total (across all roles, not only in "
                                                f"this field), which {verdict} the number.",
                                  [exp["e1"], *exp["held"][:5]]))
        occ = s.run("""
            MATCH (j:JobPosting {job_id: $j})-[f:FOR_ROLE]->(o:Occupation)<-[a:AS_ROLE]-(x:Experience)
                  <-[h:HELD]-(:Candidate {candidate_id: $c})
            RETURN o.title AS occ, x.title AS role, f.edge_id AS e1, a.edge_id AS e2, h.edge_id AS e3 LIMIT 3""",
                    j=job_id, c=candidate_id).data()
        for r in occ:
            facts.append(Fact("occupation", f"The job and the candidate's past role \"{r['role']}\" both map to the "
                                            f"O*NET occupation {r['occ']}.", [r["e1"], r["e2"], r["e3"]]))
    return facts


def template_explanation(candidate_id: str, job_id: str, facts: list[Fact]) -> Explanation:
    """Classical baseline: one sentence per fact type, matched and missing skills listed with citations."""
    ex = Explanation(candidate_id, job_id, "template")
    met = [f for f in facts if f.kind == "met"]
    gaps = [f for f in facts if f.kind == "gap"]
    skill = lambda f: re.search(r"asks for (.+?)(?:;|, which)", f.text).group(1)
    if met:
        ex.sentences.append({"text": "Matched skills: " + ", ".join(sorted({skill(f) for f in met})) + ".",
                             "cites": sorted({e for f in met for e in f.edge_ids})})
    if gaps:
        ex.sentences.append({"text": "Missing required skills: " + ", ".join(sorted({skill(f) for f in gaps})) + ".",
                             "cites": sorted({e for f in gaps for e in f.edge_ids})})
    for f in facts:
        if f.kind in ("req_met", "req_gap", "experience", "occupation", "bridge"):
            ex.sentences.append({"text": f.text, "cites": f.edge_ids})
    for s in ex.sentences:
        s["verdict"] = "supported"
    return ex


EXPLAIN_PROMPT = """Explain to a job seeker how well their CV matches this job. Use ONLY the facts below; each
fact has an id in brackets. Write exactly this structure, one idea per sentence:
1-2 sentences on the most important strengths (prefer "relevant", "req_met" and "met" facts),
1-2 sentences on the most important gaps (prefer "req_gap" facts, then "gap" facts), and
1 sentence with one concrete next step that follows from a gap or bridge. At most 5 sentences in total: combine
related gaps into one sentence rather than listing each separately.
If there are no strengths or no gaps among the facts, say so plainly in one sentence instead of inventing any. Every sentence must cite the ids of the facts it uses, e.g. [3] or [1][4].
Do not mention anything that is not in the facts. If no fact is a gap, do not claim any gap.
Name the most important strengths and the most important gaps; do not pad with minor ones. Requirement facts
(req_met / req_gap) describe whole requirements such as field experience, degrees and licences: use them first.
Every sentence must stand on its own: do not start with "It also", "Also", "However" or a pronoun that refers to an
earlier sentence.
The experience fact gives TOTAL years across all roles: never describe them as years in a specific field, role or
industry, and do not say they satisfy a field-specific years requirement.
Facts:
{facts}
Reply JSON {{"sentences": [{{"text": "...", "cites": [fact ids]}}]}}."""

CRITIC_PROMPT = """You check an explanation sentence against the facts it cites and against the CV. Answer whether
every claim in the sentence is stated or directly implied by the cited facts (a suggested next step is fine if it
follows from a cited gap) AND is not contradicted by the CV text. Reject a sentence that says the CV lacks
something the CV shows (even in other words), or that presents total years as years in a specific field.
Sentence: "{sentence}"
Cited facts:
{facts}
CV text:
{cv}
Reply JSON {{"supported": true|false, "reason": "<short>"}}."""

VERIFY_GAPS_PROMPT = """Each line below is a skill or qualification a job posting requires. For each one, decide whether
the CV text shows it, in any wording (synonyms, abbreviations, a described activity that clearly involves it, or a
broader item that covers it, e.g. "MS Office" covers Excel). Be strict: a related but different skill does not
count. When it is shown, copy a short exact quote (3-15 words) from the CV that shows it.
Requirements:
{gaps}
CV text:
{cv}
Reply JSON {{"shown": [{{"id": <number>, "quote": "<exact CV words>"}}]}} listing only the ones the CV shows."""


REQUIREMENT_PROMPT = """Below are requirements from a job posting and a CV. For each requirement decide whether the CV
shows it is met. Be strict and literal:
- experience requirements: the years must be in the stated field, role or industry (do not count unrelated years),
  and "recent" requirements need recent experience;
- education requirements: a degree in a closely related field counts as met when the posting says "or related",
  "similar" or "equivalent" (e.g. an MFA in Interior Architecture and Design meets "degree in Interior Design");
  otherwise a related degree is "partly";
- credential and licence requirements: the CV must name the licence or certificate; do not assume a state licence;
- if the CV says something is in progress or planned, it is not met;
- conditions of employment a CV cannot show (background or credit checks, drug screens, physical ability, work
  authorization, willingness to travel or work shifts) and anything to be done after hiring ("within 24 months",
  "must obtain", post-hire filings or training) get status "n/a".
For "met" and "partly", copy a short exact quote (3-20 words) from the CV as evidence.
Requirements:
{reqs}
CV text:
{cv}
Reply JSON {{"results": [{{"id": <number>, "status": "met"|"partly"|"not_met"|"n/a", "quote": "<exact CV words or empty>",
"why": "<max 15 words>"}}]}} with one entry per requirement."""


def requirement_facts(router, job_id: str, cv_text: str | None, *, private: bool, provider=None, model=None,
                      drv=None, max_reqs: int = 12) -> list[Fact]:
    """Requirement-level facts (D48): the posting's Experience / Education / Credential requirements checked against
    the CV, so gaps such as a different industry, a missing licence or non-recent experience reach the explainer.
    A met/partly verdict counts only with a quote that really occurs in the CV; each fact cites the HAS_REQUIREMENT
    edge."""
    if not cv_text or router is None:
        return []
    drv = drv or driver()
    with drv.session() as s:
        reqs = s.run("""
            MATCH (j:JobPosting {job_id: $j})-[hr:HAS_REQUIREMENT]->(q:Requirement)
            WHERE q.requirement_type IN ['Experience', 'Education', 'Credential']
            RETURN q.text AS text, q.importance AS imp, q.requirement_type AS type, hr.edge_id AS e
            ORDER BY q.importance DESC, q.requirement_type LIMIT $n""", j=job_id, n=max_reqs).data()
    if not reqs:
        return []
    listing = "\n".join(f"{n}. [{r['imp']} {r['type'].lower()}] {r['text']}" for n, r in enumerate(reqs))
    cv_norm = _norm_ws(cv_text)

    def run(k):
        try:
            reply = router.chat("verify_gaps", [{"role": "user", "content": REQUIREMENT_PROMPT.format(
                reqs=listing, cv=cv_text[:8000])}], private=private, provider=provider, model=model, run=k,
                max_tokens=1500)
            res = json.loads(reply.text).get("results", [])
        except Exception:
            return {}
        out = {}
        for x in res if isinstance(res, list) else []:
            try:
                n = int(x.get("id"))
            except (TypeError, ValueError, AttributeError):
                continue
            if 0 <= n < len(reqs):
                st = str(x.get("status", "")).lower()
                q = str(x.get("quote") or "")
                if st in ("met", "partly") and not (len(q) >= 3 and _norm_ws(q) in cv_norm):
                    st = "unverified"                 # a met/partly verdict needs a real CV quote
                out[n] = (st, q, str(x.get("why") or "").strip().rstrip("."))
        return out

    first, second = run(0), run(1)                # D49: two independent checks must agree
    post_hire = POST_HIRE
    out = []
    for n in sorted(set(first) & set(second)):
        (s1, quote, why), (s2, q2, _) = first[n], second[n]
        if s1 == "not_met" and s2 == "not_met":
            status = "not_met"
        elif s1 in ("met", "partly") and s2 in ("met", "partly"):
            status = "met" if s1 == s2 == "met" else "partly"
        else:
            continue                              # disagreement or n/a: no claim either way
        r = reqs[n]
        if post_hire.search(r["text"]):
            continue
        imp = r["imp"].lower()
        if status in ("met", "partly"):
            verb = "meets" if status == "met" else "partly meets"
            out.append(Fact("req_met", f'The posting\'s {imp} {r["type"].lower()} requirement "{r["text"]}": the CV '
                                       f'{verb} it ("{quote}"){"; " + why if why and status == "partly" else ""}.', [r["e"]]))
        elif status == "not_met":
            out.append(Fact("req_gap", f'The posting\'s {imp} {r["type"].lower()} requirement "{r["text"]}" is not '
                                       f'shown in the CV{"; " + why if why else ""}.', [r["e"]]))
    return out


RELEVANT_PROMPT = """A job posting and a CV are below. Pick the 1 or 2 pieces of the candidate's experience that are
most relevant to the posting's main duties. For each, copy an exact quote from the CV (5-25 words) and name the
posting duty it matches in a few words. Pick only genuinely relevant experience; reply with an empty list if none.
Job title: {title}
Posting:
{job}
CV text:
{cv}
Reply JSON {{"relevant": [{{"quote": "<exact CV words>", "duty": "<posting duty, max 12 words>"}}]}}."""


def relevant_experience(router, candidate_id: str, job_id: str, cv_text: str | None, *, private: bool,
                        provider=None, model=None, drv=None) -> list[Fact]:
    """D49: the CV's most job-relevant experience as cited strengths. The quote must occur in the CV text, and the
    fact cites the HELD edge of the experience whose Evidence overlaps the quote most (no overlap -> no fact)."""
    if not cv_text or router is None:
        return []
    drv = drv or driver()
    with drv.session() as s:
        job = s.run("MATCH (j:JobPosting {job_id: $j}) RETURN j.title AS t", j=job_id).single()
        held = s.run("""MATCH (:Candidate {candidate_id: $c})-[h:HELD]->(x:Experience)
                        OPTIONAL MATCH (ev:Evidence) WHERE ev.evidence_id IN h.evidence_ids
                        RETURN h.edge_id AS e, x.title AS title, collect(ev.text) AS ev""", c=candidate_id).data()
    if not held:
        return []
    jtext = job_text_for(job_id)
    if not jtext:
        return []
    try:
        reply = router.chat("verify_gaps", [{"role": "user", "content": RELEVANT_PROMPT.format(
            title=(job or {}).get("t") or "", job=jtext[:8000], cv=cv_text[:8000])}], private=private,
            provider=provider, model=model, max_tokens=700)
        picks = json.loads(reply.text).get("relevant", [])
    except Exception:
        return []
    cv_norm, out = _norm_ws(cv_text), []
    starts = []                                   # where each role's header (its Evidence span) sits in the CV
    for h in held:
        pos = [cv_norm.find(_norm_ws(e)) for e in h["ev"] if e]
        pos = [p for p in pos if p >= 0]
        if pos:
            starts.append((min(pos), h))
    for x in (picks if isinstance(picks, list) else [])[:2]:
        quote, duty = str((x or {}).get("quote", "")), str((x or {}).get("duty", "")).strip().rstrip(".")
        qpos = cv_norm.find(_norm_ws(quote))
        if len(quote) < 5 or qpos < 0 or not duty:
            continue
        before = [(p, h) for p, h in starts if p <= qpos]
        if not before:                            # not under any role (e.g. a skills list): no HELD edge to cite
            continue
        best = max(before, key=lambda t: t[0])[1]
        out.append(Fact("relevant", f'For the posting\'s duty "{duty}", the CV\'s role "{best["title"]}" states "{quote}".',
                        [best["e"]]))
    return out


def _norm_ws(x: str) -> str:
    return re.sub(r"\s+", " ", str(x)).strip().lower()


def verify_gaps(router, facts: list[Fact], cv_text: str | None, *, private: bool, provider=None, model=None) -> list[Fact]:
    """Semantic gap check (D47): an LLM marks gap facts the CV shows in other words. A gap becomes a "met" fact only
    if the quote it gives really occurs in the CV text, so a hallucinated quote changes nothing. Private CVs use the
    route's local model (verify_gaps -> Ollama)."""
    gaps = [i for i, f in enumerate(facts) if f.kind == "gap"]
    if not gaps or not cv_text or router is None:
        return facts
    listing = "\n".join(f"{n}. " + re.sub(r", which the CV does not mention\.$", "", facts[i].text)
                         .replace("The required ", "") for n, i in enumerate(gaps))
    try:
        reply = router.chat("verify_gaps", [{"role": "user", "content": VERIFY_GAPS_PROMPT.format(
            gaps=listing, cv=cv_text[:8000])}], private=private, provider=provider, model=model, max_tokens=900)
        shown = json.loads(reply.text).get("shown", [])
    except Exception:
        return facts
    cv_norm = _norm_ws(cv_text)
    out = list(facts)
    for x in shown if isinstance(shown, list) else []:
        try:
            n, quote = int(x.get("id")), str(x.get("quote", ""))
        except (TypeError, ValueError, AttributeError):
            continue
        if not 0 <= n < len(gaps) or len(quote) < 3 or _norm_ws(quote) not in cv_norm:
            continue
        f = facts[gaps[n]]
        m = re.match(r'The required "(.*)" asks for (.*), which the CV does not mention\.$', f.text)
        if m:
            out[gaps[n]] = Fact("met", f'The posting\'s required requirement "{m.group(1)}" asks for {m.group(2)}; '
                                       f'the CV states "{quote}".', f.edge_ids)
    return out


def _numbered(facts):
    return "\n".join(f"[{i}] ({f.kind}) {f.text}" for i, f in enumerate(facts))


def llm_explanation(router, candidate_id: str, job_id: str, facts: list[Fact], *, private: bool,
                    provider=None, model=None, max_rounds: int = 3, critic_provider=None,
                    critic_model=None, cv_text: str | None = None, fallback: bool = True) -> Explanation:
    ex = Explanation(candidate_id, job_id, f"llm:{provider or router.route('explain')[0]}/{model or router.route('explain')[1]}")
    if not facts:
        return ex
    kw = dict(private=private, provider=provider, model=model)
    feedback, keep = "", []
    for rnd in range(max_rounds):
        ex.rounds = rnd + 1
        prompt = EXPLAIN_PROMPT.format(facts=_numbered(facts)) + feedback
        try:
            out = json.loads(router.chat("explain", [{"role": "user", "content": prompt}], run=rnd, max_tokens=700, **kw).text)
            draft = out.get("sentences", []) if isinstance(out, dict) else []
        except (json.JSONDecodeError, AttributeError):
            draft = []
        sentences = []
        for s in draft:
            if not isinstance(s, dict) or not s.get("text"):
                continue
            idx = [int(c) for c in s.get("cites", []) if str(c).isdigit()] or \
                  [int(c) for c in re.findall(r"\[(\d+)\]", str(s["text"]))]       # inline-only citations
            text = re.sub(r"\s*(\[\d+\])+", "", str(s["text"])).strip()   # citations live in "cites", not the prose
            sentences.append({"text": text, "fact_idx": idx,
                              "cites": sorted({e for i in idx if 0 <= i < len(facts) for e in facts[i].edge_ids}),
                              "bad_ids": [i for i in idx if not 0 <= i < len(facts)]})
        verdicts = critic(router, sentences, facts, private=private, provider=critic_provider, model=critic_model,
                          cv_text=cv_text)
        keep = [s for s, v in zip(sentences, verdicts) if v["verdict"] == "supported"]
        bad = [dict(s, **v) for s, v in zip(sentences, verdicts) if v["verdict"] != "supported"]
        ex.rejected += bad
        if not bad:
            break
        feedback = "\nYour previous draft had unsupported sentences; rewrite without them:\n" + \
                   "\n".join(f"- \"{b['text']}\" ({b['reason']})" for b in bad)
    ex.sentences = [{"text": s["text"], "cites": s["cites"], "verdict": "supported"} for s in keep]
    if not ex.sentences and fallback:          # never show an empty explanation: the cited template instead (D48)
        ex.sentences = template_explanation(candidate_id, job_id, facts).sentences
        ex.method += "+template_fallback"
    return ex


def critic(router, sentences: list[dict], facts: list[Fact], *, private: bool, provider=None, model=None,
           cv_text: str | None = None) -> list[dict]:
    """Rule check (citations exist and are in the bundle), then an LLM entailment check per sentence."""
    out = []
    for s in sentences:
        if not s.get("fact_idx"):
            out.append({"verdict": "rejected", "reason": "no citation"})
            continue
        if s.get("bad_ids"):
            out.append({"verdict": "rejected", "reason": f"cites ids not in the bundle: {s['bad_ids']}"})
            continue
        if router is None:
            out.append({"verdict": "supported", "reason": "rule check only"})
            continue
        cited = "\n".join(f"[{i}] {facts[i].text}" for i in s["fact_idx"])
        try:
            v = json.loads(router.chat("critic", [{"role": "user", "content": CRITIC_PROMPT.format(
                sentence=s["text"], facts=cited, cv=(cv_text or "(not available)")[:8000])}], private=private,
                max_tokens=200, provider=provider, model=model).text)
            ok = bool(v.get("supported"))
            out.append({"verdict": "supported" if ok else "rejected", "reason": v.get("reason", "")})
        except Exception as e:
            out.append({"verdict": "rejected", "reason": f"critic failed: {type(e).__name__}"})
    return out


def explain(candidate_id: str, job_id: str, router=None, *, private: bool = True, method: str = "llm",
            cv_text: str | None = None, **kw) -> tuple[Explanation, list[Fact]]:
    cv_text = cv_text if cv_text is not None else cv_text_for(candidate_id)
    facts = bundle(candidate_id, job_id, cv_text=cv_text)
    if method == "template" or router is None:
        return template_explanation(candidate_id, job_id, facts), facts
    facts = enrich(router, facts, job_id, cv_text, private=private, candidate_id=candidate_id)
    return llm_explanation(router, candidate_id, job_id, facts, private=private, cv_text=cv_text, **kw), facts


def enrich(router, facts: list[Fact], job_id: str, cv_text: str | None, *, private: bool, provider=None,
           model=None, candidate_id: str | None = None) -> list[Fact]:
    """D47 semantic gap check + D48 requirement-level facts + D49 most-relevant-experience facts."""
    facts = verify_gaps(router, facts, cv_text, private=private, provider=provider, model=model)
    req = requirement_facts(router, job_id, cv_text, private=private, provider=provider, model=model)
    rel = relevant_experience(router, candidate_id, job_id, cv_text, private=private, provider=provider,
                              model=model) if candidate_id else []
    return req + facts + rel
