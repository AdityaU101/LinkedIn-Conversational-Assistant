"""Phase 10 tests (guide "required tests" that apply here): finite Rasch estimates, bootstrap column
consistency, symmetric dependency typing, strict threshold increase on order edges, DAG + reduction checks,
unknown-vs-zero handling in the vocabulary matcher, system tier rules, and the kappa analysis."""

import networkx as nx
import numpy as np
import pandas as pd

from graph.skill_order import binary_dependencies, order_edges
from graph.skill_stats import find, fit_rasch, group_bootstrap, requirements, tiers


def synthetic(n=600, seed=23):
    """The guide's synthetic input (code A): A -> B -> C nested, D and E independent."""
    rng = np.random.default_rng(seed)
    A = rng.binomial(1, .7, n)
    B = rng.binomial(1, np.where(A == 1, .45, .02))
    C = rng.binomial(1, np.where(B == 1, .4, .01))
    return np.c_[A, B, C, rng.binomial(1, .3, n), rng.binomial(1, .25, n)]


def test_rasch_finite_and_ordered():
    X = synthetic()
    theta, b = fit_rasch(X)
    assert np.isfinite(theta).all() and np.isfinite(b).all()
    assert abs(b.mean()) < 1e-6                       # centered
    assert b[0] < b[1] < b[2]                         # A most endorsed, C least


def test_bootstrap_columns_consistent():
    X = synthetic()
    groups = np.arange(len(X)) // 2                   # pairs of documents share a group
    boot, failed = group_bootstrap(X.astype(float), groups, B=8)
    assert failed == 0 and boot.shape == (8, X.shape[1]) and np.isfinite(boot).all()


def test_tiers_only_placed():
    b = np.array([-2, -1, 0, 1, 2, 3.0])
    se = np.array([.1, .1, .1, .1, .1, 2.0])
    t = tiers(b, se, np.array([1, 1, 1, 1, 1, 1], bool))
    assert t[-1] == "unplaced" and t[0] == "lower" and t[4] == "higher"


def test_dependency_symmetric_and_order_dag():
    X = synthetic()
    W = binary_dependencies(X, C=1.0)
    assert np.allclose(W, W.T) and (np.diag(W) == 0).all()
    _, b = fit_rasch(X)
    groups = np.arange(len(X))
    boot, _ = group_bootstrap(X.astype(float), groups, B=40)
    edges = order_edges(X, b, boot, W > 0)
    assert all(b[i] < b[j] for i, j, *_ in edges)    # strict threshold increase
    G = nx.DiGraph([(i, j) for i, j, *_ in edges])
    G.add_nodes_from(range(X.shape[1]))
    assert nx.is_directed_acyclic_graph(G)
    H = nx.transitive_reduction(G)
    assert all(nx.has_path(H, u, v) for u, v in G.edges)
    assert (0, 1) in G.edges and (1, 2) in G.edges   # the guide's smoke test keeps A -> B and B -> C
    assert G.degree(3) == 0 and G.degree(4) == 0     # independent skills stay unplaced


def test_vocabulary_matcher():
    text = "You will excel in a fast team. Skills: Microsoft Excel, Word and PowerPoint. Python is a plus."
    got = {m.label: (m.start, m.end, m.surface) for m in find(text)}
    assert "Microsoft Excel" in got and got["Microsoft Excel"][2] == "Microsoft Excel"
    assert "Microsoft Word" in got and "Microsoft PowerPoint" in got
    assert text[got["Python"][0]:got["Python"][1]] == "Python"
    assert len([m for m in find(text) if m.label == "Microsoft Excel"]) == 1   # "excel in" is not the tool
    assert find("The word of the day.") == []         # ambiguous word without an office tool nearby
    req = requirements(text)
    assert req["onet:tool:python"]["importance"] == "Preferred"
    assert req["onet:tool:microsoft-excel"]["importance"] == "Required"


def test_system_tier_rules():
    from ranking.difficulty import report
    job = "Requirements: Microsoft Excel and Microsoft Word. Microsoft PowerPoint required."
    assert report("Skilled in Microsoft Excel, Microsoft Word and PowerPoint.", job).tier == "Easy"
    assert report("I like cooking.", job).tier == "Hard"
    r = report("I like cooking.", "We are a friendly team.")
    assert r.tier == "Medium" and r.coverage is None   # undefined coverage, flagged
    hard = report("Microsoft Excel, Microsoft Word.", "Must know Microsoft Excel, Microsoft Word and SAS.")
    assert hard.tier == "Hard" and "SAS" in hard.basis  # a higher-tier required gap


def test_agreement_kappa_and_verdict():
    from eval import agreement as ag
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 80)
    assert ag._k(y, y, "quadratic") == 1.0
    noisy = np.where(rng.random(80) < 0.2, rng.integers(0, 3, 80), y)
    df = pd.DataFrame({"cv_id": np.repeat(list("abcd"), 20), "fit:rater_A": y, "fit:rater_B": noisy,
                       "fit:judge": y})
    v = ag.judge_vs_raters(df, "fit", "judge")
    assert v["delta"] > 0 and v["verdict"] in ("matches", "exceeds")


def test_gap_check_reads_cv_text():
    from agents.explainer import text_mention
    cv = "Highlights: ArchiCAD, Adobe Photoshop, MS Office. Expert at multitasking to meet deadlines."
    assert text_mention(cv, "onet:tool:adobe-photoshop", "Adobe Photoshop")          # vocabulary match
    assert text_mention(cv, "free:excel", "Excel")                                   # MS Office covers its apps
    assert text_mention(cv, "free:meeting-deadlines", "meeting deadlines")           # stem match
    assert text_mention(cv, "onet:tool:autodesk-revit", "Autodesk Revit") is None    # a real gap stays a gap
    assert text_mention(None, "x", "Photoshop") is None


def test_explanation_never_empty_and_prose_has_no_ids():
    from agents.explainer import Fact, llm_explanation

    class Stub:                       # writes one sentence with inline ids, critic rejects everything
        def route(self, task):
            return ("stub", "stub")

        def chat(self, task, messages, **kw):
            import json as _j
            text = '{"sentences": [{"text": "You meet the Excel need [0].", "cites": []}]}' if task == "explain" \
                else '{"supported": false, "reason": "no"}'
            return type("R", (), {"text": text})()

    facts = [Fact("met", 'The posting\'s required requirement "Excel" asks for Excel; the CV states "Excel".', ["e1"])]
    ex = llm_explanation(Stub(), "c", "j", facts, private=False)
    assert ex.sentences and ex.method.endswith("template_fallback")
    assert all("[" not in s["text"] for s in ex.rejected)


def test_post_hire_filter():
    from agents.explainer import POST_HIRE
    for t in ("Contracting Professional Certification must be met within 24-months of hire.",
              "Submit a Confidential Financial Disclosure Report (OGE450) upon entry, and annually thereafter.",
              "CCHT certification (for dialysis unit only)", "Fundamentals of Nursing Course if a nursing student"):
        assert POST_HIRE.search(t), t
    for t in ("Bachelor's degree in Accounting", "Current Georgia Certified Nursing Assistant", "5+ years of B2B sales"):
        assert not POST_HIRE.search(t), t


def test_builder_uses_context_occupation_mapper():
    import pandas as pd
    from graph.build import Builder
    from graph.normalize import OccupationMapper

    class Stub:                                    # picks the candidate whose title says "Real Estate"
        cfg = {"public_sources": ["kaggle_resume_dataset"]}

        def chat(self, task, messages, **kw):
            import re
            opts = re.findall(r"^(\d+)\. (.+?) \(", messages[0]["content"], re.M)
            pick = next((n for n, t in opts if "Real Estate" in t), None)
            return type("R", (), {"text": f'{{"choice": {pick if pick is not None else "null"}}}'})()

    docs = pd.DataFrame([{"doc_id": "d1", "source": "kaggle_resume_dataset", "text": "x"}])
    b = Builder(docs, normalizer=None, occ=OccupationMapper(Stub()))
    b.public = {"kaggle_resume_dataset"}
    soc, title, _ = b.occupation("Sales Agent", "Prepare contracts, leases and deeds; show residential properties to "
                                               "buyers; real estate listings.", "d1", "CV role")
    assert title and "Real Estate" in title
