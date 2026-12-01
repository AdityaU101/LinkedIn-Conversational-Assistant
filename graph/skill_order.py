"""Statistical skill layer: binary dependency networks and a gated CORPUS_PRECEDES order DAG (Phase 10, step 9).

Guide sections 04, 06, 07 and code B/C (`Skills_Partial_Orders_GNN_Student_Guide_9837.pdf`).

  python -m graph.skill_order            # networks + order DAG -> eval/results/skill_order.json,
                                         #   eval/results/figs/skill_hasse.png, and the Neo4j statistical layer
  python -m graph.skill_order --no-neo4j

* Dependency network: L1 logistic neighbourhood selection per skill (guide code B), AND rule (both regressions
  select the edge with the same sign). Fitted separately on resumes (Kaggle train) and jobs (working-set train),
  on the same eligible columns as the Rasch fit (>= 20 mentions and non-mentions in that corpus). C is chosen by
  held-out log-loss on the dev split. Stability: B group-bootstrap refits; an edge is kept if it is selected
  with the same sign in >= 80% of refits. Types: POS/NEG_RESUME_DEP, POS/NEG_JOB_DEP.
* Order edges i -> j (guide section 06 gates, resume-based): stable positive resume dependency; >= 20 resumes
  mention both; mean b_j > b_i and the 5% quantile of the bootstrap gap b_j - b_i > delta = 0.2; nesting
  C(i|j) >= 0.8 and C(j|i) <= 0.6. Stored as CORPUS_PRECEDES (not a prerequisite). DAG check, transitive
  reduction for display, isolates marked unplaced.
* Neo4j: a separate layer of `SkillStat` nodes (rasch b, se, tier) with the typed edges above and STAT_OF links
  to the extracted Skill nodes. Edges carry source = 'Statistical', support and cohort, no Evidence, so the
  explainer (which only reads extracted edges) can never cite them.
"""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression

from graph.skill_stats import CACHE, MIN_MENTIONS, SEED, labels, matrices, train_cohort

OUT = Path("eval/results/skill_order.json")
FIG = Path("eval/results/figs/skill_hasse.png")
GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
STABLE = 0.8
DELTA, MIN_BOTH, NEST_HI, NEST_LO = 0.2, 20, 0.8, 0.6
VERSION = "stat-1.0"


def _fit_one(X, i, C):
    cols = np.arange(X.shape[1]) != i
    if np.unique(X[:, i]).size < 2:
        return None, cols
    m = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C, max_iter=3000, random_state=0)
    m.fit(X[:, cols], X[:, i])
    return m, cols


def binary_dependencies(X, C=0.1):
    """Guide code B: neighbourhood selection + AND rule. Returns the symmetric weight matrix W."""
    X = np.asarray(X, dtype=int)
    s = X.shape[1]
    Bm = np.zeros((s, s))
    for i in range(s):
        m, cols = _fit_one(X, i, C)
        if m is not None:
            Bm[i, cols] = m.coef_[0]
    same = Bm * Bm.T > 0
    W = np.where(same, (Bm + Bm.T) / 2, 0.0)
    np.fill_diagonal(W, 0.0)
    return W


def choose_C(Xtr, Xdev) -> tuple[float, dict]:
    """Mean held-out log-loss of the neighbourhood regressions on dev documents, per C."""
    scores = {}
    for C in GRID:
        ll = []
        for i in range(Xtr.shape[1]):
            m, cols = _fit_one(Xtr, i, C)
            if m is None:
                continue
            p = np.clip(m.predict_proba(Xdev[:, cols])[:, 1], 1e-6, 1 - 1e-6)
            y = Xdev[:, i]
            ll.append(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        scores[C] = float(np.mean(ll))
    return min(scores, key=scores.get), scores


def stability(X, groups, C, B, seed=SEED):
    """Share of group-bootstrap refits selecting each edge positive / negative."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    pos = np.zeros((X.shape[1],) * 2)
    neg = np.zeros_like(pos)
    for _ in range(B):
        rows = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        W = binary_dependencies(X[rows], C)
        pos += W > 0
        neg += W < 0
    return pos / B, neg / B


def order_edges(X, b, boot_b, stable_pos, delta=DELTA, min_both=MIN_BOTH):
    """Guide code C: candidate statistical comparisons i -> j (b_i < b_j), not prerequisites."""
    X = np.asarray(X, dtype=float)
    counts = X.sum(0)
    both = X.T @ X
    edges = []
    for i in range(X.shape[1]):
        for j in range(X.shape[1]):
            if i == j or not stable_pos[i, j]:
                continue
            if b[j] <= b[i] + delta:
                continue
            lower = np.quantile(boot_b[:, j] - boot_b[:, i], .05)
            if lower <= delta or both[i, j] < min_both:
                continue
            if counts[i] == 0 or counts[j] == 0:
                continue
            if both[i, j] / counts[j] >= NEST_HI and both[i, j] / counts[i] <= NEST_LO:
                edges.append((i, j, float(lower), int(both[i, j])))
    assert all(b[i] < b[j] for i, j, *_ in edges)
    return edges


def gate_counts(X, b, boot_b, stable_pos) -> dict:
    """How many ordered pairs survive each successive gate (reported, as the guide asks)."""
    X = np.asarray(X, dtype=float)
    counts, both = X.sum(0), X.T @ X
    S = X.shape[1]
    stage = {"stable_positive": 0, "threshold_gap": 0, "support": 0, "nesting": 0}
    for i in range(S):
        for j in range(S):
            if i == j or not stable_pos[i, j]:
                continue
            stage["stable_positive"] += 1 if b[j] > b[i] else 0
            if b[j] <= b[i] + DELTA or np.quantile(boot_b[:, j] - boot_b[:, i], .05) <= DELTA:
                continue
            stage["threshold_gap"] += 1
            if both[i, j] < MIN_BOTH:
                continue
            stage["support"] += 1
            if both[i, j] / counts[j] >= NEST_HI and both[i, j] / counts[i] <= NEST_LO:
                stage["nesting"] += 1
    return stage


def run(B: int = 100, neo4j: bool = True) -> dict:
    m = matrices()
    cols = list(m["cols"])
    lab = labels()
    rz = np.load(CACHE / "rasch.npz", allow_pickle=True)
    rcols, b, boot_b = list(rz["cols"]), rz["b"], rz["boot"]
    ridx = [cols.index(c) for c in rcols]
    XR, gR = train_cohort(m)
    XR = XR[:, ridx].astype(int)
    dev = (m["r_split"] == "dev") & (m["XR"].sum(1) >= 1)
    XRdev = m["XR"][dev][:, ridx].astype(int)
    out = {"version": VERSION, "rules": {"grid_C": GRID, "stable_share": STABLE, "bootstrap": B, "delta": DELTA,
                                         "min_both": MIN_BOTH, "nesting": [NEST_HI, NEST_LO], "seed": SEED}}
    layers = {}
    # resumes
    C_r, ll_r = choose_C(XR, XRdev)
    W_r = binary_dependencies(XR, C_r)
    p_r, n_r = stability(XR, gR, C_r, B)
    layers["RESUME"] = (rcols, W_r, p_r, n_r, XR)
    # jobs: own eligible columns
    jt, jd = m["j_split"] == "train", m["j_split"] == "dev"
    XJall = m["XJ"]
    nj = XJall[jt].sum(0)
    jel = [k for k in range(len(cols)) if nj[k] >= MIN_MENTIONS and jt.sum() - nj[k] >= MIN_MENTIONS]
    rows = jt & (XJall.sum(1) >= 1)
    XJ = XJall[rows][:, jel].astype(int)
    XJdev = XJall[jd & (XJall.sum(1) >= 1)][:, jel].astype(int)
    C_j, ll_j = choose_C(XJ, XJdev)
    W_j = binary_dependencies(XJ, C_j)
    p_j, n_j = stability(XJ, m["j_group"][rows], C_j, max(20, B // 2))
    layers["JOB"] = ([cols[k] for k in jel], W_j, p_j, n_j, XJ)
    out["networks"] = {}
    dep_edges = []
    for name, (cc, W, p, n, X) in layers.items():
        co = X.T @ X
        kept = []
        for i in range(len(cc)):
            for j in range(i + 1, len(cc)):
                for sign, share in (("POS", p[i, j]), ("NEG", n[i, j])):
                    if share >= STABLE:
                        kept.append({"type": f"{sign}_{name}_DEP", "a": cc[i], "b": cc[j], "a_label": lab[cc[i]],
                                     "b_label": lab[cc[j]], "weight": round(float(W[i, j]), 4),
                                     "stability": round(float(share), 3), "co_mentions": int(co[i, j])})
        dep_edges += kept
        out["networks"][name.lower()] = {
            "skills": len(cc), "documents": int(len(X)), "C": (C_r if name == "RESUME" else C_j),
            "heldout_logloss": {str(k): round(v, 5) for k, v in (ll_r if name == "RESUME" else ll_j).items()},
            "edges_point_fit": int((np.triu(W, 1) != 0).sum()),
            "stable_pos": sum(e["type"].startswith("POS") for e in kept),
            "stable_neg": sum(e["type"].startswith("NEG") for e in kept),
            "top_edges": sorted(kept, key=lambda e: -abs(e["weight"]))[:15]}
    # order DAG on resume layer
    stable_pos = p_r >= STABLE
    edges = order_edges(XR, b, boot_b, stable_pos)
    out["order_gates_surviving"] = gate_counts(XR, b, boot_b, stable_pos)
    G = nx.DiGraph()
    G.add_nodes_from(rcols)
    G.add_edges_from((rcols[i], rcols[j]) for i, j, *_ in edges)
    assert nx.is_directed_acyclic_graph(G)
    H = nx.transitive_reduction(G)
    H.add_nodes_from(G.nodes)
    assert all(nx.has_path(H, u, v) for u, v in G.edges)            # reachability preserved
    closure = nx.transitive_closure_dag(G)
    placed = {n for n in G if G.degree(n) > 0}
    out["order"] = {
        "edges": [{"lower": rcols[i], "higher": rcols[j], "lower_label": lab[rcols[i]], "higher_label": lab[rcols[j]],
                   "b_lower": round(float(b[i]), 3), "b_higher": round(float(b[j]), 3), "gap_q05": round(lo, 3),
                   "co_mentions": nb, "in_hasse": H.has_edge(rcols[i], rcols[j])} for i, j, lo, nb in edges],
        "hasse_edges": H.number_of_edges(), "closure_pairs": closure.number_of_edges(),
        "comparable_skills": len(placed), "unplaced_or_isolated": sorted(lab[c] for c in rcols if c not in placed),
        "is_dag": True, "relation": "CORPUS_PRECEDES (stable related endorsement pattern, not a prerequisite)"}
    OUT.write_text(json.dumps(out, indent=1))
    hasse_plot(H, {c: float(b[k]) for k, c in enumerate(rcols)}, lab)
    if neo4j:
        out["neo4j"] = write_neo4j(dep_edges, out["order"]["edges"])
        OUT.write_text(json.dumps(out, indent=1))
    return out


def hasse_plot(H, b, lab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.parent.mkdir(parents=True, exist_ok=True)
    nodes = [n for n in H if H.degree(n) > 0]
    fig, ax = plt.subplots(figsize=(11, 7))
    if not nodes:
        ax.text(0.5, 0.5, "No CORPUS_PRECEDES edge passed all gates", ha="center", va="center")
        ax.axis("off")
    else:
        sub = H.subgraph(nodes)
        comps = list(nx.weakly_connected_components(sub))
        pos, x0 = {}, 0.0
        for comp in sorted(comps, key=len, reverse=True):
            layer = {}
            for n in nx.topological_sort(sub.subgraph(comp)):
                preds = [layer[p] for p in sub.predecessors(n) if p in layer]
                layer[n] = 1 + max(preds) if preds else 0
            by = {}
            for n, l in layer.items():
                by.setdefault(l, []).append(n)
            width = max(len(v) for v in by.values())
            for l, ns in by.items():
                for k, n in enumerate(sorted(ns, key=lambda n: b[n])):
                    pos[n] = (x0 + k + (width - len(ns)) / 2, b[n])
            x0 += width + 1
        nx.draw_networkx_edges(sub, pos, ax=ax, arrows=True, arrowstyle="-|>", arrowsize=14, edge_color="#888",
                               node_size=1800)
        nx.draw_networkx_nodes(sub, pos, ax=ax, node_size=1800, node_color="#dbeafe", edgecolors="#1e40af")
        nx.draw_networkx_labels(sub, pos, {n: lab[n].replace("Microsoft ", "MS ").replace(" ", "\n", 1) for n in nodes},
                                ax=ax, font_size=7)
        ax.set_ylabel("Rasch endorsement threshold b (higher = mentioned more selectively)")
        ax.tick_params(left=True, labelleft=True)
        ax.set_xticks([])
    ax.set_title("CORPUS_PRECEDES Hasse diagram (Kaggle train resumes; provisional corpus proxy, not prerequisites)")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    plt.close(fig)


def write_neo4j(dep_edges, order) -> dict:
    from graph.build import driver, h
    tiers = {s["skill_id"]: s for s in json.loads(Path("eval/results/skill_tiers.json").read_text())["skills"]}
    nodes = [{"id": k, "label": v["label"], "b": v["b"], "se": v["se"], "tier": v["tier"],
              "resume_mentions": v["resume_mentions"], "job_demand": v["job_demand"]} for k, v in tiers.items()]
    rels = [{"t": e["type"], "a": e["a"], "b": e["b"],
             "p": {"edge_id": h(e["type"], e["a"], e["b"], VERSION), "source": "Statistical", "weight": e["weight"],
                   "stability": e["stability"], "co_mentions": e["co_mentions"], "version": VERSION,
                   "cohort": "kaggle_resume_train" if "RESUME" in e["type"] else "working_set_jobs_train"}}
            for e in dep_edges]
    rels += [{"t": "CORPUS_PRECEDES", "a": e["lower"], "b": e["higher"],
              "p": {"edge_id": h("CORPUS_PRECEDES", e["lower"], e["higher"], VERSION), "source": "Statistical",
                    "gap_q05": e["gap_q05"], "co_mentions": e["co_mentions"], "in_hasse": e["in_hasse"],
                    "version": VERSION, "cohort": "kaggle_resume_train", "status": "provisional"}} for e in order]
    with driver().session() as s:
        s.run("MATCH (n:SkillStat) DETACH DELETE n")
        s.run("UNWIND $rows AS r MERGE (n:SkillStat {skill_id: r.id}) SET n.canonical_name = r.label, "
              "n.rasch_b = r.b, n.rasch_se = r.se, n.endorsement_tier = r.tier, n.resume_mentions = r.resume_mentions, "
              "n.job_demand = r.job_demand, n.version = $v", rows=nodes, v=VERSION)
        s.run("MATCH (n:SkillStat) MATCH (k:Skill {skill_id: n.skill_id}) "
              "MERGE (n)-[e:STAT_OF]->(k) SET e.edge_id = 'statof:' + n.skill_id, e.source = 'Statistical'")
        for t in sorted({r["t"] for r in rels}):
            s.run(f"UNWIND $rows AS r MATCH (a:SkillStat {{skill_id: r.a}}) MATCH (b:SkillStat {{skill_id: r.b}}) "
                  f"MERGE (a)-[e:{t} {{edge_id: r.p.edge_id}}]->(b) SET e += r.p", rows=[r for r in rels if r["t"] == t])
        n = s.run("MATCH (:SkillStat)-[e]->() RETURN type(e) AS t, count(*) AS n").data()
    return {r["t"]: r["n"] for r in n}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--no-neo4j", action="store_true")
    a = ap.parse_args()
    res = run(a.boot, not a.no_neo4j)
    print(json.dumps({k: v for k, v in res.items() if k != "networks"}, indent=1)[:3000])
    for k, v in res["networks"].items():
        print(k, {x: y for x, y in v.items() if x != "top_edges"})
