"""Results: the proposal's targets (Table II) with their status, and one tab per research question, read straight from
eval/results/*.json. Nothing is estimated: a result that doesn't exist yet says what it still needs."""

import pandas as pd
import plotly.express as px
import streamlit as st

from ui import services as svc
from ui.components import page_header, badge_html

page_header("Results", "Evaluation results for the research questions, built from the frozen test sets.")
pr = svc.progress()
c = st.columns(5)
c[0].metric("Overall", f"{pr['overall']:.0%}")
for col, (k, label) in zip(c[1:], (("runs", "Model runs"), ("labels", "Labels"), ("frontend", "Frontend"),
                                    ("train_eval", "Training & eval"))):
    col.metric(label, f"{pr[k][0]:.0%}", help=pr[k][1])

summary = svc.ROOT / "eval/results/SUMMARY.md"
with st.expander("Targets (Table II, from eval/results/SUMMARY.md)", expanded=True):
    if summary.exists():
        txt = summary.read_text().split("## Router cost")[0].replace(" (Claude-judged, D30)", "")
        st.markdown(txt)
        st.caption("Labels for dedupe, normalization, edge precision, relevance and faithfulness were judged by an LLM, "
                   "not by human annotators.")
        st.caption("Regenerate with `python -m eval.report`.")
    else:
        st.info("No summary yet: run `python -m eval.report`.")


def pending(msg: str) -> None:
    st.markdown(badge_html("pending", "neutral") + f" {msg}", unsafe_allow_html=True)


tabs = st.tabs(["RQ1 · Extraction & cost", "RQ4 · Ranking", "R3 · Graph", "RQ3 · Ontology vs SPO",
                "R6 · Explanations", "RQ2 · QLoRA", "Skill tiers & agreement"])
with tabs[0]:
    ext = svc.result("extraction_benchmark.json")
    if not ext:
        pending("needs the gold extraction labels and the benchmark runs (Models & router shows run progress).")
    else:
        if str(ext.get("gold", "")).startswith("dry-run"):
            st.warning("Dry run: the 'gold' is another model's output. Pipeline check only, not a result.")
        rows = []
        for name, r in ext["results"].items():
            eff = r.get("efficiency", {})
            rows.append({"extractor": name, "micro-F1": 100 * r["micro_f1_mean_sd"][0],
                         "sd": 100 * r["micro_f1_mean_sd"][1], "docs": r["n_docs"], "runs": r["runs"],
                         "p50 s/doc": (eff.get("p50_s") or {}).get("estimate"),
                         "$/1K docs": eff.get("usd_per_1k_docs"),
                         **{lab: 100 * v["f1"][0] for lab, v in r["per_type_mean_sd"].items()}})
        df = pd.DataFrame(rows).sort_values("micro-F1", ascending=False)
        st.dataframe(df.round(2), hide_index=True, width="stretch")
        plot = df.dropna(subset=["$/1K docs"])
        if len(plot):
            st.plotly_chart(px.scatter(plot, x="$/1K docs", y="micro-F1", text="extractor", size="docs",
                                       error_y="sd", title="Quality vs cost (RQ1)")
                            .update_traces(textposition="top center").update_layout(height=420), width="stretch")
        md = svc.ROOT / "eval/results/extraction_benchmark.md"
        if md.exists():
            with st.expander("Full table and pre-registered tests (vs proprietary, vs CRF)"):
                st.markdown(md.read_text())
with tabs[1]:
    rk = svc.result("ranking_eval.json")
    if not rk:
        pending("needs the relevance labels for the 40 profiles (`python -m eval.ranking_eval`).")
    else:
        m = pd.DataFrame(rk["means"]).T.reset_index(names="system").sort_values("ndcg@10", ascending=False)
        st.plotly_chart(px.bar(m, x="system", y="ndcg@10", title=f"nDCG@10 ({rk['n_profiles']} profiles)")
                        .update_layout(height=360), width="stretch")
        st.dataframe(m.round(3), hide_index=True, width="stretch")
        cvb = rk["cascade_vs_bm25"]
        st.markdown(f"**Cascade vs BM25:** Δ nDCG@10 = {cvb['mean_diff']:+.3f} [{cvb['ci_low']:+.3f}, "
                    f"{cvb['ci_high']:+.3f}], relative {100 * (cvb['relative_gain'] or 0):+.1f}%, p = {cvb['p']:.4f} · "
                    + badge_html("+15% met" if cvb["target_plus15_met"] else "+15% not met",
                                 "good" if cvb["target_plus15_met"] else "warn"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(rk["ablations_vs_full"]).T[["mean_diff", "ci_low", "ci_high", "p_holm"]].round(4),
                     width="stretch")
        st.caption(f"Labels used: {rk['labels']}.")
with tabs[2]:
    g = svc.result("graph_eval.json")
    if not g:
        pending("needs the 500-mention and 100-edge sheets (`python -m graph.annotate --score`).")
    else:
        for k in ("normalization_classical", "normalization_modern", "edge_precision"):
            if k in g:
                v = g[k]
                st.markdown(f"**{k.replace('_', ' ')}:** {v['p_hat']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}] "
                            f"(n = {v.get('n', '?')}) · target 0.90")
        if "modern_vs_classical_mcnemar" in g:
            st.caption(f"Modern vs classical normalization, McNemar p = {g['modern_vs_classical_mcnemar']['p']:.4f}")
    gc = svc.graph_counts()
    if gc["ok"]:
        st.bar_chart(pd.Series(gc["nodes"], name="nodes").sort_values(ascending=False))
with tabs[3]:
    spo = svc.result("spo_ablation.json")
    if not spo:
        pending("needs the SPO extraction run and `python -m eval.spo_eval`.")
    else:
        st.json(spo, expanded=False)
        if "ndcg@10" in spo:
            st.bar_chart(pd.Series(spo["ndcg@10"], name="nDCG@10"))
with tabs[4]:
    ex = svc.result("explanation_eval.json")
    if not ex:
        pending("needs the 60-explanation faithfulness sheet (`python -m eval.explanation_eval --score`).")
    else:
        if "faithfulness" in ex:
            f = pd.DataFrame({m: {"faithfulness": v["p_hat"], "ci_low": v["ci_low"], "ci_high": v["ci_high"],
                                  "all-supported explanations": v["explanation_level_all_supported"]}
                              for m, v in ex["faithfulness"].items()}).T
            st.dataframe(f.round(3), width="stretch")
        st.json(ex.get("automatic", {}), expanded=False)
with tabs[5]:
    q = svc.result("qlora_eval.json")
    if not q:
        pending("needs the student's benchmark run, then `python -m eval.qlora_eval`.")
    else:
        h = q["headline"]
        st.caption(f"`{q['student']}`: Qwen2.5-7B + QLoRA adapter distilled from `{q['teacher']}`, on the same "
                   f"weights as the zero-shot `qwen2.5:7b` (D52/D53). {q['n_docs']} public test docs, paired tests, "
                   "Holm-corrected.")
        c = st.columns(4)
        c[0].metric("Student micro-F1", f"{q['student_micro_f1']:.1f}")
        c[1].metric("Gain over its base", f"{h['lora_gain_over_base']:+.1f}",
                    help=f"95% CI [{h['lora_gain_ci'][0]:+.1f}, {h['lora_gain_ci'][1]:+.1f}], "
                         f"p (Holm) = {h['lora_gain_p_holm']:.4f}")
        c[2].metric("vs teacher", f"{h['vs_teacher']:+.1f}",
                    help=f"95% CI [{h['vs_teacher_ci'][0]:+.1f}, {h['vs_teacher_ci'][1]:+.1f}]; target: within "
                         f"{q['delta']:.0f} points")
        c[3].metric("Within 3 pts of teacher", "yes" if h["within_delta_of_teacher"] else "no")
        rows = pd.DataFrame({o: {"student F1": r["student_f1"], "other F1": r["other_f1"], "ΔF1": r["mean_diff"],
                                 "CI low": r["ci_low"], "CI high": r["ci_high"], "p (Holm)": r["p_holm"]}
                             for o, r in q["comparisons"].items()}).T.sort_values("other F1", ascending=False)
        st.dataframe(rows.round(3), width="stretch")
        if q.get("training"):
            tr = pd.DataFrame([r for r in q["training"] if "eval_loss" in r])[["step", "eval_loss"]]
            st.plotly_chart(px.line(tr, x="step", y="eval_loss", markers=True, title="Validation loss (T4 run)"),
                            width="stretch")
with tabs[6]:
    st.caption("Post-submission feedback work (D41–D43): Rasch endorsement tiers, a statistical skill-order layer, "
               "and rater agreement on the top 20 jobs of 4 public resumes. Tiers are a provisional corpus proxy, "
               "not learning difficulty.")
    so = svc.skill_order()
    t = so["tiers"]
    if not t:
        pending("run `python -m graph.skill_stats`.")
    else:
        co = t["cohort"]
        c = st.columns(4)
        c[0].metric("Resumes in cohort", co["resumes"])
        c[1].metric("Vocabulary", co["vocabulary"])
        c[2].metric("Placed skills", co["placed"])
        c[3].metric("Spearman b vs rarity", f"{t['spearman_b_vs_rarity']:.3f}",
                    help="In a complete Rasch fit the order is driven by mention counts (guide section 03)")
        df = pd.DataFrame([s for s in t["skills"] if s["eligible"]])
        df["ci_low"] = df["b_90ci"].str[0]
        df["ci_high"] = df["b_90ci"].str[1]
        st.plotly_chart(px.scatter(df, x="b", y="label", color="tier", error_x=df["ci_high"] - df["b"],
                                   error_x_minus=df["b"] - df["ci_low"], hover_data=["resume_mentions", "job_demand"],
                                   category_orders={"tier": ["lower", "middle", "higher"]},
                                   title="Rasch endorsement threshold b (90% bootstrap interval)")
                        .update_layout(height=900, yaxis={"categoryorder": "array", "categoryarray": df.sort_values("b")["label"].tolist()}),
                        width="stretch")
    o = so["order"]
    if o:
        n = o["networks"]
        st.markdown(f"**Dependency networks** (L1 neighbourhood selection, AND rule, ≥ 80% bootstrap sign stability): "
                    f"resumes {n['resume']['stable_pos']} positive / {n['resume']['stable_neg']} negative edges over "
                    f"{n['resume']['skills']} skills; jobs {n['job']['stable_pos']} / {n['job']['stable_neg']} over "
                    f"{n['job']['skills']} skills.")
        g = o["order_gates_surviving"]
        st.markdown(f"**CORPUS_PRECEDES gates:** stable positive {g['stable_positive']} → threshold gap "
                    f"{g['threshold_gap']} → support {g['support']} → nesting {g['nesting']} edges.")
        fig = svc.ROOT / "eval/results/figs/skill_hasse.png"
        if fig.exists():
            st.image(str(fig), caption="Hasse diagram (transitive reduction); isolates are unplaced")
    ag = svc.ROOT / "eval/results/agreement.md"
    dot = svc.ROOT / "eval/results/figs/top20_dotplot.png"
    if dot.exists():
        st.image(str(dot), caption="Top-20 jobs per resume: mean rater fit, colour = system tier")
    if ag.exists():
        st.markdown(ag.read_text())
    else:
        pending("rater agreement: `python -m eval.agreement --make --judge --score --plot`.")
