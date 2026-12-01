"""R5 / RQ2: the QLoRA student vs. its zero-shot base, the teacher, and the large zero-shot models.

Reads eval/results/extraction_benchmark.json (run `python -m eval.extraction_eval` first) and writes
eval/results/qlora_eval.json + .md. Every comparison is paired on the documents both systems extracted
(the 60-doc local subset, D36). Tests follow eval/STATS_PLAN.md: paired bootstrap CI of ΔF1 (10,000 resamples,
seed 573), a paired randomization test, Holm across the family, and non-inferiority vs. the teacher (δ = 3).
"""
import json
from pathlib import Path

import numpy as np
import yaml

from eval import stats

RESULTS = Path("eval/results")
TEACHER = "asu__gpt-oss-120b"          # labeled the distillation set (D34/D52)
BASE = "ollama__qwen2.5-7b"            # same Q4_K_M weights the adapter is applied to (D53)


def student_name(results: dict) -> str | None:
    return next((k for k in results if k.startswith(("llamacpp__", "mlx__"))), None)


def main():
    bench = json.loads((RESULTS / "extraction_benchmark.json").read_text())
    res = bench["results"]
    s = student_name(res)
    if not s:
        raise SystemExit("no QLoRA student in extraction_benchmark.json")
    cfg = yaml.safe_load(open("config.yaml"))
    delta = cfg["stats"]["noninferiority_delta"]["extraction_f1"]
    prop = next(f"{m['provider']}__{m['model']}".replace("/", "__").replace(":", "-")
                for m in cfg["benchmark_models"] if m.get("proprietary"))
    others = [k for k in res if k not in (s, "crf")]

    def paired(other):
        common = sorted(set(res[s]["doc_f1"]) & set(res[other]["doc_f1"]))
        a = [res[s]["doc_f1"][d] for d in common]
        b = [res[other]["doc_f1"][d] for d in common]
        return a, b, common

    comps, pvals = {}, {}
    for o in others:
        a, b, common = paired(o)
        row = {**stats.paired_bootstrap(a, b), **stats.randomization_test(a, b),
               "student_f1": float(np.mean(a)), "other_f1": float(np.mean(b))}
        if o == TEACHER:
            row["noninferiority"] = stats.noninferiority(a, b, delta)
        comps[o] = row
        pvals[o] = row["p"]
    for o, p in stats.holm(pvals).items():
        comps[o]["p_holm"] = p

    t_ni = comps[TEACHER]["noninferiority"]
    out = {
        "student": s, "base": BASE, "teacher": TEACHER, "proprietary": prop, "delta": delta,
        "n_docs": res[s]["n_docs"],
        "student_micro_f1": 100 * res[s]["micro_f1_mean_sd"][0],
        "per_type_f1": {k: 100 * v["f1"][0] for k, v in res[s]["per_type_mean_sd"].items()},
        "latency_p50_s": res[s].get("efficiency", {}).get("p50_s", {}).get("estimate"),
        "latency_p50_s_base": res.get(BASE, {}).get("efficiency", {}).get("p50_s", {}).get("estimate"),
        "comparisons": comps,
        "headline": {
            "lora_gain_over_base": comps[BASE]["mean_diff"],
            "lora_gain_ci": [comps[BASE]["ci_low"], comps[BASE]["ci_high"]],
            "lora_gain_p_holm": comps[BASE]["p_holm"],
            "within_delta_of_teacher": t_ni["noninferior"],
            "vs_teacher": t_ni["mean_diff"], "vs_teacher_ci": [t_ni["ci_low"], t_ni["ci_high"]],
        },
        "training": json.loads(Path("data/models/qlora_t4/trainer_state.json").read_text())["log_history"]
        if Path("data/models/qlora_t4/trainer_state.json").exists() else None,
    }
    (RESULTS / "qlora_eval.json").write_text(json.dumps(out, indent=1))

    lines = ["# RQ2: QLoRA student vs. zero-shot models", "",
             f"Student `{s}` on {out['n_docs']} docs: micro-F1 {out['student_micro_f1']:.1f}. "
             f"Table F1 = mean per-doc F1 on the docs both models share (differs from micro-F1). ΔF1 = student − other; "
             f"Holm across the {len(comps)} comparisons.", "",
             "| Other model | Student F1 | Other F1 | ΔF1 [95% CI] | p (Holm) |", "|---|---|---|---|---|"]
    for o, r in sorted(comps.items(), key=lambda kv: -kv[1]["other_f1"]):
        lines.append(f"| {o} | {r['student_f1']:.1f} | {r['other_f1']:.1f} | {r['mean_diff']:+.1f} "
                     f"[{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] | {r['p_holm']:.4f} |")
    lines += ["", f"Non-inferior to the teacher (δ = {delta}): "
                  f"{'yes' if t_ni['noninferior'] else 'no'} (lower bound {t_ni['ci_low']:+.1f} vs −{delta})."]
    (RESULTS / "qlora_eval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
