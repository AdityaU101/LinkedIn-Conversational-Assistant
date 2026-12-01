# RQ2: QLoRA student vs. zero-shot models

Student `llamacpp__qwen2.5-7b-jobx` on 60 docs: micro-F1 57.0. Table F1 = mean per-doc F1 on the docs both models share (differs from micro-F1). ΔF1 = student − other; Holm across the 7 comparisons.

| Other model | Student F1 | Other F1 | ΔF1 [95% CI] | p (Holm) |
|---|---|---|---|---|
| asu__gemma4-31b-it | 55.3 | 65.2 | -10.0 [-14.6, -5.8] | 0.0007 |
| asu__llama4-maverick-17b | 55.3 | 63.2 | -7.9 [-12.4, -4.0] | 0.0012 |
| asu__gpt-oss-120b | 55.3 | 60.9 | -5.6 [-10.0, -1.9] | 0.0228 |
| azure__gpt-5-mini | 55.3 | 59.9 | -4.6 [-9.3, -0.7] | 0.1143 |
| ollama__gemma2-9b | 55.3 | 55.8 | -0.5 [-4.8, +3.3] | 0.8279 |
| ollama__llama3.1-8b | 55.3 | 52.8 | +2.5 [-2.5, +7.2] | 0.6631 |
| ollama__qwen2.5-7b | 55.3 | 47.4 | +7.9 [+3.1, +12.2] | 0.0090 |

Non-inferior to the teacher (δ = 3.0): no (lower bound -10.0 vs −3.0).
