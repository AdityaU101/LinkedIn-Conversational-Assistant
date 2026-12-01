#!/usr/bin/env bash
# RQ2 student from the Colab T4 run (D52/D53): Ollama's own qwen2.5:7b weights (Q4_K_M) + the LoRA adapter
# (data/models/qlora_t4/jobx-lora-f16.gguf, from notebooks/qlora_extraction.ipynb), served by llama.cpp on :8091
# (config provider `llamacpp`). Ollama no longer loads LoRA adapters, so llama-server applies it at runtime.
# The base weights are the exact file the zero-shot qwen2.5:7b uses. Needs ~6 GB; stop other Ollama models first.
set -eu
cd "$(dirname "$0")/.."
BLOB=$(python3 -c "import json,os;m=json.load(open(os.path.expanduser('~/.ollama/models/manifests/registry.ollama.ai/library/qwen2.5/7b')));print([l['digest'] for l in m['layers'] if l['mediaType'].endswith('image.model')][0].replace(':','-'))")
exec llama-server -m ~/.ollama/models/blobs/$BLOB --lora data/models/qlora_t4/jobx-lora-f16.gguf \
  --jinja -c 8192 -np 1 -ngl 99 --temp 0 --port 8091 --alias qwen2.5-7b-jobx
