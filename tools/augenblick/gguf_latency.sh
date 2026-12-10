#!/usr/bin/env bash
# AUGENBLICK latency in Chitin's deployment form: merge the v1 LoRA into the
# base model, convert to GGUF, quantise to Q4_K_M (Chitin's format), and time
# prompt processing with llama-bench on the CPU. AUGENBLICK needs no decode
# step, so prefill time at the input's length is the whole latency.
# Prompt lengths: 1200 ≈ lab p50, 2000 ≈ lab p95+.
#   tools/augenblick/gguf_latency.sh > training/augenblick/logs/gguf-latency.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=training/augenblick/runs/v1-qwen2.5-3b
LLAMA=${LLAMA_CPP:-$HOME/projects/llama.cpp}
MERGED=$RUN/merged
F16=$RUN/v1-f16.gguf
Q4=$RUN/v1-q4_k_m.gguf

echo "=== merge $(date -Is)"
[[ -f $MERGED/config.json ]] || uv run --with torch --with "transformers>=4.45" --with "peft>=0.13" --with accelerate python3 - <<EOF
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", dtype=torch.bfloat16)
m = PeftModel.from_pretrained(base, "$RUN/adapter").merge_and_unload()
m.save_pretrained("$MERGED")
AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct").save_pretrained("$MERGED")
EOF

echo "=== convert $(date -Is)"
# The converter pins torch 2.6, which has no wheels past CPython 3.13.
[[ -f $F16 ]] || uv run --python 3.12 --with-requirements "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt" \
  python3 "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outtype f16 --outfile "$F16"

echo "=== build tools $(date -Is)"
cmake --build "$LLAMA/build" --target llama-quantize llama-bench -j 16 > /dev/null

echo "=== quantize $(date -Is)"
[[ -f $Q4 ]] || "$LLAMA/build/bin/llama-quantize" "$F16" "$Q4" Q4_K_M

echo "=== bench CPU $(date -Is)"
"$LLAMA/build/bin/llama-bench" -m "$Q4" -p 1200,2000 -n 0 -t 4,8,16 -r 3 -o md
echo "=== done $(date -Is)"
