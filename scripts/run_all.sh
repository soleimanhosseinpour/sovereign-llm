#!/usr/bin/env bash
# Full experiment on one GPU (tested target: Colab L4/A100 or a 24 GB card).
# Each step writes JSON to results/; fill the README tables from there.
set -euo pipefail
M=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
T=${TASK:-pubmedqa}

# 1. baseline (local, bf16) and reference (API)
python scripts/evaluate.py --task $T --backend hf:$M@bf16 --name base-bf16
python scripts/evaluate.py --task $T --backend gemini --name api-gemini

# 2. fine-tuning: LoRA vs QLoRA (same data, same hyper-parameters)
python scripts/train.py --task $T --method lora  --model $M --out adapters/$T-lora
python scripts/train.py --task $T --method qlora --model $M --out adapters/$T-qlora
python scripts/evaluate.py --task $T --backend hf:$M@bf16 --adapter adapters/$T-lora  --name lora-bf16
python scripts/evaluate.py --task $T --backend hf:$M@4bit --adapter adapters/$T-qlora --name qlora-4bit

# 3. quantization of the base model: memory / speed / quality
python scripts/evaluate.py --task $T --backend hf:$M@8bit --name base-8bit
python scripts/evaluate.py --task $T --backend hf:$M@4bit --name base-4bit

# 4. serving: naive HF (with / without KV cache) vs vLLM continuous batching
python scripts/hf_server.py --model $M --port 8001 & PID=$!; sleep 60
python scripts/bench_serving.py --url http://localhost:8001 --model $M --label hf-naive --concurrency 1 4 16 --requests 48
kill $PID; sleep 5
python scripts/hf_server.py --model $M --port 8001 --no-kv-cache & PID=$!; sleep 60
python scripts/bench_serving.py --url http://localhost:8001 --model $M --label hf-no-kv-cache --concurrency 1 4 --requests 16
kill $PID; sleep 5
vllm serve $M --port 8000 --max-model-len 4096 & PID=$!; sleep 120
python scripts/bench_serving.py --url http://localhost:8000 --model $M --label vllm --concurrency 1 4 16 32 64 --requests 128
kill $PID
