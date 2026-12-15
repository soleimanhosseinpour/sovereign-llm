#!/usr/bin/env bash
# Full experiment on one GPU: free Colab T4 (16 GB, fp16), L4/A100, or a 24 GB card (bf16).
# Each step writes JSON to results/; fill the README tables from there.
# "16bit" means bf16 where the GPU supports it and fp16 on a T4; results record which was used.
set -euo pipefail
M=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
T=${TASK:-pubmedqa}
if [ "$T" = billsum ]; then EVAL_LIMIT=${EVAL_LIMIT:-200}; TRAIN_LIMIT=${TRAIN_LIMIT:-2000};
else EVAL_LIMIT=${EVAL_LIMIT:-0}; TRAIN_LIMIT=${TRAIN_LIMIT:-0}; fi
VLLM_DTYPE=$(python -c "from sovereign.backends import gpu_has_bf16; print('auto' if gpu_has_bf16() else 'half')")

# 1. baseline (local, 16-bit) and reference (API)
python scripts/evaluate.py --task $T --limit $EVAL_LIMIT --backend hf:$M@16bit --name base-16bit
python scripts/evaluate.py --task $T --limit $EVAL_LIMIT --backend gemini --name api-gemini

# 2. fine-tuning: LoRA vs QLoRA (same data, same hyper-parameters)
python scripts/train.py --task $T --limit $TRAIN_LIMIT --method lora  --model $M --out adapters/$T-lora
python scripts/train.py --task $T --limit $TRAIN_LIMIT --method qlora --model $M --out adapters/$T-qlora
python scripts/evaluate.py --task $T --limit $EVAL_LIMIT --backend hf:$M@16bit --adapter adapters/$T-lora  --name lora-16bit
python scripts/evaluate.py --task $T --limit $EVAL_LIMIT --backend hf:$M@4bit  --adapter adapters/$T-qlora --name qlora-4bit

# 3. quantization of the base model: memory / speed / quality
python scripts/evaluate.py --task $T --limit $EVAL_LIMIT --backend hf:$M@8bit --name base-8bit
python scripts/evaluate.py --task $T --limit $EVAL_LIMIT --backend hf:$M@4bit --name base-4bit

# 4. serving: naive HF (with / without KV cache) vs vLLM continuous batching
python scripts/hf_server.py --model $M --port 8001 & PID=$!; sleep 60
python scripts/bench_serving.py --url http://localhost:8001 --model $M --label hf-naive --concurrency 1 4 16 --requests 48
kill $PID; sleep 5
python scripts/hf_server.py --model $M --port 8001 --no-kv-cache & PID=$!; sleep 60
python scripts/bench_serving.py --url http://localhost:8001 --model $M --label hf-no-kv-cache --concurrency 1 4 --requests 16
kill $PID; sleep 5
vllm serve $M --port 8000 --max-model-len 4096 --dtype $VLLM_DTYPE & PID=$!; sleep 120
python scripts/bench_serving.py --url http://localhost:8000 --model $M --label vllm --concurrency 1 4 16 32 64 --requests 128
kill $PID
