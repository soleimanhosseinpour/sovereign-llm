# Sovereign LLM — how close can a small self-hosted model get to an API model?

Some companies can't send data to an external API (privacy, regulation) or pay too much per token at
high volume. This project runs a **3B-parameter open-weights model on our own GPU** for two
professional tasks and measures, with numbers, how far it is from an API model and how far
fine-tuning, quantization and a proper serving engine close the gap.

| Task | Dataset | Metric |
|---|---|---|
| Biomedical QA (yes / no / maybe) | [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) `pqa_labeled` (1,000 expert-labelled; fixed 500/500 split) | accuracy, macro-F1, invalid-output rate |
| Bill summarisation | [BillSum](https://huggingface.co/datasets/FiscalNote/billsum) (US Congress bills) | ROUGE-1/2/Lsum |

Default local model: `Qwen/Qwen2.5-3B-Instruct` (Apache-2.0). Reference: Gemini 2.5 Flash via API.

## Experiment plan → scripts

| Step | What changes | What is measured | Script |
|---|---|---|---|
| 1. Starting point | local 3B (bf16) vs API model | quality gap | `evaluate.py` |
| 2. Fine-tuning | **LoRA** (bf16 base) vs **QLoRA** (4-bit NF4 base), same r=16, lr, epochs, data | quality, trainable params, peak training memory, time | `train.py` |
| 3. Quantization | bf16 → 8-bit → 4-bit NF4 | GPU memory, tokens/s, quality change | `evaluate.py --backend hf:…@4bit` |
| 4. Serving | naive HF server (no batching, KV cache on/off) vs **vLLM** (continuous batching + PagedAttention KV cache + prefix caching) | requests/s, output tokens/s, TTFT, P50/P95/P99 latency at 1–64 concurrent users | `hf_server.py`, `bench_serving.py` |
| 5. Business case | GPU $/h vs API $/token with *measured* throughput | break-even volume, plain-language explanation | `cost_report.py` |

`bash scripts/run_all.sh` runs steps 1–4 end to end on one GPU.

## Results (fill in from `results/`)

**Quality** (PubMedQA test, 500 questions)

| Model | Accuracy | Macro-F1 | Gap to API | Peak GPU mem | tok/s |
|---|---|---|---|---|---|
| Gemini 2.5 Flash (API reference) | | | – | – | – |
| Qwen2.5-3B bf16 (baseline) | | | | | |
| + LoRA (bf16) | | | | | |
| + QLoRA (4-bit) | | | | | |
| base 8-bit | | | | | |
| base 4-bit NF4 | | | | | |

**LoRA vs QLoRA training**

| | Trainable params | Peak train memory | Train time | Final loss |
|---|---|---|---|---|
| LoRA | | | | |
| QLoRA | | | | |

**Serving** (max 128 output tokens)

| Server | Concurrency | req/s | out tok/s | TTFT p50 | Latency P95 | P99 |
|---|---|---|---|---|---|---|
| HF naive, no KV cache | 1 | | | | | |
| HF naive, KV cache | 1 / 16 | | | | | |
| vLLM | 1 / 16 / 64 | | | | | |

## Quick start

```bash
pip install -e ".[gpu,vllm,dev]"
pytest                                                   # CPU-only unit tests
export GEMINI_API_KEY=...
bash scripts/run_all.sh                                  # MODEL=..., TASK=billsum to switch
python scripts/cost_report.py --serving results/serving/vllm.json --gpu-usd-hour <price> \
    --api-in <price per 1M input> --api-out <price per 1M output> --in-tokens 600 --out-tokens 150
```

Colab: choose an L4 or A100 runtime, `!git clone` this repo, `!pip install -e ".[gpu,vllm]"`, then
run the same commands. On a T4 (16 GB, no bf16) use `--backend hf:…@fp16` and the QLoRA path.

## How the cost question is answered

Self-hosting has a fixed monthly cost (GPU hours + operations); the API cost grows with every
request. `cost.py` uses the throughput **measured** in step 4 to find the daily request volume
where the two are equal and checks that one GPU can actually serve that volume.
`cost_report.py` also prints a short explanation written for a non-technical manager.
GPU and API prices change often, so they are command-line inputs, not hard-coded.

## Design decisions

* **Same prompt, same parser, same test split for every configuration**, so every gap is
  attributable to the single thing that changed.
* **Loss on the answer only** (TRL prompt/completion format): with a one-word PubMedQA label,
  training on the whole prompt would mostly teach the model to reproduce abstracts.
* **Invalid-output rate is reported separately**: small models sometimes ignore the output
  format; fine-tuning usually fixes that first, and it shouldn't be confused with reasoning gains.
* **Latency percentiles, not averages**: P95/P99 show what the slowest users experience as
  concurrency grows.

## Layout

```
src/sovereign/  tasks (PubMedQA, BillSum) · backends (HF / vLLM / Gemini) · finetune (LoRA, QLoRA)
                serving (async load generator) · cost (break-even)
scripts/        evaluate · train · hf_server · bench_serving · cost_report · run_all.sh
```
