# Sovereign LLM — how close can a small self-hosted model get to an API model?

Some companies can't send data to an external API (privacy, regulation) or pay too much per token at
high volume. This project runs a **3B-parameter open-weights model on our own GPU** for two
professional tasks and measures, with numbers, how far it is from an API model and how far
fine-tuning, quantization and a proper serving engine close the gap.

| Task | Dataset | Metric |
|---|---|---|
| Biomedical QA (yes / no / maybe) | [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) `pqa_labeled` (1,000 expert-labelled; fixed 500/500 split) | accuracy, macro-F1, invalid-output rate |
| Bill summarisation | [BillSum](https://huggingface.co/datasets/FiscalNote/billsum) (US Congress bills) | ROUGE-1/2/Lsum |

Default local model: `Qwen/Qwen2.5-3B-Instruct` (Apache-2.0). Reference: Gemini via API (default `gemini-3.5-flash-lite`; set `GEMINI_MODEL`).

## Experiment plan → scripts

| Step | What changes | What is measured | Script |
|---|---|---|---|
| 1. Starting point | local 3B (16-bit) vs API model | quality gap | `evaluate.py` |
| 2. Fine-tuning | **LoRA** (16-bit base) vs **QLoRA** (4-bit NF4 base), same r=16, lr, epochs, data | quality, trainable params, peak training memory, time | `train.py` |
| 3. Quantization | 16-bit → 8-bit → 4-bit NF4 | GPU memory, tokens/s, quality change | `evaluate.py --backend hf:…@4bit` |
| 4. Serving | naive HF server (no batching, KV cache on/off) vs **vLLM** (continuous batching + PagedAttention KV cache + prefix caching) | requests/s, output tokens/s, TTFT, P50/P95/P99 latency at 1–64 concurrent users | `hf_server.py`, `bench_serving.py` |
| 5. Business case | GPU $/h vs API $/token with *measured* throughput | break-even volume, plain-language explanation | `cost_report.py` |

`bash scripts/run_all.sh` runs steps 1–4 end to end on one GPU.

## Results

All runs: PubMedQA, the same prompt and the same fixed test split for every configuration;
greedy decoding; free Colab **Tesla T4** (16 GB), so local 16-bit runs use **fp16**.
Gemini was run on the first 100 test questions (free-tier rate limit), so the comparison with
Gemini uses the local models' scores on that same 100-question subset.

**Headline:** LoRA fine-tuning (6 minutes, under 1% of the weights) took the 3B model from
0.25 to 0.74 accuracy and matched Gemini's accuracy on the shared subset. Gemini stays clearly
ahead on macro-F1, i.e. it handles the rare *maybe* class better.

**Quality vs the API** (first 100 test questions)

| Model | Accuracy | Macro-F1 | Invalid outputs |
|---|---|---|---|
| Gemini 3.5 Flash-Lite (API reference) | 0.73 | 0.631 | 0 |
| Qwen2.5-3B fp16, no fine-tuning | 0.22 | 0.203 | 0 |
| Qwen2.5-3B fp16 + LoRA | **0.76** | 0.535 | 0 |

With 100 questions, 0.76 vs 0.73 is within noise (roughly ±8 points): read it as *matched*,
not *beat*.

**Fine-tuning and quantization** (all 500 test questions)

| Model | Accuracy | Macro-F1 | Peak GPU mem | Time for 500 questions |
|---|---|---|---|---|
| Qwen2.5-3B fp16, no fine-tuning | 0.250 | 0.214 | 6.84 GB | 82 s |
| + LoRA, fp16 base | **0.742** | 0.536 | 7.37 GB | 133 s |
| + LoRA, 4-bit NF4 base | **0.742** | 0.530 | **3.26 GB** | 180 s |

* **Why the base model scores 0.25:** it answered *maybe* to almost every question (18 of the
  first 20) — it hedges when unsure. Fine-tuning mainly teaches it when the abstract supports a
  clear *yes* or *no*.
* **4-bit:** 56% less GPU memory with no accuracy loss; on a T4 it is ~35% slower, because the
  weights are de-quantized on the fly.
* Answers are one word, so time per batch is dominated by reading the prompt; the
  time-for-500-questions column is a fairer speed comparison than tokens/s here.

**LoRA training** (500 training questions, separate from the test split)

| Method | Trainable params | Epochs | Effective batch | Peak train memory | Train time | Final loss |
|---|---|---|---|---|---|---|
| LoRA r=16, fp16 | 29.9M of 3.12B (0.96%) | 1 | 16 (2 × 8) | 7.35 GB | 347 s | 0.359 |

Training loss fell from 0.72 to 0.19 within the epoch.

**Not run yet** (code is in the repo; tables to be added when run): QLoRA training, the 8-bit
model, the BillSum summarisation task, the serving benchmark (naive HF server vs vLLM at
1–64 concurrent users) and the break-even cost report, which needs the serving numbers.

## Quick start

```bash
pip install -e ".[gpu,vllm,dev]"
pytest                                                   # CPU-only unit tests
export GEMINI_API_KEY=...
bash scripts/run_all.sh                                  # MODEL=..., TASK=billsum to switch
python scripts/cost_report.py --serving results/serving/vllm.json --gpu-usd-hour <price> \
    --api-in <price per 1M input> --api-out <price per 1M output> --in-tokens 600 --out-tokens 150
```

### GPU and precision

"16-bit" means **bf16** on GPUs that support it (L4, A100, RTX 30xx+) and **fp16** on the free
Colab **T4**, chosen automatically (`--backend hf:<model>@16bit`, training, `hf_server.py`, vLLM).
Every result file records the precision and GPU actually used; report them with the numbers.
On a 16 GB card training uses batch 2 × gradient accumulation 8 (same effective batch of 16).

### Colab (free T4)

```python
from google.colab import drive, userdata
import os
drive.mount('/content/drive')                                  # Colab erases files on disconnect
os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")  # add the key in Colab Secrets
os.environ["GEMINI_SLEEP_S"] = "6"                             # stay under the free-tier rate limit
```
```bash
!git clone https://github.com/soleimanhosseinpour/sovereign-llm.git
%cd sovereign-llm
!pip install -e ".[gpu,vllm,dev]"
!pytest
```
Run the steps one by one rather than `run_all.sh`, and copy `results/` and `adapters/` to Drive
after each one. For BillSum always pass `--limit` (e.g. 200 for evaluation, 2000 for training).

### Fair comparison with the API

Gemini's "thinking" tokens count toward its output limit, so a short limit can return an empty
answer. Gemini 2.5 Flash gets thinking turned off (`GEMINI_THINKING_BUDGET` overrides it); newer
models keep their default thinking with a large output limit (`GEMINI_THINKING_LEVEL` changes it).
Errors that retrying can't fix (wrong model name, bad key) stop the run immediately. API requests that still fail are
counted as `api_errors` in the result file and a warning is printed; re-run before using those
numbers, because a failed request is scored as a wrong answer.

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
