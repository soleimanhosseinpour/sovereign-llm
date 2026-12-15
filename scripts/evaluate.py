"""Evaluate one model configuration on one task.

  python scripts/evaluate.py --task pubmedqa --backend hf:Qwen/Qwen2.5-3B-Instruct@16bit   # bf16, fp16 on T4
  python scripts/evaluate.py --task pubmedqa --backend hf:Qwen/Qwen2.5-3B-Instruct@4bit
  python scripts/evaluate.py --task pubmedqa --backend hf:Qwen/Qwen2.5-3B-Instruct@16bit --adapter adapters/pubmedqa-lora
  python scripts/evaluate.py --task pubmedqa --backend gemini                     # API reference
  python scripts/evaluate.py --task billsum  --backend vllm:Qwen/Qwen2.5-3B-Instruct --limit 300
"""
import argparse
import json
import re
from pathlib import Path

from sovereign.backends import load_backend
from sovereign.tasks import get_task

p = argparse.ArgumentParser()
p.add_argument("--task", choices=["pubmedqa", "billsum"], required=True)
p.add_argument("--backend", required=True)
p.add_argument("--adapter", default=None)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--batch-size", type=int, default=8)
p.add_argument("--name", default="")
a = p.parse_args()

task = get_task(a.task)
examples = task.load("test", a.limit or None)
kw = {}
if a.backend.startswith("hf:"):
    kw = {"adapter": a.adapter, "batch_size": a.batch_size}
elif a.backend.startswith("vllm:") and a.adapter:
    kw = {"lora": a.adapter}
backend = load_backend(a.backend, **kw)
raw = backend.generate([e.prompt for e in examples], task.max_new_tokens)
preds = [task.parse(r) for r in raw]
metrics = task.score(preds, examples)
s = backend.stats
result = {"task": a.task, "backend": backend.name, "metrics": metrics,
          "tokens_per_s": s.tokens_per_s, "gen_seconds": s.seconds, "peak_mem_gb": s.peak_mem_gb,
          "load_mem_gb": getattr(backend, "load_mem_gb", None),
          "precision": getattr(backend, "precision", None), **s.extra,
          "samples": [{"id": e.id, "pred": p, "gold": e.target if a.task == "pubmedqa" else e.target[:300],
                       "raw": r[:500]} for e, p, r in list(zip(examples, preds, raw))[:50]]}
name = a.name or re.sub(r"[^A-Za-z0-9._-]+", "_", backend.name)
out = Path("results", a.task, f"{name}.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=1))
print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
if s.extra.get("api_errors"):
    print(f"\nWARNING: {s.extra['api_errors']} API requests failed and were scored as wrong. "
          "Re-run with GEMINI_SLEEP_S=6 (free tier) before using these numbers.")
