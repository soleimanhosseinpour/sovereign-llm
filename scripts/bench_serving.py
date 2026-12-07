"""Concurrency sweep against an OpenAI-compatible server.

  python scripts/bench_serving.py --url http://localhost:8000 --model Qwen/Qwen2.5-3B-Instruct \
      --label vllm --concurrency 1 4 16 32 64 --requests 128
  python scripts/bench_serving.py --url http://localhost:8001 --model x --label hf-naive --concurrency 1 4 16
"""
import argparse
import asyncio
import json
from pathlib import Path

import httpx

from sovereign.serving import openai_stream_request, run_load
from sovereign.tasks import get_task

p = argparse.ArgumentParser()
p.add_argument("--url", required=True)
p.add_argument("--model", required=True)
p.add_argument("--label", required=True)
p.add_argument("--task", default="pubmedqa")
p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 32])
p.add_argument("--requests", type=int, default=128)
p.add_argument("--max-tokens", type=int, default=128)
a = p.parse_args()

prompts = [e.prompt for e in get_task(a.task).load("test", a.requests)]


async def main():
    rows = []
    limits = httpx.Limits(max_connections=max(a.concurrency) + 8)
    async with httpx.AsyncClient(limits=limits) as client:
        async def send(prompt):
            return await openai_stream_request(client, a.url, a.model, prompt, a.max_tokens)

        await run_load(send, prompts[:4], 2)  # warm-up
        for c in a.concurrency:
            r = await run_load(send, prompts, c)
            rows.append(r)
            print(json.dumps(r))
    return rows


rows = asyncio.run(main())
Path("results/serving").mkdir(parents=True, exist_ok=True)
Path(f"results/serving/{a.label}.json").write_text(json.dumps(rows, indent=1))
print(f"\n| {a.label} conc | req/s | out tok/s | TTFT p50 | latency p50 | p95 | p99 |\n|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['concurrency']} | {r['requests_per_s']:.2f} | {r['output_tokens_per_s']:.0f} | "
          f"{r['ttft_p50_s'] or float('nan'):.2f}s | {r['latency_p50_s']:.2f}s | {r['latency_p95_s']:.2f}s | "
          f"{r['latency_p99_s']:.2f}s |")
