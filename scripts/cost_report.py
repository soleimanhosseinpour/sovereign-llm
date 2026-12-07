"""Break-even analysis from a measured serving benchmark.

  python scripts/cost_report.py --serving results/serving/vllm.json --gpu-usd-hour 0.80 \
      --api-in 0.30 --api-out 2.50 --in-tokens 600 --out-tokens 150

Prices are inputs on purpose: check current GPU rental and API price pages
before quoting a number.
"""
import argparse
import json

from sovereign.cost import CostInputs, break_even, explain

p = argparse.ArgumentParser()
p.add_argument("--serving", required=True, help="results/serving/<label>.json")
p.add_argument("--gpu-usd-hour", type=float, required=True)
p.add_argument("--api-in", type=float, required=True, help="API $ per 1M input tokens")
p.add_argument("--api-out", type=float, required=True, help="API $ per 1M output tokens")
p.add_argument("--in-tokens", type=int, default=600)
p.add_argument("--out-tokens", type=int, default=150)
p.add_argument("--utilization", type=float, default=0.5)
p.add_argument("--ops-usd-month", type=float, default=500)
a = p.parse_args()

with open(a.serving) as f:
    rows = json.load(f)
best = max(rows, key=lambda r: r["output_tokens_per_s"])
c = CostInputs(a.gpu_usd_hour, best["output_tokens_per_s"], a.api_in, a.api_out, a.in_tokens,
               a.out_tokens, a.utilization, a.ops_usd_month)
r = break_even(c)
print(json.dumps({"measured_tokens_per_s": best["output_tokens_per_s"],
                  "at_concurrency": best["concurrency"], **r}, indent=2))
print("\n" + explain(c, r))
